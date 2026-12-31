//! G0W0 correlation self-energy via imaginary-axis quadrature + Padé AC.
//!
//! Working formula (closed-shell, RHF reference, MO basis, PDEP-W
//! representation):
//!
//!   Σ_c(m, z) = − (1/π) Σ_n Σ_α  M²_{mn,α}
//!                 ∫₀^∞ dω' w_α(iω')
//!                  ·  (z − ε_n) / ((z − ε_n)² + ω'²)
//!
//! where w_α(iω') = 1/λ_α(iω') − 1. The integrand is even in ω', so the
//! ∫₋∞^∞ → 2·∫₀^∞ factor of 2 has been absorbed; the prefactor is then
//! 1/(2π) · 2 = 1/π.
//!
//! For z = iω (imaginary axis), the integrand is purely imaginary in the
//! conventional split, and the resulting Σ_c(m, iω) is real-imaginary
//! — for our purposes we evaluate at complex z and let num-complex do
//! the bookkeeping.
//!
//! The quadrature {(ω_k, w_k)} is reused verbatim from PDEP
//! (`pdep.quad_freqs`, `pdep.quad_weights`). This guarantees that
//! Σ_c at z=0 is consistent with the inverse-dielectric values used in
//! COHSEX.
//!
//! After evaluating Σ_c(m, iω_k) at the PDEP quadrature nodes, we fit a
//! Padé continued-fraction model (`crate::pade::PadeCF`) on the sampled
//! values and evaluate at real ω = ε^QP_m via Newton iteration.

use crate::cohsex::{projection, sigma_x_diag};
use crate::contour::{
    ContourChannel, ContourScreen, RealFreqScreening, ScreeningChannel, StateContour,
};
use crate::mo_b::MoB;
use crate::pade::PadeCF;
use crate::w_pdep;
use crate::{GwConfig, GwResult};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_rpa::{DielectricNodes, PdepRpaResult};
use ferric_scf::ScfResult;

/// How wide the QP sweep may fan out, and the charge for its per-worker
/// scratch at that width.
///
/// # What is being charged
///
/// Each QP state's solve builds that state's screened elements once
/// (`screened_elements`: `v_owned` + one `wv` of `(m_modes, n_act)` and a
/// `w_nk` of `(n_act, n_quad)`), and the solves run INSIDE the sweep's
/// `par_iter`. So the resident peak of the sweep is `width ×` that, which
/// scales with the worker count -- the same shape as the per-worker frequency
/// scratch behind `ferric_rpa`'s 2026-07-13 over-budget incident.
///
/// # Why this one is SOFT, when `b_full` and `m_proj` are hard
///
/// Because a real fallback exists and it does not touch the numerics. Every
/// QP state's solve is independent and its row is written exactly once
/// (`par_iter().map().collect()`, no reduction), so running the same closure
/// on FEWER workers produces the SAME values in the SAME order while holding
/// only `width` workers' scratch. The gate therefore takes the WIDEST worker
/// count whose scratch fits (`run_qp_sweep` runs it on a local pool of that
/// width), down to one worker; it used to fall straight to serial whenever the
/// full width did not fit.
///
/// # Why the result cannot depend on the width or on `RAYON_NUM_THREADS`
///
/// The width schedules rows; it never blocks a reduction. Every row runs on a
/// rayon worker at every width (width 1 included: a one-thread local pool, not
/// the calling thread), so `opt_in_blas_threads` pins the one GEMM per W
/// matrix in `screened_elements` to one BLAS thread whatever the width, and a
/// row's arithmetic is the same at any width and any pool size.
/// `qp_sweep_rows_are_bit_identical_at_every_width` pins it.
///
/// MEASURED, not assumed: `tests/mwe_gw_pool_is_inert_without_a_pool.rs`
/// asserts the same frozen QP bits at `RAYON_NUM_THREADS` 1, 2, 4 and 12. The
/// gate's own decision is pinned separately by
/// `the_soft_qp_gate_panels_when_its_scratch_does_not_fit`, on the counter
/// below rather than on completion; see that counter's doc for why completion
/// is not an observable here.
///
/// # And why it sizes against `available_bytes()` rather than just try-reserving
///
/// A bare `try_reserve` is GREEDY: it takes the scratch whenever it fits AT
/// THAT INSTANT. Here there is no ferric-integrals plane left to starve --
/// `ThreeIndexSource` was built and dropped before the Σ drivers run -- but
/// `run_evgw` REBUILDS `m_proj` (hard, no fallback) at the top of every outer
/// iteration, and `run_u_*` builds a SECOND spin's `m_proj` after the alpha
/// sweep. Those are the downstream hard planes in this crate, and the soft
/// gate must leave them their bytes rather than squeeze in ahead of them.
/// `downstream_hard` is computed from the same `budget::m_proj_bytes` the hard
/// charge uses, so the two cannot drift.
#[derive(Debug)]
pub struct QpSweepGate {
    /// Workers the sweep runs on: `full` when the whole scratch fits, else the
    /// widest count whose scratch fits, never below 1.
    pub width: usize,
    /// The live pool's worker count, the width the sweep would like.
    pub full: usize,
    /// Whether `width` workers' scratch is charged. `false` only at width 1
    /// when not even one worker's scratch fits beside the downstream planes:
    /// the sweep still has to run, holding one uncharged scratch set (the
    /// pre-existing serial fallback's footprint).
    pub charged: bool,
    _scratch: Option<ferric_core::memory::pool::Reservation>,
}

impl QpSweepGate {
    /// Whether the sweep runs narrower than the pool or uncharged.
    pub fn panelled(&self) -> bool {
        self.width < self.full || !self.charged
    }

    /// The full-width gate, charging nothing: the unbudgeted path.
    fn unbudgeted(full: usize) -> Self {
        Self {
            width: full,
            full,
            charged: true,
            _scratch: Some(ferric_core::memory::pool::Reservation::inert(
                "GW QP sweep per-worker scratch (unbudgeted)",
            )),
        }
    }
}

pub(crate) fn charge_qp_sweep_scratch(
    m_modes: usize,
    n_act: usize,
    n_quad: usize,
    downstream_hard: usize,
) -> QpSweepGate {
    charge_qp_sweep_scratch_n(m_modes, n_act, n_quad, 1, 0, downstream_hard)
}

/// `charge_qp_sweep_scratch` for a sweep whose ONE closure solves
/// `n_channels` spin channels, so each worker holds `n_channels` scratch sets.
///
/// `u_sigma::run_u_evgw0` / `run_u_evgw` are the callers: their `par_iter`
/// closure calls `solve_qp_for_mo` once for alpha and once for beta.
///
/// `contour_per_worker` is the extra scratch of one contour-deformation
/// solve ([`crate::contour::ContourScreen::worker_scratch_bytes`], 0 when no
/// state can use it), charged per worker and channel like the rest.
pub(crate) fn charge_qp_sweep_scratch_n(
    m_modes: usize,
    n_act: usize,
    n_quad: usize,
    n_channels: usize,
    contour_per_worker: usize,
    downstream_hard: usize,
) -> QpSweepGate {
    let full = rayon::current_num_threads().max(1);
    let per_worker = crate::budget::qp_worker_scratch_bytes(m_modes, n_act, n_quad, 1, n_channels)
        .saturating_add(contour_per_worker.saturating_mul(n_channels.max(1)));
    let gate = match ferric_core::memory::pool::global() {
        // Unbudgeted: exactly the full-width parallel path as before. This is
        // the trivial limit and it is what makes the anchor test pass.
        None => QpSweepGate::unbudgeted(full),
        Some(pool) => {
            // Size against what the downstream hard planes leave.
            let free = pool.available_bytes().saturating_sub(downstream_hard);
            let fits = (free / per_worker.max(1)).min(full);
            let taken = (fits >= 1)
                .then(|| {
                    pool.try_reserve(
                        &format!("GW QP sweep per-worker scratch ({fits} of {full} workers)"),
                        per_worker.saturating_mul(fits),
                    )
                })
                .flatten();
            QpSweepGate {
                width: if taken.is_some() { fits } else { 1 },
                full,
                charged: taken.is_some(),
                _scratch: taken,
            }
        }
    };
    if gate.panelled() {
        QP_SWEEP_PANELLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    gate
}

/// Run one QP sweep: `solve(index, item)` for every item, in item order, on
/// `gate.width` workers (the live pool when that is the full width, else a
/// local pool of exactly that width). Rows are independent and written once,
/// so the result is the same at every width; reports a collapse to one worker
/// ([`ferric_core::memory::warn_width_collapsed`]).
pub(crate) fn run_qp_sweep<I, T, F>(
    label: &'static str,
    items: &[I],
    gate: &QpSweepGate,
    solve: F,
) -> Result<Vec<T>, FerricError>
where
    I: Sync,
    T: Send,
    F: Fn(usize, &I) -> Result<T, FerricError> + Sync + Send,
{
    let timer = crate::timing::SweepTimer::start(label);
    let out = run_qp_sweep_untimed(items, gate, solve);
    timer.end();
    out
}

/// [`run_qp_sweep`] without its stage timer.
fn run_qp_sweep_untimed<I, T, F>(
    items: &[I],
    gate: &QpSweepGate,
    solve: F,
) -> Result<Vec<T>, FerricError>
where
    I: Sync,
    T: Send,
    F: Fn(usize, &I) -> Result<T, FerricError> + Sync + Send,
{
    let sweep = || {
        items
            .par_iter()
            .enumerate()
            .map(|(i, item)| solve(i, item))
            .collect::<Result<Vec<T>, FerricError>>()
    };
    if gate.width >= rayon::current_num_threads() {
        return sweep();
    }
    if gate.width == 1 && gate.full > 1 {
        ferric_core::memory::warn_width_collapsed(
            "GW QP sweep",
            gate.width,
            gate.full,
            ferric_core::memory::pool::global_available_bytes().unwrap_or(0),
            "the quasiparticle states are solved one at a time (same result, slower)",
        );
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(gate.width.max(1))
        .build()
        .map_err(|e| FerricError::General(format!("GW QP sweep: local thread pool: {e}")))?
        .install(sweep)
}

/// Every QP state's screened elements `W_{mn}(iω_k)` ([`screened_elements`]),
/// built once for an outer loop whose W is fixed: evGW₀ changes only the
/// propagator energies between iterations, and those enter after the screened
/// elements (in the Σc sums at the Padé nodes), so rebuilding them every
/// iteration repeats `n_quad` GEMMs per state for the same bits.
///
/// Not for evGW: there W, and with it `m_proj`, is rebuilt every iteration.
///
/// The cache is `n_states × n_act × n_quad` doubles, charged SOFT: when the pool
/// cannot hold it and one state of the batch that builds it,
/// [`ScreenedCache::build`] returns `None` and the caller rebuilds the elements
/// state by state in the sweep, whose scratch is charged there.
pub(crate) struct ScreenedCache {
    w_nk: Vec<Array2<f64>>,
    _charge: ferric_core::memory::pool::Reservation,
}

impl ScreenedCache {
    /// Build the elements of the `m_proj` rows `rows` (one per QP state, in
    /// state order), or `None` when the pool declines the cache's bytes.
    pub(crate) fn build(
        label: &'static str,
        rows: &[usize],
        m_proj: &ndarray::Array3<f64>,
        inv_diel_freq: &dyn DielectricNodes,
    ) -> Result<Option<Self>, FerricError> {
        let n_act = m_proj.shape()[2];
        let n_quad = inv_diel_freq.n_nodes();
        let bytes = crate::budget::screened_cache_bytes(rows.len(), n_act, n_quad);
        let what = format!(
            "GW screened-element cache ({} x {n_act}x{n_quad})",
            rows.len()
        );
        let charge = match ferric_core::memory::pool::global() {
            None => ferric_core::memory::pool::Reservation::inert("GW screened-element cache"),
            // `reserve`: elements built state by state differ in the last digits,
            // so counted bytes must not decide this.
            Some(pool) => match pool.reserve(&what, bytes) {
                Ok(r) => r,
                Err(_) => return Ok(None),
            },
        };
        let shape = (m_proj.shape()[0], n_act, n_quad);
        let Some((batch, _batch_charge)) = admit_screened_batch(shape, rows.len()) else {
            return Ok(None);
        };
        let timer = crate::timing::SweepTimer::start(label);
        let w_nk = screened_rows_timed(batch, rows, m_proj, inv_diel_freq)?;
        timer.end();
        Ok(Some(Self {
            w_nk,
            _charge: charge,
        }))
    }

    /// The screened elements of the `idx`-th state passed to `build`.
    pub(crate) fn state(&self, idx: usize) -> &Array2<f64> {
        &self.w_nk[idx]
    }
}

/// How many times a QP sweep has run narrower than the pool (or uncharged)
/// since the process started.
///
/// # Why an observable counter and not "the run still completed"
///
/// Because the run completes either way -- that is the whole point of a soft
/// gate. "It completed" therefore cannot distinguish "the gate declined and
/// panelled" from "the gate never had to decline", and a test written on that
/// signal is INERT for the very mutation it exists to catch.
///
/// MEASURED: turning this gate hard (mutation M3) left all five tests in
/// `tests/mwe_gw_pool_is_inert_without_a_pool.rs` green at 2, 4 AND 12 workers.
/// The reason is specific and worth recording -- at the binary-searched
/// smallest completing capacity the scratch STILL FITS in the headroom
/// available at the instant this gate asks, because ferric-rpa's much larger
/// preflight charge (the term that sets that floor) has already been released
/// by then. So the floor is not inside the observable window, and there is no
/// capacity-only signal to write a test on at that shape.
///
/// A counter makes the branch directly observable at any capacity, rather than
/// requiring a test to locate a window that may be narrow or empty.
static QP_SWEEP_PANELLED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Read the panel counter. Test-facing observability, not a control knob.
pub fn qp_sweep_panelled_count() -> usize {
    QP_SWEEP_PANELLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// `charge_qp_sweep_scratch` exposed for the gate tests.
///
/// The decision this function makes is not observable from a whole-run test at
/// small shapes: ferric-rpa's much larger preflight charge sets the capacity
/// floor and is RELEASED before the Σ driver runs, so any capacity low enough
/// to squeeze this gate is too low for that preflight and the run dies on a
/// mandatory plane first. Measured at 840_672 B of free headroom against a
/// 19_712..118_272 B scratch (2..12 workers) on water/STO-3G.
///
/// Exposing the gate lets the test exercise the same decision with that
/// confounder removed, rather than with a capacity window that does not exist.
pub fn charge_qp_sweep_scratch_for_test(
    m_modes: usize,
    n_act: usize,
    n_quad: usize,
    downstream_hard: usize,
) -> QpSweepGate {
    charge_qp_sweep_scratch(m_modes, n_act, n_quad, downstream_hard)
}

/// Sub-sample `npts` node indices from an `nw`-point evaluation grid with a
/// *decreasing* step size — a direct port of PySCF `gw_ac._get_ac_idx`
/// (pyscf/gw/utils/ac_grid.py). `steps = linspace(1, step_ratio, npts)`,
/// normalized, cumulatively summed × nw, offset so the first index is
/// `idx_start`, then rounded. Denser near ω=0 (where Σc varies fastest) and
/// sparser at large ω — the node distribution that makes the Thiele–Padé fit
/// stable for the long ε_HOMO→ε_F extrapolation that a small-gap (KS/PBE)
/// reference requires. Returns strictly-increasing, in-range indices.
pub(crate) fn pade_node_indices(
    nw: usize,
    npts: usize,
    step_ratio: f64,
    idx_start: usize,
) -> Vec<usize> {
    // PySCF requires nw > npts; if the caller passes a grid too small, fall back
    // to using every available node (still ascending) rather than erroring.
    if nw <= npts {
        return (0..nw).collect();
    }
    let n = npts as f64;
    // steps[k] = 1 + (step_ratio − 1)·k/(npts−1)   (== linspace(1, step_ratio, npts))
    let raw: Vec<f64> = (0..npts)
        .map(|k| 1.0 + (step_ratio - 1.0) * (k as f64) / (n - 1.0))
        .collect();
    let s: f64 = raw.iter().sum();
    // cumsum(steps/sum · nw), then shift so the first entry lands on idx_start.
    let mut cum = 0.0;
    let mut out: Vec<usize> = Vec::with_capacity(npts);
    let mut first = None;
    for r in &raw {
        cum += r / s * (nw as f64);
        if first.is_none() {
            first = Some(cum);
        }
        let shifted = cum + idx_start as f64 - first.unwrap();
        out.push(shifted.round() as usize);
    }
    // Clamp into range and dedup (rounding can collide at the dense end).
    out.iter_mut().for_each(|i| *i = (*i).min(nw - 1));
    out.dedup();
    out
}
use ndarray::{Array1, Array2};
use num_complex::Complex64;
use rayon::prelude::*;

/// Emit one stderr warning (per call) if any per-state Newton QP solve failed
/// to converge. Pure observability: does not affect returned energies. `label`
/// identifies the calling method (e.g. "G0W0", "evGW0") for the message.
pub(crate) fn warn_if_unconverged(label: &str, mo_indices: &[usize], qp_converged: &[bool]) {
    let n_bad = qp_converged.iter().filter(|&&c| !c).count();
    if n_bad == 0 {
        return;
    }
    let bad_mos: Vec<usize> = mo_indices
        .iter()
        .zip(qp_converged.iter())
        .filter(|&(_, &c)| !c)
        .map(|(&m, _)| m)
        .collect();
    eprintln!(
        "ferric-gw WARNING: {label} QP Newton solve did not converge for {n_bad}/{} \
         state(s) (MO indices {bad_mos:?}); returned ε_qp for these states is the last \
         Newton iterate, not a converged root.",
        mo_indices.len(),
    );
}

/// Fermi level (mid-gap) of the active-space spectrum: midpoint between the
/// active HOMO and active LUMO. Used to center the analytic-continuation
/// support line `z = ef + iω`, matching PySCF gw_ac. For an all-occupied or
/// all-virtual active block (degenerate edge cases) we fall back to the band
/// edge so `ef` stays finite.
pub(crate) fn fermi_level(eps_act: &[f64], n_occ_act: usize) -> f64 {
    let n = eps_act.len();
    if n == 0 {
        return 0.0;
    }
    if n_occ_act == 0 {
        return eps_act[0];
    }
    if n_occ_act >= n {
        return eps_act[n - 1];
    }
    0.5 * (eps_act[n_occ_act - 1] + eps_act[n_occ_act])
}

/// Evaluate Σ_c(m, z) at a single (possibly complex) z given the projected
/// matrix elements M[(α,m,n)], inverse-dielectric weights w_α(iω_k), and
/// quadrature data. `n_occ_act` is used only for completeness (sum runs
/// over all n).
///
/// `z` is an ABSOLUTE complex energy in Hartree (not measured from the Fermi
/// level): the G0W0 path samples it at `z = ef + iω` on the Fermi-shifted
/// imaginary axis (see `solve_qp_for_mo`). `m_idx` indexes the ACTIVE MO block
/// (absolute MO minus `MoB::first_act`), and `eps_act` are the propagator
/// energies of that block. No analytic continuation is involved.
///
/// Public as a stable test hook: it lets a validation test compare Σ_c on the
/// imaginary axis directly against an external code, with no Padé in between
/// (`tests/validation_gw.rs`). Its signature is part of that contract.
///
/// # Panics
///
/// A node of W on scratch disk cannot be read.
pub fn sigma_c_at_z(
    m_idx: usize,
    z: Complex64,
    m_proj: &ndarray::Array3<f64>,
    inv_diel_freq: &dyn DielectricNodes, // N_quad nodes, each (M, M): W̃_d(iω_k) = ε̃⁻¹ − I
    quad_weights: &[f64],
    quad_freqs: &[f64],
    eps_act: &[f64],
) -> Complex64 {
    // The screened matrix element W_{mn}(iω_k) = Mᵀ_{mn} · W̃_d(iω_k) · M_{mn}
    // (FULL inverse-dielectric matrix in the PDEP basis; a diagonal-only
    // form is wrong — the scalar eigenvalues λ_α(iω) live in a per-ω rotated
    // eigenbasis, inconsistent with the static B̃ projection M).
    //
    // For a fixed m_idx, let V = M[:, m_idx, :] be the (m_modes × n_act) matrix of
    // projected elements. W̃_d(iω_k) depends only on k and V only on n, so the
    // per-(n,k) quadratic form vᵀ·W̃_d·v is one BLAS3 GEMM per frequency:
    //   WV_k = W̃_d(iω_k) · V            (m_modes × n_act)
    //   W_{n,k} = Σ_α V[α,n] · WV_k[α,n]  (column-wise dot)
    // replacing n_act·n_quad scalar O(m_modes²) forms with n_quad GEMMs. The
    // summation order differs from a nested scalar loop (BLAS vs nested-scalar), so
    // the two agree to machine precision, not bit-identically.
    // w_nk[(n, k)] = screened element W_{mn}(iω_k), real.
    let w_nk =
        screened_elements(m_idx, m_proj, inv_diel_freq).expect("a node of W could not be read");
    sigma_c_from_screened(z, &w_nk, quad_weights, quad_freqs, eps_act)
}

/// [`sigma_c_at_z`] given the state's screened elements `w_nk`
/// ([`screened_elements`], `(n_act, n_quad)`). Those depend on the state and
/// W only, not on `z`, so a caller sampling Σ_c at many `z` (the Padé nodes in
/// [`solve_qp_for_mo_with`]) builds them once. Bit-identical to
/// [`sigma_c_at_z`], which is this function after its own `screened_elements`.
fn sigma_c_from_screened(
    z: Complex64,
    w_nk: &Array2<f64>,
    quad_weights: &[f64],
    quad_freqs: &[f64],
    eps_act: &[f64],
) -> Complex64 {
    let n_quad = quad_freqs.len();
    let n_act = eps_act.len();
    debug_assert_eq!(w_nk.dim(), (n_act, n_quad));

    let mut sigma = Complex64::new(0.0, 0.0);
    for n_idx in 0..n_act {
        let eps_n = eps_act[n_idx];
        let diff = z - Complex64::new(eps_n, 0.0);
        let mut inner = Complex64::new(0.0, 0.0);
        for k in 0..n_quad {
            let omk = quad_freqs[k];
            let den = diff * diff + Complex64::new(omk * omk, 0.0);
            inner += Complex64::new(quad_weights[k] * w_nk[(n_idx, k)], 0.0) / den;
        }
        sigma += diff * inner;
    }
    -Complex64::new(1.0 / std::f64::consts::PI, 0.0) * sigma
}

/// Screened matrix elements `W_{mn}(iω_k) = Mᵀ_{mn} · W̃_d(iω_k) · M_{mn}` for
/// every active `n` and every matrix in `w_tilde`: [`screened_elements_rows`]
/// of the one state `m_idx`, charged by the caller
/// ([`crate::budget::qp_worker_scratch_bytes`]). Returns `(n_act, n_nodes)`.
pub(crate) fn screened_elements(
    m_idx: usize,
    m_proj: &ndarray::Array3<f64>,
    w_tilde: &dyn DielectricNodes,
) -> Result<Array2<f64>, FerricError> {
    Ok(screened_rows_by(1, &[m_idx], m_proj, w_tilde)?
        .pop()
        .expect("one state in, one out"))
}

/// States per batch of [`screened_elements_rows`]: as many as give 16 column
/// blocks of the GEMM (at least one state). A function of the shape alone, so the
/// GEMMs are the same at any memory budget; the batch holds
/// `2·m_modes·max(2048, n_act)` doubles, up to a factor of two.
fn screened_batch_grid(n_act: usize, n_states: usize) -> ferric_tensors::grid::Grid {
    use ferric_core::linalg::PAR_GEMM_COL_BLOCK;
    ferric_tensors::grid::Grid::of_items(n_states, n_act, 16 * PAR_GEMM_COL_BLOCK)
}

/// The states per batch of [`screened_elements_rows`] and the pool charge of
/// one batch ([`crate::budget::screened_batch_bytes`]): the shape's
/// ([`screened_batch_grid`]), halved as a last resort until the batch fits what
/// the pool has free, or without a pool a quarter of the set or nominal budget.
/// A halved batch moves rounding and is recorded. `None` when the pool does not
/// hold one state.
fn admit_screened_batch(
    (m_modes, n_act, n_quad): (usize, usize, usize),
    n_states: usize,
) -> Option<(usize, ferric_core::memory::pool::Reservation)> {
    use ferric_core::memory::{choices, pool, resolve_numeric_budget, BudgetSource};
    const PLANE: &str = "GW screened-element batch";
    const SITE: &str = "gw-screened-batch";
    let budget = resolve_numeric_budget(None);
    let has_pool = pool::global().is_some();
    let normal = screened_batch_grid(n_act, n_states);
    let mut grid = normal;
    let charge = loop {
        let bytes = crate::budget::screened_batch_bytes(m_modes, grid.widest(), n_act, n_quad);
        if has_pool || bytes <= budget.bytes / 4 {
            // Not `try_reserve_global`: counted bytes must not move rounding.
            if let Ok(charge) = pool::reserve_global(PLANE, bytes) {
                break charge;
            }
        }
        match grid.halved() {
            Some(narrower) => grid = narrower,
            None if has_pool => return None,
            None => break pool::Reservation::inert(PLANE),
        }
    };
    let chosen = format!("{} states per product", grid.widest());
    if grid.widest() == normal.widest() {
        choices::record(SITE, chosen, budget);
    } else {
        let why = format!("{} do not fit", normal.widest());
        if has_pool && budget.source == BudgetSource::Nominal {
            choices::record_changed(SITE, chosen, budget, why);
        } else {
            choices::record_narrowed(SITE, chosen, budget, why);
        }
    }
    Some((grid.widest().max(1), charge))
}

/// `screened_elements` for the `m_proj` rows `rows` at once, one
/// `(n_act, n_nodes)` per row in order.
///
/// `V = [M[:, r, :] for r in rows]` is gathered once as one
/// `(m_modes, n_rows·n_act)` matrix, and each frequency is ONE GEMM
/// `WV_k = W̃_d(iω_k)·V` over every state's columns (column-parallel,
/// [`ferric_core::linalg::par_gemm_into`]), then
/// `W_{(r,n),k} = Σ_α V[α,(r,n)]·WV_k[α,(r,n)]` column by column, α in
/// order. So the parallelism is the GEMM's columns, not the number of
/// states; the rows are taken in batches of `screened_batch_grid` states.
///
/// Exactness: the batch stacks columns (N) only; the sums over `α` and `β`
/// are the same length either way, so a batched element and a single-state
/// one are both within the a-priori `γ_{2m}` rounding bound of the exact
/// sum (`screened_rows_match_a_compensated_reference`); the last bit can
/// differ between them, as the BLAS kernel may change with N. The batch is
/// fixed by the shape unless memory does not hold it
/// (`admit_screened_batch`), and the GEMM's fixed column blocks make it
/// independent of the thread count.
///
/// Cost: `2·n_quad·m_modes²·n_rows·n_act` FLOPs, memory one batch
/// ([`crate::budget::screened_batch_bytes`], charged to the process pool)
/// plus the result.
///
/// # Errors
/// [`FerricError::MemoryExhausted`] when the pool does not hold one state;
/// a failed read of a node on scratch disk.
pub fn screened_elements_rows(
    rows: &[usize],
    m_proj: &ndarray::Array3<f64>,
    w_tilde: &dyn DielectricNodes,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let (m_modes, n_act) = (m_proj.shape()[0], m_proj.shape()[2]);
    let shape = (m_modes, n_act, w_tilde.n_nodes());
    let (batch, _charge) = admit_screened_batch(shape, rows.len()).ok_or_else(|| {
        let one = crate::budget::screened_batch_bytes(m_modes, 1, n_act, w_tilde.n_nodes());
        FerricError::MemoryExhausted(format!(
            "GW screened elements: one state needs {one} bytes, more than the memory pool has free"
        ))
    })?;
    screened_rows_by(batch, rows, m_proj, w_tilde)
}

/// [`screened_elements_rows`] in batches of `batch` states, uncharged.
fn screened_rows_by(
    batch: usize,
    rows: &[usize],
    m_proj: &ndarray::Array3<f64>,
    w_tilde: &dyn DielectricNodes,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let (m_modes, n_act) = (m_proj.shape()[0], m_proj.shape()[2]);
    let n_quad = w_tilde.n_nodes();
    let mut out = Vec::with_capacity(rows.len());
    for chunk in rows.chunks(batch.max(1)) {
        let ncols = chunk.len() * n_act;
        let mut v = Array2::<f64>::zeros((m_modes, ncols));
        for (s, &r) in chunk.iter().enumerate() {
            v.slice_mut(ndarray::s![.., s * n_act..(s + 1) * n_act])
                .assign(&m_proj.index_axis(ndarray::Axis(1), r));
        }
        let mut w = Array2::<f64>::zeros((ncols, n_quad));
        let mut wv = Array2::<f64>::zeros((m_modes, ncols));
        let mut col = Array1::<f64>::zeros(ncols);
        for k in 0..n_quad {
            let wt = w_tilde.node(k)?;
            ferric_core::linalg::par_gemm_into(1.0, &wt.view(), &v.view(), 0.0, wv.view_mut());
            drop(wt);
            col.fill(0.0);
            for (v, wv) in v.rows().into_iter().zip(wv.rows()) {
                ndarray::Zip::from(&mut col)
                    .and(v)
                    .and(wv)
                    .for_each(|c, &a, &b| *c += a * b);
            }
            w.column_mut(k).assign(&col);
        }
        for s in 0..chunk.len() {
            out.push(
                w.slice(ndarray::s![s * n_act..(s + 1) * n_act, ..])
                    .to_owned(),
            );
        }
    }
    Ok(out)
}

/// `ln(1e6)`: where `n·ln ρ(x0)` exceeds it, [`ProductQuadrature`] uses the
/// plain Gauss–Legendre sum (see `cauchy`).
const PRODUCT_RULE_MAX_LN_GROWTH: f64 = 13.815_510_557_964_274;

/// The W quadrature seen as a Gauss–Legendre rule in `x`, for
/// [`sigma_c_at_z_product`].
///
/// `ω = u₀(1+x)/(1−x)` maps GL nodes `x_k ∈ (−1, 1)` to the PDEP
/// frequencies. `u₀` is recovered from the nodes themselves
/// (`ω(x)·ω(−x) = u₀²`, GL nodes are symmetric), so this works for every
/// scheme that is scaled Gauss–Legendre (`gauss-legendre` and `minimax`,
/// whose `u₀` is optimized per grid) and refuses anything else (the
/// Chebyshev tan-map), checked by the rule's own moments.
#[derive(Debug, Clone)]
pub struct ProductQuadrature {
    x: Vec<f64>,
    wx: Vec<f64>,
    /// Barycentric weights of the nodes (normalized, any common factor
    /// cancels).
    lam: Vec<f64>,
    u0: f64,
}

impl ProductQuadrature {
    /// From the PDEP quadrature (`pdep.quad_freqs`, `pdep.quad_weights`).
    /// `None` when the rule is not a scaled Gauss–Legendre rule.
    pub fn from_scaled_gauss_legendre(quad_freqs: &[f64], quad_weights: &[f64]) -> Option<Self> {
        let n = quad_freqs.len();
        if n < 2 || quad_weights.len() != n {
            return None;
        }
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| quad_freqs[a].total_cmp(&quad_freqs[b]));
        let w_sorted: Vec<f64> = idx.iter().map(|&k| quad_freqs[k]).collect();
        let u0 = (w_sorted[0] * w_sorted[n - 1]).sqrt();
        if !(u0.is_finite() && u0 > 0.0) {
            return None;
        }
        // x_k and the plain GL weight, in the caller's node order.
        let x: Vec<f64> = quad_freqs.iter().map(|&w| (w - u0) / (w + u0)).collect();
        let wx: Vec<f64> = x
            .iter()
            .zip(quad_weights)
            .map(|(&xk, &wk)| wk * (1.0 - xk).powi(2) / (2.0 * u0))
            .collect();
        // A Gauss–Legendre rule integrates x^j exactly on [−1, 1] for
        // j ≤ 2n − 1; checking j = 0, 1, 2, 4 refuses any other map.
        let moment = |j: i32| -> f64 { x.iter().zip(&wx).map(|(&a, &b)| b * a.powi(j)).sum() };
        let exact = |j: i32| {
            if j % 2 == 0 {
                2.0 / (j as f64 + 1.0)
            } else {
                0.0
            }
        };
        for j in [0, 1, 2, 4] {
            if j < 2 * n as i32 && (moment(j) - exact(j)).abs() > 1e-10 {
                return None;
            }
        }
        // Barycentric weights λ_k = 1/Π_{j≠k}(x_k − x_j), accumulated in logs
        // (the raw products underflow for a few hundred nodes).
        let mut lw = vec![0.0f64; n];
        let mut sg = vec![1.0f64; n];
        for k in 0..n {
            for j in 0..n {
                if j != k {
                    let d = x[k] - x[j];
                    if d == 0.0 {
                        return None;
                    }
                    lw[k] -= d.abs().ln();
                    if d < 0.0 {
                        sg[k] = -sg[k];
                    }
                }
            }
        }
        let lmax = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lam = lw
            .iter()
            .zip(&sg)
            .map(|(&l, &s)| s * (l - lmax).exp())
            .collect();
        Some(Self { x, wx, lam, u0 })
    }

    /// `P(−1)`, the interpolant of `p` at `ω = 0` (`x = −1`): the `W(i0)` the
    /// rule integrates. As a real energy crosses a propagator energy `ε_n`,
    /// the product-rule `I_n` of [`product_kernel_term`] jumps by `−P(−1)`
    /// (the logarithm's branch), where the exact integral jumps by `−W(0)`.
    /// Gauss–Legendre nodes lie inside `(−1, 1)`, so `−1` is never a node.
    pub(crate) fn value_at_zero_frequency(&self, p: &[f64]) -> f64 {
        let (mut num, mut den) = (0.0, 0.0);
        for (k, &xk) in self.x.iter().enumerate() {
            let t = self.lam[k] / (-1.0 - xk);
            num += t * p[k];
            den += t;
        }
        num / den
    }

    /// `∫₋₁¹ P(x)/(x − x0) dx` for the polynomial `P` interpolating `p` at
    /// the nodes: `P(x0)·ln((1−x0)/(−1−x0)) + Σ_k w_k (p_k − P(x0))/(x_k − x0)`,
    /// exact because the second integrand is a polynomial of degree n − 2.
    ///
    /// Far from the interval the plain Gauss–Legendre sum is used instead:
    /// for `x0` on the Bernstein ellipse of parameter `ρ` its error is
    /// `O(ρ^{−2n})`, while the barycentric interpolant loses `ρ^n` to
    /// cancellation there (its weights sum to zero), so the switch at
    /// `ρ^n = 1e6` keeps both sides below ~1e-10 relative.
    fn cauchy(&self, p: &[f64], x0: Complex64) -> Complex64 {
        if !(x0.re.is_finite() && x0.im.is_finite()) {
            return Complex64::new(0.0, 0.0);
        }
        let one = Complex64::new(1.0, 0.0);
        let r = (x0 + (x0 * x0 - one).sqrt()).norm();
        let rho = r.max(1.0 / r.max(f64::MIN_POSITIVE));
        if (self.x.len() as f64) * rho.ln() > PRODUCT_RULE_MAX_LN_GROWTH {
            return self
                .x
                .iter()
                .zip(&self.wx)
                .zip(p)
                .map(|((&xk, &wk), &pk)| Complex64::new(wk * pk, 0.0) / (xk - x0))
                .sum();
        }
        // Barycentric (second form) value of the interpolant at x0.
        let mut num = Complex64::new(0.0, 0.0);
        let mut den = Complex64::new(0.0, 0.0);
        for (k, &xk) in self.x.iter().enumerate() {
            let d = x0 - xk;
            if d.norm() == 0.0 {
                // x0 is a node (only possible for real x0, i.e. d = 0 at
                // ω = node): the log term is then infinite; never reached
                // on the continuation line, where Im x0 ≠ 0 unless ε_n = ε_F.
                return Complex64::new(f64::NAN, f64::NAN);
            }
            let t = self.lam[k] / d;
            num += t * p[k];
            den += t;
        }
        let p0 = num / den;
        if !(p0.re.is_finite() && p0.im.is_finite()) {
            // Barycentric breakdown (den underflowed): the plain rule.
            return self
                .x
                .iter()
                .zip(&self.wx)
                .zip(p)
                .map(|((&xk, &wk), &pk)| Complex64::new(wk * pk, 0.0) / (xk - x0))
                .sum();
        }
        let log_term = ((one - x0) / (-one - x0)).ln();
        let mut s = p0 * log_term;
        for (k, &xk) in self.x.iter().enumerate() {
            s += (Complex64::new(self.wx[k] * p[k], 0.0) - self.wx[k] * p0) / (xk - x0);
        }
        s
    }
}

/// Σ_c(m, z) by PRODUCT INTEGRATION of the frequency integral: same
/// quantity as [`sigma_c_at_z`], with the kernel integrated exactly against
/// the polynomial interpolant of `W_mn(iω')` through the quadrature nodes.
///
/// # Why
///
/// The kernel `a/(a² + ω'²)`, `a = z − ε_n`, peaks at `ω' = Im z` with
/// width `|Re z − ε_n|`. On the continuation line `z = ε_F + iω` that width
/// is the distance of `ε_n` from `ε_F`, which is small whenever a state sits
/// near the Fermi level: above all the PER-SPIN mid-gap `ε_F,σ` of a UKS
/// radical (OH/cc-pVDZ@PBE: β HOMO and LUMO 0.015 Ha either side of
/// `ε_F,β`). The plain Gauss–Legendre sum of [`sigma_c_at_z`] cannot
/// resolve it: against the exact Casida pole sum its worst error at the
/// Padé nodes is 0.11 Ha at 100 points and 0.02 Ha at 400, and the Padé
/// continuation turns that into QP energies that move by 0.1–2 eV with the
/// grid. Here the kernel costs nothing; the only error left is how well a
/// degree-(n−1) polynomial in `x` represents W, which is the smooth part.
///
/// # How
///
/// With `ω' = u₀(1+x)/(1−x)`, exactly
/// `a/(a² + ω'²) dω' = (i/2)·[1/(x − x₁) − 1/(x − x₂)] dx`,
/// `x₁ = (a − iu₀)/(a + iu₀)`, `x₂ = 1/x₁` (the `1/(1−x)` parts of the two
/// partial fractions cancel), and each Cauchy-type integral is done exactly
/// for the interpolant ([`ProductQuadrature`]). A frequency-independent W
/// gives `(π/2)·sgn(Re a)` exactly (the COHSEX limit) at any grid.
///
/// # Panics
///
/// A node of W on scratch disk cannot be read.
pub fn sigma_c_at_z_product(
    m_idx: usize,
    z: Complex64,
    m_proj: &ndarray::Array3<f64>,
    inv_diel_freq: &dyn DielectricNodes,
    pq: &ProductQuadrature,
    eps_act: &[f64],
) -> Complex64 {
    let w_nk =
        screened_elements(m_idx, m_proj, inv_diel_freq).expect("a node of W could not be read");
    sigma_c_product_from_screened(z, &w_nk, pq, eps_act)
}

/// [`sigma_c_at_z_product`] given the state's screened elements `w_nk`; see
/// [`sigma_c_from_screened`] for why they are passed in. Bit-identical to
/// [`sigma_c_at_z_product`].
fn sigma_c_product_from_screened(
    z: Complex64,
    w_nk: &Array2<f64>,
    pq: &ProductQuadrature,
    eps_act: &[f64],
) -> Complex64 {
    let mut sigma = Complex64::new(0.0, 0.0);
    let mut p = vec![0.0f64; w_nk.ncols()];
    for (n_idx, &eps_n) in eps_act.iter().enumerate() {
        for (k, pk) in p.iter_mut().enumerate() {
            *pk = w_nk[(n_idx, k)];
        }
        sigma += product_kernel_term(pq, &p, z - Complex64::new(eps_n, 0.0));
    }
    -Complex64::new(1.0 / std::f64::consts::PI, 0.0) * sigma
}

/// One propagator term of [`sigma_c_at_z_product`] before the `−1/π`:
/// `∫₀^∞ W(iω') a/(a² + ω'²) dω'` for `a = z − ε_n`, with `p` the screened
/// element at the quadrature nodes. Shared with the contour-deformation
/// integral `I_n(x)` ([`crate::contour`]), which is this at real `a ≠ 0`.
pub(crate) fn product_kernel_term(pq: &ProductQuadrature, p: &[f64], a: Complex64) -> Complex64 {
    let iu0 = Complex64::new(0.0, pq.u0);
    let x1 = (a - iu0) / (a + iu0);
    let x2 = Complex64::new(1.0, 0.0) / x1;
    Complex64::new(0.0, 0.5) * (pq.cauchy(p, x1) - pq.cauchy(p, x2))
}

/// The imaginary-axis frequencies ω at which [`solve_qp_for_mo`] samples
/// Σ_c(ε_F + iω) for the Padé fit, in node order (PySCF `_get_ac_idx` on
/// `{0} ∪ GL(100, u₀ = 0.5)`, see the body of [`solve_qp_for_mo_with`]).
pub(crate) fn pade_support_omegas(pade_npts: usize) -> Vec<f64> {
    let npts = if pade_npts == 0 { 18 } else { pade_npts };
    const STEP_RATIO: f64 = 2.0 / 3.0;
    let nw_eval = 100usize;
    let (leg_freqs, _leg_wts) = ferric_rpa::quadrature::gauss_legendre_nodes(nw_eval, 0.5);
    let mut eval_grid: Vec<f64> = Vec::with_capacity(nw_eval + 1);
    eval_grid.push(0.0);
    eval_grid.extend_from_slice(&leg_freqs);
    pade_node_indices(eval_grid.len(), npts, STEP_RATIO, 1)
        .into_iter()
        .map(|i| eval_grid[i])
        .collect()
}

/// Σ_c(m, z) at every `z` in `z_nodes`: [`sigma_c_at_z_product`] when
/// `product` is `Some`, [`sigma_c_at_z`] otherwise, with the state's screened
/// elements ([`screened_elements`], `n_quad` GEMMs) built ONCE rather than at
/// every node. Each value is bit-identical to the per-node call. The QP
/// solve reaches the same code through [`solve_qp_from_screened`]; this
/// wrapper stays for the per-node bit test.
#[cfg(test)]
pub(crate) fn sigma_c_at_nodes(
    m_loc: usize,
    z_nodes: &[Complex64],
    m_proj: &ndarray::Array3<f64>,
    inv_diel_freq: &dyn DielectricNodes,
    (quad_weights, quad_freqs): (&[f64], &[f64]),
    eps_prop: &[f64],
    product: Option<&ProductQuadrature>,
) -> Vec<Complex64> {
    let w_nk = screened_elements_timed(m_loc, m_proj, inv_diel_freq).expect("W in memory");
    sigma_c_at_nodes_from_screened(
        &w_nk,
        z_nodes,
        (quad_weights, quad_freqs),
        eps_prop,
        product,
    )
}

/// [`screened_rows_by`] under the QP sweep's `screened_elements` counter.
fn screened_rows_timed(
    batch: usize,
    rows: &[usize],
    m_proj: &ndarray::Array3<f64>,
    inv_diel_freq: &dyn DielectricNodes,
) -> Result<Vec<Array2<f64>>, FerricError> {
    use crate::timing::{part_end, part_start, SweepPart};
    let t = part_start();
    let w = screened_rows_by(batch, rows, m_proj, inv_diel_freq);
    part_end(SweepPart::Screened, t);
    w
}

/// [`screened_elements`] under the QP sweep's `screened_elements` counter.
pub(crate) fn screened_elements_timed(
    m_loc: usize,
    m_proj: &ndarray::Array3<f64>,
    inv_diel_freq: &dyn DielectricNodes,
) -> Result<Array2<f64>, FerricError> {
    use crate::timing::{part_end, part_start, SweepPart};
    let t = part_start();
    let w_nk = screened_elements(m_loc, m_proj, inv_diel_freq);
    part_end(SweepPart::Screened, t);
    w_nk
}

/// [`sigma_c_at_nodes`] given the state's screened elements `w_nk`
/// ([`screened_elements`], `(n_act, n_quad)`).
fn sigma_c_at_nodes_from_screened(
    w_nk: &Array2<f64>,
    z_nodes: &[Complex64],
    (quad_weights, quad_freqs): (&[f64], &[f64]),
    eps_prop: &[f64],
    product: Option<&ProductQuadrature>,
) -> Vec<Complex64> {
    use crate::timing::{part_end, part_start, SweepPart};
    let t = part_start();
    let vals = z_nodes
        .iter()
        .map(|&z| match product {
            None => sigma_c_from_screened(z, w_nk, quad_weights, quad_freqs, eps_prop),
            Some(pq) => sigma_c_product_from_screened(z, w_nk, pq, eps_prop),
        })
        .collect();
    part_end(SweepPart::NodeSums, t);
    vals
}

/// Per-MO QP solve given a fixed (m_proj, w_α(iω), quadrature, propagator-ε)
/// snapshot. Returns (ε_qp, Σ_c at ε_qp, Z, was Newton-converged).
///
/// "Converged" means the Newton iteration hit its `|step| < 1e-7` stopping
/// criterion within the 30-iteration budget. If the loop instead exits because
/// `|f'| < 1e-3` (near a Σ_c pole) or because it ran out of iterations without
/// the step shrinking below tolerance, the returned `ε_qp` is the *last
/// iterate*, not a converged root — this flag is what lets callers detect that.
///
/// Σ_c(ε_F + iω) at the Padé nodes is product-integrated
/// ([`sigma_c_at_z_product`]) whenever the W quadrature is a scaled
/// Gauss–Legendre rule, and falls back to the plain sum of [`sigma_c_at_z`]
/// otherwise. The closed-shell drivers (G0W0, evGW₀, evGW, and the MPI
/// sweep) all come through here. Measured against the exact Casida pole sum:
/// the plain sum does not converge
/// in `n_quad` for states away from the frontier (H2O/cc-pVDZ G0W0@PBE
/// HOMO−2: +136, −102, −9.7 meV from the exact-Σc QP at 40, 100, 200
/// points), the product rule is within 0.004 meV from 40 points on.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "mpi"), allow(dead_code))]
pub(crate) fn solve_qp_for_mo(
    m_loc: usize,
    eps_m_mf: f64,
    m_proj: &ndarray::Array3<f64>,
    inv_diel_freq: &dyn DielectricNodes,
    quad_weights: &[f64],
    quad_freqs: &[f64],
    eps_prop: &[f64],
    pade_npts: usize,
    newton_damp: f64,
    ef: f64,
    // Static (energy-independent) self-energy shift Σ_x − v_xc, added INSIDE the
    // QP self-consistency. Zero for HF references (Σ_x is already in ε_mf); for a
    // KS reference it is Σ_x − v_xc and is large (~−7 eV), moving the QP root by
    // several eV — so Σ_c must be evaluated at the shifted energy, not post-hoc.
    static_shift: f64,
    contour: Option<ContourChannel<'_, '_>>,
) -> Result<(f64, f64, f64, bool), FerricError> {
    solve_qp_for_mo_with(
        m_loc,
        eps_m_mf,
        m_proj,
        inv_diel_freq,
        quad_weights,
        quad_freqs,
        eps_prop,
        pade_npts,
        newton_damp,
        ef,
        static_shift,
        ProductQuadrature::from_scaled_gauss_legendre(quad_freqs, quad_weights).as_ref(),
        contour,
    )
}

/// Name the quasiparticle state in a failed continuation: an error from one
/// orbital's fit is otherwise indistinguishable from any other's.
fn name_qp_state(e: FerricError, mo_abs: usize, eps_mf: f64) -> FerricError {
    match e {
        FerricError::Convergence(m) => FerricError::Convergence(format!(
            "quasiparticle state MO {mo_abs} (eps_mf = {eps_mf:.6} Ha): {m}"
        )),
        other => other,
    }
}

/// Say so when a state's Σc is exactly zero at every sampled node: it has no
/// screened coupling at all, so its quasiparticle energy is the mean-field one
/// by construction.
fn note_zero_sigma_c(mo_abs: usize, eps_mf: f64, (sc_final, z_renorm): (f64, f64)) {
    if sc_final == 0.0 && z_renorm == 1.0 {
        eprintln!(
            "ferric-gw: MO {mo_abs} (eps_mf = {eps_mf:.6} Ha) has an identically zero \
             correlation self-energy; its quasiparticle energy is the mean-field one"
        );
    }
}

/// [`solve_qp_for_mo`] with the product-integration rule passed in (the
/// open-shell drivers build it once). `Some` samples Σ_c(ε_F + iω) at the
/// Padé nodes with [`sigma_c_at_z_product`]; `None` is the plain quadrature
/// of [`sigma_c_at_z`].
///
/// `contour` is the screen of the run's continuation (`None`: Padé for every
/// state); see [`solve_qp_from_screened`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_qp_for_mo_with(
    m_loc: usize,
    eps_m_mf: f64,
    m_proj: &ndarray::Array3<f64>,
    inv_diel_freq: &dyn DielectricNodes,
    quad_weights: &[f64],
    quad_freqs: &[f64],
    eps_prop: &[f64],
    pade_npts: usize,
    newton_damp: f64,
    ef: f64,
    static_shift: f64,
    product: Option<&ProductQuadrature>,
    contour: Option<ContourChannel<'_, '_>>,
) -> Result<(f64, f64, f64, bool), FerricError> {
    let w_nk = screened_elements_timed(m_loc, m_proj, inv_diel_freq)?;
    solve_qp_from_screened(
        &w_nk,
        QpLevel {
            eps_m_mf,
            static_shift,
        },
        (quad_weights, quad_freqs),
        eps_prop,
        (pade_npts, newton_damp, ef),
        product,
        contour.map(|c| c.state(m_proj, m_loc)),
    )
}

/// The mean-field side of state `p`'s quasiparticle equation
/// `E − ε_p − δ_p − Σ_c(E) = 0`: its mean-field energy `ε_p` and the static
/// shift `δ_p` (Σ_x − v_xc for a KS reference, zero for HF).
#[derive(Clone, Copy, Debug)]
pub(crate) struct QpLevel {
    pub(crate) eps_m_mf: f64,
    pub(crate) static_shift: f64,
}

/// [`solve_qp_for_mo_with`] given the state's screened elements `w_nk`
/// ([`screened_elements`]): everything after them. `w_nk` depends on the
/// state and on W only, so a driver whose W is fixed across an outer loop
/// (evGW₀) builds it once per state ([`ScreenedCache`]) and passes it here
/// every iteration. Bit-identical to [`solve_qp_for_mo_with`], which is this
/// function after its own `screened_elements`.
///
/// `contour` selects the continuation for this state: `None` is the
/// Thiele–Padé model below for every state
/// ([`QpContinuation::Pade`](crate::QpContinuation::Pade)); `Some` is
/// contour deformation ([`crate::contour::solve_qp_contour`]) for every
/// state under [`QpContinuation::Contour`](crate::QpContinuation::Contour),
/// and under [`QpContinuation::Hybrid`](crate::QpContinuation::Hybrid) for a
/// state outside [`crate::contour::CD_WINDOW_HA`] of `ef` or whose Padé root
/// amplifies node noise by more than [`crate::contour::CD_MAX_AMPLIFICATION`]
/// ([`crate::contour::pade_amplification`]). Both run the same Newton
/// iteration ([`qp_newton`]) and the same root scan ([`qp_root_brackets`]);
/// only Σ_c(ω) and the acceptance of a root differ. A state that keeps Padé
/// gets the bits it got before the option existed.
pub(crate) fn solve_qp_from_screened(
    w_nk: &Array2<f64>,
    level: QpLevel,
    (quad_weights, quad_freqs): (&[f64], &[f64]),
    eps_prop: &[f64],
    (pade_npts, newton_damp, ef): (usize, f64, f64),
    product: Option<&ProductQuadrature>,
    contour: Option<StateContour<'_, '_, '_>>,
) -> Result<(f64, f64, f64, bool), FerricError> {
    let QpLevel {
        eps_m_mf,
        static_shift,
    } = level;
    let by_contour = |st: StateContour<'_, '_, '_>| {
        let t = crate::timing::part_start();
        let row = crate::contour::solve_qp_contour(w_nk, st, eps_m_mf, eps_prop, static_shift);
        crate::timing::part_end(crate::timing::SweepPart::QpRoot, t);
        Ok(row)
    };
    if let Some(st) = contour {
        if st.skips_pade(eps_m_mf, ef) {
            return by_contour(st);
        }
    }
    // Padé analytic-continuation nodes, matching PySCF gw_ac.
    //
    // Σc(z) is analytic (closed-form ω-integral over the PDEP quadrature, see
    // sigma_c_at_z), so the AC nodes are INDEPENDENT of the quad_freqs used for
    // that integral — they are just where we sample Σc(iω') to fit the Padé.
    // PySCF samples on `ef + i·[0, scaled-Legendre freqs]` sub-sampled with a
    // decreasing step (_get_ac_idx: npts=18, step_ratio=2/3), NOT on a fixed
    // log grid. A bespoke log grid (0.05 → 3·ω_max, non-ef-aware) gives the
    // right answer for @HF (ε_HOMO≈ε_F ⇒ short extrapolation) but swung @PBE by
    // eV per molecule (small gap ⇒ ε_HOMO far from ε_F ⇒ long extrapolation on
    // the wrong nodes). See the gw-ks-sigma-c-offset diagnosis.
    //
    // Dense scaled-Legendre evaluation grid (u0=0.5 matches PySCF
    // _get_scaled_legendre_roots and ferric's own GW quadrature), prepended with
    // ω=0, then sub-sampled with idx_start = 1 (PySCF default) -- see
    // `pade_support_omegas`.
    let omegas = pade_support_omegas(pade_npts);
    // Sample Σ_c on the Fermi-shifted imaginary axis z = ef + iω'.
    let z_nodes: Vec<Complex64> = omegas.iter().map(|&w| Complex64::new(ef, w)).collect();
    let f_vals = sigma_c_at_nodes_from_screened(
        w_nk,
        &z_nodes,
        (quad_weights, quad_freqs),
        eps_prop,
        product,
    );
    let t_fit = crate::timing::part_start();
    let pade = PadeCF::fit(z_nodes, &f_vals)?;
    crate::timing::part_end(crate::timing::SweepPart::PadeFit, t_fit);
    let t_root = crate::timing::part_start();
    let h = 0.05;
    // false = the 30-step cap was exhausted or Σc'(ε) ≈ 1 (singular Newton
    // slope, e.g. a QP root near a pole of the Padé model) — the returned
    // ε_qp is best-effort, not a solved fixed point.
    let Ok(QpNewton {
        eps: mut eps_curr,
        z_renorm,
        converged: mut newton_converged,
    }) = qp_newton(
        |x| {
            Ok::<_, std::convert::Infallible>((
                pade.eval(Complex64::new(x, 0.0)).re,
                pade.deriv_real(x, h).re,
            ))
        },
        eps_m_mf,
        static_shift,
        newton_damp,
    );
    if !newton_converged {
        // Newton from the linearized start can wander when the QP equation has
        // several roots close together (satellite structure of Σc near the
        // QP energy: NH2/cc-pVDZ U-G0W0@UKS α HOMO, exact roots −11.81 eV with
        // Z = 0.62 and −10.09 eV with Z = 0.24). Fall back to the root with
        // the largest spectral weight -- the quasiparticle, by definition --
        // which is a property of the equation, not of where the search began.
        if let Some(x) = qp_root_by_weight(&pade, eps_m_mf, static_shift) {
            eps_curr = x;
            newton_converged = true;
        }
    }
    let sc_final = pade.eval(Complex64::new(eps_curr, 0.0)).re;
    crate::timing::part_end(crate::timing::SweepPart::QpRoot, t_root);
    if let Some(st) = contour {
        // Hybrid, inside the window: keep the Padé root only when the fit
        // does not amplify node noise past the bar.
        let a = crate::contour::pade_amplification(&pade, &f_vals, eps_curr);
        if !(a <= crate::contour::CD_MAX_AMPLIFICATION) {
            return by_contour(st);
        }
    }
    Ok((eps_curr, sc_final, z_renorm, newton_converged))
}

/// Half-width (Ha) of the window [`qp_root_by_weight`] searches, centred on
/// `ε_mf + Δ` (the QP energy without Σc). The contour search uses the same
/// window.
pub(crate) const QP_ROOT_WINDOW_HA: f64 = 1.0;
/// Samples across that window (step 5e-4 Ha, 14 meV).
const QP_ROOT_SAMPLES: usize = 4001;
/// A sign change of the QP residual counts as a root bracket only when
/// `|f|` is below this at both ends; at a pole of Σ_c it is large on both
/// sides (the same test as `scripts/validation/gen_gw.py`
/// `_qp_roots_in_window`).
const QP_ROOT_BRACKET_MAX_RESIDUAL: f64 = 0.5;

/// Result of [`qp_newton`].
pub(crate) struct QpNewton {
    /// The last Newton iterate (the root when `converged`).
    pub eps: f64,
    /// `Z = 1/(1 − Σ_c'(ε_mf))` clamped to `[0, 1.5]`, the reported
    /// renormalization factor (taken at the mean-field energy, where the
    /// linearized start uses it).
    pub z_renorm: f64,
    /// The step fell below 1e-7 Ha within 30 steps.
    pub converged: bool,
}

/// The QP Newton iteration shared by every continuation: from the
/// linearized start `ε_mf + Z·(Σ_c(ε_mf) + Δ)`, solve
/// `ε − ε_mf − Δ − Σ_c(ε) = 0` with `sigma(ε) = (Σ_c(ε), Σ_c'(ε))`, at most
/// 30 steps, stopping when `|step| < 1e-7` Ha (converged) or when
/// `|1 − Σ_c'| < 1e-3` (a singular slope near a pole of Σ_c; not converged).
/// `Δ = Σ_x − v_xc` (KS only) enters the equation alongside Σ_c (PySCF
/// `gw_ac` form `zn·(sigmaR + vk − v_mf)`); it is large for KS and moves the
/// root by eV, so Σ_c is evaluated at the shifted energy. An `Err` from
/// `sigma` ends the iteration with it.
pub(crate) fn qp_newton<E>(
    mut sigma: impl FnMut(f64) -> Result<(f64, f64), E>,
    eps_m_mf: f64,
    static_shift: f64,
    newton_damp: f64,
) -> Result<QpNewton, E> {
    let (sc_at_ref, dsig) = sigma(eps_m_mf)?;
    let z_renorm = (1.0 / (1.0 - dsig)).clamp(0.0, 1.5);
    let mut eps_curr = eps_m_mf + z_renorm * (sc_at_ref + static_shift);
    let damp = newton_damp.clamp(0.1, 1.0);
    let mut converged = false;
    for _ in 0..30 {
        let (sc, dsc) = sigma(eps_curr)?;
        // QP residual: ε − ε_mf − static_shift − Σc(ε) = 0.
        let f = eps_curr - eps_m_mf - static_shift - sc;
        let fprime = 1.0 - dsc;
        if fprime.abs() < 1e-3 {
            break;
        }
        let step = -damp * f / fprime;
        eps_curr += step;
        if step.abs() < 1e-7 {
            converged = true;
            break;
        }
    }
    Ok(QpNewton {
        eps: eps_curr,
        z_renorm,
        converged,
    })
}

/// Root brackets `(a, b, f(a), f(b))` of the QP residual `f` sampled at
/// `samples` points across `c ± QP_ROOT_WINDOW_HA`: adjacent samples where
/// `f` changes sign, both finite and below
/// [`QP_ROOT_BRACKET_MAX_RESIDUAL`] in magnitude. Roots closer together than
/// the step can be missed in pairs.
pub(crate) fn qp_root_brackets<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    c: f64,
    samples: usize,
) -> Result<Vec<(f64, f64, f64, f64)>, E> {
    let lo = c - QP_ROOT_WINDOW_HA;
    let step = 2.0 * QP_ROOT_WINDOW_HA / (samples - 1) as f64;
    let mut out = Vec::new();
    let mut x_prev = lo;
    let mut f_prev = f(lo)?;
    for i in 1..samples {
        let x = lo + step * i as f64;
        let fx = f(x)?;
        if f_prev.is_finite()
            && fx.is_finite()
            && f_prev.signum() != fx.signum()
            && f_prev.abs() < QP_ROOT_BRACKET_MAX_RESIDUAL
            && fx.abs() < QP_ROOT_BRACKET_MAX_RESIDUAL
        {
            out.push((x_prev, x, f_prev, fx));
        }
        x_prev = x;
        f_prev = fx;
    }
    Ok(out)
}

/// Bisection of a bracket from [`qp_root_brackets`] to 1e-12 Ha (at most 40
/// halvings).
pub(crate) fn bisect_root<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    (mut a, mut b, mut fa): (f64, f64, f64),
) -> Result<f64, E> {
    for _ in 0..40 {
        let m = 0.5 * (a + b);
        let fm = f(m)?;
        if fm.signum() == fa.signum() {
            a = m;
            fa = fm;
        } else {
            b = m;
        }
        if b - a < 1e-12 {
            break;
        }
    }
    Ok(0.5 * (a + b))
}

/// Every root of `f(ω) = ω − ε_mf − Δ − Re C(ω)` within
/// `ε_mf + Δ ± QP_ROOT_WINDOW_HA`, with its weight `Z = 1/(1 − C'(ω))`;
/// returns the root of largest `Z ∈ (0, 1]`, or `None` if there is none.
///
/// A sign change of `f` between two samples is a root unless it is a pole of
/// the Padé model ([`qp_root_brackets`]). The weight criterion only needs
/// the dominant root.
pub(crate) fn qp_root_by_weight(pade: &PadeCF, eps_m_mf: f64, static_shift: f64) -> Option<f64> {
    let c = eps_m_mf + static_shift;
    let f =
        |x: f64| Ok::<_, std::convert::Infallible>(x - c - pade.eval(Complex64::new(x, 0.0)).re);
    let Ok(brackets) = qp_root_brackets(f, c, QP_ROOT_SAMPLES);
    let mut best: Option<(f64, f64)> = None;
    for (a, b, fa, _) in brackets {
        let Ok(root) = bisect_root(f, (a, b, fa));
        let dsc = pade.deriv_real(root, 1e-5).re;
        let z = 1.0 / (1.0 - dsc);
        if z > 0.0 && z <= 1.0 && best.is_none_or(|(_, zb)| z > zb) {
            best = Some((root, z));
        }
    }
    best.map(|(x, _)| x)
}

/// The closed-shell real-frequency screening of `m_proj` (projected from
/// `mo_b`), with W's χ₀ energies `eps_w` (active block).
pub(crate) fn closed_shell_screening<'a>(
    m_proj: &'a ndarray::Array3<f64>,
    mo_b: &MoB,
    eps_w: &'a [f64],
) -> Result<RealFreqScreening<'a>, FerricError> {
    Ok(RealFreqScreening::closed_shell(ScreeningChannel::of(
        m_proj, mo_b, eps_w,
    )?))
}

/// Scratch one worker of a sweep holds beside the GEMM's: the contour screen's,
/// and the matrix it reads from disk when it builds its state's elements itself
/// (`uncached`).
pub(crate) fn worker_extra_bytes(
    screen: Option<&ContourScreen<'_>>,
    uncached: Option<&dyn DielectricNodes>,
) -> usize {
    crate::contour::worker_scratch_of(screen)
        .saturating_add(uncached.map_or(0, |w| w.node_buffer_bytes()))
}

/// The contour screen of a closed-shell sweep (`None` under Padé), and the
/// per-worker scratch it adds to the sweep's charge.
pub(crate) fn closed_shell_screen<'a>(
    gw_cfg: &GwConfig,
    (m_proj, mo_b, eps_w): (&'a ndarray::Array3<f64>, &MoB, &'a [f64]),
    inv_diel_freq: &dyn DielectricNodes,
    (quad_freqs, quad_weights): (&[f64], &[f64]),
) -> Result<Option<ContourScreen<'a>>, FerricError> {
    ContourScreen::for_config(
        gw_cfg,
        || closed_shell_screening(m_proj, mo_b, eps_w),
        inv_diel_freq,
        quad_freqs,
        quad_weights,
    )
}

/// Run G0W0. `vxc_diag`, if given (KS reference), is the absolute-MO-indexed
/// diagonal v_xc; the QP equation then includes Σ_x − v_xc inside the
/// self-consistency. `None` ⇒ HF reference (no shift, unchanged behavior).
#[allow(clippy::too_many_arguments)]
pub fn run_g0w0(
    mol: &Molecule,
    rhf: &ScfResult,
    mo_b: &MoB,
    v_dressed: &Array2<f64>,
    pdep: PdepRpaResult,
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&Array1<f64>>,
) -> Result<GwResult, FerricError> {
    let _ = (mol, rhf);
    let _n_act = mo_b.n_act;
    let first_act = mo_b.first_act;
    let m_modes = v_dressed.ncols();
    if pdep.eigenvalues_freq.ncols() != m_modes {
        return Err(FerricError::General(
            "pdep eigenvalues_freq mode count does not match dressed eigenpotentials".into(),
        ));
    }

    // Σ_x for all active MOs.
    let sigma_x_all = sigma_x_diag(mo_b)?;

    // Project B̃ → M[(α,m,n)] (shape M × n_act × n_act).
    let m_proj = projection(mo_b, v_dressed, gw_cfg.memory_budget_bytes)?;

    // Full per-frequency inverse-dielectric matrices W̃_d(iω_k) in the PDEP basis.
    let inv_diel_freq = pdep.inv_dielectric_freq.as_ref().ok_or_else(|| {
        FerricError::General(
            "PDEP result missing inv_dielectric_freq (GW requires the dense χ₀ path)".into(),
        )
    })?;

    let quad_freqs = pdep.quad_freqs.clone();
    let quad_weights = pdep.quad_weights.clone();

    // Fermi level: mid-gap of the active-space mean-field spectrum.
    let ef = fermi_level(&mo_b.eps_act, mo_b.n_occ_act);
    let screen = closed_shell_screen(
        gw_cfg,
        (&m_proj, mo_b, &mo_b.eps_act),
        inv_diel_freq,
        (&quad_freqs, &quad_weights),
    )?;
    let contour = screen.as_ref().map(|s| s.channel(0));

    // For each MO in qp_range, sample Σ_c on the imaginary axis at the PDEP
    // quadrature nodes, fit Padé, solve QP via Newton.
    let mo_indices: Vec<usize> = qp_range.clone().collect();
    let mut eps_qp = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_out = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_out = Array1::<f64>::zeros(mo_indices.len());
    let mut z_out = Array1::<f64>::ones(mo_indices.len());
    let mut qp_converged = vec![true; mo_indices.len()];

    // Each MO's QP solve is independent, so parallelize over the QP index;
    // per-state summation order is unchanged.
    //
    // NOT "no BLAS inside" — `solve_qp_for_mo` reaches `screened_elements`, which
    // runs a real `inv_diel_freq[k].dot(&v)` GEMM per quadrature node. This is
    // safe because `opt_in_blas_threads` (ferric-core/src/blas_threads.rs)
    // force-pins BLAS to 1 thread whenever it is called from inside a rayon
    // worker, so the nesting hazard is neutralized at runtime rather than by
    // the absence of BLAS. Stating it correctly matters: a future reader must
    // not conclude that any BLAS call added here is automatically fine — it is
    // fine only because of that specific pinning mechanism.
    //
    // Do NOT parallelize the `k` loop inside `sigma_c_at_z` to widen this: it
    // is a sequential FP accumulation (`inner += ...`, then `sigma += ...`)
    // feeding a Newton root-find that is fragile near Σc poles, so reordering
    // the summation would perturb eps_qp in a thread-count-dependent way.
    // Every state's screened elements in one batched pass (one GEMM per
    // frequency over all states' columns, `screened_elements_rows`), when
    // every state has a row and the pool holds the elements; otherwise each
    // state builds its own in the sweep (to rounding: the pool's state picks
    // the GEMM width, never the sums).
    let state_rows: Option<Vec<usize>> = mo_indices
        .iter()
        .map(|&mo_abs| {
            mo_abs
                .checked_sub(first_act)
                .and_then(|m_loc| mo_b.row_of(m_loc).ok())
        })
        .collect();
    let cache = match &state_rows {
        Some(rows) => ScreenedCache::build(
            "gw:screened_cache(G0W0, batched)",
            rows,
            &m_proj,
            inv_diel_freq,
        )?,
        None => None,
    };
    let product = ProductQuadrature::from_scaled_gauss_legendre(&quad_freqs, &quad_weights);
    let solve_one = |idx: usize, &mo_abs: &usize| {
        if mo_abs < first_act {
            return Err(FerricError::General(format!(
                "qp_mos index {mo_abs} is in the frozen-core block"
            )));
        }
        let m_loc = mo_abs - first_act;
        // Row of this state in `b_full` / `m_proj` / Σ_x (the window).
        let row = mo_b.row_of(m_loc)?;
        let eps_m = mo_b.eps_act[m_loc];

        // KS reference: shift = Σ_x − v_xc (inside the QP self-consistency).
        let shift = vxc_diag
            .map(|v| sigma_x_all[row] - v[mo_abs])
            .unwrap_or(0.0);
        let w_nk_owned;
        let w_nk = match cache.as_ref() {
            Some(c) => c.state(idx),
            None => {
                w_nk_owned = screened_elements_timed(row, &m_proj, inv_diel_freq)?;
                &w_nk_owned
            }
        };
        let (eps_qp_m, sc_final, z_renorm, converged) = solve_qp_from_screened(
            w_nk,
            QpLevel {
                eps_m_mf: eps_m,
                static_shift: shift,
            },
            (&quad_weights, &quad_freqs),
            &mo_b.eps_act,
            (gw_cfg.pade_npts, gw_cfg.qp_newton_damp, ef),
            product.as_ref(),
            contour.map(|c| c.state(&m_proj, row)),
        )
        .map_err(|e| name_qp_state(e, mo_abs, eps_m))?;
        note_zero_sigma_c(mo_abs, eps_m, (sc_final, z_renorm));
        Ok((
            eps_m,
            sigma_x_all[row],
            eps_qp_m,
            sc_final,
            z_renorm,
            converged,
        ))
    };
    // G0W0 has no downstream hard plane of its own (`m_proj` is already
    // charged and held above, and nothing else is built after this sweep), so
    // the soft gate's only job here is to decline when the scratch itself does
    // not fit. `run_evgw` passes a non-zero `downstream_hard`.
    let gate = charge_qp_sweep_scratch_n(
        m_modes,
        mo_b.n_act,
        quad_freqs.len(),
        1,
        worker_extra_bytes(
            screen.as_ref(),
            cache
                .is_none()
                .then_some(inv_diel_freq as &dyn DielectricNodes),
        ),
        0,
    );
    let qp_rows = run_qp_sweep("gw:qp_sweep(G0W0)", &mo_indices, &gate, solve_one)?;
    for (idx, &(eps_m, sx, eps_qp_m, sc_final, z_renorm, converged)) in qp_rows.iter().enumerate() {
        eps_mf[idx] = eps_m;
        sx_out[idx] = sx;
        eps_qp[idx] = eps_qp_m;
        sc_out[idx] = sc_final;
        z_out[idx] = z_renorm;
        qp_converged[idx] = converged;
    }
    warn_if_unconverged("G0W0", &mo_indices, &qp_converged);

    Ok(GwResult {
        mo_indices,
        eps_mf,
        eps_qp,
        sigma_x: sx_out,
        sigma_c: sc_out,
        z_factor: z_out,
        qp_converged,
        n_ev_iter: 0,
        outer_converged: true,
        pdep,
    })
}

/// evGW₀: eigenvalue self-consistency on G only.
///
/// Iterate: at each step k, replace ε_n in the propagator denominator by
/// the current QP estimate. W stays frozen at iteration 0 (so PDEP is not
/// re-run). Converges in a few iterations for closed-shell molecules.
///
/// `vxc_diag`, if given (KS reference), is the absolute-MO-indexed diagonal
/// v_xc — same convention as `run_g0w0`. The static shift Σ_x − v_xc for
/// each QP state is computed ONCE, before the outer eigenvalue
/// self-consistency loop starts, from the frozen mean-field `sigma_x_all`/
/// `vxc_diag` snapshot, and is held FIXED across every outer iteration: it
/// does not get recomputed as ε^QP updates. This matches `run_g0w0`'s
/// treatment of the same quantity — `vxc_diag` is a property of the
/// *starting* KS orbitals, not something that evolves with QP
/// self-consistency, so re-deriving it per outer iteration would be wrong
/// (and would just reproduce the same fixed value at extra cost, since it
/// does not depend on `eps_prop`). `None` ⇒ HF reference (no shift,
/// unchanged behavior).
#[allow(clippy::too_many_arguments)]
pub fn run_evgw0(
    mol: &Molecule,
    rhf: &ScfResult,
    mo_b: &MoB,
    v_dressed: &Array2<f64>,
    pdep: PdepRpaResult,
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&Array1<f64>>,
) -> Result<GwResult, FerricError> {
    let _ = (mol, rhf);
    run_evgw0_impl(mo_b, v_dressed, pdep, qp_range, gw_cfg, vxc_diag, true)
}

/// [`run_evgw0`]; `cache_screened = false` rebuilds every state's screened
/// elements at every outer iteration (the path before [`ScreenedCache`], and
/// the fallback when the pool declines the cache), kept so a test can hold
/// the cached loop to it bit for bit.
fn run_evgw0_impl(
    mo_b: &MoB,
    v_dressed: &Array2<f64>,
    pdep: PdepRpaResult,
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&Array1<f64>>,
    cache_screened: bool,
) -> Result<GwResult, FerricError> {
    let first_act = mo_b.first_act;
    let m_modes = v_dressed.ncols();
    if pdep.eigenvalues_freq.ncols() != m_modes {
        return Err(FerricError::General(
            "pdep eigenvalues_freq mode count does not match dressed eigenpotentials".into(),
        ));
    }
    let sigma_x_all = sigma_x_diag(mo_b)?;
    let m_proj = projection(mo_b, v_dressed, gw_cfg.memory_budget_bytes)?;
    let inv_diel_freq = pdep.inv_dielectric_freq.as_ref().ok_or_else(|| {
        FerricError::General(
            "PDEP result missing inv_dielectric_freq (GW requires the dense χ₀ path)".into(),
        )
    })?;

    let quad_freqs = pdep.quad_freqs.clone();
    let quad_weights = pdep.quad_weights.clone();

    let ef = fermi_level(&mo_b.eps_act, mo_b.n_occ_act);

    let mo_indices: Vec<usize> = qp_range.clone().collect();
    let mut eps_qp = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_out = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_out = Array1::<f64>::zeros(mo_indices.len());
    let mut z_out = Array1::<f64>::ones(mo_indices.len());
    let mut qp_converged = vec![true; mo_indices.len()];
    // KS static shift Σ_x − v_xc, one value per QP MO. Computed ONCE here
    // (outside/before the outer self-consistency loop below) from the fixed
    // mean-field sigma_x_all/vxc_diag — see the doc comment on this function
    // for why it must NOT be recomputed per outer iteration.
    // Each state's row in `b_full` / `m_proj` / Σ_x (the window).
    let state_rows: Vec<usize> = mo_indices
        .iter()
        .map(|&mo_abs| mo_b.row_of(mo_abs - first_act))
        .collect::<Result<_, _>>()?;
    let static_shifts: Vec<f64> = mo_indices
        .iter()
        .zip(&state_rows)
        .map(|(&mo_abs, &row)| {
            vxc_diag
                .map(|v| sigma_x_all[row] - v[mo_abs])
                .unwrap_or(0.0)
        })
        .collect();
    for (idx, &mo_abs) in mo_indices.iter().enumerate() {
        let m_loc = mo_abs - first_act;
        eps_mf[idx] = mo_b.eps_act[m_loc];
        sx_out[idx] = sigma_x_all[state_rows[idx]];
        eps_qp[idx] = eps_mf[idx];
    }

    // W is fixed for the whole loop: each state's screened elements are
    // built once here (`ScreenedCache`), or every iteration when the pool
    // declines the cache.
    let cache = if cache_screened && gw_cfg.max_ev_iter > 0 {
        ScreenedCache::build(
            "gw:screened_cache(evGW0, built once)",
            &state_rows,
            &m_proj,
            inv_diel_freq,
        )?
    } else {
        None
    };
    let product = ProductQuadrature::from_scaled_gauss_legendre(&quad_freqs, &quad_weights);
    // W is frozen at the mean-field energies for evGW₀.
    let screen = closed_shell_screen(
        gw_cfg,
        (&m_proj, mo_b, &mo_b.eps_act),
        inv_diel_freq,
        (&quad_freqs, &quad_weights),
    )?;
    let contour = screen.as_ref().map(|s| s.channel(0));

    // Outer loop.
    let mut eps_prop = mo_b.eps_act.clone();
    let mut iter_done = 0usize;
    let mut outer_converged = gw_cfg.max_ev_iter == 0;
    for it in 0..gw_cfg.max_ev_iter {
        let mut max_dev = 0.0_f64;
        // First update eps_prop using the *previous* QP energies.
        for (idx, &mo_abs) in mo_indices.iter().enumerate() {
            let m_loc = mo_abs - first_act;
            eps_prop[m_loc] = eps_qp[idx];
        }
        // eps_prop is a frozen snapshot for this iteration (Jacobi-style
        // update), so each QP state's solve is independent — parallelize.
        let solve_one = |idx: usize, &mo_abs: &usize| {
            let m_loc = mo_abs - first_act;
            let shift = static_shifts[idx];
            let eps_m_mf = mo_b.eps_act[m_loc];
            let w_nk_owned;
            let w_nk = match cache.as_ref() {
                Some(c) => c.state(idx),
                None => {
                    w_nk_owned = screened_elements_timed(state_rows[idx], &m_proj, inv_diel_freq)?;
                    &w_nk_owned
                }
            };
            solve_qp_from_screened(
                w_nk,
                QpLevel {
                    eps_m_mf,
                    static_shift: shift,
                },
                (&quad_weights, &quad_freqs),
                &eps_prop,
                (gw_cfg.pade_npts, gw_cfg.qp_newton_damp, ef),
                product.as_ref(),
                contour.map(|c| c.state(&m_proj, state_rows[idx])),
            )
            .map_err(|e| match e {
                // Name the state: a failed continuation of one orbital is
                // otherwise indistinguishable from any other.
                FerricError::Convergence(m) => FerricError::Convergence(format!(
                    "quasiparticle state MO {mo_abs} (eps_mf = {eps_m_mf:.6} Ha, \
                     max |W_nk| = {:.3e}): {m}",
                    w_nk.iter().fold(0.0_f64, |a, &x| a.max(x.abs()))
                )),
                other => other,
            })
        };
        // evGW0 keeps ONE `m_proj` for the whole outer loop (W is frozen --
        // that is what distinguishes evGW0 from evGW), so like G0W0 there is
        // no downstream hard plane for the scratch to starve. The charge is
        // taken and released PER ITERATION, which is the point of the RAII
        // guard: an 80-iteration loop must not exhaust the pool on scratch
        // that was freed at the end of iteration two. With the cache, a
        // worker builds no screened elements, so its scratch has no GEMM part.
        let sweep_modes = if cache.is_some() { 0 } else { m_modes };
        let gate = charge_qp_sweep_scratch_n(
            sweep_modes,
            mo_b.n_act,
            quad_freqs.len(),
            1,
            worker_extra_bytes(
                screen.as_ref(),
                cache
                    .is_none()
                    .then_some(inv_diel_freq as &dyn DielectricNodes),
            ),
            0,
        );
        let qp_new: Vec<(f64, f64, f64, bool)> = run_qp_sweep(
            "gw:qp_sweep(evGW0 iteration)",
            &mo_indices,
            &gate,
            solve_one,
        )?;
        for (idx, &(eps_new, sc_new, z_new, converged)) in qp_new.iter().enumerate() {
            max_dev = max_dev.max((eps_new - eps_qp[idx]).abs());
            eps_qp[idx] = eps_new;
            sc_out[idx] = sc_new;
            z_out[idx] = z_new;
            qp_converged[idx] = converged;
        }
        iter_done = it + 1;
        // Live per-iteration progress (see RhfConfig.verbose's doc for the
        // full rationale). STDOUT, opt-in via `gw_cfg.verbose`.
        if gw_cfg.verbose {
            println!(
                "evGW0 iter={it:4}  max|d_eps_qp|={max_dev:.3e}  ev_conv_thresh={:.3e}",
                gw_cfg.ev_conv_thresh
            );
        }
        if max_dev < gw_cfg.ev_conv_thresh {
            outer_converged = true;
            break;
        }
    }
    crate::timing::outer_iterations("gw:evGW0", iter_done, outer_converged);
    warn_if_unconverged("evGW0", &mo_indices, &qp_converged);
    if !outer_converged {
        eprintln!(
            "ferric-gw WARNING: evGW0 outer loop did not converge within max_ev_iter={} \
             (ev_conv_thresh={:.3e}); returned energies are the last iterate, not \
             self-consistent.",
            gw_cfg.max_ev_iter, gw_cfg.ev_conv_thresh
        );
    }

    Ok(GwResult {
        mo_indices,
        eps_mf,
        eps_qp,
        sigma_x: sx_out,
        sigma_c: sc_out,
        z_factor: z_out,
        qp_converged,
        n_ev_iter: iter_done,
        outer_converged,
        pdep,
    })
}

/// evGW: eigenvalue self-consistency on G *and* W.
///
/// Outer loop re-runs PDEP-RPA with QP-shifted ε's on every iteration.
/// Inside each PDEP rebuild we override the occupied/virtual orbital
/// energies in the χ₀ denominators using the current QP estimates for the
/// QP block and the mean-field ε's elsewhere.
///
/// **Spike note**: the cleanest way to override the ε's used by PDEP is
/// to shift the RHF eigenvalue vector before re-calling `run_pdep_rpa`.
/// We mutate a `ScfResult` clone so it presents the QP-shifted ε's. All
/// other RHF data (orbitals, density, energy) stays.
///
/// `vxc_diag`, if given (KS reference), is the absolute-MO-indexed diagonal
/// v_xc — same convention as `run_g0w0`/`run_evgw0`. The static shift
/// Σ_x − v_xc for each QP state is computed ONCE, before the outer G+W
/// self-consistency loop, from the frozen mean-field `sigma_x_all`/
/// `vxc_diag` snapshot, and held FIXED across every outer iteration (which
/// here also rebuilds W via a fresh PDEP-RPA run) — it is never recomputed
/// from the QP-shifted propagator. `vxc_diag` is a property of the
/// *starting* KS orbitals, not of the evolving QP/W self-consistency, so
/// this matches `run_g0w0`/`run_evgw0`'s treatment. `None` ⇒ HF reference
/// (no shift, unchanged behavior).
#[allow(clippy::too_many_arguments)]
pub fn run_evgw(
    mol: &Molecule,
    obs: &ferric_integrals::basis_bridge::PreparedBasis,
    dfbs: &ferric_integrals::basis_bridge::PreparedBasis,
    op: ferric_integrals::operator::Operator,
    rhf: &ScfResult,
    pdep_cfg: &ferric_rpa::config::PdepRpaConfig,
    mo_b: &mut MoB,
    (pdep0, stack0): (PdepRpaResult, crate::budget::StackCharge),
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&Array1<f64>>,
) -> Result<GwResult, FerricError> {
    // We rebuild PDEP from a *modified* ScfResult that has QP-shifted
    // eigenvalues for the QP block. mo_b.eps_act stays as the original
    // MF eigenvalues — only the PDEP χ₀ denominators see the shifted ε's.
    let mut shifted_rhf = rhf.clone();
    let mut current_pdep = pdep0;
    let mut stack = stack0;
    // Each iteration's modes; at full rank `mo_b` is rotated to them in place.
    let mut current_v_dressed =
        w_pdep::redress_eigenpotentials(&mo_b.v_inv_sqrt, &current_pdep.eigenpotentials)?;
    let mut modes = crate::budget::count_modes(&current_v_dressed);

    let mo_indices: Vec<usize> = qp_range.clone().collect();
    let mut eps_qp = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_out = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_out = Array1::<f64>::zeros(mo_indices.len());
    let mut z_out = Array1::<f64>::ones(mo_indices.len());
    let mut qp_converged = vec![true; mo_indices.len()];

    let first_act = mo_b.first_act;
    let sigma_x_all = sigma_x_diag(mo_b)?;
    let ef = fermi_level(&mo_b.eps_act, mo_b.n_occ_act);
    // KS static shift Σ_x − v_xc, one value per QP MO. Computed ONCE here
    // (outside/before the outer G+W self-consistency loop below) from the
    // fixed mean-field sigma_x_all/vxc_diag — see the doc comment on this
    // function for why it must NOT be recomputed per outer iteration.
    // Each state's row in `b_full` / `m_proj` / Σ_x (the window).
    let state_rows: Vec<usize> = mo_indices
        .iter()
        .map(|&mo_abs| mo_b.row_of(mo_abs - first_act))
        .collect::<Result<_, _>>()?;
    let static_shifts: Vec<f64> = mo_indices
        .iter()
        .zip(&state_rows)
        .map(|(&mo_abs, &row)| {
            vxc_diag
                .map(|v| sigma_x_all[row] - v[mo_abs])
                .unwrap_or(0.0)
        })
        .collect();
    for (idx, &mo_abs) in mo_indices.iter().enumerate() {
        let m_loc = mo_abs - first_act;
        eps_mf[idx] = mo_b.eps_act[m_loc];
        sx_out[idx] = sigma_x_all[state_rows[idx]];
        eps_qp[idx] = eps_mf[idx];
    }
    let mut iter_done = 0usize;
    let mut outer_converged = false;
    for it in 0..gw_cfg.max_ev_iter {
        // Update shifted_rhf.eps_alpha by overlaying QP energies for the
        // QP block (in absolute MO indices).
        for (idx, &mo_abs) in mo_indices.iter().enumerate() {
            shifted_rhf.eps_alpha[mo_abs] = eps_qp[idx];
        }
        // Rebuild PDEP on iterations > 0.
        if it > 0 {
            // Free the old stack, its vectors and their charges BEFORE the
            // rebuild allocates the new ones: holding both doubles the stack's
            // peak.
            crate::budget::free_screening(&mut current_pdep, stack);
            drop(std::mem::take(&mut current_v_dressed));
            modes.release_now();
            let t = crate::timing::Stage::start("gw:evGW:pdep_rebuild");
            current_pdep = ferric_rpa::run_pdep_rpa(mol, obs, dfbs, op, &shifted_rhf, pdep_cfg)?;
            t.end();
            let m_modes = current_pdep.eigenpotentials.ncols();
            crate::budget::make_room(
                &mut current_pdep,
                (
                    crate::budget::mo_b_bytes(mo_b)
                        .saturating_add(crate::budget::factor_bytes(mo_b.naux)),
                    crate::budget::projection_bytes(mo_b, m_modes)
                        .saturating_add(crate::budget::mode_bytes(mo_b.naux, m_modes)),
                ),
                gw_cfg.memory_budget_bytes,
            )?;
            stack = crate::budget::StackCharge::of(&current_pdep)?;
            let t = crate::timing::Stage::start("gw:redress");
            current_v_dressed =
                w_pdep::redress_eigenpotentials(&mo_b.v_inv_sqrt, &current_pdep.eigenpotentials)?;
            modes = crate::budget::count_modes(&current_v_dressed);
            t.end();
        }
        mo_b.rotate_to(&current_v_dressed)?;
        let mo_b = &*mo_b;
        let m_proj = projection(
            mo_b,
            &current_v_dressed,
            stack.beside(gw_cfg.memory_budget_bytes),
        )?;
        let inv_diel_freq = current_pdep.inv_dielectric_freq.as_ref().ok_or_else(|| {
            FerricError::General(
                "PDEP result missing inv_dielectric_freq (GW requires the dense χ₀ path)".into(),
            )
        })?;

        // For the propagator denominator we also use QP-shifted ε's
        // (consistent with the rebuilt W).
        let mut eps_prop = mo_b.eps_act.clone();
        for (idx, &mo_abs) in mo_indices.iter().enumerate() {
            let m_loc = mo_abs - first_act;
            eps_prop[m_loc] = eps_qp[idx];
        }
        let mut max_dev = 0.0_f64;
        // W was rebuilt from the same QP-shifted energies as the propagator.
        let screen = closed_shell_screen(
            gw_cfg,
            (&m_proj, mo_b, &eps_prop),
            inv_diel_freq,
            (&current_pdep.quad_freqs, &current_pdep.quad_weights),
        )?;
        let contour = screen.as_ref().map(|s| s.channel(0));
        // This iteration's screened elements of every state in one batched
        // pass (`screened_elements_rows`), or per state in the sweep when
        // the pool declines them (to rounding, as in G0W0).
        let cache = ScreenedCache::build(
            "gw:screened_cache(evGW, per iteration)",
            &state_rows,
            &m_proj,
            inv_diel_freq,
        )?;
        let product = ProductQuadrature::from_scaled_gauss_legendre(
            &current_pdep.quad_freqs,
            &current_pdep.quad_weights,
        );
        // Frozen (m_proj, W, eps_prop) snapshot ⇒ independent per-state solves.
        let solve_one = |idx: usize, &mo_abs: &usize| {
            let m_loc = mo_abs - first_act;
            let shift = static_shifts[idx];
            let w_nk_owned;
            let w_nk = match cache.as_ref() {
                Some(c) => c.state(idx),
                None => {
                    w_nk_owned = screened_elements_timed(state_rows[idx], &m_proj, inv_diel_freq)?;
                    &w_nk_owned
                }
            };
            solve_qp_from_screened(
                w_nk,
                QpLevel {
                    eps_m_mf: mo_b.eps_act[m_loc],
                    static_shift: shift,
                },
                (&current_pdep.quad_weights, &current_pdep.quad_freqs),
                &eps_prop,
                (gw_cfg.pade_npts, gw_cfg.qp_newton_damp, ef),
                product.as_ref(),
                contour.map(|c| c.state(&m_proj, state_rows[idx])),
            )
        };
        // `downstream_hard = 0` here, and that is a claim about SCOPE, not an
        // omission. evGW's mandatory planes for the NEXT outer iteration --
        // the rebuilt PDEP and the rebuilt `m_proj` -- are allocated after
        // `m_proj` and this scratch have both gone out of scope at the end of
        // this loop body, so they are not co-resident with the scratch and
        // reserving headroom for them here would refuse a job that fits.
        // Within THIS iteration, `m_proj` was charged above (hard) and is
        // already outstanding, so `available_bytes()` already reflects it.
        let gate = charge_qp_sweep_scratch_n(
            current_v_dressed.ncols(),
            mo_b.n_act,
            current_pdep.quad_freqs.len(),
            1,
            worker_extra_bytes(
                screen.as_ref(),
                cache
                    .is_none()
                    .then_some(inv_diel_freq as &dyn DielectricNodes),
            ),
            0,
        );
        let qp_new: Vec<(f64, f64, f64, bool)> =
            run_qp_sweep("gw:qp_sweep(evGW iteration)", &mo_indices, &gate, solve_one)?;
        for (idx, &(eps_new, sc_new, z_new, converged)) in qp_new.iter().enumerate() {
            max_dev = max_dev.max((eps_new - eps_qp[idx]).abs());
            eps_qp[idx] = eps_new;
            sc_out[idx] = sc_new;
            z_out[idx] = z_new;
            qp_converged[idx] = converged;
        }
        iter_done = it + 1;
        // Live per-iteration progress (see RhfConfig.verbose's doc for the
        // full rationale). STDOUT, opt-in via `gw_cfg.verbose`.
        if gw_cfg.verbose {
            println!(
                "evGW  iter={it:4}  max|d_eps_qp|={max_dev:.3e}  ev_conv_thresh={:.3e}",
                gw_cfg.ev_conv_thresh
            );
        }
        if max_dev < gw_cfg.ev_conv_thresh && it > 0 {
            outer_converged = true;
            break;
        }
    }
    crate::timing::outer_iterations("gw:evGW", iter_done, outer_converged);
    warn_if_unconverged("evGW", &mo_indices, &qp_converged);
    if !outer_converged {
        eprintln!(
            "ferric-gw WARNING: evGW outer loop did not converge within max_ev_iter={} \
             (ev_conv_thresh={:.3e}); returned energies (and W) are the last iterate, \
             not self-consistent.",
            gw_cfg.max_ev_iter, gw_cfg.ev_conv_thresh
        );
    }

    Ok(GwResult {
        mo_indices,
        eps_mf,
        eps_qp,
        sigma_x: sx_out,
        sigma_c: sc_out,
        z_factor: z_out,
        qp_converged,
        n_ev_iter: iter_done,
        outer_converged,
        pdep: current_pdep,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The batched screened elements (one GEMM per frequency over every
    /// state's columns, several column blocks wide) and the single-state
    /// ones are both within the a-priori rounding bound of a compensated
    /// reference sum `Σ_αβ M_α W_αβ M_β`, element by element; and the batch
    /// is the same at 1 and 4 threads (fixed column blocks).
    #[test]
    fn screened_rows_match_a_compensated_reference() {
        use ferric_core::linalg::{compensated_sum_with_abs, contraction_tolerance};
        let (m_modes, n_states, n_act, n_quad) = (97, 6, 53, 4);
        let mut x = 7u64;
        let mut next = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let m_proj = ndarray::Array3::from_shape_fn((m_modes, n_states, n_act), |_| next());
        let w_tilde: Vec<Array2<f64>> = (0..n_quad)
            .map(|_| {
                let a = Array2::from_shape_fn((m_modes, m_modes), |_| next());
                &a + &a.t()
            })
            .collect();
        let rows = [4usize, 0, 5, 2, 1];
        assert!(rows.len() * n_act > ferric_core::linalg::PAR_GEMM_COL_BLOCK);
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| screened_elements_rows(&rows, &m_proj, &w_tilde).unwrap())
        };
        let batched = at(4);
        let bits = |v: &[Array2<f64>]| {
            v.iter()
                .flat_map(|a| a.iter().map(|x| x.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(&batched),
            bits(&at(1)),
            "batch depends on the thread count"
        );
        let mut worst = 0.0_f64;
        for (b, &r) in batched.iter().zip(&rows) {
            let one = screened_elements(r, &m_proj, &w_tilde).unwrap();
            assert_eq!(b.dim(), (n_act, n_quad));
            for n in 0..n_act {
                for (k, w) in w_tilde.iter().enumerate() {
                    let (exact, abs) = compensated_sum_with_abs((0..m_modes).flat_map(|al| {
                        let mp = &m_proj;
                        (0..m_modes).map(move |be| mp[(al, r, n)] * w[(al, be)] * mp[(be, r, n)])
                    }));
                    let tol = contraction_tolerance(2 * m_modes, 2, abs);
                    for (got, what) in [(b[(n, k)], "batched"), (one[(n, k)], "single")] {
                        let err = (got - exact).abs();
                        assert!(err <= tol, "row {r} n {n} k {k} {what}: {err:e} > {tol:e}");
                        worst = worst.max(err / tol);
                    }
                }
            }
        }
        assert!(worst > 0.0, "vacuous: every element exact");
    }

    #[test]
    fn pade_node_indices_matches_pyscf_get_ac_idx() {
        // Reference values from PySCF gw_ac._get_ac_idx (npts=18, step_ratio=2/3,
        // idx_start=1), the convention this ports. Computed against the local
        // pyscf checkout — see the fix commit message.
        let got = pade_node_indices(101, 18, 2.0 / 3.0, 1);
        let expect = vec![
            1, 8, 14, 20, 27, 33, 39, 44, 50, 56, 61, 66, 72, 77, 81, 86, 91, 95,
        ];
        assert_eq!(
            got, expect,
            "must reproduce PySCF _get_ac_idx(101,18,2/3,1)"
        );

        let got2 = pade_node_indices(50, 18, 2.0 / 3.0, 1);
        let expect2 = vec![
            1, 4, 7, 11, 14, 17, 20, 23, 25, 28, 31, 33, 36, 38, 41, 43, 45, 48,
        ];
        assert_eq!(
            got2, expect2,
            "must reproduce PySCF _get_ac_idx(50,18,2/3,1)"
        );

        // Degenerate guard: nw <= npts falls back to all indices (ascending).
        assert_eq!(
            pade_node_indices(10, 18, 2.0 / 3.0, 1),
            (0..10).collect::<Vec<_>>()
        );
    }

    /// Reference scalar implementation of sigma_c_at_z (the pre-BLAS3 loop nest),
    /// kept in the test module to pin the optimized version's numerics.
    fn sigma_c_at_z_scalar_ref(
        m_idx: usize,
        z: Complex64,
        m_proj: &ndarray::Array3<f64>,
        inv_diel_freq: &[Array2<f64>],
        quad_weights: &[f64],
        quad_freqs: &[f64],
        eps_act: &[f64],
    ) -> Complex64 {
        let m_modes = m_proj.shape()[0];
        let n_quad = quad_freqs.len();
        let n_act = eps_act.len();
        let mut sigma = Complex64::new(0.0, 0.0);
        for n_idx in 0..n_act {
            let diff = z - Complex64::new(eps_act[n_idx], 0.0);
            let mut inner = Complex64::new(0.0, 0.0);
            for k in 0..n_quad {
                let omk = quad_freqs[k];
                let den = diff * diff + Complex64::new(omk * omk, 0.0);
                let wd = &inv_diel_freq[k];
                let mut w_mn = 0.0_f64;
                for a in 0..m_modes {
                    let ma = m_proj[(a, m_idx, n_idx)];
                    let mut row = 0.0_f64;
                    for b in 0..m_modes {
                        row += wd[(a, b)] * m_proj[(b, m_idx, n_idx)];
                    }
                    w_mn += ma * row;
                }
                inner += Complex64::new(quad_weights[k] * w_mn, 0.0) / den;
            }
            sigma += diff * inner;
        }
        -Complex64::new(1.0 / std::f64::consts::PI, 0.0) * sigma
    }

    #[test]
    fn sigma_c_blas3_matches_scalar_reference() {
        // The BLAS3 rewrite reorders the α,β summation (GEMM vs nested scalar),
        // so it agrees with the reference to machine precision, not bit-identically.
        // Use a non-trivial, dense, non-symmetric-in-(m,n) m_proj and a symmetric
        // inv_diel to exercise every path.
        let m_modes = 7;
        let n_act = 5;
        let n_quad = 4;
        // Deterministic pseudo-random fill (no rng dep): a cheap LCG-ish hash.
        let val = |i: usize| ((i.wrapping_mul(2654435761) % 1000) as f64) / 500.0 - 1.0;
        let mut m_proj = ndarray::Array3::<f64>::zeros((m_modes, n_act, n_act));
        let mut c = 0usize;
        for a in 0..m_modes {
            for m in 0..n_act {
                for n in 0..n_act {
                    m_proj[(a, m, n)] = val(c);
                    c += 1;
                }
            }
        }
        // Symmetric inv-dielectric matrices per frequency (W̃_d is symmetric).
        let mut inv_diel_freq = Vec::new();
        for _k in 0..n_quad {
            let mut d = Array2::<f64>::zeros((m_modes, m_modes));
            for a in 0..m_modes {
                for b in a..m_modes {
                    let x = val(c);
                    c += 1;
                    d[(a, b)] = x;
                    d[(b, a)] = x;
                }
            }
            inv_diel_freq.push(d);
        }
        let quad_freqs: Vec<f64> = (0..n_quad).map(|k| 0.2 + 0.3 * k as f64).collect();
        let quad_weights: Vec<f64> = (0..n_quad).map(|k| 1.0 / (k as f64 + 1.0)).collect();
        let eps_act: Vec<f64> = (0..n_act).map(|n| -0.6 + 0.25 * n as f64).collect();

        for &m_idx in &[0usize, 2, 4] {
            for &z in &[
                Complex64::new(0.1, 0.4),
                Complex64::new(-0.3, 0.0),
                Complex64::new(0.05, 1.2),
            ] {
                let got = sigma_c_at_z(
                    m_idx,
                    z,
                    &m_proj,
                    &inv_diel_freq,
                    &quad_weights,
                    &quad_freqs,
                    &eps_act,
                );
                let want = sigma_c_at_z_scalar_ref(
                    m_idx,
                    z,
                    &m_proj,
                    &inv_diel_freq,
                    &quad_weights,
                    &quad_freqs,
                    &eps_act,
                );
                assert!(
                    (got.re - want.re).abs() < 1e-12 && (got.im - want.im).abs() < 1e-12,
                    "m_idx={m_idx} z={z}: BLAS3 {got} vs scalar {want}"
                );
            }
        }
    }

    #[test]
    fn qp_newton_converges_for_a_mild_self_energy() {
        // Small screened-exchange weight ⇒ Σc is a gentle, well-behaved
        // function near ε_mf ⇒ Newton should converge well within budget.
        let eps_act = vec![-0.5_f64, 0.3_f64];
        let mut m_proj = ndarray::Array3::<f64>::zeros((1, 2, 2));
        m_proj[(0, 0, 1)] = 1.0;
        m_proj[(0, 1, 0)] = 1.0;
        let quad_freqs = vec![0.5_f64];
        let quad_weights = vec![1.0_f64];
        let mut d = Array2::<f64>::zeros((1, 1));
        d[(0, 0)] = 0.05; // mild coupling
        let inv_diel_freq = vec![d];
        let ef = fermi_level(&eps_act, 1);

        let (eps_qp, _sc, _z, converged) = solve_qp_for_mo(
            0,
            eps_act[0],
            &m_proj,
            &inv_diel_freq,
            &quad_weights,
            &quad_freqs,
            &eps_act,
            0,
            1.0,
            ef,
            0.0,
            None,
        )
        .expect("well-conditioned Padé fit must not error");
        assert!(
            converged,
            "expected Newton to converge for a mild self-energy"
        );
        assert!(eps_qp.is_finite());
    }

    #[test]
    fn qp_newton_flags_nonconvergence_when_iteration_budget_exhausted() {
        // Drive the fixed 30-iteration Newton budget to exhaustion — the
        // "max_iter=1"-style probe requested by the TD-CONV brief. The Newton
        // loop has no external max_iter knob, but its per-step damping is the
        // public `qp_newton_damp` config. At the clamp minimum (0.1) each
        // damped step removes only 10% of the remaining distance to the root,
        // so the distance shrinks by at most 0.9 per iteration: starting more
        // than ~1e-4 from the root, |step| = 0.1·dist ≥ 0.1·1e-4·0.9³⁰ ≈ 4e-7
        // > 1e-7 on every one of the 30 passes — the `|step| < 1e-7` success
        // criterion is unreachable within budget, deterministically.
        //
        // A moderate coupling (d = 0.5, Σc(ε_mf) ≈ 0.14 Ha with curvature)
        // guarantees the Z-linearized starting guess is displaced well beyond
        // 1e-4 from the self-consistent root.
        let eps_act = vec![-0.5_f64, 0.3_f64];
        let mut m_proj = ndarray::Array3::<f64>::zeros((1, 2, 2));
        m_proj[(0, 0, 1)] = 1.0;
        m_proj[(0, 1, 0)] = 1.0;
        let quad_freqs = vec![0.5_f64];
        let quad_weights = vec![1.0_f64];
        let mut d = Array2::<f64>::zeros((1, 1));
        d[(0, 0)] = 0.5; // moderate coupling: sizeable, curved Σc
        let inv_diel_freq = vec![d];
        let ef = fermi_level(&eps_act, 1);

        // pade_npts = 8 (NOT 0): with a single quadrature node, npts=0 would
        // collapse to a 1-point Padé — a *constant* Σc model whose linearized
        // start is exactly the root (Z=1), converging in zero steps. Eight
        // support points give the model genuine curvature so the linearized
        // start is displaced ~1e-3 from the self-consistent root.
        let (eps_qp, _sc, _z, converged) = solve_qp_for_mo(
            0,
            eps_act[0],
            &m_proj,
            &inv_diel_freq,
            &quad_weights,
            &quad_freqs,
            &eps_act,
            8,
            0.1, // qp_newton_damp at clamp minimum
            ef,
            0.0,
            None,
        )
        .expect("well-conditioned Padé fit must not error");
        // The damped Newton exhausts its budget; the largest-weight fallback
        // (`qp_root_by_weight`) finds no root with Z in (0, 1] in this toy
        // 8-node Padé model (measured), so the flag must stay false: an
        // unsolved state is still reported as unsolved.
        assert!(
            !converged,
            "expected the heavily-damped Newton to exhaust its 30-iteration budget \
             without meeting |step| < 1e-7 (got apparently-converged eps_qp={eps_qp})"
        );
        assert!(eps_qp.is_finite());

        // Same system, undamped: must converge — proves the flag tracks the
        // solve outcome and not the system construction.
        let (_e_full, _s, _z2, converged_full) = solve_qp_for_mo(
            0,
            eps_act[0],
            &m_proj,
            &inv_diel_freq,
            &quad_weights,
            &quad_freqs,
            &eps_act,
            8,
            1.0,
            ef,
            0.0,
            None,
        )
        .expect("well-conditioned Padé fit must not error");
        assert!(
            converged_full,
            "undamped Newton on the same system must converge"
        );
    }

    /// `qp_root_by_weight` picks the root of LARGEST weight, not the nearest:
    /// a two-pole Σc model whose QP equation has three roots, the one nearest
    /// ε_mf a weak satellite next to a pole (−0.4954, Z 0.05), the
    /// quasiparticle further away (−0.4211, Z 0.73), and a second satellite
    /// (−0.7736, Z 0.21).
    #[test]
    fn qp_root_by_weight_prefers_the_quasiparticle_over_a_satellite() {
        // Σc(ω) = s1/(ω − p1) + s2/(ω − p2), continued exactly by a Thiele
        // fraction from enough imaginary-axis nodes ([1/2] needs 4).
        let (s1, p1, s2, p2) = (0.02_f64, -0.70_f64, 0.0005_f64, -0.49_f64);
        let sig = |z: Complex64| s1 / (z - p1) + s2 / (z - p2);
        let z: Vec<Complex64> = [0.05, 0.3, 1.0, 4.0]
            .iter()
            .map(|&w| Complex64::new(-0.3, w))
            .collect();
        let f: Vec<Complex64> = z.iter().map(|&zz| sig(zz)).collect();
        let pade = PadeCF::fit(z, &f).unwrap();
        let e0 = -0.5;
        let x = qp_root_by_weight(&pade, e0, 0.0).expect("a root");
        let g = |w: f64| w - e0 - sig(Complex64::new(w, 0.0)).re;
        let dz = |w: f64| {
            let h = 1e-6;
            let d = (sig(Complex64::new(w + h, 0.0)).re - sig(Complex64::new(w - h, 0.0)).re)
                / (2.0 * h);
            1.0 / (1.0 - d)
        };
        assert!(g(x).abs() < 1e-9, "not a root: f({x}) = {}", g(x));
        // Every other root found by a dense scan has a smaller weight.
        let mut others = Vec::new();
        let mut prev = (-1.5_f64, g(-1.5));
        for i in 1..200_001 {
            let w = -1.5 + 2.0 * i as f64 / 200_000.0;
            let gw = g(w);
            if prev.1.signum() != gw.signum() && prev.1.abs() < 0.5 && gw.abs() < 0.5 {
                others.push(0.5 * (prev.0 + w));
            }
            prev = (w, gw);
        }
        assert_eq!(others.len(), 3, "fixture lost a root: {others:?}");
        for r in others.iter().filter(|r| (*r - x).abs() > 1e-4) {
            assert!(
                dz(*r) < dz(x),
                "root {r} (Z {}) outweighs the pick {x} (Z {})",
                dz(*r),
                dz(x)
            );
        }
        // Discriminating: the pick is NOT the root nearest ε_mf.
        let nearest = others
            .iter()
            .copied()
            .min_by(|a, b| (a - e0).abs().total_cmp(&(b - e0).abs()))
            .unwrap();
        assert!(
            (nearest - x).abs() > 0.05,
            "nearest root {nearest} coincides with the pick {x}: the test cannot tell \
             largest-weight from nearest"
        );
        assert!(
            (x + 0.4211).abs() < 1e-3,
            "pick {x}, expected the Z = 0.73 root −0.4211"
        );
    }

    /// Shared single-mode fixture for the two closed-form anchors below:
    /// 2 occupied + 2 virtual active MOs, one PDEP mode, an arbitrary dense
    /// symmetric M[0, m, n], and ferric's own scaled-Legendre W grid.
    fn one_mode_fixture() -> (ndarray::Array3<f64>, Vec<f64>, usize, Vec<f64>, Vec<f64>) {
        let eps_act = vec![-0.9_f64, -0.55, 0.25, 0.7];
        let n_occ = 2;
        let row = [0.3_f64, 0.5, -0.4, 0.2, -0.1, 0.35, 0.15, -0.25];
        let mut m_proj = ndarray::Array3::<f64>::zeros((1, 4, 4));
        let mut c = 0;
        for m in 0..4 {
            for n in m..4 {
                m_proj[(0, m, n)] = row[c % row.len()];
                m_proj[(0, n, m)] = row[c % row.len()];
                c += 1;
            }
        }
        let (freqs, weights) = ferric_rpa::quadrature::gauss_legendre_nodes(100, 0.5);
        (m_proj, eps_act, n_occ, freqs, weights)
    }

    /// Single-pole W(iω) = −2Ωs/(ω² + Ω²) (the exact W of one RPA pair,
    /// `book/src/20-gw-bse/02-screened-interaction.md#screened-interaction-dielectric-matrix-single-pole`):
    /// the imaginary-axis integral in `sigma_c_at_z` must equal
    /// the closed-form residue result Σ_n M²_mn s/(z − ε_n ± Ω), + for
    /// occupied n, − for virtual n (scripts/gw_self_energy_sympy.py claim 2).
    /// Independent construction: no quadrature, no Padé on the reference side.
    #[test]
    fn sigma_c_single_pole_w_matches_closed_form_residues() {
        let (m_proj, eps_act, n_occ, freqs, weights) = one_mode_fixture();
        let (big_omega, s) = (0.8_f64, 0.15_f64);
        let inv_diel_freq: Vec<Array2<f64>> = freqs
            .iter()
            .map(|&w| {
                Array2::from_elem(
                    (1, 1),
                    -2.0 * big_omega * s / (w * w + big_omega * big_omega),
                )
            })
            .collect();
        let ef = fermi_level(&eps_act, n_occ);
        let mut max_err = 0.0_f64;
        for m in 0..4 {
            for &im in &[0.0_f64, 0.1, 0.6, 2.0] {
                let z = Complex64::new(ef, im);
                let got = sigma_c_at_z(m, z, &m_proj, &inv_diel_freq, &weights, &freqs, &eps_act);
                let mut want = Complex64::new(0.0, 0.0);
                for (n, &eps_n) in eps_act.iter().enumerate() {
                    let pole = if n < n_occ { big_omega } else { -big_omega };
                    let m2 = m_proj[(0, m, n)].powi(2);
                    want += Complex64::new(m2 * s, 0.0) / (z - eps_n + pole);
                }
                max_err = max_err.max((got - want).norm());
            }
        }
        // MEASURED 2.3e-9: the 100-point W-quadrature error. A wrong prefactor
        // or pole side moves Σc by O(|Σc|) ~ 1e-2.
        assert!(
            max_err < 1e-8,
            "single-pole Σc: imaginary-axis quadrature vs closed-form residues, max |Δ| = {max_err:.3e}"
        );
    }

    /// Static W (W(iω) = w₀ at every node), z real in the gap: the same
    /// integral gives −½ Σ_n w₀ M²_mn sgn(z − ε_n) = ΔΣ_SEX + Σ_COH, i.e.
    /// `sigma_c_at_z` must reproduce `cohsex::cohsex_pieces`
    /// (`book/src/20-gw-bse/04-cohsex.md#cohsex-static-limit`,
    /// sympy claim 3). Pins the two modules against each other.
    #[test]
    fn sigma_c_static_w_in_gap_equals_cohsex_pieces() {
        let (m_proj, eps_act, n_occ, freqs, weights) = one_mode_fixture();
        let w0 = -0.3_f64;
        let inv_diel_freq: Vec<Array2<f64>> = freqs
            .iter()
            .map(|_| Array2::from_elem((1, 1), w0))
            .collect();
        let mo_b = MoB::from_parts(
            m_proj.clone(),
            Array2::<f64>::eye(1),
            1,
            4,
            0,
            n_occ,
            eps_act.clone(),
        )
        .expect("synthetic MoB (no pool installed in unit tests)");
        let (dsex, coh) = crate::cohsex::cohsex_pieces(&mo_b, &m_proj, &[w0]);
        let ef = fermi_level(&eps_act, n_occ);
        let mut max_err = 0.0_f64;
        for m in 0..4 {
            let got = sigma_c_at_z(
                m,
                Complex64::new(ef, 0.0),
                &m_proj,
                &inv_diel_freq,
                &weights,
                &freqs,
                &eps_act,
            );
            max_err = max_err
                .max((got.re - (dsex[m] + coh[m])).abs())
                .max(got.im.abs());
        }
        assert!(
            max_err < 1e-9,
            "static-W Σc(ε_F) vs COHSEX ΔΣ_SEX + Σ_COH, max |Δ| = {max_err:.3e}"
        );
    }

    // The degenerate-Padé-node guard (repeated support point -> Err instead
    // of silent NaN/Inf) is exercised directly on `PadeCF::fit` in
    // `pade::tests::fit_errors_on_repeated_support_node` — `solve_qp_for_mo`
    // builds its support nodes by sub-sampling a strictly-increasing
    // scaled-Legendre eval grid via `pade_node_indices` (PySCF `_get_ac_idx`),
    // which is independent of `quad_freqs`'s *values*, so duplicate `quad_freqs`
    // entries cannot reach this call chain to produce duplicate `z_nodes`.
    // The node-index port is pinned against PySCF in
    // `pade_node_indices_matches_pyscf_get_ac_idx`.

    /// A fixture whose occupied/virtual frontier pair sits 0.015 Ha either
    /// side of ε_F (the per-spin mid-gap geometry of the OH/cc-pVDZ@PBE β
    /// channel), returned as (m_proj, eps_act, n_occ).
    fn near_fermi_fixture() -> (ndarray::Array3<f64>, Vec<f64>, usize) {
        let (m_proj, _, _, _, _) = one_mode_fixture();
        (m_proj, vec![-0.9_f64, -0.215, -0.185, 0.7], 2)
    }

    fn single_pole_w(freqs: &[f64], big_omega: f64, s: f64) -> Vec<Array2<f64>> {
        freqs
            .iter()
            .map(|&w| {
                Array2::from_elem(
                    (1, 1),
                    -2.0 * big_omega * s / (w * w + big_omega * big_omega),
                )
            })
            .collect()
    }

    fn single_pole_exact(
        m_proj: &ndarray::Array3<f64>,
        eps_act: &[f64],
        n_occ: usize,
        m: usize,
        z: Complex64,
        big_omega: f64,
        s: f64,
    ) -> Complex64 {
        let mut want = Complex64::new(0.0, 0.0);
        for (n, &eps_n) in eps_act.iter().enumerate() {
            let pole = if n < n_occ { big_omega } else { -big_omega };
            want += Complex64::new(m_proj[(0, m, n)].powi(2) * s, 0.0) / (z - eps_n + pole);
        }
        want
    }

    /// Worst |Σc − closed form| over every state and the Padé support
    /// frequencies, plain quadrature vs product integration, on an n-point
    /// GL(u0 = 0.5) W grid. W is single-pole with Ω = 0.054 Ha, OH's lowest
    /// U-dRPA excitation at UKS/PBE (1.48 eV).
    fn near_fermi_errors(n: usize) -> (f64, f64) {
        let (m_proj, eps_act, n_occ) = near_fermi_fixture();
        let (big_omega, s) = (0.054_f64, 0.15_f64);
        let (freqs, weights) = ferric_rpa::quadrature::gauss_legendre_nodes(n, 0.5);
        let w = single_pole_w(&freqs, big_omega, s);
        let pq = ProductQuadrature::from_scaled_gauss_legendre(&freqs, &weights)
            .expect("scaled Gauss-Legendre is recognised");
        let ef = fermi_level(&eps_act, n_occ);
        let (mut plain, mut prod) = (0.0_f64, 0.0_f64);
        for m in 0..4 {
            for &im in &pade_support_omegas(0) {
                let z = Complex64::new(ef, im);
                let want = single_pole_exact(&m_proj, &eps_act, n_occ, m, z, big_omega, s);
                let a = sigma_c_at_z(m, z, &m_proj, &w, &weights, &freqs, &eps_act);
                let b = sigma_c_at_z_product(m, z, &m_proj, &w, &pq, &eps_act);
                plain = plain.max((a - want).norm());
                prod = prod.max((b - want).norm());
            }
        }
        (plain, prod)
    }

    /// The defect the product rule fixes, as a unit test: with states
    /// 0.015 Ha from ε_F the plain Gauss–Legendre sum misses the closed-form
    /// Σc at the Padé nodes and does not converge in n (the kernel's ridge
    /// at ω' = ω is narrower than the grid), while product integration
    /// converges at W's own rate. The plain rows are the negative control
    /// proving the fixture reaches the ridge.
    #[test]
    fn product_rule_converges_where_the_plain_quadrature_cannot() {
        let mut rows = Vec::new();
        for n in [20, 40, 100] {
            let (plain, prod) = near_fermi_errors(n);
            eprintln!("n = {n:3}: plain {plain:.3e}  product {prod:.3e}");
            rows.push((n, plain, prod));
        }
        let at = |n: usize| rows.iter().find(|r| r.0 == n).copied().unwrap();
        let (_, plain40, prod40) = at(40);
        let (_, plain100, prod100) = at(100);
        assert!(
            prod40 < PRODUCT_BAR_40,
            "product rule at 40 points: {prod40:.3e}"
        );
        assert!(
            prod100 < PRODUCT_BAR_100,
            "product rule at 100 points: {prod100:.3e}"
        );
        assert!(
            plain40 > 1e3 * PRODUCT_BAR_40 && plain100 > 1e3 * PRODUCT_BAR_100,
            "the plain quadrature should miss the near-ε_F fixture badly \
             (40: {plain40:.3e}, 100: {plain100:.3e}); if it does not, the fixture \
             no longer reaches the ridge and the product bars test nothing"
        );
    }
    // MEASURED (2026-11-08): product 8.8e-10 at 40, 1.2e-15 at 100; plain
    // 9.2e-3 at 40, 5.9e-4 at 100 (and 4.5e-2 at 20).

    /// The closed-shell drivers (G0W0, evGW₀, evGW, MPI) solve the QP
    /// equation through `solve_qp_for_mo`, which must sample Σc with the
    /// product rule for a scaled Gauss–Legendre W grid: its result equals
    /// `solve_qp_for_mo_with(Some(rule))` and MISSES the plain quadrature
    /// (`None`) on the near-ε_F fixture, for every state.
    #[test]
    fn closed_shell_qp_solve_uses_the_product_rule() {
        let (m_proj, eps_act, n_occ) = near_fermi_fixture();
        let (freqs, weights) = ferric_rpa::quadrature::gauss_legendre_nodes(40, 0.5);
        let w = single_pole_w(&freqs, 0.054, 0.15);
        let pq = ProductQuadrature::from_scaled_gauss_legendre(&freqs, &weights).unwrap();
        let ef = fermi_level(&eps_act, n_occ);
        let mut worst_plain_gap = 0.0_f64;
        for m in 0..eps_act.len() {
            let solve = |rule: Option<&ProductQuadrature>| {
                solve_qp_for_mo_with(
                    m, eps_act[m], &m_proj, &w, &weights, &freqs, &eps_act, 0, 1.0, ef, 0.0, rule,
                    None,
                )
                .unwrap()
                .0
            };
            let got = solve_qp_for_mo(
                m, eps_act[m], &m_proj, &w, &weights, &freqs, &eps_act, 0, 1.0, ef, 0.0, None,
            )
            .unwrap()
            .0;
            let (prod, plain) = (solve(Some(&pq)), solve(None));
            eprintln!("state {m}: solve_qp_for_mo {got:.10} product {prod:.10} plain {plain:.10}");
            assert_eq!(
                got.to_bits(),
                prod.to_bits(),
                "state {m}: not the product rule"
            );
            worst_plain_gap = worst_plain_gap.max((got - plain).abs());
        }
        assert!(
            worst_plain_gap > 1e-4,
            "the plain quadrature agrees with the product rule to {worst_plain_gap:.2e} Ha on \
             the near-ε_F fixture, so this test cannot tell which one the drivers use"
        );
    }
    const PRODUCT_BAR_40: f64 = 1e-8;
    const PRODUCT_BAR_100: f64 = 1e-12;

    /// Exactness anchor: a frequency-independent W makes the interpolant
    /// exact, so product integration must give the COHSEX limit
    /// −½ Σ_n w₀ M²_mn sgn(Re z − ε_n) to rounding at ANY grid, on and off
    /// the real axis, including states 1e-6 Ha from ε_F.
    #[test]
    fn product_rule_is_exact_for_a_static_w() {
        let (m_proj, _, _, _, _) = one_mode_fixture();
        let eps_act = vec![-0.9_f64, -0.200_001, -0.199_999, 0.7];
        let w0 = -0.3_f64;
        for n in [6, 20, 100] {
            let (freqs, weights) = ferric_rpa::quadrature::gauss_legendre_nodes(n, 0.5);
            let w: Vec<Array2<f64>> = freqs
                .iter()
                .map(|_| Array2::from_elem((1, 1), w0))
                .collect();
            let pq = ProductQuadrature::from_scaled_gauss_legendre(&freqs, &weights).unwrap();
            let mut worst = 0.0_f64;
            for m in 0..4 {
                for &im in &[1e-5_f64, 0.01, 0.5, 3.0, 400.0] {
                    let z = Complex64::new(-0.2, im);
                    let got = sigma_c_at_z_product(m, z, &m_proj, &w, &pq, &eps_act);
                    let want: f64 = eps_act
                        .iter()
                        .enumerate()
                        .map(|(k, &e)| -0.5 * w0 * m_proj[(0, m, k)].powi(2) * (z.re - e).signum())
                        .sum();
                    worst = worst.max((got - Complex64::new(want, 0.0)).norm());
                }
            }
            eprintln!("static W, n = {n}: {worst:.3e}");
            assert!(
                worst < 1e-12,
                "static W, n = {n}: product rule off by {worst:.3e}"
            );
        }
    }

    /// The rule is recognised for scaled Gauss–Legendre at any u0 (the
    /// minimax scheme's) and refused for the Chebyshev tan-map, whose nodes
    /// are not a Gauss–Legendre rule in x.
    #[test]
    fn product_rule_detects_scaled_gauss_legendre_only() {
        for u0 in [0.2, 0.5, 1.7] {
            let (f, w) = ferric_rpa::quadrature::gauss_legendre_nodes(30, u0);
            let pq = ProductQuadrature::from_scaled_gauss_legendre(&f, &w)
                .unwrap_or_else(|| panic!("GL u0 = {u0} not recognised"));
            assert!(
                (pq.u0 - u0).abs() < 1e-12 * u0,
                "u0 {u0} recovered as {}",
                pq.u0
            );
        }
        let (f, w) = ferric_rpa::quadrature::chebyshev_tan_nodes(30, 0.5);
        assert!(ProductQuadrature::from_scaled_gauss_legendre(&f, &w).is_none());
    }

    /// Anchor for hoisting the screened elements out of the Padé-node loop:
    /// `sigma_c_at_nodes` (one `screened_elements` per state) must give, BIT
    /// for bit, what the per-node public evaluators give (one per node), for
    /// every state, at the real Padé support nodes, with both the plain sum
    /// and the product rule. Multi-mode, dense, so the GEMM in
    /// `screened_elements` is a real one.
    /// A dense multi-mode Σc fixture: `(m_proj, W̃(iω_k), freqs, weights,
    /// eps_act, product rule, ef)`, 6 modes, 5 active states (3 occupied),
    /// 12-point GL(u0 = 0.5) W grid.
    #[allow(clippy::type_complexity)]
    fn dense_sigma_fixture() -> (
        ndarray::Array3<f64>,
        Vec<Array2<f64>>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        ProductQuadrature,
        f64,
    ) {
        let (m_modes, n_act, n_quad) = (6usize, 5usize, 12usize);
        let val = |i: usize| ((i.wrapping_mul(2654435761) % 1000) as f64) / 500.0 - 1.0;
        let mut c = 0usize;
        let m_proj = ndarray::Array3::from_shape_fn((m_modes, n_act, n_act), |_| {
            c += 1;
            val(c)
        });
        let (freqs, weights) = ferric_rpa::quadrature::gauss_legendre_nodes(n_quad, 0.5);
        let w: Vec<Array2<f64>> = (0..n_quad)
            .map(|k| {
                let mut d = Array2::<f64>::zeros((m_modes, m_modes));
                for a in 0..m_modes {
                    for b in a..m_modes {
                        let x = 0.1 * val(1000 + 97 * k + 13 * a + b) / (1.0 + freqs[k]);
                        d[(a, b)] = x;
                        d[(b, a)] = x;
                    }
                }
                d
            })
            .collect();
        let eps_act = vec![-0.9_f64, -0.6, -0.3, 0.2, 0.7];
        let pq = ProductQuadrature::from_scaled_gauss_legendre(&freqs, &weights)
            .expect("scaled Gauss-Legendre is recognised");
        let ef = fermi_level(&eps_act, 3);
        (m_proj, w, freqs, weights, eps_act, pq, ef)
    }

    #[test]
    fn hoisted_screened_elements_match_the_per_node_evaluators_bitwise() {
        let (m_proj, w, freqs, weights, eps_act, pq, ef) = dense_sigma_fixture();
        let n_act = eps_act.len();
        let z_nodes: Vec<Complex64> = pade_support_omegas(0)
            .iter()
            .map(|&im| Complex64::new(ef, im))
            .collect();
        let bits = |v: &[Complex64]| -> Vec<(u64, u64)> {
            v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
        };
        for m in 0..n_act {
            for product in [None, Some(&pq)] {
                let got = sigma_c_at_nodes(
                    m,
                    &z_nodes,
                    &m_proj,
                    &w,
                    (&weights, &freqs),
                    &eps_act,
                    product,
                );
                let want: Vec<Complex64> = z_nodes
                    .iter()
                    .map(|&z| match product {
                        None => sigma_c_at_z(m, z, &m_proj, &w, &weights, &freqs, &eps_act),
                        Some(pq) => sigma_c_at_z_product(m, z, &m_proj, &w, pq, &eps_act),
                    })
                    .collect();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "state {m}, product = {}",
                    product.is_some()
                );
            }
        }
    }

    /// Item-2 anchor: a QP sweep's rows do not depend on the width it runs
    /// at. Every width (1 included) runs the rows on rayon workers of a pool
    /// of that width, so this is `to_bits()` equality, not a tolerance.
    #[test]
    fn qp_sweep_rows_are_bit_identical_at_every_width() {
        let (m_proj, w, freqs, weights, eps_act, pq, ef) = dense_sigma_fixture();
        let states: Vec<usize> = (0..eps_act.len()).collect();
        let solve = |_: usize, &m: &usize| {
            solve_qp_for_mo_with(
                m,
                eps_act[m],
                &m_proj,
                &w,
                &weights,
                &freqs,
                &eps_act,
                0,
                1.0,
                ef,
                0.01 * m as f64,
                Some(&pq),
                None,
            )
        };
        let bits = |rows: &[(f64, f64, f64, bool)]| -> Vec<(u64, u64, u64, bool)> {
            rows.iter()
                .map(|r| (r.0.to_bits(), r.1.to_bits(), r.2.to_bits(), r.3))
                .collect()
        };
        let at = |width: usize| {
            let gate = QpSweepGate {
                width,
                full: 4,
                charged: true,
                _scratch: None,
            };
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap()
                .install(|| run_qp_sweep("test", &states, &gate, solve).unwrap())
        };
        let full = at(4);
        assert!(
            full.iter().all(|r| r.0.is_finite() && r.0 != 0.0),
            "vacuous fixture: {full:?}"
        );
        for width in [1usize, 2, 3] {
            assert_eq!(bits(&at(width)), bits(&full), "width {width}");
        }
    }

    /// Fixture for the evGW₀ cache anchor: water/cc-pVDZ RHF, its PDEP-RPA
    /// (16 points, full rank) and the window-row `MoB` of `run_gw` under a
    /// continuation that may use contour deformation (every occupied row and
    /// the window 1..9).
    fn water_evgw0_fixture() -> (
        ferric_core::mol::Molecule,
        ScfResult,
        crate::mo_b::MoB,
        Array2<f64>,
        PdepRpaResult,
    ) {
        use ferric_core::basis;
        use ferric_integrals::basis_bridge::PreparedBasis;
        use ferric_integrals::operator::Operator;
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n",
            0,
            1,
        )
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = ferric_scf::screening::SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = ferric_scf::rhf::solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &ferric_scf::rhf::RhfConfig::default(),
        )
        .unwrap();
        let cfg = ferric_rpa::config::PdepRpaConfig {
            quadrature: ferric_rpa::config::QuadratureConfig {
                scheme: ferric_rpa::config::QuadratureScheme::GaussLegendre,
                n_points: 16,
                u0: 0.5,
            },
            trunc_thresh: 0.0,
            need_inv_dielectric_freq: true,
            ..Default::default()
        };
        let pdep = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let mo_b = crate::mo_b::build_window_b(
            crate::GwSystem::new(&mol, &obs, &dfbs, op),
            &rhf,
            0,
            None,
            0..9,
        )
        .unwrap();
        let v_dressed =
            w_pdep::redress_eigenpotentials(&mo_b.v_inv_sqrt, &pdep.eigenpotentials).unwrap();
        (mol, rhf, mo_b, v_dressed, pdep)
    }

    /// evGW₀ with each state's screened elements built ONCE
    /// ([`ScreenedCache`]) is bit-identical to rebuilding them every outer
    /// iteration: QP energies, Σc, Z, Newton flags and the iteration count, at
    /// 1, 2 and 3 iterations and run to convergence. W is fixed in evGW₀, so
    /// the cached elements are the same bits the rebuild produces. A cache
    /// filled from the wrong state, frequency or row fails this.
    #[test]
    fn evgw0_screened_cache_is_bit_identical_to_the_per_iteration_rebuild() {
        let (_mol, _rhf, mo_b, v_dressed, pdep) = water_evgw0_fixture();
        for max_ev_iter in [1usize, 2, 3, 20] {
            let cfg = GwConfig {
                method: crate::GwMethod::EvGw0,
                qp_mos: Some(1..9),
                max_ev_iter,
                ..Default::default()
            };
            let run = |cache: bool| {
                run_evgw0_impl(&mo_b, &v_dressed, pdep.clone(), 1..9, &cfg, None, cache).unwrap()
            };
            let (cached, rebuilt) = (run(true), run(false));
            assert_eq!(
                cached.n_ev_iter, rebuilt.n_ev_iter,
                "iterations ({max_ev_iter})"
            );
            assert_eq!(cached.outer_converged, rebuilt.outer_converged);
            assert_eq!(cached.qp_converged, rebuilt.qp_converged);
            for (name, a, b) in [
                ("eps_qp", &cached.eps_qp, &rebuilt.eps_qp),
                ("sigma_c", &cached.sigma_c, &rebuilt.sigma_c),
                ("z", &cached.z_factor, &rebuilt.z_factor),
                ("sigma_x", &cached.sigma_x, &rebuilt.sigma_x),
            ] {
                for (k, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{name}[{k}] at max_ev_iter={max_ev_iter}: cached {x:e} vs rebuilt {y:e}"
                    );
                }
            }
            // Non-vacuous: the loop moved the energies off the G0W0 point.
            if max_ev_iter == 20 {
                assert!(
                    cached.n_ev_iter >= 2,
                    "evGW0 converged in {} sweep(s)",
                    cached.n_ev_iter
                );
            }
        }
    }
}
