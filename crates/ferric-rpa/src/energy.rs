//! RPA correlation energy integration via trace-log formula.
//!
//! E_c^RPA = (1/2π) Σ_k w_k Σ_α [ln(λ_α(iω_k)) + (1 − λ_α(iω_k))].

use crate::channel::RpaChannel;
use crate::config::Chi0Backend;
use crate::inverse_dielectric::InverseDielectric;
use crate::sternheimer::SYRK_SUM_BLOCK;
use ferric_core::memory::pool;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_tensors::grid::Grid;
use ferric_tensors::store::Tier;
use ndarray::Array2;

/// Map an eigh/inv failure on the (projected) dielectric to a clean error.
/// A NaN/Inf dielectric — e.g. from a near-zero occ/vir gap poisoning χ₀ —
/// must surface as `Err`, not abort the process from inside a rayon worker.
/// `pub(crate)` (not private): `crate::mpi_rpa`'s MPI-distributed frequency
/// loop reuses this exact error-mapping so its error messages match the
/// serial path verbatim.
pub(crate) fn dielectric_lapack_err(what: &str, e: impl std::fmt::Display) -> FerricError {
    FerricError::Lapack(format!(
        "{what} (NaN/Inf dielectric from near-degenerate reference?): {e}"
    ))
}

/// Shared per-frequency parallel scaffold: evaluate `f` at every quadrature
/// frequency (build ε̃(iω) → eigh or inv), order-preserving `par_iter` +
/// `Result`-collect. BLAS is pinned to 1 inside the rayon region — the
/// per-frequency eigh/inv/GEMM must not nest OpenBLAS threads under rayon
/// workers (stack-overflow crash site). `f` returns `Result` so a NaN/Inf
/// dielectric surfaces as `Err`, never a panic inside a worker.
///
/// `init` builds the scratch of one ordered group of frequencies, reused
/// across the group. `per_worker_bytes` is what one group holds (`init`'s
/// scratch and what `f` allocates), and the number of groups is what
/// `allowance` has room for ([`frequency_groups`]): one always runs, so the
/// loop never refuses. The grouping reaches no number: every frequency is
/// evaluated on its own, at a panel width the caller fixed beforehand.
/// `eval_eigenvalues_at_frequencies_budgeted` also builds on this: its
/// panel-width scratch sizing happens from the memory budget BEFORE calling
/// this function, then the resulting shape is what `init` allocates per
/// worker — the sizing step doesn't need its own parallel scaffold.
pub(crate) fn per_frequency<S: Send, T: Send>(
    quad_freqs: &[f64],
    (per_worker_bytes, allowance): (usize, PanelAllowance),
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, f64) -> Result<T, FerricError> + Sync + Send,
) -> Result<Vec<T>, FerricError> {
    per_node(
        quad_freqs,
        (per_worker_bytes, allowance),
        init,
        |scratch, _, omega| f(scratch, omega),
    )
}

/// [`per_frequency`] with `f` also given the index `k` of its frequency.
fn per_node<S: Send, T: Send>(
    quad_freqs: &[f64],
    (per_worker_bytes, allowance): (usize, PanelAllowance),
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, f64) -> Result<T, FerricError> + Sync + Send,
) -> Result<Vec<T>, FerricError> {
    use ferric_integrals::blas_threads::with_blas_threads;
    use rayon::prelude::*;
    let (group, _scratch) = frequency_groups(quad_freqs.len(), per_worker_bytes, allowance);
    with_blas_threads(1, || {
        let groups = quad_freqs
            .par_chunks(group)
            .enumerate()
            .map(|(g, freqs)| {
                let mut scratch = init();
                freqs
                    .iter()
                    .enumerate()
                    .map(|(i, &omega)| f(&mut scratch, g * group + i, omega))
                    .collect::<Result<Vec<T>, FerricError>>()
            })
            .collect::<Result<Vec<Vec<T>>, FerricError>>()?;
        Ok(groups.into_iter().flatten().collect())
    })
}

/// What a narrowed frequency loop reports, and the label of its pool charge.
const FREQUENCY_SCRATCH: &str = "RPA frequency scratch";

/// How [`per_frequency`] splits `n` frequencies: the length of its ordered
/// groups, and the pool's charge for the scratch of all of them, held while the
/// loop runs. As many groups as workers may hold scratch at once
/// ([`PanelAllowance::workers`]), never more than [`NOMINAL_PANEL_WORKERS`].
/// The pre-flights charge ONE group, so the core count cannot refuse a run;
/// the charge taken here is soft for the same reason.
fn frequency_groups(
    n: usize,
    per_worker_bytes: usize,
    allowance: PanelAllowance,
) -> (usize, pool::Reservation) {
    let live = allowance
        .workers(per_worker_bytes)
        .live_workers(FREQUENCY_SCRATCH, n.min(NOMINAL_PANEL_WORKERS));
    let group = n.div_ceil(live).max(1);
    let bytes = per_worker_bytes.saturating_mul(n.div_ceil(group));
    let charge = pool::try_reserve_global(FREQUENCY_SCRATCH, bytes)
        .unwrap_or_else(|| pool::Reservation::inert(FREQUENCY_SCRATCH));
    (group, charge)
}

/// Bytes of `cols` columns and `planes` square planes of `m` rows: one
/// worker's scratch in a frequency loop.
fn scratch_bytes(m: usize, cols: usize, planes: usize) -> usize {
    m.saturating_mul(cols.saturating_add(planes.saturating_mul(m)))
        .saturating_mul(8)
}

/// Assemble per-frequency eigenvalue rows into the (N_quad, M) tensor consumed
/// by [`rpa_correlation_energy`].
fn rows_into_array(n_quad: usize, m: usize, rows: Vec<Vec<f64>>) -> Array2<f64> {
    let mut out = Array2::zeros((n_quad, m));
    for (k, row) in rows.into_iter().enumerate() {
        for (alpha, val) in row.into_iter().enumerate() {
            out[(k, alpha)] = val;
        }
    }
    out
}

/// Below this `|x| = |λ − 1|` [`trace_log_summand_term`] uses the Taylor
/// series; at or above it, the literal `ln λ − x`.
const TRACE_LOG_SERIES_CUTOFF: f64 = 0.25;

/// Highest power of `x` kept in the series branch. The first omitted term,
/// `x³¹/31`, is `(2/31)·|x|²⁹ ≤ 2.0e-19` relative to the leading `x²/2` at the
/// cutoff, far below `f64` epsilon.
const TRACE_LOG_SERIES_ORDER: i32 = 30;

/// One RPA trace-log summand `f(λ) = ln λ + (1 − λ)`, evaluated without the
/// cancellation the literal `lam.ln() + (1.0 - lam)` suffers as `λ → 1`.
///
/// With `λ = 1 + x` the exact value is
/// `f = ln(1+x) − x = −x²/2 + x³/3 − x⁴/4 + …`, of size `x²/2`. The literal
/// form subtracts two quantities of size `x` (the rounding of `ln λ` alone is
/// `~u·|x|`), so its relative error grows as `~u/|x|` (`u = 2⁻⁵³`):
/// `~1e-8` at `x = 1e-8`, `~1e-2` at `x = 1e-14`. That regime is real: at
/// high quadrature frequency, and for the weakly-screened modes at every
/// frequency, the dielectric eigenvalues cluster at 1.
///
/// * `|x| < 0.25`: the series through `x³⁰`, by Horner. Successive terms
///   shrink by a factor `≥ 4`, so there is no subtraction of near-equal
///   quantities. `ln_1p` alone does NOT fix this regime — `ln_1p(x) − x`
///   still cancels.
/// * `|x| ≥ 0.25`: `ln λ − x`, bit-identical to the literal form
///   (`−(λ − 1) == 1 − λ` exactly under round-to-nearest). Here the result is
///   well conditioned (at most ~9 ulp of cancellation, at `λ = 1.25`). It
///   deliberately does NOT use `ln_1p(x)`: for `λ < 0.5`, `x = λ − 1` is
///   itself rounded, and `ln_1p` of the rounded `x` loses the low digits of
///   `λ` (measured rel err 4.3e-13 at `λ = 1e-5`, 3.8e-9 at `λ = 1e-10`)
///   where `ln λ` reads `λ` directly.
///
/// Measured worst relative error vs a 300-bit reference: 2.1e-16 on the
/// series branch, 3.9e-16 on the `ln λ − x` branch (the table in
/// `trace_log_summand_term_matches_high_precision_reference`).
///
/// The helper cannot restore digits the eigensolver already discarded when it
/// rounded `1 + x`; it removes the cancellation in the summand only.
#[inline]
pub fn trace_log_summand_term(lam: f64) -> f64 {
    let x = lam - 1.0;
    if x.abs() < TRACE_LOG_SERIES_CUTOFF {
        // f = x² · Σ_{k=0}^{N−2} (−1)^{k+1} x^k / (k+2), Horner from the top.
        let mut acc = 0.0f64;
        for k in (0..=TRACE_LOG_SERIES_ORDER - 2).rev() {
            let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
            acc = acc.mul_add(x, sign / f64::from(k + 2));
        }
        acc * (x * x)
    } else {
        lam.ln() - x
    }
}

/// `Σ_α [ln λ_α + (1 − λ_α)]` over one frequency's dielectric eigenvalues,
/// each summand via [`trace_log_summand_term`]. The one entry point every
/// eigenvalue-route RPA/dRPA energy uses.
pub fn trace_log_sum<'a>(eigenvalues: impl IntoIterator<Item = &'a f64>) -> f64 {
    eigenvalues
        .into_iter()
        .map(|&lam| trace_log_summand_term(lam))
        .sum()
}

/// E_c^RPA = (1/2π) Σ_k w_k Σ_α [ln(λ_α(iω_k)) + (1 − λ_α(iω_k))].
///
/// Computes RPA correlation energy from eigenvalues of the dielectric matrix
/// evaluated at imaginary frequencies (quadrature points), via
/// [`trace_log_sum`].
///
/// # Arguments
/// * `quad_weights` - Gauss-Legendre or other quadrature weights w_k, length N_quad
/// * `eigenvalues_freq` - Eigenvalues λ_α(iω_k) of shape (N_quad, M)
///
/// # Returns
/// RPA correlation energy in Hartree.
pub fn rpa_correlation_energy(quad_weights: &[f64], eigenvalues_freq: &Array2<f64>) -> f64 {
    let n_quad = quad_weights.len();
    assert_eq!(eigenvalues_freq.nrows(), n_quad);

    let mut e_c = 0.0f64;
    for (k, &wk) in quad_weights.iter().enumerate() {
        e_c += wk * trace_log_sum(eigenvalues_freq.row(k));
    }
    e_c / (2.0 * std::f64::consts::PI)
}

/// Laplace-separable variant of [`eval_eigenvalues_at_frequencies`].
///
/// Uses the χ₀ kernel from [`crate::laplace_chi0`] in place of the dense
/// `dielectric_matrix`, and returns the eigenvalues of the projected
/// dielectric matrix `Vᵀ ε̃(iω_k) V` (`m × m`, `m` = number of eigenpotentials)
/// at each quadrature frequency. The output shape `(N_quad, M)` and convention
/// are identical to the dense routine's. The loop always runs at full width;
/// `allowance` bounds only how many frequencies run at once.
pub fn eval_eigenvalues_at_frequencies_laplace(
    eigenvectors: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    quad_freqs: &[f64],
    laplace: &ferric_quadrature::LaplaceQuadrature,
    allowance: PanelAllowance,
) -> Result<Array2<f64>, FerricError> {
    use crate::laplace_chi0::dielectric_matrix_laplace_into;

    let n_quad = quad_freqs.len();
    let m = eigenvectors.ncols();
    let nov = eps_occ.len() * eps_vir.len();

    // Per-worker (rhs_scaled, out) scratch reused across the frequencies that
    // worker processes, instead of allocating an (m×nov) and (m×m) buffer per
    // quadrature point.
    // Beside the scratch, the kernel's own copies
    // (`budget::laplace_kernel_extra_bytes`).
    let rows = per_frequency(
        quad_freqs,
        (scratch_bytes(m, 3 * nov, 2), allowance),
        || (Array2::<f64>::zeros((m, nov)), Array2::<f64>::zeros((m, m))),
        |(rhs_scaled, out), omega| {
            dielectric_matrix_laplace_into(
                eigenvectors,
                b_ov,
                eps_occ,
                eps_vir,
                omega,
                laplace,
                rhs_scaled,
                out,
            );
            let evals = ferric_core::linalg::eigvalsh_dc(out, ferric_core::linalg::Uplo::Upper)
                .map_err(|e| dielectric_lapack_err("Laplace dielectric eigh failed", e))?;
            Ok(evals)
        },
    )?;
    Ok(rows_into_array(n_quad, m, rows))
}

/// Unrestricted variant: per-frequency eigenvalues of ε̃_U = I + Π_α + Π_β.
///
/// Diagonalizes the projected unrestricted dielectric at each ω_k.
/// Output shape (N_quad, M) is identical to the closed-shell path so
/// `rpa_correlation_energy` consumes it unchanged.
pub fn eval_eigenvalues_at_frequencies_unrestricted(
    eigenvectors: &Array2<f64>,
    chan_a: &RpaChannel,
    chan_b: &RpaChannel,
    quad_freqs: &[f64],
) -> Result<Array2<f64>, FerricError> {
    eval_eigenvalues_unrestricted_panelled(
        eigenvectors,
        (chan_a, chan_b),
        quad_freqs,
        PanelAllowance::Unbudgeted,
    )
}

/// [`eval_eigenvalues_at_frequencies_unrestricted`] with the panel sized by
/// `allowance` (the U-PDEP-RPA and open-shell rs-mp2-rpa pre-flights').
pub(crate) fn eval_eigenvalues_unrestricted_panelled(
    eigenvectors: &Array2<f64>,
    (chan_a, chan_b): (&RpaChannel, &RpaChannel),
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Array2<f64>, FerricError> {
    let rows = unrestricted_frequency_loop(
        eigenvectors,
        (chan_a, chan_b),
        quad_freqs,
        allowance,
        |_, eps_proj| {
            ferric_core::linalg::eigvalsh_dc(eps_proj, ferric_core::linalg::Uplo::Upper)
                .map_err(|e| dielectric_lapack_err("unrestricted dielectric eigh failed", e))
        },
    )?;
    Ok(rows_into_array(
        quad_freqs.len(),
        eigenvectors.ncols(),
        rows,
    ))
}

/// The open-shell frequency loop: per ω_k, `finish(k, ε̃_U(iω_k))` with
/// `ε̃_U = I + Π_α + Π_β` projected on `eigenvectors`.
///
/// The projections `y_σ = Vᵀ B_σ` are frequency-independent: formed ONCE here
/// (they used to be re-formed, with an `(m, nov_σ)` allocation, at every ω
/// and per spin), held for the loop, and each ω does only the per-spin column
/// scaling + DSYRK through the closed-shell panel loop
/// ([`crate::sternheimer::dielectric_matrix_unrestricted_from_projections_into`]).
/// Per-worker scratch is `(m, k)` + two `(m, m)`, `k` the panel width under
/// `allowance` (`max nov_σ` unbudgeted; [`unrestricted_panel_width`]).
/// `Total(b)` is sized beside both held projections.
pub(crate) fn unrestricted_frequency_loop<T: Send>(
    eigenvectors: &Array2<f64>,
    (chan_a, chan_b): (&RpaChannel, &RpaChannel),
    quad_freqs: &[f64],
    allowance: PanelAllowance,
    finish: impl Fn(usize, &Array2<f64>) -> Result<T, FerricError> + Sync + Send,
) -> Result<Vec<T>, FerricError> {
    use crate::sternheimer::{
        dielectric_matrix_unrestricted_from_projections_into, unrestricted_projections,
        unrestricted_scales,
    };

    let m = eigenvectors.ncols();
    let (y_a, y_b) = unrestricted_projections(eigenvectors, chan_a, chan_b);
    let nov = y_a.ncols().max(y_b.ncols());
    // Both projections are held, not one: size the scratch beside them.
    let allowance = allowance.beside((y_a.len() + y_b.len()).saturating_mul(8));
    let width = unrestricted_panel_width(m, nov, panel_sizing_workers(), allowance);
    warn_if_panel_collapsed(width, nov, allowance);

    per_node(
        quad_freqs,
        (scratch_bytes(m, width, 2), allowance),
        || {
            (
                Array2::<f64>::zeros((m, width)),
                Array2::<f64>::zeros((m, m)),
                Array2::<f64>::zeros((m, m)),
            )
        },
        |(rhs, chi, out), k, omega| {
            let (s_a, s_b) = unrestricted_scales(chan_a, chan_b, omega);
            dielectric_matrix_unrestricted_from_projections_into(
                (&y_a, &s_a),
                (&y_b, &s_b),
                rhs,
                chi,
                out,
            );
            finish(k, out)
        },
    )
}

/// The panel width of the open-shell frequency loop
/// ([`unrestricted_frequency_loop`]) over projections of `m` rows and at most
/// `nov` columns. Each of `n_workers` holds an `(m, k)` panel and TWO `(m, m)`
/// planes (the spin-summed ε̃ and the β accumulator), one `m²` more than the
/// closed-shell loop [`panel_width`] sizes for, so a [`PanelAllowance::Scratch`]
/// is reduced by that plane first. Never below 1.
pub(crate) fn unrestricted_panel_width(
    m: usize,
    nov: usize,
    n_workers: usize,
    allowance: PanelAllowance,
) -> usize {
    let allowance = match allowance {
        PanelAllowance::Scratch(s) => {
            let chi = n_workers
                .max(1)
                .saturating_mul(m.saturating_mul(m))
                .saturating_mul(8);
            match s.checked_sub(chi) {
                Some(rest) => PanelAllowance::Scratch(rest),
                None => PanelAllowance::NoRoom,
            }
        }
        a => a,
    };
    panel_width(m, nov, n_workers, allowance).max(1)
}

/// Laplace + unrestricted variant of [`eval_eigenvalues_at_frequencies`].
///
/// Builds `ε̃ = I + Π_α + Π_β` at each ω_k using the Laplace-separable
/// kernel per spin, diagonalizes, returns eigenvalue tensor. `allowance`
/// bounds how many frequencies run at once.
pub fn eval_eigenvalues_at_frequencies_laplace_unrestricted(
    eigenvectors: &Array2<f64>,
    chan_a: &RpaChannel,
    laplace_a: &ferric_quadrature::LaplaceQuadrature,
    chan_b: &RpaChannel,
    laplace_b: &ferric_quadrature::LaplaceQuadrature,
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Array2<f64>, FerricError> {
    use crate::laplace_chi0::dielectric_matrix_laplace_unrestricted;

    let n_quad = quad_freqs.len();
    let m = eigenvectors.ncols();
    // The kernel's scaled and unscaled projections of both spins, or the dense
    // fallback's projection beside them.
    let nov = chan_a.b_ov.ncols() + chan_b.b_ov.ncols();

    let rows = per_frequency(
        quad_freqs,
        (scratch_bytes(m, 3 * nov, 2), allowance),
        || (),
        |(), omega| {
            let eps_proj = dielectric_matrix_laplace_unrestricted(
                eigenvectors,
                chan_a,
                laplace_a,
                chan_b,
                laplace_b,
                omega,
            );
            let evals =
                ferric_core::linalg::eigvalsh_dc(&eps_proj, ferric_core::linalg::Uplo::Upper)
                    .map_err(|e| dielectric_lapack_err("U-Laplace dielectric eigh failed", e))?;
            Ok(evals)
        },
    )?;
    Ok(rows_into_array(n_quad, m, rows))
}

/// Evaluate PDEP eigenvalues at each quadrature frequency by projecting onto eigenvectors.
pub fn eval_eigenvalues_at_frequencies(
    eigenvectors: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    quad_freqs: &[f64],
) -> Result<Array2<f64>, FerricError> {
    eval_eigenvalues_at_frequencies_budgeted(eigenvectors, b_ov, eps_occ, eps_vir, quad_freqs, None)
}

/// Choose the per-worker `(m, k)` scratch panel width `k` for the frequency-
/// quadrature loop, given a resolved memory budget. `None` (no budget
/// configured) or a budget that already comfortably covers the full-width
/// `n_workers·(m·nov + m²)·8` footprint returns `nov` unchanged — the full-
/// width fast path — so every existing bit-for-bit regression test
/// (`eval_eigenvalues_at_frequencies_matches_manual_reference`,
/// `dielectric_matrix_from_projection_into_matches_allocating_version`) is
/// completely unaffected unless panelling is actually needed to fit budget.
///
/// "Comfortably covers": reserves the SAME per-worker footprint accounting
/// `budget.rs::estimate_peak_bytes` uses for this term
/// (`n_workers·(m·nov + m²)·8`), plus the shared frequency-independent
/// projection `y` (`m·nov·8`, held once for the whole loop) and the eigh
/// scratch LAPACK needs internally (folded into a small safety margin) —
/// deliberately conservative so a job that already fits is never routed onto
/// the (slower) panelled path.
///
/// k-term accounting (reconciled after `dielectric_matrix_from_projection_into_panelled`
/// stopped copying every panel — see that function's doc comment): each
/// worker's *persistent* live set is `(m·k + m²)·8` — the `rhs_scaled_panel`
/// scratch plus the `(m,m)` `out` accumulator. A full-width panel (`w ==
/// panel_width`, the common case for every panel but a possible ragged last
/// one) is passed to `syrk_aat_accumulate_into` as a view with NO extra copy,
/// so it never exceeds that persistent footprint. Only the ragged tail
/// (`w < panel_width`) transiently owns one extra `(m, w)` buffer via
/// `to_owned()`, and `w < panel_width` by construction, so that transient
/// never exceeds the persistent `m·k` term either — sizing for a single
/// (not doubled) `m·k` term is therefore exact, not an underestimate.
/// Test-only re-export of [`quad_panel_width`] for the budget-contract MWEs in
/// `tests/mwe_panel_width_budget.rs`, which sweep worker counts EXPLICITLY
/// rather than inheriting the ambient rayon pool.
///
/// Note the deliberate contrast with the two in-tree tests in this file
/// (`..._forced_panel_matches_manual_reference` and
/// `logdet_energy_matches_eigenvalue_energy_under_forced_panelling`): those
/// exercise the PRODUCTION path, which computes `n_workers` internally from
/// `rayon::current_num_threads()`, so pinning a constant there would assert
/// against a different `k` than the code actually uses — there the fix is the
/// BUDGET, not the thread count. This accessor is for the direct-call contracts,
/// where sweeping the worker count is the whole point: the defect it guards
/// against is proportional to worker count, so a test that cannot vary it
/// cannot see it.
#[doc(hidden)]
pub fn quad_panel_width_for_test(
    m: usize,
    nov: usize,
    n_workers: usize,
    memory_budget_bytes: Option<usize>,
) -> usize {
    quad_panel_width(m, nov, n_workers, memory_budget_bytes)
}

pub(crate) fn quad_panel_width(
    m: usize,
    nov: usize,
    n_workers: usize,
    memory_budget_bytes: Option<usize>,
) -> usize {
    panel_width(m, nov, n_workers, PanelAllowance::from(memory_budget_bytes))
}

/// The worker count a frequency loop's panel width is sized for, and the
/// most per-frequency scratch sets a loop holds at once (it holds fewer when
/// the budget has no room for them, [`frequency_groups`]).
///
/// The panel width k-blocks the DSYRK accumulation of every ε̃(iω)
/// (`dielectric_matrix_from_projection_into_panelled`). Whole blocks of
/// [`SYRK_SUM_BLOCK`] move no bit; a narrower panel changes the last bits of
/// ε̃(iω) and of everything the loops return from it. It is
/// therefore sized for this constant, never for the live pool: a function of
/// the budget and the shape alone at every thread count (the same rule and
/// constant as `ferric_mp2::laplace`'s `NOMINAL_TASK_WORKERS`). A wider pool gets
/// its extra parallelism from the tiled SYRK inside each frequency
/// (`sternheimer::syrk_upper_accumulate`).
pub(crate) const NOMINAL_PANEL_WORKERS: usize = 8;

/// The worker count a frequency panel is sized for: [`NOMINAL_PANEL_WORKERS`],
/// whatever the pool.
pub(crate) fn panel_sizing_workers() -> usize {
    NOMINAL_PANEL_WORKERS
}

/// How many of `live` workers hold frequency-loop scratch at once:
/// `min(live, NOMINAL_PANEL_WORKERS)`. For the estimators of `budget.rs` only;
/// the pre-flights pass them ONE worker, and widths use `panel_sizing_workers`.
pub fn frequency_scratch_workers(live: usize) -> usize {
    live.clamp(1, NOMINAL_PANEL_WORKERS)
}

/// What a frequency loop's per-worker panel is sized against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelAllowance {
    /// No budget: the loop runs at full width.
    Unbudgeted,
    /// A whole budget, which the loop's frequency-independent projection `y`
    /// (`m·nov·8`) and its per-worker scratch must both fit
    /// (`quad_panel_width`).
    Total(usize),
    /// Bytes for the per-worker scratch alone: the caller has charged
    /// everything else that is resident beside the loop, `y` included when
    /// the loop holds one (`quad_panel_width_beside`).
    Scratch(usize),
    /// The resident planes leave nothing: the narrowest panel. A caller that
    /// produces this refuses before any loop runs (the rs-mp2-rpa driver's
    /// `budget::check_scan_resident`); a pre-flight charges width 1, whose
    /// total then exceeds the budget.
    NoRoom,
}

impl From<Option<usize>> for PanelAllowance {
    fn from(budget: Option<usize>) -> Self {
        budget.map_or(PanelAllowance::Unbudgeted, PanelAllowance::Total)
    }
}

impl PanelAllowance {
    /// What is left for the scratch alone once the loop's own projection(s) of
    /// `held` bytes are in place: [`Total`](Self::Total) becomes
    /// [`Scratch`](Self::Scratch); the others already exclude them.
    fn beside(self, held: usize) -> Self {
        match self {
            PanelAllowance::Total(b) => b
                .checked_sub(held)
                .map_or(PanelAllowance::NoRoom, PanelAllowance::Scratch),
            a => a,
        }
    }

    /// How many workers may hold `per_worker_bytes` of scratch at once: what
    /// this allowance and the process pool have room for, at least one. An
    /// unbudgeted loop reads what the automatic budget leaves now. It may read
    /// live memory because it sets only how many frequencies run at once; the
    /// panel width comes from [`panel_width`].
    fn workers(self, per_worker_bytes: usize) -> WorkerWidth {
        let free = pool::global_available_bytes().unwrap_or(usize::MAX);
        match self {
            PanelAllowance::Unbudgeted => WorkerWidth::beside_live(per_worker_bytes, 0, None),
            PanelAllowance::Total(b) | PanelAllowance::Scratch(b) => {
                WorkerWidth::beside(per_worker_bytes, 0, b.min(free))
            }
            PanelAllowance::NoRoom => WorkerWidth::beside(per_worker_bytes, 0, 0),
        }
    }

    /// The bytes this allowance names, for a report (`None` unbudgeted).
    fn bytes(self) -> Option<usize> {
        match self {
            PanelAllowance::Unbudgeted => None,
            PanelAllowance::Total(b) | PanelAllowance::Scratch(b) => Some(b),
            PanelAllowance::NoRoom => Some(0),
        }
    }
}

/// The panel width `k` with `n_workers·(m·k + m²)·8 ≤ scratch_bytes`, the
/// full width `nov` when that fits, else whole blocks of [`SYRK_SUM_BLOCK`], so
/// the width moves no bit. An allowance below one block gives a narrower panel
/// (never below 1), which [`warn_if_panel_collapsed`] records.
pub(crate) fn quad_panel_width_beside(
    m: usize,
    nov: usize,
    n_workers: usize,
    scratch_bytes: usize,
) -> usize {
    if nov == 0 {
        return 1;
    }
    let n_workers = n_workers.max(1);
    let full_width_scratch = n_workers
        .saturating_mul(m.saturating_mul(nov).saturating_add(m.saturating_mul(m)))
        .saturating_mul(8);
    if full_width_scratch <= scratch_bytes {
        return nov; // fast path: full width already fits
    }
    // Panelling needed: solve n_workers·(m·k + m²)·8 <= scratch for k, per
    // worker, with the (m,m) `out` term (independent of k) subtracted off
    // first. This single `m·k` term is exact (not an underestimate) — see the
    // k-term accounting note on `quad_panel_width_for_test`.
    let per_worker_budget = scratch_bytes / n_workers;
    let out_bytes = m.saturating_mul(m).saturating_mul(8);
    let scratch_for_k = per_worker_budget.saturating_sub(out_bytes);
    let per_col_bytes = m.saturating_mul(8).max(1);
    Grid::new(nov, SYRK_SUM_BLOCK).whole_or_less(scratch_for_k / per_col_bytes)
}

/// The panel width of a loop over an `(m, nov)` projection under
/// `allowance`. Pure: a loop that runs at the width reports a collapse with
/// [`warn_if_panel_collapsed`].
pub(crate) fn panel_width(
    m: usize,
    nov: usize,
    n_workers: usize,
    allowance: PanelAllowance,
) -> usize {
    match allowance {
        PanelAllowance::Unbudgeted => nov.max(1),
        _ if nov == 0 => 1,
        // Room for the always-resident y first, then the per-worker scratch.
        PanelAllowance::Total(budget) => {
            let y_bytes = m.saturating_mul(nov).saturating_mul(8);
            quad_panel_width_beside(m, nov, n_workers, budget.saturating_sub(y_bytes))
        }
        PanelAllowance::Scratch(s) => quad_panel_width_beside(m, nov, n_workers, s),
        PanelAllowance::NoRoom => 1,
    }
}

/// How many frequency loops have run narrower than full width since the
/// process started: lets an end-to-end test see that a run actually reached
/// the panelled tier (completion alone cannot tell). Observability only.
static PANELLED_FREQUENCY_LOOPS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Read [`PANELLED_FREQUENCY_LOOPS`].
#[doc(hidden)]
pub fn panelled_frequency_loop_count() -> usize {
    PANELLED_FREQUENCY_LOOPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The site of the occupied-virtual panel width in the record of choices. One
/// for the loops and for the charge that narrows them, so that a width live
/// memory cut stays recorded as that.
pub(crate) const FREQUENCY_PANEL_SITE: &str = "rpa-frequency-panel";

/// Called by a frequency loop that runs at `width` of `nov`: counts a
/// panelled loop, records a width below one block of the SYRK's sum
/// ([`SYRK_SUM_BLOCK`]; it moves last digits), and warns
/// ([`ferric_core::memory::warn_width_collapsed`]) when the allowance forced
/// the narrowest panel.
pub(crate) fn warn_if_panel_collapsed(width: usize, nov: usize, allowance: PanelAllowance) {
    if width < nov {
        PANELLED_FREQUENCY_LOOPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if width < nov.min(SYRK_SUM_BLOCK) {
        ferric_core::memory::choices::record_narrowed(
            FREQUENCY_PANEL_SITE,
            format!("{width} of {nov} occupied-virtual columns"),
            ferric_core::memory::resolve_budget(allowance.bytes()),
            format!("one block of the dielectric's sum is {SYRK_SUM_BLOCK} columns"),
        );
    }
    if width == 1 && nov > 1 {
        ferric_core::memory::warn_width_collapsed(
            "RPA frequency panel",
            width,
            nov,
            allowance.bytes().unwrap_or(0),
            "the frequency loop assembles each dielectric matrix one occupied-virtual \
             column at a time (same result, much slower)",
        );
    }
}

/// Budget-aware sibling of [`eval_eigenvalues_at_frequencies`]. Identical
/// result to the plain function (which is now a thin `None`-budget wrapper
/// around this one); the only behavioral difference is which BLAS assembly
/// path (`dielectric_matrix_from_projection_into` vs the nov-panelled
/// `..._into_panelled`) each rayon worker's `map_init` closure calls, chosen
/// once via `quad_panel_width` before the parallel region starts.
///
/// `memory_budget_bytes`: the caller's resolved `[memory] budget_gb` /
/// `PdepRpaConfig::memory_budget_bytes` (already resolved via
/// `ferric_core::memory::resolve_budget_bytes` by the caller — this function
/// takes the final byte ceiling, not an `Option` needing further resolution,
/// mirroring `static_eigs::full_rank_static_eigs`'s convention of
/// accepting the caller's own resolved value rather than re-resolving).
pub fn eval_eigenvalues_at_frequencies_budgeted(
    eigenvectors: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    quad_freqs: &[f64],
    memory_budget_bytes: Option<usize>,
) -> Result<Array2<f64>, FerricError> {
    eval_eigenvalues_panelled(
        eigenvectors,
        b_ov,
        (eps_occ, eps_vir),
        quad_freqs,
        memory_budget_bytes.into(),
    )
}

/// [`eval_eigenvalues_at_frequencies_budgeted`] with the panel sized by
/// `allowance`.
pub(crate) fn eval_eigenvalues_panelled(
    eigenvectors: &Array2<f64>,
    b_ov: &Array2<f64>,
    (eps_occ, eps_vir): (&[f64], &[f64]),
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Array2<f64>, FerricError> {
    use ndarray::Array2;

    let n_quad = quad_freqs.len();
    let m = eigenvectors.ncols();
    let nov = eps_occ.len() * eps_vir.len();

    // The projection y = Vᵀ·B_ov is frequency-independent — compute it ONCE
    // instead of recomputing the (m × nov) GEMM at every quadrature point. Each
    // ω then only does the cheap column scaling + DSYRK.
    let y = project_onto_modes(eigenvectors, b_ov);

    // Panel-width sizing happens BEFORE the parallel region (needs only
    // n_workers, not any per-frequency state), so it can be computed here and
    // captured by `per_frequency`'s `init` closure — so this function shares
    // `per_frequency` rather than hand-rolling its own
    // with_blas_threads/par_iter/map_init scaffold.
    let allowance = allowance.beside(y.len().saturating_mul(8));
    let panel_width = panel_width(m, nov, panel_sizing_workers(), allowance);
    warn_if_panel_collapsed(panel_width, nov, allowance);

    // map_init (not map): each rayon WORKER allocates its own (rhs_scaled, out)
    // scratch ONCE and reuses it across every frequency that worker processes,
    // instead of `dielectric_matrix_from_projection` cloning the full (m, nov)
    // `y` on every single call. At benzene/aug-cc-pVQZ scale (naux=m≈2976,
    // nov≈61740) that clone is ~1.4 GB; with the old `map` + per-call clone,
    // up to min(n_quad, active_threads) copies were live simultaneously —
    // multi-GB, unbounded by `[memory] budget_gb`, and scaling with core count
    // (found 2026-07-21 tracing a benzene aQZ OOM). map_init caps this at one
    // (rhs_scaled, out) pair per THREAD, not per frequency.
    //
    // When the panel is the full `nov` (no budget configured, or the full-width
    // footprint already fits — see `quad_panel_width`), this is the EXACT
    // pre-existing full-width path (`rhs_scaled` sized (m, nov)), so every
    // existing bit-for-bit regression test is unaffected. Only when panelling
    // is actually needed does each worker's scratch narrow to (m, panel_width).
    let rows = per_frequency(
        quad_freqs,
        (scratch_bytes(m, panel_width, 1), allowance),
        || {
            (
                Array2::<f64>::zeros((m, panel_width)),
                Array2::<f64>::zeros((m, m)),
            )
        },
        |(rhs_scaled, out), omega| {
            let at = (Chi0Backend::Dense, (eps_occ, eps_vir), omega);
            assemble_projected_dielectric(&y, at, rhs_scaled, out)?;
            // Diagonalize at each frequency — eigenvectors at ω=0 don't diagonalize ε̃(iω).
            // Divide-and-conquer eigenvalue-only solver (dsyevd_): same eigenvalues
            // as `.eigh()` (validated bit-close in ferric_core::linalg tests), faster.
            let evals = ferric_core::linalg::eigvalsh_dc(out, ferric_core::linalg::Uplo::Upper)
                .map_err(|e| dielectric_lapack_err("dielectric eigh failed", e))?;
            Ok(evals)
        },
    )?;

    Ok(rows_into_array(n_quad, m, rows))
}

/// Per-frequency RPA trace-log summand `S(iω) = ln det(ε̃) + tr(I − ε̃)`,
/// computed WITHOUT diagonalizing — the LU-determinant route.
///
/// `S(iω) ≡ Σ_α [ln λ_α(iω) + (1 − λ_α(iω))]`, the exact quantity
/// [`rpa_correlation_energy`] sums over α, because both terms are
/// basis-invariant traces: `Σ_α ln λ_α = ln det(ε̃)` and
/// `Σ_α (1 − λ_α) = M − tr(ε̃)`. This is the formulation PySCF uses
/// (`pyscf/gw/rpa.py`).
///
/// Cheaper than the eigenvalue route: `dgetrf_` is a blocked BLAS3 LU
/// (~2/3·M³) while eigenvalue-only `dsyevd_` pays a memory-bound BLAS2
/// tridiagonal reduction (~4/3·M³) — measured 3.7–6.2× faster on the
/// kernel alone at M = 64…1024 (`ferric-core`'s `logdet_vs_eigvals_bench`).
///
/// `ε̃` is symmetric, but that is irrelevant here: `logdet_lu` reads the whole
/// matrix and is transpose-invariant, so the row-major buffer needs no
/// transposition (see [`ferric_core::linalg::logdet_lu`]'s layout note).
///
/// This route carries the same `λ → 1` cancellation that
/// [`trace_log_summand_term`] removes from the eigenvalue route, aggregated
/// over modes: `ln det ≈ Σ_α x_α` and `M − tr = −Σ_α x_α` are two independently
/// rounded sums whose difference is `≈ −Σ_α x_α²/2`. With no eigenvalues there
/// is no per-mode structure to expand, so it is not reformulated. The trace
/// side is summed as `Σ (ε̃_ii − 1)` so that both sums run at the size of the
/// `x_α` (see the body); the absolute error per mode is then `~u·x_α`,
/// negligible in f64; a reduced-precision (f32) evaluation of this route
/// would not be.
pub(crate) fn dielectric_trace_log_summand(
    eps_proj: &Array2<f64>,
    what: &str,
) -> Result<f64, FerricError> {
    let m = eps_proj.nrows();
    let log_det =
        ferric_core::linalg::logdet_lu(eps_proj).map_err(|e| dielectric_lapack_err(what, e))?;
    // tr(I − ε̃) as −Σ (ε̃_ii − 1), not m − Σ ε̃_ii: each ε̃_ii − 1 is exact
    // for ε̃_ii ∈ [½, 2] (Sterbenz) and otherwise rounded at the size of Π_ii,
    // so the sum runs at the size of tr Π. The literal `m − tr` accumulates m
    // terms of size 1 into a total of size m, rounding every addition at up
    // to ulp(m), and then cancels it against m: on water/cc-pVDZ (m = 84) that
    // cost 2.8e-12 Ha in the Coulomb dRPA energy at GL-20.
    let tr_pi: f64 = (0..m).map(|i| eps_proj[(i, i)] - 1.0).sum();
    Ok(log_det - tr_pi)
}

/// Integrate the RPA correlation energy from per-frequency trace-log summands.
///
/// `E_c = (1/2π) Σ_k w_k S(iω_k)`. Companion to [`rpa_correlation_energy`],
/// which takes the eigenvalue tensor instead; the two agree to round-off.
pub fn rpa_correlation_energy_from_summands(quad_weights: &[f64], summands: &[f64]) -> f64 {
    assert_eq!(quad_weights.len(), summands.len());
    let e_c: f64 = quad_weights
        .iter()
        .zip(summands)
        .map(|(&w, &s)| w * s)
        .sum();
    e_c / (2.0 * std::f64::consts::PI)
}

/// Log-det sibling of [`eval_eigenvalues_at_frequencies_budgeted`]: returns the
/// per-frequency trace-log summands `S(iω_k)` (length `N_quad`) directly,
/// skipping the eigendecomposition entirely.
///
/// Use this when ONLY the correlation energy is wanted. It is NOT a drop-in
/// replacement for the eigenvalue evaluator: `PdepRpaResult.eigenvalues_freq`
/// is a public field (Python `eigenvalues_freq` getter, MPI banding regression
/// test) and the GW paths shape-check it, so the eigenvalue route stays.
/// Everything up to the diagonalization — the frequency-independent `y`
/// projection, the panel-width sizing, the per-worker scratch reuse, the
/// `with_blas_threads(1)` guard — is identical to that sibling by construction.
pub fn eval_trace_log_summands_budgeted(
    eigenvectors: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    quad_freqs: &[f64],
    memory_budget_bytes: Option<usize>,
) -> Result<Vec<f64>, FerricError> {
    eval_trace_log_summands_panelled(
        eigenvectors,
        b_ov,
        (eps_occ, eps_vir),
        quad_freqs,
        memory_budget_bytes.into(),
    )
}

/// [`eval_trace_log_summands_budgeted`] with the panel sized by `allowance`.
pub(crate) fn eval_trace_log_summands_panelled(
    eigenvectors: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps: (&[f64], &[f64]),
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Vec<f64>, FerricError> {
    let y = project_onto_modes(eigenvectors, b_ov);
    trace_log_summands_of_projection(Chi0Backend::Dense, &y, eps, quad_freqs, allowance)
}

/// The same per-frequency summands `S(iω_k) = ln det(ε̃) + tr(I − ε̃)`, with
/// `ε̃(iω) = I + Π(iω)` assembled in the (dressed) auxiliary basis itself:
/// `y = b_ov`, no static eigenvectors and no projection GEMM.
///
/// Equal to [`eval_trace_log_summands_budgeted`] fed the full-rank static
/// eigenvectors `U` (orthogonal, `naux` columns), because both terms are
/// invariant under `ε̃ → Uᵀ ε̃ U`. That is what makes the static eigensolve
/// unnecessary for an energy that keeps every mode; the two differ only by
/// rounding (the bar is derived in `tests/rpa_energy_route.rs`).
pub fn eval_trace_log_summands_aux_budgeted(
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    quad_freqs: &[f64],
    memory_budget_bytes: Option<usize>,
) -> Result<Vec<f64>, FerricError> {
    trace_log_summands_of_projection(
        Chi0Backend::Dense,
        b_ov,
        (eps_occ, eps_vir),
        quad_freqs,
        memory_budget_bytes.into(),
    )
}

/// The exact denominator of [`eval_trace_log_summands_aux_on`], for tests: the panel sized by
/// `allowance` (the closed-shell pre-flight's, see `crate::RpaPoolCharge`).
#[cfg(test)]
pub(crate) fn eval_trace_log_summands_aux_panelled(
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Vec<f64>, FerricError> {
    let kernel = Chi0Backend::Dense;
    eval_trace_log_summands_aux_on(kernel, b_ov, (eps_occ, eps_vir), quad_freqs, allowance)
}

/// [`eval_trace_log_summands_aux_budgeted`] with the panel sized by `allowance`
/// (the closed-shell pre-flight's, see `crate::RpaPoolCharge`) and the energy denominator of χ₀
/// evaluated by `kernel` ([`crate::laplace_chi0::backend_scale_factors`]). The
/// products, their panels and the scratch are the same for both kernels.
pub(crate) fn eval_trace_log_summands_aux_on(
    kernel: Chi0Backend,
    b_ov: &Array2<f64>,
    eps: (&[f64], &[f64]),
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Vec<f64>, FerricError> {
    trace_log_summands_of_projection(kernel, b_ov, eps, quad_freqs, allowance)
}

/// One χ₀ channel of a signed dielectric (see [`eval_signed_trace_log_summands`]):
/// the `+` and `−` blocks of a signed factor `K = B₊ᵀ B₊ − B₋ᵀ B₋`
/// ([`ferric_mo::pair_blocks::SignedBOv`]), the active occupied and virtual
/// energies, and the χ₀ prefactor (4 closed shell, 2 per spin open shell).
#[derive(Clone, Copy, Debug)]
pub struct SignedChannel<'a> {
    /// Rows entering with `+1`, shape `(n₊, nocc·nvir)`.
    pub pos: &'a Array2<f64>,
    /// Rows entering with `−1`, shape `(n₋, nocc·nvir)`.
    pub neg: &'a Array2<f64>,
    /// Active occupied orbital energies.
    pub eps_occ: &'a [f64],
    /// Virtual orbital energies.
    pub eps_vir: &'a [f64],
    /// χ₀ prefactor: 4 for a closed-shell channel, 2 for one spin.
    pub prefactor: f64,
}

/// Per-frequency dRPA summands `ln det(1 + Σ P) − tr(Σ P)` of a signed factor,
/// `P(iω) = Σ_c Y_c S_c(iω)² Y_cᵀ`, `Y_c = [B₊; B₋]` of channel `c`,
/// `S_c² = prefactor·e_ia/(ω² + e_ia²)` and `Σ = diag(1_{n₊}, −1_{n₋})`.
///
/// By Sylvester's identity `det(1 + ΣYGYᵀ) = det(1 + G^½ YᵀΣY G^½)`, this is
/// the dRPA integrand of the kernel `K = YᵀΣY = B₊ᵀB₊ − B₋ᵀB₋` in the
/// excitation space, which need not be positive semidefinite (the terf
/// interaction as Coulomb RI minus terfc RI). `ΣP` is not symmetric, so the
/// determinant is taken by LU ([`ferric_core::linalg::logdet_lu`], which
/// refuses a nonpositive determinant); no eigenvalues are formed, so no PDEP
/// truncation or static eigenbasis applies. The frequency integral equals the
/// plasmon formula of `K` (`scripts/rpa_terf_signed_fit_sympy.py`, checks
/// `logdet-vs-plasmon`, `u-logdet-vs-plasmon`).
///
/// All channels share `n₊` and `n₋` (one aux basis per sign). The per-worker
/// scratch is `(n₊ + n₋) × panel` plus the `(n₊ + n₋)²` dielectric, with the
/// panel from `quad_panel_width` at `m = n₊ + n₋`.
///
/// # Errors
/// No channel, mismatched shapes, a non-positive or non-finite `e_ia`, or a
/// nonpositive determinant.
pub fn eval_signed_trace_log_summands(
    channels: &[SignedChannel],
    quad_freqs: &[f64],
    memory_budget_bytes: Option<usize>,
) -> Result<Vec<f64>, FerricError> {
    eval_signed_summands_panelled(channels, quad_freqs, memory_budget_bytes.into())
}

/// [`eval_signed_trace_log_summands`] with the panel sized by `allowance`.
pub(crate) fn eval_signed_summands_panelled(
    channels: &[SignedChannel],
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Vec<f64>, FerricError> {
    use crate::sternheimer::{
        build_scale_factors_with_prefactor, finish_signed_dielectric, syrk_aat_accumulate_into,
    };
    use ndarray::{s, Axis, Zip};

    let first = channels
        .first()
        .ok_or_else(|| FerricError::General("signed dRPA: no channel".into()))?;
    let (n_pos, n_neg) = (first.pos.nrows(), first.neg.nrows());
    let mut nov_max = 0;
    for c in channels {
        let nov = c.eps_occ.len() * c.eps_vir.len();
        if c.pos.nrows() != n_pos
            || c.neg.nrows() != n_neg
            || c.pos.ncols() != nov
            || c.neg.ncols() != nov
        {
            return Err(FerricError::General(format!(
                "signed dRPA: channel shapes {:?} / {:?} do not match ({n_pos}, {n_neg}) rows \
                 and nocc*nvir = {nov} columns",
                c.pos.dim(),
                c.neg.dim()
            )));
        }
        for &eo in c.eps_occ {
            for &ev in c.eps_vir {
                let e = ev - eo;
                if !(e.is_finite() && e > 0.0) {
                    return Err(FerricError::General(format!(
                        "signed dRPA: orbital energy gap e_ia = {e} is not finite and positive"
                    )));
                }
            }
        }
        nov_max = nov_max.max(nov);
    }
    let m = n_pos + n_neg;
    // `Total(b)` leaves room for one factor of this shape, as `panel_width` does.
    let allowance = allowance.beside(scratch_bytes(m, nov_max, 0));
    let panel_width = panel_width(m, nov_max, panel_sizing_workers(), allowance).max(1);
    warn_if_panel_collapsed(panel_width, nov_max, allowance);

    per_frequency(
        quad_freqs,
        (scratch_bytes(m, panel_width, 1), allowance),
        || {
            (
                Array2::<f64>::zeros((m, panel_width)),
                Array2::<f64>::zeros((m, m)),
            )
        },
        |(scratch, out), omega| {
            out.fill(0.0);
            for c in channels {
                let scale =
                    build_scale_factors_with_prefactor(c.eps_occ, c.eps_vir, omega, c.prefactor);
                let nov = scale.len();
                let mut c0 = 0;
                while c0 < nov {
                    let c1 = (c0 + panel_width).min(nov);
                    let w = c1 - c0;
                    let mut panel = scratch.slice_mut(s![.., ..w]);
                    panel
                        .slice_mut(s![..n_pos, ..])
                        .assign(&c.pos.slice(s![.., c0..c1]));
                    panel
                        .slice_mut(s![n_pos.., ..])
                        .assign(&c.neg.slice(s![.., c0..c1]));
                    let row = scale.slice(s![c0..c1]).insert_axis(Axis(0));
                    Zip::from(&mut panel)
                        .and_broadcast(row)
                        .for_each(|x, &f| *x *= f);
                    // A ragged final panel is passed as the strided view
                    // too: no copy, so the scratch charged
                    // (`budget::signed_quad_scratch_bytes`) is all it holds.
                    syrk_aat_accumulate_into(panel.view(), out);
                    c0 = c1;
                }
            }
            finish_signed_dielectric(out, n_pos);
            dielectric_trace_log_summand(out, "signed dielectric log-det failed")
        },
    )
}

/// The dRPA correlation energy of a signed factor:
/// [`eval_signed_trace_log_summands`] on the quadrature of `quadrature`,
/// integrated by [`rpa_correlation_energy_from_summands`].
pub fn signed_drpa_energy(
    channels: &[SignedChannel],
    quadrature: &crate::config::QuadratureConfig,
    memory_budget_bytes: Option<usize>,
) -> Result<f64, FerricError> {
    signed_drpa_energy_panelled(channels, quadrature, memory_budget_bytes.into())
}

/// [`signed_drpa_energy`] with the panel sized by `allowance`.
pub(crate) fn signed_drpa_energy_panelled(
    channels: &[SignedChannel],
    quadrature: &crate::config::QuadratureConfig,
    allowance: PanelAllowance,
) -> Result<f64, FerricError> {
    let spins: Vec<_> = channels.iter().map(|c| (c.eps_occ, c.eps_vir)).collect();
    let grid = crate::quadrature::build_quadrature(quadrature, &spins)?;
    let summands = eval_signed_summands_panelled(channels, &grid.freqs, allowance)?;
    Ok(rpa_correlation_energy_from_summands(
        &grid.weights,
        &summands,
    ))
}

/// The frequency loop both log-det entries share: per worker, scale the
/// `(m, nov)` projection `y` by `sqrt(4 e_ia / (ω² + e_ia²))`, form
/// `ε̃ = I + y S² yᵀ` (full width or nov-panelled, per [`quad_panel_width`]),
/// and take [`dielectric_trace_log_summand`].
fn trace_log_summands_of_projection(
    kernel: Chi0Backend,
    y: &Array2<f64>,
    eps: (&[f64], &[f64]),
    quad_freqs: &[f64],
    allowance: PanelAllowance,
) -> Result<Vec<f64>, FerricError> {
    let m = y.nrows();
    let nov = eps.0.len() * eps.1.len();
    assert_eq!(y.ncols(), nov, "projection width must be nocc * nvir");

    let allowance = allowance.beside(y.len().saturating_mul(8));
    let panel_width = panel_width(m, nov, panel_sizing_workers(), allowance);
    warn_if_panel_collapsed(panel_width, nov, allowance);

    per_frequency(
        quad_freqs,
        (scratch_bytes(m, panel_width, 1), allowance),
        || {
            (
                Array2::<f64>::zeros((m, panel_width)),
                Array2::<f64>::zeros((m, m)),
            )
        },
        |(rhs_scaled, out), omega| {
            assemble_projected_dielectric(y, (kernel, eps, omega), rhs_scaled, out)?;
            dielectric_trace_log_summand(out, "dielectric log-det failed")
        },
    )
}

/// `y = Vᵀ·B_ov`, the frequency-independent projection a static-eigenbasis
/// frequency loop forms once before its parallel region: a serial section,
/// so it runs at the opt-in serial BLAS width
/// ([`ferric_integrals::blas_threads::opt_in_blas_threads`], 1 on a rayon
/// worker). `blas_threads = 1` gives the single-threaded bits; otherwise the
/// last bits can follow the thread count, as every serial-section GEMM's do.
pub(crate) fn project_onto_modes(eigenvectors: &Array2<f64>, b_ov: &Array2<f64>) -> Array2<f64> {
    use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
    with_blas_threads(opt_in_blas_threads(), || eigenvectors.t().dot(b_ov))
}

/// `out = ε̃(iω) = I + y S(iω)² yᵀ`, the scales `S` under the given energy
/// denominator, orbital energies and `ω`; nov-panelled when the scratch
/// `rhs_scaled` is narrower than `nov`: the per-frequency body of
/// [`trace_log_summands_of_projection`] and [`eval_eigenvalues_panelled`].
fn assemble_projected_dielectric(
    y: &Array2<f64>,
    (kernel, eps, omega): (Chi0Backend, (&[f64], &[f64]), f64),
    rhs_scaled: &mut Array2<f64>,
    out: &mut Array2<f64>,
) -> Result<(), FerricError> {
    use crate::sternheimer::{
        dielectric_matrix_from_projection_into, dielectric_matrix_from_projection_into_panelled,
    };
    let scale = &crate::laplace_chi0::backend_scale_factors(kernel, eps, omega, 4.0)?;
    if rhs_scaled.ncols() < scale.len() {
        dielectric_matrix_from_projection_into_panelled(y, scale, rhs_scaled, out);
    } else {
        dielectric_matrix_from_projection_into(y, scale, rhs_scaled, out);
    }
    Ok(())
}

/// Per-frequency *dynamic inverse-dielectric* matrices in the PDEP basis.
///
/// Returns `W̃_d(iω_k) = ε̃_proj(iω_k)⁻¹ − I` (shape M×M) for each quadrature
/// frequency, where `ε̃_proj = Uᵀ ε̃(iω) U` is the projected dielectric in the
/// static PDEP eigenvector basis `U` (same basis used to project B̃ in GW).
///
/// This is required by the GW self-energy: the scalar `eigenvalues_freq` tensor
/// (eigenvalues of ε̃(iω) in its *own* ω-dependent eigenbasis) is only valid for
/// basis-invariant traces like the RPA correlation energy. The GW Σ_c contracts
/// the *matrix* W̃_d(iω) with specific B̃_{mn} vectors, so it needs eigenvalues
/// and eigenvectors paired consistently — i.e. the full matrix in the fixed PDEP
/// basis, not diagonal weights computed in a per-ω rotated basis.
///
/// The matrices go to `tier` ([`InverseDielectric`]), each as soon as it is
/// formed, so off memory the loop holds one per running frequency. `allowance`
/// sizes the occupied-virtual panel and how many frequencies run at once, as in
/// the energy loop; the matrices do not depend on `tier`.
pub fn eval_inv_dielectric_matrices(
    eigenvectors: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    quad_freqs: &[f64],
    (allowance, tier): (PanelAllowance, Tier),
) -> Result<InverseDielectric, FerricError> {
    let nodes: Vec<usize> = (0..quad_freqs.len()).collect();
    inv_dielectric_at_nodes(
        (eigenvectors, b_ov),
        (eps_occ, eps_vir),
        (quad_freqs, &nodes),
        (allowance, tier),
    )
}

/// [`eval_inv_dielectric_matrices`] at the nodes `nodes` of `quad_freqs` only
/// (one MPI rank's share), in a store with a place for every node. The places
/// of the others hold nothing yet.
pub(crate) fn inv_dielectric_at_nodes(
    (eigenvectors, b_ov): (&Array2<f64>, &Array2<f64>),
    (eps_occ, eps_vir): (&[f64], &[f64]),
    (quad_freqs, nodes): (&[f64], &[usize]),
    (allowance, tier): (PanelAllowance, Tier),
) -> Result<InverseDielectric, FerricError> {
    let m = eigenvectors.ncols();
    let shape = (quad_freqs.len(), m);
    if nodes.is_empty() {
        return InverseDielectric::build(shape, tier, |_| Ok(()));
    }
    let mine: Vec<f64> = nodes.iter().map(|&k| quad_freqs[k]).collect();
    let y = project_onto_modes(eigenvectors, b_ov);
    let nov = y.ncols();
    let allowance = allowance.beside(y.len().saturating_mul(8));
    let width = panel_width(m, nov, panel_sizing_workers(), allowance);
    warn_if_panel_collapsed(width, nov, allowance);

    InverseDielectric::build(shape, tier, |put| {
        per_node(
            &mine,
            (scratch_bytes(m, width, 2), allowance),
            || {
                (
                    Array2::<f64>::zeros((m, width)),
                    Array2::<f64>::zeros((m, m)),
                )
            },
            |(rhs_scaled, out), i, omega| {
                let at = (Chi0Backend::Dense, (eps_occ, eps_vir), omega);
                assemble_projected_dielectric(&y, at, rhs_scaled, out)?;
                put(nodes[i], inverse_less_identity(out, "PDEP-basis")?)
            },
        )
        .map(|_| ())
    })
}

/// `ε̃⁻¹ − I`, the dynamic part of the screened interaction.
pub(crate) fn inverse_less_identity(
    eps: &Array2<f64>,
    what: &str,
) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::Inverse;
    let mut winv = eps
        .inv()
        .map_err(|e| dielectric_lapack_err(&format!("{what} dielectric inversion failed"), e))?;
    for d in 0..winv.nrows() {
        winv[(d, d)] -= 1.0;
    }
    Ok(winv)
}

/// Unrestricted variant of [`eval_inv_dielectric_matrices`]: full per-frequency
/// `ε̃_U(iω)⁻¹ − I` (M×M) in the fixed PDEP basis, where ε̃_U = I + Π_α + Π_β.
pub fn eval_inv_dielectric_matrices_unrestricted(
    eigenvectors: &Array2<f64>,
    chan_a: &RpaChannel,
    chan_b: &RpaChannel,
    quad_freqs: &[f64],
    (allowance, tier): (PanelAllowance, Tier),
) -> Result<InverseDielectric, FerricError> {
    let shape = (quad_freqs.len(), eigenvectors.ncols());
    InverseDielectric::build(shape, tier, |put| {
        unrestricted_frequency_loop(
            eigenvectors,
            (chan_a, chan_b),
            quad_freqs,
            allowance,
            |k, eps_proj| put(k, inverse_less_identity(eps_proj, "U PDEP-basis")?),
        )
        .map(|_| ())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic fill in [-1, 1).
    fn fill(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Array2::from_shape_fn((rows, cols), |_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
    }

    fn gaps(eps_occ: &[f64], eps_vir: &[f64]) -> Vec<f64> {
        let mut d = Vec::new();
        for &o in eps_occ {
            for &v in eps_vir {
                d.push(v - o);
            }
        }
        d
    }

    /// Direct-RPA plasmon energy of kernel `k` over gaps `d`:
    /// `½(Σ√eig(D½(D + c·K)D½) − ΣD − (c/2)·tr K)` (c = 4 closed shell, 2 for
    /// the spin-orbital open-shell space).
    fn plasmon(k: &Array2<f64>, d: &[f64], c: f64) -> f64 {
        use ndarray_linalg::{Eigh, UPLO};
        let n = d.len();
        let m = Array2::from_shape_fn((n, n), |(p, q)| {
            let a = if p == q { d[p] } else { 0.0 } + c * k[(p, q)];
            d[p].sqrt() * a * d[q].sqrt()
        });
        let (w, _) = m.eigh(UPLO::Upper).unwrap();
        assert!(w.iter().all(|&x| x > 0.0), "unstable model");
        0.5 * (w.iter().map(|x| x.sqrt()).sum::<f64>()
            - d.iter().sum::<f64>()
            - 0.5 * c * (0..n).map(|p| k[(p, p)]).sum::<f64>())
    }

    fn quad48() -> crate::config::QuadratureConfig {
        crate::config::QuadratureConfig {
            n_points: 48,
            ..Default::default()
        }
    }

    /// The model: 2 occ x 3 vir, gaps 0.6..2.1 Ha, a `+` block of 7 rows and a
    /// `−` block of 5, scaled so `K = B₊ᵀB₊ − B₋ᵀB₋` is indefinite but the
    /// dRPA stays stable.
    fn signed_model(seed: u64) -> (Array2<f64>, Array2<f64>, Vec<f64>, Vec<f64>) {
        let pos = fill(7, 6, seed) * 0.11;
        let neg = fill(5, 6, seed + 17) * 0.09;
        (pos, neg, vec![-1.3, -0.9], vec![-0.3, 0.2, 0.8])
    }

    /// The signed log-det, integrated over frequency, equals the plasmon
    /// energy of the indefinite kernel `B₊ᵀB₊ − B₋ᵀB₋` (closed shell), and
    /// flipping the signature to `+` misses it by far more than the bar.
    #[test]
    fn signed_logdet_matches_plasmon_closed_shell() {
        let (pos, neg, eo, ev) = signed_model(3);
        let k = pos.t().dot(&pos) - neg.t().dot(&neg);
        let (w, _) = {
            use ndarray_linalg::{Eigh, UPLO};
            k.eigh(UPLO::Upper).unwrap()
        };
        assert!(
            w[0] < -1e-3 && w[w.len() - 1] > 1e-3,
            "K must be indefinite: {w}"
        );
        let d = gaps(&eo, &ev);
        let want = plasmon(&k, &d, 4.0);
        let ch = SignedChannel {
            pos: &pos,
            neg: &neg,
            eps_occ: &eo,
            eps_vir: &ev,
            prefactor: 4.0,
        };
        let got = signed_drpa_energy(&[ch], &quad48(), None).unwrap();
        // A tiny budget narrows the panel to a few columns, exercising the
        // ragged last panel; same sum to rounding.
        let narrow = signed_drpa_energy(&[ch], &quad48(), Some(1)).unwrap();
        assert!((narrow - got).abs() < 1e-13, "panelled {narrow} vs {got}");
        // 48-point Gauss-Legendre on gaps >= 0.5 Ha: quadrature error far
        // below 1e-9 Ha at |E| ~ 1e-2 (the Coulomb anchor of
        // terf_signed_fit.rs reaches 1e-8 on Ne2 with smaller gaps).
        let bar = 1e-9;
        assert!((got - want).abs() < bar, "signed {got} vs plasmon {want}");
        // Reachability: the + signature is a different kernel.
        let k_plus = pos.t().dot(&pos) + neg.t().dot(&neg);
        let wrong = plasmon(&k_plus, &d, 4.0);
        assert!((wrong - want).abs() > 1e3 * bar, "{wrong} vs {want}");
    }

    /// Open shell: two spin channels at prefactor 2 equal the spin-orbital
    /// plasmon energy of the indefinite kernel over the joint α+β space.
    #[test]
    fn signed_logdet_matches_plasmon_open_shell() {
        let (pa, na, eoa, eva) = signed_model(5);
        let pb = fill(7, 2, 41) * 0.11;
        let nb = fill(5, 2, 43) * 0.09;
        let (eob, evb) = (vec![-1.1], vec![0.1, 0.5]);
        let pos = ndarray::concatenate(ndarray::Axis(1), &[pa.view(), pb.view()]).unwrap();
        let neg = ndarray::concatenate(ndarray::Axis(1), &[na.view(), nb.view()]).unwrap();
        let k = pos.t().dot(&pos) - neg.t().dot(&neg);
        let mut d = gaps(&eoa, &eva);
        d.extend(gaps(&eob, &evb));
        let want = plasmon(&k, &d, 2.0);
        let chans = [
            SignedChannel {
                pos: &pa,
                neg: &na,
                eps_occ: &eoa,
                eps_vir: &eva,
                prefactor: 2.0,
            },
            SignedChannel {
                pos: &pb,
                neg: &nb,
                eps_occ: &eob,
                eps_vir: &evb,
                prefactor: 2.0,
            },
        ];
        let got = signed_drpa_energy(&chans, &quad48(), None).unwrap();
        assert!((got - want).abs() < 1e-9, "signed {got} vs plasmon {want}");
    }

    /// Trivial limit: with an all-zero `−` block the signed route is the
    /// unsigned aux-basis log-det of `B₊` (rounding only), per frequency.
    #[test]
    fn signed_logdet_with_empty_minus_block_is_the_unsigned_route() {
        let (pos, _, eo, ev) = signed_model(7);
        let zero = Array2::<f64>::zeros((5, pos.ncols()));
        let freqs = crate::quadrature::build_quadrature(&quad48(), &[])
            .unwrap()
            .freqs;
        let ch = SignedChannel {
            pos: &pos,
            neg: &zero,
            eps_occ: &eo,
            eps_vir: &ev,
            prefactor: 4.0,
        };
        let signed = eval_signed_trace_log_summands(&[ch], &freqs, None).unwrap();
        let plain = eval_trace_log_summands_aux_budgeted(&pos, &eo, &ev, &freqs, None).unwrap();
        // Bar, derived: each summand is ln det(ε) + (m − tr ε) with tr ε ≈ m,
        // so its rounding is absolute and of order m·ε_mach whatever the
        // summand's size. The two routes differ only in rounding: a 12×12 LU
        // here against 7×7 (the zero rows add identity) and SYRK against GEMM
        // summation order. Bar = 16·m·ε_mach with m = 12 rows.
        let m = (pos.nrows() + zero.nrows()) as f64;
        let bar = 16.0 * m * f64::EPSILON;
        for (s, p) in signed.iter().zip(&plain) {
            assert!((s - p).abs() <= bar, "{s} vs {p} (bar {bar:.1e})");
        }
        // Negative control: perturbing one plus-block entry by 1e-12 must
        // trip the bar (measured: a 1e-12 bump moves a summand by 1.6e-13,
        // a 1e-13 bump by 1.7e-14, below it).
        let mut bumped = pos.clone();
        bumped[(0, 0)] += 1e-12;
        let pb = eval_trace_log_summands_aux_budgeted(&bumped, &eo, &ev, &freqs, None).unwrap();
        let d = signed
            .iter()
            .zip(&pb)
            .map(|(s, p)| (s - p).abs())
            .fold(0.0, f64::max);
        assert!(
            d > bar,
            "a 1e-12 perturbation ({d:.1e}) must exceed the bar {bar:.1e}"
        );
    }

    /// A zero or negative orbital gap is an error, not a NaN.
    #[test]
    fn signed_logdet_refuses_a_nonpositive_gap() {
        let (pos, neg, _, ev) = signed_model(9);
        let eo = vec![-1.3, -0.3];
        let ch = SignedChannel {
            pos: &pos,
            neg: &neg,
            eps_occ: &eo,
            eps_vir: &ev,
            prefactor: 4.0,
        };
        assert!(eval_signed_trace_log_summands(&[ch], &[0.5], None).is_err());
    }

    #[test]
    fn trace_log_two_eigenvalues() {
        // E_c = (1/2π) Σ_k w_k Σ_α [ln(λ_α(iω_k)) + (1 − λ_α(iω_k))]
        // 1 quad point w=1, λ1=2.0, λ2=0.5:
        // contrib = (ln(2)+1-2) + (ln(0.5)+1-0.5) = (0.693-1) + (-0.693+0.5) = -0.5
        // E_c = -0.5 / (2π)
        let quad_weights = vec![1.0f64];
        let eigenvalues_freq = ndarray::array![[2.0f64, 0.5]]; // (1 quad, 2 eigs)
        let e_c = rpa_correlation_energy(&quad_weights, &eigenvalues_freq);
        let expected = -0.5 / (2.0 * std::f64::consts::PI);
        assert!(
            (e_c - expected).abs() < 1e-10,
            "E_c = {} expected {}",
            e_c,
            expected
        );
    }

    /// Regression for the 2026-07-21 memory fix: `eval_eigenvalues_at_frequencies`
    /// was rewritten from `par_iter().map(...)` (allocating a fresh `y.clone()`
    /// per quadrature frequency via `dielectric_matrix_from_projection`) to
    /// `par_iter().map_init(...)` with per-worker reusable scratch buffers via
    /// `dielectric_matrix_from_projection_into`. This must produce numerically
    /// identical eigenvalues to a hand-computed reference on a small,
    /// non-trivial (m=2, nov=2, n_quad=3) case — not just unit-test the
    /// scratch-reuse helper in isolation (sternheimer.rs already covers that),
    /// but confirm the whole rayon fan-out + eigh pipeline in THIS function
    /// still gives the right answer after the rewrite.
    #[test]
    fn eval_eigenvalues_at_frequencies_matches_manual_reference() {
        use ndarray_linalg::{Eigh, UPLO};

        // 2 aux "modes" (eigenvectors is naux x naux here, m=2), 1 occ x 2 vir
        // (nov=2). Trivial eigenvectors = identity so y = b_ov directly.
        let eigenvectors = ndarray::array![[1.0f64, 0.0], [0.0, 1.0]];
        let b_ov = ndarray::array![[1.0f64, 0.5], [0.3, -0.8]];
        let eps_occ = vec![-0.4f64];
        let eps_vir = vec![0.3f64, 0.9f64];
        let quad_freqs = vec![0.1f64, 0.5, 1.0];

        let got =
            eval_eigenvalues_at_frequencies(&eigenvectors, &b_ov, &eps_occ, &eps_vir, &quad_freqs)
                .expect("eval_eigenvalues_at_frequencies failed");

        // Manual reference: for each omega, build y = eigenvectors^T . b_ov
        // (= b_ov here since eigenvectors is identity), scale, SYRK, +I, eigh.
        let y = eigenvectors.t().dot(&b_ov);
        for (k, &omega) in quad_freqs.iter().enumerate() {
            let scale = crate::sternheimer::build_scale_factors(&eps_occ, &eps_vir, omega);
            let eps_mat = crate::sternheimer::dielectric_matrix_from_projection(&y, &scale);
            let (expected_evals, _) = eps_mat.eigh(UPLO::Upper).expect("reference eigh failed");
            for (alpha, &expected) in expected_evals.iter().enumerate() {
                let g = got[(k, alpha)];
                assert!(
                    (g - expected).abs() < 1e-12,
                    "quad point {k} (omega={omega}) eigenvalue {alpha}: got {g}, expected {expected}"
                );
            }
        }
    }

    /// `quad_panel_width` must return the full `nov` (fast path) when no
    /// budget is configured, or when the budget already comfortably covers
    /// the full-width footprint — this is what guarantees the pre-existing
    /// bit-for-bit tests above are unaffected by this change.
    #[test]
    fn quad_panel_width_fast_path_when_no_budget_or_ample_budget() {
        // No budget at all.
        assert_eq!(quad_panel_width(50, 1000, 4, None), 1000);
        // A very generous budget (way more than the full-width footprint needs).
        let ample = 64usize * 1024 * 1024 * 1024; // 64 GiB
        assert_eq!(quad_panel_width(50, 1000, 4, Some(ample)), 1000);
    }

    /// A tiny forced budget must narrow the panel well below `nov`, proving
    /// the budget-derived branch is actually reachable and shrinks the width.
    #[test]
    fn quad_panel_width_narrows_under_tiny_budget() {
        let m = 200;
        let nov = 50_000;
        let n_workers = 8;
        let tiny_budget = 8usize * 1024 * 1024; // 8 MiB — far too small for full width
        let k = quad_panel_width(m, nov, n_workers, Some(tiny_budget));
        assert!(
            k < nov,
            "expected a narrowed panel width, got {k} (nov={nov})"
        );
        assert!(k >= 1, "panel width must never be zero");
    }

    /// End-to-end: `eval_eigenvalues_at_frequencies_budgeted` with a small
    /// FORCED budget (small enough that quad_panel_width must narrow the
    /// panel well below nov) must produce the SAME eigenvalues as the manual
    /// reference used by `eval_eigenvalues_at_frequencies_matches_manual_reference`
    /// above — proving the panelled dielectric assembly path, exercised
    /// through the full rayon fan-out + eigh pipeline (not just the isolated
    /// sternheimer.rs helper), gives the right physics.
    #[test]
    fn eval_eigenvalues_at_frequencies_budgeted_forced_panel_matches_manual_reference() {
        use ndarray_linalg::{Eigh, UPLO};

        // Same small system as the manual-reference test above (m=2, nov=2),
        // but with a budget so tiny quad_panel_width is forced to k=1 (the
        // narrowest possible panel: nov=2, so any k<2 collapses to k=1).
        let eigenvectors = ndarray::array![[1.0f64, 0.0], [0.0, 1.0]];
        let b_ov = ndarray::array![[1.0f64, 0.5], [0.3, -0.8]];
        let eps_occ = vec![-0.4f64];
        let eps_vir = vec![0.3f64, 0.9f64];
        let quad_freqs = vec![0.1f64, 0.5, 1.0];

        // Sanity: confirm the tiny budget actually forces panelling for this
        // shape before trusting the result below (m=2, nov=2, n_workers>=1).
        //
        // The budget MUST be below the WORST-CASE (i.e. smallest) full-width
        // footprint, which occurs at n_workers=1: `quad_panel_width`'s fast
        // path triggers when y_bytes + n_workers·(m·nov + m²)·8 <= budget, and
        // that sum GROWS with n_workers. For m=nov=2 it is 32 + 64·n_workers,
        // so any budget >= 96 takes the fast path at n_workers=1 and returns
        // nov=2, never exercising the panelled branch this test exists to
        // cover. A budget of 200 does exactly that: it passes on a many-core box
        // (n_workers>=3) and fails at RAYON_NUM_THREADS=1..2 — an
        // ambient-thread-count dependency, not a physics bug. 64 < 96 forces
        // k=1 at every worker count. n_workers is NOT pinned here on purpose:
        // the production path computes it internally from
        // rayon::current_num_threads(), so a hardcoded value would assert
        // against a different k than the code under test actually uses.
        let n_workers = rayon::current_num_threads().max(1);
        let tiny_budget = 64usize; // bytes — below the n_workers=1 fast-path floor (96)
        let forced_k = quad_panel_width(2, 2, n_workers, Some(tiny_budget));
        assert_eq!(
            forced_k, 1,
            "expected the tiny budget to force k=1 for this tiny shape \
             (n_workers={n_workers}); if this fires, re-derive the budget against \
             quad_panel_width's fast-path condition"
        );

        let got = eval_eigenvalues_at_frequencies_budgeted(
            &eigenvectors,
            &b_ov,
            &eps_occ,
            &eps_vir,
            &quad_freqs,
            Some(tiny_budget),
        )
        .expect("eval_eigenvalues_at_frequencies_budgeted failed");

        // Manual reference: identical derivation to the non-budgeted test.
        let y = eigenvectors.t().dot(&b_ov);
        for (k, &omega) in quad_freqs.iter().enumerate() {
            let scale = crate::sternheimer::build_scale_factors(&eps_occ, &eps_vir, omega);
            let eps_mat = crate::sternheimer::dielectric_matrix_from_projection(&y, &scale);
            let (expected_evals, _) = eps_mat.eigh(UPLO::Upper).expect("reference eigh failed");
            for (alpha, &expected) in expected_evals.iter().enumerate() {
                let g = got[(k, alpha)];
                assert!(
                    (g - expected).abs() < 1e-12,
                    "forced-panel quad point {k} (omega={omega}) eigenvalue {alpha}: got {g}, expected {expected}"
                );
            }
        }
    }

    /// `eval_eigenvalues_at_frequencies` (the plain, `None`-budget entry
    /// point) must be byte-for-byte the same as calling
    /// `eval_eigenvalues_at_frequencies_budgeted` with `memory_budget_bytes:
    /// None` explicitly — confirming the former really is a thin wrapper and
    /// not an independent (potentially drifting) implementation.
    #[test]
    fn plain_entry_point_matches_budgeted_with_none() {
        let eigenvectors = ndarray::array![[1.0f64, 0.0], [0.0, 1.0]];
        let b_ov = ndarray::array![[1.0f64, 0.5], [0.3, -0.8]];
        let eps_occ = vec![-0.4f64];
        let eps_vir = vec![0.3f64, 0.9f64];
        let quad_freqs = vec![0.1f64, 0.5, 1.0];

        let a =
            eval_eigenvalues_at_frequencies(&eigenvectors, &b_ov, &eps_occ, &eps_vir, &quad_freqs)
                .unwrap();
        let b = eval_eigenvalues_at_frequencies_budgeted(
            &eigenvectors,
            &b_ov,
            &eps_occ,
            &eps_vir,
            &quad_freqs,
            None,
        )
        .unwrap();
        assert_eq!(a, b);
    }

    // ──────────────── trace_log_summand_term (λ → 1 cancellation) ────────────────

    /// `(λ, f(λ) = ln λ + 1 − λ)` with `f` from mpmath at 300 bits, evaluated at
    /// the EXACT f64 `λ` listed (so the reference measures the formula, not the
    /// rounding of `1 + x`). Generated by:
    /// `x = mpf(lam) - 1; print(nstr(log1p(x) - x, 21))`.
    const TRACE_LOG_REFERENCE: &[(f64, f64)] = &[
        (1.00000000000001, -4.99201041585168207765e-29),
        (1.000000000001, -5.00088904533664359657e-25),
        (1.0000000001, -5.0000008270704108047e-21),
        (1.00000001, -4.99999990589195799987e-17),
        (1.000001, -4.9999966658465011079e-13),
        (1.00001, -4.99996666698217605181e-11),
        (1.0001, -4.9996666916635656022e-9),
        (1.001, -4.99666916466723166501e-7),
        (1.01, -4.96691468319172397231e-5),
        (1.1, -4.6898201956751480304e-3),
        (1.2, -1.76784432060453663868e-2),
        (1.2499999, -2.68564286857934325565e-2),
        (1.2500001, -2.68564686857934559109e-2),
        (0.999999999, -4.9999997205140224181e-19),
        (0.9999, -5.00033335833423204863e-9),
        (0.99, -5.03358535014412732638e-5),
        (0.8, -2.31435513142097446641e-2),
        (0.3, -5.03972804325936018528e-1),
        (1e-5, -1.05129354649702283383e+1),
        (1e-10, -2.20258509300404568037e+1),
        (1.5, -9.4534891891835618022e-2),
        (2.0, -3.06852819440054690583e-1),
        (3.0, -9.01387711331890308605e-1),
        (10.0, -6.69741490700595431598),
        (100.0, -9.4394829814011908632e+1),
        (10000.0, -9.98978965962802381726e+3),
    ];

    fn literal_trace_log(lam: f64) -> f64 {
        lam.ln() + (1.0 - lam)
    }

    /// Exactness anchor: the helper matches a 300-bit reference to a few ulp
    /// on BOTH branches and both sides of λ = 1, while the literal form loses
    /// digits as `~u/|x|` near λ = 1.
    ///
    /// Measured (glibc libm): helper max rel err 2.1e-16 on the series
    /// branch, 3.9e-16 on the `ln λ − x` branch; literal form 1.1e-2 at
    /// x = 1e-14, 8.4e-7 at 1e-10, 2.6e-9 at 1e-8, 1.6e-11 at 1e-5,
    /// 1.4e-13 at 1e-3, 7.5e-15 at 1e-2.
    /// TOL = 5e-15 is ~13x the helper's worst case; the literal form misses it
    /// at all 10 points with |x| <= 1e-2 (1.01 and 0.99 sit just above
    /// 1e-2 in f64, so they are not counted).
    ///
    /// Mutation ledger: replacing the helper's body with the literal form
    /// fails this test (first failing point x = 1e-14, rel err ~1e-2). So does
    /// `ln_1p(x) - x` alone (same point, rel err 1.1e-2): it still cancels.
    /// Using `ln_1p(x) - x` in the `|x| >= 0.25` branch fails here at
    /// λ = 1e-5 (rel err 4.3e-13; 3.8e-9 at λ = 1e-10) and fails the bitwise
    /// check in `..._matches_literal_away_from_unity`.
    #[test]
    fn trace_log_summand_term_matches_high_precision_reference() {
        const TOL: f64 = 5e-15;
        let (mut worst_series, mut worst_literal) = (0.0f64, 0.0f64);
        let mut literal_misses = 0usize;
        let mut near_one = 0usize;
        for &(lam, want) in TRACE_LOG_REFERENCE {
            let got = trace_log_summand_term(lam);
            let rel = ((got - want) / want).abs();
            if (lam - 1.0).abs() < TRACE_LOG_SERIES_CUTOFF {
                worst_series = worst_series.max(rel);
            } else {
                worst_literal = worst_literal.max(rel);
            }
            assert!(
                rel < TOL,
                "helper at lam={lam:e}: got {got:.17e}, want {want:.17e}, rel {rel:.2e}"
            );
            if (lam - 1.0).abs() <= 1e-2 {
                near_one += 1;
                let lit = literal_trace_log(lam);
                if ((lit - want) / want).abs() >= TOL {
                    literal_misses += 1;
                }
            }
        }
        // The bar must discriminate: the literal form has to fail it near 1.
        assert_eq!(
            literal_misses, near_one,
            "literal form met TOL at some |x| <= 1e-2 point; the bar is not discriminating"
        );
        eprintln!(
            "trace_log_summand_term worst rel err vs 300-bit ref: series {worst_series:.2e}, \
             ln-lambda branch {worst_literal:.2e}"
        );
    }

    /// Where the literal form is accurate (λ far from 1) the helper must agree
    /// with it bit for bit: the `|x| >= 0.25` branch IS the literal form.
    #[test]
    fn trace_log_summand_term_matches_literal_away_from_unity() {
        for &lam in &[
            1e-10f64, 1e-5, 0.3, 0.75, 1.3, 1.5, 2.0, 3.0, 7.25, 10.0, 100.0, 1e4, 1e8,
        ] {
            let h = trace_log_summand_term(lam);
            let lit = literal_trace_log(lam);
            assert_eq!(
                h.to_bits(),
                lit.to_bits(),
                "lam={lam}: helper {h:.17e} vs literal {lit:.17e} must be bit-identical"
            );
        }
    }

    /// The two branches agree across the series cutoff (no seam).
    #[test]
    fn trace_log_summand_term_is_continuous_at_the_series_cutoff() {
        for sign in [1.0f64, -1.0] {
            let below = 1.0 + sign * TRACE_LOG_SERIES_CUTOFF * (1.0 - 1e-12);
            let above = 1.0 + sign * TRACE_LOG_SERIES_CUTOFF * (1.0 + 1e-12);
            let (fb, fa) = (trace_log_summand_term(below), trace_log_summand_term(above));
            // f ~ x², so the 2e-12 relative step in x moves f by ~4e-12
            // relative; 1e-10 allows that and rejects a branch mismatch.
            let rel = ((fa - fb) / fb).abs();
            assert!(
                rel < 1e-10,
                "seam at sign {sign}: {fb:.17e} vs {fa:.17e} ({rel:.2e})"
            );
        }
    }

    // ────────────── log-det (LU) vs eigenvalue path equivalence ──────────────

    /// The core identity the LU route rests on, at the level of a single
    /// dielectric matrix: `ln det(ε) + tr(I − ε) ≡ Σ_α [ln λ_α + (1 − λ_α)]`.
    #[test]
    fn trace_log_summand_matches_eigenvalue_sum() {
        // A small SPD matrix standing in for ε̃(iω).
        let eps = ndarray::array![[3.0f64, 0.4, -0.2], [0.4, 2.5, 0.7], [-0.2, 0.7, 4.0]];
        let evals =
            ferric_core::linalg::eigvalsh_dc(&eps, ferric_core::linalg::Uplo::Upper).unwrap();
        let eig_way: f64 = evals.iter().map(|&l| l.ln() + (1.0 - l)).sum();
        let lu_way = dielectric_trace_log_summand(&eps, "test").unwrap();
        assert!(
            (lu_way - eig_way).abs() < 1e-12,
            "LU summand {lu_way} vs eigenvalue sum {eig_way}"
        );
    }

    /// End-to-end equivalence on the same tiny system the eigenvalue-path
    /// regression tests use: the RPA correlation ENERGY computed via the LU
    /// log-det evaluator must match the energy computed from the eigenvalue
    /// tensor to round-off. This is the gate that makes the substitution safe.
    #[test]
    fn logdet_energy_matches_eigenvalue_energy() {
        let eigenvectors = ndarray::array![[1.0f64, 0.0], [0.0, 1.0]];
        let b_ov = ndarray::array![[1.0f64, 0.5], [0.3, -0.8]];
        let eps_occ = vec![-0.4f64];
        let eps_vir = vec![0.3f64, 0.9f64];
        let quad_freqs = vec![0.1f64, 0.5, 1.0];
        let quad_weights = vec![0.25f64, 0.5, 0.25];

        let evals =
            eval_eigenvalues_at_frequencies(&eigenvectors, &b_ov, &eps_occ, &eps_vir, &quad_freqs)
                .unwrap();
        let e_eig = rpa_correlation_energy(&quad_weights, &evals);

        let summands = eval_trace_log_summands_budgeted(
            &eigenvectors,
            &b_ov,
            &eps_occ,
            &eps_vir,
            &quad_freqs,
            None,
        )
        .unwrap();
        let e_lu = rpa_correlation_energy_from_summands(&quad_weights, &summands);

        assert!(
            (e_eig - e_lu).abs() < 1e-14,
            "eigenvalue-path E_c = {e_eig:.18} vs log-det-path E_c = {e_lu:.18}"
        );
    }

    /// Same equivalence, but with a budget tiny enough to force the PANELLED
    /// dielectric assembly — the log-det evaluator must share that path
    /// faithfully with its eigenvalue sibling, not just the full-width one.
    #[test]
    fn logdet_energy_matches_eigenvalue_energy_under_forced_panelling() {
        let eigenvectors = ndarray::array![[1.0f64, 0.0], [0.0, 1.0]];
        let b_ov = ndarray::array![[1.0f64, 0.5], [0.3, -0.8]];
        let eps_occ = vec![-0.4f64];
        let eps_vir = vec![0.3f64, 0.9f64];
        let quad_freqs = vec![0.1f64, 0.5, 1.0];
        let quad_weights = vec![0.25f64, 0.5, 0.25];
        // Must stay below the n_workers=1 fast-path floor (96 bytes for
        // m=nov=2) so panelling is forced at EVERY ambient thread count — see
        // the sibling test `eval_eigenvalues_at_frequencies_budgeted_forced_
        // panel_matches_manual_reference` for the full derivation. A budget of 200
        // silently takes the full-width path at RAYON_NUM_THREADS=1..2.
        let tiny_budget = 64usize;

        let n_workers = rayon::current_num_threads().max(1);
        assert_eq!(
            quad_panel_width(2, 2, n_workers, Some(tiny_budget)),
            1,
            "tiny budget must force panelling for this test to mean anything \
             (n_workers={n_workers})"
        );

        let evals = eval_eigenvalues_at_frequencies_budgeted(
            &eigenvectors,
            &b_ov,
            &eps_occ,
            &eps_vir,
            &quad_freqs,
            Some(tiny_budget),
        )
        .unwrap();
        let e_eig = rpa_correlation_energy(&quad_weights, &evals);

        let summands = eval_trace_log_summands_budgeted(
            &eigenvectors,
            &b_ov,
            &eps_occ,
            &eps_vir,
            &quad_freqs,
            Some(tiny_budget),
        )
        .unwrap();
        let e_lu = rpa_correlation_energy_from_summands(&quad_weights, &summands);

        assert!(
            (e_eig - e_lu).abs() < 1e-14,
            "panelled: eigenvalue E_c = {e_eig:.18} vs log-det E_c = {e_lu:.18}"
        );
    }

    /// The per-ω open-shell assembly this loop replaced, verbatim: both
    /// projections `Vᵀ B_σ` re-formed at every ω, `(I + Π_α) + Π_β` from two
    /// full DSYRKs. The oracle for the hoisted loop.
    fn unrestricted_per_omega_reference(
        v: &Array2<f64>,
        chans: [&RpaChannel; 2],
        omega: f64,
    ) -> Array2<f64> {
        use crate::sternheimer::{build_scale_factors_with_prefactor, syrk_aat};
        use ndarray::{Axis, Zip};
        let m = v.ncols();
        let mut eps_mat = Array2::<f64>::eye(m);
        for c in chans {
            let scale = build_scale_factors_with_prefactor(c.eps_occ, c.eps_vir, omega, 2.0);
            let mut rhs = v.t().dot(c.b_ov);
            Zip::from(&mut rhs)
                .and_broadcast(scale.view().insert_axis(Axis(0)))
                .for_each(|x, &f| *x *= f);
            eps_mat += &syrk_aat(&rhs);
        }
        eps_mat
    }

    /// An open-shell model with different α/β space sizes (3x4 and 2x5), an
    /// orthonormal 5-column subspace of a 9-function aux basis.
    #[allow(clippy::type_complexity)]
    fn unrestricted_model() -> (
        Array2<f64>,
        (Array2<f64>, Vec<f64>, Vec<f64>),
        (Array2<f64>, Vec<f64>, Vec<f64>),
    ) {
        use ndarray_linalg::QR;
        let naux = 9;
        let (q, _) = fill(naux, 5, 3).qr().unwrap();
        let a = (
            fill(naux, 12, 5) * 0.3,
            vec![-1.1, -0.8, -0.6],
            vec![0.1, 0.3, 0.7, 1.2],
        );
        let b = (
            fill(naux, 10, 9) * 0.3,
            vec![-1.0, -0.7],
            vec![-0.1, 0.2, 0.5, 0.9, 1.4],
        );
        (q, a, b)
    }

    /// Hoisting `y_σ = Vᵀ B_σ` out of the open-shell frequency loop is EXACT:
    /// at full width each ω's ε̃_U is bit-for-bit the per-ω reference
    /// (same GEMM, same scale, one DSYRK per spin, same `(I + Π_α) + Π_β`
    /// order). The bar is `to_bits()`: anything weaker could not tell the
    /// rescheduling from a re-association.
    #[test]
    fn hoisted_unrestricted_dielectric_is_bitwise_the_per_omega_assembly() {
        let (v, (ba, eao, eav), (bb, ebo, ebv)) = unrestricted_model();
        let ca = RpaChannel::new(&ba, &eao, &eav);
        let cb = RpaChannel::new(&bb, &ebo, &ebv);
        let freqs = [0.0, 0.17, 0.9, 3.5, 41.0];
        let got = unrestricted_frequency_loop(
            &v,
            (&ca, &cb),
            &freqs,
            PanelAllowance::Unbudgeted,
            |_, e| Ok(e.clone()),
        )
        .unwrap();
        let bits = |x: &Array2<f64>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (k, &w) in freqs.iter().enumerate() {
            let want = unrestricted_per_omega_reference(&v, [&ca, &cb], w);
            assert!(
                (&want - &Array2::<f64>::eye(5))
                    .iter()
                    .any(|x| x.abs() > 1e-3),
                "vacuous model at w = {w}"
            );
            assert_eq!(bits(&got[k]), bits(&want), "w = {w}");
            // And the allocating single-ω entry is the same assembly.
            let single = crate::sternheimer::dielectric_matrix_unrestricted(&v, &ca, &cb, w);
            assert_eq!(bits(&single), bits(&want), "single-ω, w = {w}");
        }
    }

    /// The open-shell loop can now panel: at a 2-column panel (both spins
    /// split, ragged tails) it equals the full-width assembly to rounding.
    #[test]
    fn panelled_unrestricted_dielectric_matches_full_width() {
        let (v, (ba, eao, eav), (bb, ebo, ebv)) = unrestricted_model();
        let ca = RpaChannel::new(&ba, &eao, &eav);
        let cb = RpaChannel::new(&bb, &ebo, &ebv);
        let freqs = [0.0, 0.4, 7.0];
        let run = |allowance| {
            unrestricted_frequency_loop(&v, (&ca, &cb), &freqs, allowance, |_, e| Ok(e.clone()))
                .unwrap()
        };
        let full = run(PanelAllowance::Unbudgeted);
        let m = v.ncols();
        // Room for exactly 2 columns per worker at the sizing worker count,
        // beside the worker's two (m, m) planes.
        let workers = panel_sizing_workers();
        let allowance = PanelAllowance::Scratch(workers * (m * 2 + 2 * m * m) * 8);
        assert_eq!(unrestricted_panel_width(m, 12, workers, allowance), 2);
        let narrow = run(allowance);
        for (a, b) in full.iter().zip(&narrow) {
            let d = (a - b).iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
            assert!(d < 1e-14, "panelled vs full width: {d:e}");
        }
    }

    /// Under a budget that forces panelling, the closed-shell frequency loops
    /// return bit-for-bit the same per-frequency eigenvalues and energy in a
    /// 2-worker and a 6-worker pool. The fixture is non-vacuous: sized from
    /// the LIVE worker count (the old rule) the two pools would take
    /// different panel widths, both below full width, and those widths give
    /// a bitwise-different dielectric. (The energy alone does not see it on
    /// this fixture, the eigenvalues do: the old rule fails here.)
    #[test]
    fn budget_bound_rpa_energy_is_identical_at_2_and_6_threads() {
        let (naux, m, nocc, nvir) = (11usize, 7usize, 4usize, 30usize);
        let nov = nocc * nvir;
        let eigenvectors = fill(naux, m, 21);
        let b_ov = fill(naux, nov, 22) * 1.5;
        let eps_occ: Vec<f64> = (0..nocc).map(|i| -0.9 + 0.1 * i as f64).collect();
        let eps_vir: Vec<f64> = (0..nvir).map(|a| 0.05 + 0.07 * a as f64).collect();
        let (freqs, weights) = crate::quadrature::gauss_legendre_nodes(16, 0.5);
        // Scratch for 13 columns per worker at the nominal 8 workers.
        let scratch = NOMINAL_PANEL_WORKERS * (m * 13 + m * m) * 8;
        let allowance = PanelAllowance::Scratch(scratch);
        let (k2, k6) = (
            quad_panel_width_beside(m, nov, 2, scratch),
            quad_panel_width_beside(m, nov, 6, scratch),
        );
        assert!(
            k2 != k6 && k2 < nov && k6 < nov,
            "vacuous fixture: live-count widths {k2} / {k6} of {nov}"
        );
        assert!(panel_width(m, nov, panel_sizing_workers(), allowance) < nov);
        // ... and the two live-count widths change the bits of ε̃ itself, so
        // a width that tracked the pool would change what the loop returns.
        let y = eigenvectors.t().dot(&b_ov);
        let eps_at_width = |k: usize| -> Vec<u64> {
            let scale = crate::sternheimer::build_scale_factors(&eps_occ, &eps_vir, freqs[3]);
            let mut rhs = Array2::<f64>::zeros((m, k));
            let mut out = Array2::<f64>::zeros((m, m));
            crate::sternheimer::dielectric_matrix_from_projection_into_panelled(
                &y, &scale, &mut rhs, &mut out,
            );
            out.iter().map(|x| x.to_bits()).collect()
        };
        assert_ne!(
            eps_at_width(k2),
            eps_at_width(k6),
            "vacuous fixture: widths {k2} and {k6} give bitwise the same dielectric"
        );
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let evals = eval_eigenvalues_panelled(
                        &eigenvectors,
                        &b_ov,
                        (&eps_occ, &eps_vir),
                        &freqs,
                        allowance,
                    )
                    .unwrap();
                    let s = eval_trace_log_summands_panelled(
                        &eigenvectors,
                        &b_ov,
                        (&eps_occ, &eps_vir),
                        &freqs,
                        allowance,
                    )
                    .unwrap();
                    let e = rpa_correlation_energy_from_summands(&weights, &s);
                    let bits: Vec<u64> = evals.iter().map(|x| x.to_bits()).collect();
                    (e, bits)
                })
        };
        let ((e2, l2), (e6, l6)) = (at(2), at(6));
        assert!(e2.abs() > 1e-4, "vacuous energy {e2}");
        assert_eq!(
            e2.to_bits(),
            e6.to_bits(),
            "E(2) = {e2:.17e}, E(6) = {e6:.17e}"
        );
        assert_eq!(
            l2, l6,
            "per-frequency eigenvalues differ between 2 and 6 threads"
        );
    }

    /// The same at 1, 4 and 12 threads, past the nominal 8 (where the old
    /// `max(live, 8)` rule took a narrower panel at 12), with `m` above
    /// `SYRK_TILE` so the dielectrics run through the tiled SYRK; the aux
    /// log-det loop, the eigenvalue loop and the panel-outer loop alike.
    #[test]
    fn budget_bound_rpa_bits_are_identical_at_1_4_and_12_threads() {
        use crate::panel_freq::{dielectrics_over_panels, DenseOvPanels};
        let (m, nocc, nvir) = (crate::sternheimer::SYRK_TILE + 21, 3usize, 23usize);
        let nov = nocc * nvir;
        let b_ov = fill(m, nov, 31) * 0.2;
        let eps_occ: Vec<f64> = (0..nocc).map(|i| -0.9 + 0.1 * i as f64).collect();
        let eps_vir: Vec<f64> = (0..nvir).map(|a| 0.05 + 0.07 * a as f64).collect();
        let (freqs, _) = crate::quadrature::gauss_legendre_nodes(12, 0.5);
        // Scratch for 17 columns per worker at the nominal 8 workers.
        let scratch = NOMINAL_PANEL_WORKERS * (m * 17 + m * m) * 8;
        let allowance = PanelAllowance::Scratch(scratch);
        let w = panel_width(m, nov, panel_sizing_workers(), allowance);
        assert!(w < nov, "not panelled: {w} of {nov}");
        assert_ne!(
            w,
            quad_panel_width_beside(m, nov, 12, scratch),
            "vacuous: the old rule takes the same width at 12 threads"
        );
        let scales: Vec<_> = freqs
            .iter()
            .map(|&o| crate::sternheimer::build_scale_factors(&eps_occ, &eps_vir, o))
            .collect();
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let s = eval_trace_log_summands_aux_panelled(
                        &b_ov, &eps_occ, &eps_vir, &freqs, allowance,
                    )
                    .unwrap();
                    let eye = Array2::<f64>::eye(m);
                    let ev = eval_eigenvalues_panelled(
                        &eye,
                        &b_ov,
                        (&eps_occ, &eps_vir),
                        &freqs[..3],
                        allowance,
                    )
                    .unwrap();
                    let eps =
                        dielectrics_over_panels(&mut DenseOvPanels::new(b_ov.view(), w), &scales)
                            .unwrap();
                    let mut bits: Vec<u64> = s.iter().map(|x| x.to_bits()).collect();
                    bits.extend(ev.iter().map(|x| x.to_bits()));
                    bits.extend(eps.iter().flat_map(|e| e.iter().map(|x| x.to_bits())));
                    bits
                })
        };
        let one = at(1);
        assert_eq!(one, at(4), "1 vs 4 threads");
        assert_eq!(one, at(12), "1 vs 12 threads");
        assert_eq!(one, at(64), "1 vs 64 threads");
    }

    /// Catches: a loop that builds a scratch set per pool worker instead of per
    /// worker its allowance has room for, and one that refuses or changes its
    /// answer when only one worker's scratch fits. On 1, 4 and 64 threads a loop
    /// with room for two workers builds at most two scratch sets, one with no
    /// room builds one, and the values come back in frequency order.
    #[test]
    fn a_frequency_loop_builds_no_more_scratch_than_its_allowance_holds() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let freqs: Vec<f64> = (0..20).map(|k| 0.1 + 0.3 * k as f64).collect();
        let want: Vec<f64> = freqs.iter().map(|w| w * w).collect();
        let unit = 4096usize;
        let run = |threads: usize, allowance: PanelAllowance| {
            let built = AtomicUsize::new(0);
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    per_frequency(
                        &freqs,
                        (unit, allowance),
                        || built.fetch_add(1, Ordering::SeqCst),
                        |_, w| Ok(w * w),
                    )
                })
                .unwrap();
            assert_eq!(got, want, "{threads} threads, {allowance:?}");
            built.into_inner()
        };
        for (threads, two) in [(1, 1), (4, 2), (64, 2)] {
            assert_eq!(run(threads, PanelAllowance::Scratch(2 * unit)), two);
            assert_eq!(run(threads, PanelAllowance::Scratch(unit - 1)), 1);
            assert_eq!(run(threads, PanelAllowance::NoRoom), 1);
        }
        // Not vacuous: with room for more, a wide pool does build more.
        let ample = PanelAllowance::Scratch(1000 * unit);
        assert!(run(64, ample) > 2 && run(64, ample) <= NOMINAL_PANEL_WORKERS);
    }

    /// The aux log-det loop at an allowance that holds ONE worker's scratch
    /// runs on 1, 4 and 64 threads, with one set of bits.
    #[test]
    fn one_workers_scratch_gives_the_same_bits_on_any_pool() {
        let (m, nocc, nvir) = (30usize, 3usize, 11usize);
        let nov = nocc * nvir;
        let b_ov = fill(m, nov, 5) * 0.2;
        let eps_occ: Vec<f64> = (0..nocc).map(|i| -0.9 + 0.1 * i as f64).collect();
        let eps_vir: Vec<f64> = (0..nvir).map(|a| 0.05 + 0.07 * a as f64).collect();
        let (freqs, _) = crate::quadrature::gauss_legendre_nodes(12, 0.5);
        let allowance = PanelAllowance::Scratch(scratch_bytes(m, 1, 1));
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    eval_trace_log_summands_aux_panelled(
                        &b_ov, &eps_occ, &eps_vir, &freqs, allowance,
                    )
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
                })
        };
        let one = at(1);
        assert_eq!(one, at(4), "1 vs 4 threads");
        assert_eq!(one, at(64), "1 vs 64 threads");
        // The full-width loop is the reference for the numbers themselves:
        // both sum `nov` terms, so they agree to a few hundred ulps.
        let full = eval_trace_log_summands_aux_panelled(
            &b_ov,
            &eps_occ,
            &eps_vir,
            &freqs,
            PanelAllowance::Unbudgeted,
        )
        .unwrap();
        for (a, b) in one.iter().zip(&full) {
            let d = (f64::from_bits(*a) - b).abs();
            assert!(d <= 1e3 * f64::EPSILON * m as f64, "{d:e}");
        }
    }
}
