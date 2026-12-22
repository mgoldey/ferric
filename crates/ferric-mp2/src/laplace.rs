//! # RI-Laplace MP2
//!
//! This module implements the Resolution of Identity (RI) Laplace-transform MP2 method.
//!
//! ## Theory
//! The canonical MP2 correlation energy is given by:
//! $$E_{corr} = -\sum_{iajb} \frac{(ia|jb)[2(ia|jb) - (ib|ja)]}{\epsilon_a + \epsilon_b - \epsilon_i - \epsilon_j}$$
//!
//! Using the Laplace transform identity for the denominator:
//! $$\frac{1}{x} = \int_0^\infty e^{-tx} dt \approx \sum_k w_k e^{-t_k x}$$
//!
//! The correlation energy can be expressed as an integral over the Laplace parameter $t$.
//! In the RI approximation, the energy factorizes into Coulomb ($J$) and Exchange ($K$)
//! traces that can be evaluated efficiently in either the MO or AO basis.
//!
//! ## Implementation
//! This module provides two implementations:
//! 1. **MO-based (`compute_mo`)**: Transforms the 3-center integrals to the MO basis.
//!    This is $O(N^4)$ and used primarily for validating the quadrature convergence.
//! 2. **AO/MO hybrid (`compute_ao`)**: J term in AO basis via pseudo-densities (supports
//!    future sparse path); K term in MO basis via blocked wide-GEMM Gram contraction
//!    (`laplace_exchange_energy`) on τ-weighted amplitudes hoisted out of the point loop.
//!
//! ## Reference
//! Häser & Almlöf, J. Chem. Phys. 96, 489 (1992).
//! Takatsuka, Ten-no, Hackbusch, J. Chem. Phys. 129, 044112 (2008).

use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_quadrature::LaplaceQuadrature;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ndarray::Array2;

use crate::boys::{
    boys_localize_checked, build_domains, build_pseudo_density_occ_sparse,
    build_pseudo_density_vir_sparse,
};
use crate::rimp2::active_occ;

/// Effective per-task memory budget for the quadrature-point closures.
///
/// The J and K terms both allocate large per-point intermediates INSIDE the
/// `par_iter` over quadrature points, so every resident buffer is multiplied by
/// the number of rayon worker threads. We derive a per-task ceiling by dividing
/// the process-wide 3-index budget by a FIXED nominal worker count
/// ([`NOMINAL_TASK_WORKERS`]) — deliberately not the ambient one, see below —
/// then reserve a fraction of that for the blocked intermediates.
///
/// # Three defects fixed here
///
/// **1. The caller's budget was discarded.** This function used to call
/// `resolve_budget_bytes(None)`, throwing away `LaplaceMp2::memory_budget_bytes`
/// and re-resolving from the environment. That is the exact bug
/// [`LaplaceMp2::memory_budget_bytes`]'s own doc records fixing for the other
/// paths in this file (`compute_mo`, `compute_ao`, `compute_sos_*` all thread it
/// correctly) — this helper was simply missed in that pass, so a caller passing
/// an explicit ceiling still had its per-task blocking sized against whatever
/// the environment happened to say. It now takes `explicit` and threads it
/// through, and every call site passes `self.memory_budget_bytes`.
///
/// **2. The 64 MiB floor could EXCEED the per-task share, silently.** The old
/// `(total / threads).max(64 MiB)` looks conservative but inverts at small
/// budgets: at a 2 GiB budget with 32 threads the derived share is exactly
/// 64 MiB and the floor binds, so the real aggregate peak is
/// `32 × 64 MiB = 2 GiB` — the entire budget, with the per-thread division
/// defeated and nothing said about it. Below that the floor is strictly larger
/// than the share and the aggregate OVERSHOOTS the budget outright.
///
/// The floor still exists — a per-task ceiling of a few bytes would block the
/// panels down to width 1 and make no progress — but when it binds, that is now
/// stated on stderr instead of silently absorbed. The message names the
/// actionable fix (raise the budget), matching how the floored-band warnings in
/// `ferric-cc`'s (T) drivers read.
///
/// **3. The ENERGY depended on `RAYON_NUM_THREADS`.** This is the reason the
/// divisor is now a constant. The division used to be by
/// `rayon::current_num_threads()`, and this function's return value sizes two
/// panel widths that each k-block a floating-point accumulation:
///
/// * `block_mu` (`compute_ao`, `compute_sos_ao`) blocks
///   `j_mat += &m_panel.dot(&n_panel.t())` in [`laplace_ao_coulomb_energy`] —
///   a partial-sum accumulation over the μ axis, so the number of partial sums
///   is `nbas / block_mu`.
/// * `block_p` blocks `(0..naux).step_by(block_p).map(..).sum()` in
///   [`laplace_exchange_energy`] — the number of partial sums IS
///   `naux / block_p`.
///
/// k-blocking a reduction is a float reassociation — a coarse pairwise
/// summation whose grouping changes the rounding, measured at ~7e-15 per
/// odd-vs-even split by `three_index_source.rs`'s `DRESS_ROW_BLOCK`. So the same
/// molecule, basis and `budget_gb` returned different last digits under
/// `RAYON_NUM_THREADS=1` (share = total) and `=12` (share = total/12): a 12x
/// swing in both widths, from ambient machine state that is not part of the
/// configuration.
///
/// `rimp2::mo_stream_chunk_for` states the rule this now follows, and
/// `mwe_mo_stream_chunk_budget.rs` CONTRACT 5 pins it for that path: a width
/// that k-blocks a reduction may derive from the BUDGET — same config, same
/// answer — but never from the ambient thread count, free memory, or wall
/// clock. `mwe_laplace_width_is_thread_independent.rs` pins it here.
///
/// The cost of the constant divisor is honest and bounded: on a box with more
/// than [`NOMINAL_TASK_WORKERS`] active workers the aggregate peak can exceed
/// the budget by `n_workers / NOMINAL_TASK_WORKERS`, so an over-subscribed run
/// warns (below). The alternative — keeping the ambient divisor — buys budget
/// precision by making the reported energy unreproducible, which is the worse
/// trade: a memory bound that is 8x loose is a performance problem, an energy
/// that moves with the thread count is a correctness one.
/// Smallest per-task ceiling that still lets the blocked panels make
/// meaningful progress.
const MIN_PER_TASK: usize = 64 * 1024 * 1024;

/// The worker count the per-task share is computed against.
///
/// A FIXED constant, not `rayon::current_num_threads()`. See defect 3 in
/// [`per_task_budget_bytes`]'s doc: this divisor sizes two k-blocking widths, so
/// an ambient divisor made the reported energy a function of
/// `RAYON_NUM_THREADS`. 8 is the nominal shared-box worker count on the
/// machines ferric is developed and benchmarked on; a run with more active
/// workers than this warns via [`warn_if_task_workers_exceed_nominal`] rather
/// than silently re-sizing the panels.
const NOMINAL_TASK_WORKERS: usize = 8;

fn per_task_budget_bytes(explicit: Option<usize>) -> usize {
    let total = ferric_core::memory::resolve_budget_bytes(explicit);
    let share = total / NOMINAL_TASK_WORKERS;
    // The floor is a memory statement, not a numerics one: it never varies with
    // anything ambient, so a floored run is still reproducible from its config.
    share.max(MIN_PER_TASK)
}

/// Warn when the live pool is wider than [`NOMINAL_TASK_WORKERS`].
///
/// [`per_task_budget_bytes`] divides by a constant so the panel widths — and
/// hence the energy — do not move with the thread count. The memory consequence
/// is real and belongs on stderr: with `n` active workers each holding one
/// per-point panel set, the aggregate peak is `n / NOMINAL_TASK_WORKERS` times
/// the per-task share.
///
/// Deliberately a SEPARATE function from the width computation. Folding this
/// check into `per_task_budget_bytes` is what coupled the two in the first
/// place: the moment an ambient quantity can change the returned bytes, it can
/// change the fold order. Here it can only change what is printed.
fn warn_if_task_workers_exceed_nominal(explicit: Option<usize>, stage: &str) {
    let workers = rayon::current_num_threads().max(1);
    if workers <= NOMINAL_TASK_WORKERS {
        return;
    }
    let total = ferric_core::memory::resolve_budget_bytes(explicit);
    let share = per_task_budget_bytes(explicit);
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "ferric WARNING [Laplace-MP2 {stage}]: {workers} rayon workers are active but the \
         per-task panel ceiling is sized for {NOMINAL_TASK_WORKERS} ({:.2} GiB each, from a \
         {:.2} GiB budget), so the aggregate per-point peak may reach {:.2} GiB — ABOVE the \
         budget. The ceiling is deliberately NOT divided by the live worker count: it sizes a \
         k-blocking width, and an ambient divisor would make the reported energy depend on \
         RAYON_NUM_THREADS. To bring the peak back under the budget, lower RAYON_NUM_THREADS \
         to {NOMINAL_TASK_WORKERS} or raise [memory] budget_gb / FERRIC_MEM_BUDGET_GB \
         (either leaves the energy unchanged only if you keep the budget fixed).",
        gib(share),
        gib(total),
        gib(share.saturating_mul(workers)),
    );
}

/// Test hook for [`per_task_budget_bytes`].
///
/// `mwe_laplace_width_is_thread_independent.rs` needs to call this under pinned
/// rayon pools of several sizes. Exposed for the same reason
/// `rimp2::mo_stream_chunk_for_test` and
/// `ferric_rpa::properties::dipole_band_width_for_test` are: a width that
/// k-blocks a reduction must be observable from a test that controls the worker
/// count, because a test using the ambient pool cannot see a worker-dependent
/// defect at all.
#[doc(hidden)]
pub fn per_task_budget_bytes_for_test(explicit: Option<usize>) -> usize {
    per_task_budget_bytes(explicit)
}

/// The two panel widths [`per_task_budget_bytes`] sizes, for tests.
///
/// Returns `(block_mu, block_p)` for the given shape, computed with the SAME
/// expressions as `compute_ao` and [`laplace_exchange_energy`].
///
/// # Why a test needs these and not just the byte ceiling
///
/// Both widths end in a `clamp(1, ..)` at full width. A budget large enough to
/// reach that clamp yields full width at EVERY worker count, so a thread-
/// invariance test run at such a budget passes whether or not the divisor is
/// ambient — it measures the clamp, not the mechanism. Measured on
/// water/cc-pVDZ (nbas=24, naux=84): full width needs only a 0.7 MiB share, far
/// below the 64 MiB [`MIN_PER_TASK`] floor, so on water these widths can never
/// bind and the defect is unreachable at that scale.
///
/// A test must therefore assert its own regime is one where the widths actually
/// vary. Benzene/cc-pVDZ at a 0.5 GiB budget is the smallest such point:
/// `block_p` was 362/181/120/45 at 1/2/3/12 workers under the ambient divisor,
/// and is a constant 45 now.
#[doc(hidden)]
pub fn laplace_panel_widths_for_test(
    explicit: Option<usize>,
    naux: usize,
    nbas: usize,
    nocc: usize,
) -> (usize, usize) {
    let task_budget = per_task_budget_bytes(explicit);
    let mu_row_bytes = naux.max(1) * nbas.max(1) * 8 * 2;
    let block_mu = (task_budget / mu_row_bytes.max(1)).clamp(1, nbas.max(1));
    // Mirrors laplace_exchange_energy: rows = naux*nocc, one P contributes
    // nocc rows x (naux*nocc) cols x 8 bytes to y_blk.
    let rows = naux.max(1) * nocc.max(1);
    let row_bytes = rows.max(1) * nocc.max(1) * 8;
    let block_p = (task_budget / row_bytes.max(1)).clamp(1, naux.max(1));
    (block_mu, block_p)
}

/// Per-nonzero storage cost of a [`SparseBSlice`] entry: a `u16` column index
/// (2 bytes) plus an `f64` value (8 bytes) = 10 bytes, vs. 8 bytes for the same
/// entry in the dense tensor it is built from.
const SPARSE_BYTES_PER_NNZ: usize = 10;
const DENSE_BYTES_PER_ELEM: usize = 8;

/// Peak resident bytes for the AO/SOS Laplace dressing-and-sparsify stage.
///
/// # What is actually co-resident, and when
///
/// `into_shape_with_order` is a zero-copy reshape for a contiguous row-major
/// array (`ndarray::impl_methods::into_shape_with_order_impl` takes `self` by
/// value and only rewrites strides — verified against ndarray 0.16.1's
/// source), so `eri3_ao -> eri3_flat` and `b_flat_ao -> b_ao` do NOT double
/// the tensor count: `eri3_flat` IS `eri3_ao`'s allocation, and `b_ao` IS
/// `b_flat_ao`'s. The dressing GEMM (`dress_with_metric`) allocates one
/// genuinely new tensor (`b_flat_ao`); `eri3_flat` is dropped explicitly right
/// after that call (its only use), well before `b_sparse` is built. So the dressing peak
/// really is 2 dense tensors + the metric, matching the pre-flight fired
/// before any of them are allocated.
///
/// The uncharged peak is a DIFFERENT stage: `b_sparse` (`Vec<SparseBSlice>`,
/// built from `b_ao` via `SparseBSlice::from_dense`) is constructed WHILE
/// `b_ao` is still alive — `drop(b_ao)` happens only after `b_sparse` (and,
/// in `compute_ao`, also the MO transform) complete. Each retained entry
/// costs [`SPARSE_BYTES_PER_NNZ`] (10 bytes: u16 col + f64 val) vs.
/// [`DENSE_BYTES_PER_ELEM`] (8 bytes) in `b_ao`, so at low fill `b_sparse` is
/// cheaper than `b_ao`, but as fill approaches 100% (a diffuse basis with the
/// 1e-12 threshold retaining nearly everything) `b_sparse` can cost UP TO
/// 1.25x `b_ao`'s size, not less. This function charges that worst case
/// (`fill = 1.0`) since fill is data-dependent and not known before the
/// tensor exists — the pre-flight must fail closed.
///
/// Measured at nbf=900/naux=2200 (this file's own "~14 GB" reference shape):
/// dense_bytes = 14.256 GB, so old peak_bytes (2·dense + metric) = 28.589 GB,
/// while the true peak at the `b_sparse` stage (dense + sparse@100% fill) is
/// 14.256 + 17.820 = 32.076 GB — about 12.2% higher than what was charged,
/// enough that a 30 GB budget would previously admit a job that needs 32 GB.
fn laplace_dressing_peak_bytes(naux: usize, nbas: usize) -> usize {
    let dense_bytes = naux
        .saturating_mul(nbas)
        .saturating_mul(nbas)
        .saturating_mul(DENSE_BYTES_PER_ELEM);
    let metric_bytes = naux
        .saturating_mul(naux)
        .saturating_mul(2)
        .saturating_mul(DENSE_BYTES_PER_ELEM);
    // Worst-case b_sparse: every entry retained, at SPARSE_BYTES_PER_NNZ each.
    let sparse_worst_bytes = naux
        .saturating_mul(nbas)
        .saturating_mul(nbas)
        .saturating_mul(SPARSE_BYTES_PER_NNZ);
    // Stage A (dressing): eri3_flat (== eri3_ao) + b_flat_ao (== b_ao), plus the metric.
    let dressing_stage = dense_bytes.saturating_mul(2).saturating_add(metric_bytes);
    // Stage B (sparsify): b_ao (dense_bytes) co-resident with b_sparse (up to
    // sparse_worst_bytes), plus the metric (v_inv_sqrt is still alive too).
    let sparsify_stage = dense_bytes
        .saturating_add(sparse_worst_bytes)
        .saturating_add(metric_bytes);
    dressing_stage.max(sparsify_stage)
}

#[doc(hidden)]
pub fn laplace_dressing_peak_bytes_for_test(naux: usize, nbas: usize) -> usize {
    laplace_dressing_peak_bytes(naux, nbas)
}

/// Row-sparse representation of a B^P slice (nbas × nbas matrix).
///
/// For each row μ, stores only the column indices and values with |B^P_{μν}| > threshold.
/// Enables O(nnz) sparse-dense matrix products M^P = B^P @ P(t) when B^P is sparse.
struct SparseBSlice {
    /// For each row μ: (col_indices, values)
    rows: Vec<(Vec<u16>, Vec<f64>)>,
    nbas: usize,
}

impl SparseBSlice {
    fn from_dense(b: &Array2<f64>, thresh: f64) -> Self {
        let nbas = b.nrows();
        let rows = (0..nbas)
            .map(|mu| {
                let row = b.row(mu);
                let mut cols = Vec::new();
                let mut vals = Vec::new();
                for (nu, &v) in row.iter().enumerate() {
                    if v.abs() > thresh {
                        cols.push(nu as u16);
                        vals.push(v);
                    }
                }
                (cols, vals)
            })
            .collect();
        Self { rows, nbas }
    }

    /// Compute rows [m0, m1) of M = self @ rhs (dense) into `out`, which must be
    /// exactly (m1-m0)*nbas long, row-major over (μ∈[m0,m1), ν).
    /// Output M[μ,ν] = Σ_{σ∈nnz(row μ)} B^P_{μσ} rhs_{σν}.
    ///
    /// `out` is caller-provided and MUST be zeroed for the columns this fills
    /// (this method overwrites, not accumulates) — we zero it here so panel
    /// buffers can be reused across μ-panels without a separate clear.
    fn mat_mul_flat_rows(&self, rhs: &Array2<f64>, m0: usize, m1: usize, out: &mut [f64]) {
        let nbas = self.nbas;
        debug_assert_eq!(out.len(), (m1 - m0) * nbas);
        out.fill(0.0);
        for mu in m0..m1 {
            let (cols, vals) = &self.rows[mu];
            let out_row = &mut out[(mu - m0) * nbas..(mu - m0 + 1) * nbas];
            for (&nu, &b_val) in cols.iter().zip(vals.iter()) {
                let rhs_row = rhs.row(nu as usize);
                for (&r, o) in rhs_row.iter().zip(out_row.iter_mut()) {
                    *o += b_val * r;
                }
            }
        }
    }

    /// Compute rows [m0, m1) of (rhs · Bᵀ) into `out` ((m1-m0)*nbas long, row-major):
    /// out[μ,ν] = Σ_{σ∈nnz(B row ν)} rhs_{μσ} B_{νσ}.
    ///
    /// With a SYMMETRIC `rhs` (the pseudo-densities P(t)/Q(t) are symmetric by
    /// construction), this equals the transposed slab (B·rhs)ᵀ[μ∈[m0,m1), ν] —
    /// i.e. N^Q[ν, μ] laid out with μ as the panel row, which is exactly the
    /// pairing the J-term trace Tr(M^P·N^Q) = Σ_μν M^P_μν N^Q_νμ needs.
    fn mat_mul_t_rows(&self, rhs: &Array2<f64>, m0: usize, m1: usize, out: &mut [f64]) {
        let nbas = self.nbas;
        debug_assert_eq!(out.len(), (m1 - m0) * nbas);
        for mu in m0..m1 {
            let rhs_row = rhs.row(mu);
            let rhs_row = rhs_row
                .as_slice()
                .expect("pseudo-density rows are contiguous");
            let out_row = &mut out[(mu - m0) * nbas..(mu - m0 + 1) * nbas];
            for (nu, o) in out_row.iter_mut().enumerate() {
                let (cols, vals) = &self.rows[nu];
                let mut acc = 0.0f64;
                for (&sigma, &v) in cols.iter().zip(vals.iter()) {
                    acc += rhs_row[sigma as usize] * v;
                }
                *o = acc;
            }
        }
    }
}

/// Result of a Laplace-transform MP2 energy calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct LaplaceMp2Result {
    /// Reference SCF energy plus `mp2_corr` (Hartree).
    pub total_energy: f64,
    /// Unscaled MP2 correlation energy, `e_os + e_ss` (Hartree).
    pub mp2_corr: f64,
    /// Opposite-spin component (Hartree).
    pub e_os: f64,
    /// Same-spin component (Hartree).
    pub e_ss: f64,
}

impl std::fmt::Display for LaplaceMp2Result {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Laplace-MP2 total: {:.10} Ha (corr: {:.10})",
            self.total_energy, self.mp2_corr
        )
    }
}

/// Laplace-transform SOS-MP2 (scaled-opposite-spin MP2) configuration.
///
/// Follows [`crate::scs::ScsMp2Config`]'s style: an explicit scaling
/// coefficient, a frozen-core count, and an optional resident-bytes ceiling.
/// There is deliberately no `c_ss` — SOS-MP2 *is* the c_ss = 0 limit, and that
/// is exactly what makes the Laplace denominator factorize (see the module-level
/// derivation on [`LaplaceMp2::compute_sos_mo`]).
#[derive(Debug, Clone)]
pub struct SosMp2Config {
    /// Opposite-spin scaling coefficient. Jung/Head-Gordon (JCP 121, 9793
    /// (2004)) fitted c_os = 1.3 for SOS-MP2; c_os = 1.0 recovers the bare
    /// opposite-spin MP2 energy `ri_mp2_spin_components(..).e_os` (up to the
    /// Laplace quadrature error) and is what the validation tests use.
    pub c_os: f64,
    /// Number of frozen core orbitals.
    pub frozen_core: usize,
    /// Number of minimax Laplace quadrature points. Must be one of {3, 5, 7}:
    /// [`ferric_quadrature::LaplaceQuadrature::new`] hard-errors otherwise
    /// rather than silently capping (see `docs`/TD-QUAD).
    pub n_quad: usize,
    /// Optional resident-bytes ceiling, threaded into the 3-index budget
    /// exactly as [`LaplaceMp2::memory_budget_bytes`]. `None` resolves via
    /// [`ferric_core::memory::resolve_budget_bytes`].
    pub memory_budget_bytes: Option<usize>,
    /// Domain radius (Bohr) for [`SosFormulation::AoSparse`]; ignored otherwise.
    ///
    /// Carried here so the CLI/Python surfaces can accept it as a plain scalar
    /// knob, but the FORMULATION is what selects sparse-vs-dense — the enum
    /// variant carries the cutoff, so an inconsistent pair is rejected at
    /// [`SosFormulation::parse_config_str`] rather than resolved by precedence.
    pub domain_cutoff_bohr: Option<f64>,
}

impl Default for SosMp2Config {
    /// Jung/Head-Gordon SOS-MP2: c_os = 1.3, all electrons correlated,
    /// 7-point minimax quadrature (the tightest supported grid).
    fn default() -> Self {
        Self {
            c_os: 1.3,
            frozen_core: 0,
            n_quad: 7,
            memory_budget_bytes: None,
            domain_cutoff_bohr: None,
        }
    }
}

/// Result of a Laplace SOS-MP2 calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct SosMp2Result {
    /// `E_SCF + sos_corr`.
    pub total_energy: f64,
    /// The scaled correlation energy `c_os * e_os`.
    pub sos_corr: f64,
    /// The UNSCALED Laplace opposite-spin correlation energy. Comparable
    /// directly against `ri_mp2_spin_components(..).e_os`.
    pub e_os: f64,
    /// The `c_os` that was applied, echoed for provenance.
    pub c_os: f64,
    /// Quadrature points actually used.
    pub n_quad: usize,
}

impl std::fmt::Display for SosMp2Result {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SOS-MP2 total: {:.10} Ha (c_os={:.2}, n_quad={})",
            self.total_energy, self.c_os, self.n_quad
        )
    }
}

/// Laplace-MP2 exchange (K) trace for one quadrature point.
///
/// Given the τ-weighted RI amplitudes `b_t` in MO basis, shaped
/// `(naux, nocc*nvir)` row-major so that `b_t[P, i*nvir + a] = B^P_ia(t)`,
/// compute
/// ```text
/// e_exch = Σ_{P,i,Q,j} G_PQ[i,j] · G_PQ[j,i],   G_PQ[i,j] = Σ_a B^P_ia B^Q_ja.
/// ```
///
/// Reshaping `b_t` to `X[(P,i), a]` of shape `(naux*nocc) × nvir` is free
/// (the storage is already contiguous in that order), so `Y = X Xᵀ` gives
/// `Y[(P,i),(Q,j)] = G_PQ[i,j]` in a SINGLE wide GEMM per row-block. We block
/// the leading `(P,i)` index so the intermediate `Y_blk` stays bounded while the
/// GEMM contraction dimension (`nvir`) and inner dimension (`naux*nocc`) stay
/// wide — one large GEMM per block instead of `naux²` tiny `nocc×nocc` GEMMs.
///
/// The contraction `Σ Y[Pi,Qj]·Y[Pj,Qi]` swaps the occupied indices *within*
/// each `(P,Q)` block, so it is evaluated per `nocc×nocc` sub-block of `Y`.
pub(crate) fn laplace_exchange_energy(
    b_t: &Array2<f64>,
    naux: usize,
    nocc: usize,
    nvir: usize,
    budget_bytes: usize,
) -> f64 {
    // X[(P,i), a]: same buffer as b_t, reinterpreted (naux*nocc) × nvir.
    let x = b_t
        .view()
        .into_shape_with_order((naux * nocc, nvir))
        .expect("b_t is contiguous (naux, nocc*nvir)");
    let rows = naux * nocc;

    // The intermediate `y_blk = x_blk.dot(&x.t())` has shape
    // (block_p*nocc) × (naux*nocc), so its true footprint is
    //   block_p * nocc * (naux*nocc) * 8  =  block_rows × (naux·nocc) × 8.
    // Choose block_p (whole P's — the occupied-swap contraction needs the full
    // (P,Q) nocc×nocc sub-block inside one Y_blk) so that footprint fits the
    // per-task budget, clamped to [1, naux].
    // Bytes contributed to y_blk by one P of the block = nocc rows × ncol cols × 8.
    let row_bytes = rows.max(1) * nocc.max(1) * 8;
    let block_p = (budget_bytes / row_bytes.max(1)).clamp(1, naux.max(1));

    (0..naux)
        .step_by(block_p)
        .map(|p0| {
            let p_end = (p0 + block_p).min(naux);
            let x_blk = x.slice(ndarray::s![p0 * nocc..p_end * nocc, ..]);
            // Y_blk[(P,i),(Q,j)] = G_PQ[i,j], shape (block*nocc) × (naux*nocc):
            // one wide GEMM with inner dimension nvir.
            let y_blk = x_blk.dot(&x.t());

            // Contract: for each P in this block and every Q, sum over the
            // nocc×nocc sub-block G_PQ[i,j]*G_PQ[j,i].
            //
            // Layout: ndarray's `dot` allocates its output COLUMN-major when
            // both operands have row-stride 1 (impl_linalg.rs `set_f`), which
            // happens here exactly when nvir == 1 (x_blk strides [nvir, 1],
            // x.t() row-stride always 1). The flat-index contraction below
            // assumes C order, so normalize first — a borrow (free) in the
            // common C-order case, a copy only for the tiny nvir == 1 case.
            let mut e_blk = 0.0f64;
            let y_std = y_blk.as_standard_layout();
            let ys = y_std
                .as_slice()
                .expect("as_standard_layout is C-contiguous");
            let ncol = naux * nocc;
            for pi_local in 0..(p_end - p0) {
                for q in 0..naux {
                    // G_PQ[i,j] = y_blk[pi_local*nocc + i, q*nocc + j]
                    // G_PQ[j,i] = y_blk[pi_local*nocc + j, q*nocc + i]
                    let base_i = pi_local * nocc; // block-local row base for occ i
                    let col_base = q * nocc;
                    for i in 0..nocc {
                        let row_i = (base_i + i) * ncol + col_base;
                        for j in 0..nocc {
                            let g_ij = ys[row_i + j];
                            let g_ji = ys[(base_i + j) * ncol + col_base + i];
                            e_blk += g_ij * g_ji;
                        }
                    }
                }
            }
            e_blk
        })
        .sum()
}

/// Laplace J-term (opposite-spin) energy contribution for ONE quadrature point,
/// evaluated entirely in the AO basis from the pseudo-densities.
///
/// Returns `Σ_PQ J_PQ(t)²` with
/// ```text
/// J_PQ(t) = Σ_μν M^P_μν N^Q_νμ,   M^P = B^P·P(t),   N^Q = B^Q·Q(t).
/// ```
/// This is exactly the AO-basis form of the MO Coulomb trace
/// `Σ_PQ (Σ_ia B^P_ia(t) B^Q_ia(t))²`: substituting the pseudo-densities
/// `P(t)_μν = Σ_i C_μi e^{tε_i} C_νi` and `Q(t)_μν = Σ_a C_μa e^{-tε_a} C_νa`
/// into `Tr(B^P P B^Q Q)` reproduces `Σ_ia B^P_ia e^{-t(ε_a-ε_i)} B^Q_ia`,
/// which is `J_PQ` for the τ-weighted amplitudes. No MO transform is needed,
/// which is the whole point of the AO path.
///
/// The μ axis is blocked to `block_mu` rows so the two panel buffers stay within
/// the per-task budget; the P and Q (aux) axes stay full so the Gram
/// accumulates exactly across panels.
///
/// Extracted verbatim from `compute_ao`'s per-point closure so the SOS AO path
/// reuses the identical algebra rather than restating it.
fn laplace_ao_coulomb_energy(
    b_sparse: &[SparseBSlice],
    pt: &Array2<f64>,
    qt: &Array2<f64>,
    naux: usize,
    nbas: usize,
    block_mu: usize,
) -> f64 {
    let mut j_mat = Array2::<f64>::zeros((naux, naux));
    let mut m0 = 0;
    while m0 < nbas {
        let m1 = (m0 + block_mu).min(nbas);
        let pw = m1 - m0; // panel width in μ rows
                          // Panel buffers sized exactly pw·nbas so each Array2 row is contiguous
                          // (needed for as_slice_mut in the sparse fill methods).
        let mut m_panel = Array2::<f64>::zeros((naux, pw * nbas));
        let mut n_panel = Array2::<f64>::zeros((naux, pw * nbas));
        for p in 0..naux {
            b_sparse[p].mat_mul_flat_rows(pt, m0, m1, m_panel.row_mut(p).as_slice_mut().unwrap());
            b_sparse[p].mat_mul_t_rows(qt, m0, m1, n_panel.row_mut(p).as_slice_mut().unwrap());
        }
        j_mat += &m_panel.dot(&n_panel.t());
        m0 = m1;
    }
    j_mat.iter().map(|&x| x * x).sum()
}

/// [`laplace_ri_mp2`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
/// A system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn laplace_ri_mp2_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    n_quad: usize,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<LaplaceMp2Result, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("laplace_ri_mp2_on", rhf)?;
    laplace_ri_mp2(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        n_quad,
        frozen_core,
        memory_budget_bytes,
    )
}

/// AO-Laplace RI-MP2 via pseudo-density factorization of the denominator.
#[allow(clippy::too_many_arguments)]
pub fn laplace_ri_mp2(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    n_quad: usize,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<LaplaceMp2Result, FerricError> {
    let mut laplace = LaplaceMp2::new(n_quad);
    // Without this the CLI's `laplace-mp2` arm discarded `[memory] budget_gb`
    // entirely: `LaplaceMp2::memory_budget_bytes` exists precisely so callers
    // can set a budget without changing `compute_ao`'s signature (see the
    // field's own doc), but this entry point never set it — so only the
    // sibling `laplace-sos-mp2` arm was ever rewired when that bug was fixed.
    laplace.memory_budget_bytes = memory_budget_bytes;
    let (mp2_corr, e_os, e_ss) = laplace.compute_ao(mol, obs, dfbs, op, rhf, frozen_core, None)?;
    Ok(LaplaceMp2Result {
        total_energy: rhf.energy + mp2_corr,
        mp2_corr,
        e_os,
        e_ss,
    })
}

/// Local MP2 with Boys-localized occupied orbitals and spatial domains.
///
/// `domain_cutoff_bohr`: radius around each Boys center that defines its AO domain.
/// Orbitals whose centers are far apart contribute zero to P(t) between their domains,
/// giving linear-scaling pseudo-densities for large molecules.
// Each arg is a distinct input (system, two bases, operator, reference, and
// three independent Laplace/locality knobs) — no natural grouping.
#[allow(clippy::too_many_arguments)]
pub fn laplace_lmp2(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    n_quad: usize,
    frozen_core: usize,
    domain_cutoff_bohr: f64,
) -> Result<LaplaceMp2Result, FerricError> {
    let mut laplace = LaplaceMp2::new(n_quad);
    let (mp2_corr, e_os, e_ss) = laplace.compute_ao(
        mol,
        obs,
        dfbs,
        op,
        rhf,
        frozen_core,
        Some(domain_cutoff_bohr),
    )?;
    Ok(LaplaceMp2Result {
        total_energy: rhf.energy + mp2_corr,
        mp2_corr,
        e_os,
        e_ss,
    })
}

/// `V^{-1/2} · X` for the metric dressing of a flattened `(P|..)` tensor,
/// column-blocked over the rayon pool through
/// [`ferric_core::linalg::par_gemm`] (one-thread BLAS per fixed 128-column
/// block, so the bits do not depend on the pool size). Called outside any
/// rayon region, where a plain `.dot` would run on one core.
fn dress_with_metric(v_inv_sqrt: &Array2<f64>, x: &ndarray::ArrayView2<'_, f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((v_inv_sqrt.nrows(), x.ncols()));
    ferric_core::linalg::par_gemm(1.0, &v_inv_sqrt.view(), x, 0.0, &mut out);
    out
}

/// Column-block width of the SOS-MP2 `J` lower triangle. Fixed (not derived
/// from the thread count) so the blocking, and hence every bit of the trace,
/// is the same on any pool.
const SOS_J_COL_BLOCK: usize = 128;

/// `Σ_PQ J_PQ²` for the symmetric `J = b bᵀ`, from its lower triangle.
///
/// `J` is built in fixed `SOS_J_COL_BLOCK`-wide column blocks: block `[q0, q1)`
/// is the GEMM `b[q0.., :] · b[q0..q1, :]ᵀ`, rows `P ≥ q0` only, so the work is
/// about half of the full `naux² · nov` product. Each block's squares are summed
/// serially (diagonal once, strictly-lower twice, the upper part of the diagonal
/// tile skipped) and the block sums are folded in block order, so the result
/// does not depend on the pool size. The blocks are a nested rayon fan-out: the
/// caller's quadrature points are fewer than the pool's threads.
pub(crate) fn sos_j_square_trace(b: &Array2<f64>) -> f64 {
    let naux = b.nrows();
    let starts: Vec<usize> = (0..naux).step_by(SOS_J_COL_BLOCK).collect();
    let block_sums: Vec<f64> = starts
        .par_iter()
        .map(|&q0| {
            let q1 = (q0 + SOS_J_COL_BLOCK).min(naux);
            let rows = b.slice(ndarray::s![q0.., ..]);
            let cols = b.slice(ndarray::s![q0..q1, ..]);
            let mut tile = Array2::<f64>::zeros((naux - q0, q1 - q0));
            ndarray::linalg::general_mat_mul(1.0, &rows, &cols.t(), 0.0, &mut tile);
            let mut s = 0.0;
            for (r, row) in tile.rows().into_iter().enumerate() {
                for (c, &x) in row.iter().enumerate() {
                    if r > c {
                        s += 2.0 * (x * x);
                    } else if r == c {
                        s += x * x;
                    }
                }
            }
            s
        })
        .collect();
    block_sums.iter().sum()
}

/// Test oracle for [`sos_j_square_trace`]: the full `J = b bᵀ` GEMM and the
/// sum of all `naux²` squares in row-major order.
#[cfg(test)]
fn sos_j_square_trace_full_gemm(b: &Array2<f64>) -> f64 {
    let j_mat = b.dot(&b.t());
    j_mat.iter().map(|&x| x * x).sum()
}

/// Apply the τ-weighting `B^P_ia(t) = B^P_ia · exp(-t(ε_a - ε_i)/2)` to a copy
/// of the hoisted MO amplitudes.
///
/// `b_mo_flat` is `(naux, nocc*nvir)` row-major (`[P, i*nvir + a]`) and stays
/// constant across quadrature points — only the diagonal scaling depends on `t`.
/// The factor separates as `exp(t ε_i/2) · exp(-t ε_a/2)`; we precompute the
/// per-occ and per-vir exponentials (nocc + nvir `exp` calls) and scale by their
/// outer product instead of one `exp` per (i,a) element.
fn weighted_b_mo(
    b_mo_flat: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    nocc: usize,
    nvir: usize,
    t: f64,
) -> Array2<f64> {
    // Per-point scalings: occ_e[i] = exp(t ε_i/2), vir_e[a] = exp(-t ε_a/2).
    let occ_e: Vec<f64> = eps_occ.iter().map(|&e| (0.5 * t * e).exp()).collect();
    let vir_e: Vec<f64> = eps_vir.iter().map(|&e| (-0.5 * t * e).exp()).collect();
    let mut b_t = b_mo_flat.clone();
    for mut row in b_t.rows_mut() {
        let r = row.as_slice_mut().unwrap();
        for i in 0..nocc {
            let oi = occ_e[i];
            let base = i * nvir;
            for a in 0..nvir {
                r[base + a] *= oi * vir_e[a];
            }
        }
    }
    b_t
}

/// Laplace-transform MP2 energy builder.
#[derive(Debug, Clone)]
pub struct LaplaceMp2 {
    /// Number of minimax quadrature points (the tables cover 3, 5 and 7).
    pub n_quad: usize,
    /// Rescaled Laplace exponents `t_k`; empty until a `compute_*` call fits
    /// the quadrature to the orbital-energy gap range.
    pub points: Vec<f64>,
    /// Rescaled weights `w_k` matching `points`, with
    /// `1/x ≈ Σ_k w_k exp(-t_k x)`; empty until fitted.
    pub weights: Vec<f64>,
    /// Caller's explicit memory ceiling, threaded into the 3-index budget and
    /// the AO-path pre-flight. `None` resolves through
    /// `FERRIC_MEM_BUDGET_GB` -> detected RAM -> 2 GiB, exactly as elsewhere.
    ///
    /// Carried on the struct rather than added to `compute_mo`/`compute_ao`'s
    /// signatures so the several in-crate call sites stay unchanged. Before
    /// this, both paths called `resolve_budget_bytes(None)`, silently
    /// discarding a user's `[memory] budget_gb`.
    pub memory_budget_bytes: Option<usize>,
}

use rayon::prelude::*;

impl LaplaceMp2 {
    /// Create a Laplace-MP2 builder from orbital energies.
    ///
    /// Selects minimax quadrature points for the range [ymin, ymax] where
    /// ymin = 2*(LUMO - HOMO) and ymax = 2*(eps_max - eps_min).
    /// Points are from Takatsuka, Ten-no, Hackbusch (JCP 129, 044112, 2008)
    /// via the Helmich-Paris laplace-minimax library.
    pub fn new(n_quad: usize) -> Self {
        // Default: will be reinitialized by compute() using actual orbital energies.
        LaplaceMp2 {
            n_quad,
            points: vec![],
            weights: vec![],
            memory_budget_bytes: None,
        }
    }

    /// Initialize quadrature for orbital energy range [ymin, ymax].
    ///
    /// ymin = 2*(LUMO - HOMO), ymax = 2*(eps_max_vir - eps_min_occ).
    /// The exponents (t) and weights (w) approximate 1/x on [ymin, ymax] as
    /// 1/x ≈ Σ_k w_k exp(-t_k x). Points are scaled: t_actual = t_table / ymin,
    /// w_actual = w_table / ymin.
    fn init_quadrature(&mut self, ymin: f64, ymax: f64) -> Result<(), FerricError> {
        let q = LaplaceQuadrature::new(self.n_quad, ymin, ymax)?;
        self.points = q.points;
        self.weights = q.weights;
        Ok(())
    }

    /// Compute the MP2 energy using MO-based RI-Laplace transform.
    ///
    /// This method transforms the 3-center integrals to the MO basis and is
    /// useful for verifying the accuracy of the Laplace quadrature against
    /// canonical RI-MP2 results.
    pub fn compute_mo(
        &mut self,
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        frozen_core: usize,
    ) -> Result<f64, FerricError> {
        let nbas = obs.nbasis();
        let nocc_total = mol.nelec() as usize / 2;
        let nocc = active_occ(nocc_total, frozen_core)?;
        let nvir = nbas - nocc_total;
        let naux = dfbs.nbasis();

        let eps = rhf.eps_r();
        let nmo = eps.len();
        let ymin = 2.0 * (eps[nocc_total] - eps[nocc_total - 1]);
        let ymax = 2.0 * (eps[nmo - 1] - eps[0]);
        self.init_quadrature(ymin, ymax)?;

        let c = rhf.mos_r();
        let c_occ = c.slice(ndarray::s![.., frozen_core..nocc_total]).to_owned();
        let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();

        // 1. Get (P|ia) RI amplitudes. The raw AO 3-index tensor is held within
        // the eri3 budget (in core, packed, or on scratch disk) and transformed
        // to MO one block at a time (bit-identical to the dense eri3_tensor +
        // transform_3center_ov path on every tier).
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
        let v_inv_sqrt = crate::rimp2::cholesky_inverse_sqrt(&v2c)?;
        let eri3_mo = crate::rimp2::eri3_mo_ov_blocked(
            op,
            obs,
            dfbs,
            &c_occ,
            &c_vir,
            crate::rimp2::eri3_budget_bytes(self.memory_budget_bytes),
        )?;
        let eri3_mo_flat = eri3_mo.into_shape_with_order((naux, nocc * nvir)).unwrap();
        let b_flat = dress_with_metric(&v_inv_sqrt, &eri3_mo_flat.view());
        drop(eri3_mo_flat);

        // Hoist per-orbital energies: only the diagonal τ-scaling depends on the
        // quadrature point, `b_flat` (geometry/basis) is constant.
        let occ_scale: Vec<f64> = (0..nocc).map(|i| eps[frozen_core + i]).collect();
        let vir_scale: Vec<f64> = (0..nvir).map(|a| eps[nocc_total + a]).collect();
        // Stage-seam RSS safety net: the AO->MO transform is complete and
        // `b_flat` is resident, before the per-point quadrature fan-out
        // multiplies its scratch by the thread count. Observational only.
        ferric_core::memory::warn_if_rss_over(
            "Laplace-MP2 AO->MO transform complete",
            ferric_core::memory::resolve_budget_bytes(self.memory_budget_bytes),
            1.1,
        );

        warn_if_task_workers_exceed_nominal(self.memory_budget_bytes, "MO quadrature");
        let k_budget = per_task_budget_bytes(self.memory_budget_bytes);

        // 2. Parallel quadrature over points. The per-point terms are
        // collected (in point order) and summed serially: a rayon `.sum()`
        // splits the reduction by the pool's thread count, so its
        // association, and the last bit of the energy, depended on the
        // number of threads (1 ulp between 1 and 2 threads on water/cc-pVDZ,
        // `tests/laplace_dressing_threads.rs`, once the SCF's last bits
        // moved). The SOS and AO paths below already sum this way.
        let per_point: Vec<f64> = self
            .points
            .par_iter()
            .zip(self.weights.par_iter())
            .map(|(&t, &w)| {
                // Weighted amplitudes: B_ia(t) = B_ia * exp(-t * (eps_a - eps_i) / 2)
                let b_t = weighted_b_mo(&b_flat, &occ_scale, &vir_scale, nocc, nvir, t);

                // e_coul = sum_PQ J_PQ^2, J_PQ = sum_{ia} B_ia^P B_ia^Q, from the
                // lower triangle of the symmetric J.
                let e_coul = sos_j_square_trace(&b_t);

                // Exchange: single blocked wide GEMM instead of the dense (naux·nocc)² Gram.
                let e_exch = laplace_exchange_energy(&b_t, naux, nocc, nvir, k_budget);

                -w * (2.0 * e_coul - e_exch)
            })
            .collect();
        let e_corr: f64 = per_point.iter().sum();

        Ok(e_corr)
    }

    /// Compute the MP2 energy using a hybrid AO/MO Laplace-transform approach.
    ///
    /// - J term: AO pseudo-density formulation. With `domain_cutoff_bohr = Some(r)`,
    ///   Boys-localizes the occupied MOs and restricts P(t) to spatial domains,
    ///   enabling linear-scaling pseudo-densities for large molecules.
    /// - K term: MO basis, blocked wide-GEMM Gram contraction — O(naux² × nocc² × nvir)
    ///   FLOPs but executed as (naux·nocc)×nvir GEMM blocks with a ~64 MiB intermediate cap,
    ///   with the un-weighted (P|ia) amplitudes hoisted out of the quadrature loop.
    // Distinct inputs (system, two bases, operator, reference, and two locality
    // knobs); nothing to bundle beyond what `self` already holds.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_ao(
        &mut self,
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        frozen_core: usize,
        domain_cutoff_bohr: Option<f64>,
    ) -> Result<(f64, f64, f64), FerricError> {
        let nbas = obs.nbasis();
        let nocc_total = mol.nelec() as usize / 2;
        let nocc = active_occ(nocc_total, frozen_core)?;
        let nvir = nbas - nocc_total;
        let naux = dfbs.nbasis();

        let eps = rhf.eps_r();
        let nmo = eps.len();
        let ymin = 2.0 * (eps[nocc_total] - eps[nocc_total - 1]);
        let ymax = 2.0 * (eps[nmo - 1] - eps[0]);
        self.init_quadrature(ymin, ymax)?;

        // Build RI-fitted 3-center integrals: b_ao[P, μ, ν] = Σ_Q V^{-1/2}_{PQ} (Q|μν)
        //
        // NOTE: the AO J term random-accesses `b_sparse[P]` for every P at every
        // quadrature point (points are the parallel axis), so the dressed 3-index
        // tensor must be held resident — a streaming ThreeIndexSource would force
        // re-reading the whole tensor per point or serializing the quadrature.
        // We therefore keep it dense and fail fast if it would not fit the budget,
        // rather than silently allocating a ~14 GB tensor per process. (The former
        // per-point 28.5 GB J-term buffers are what the μ-panel blocking below
        // eliminates; this resident tensor is the irreducible O(naux·nbas²) cost.)
        {
            // Charge the LARGER of two stages, not just the dressing GEMM:
            // (A) dressing: eri3_flat (== eri3_ao, zero-copy reshape) is still
            //     live while the GEMM output b_flat_ao (== b_ao) is allocated
            //     -- 2 dense tensors + the naux^2 metric.
            // (B) sparsify: b_ao stays live while b_sparse is built from it
            //     (`drop(b_ao)` only runs after b_sparse, and after the MO
            //     transform on this AO path) -- b_sparse costs up to 1.25x
            //     b_ao's bytes at worst-case (near-100%) fill, since each
            //     retained entry is 10 bytes (u16 col + f64 val) vs. 8 bytes
            //     dense. See laplace_dressing_peak_bytes's doc for the
            //     measured magnitude (~12.2% higher than the old dressing-only
            //     charge at nbf=900/naux=2200).
            let peak_bytes = laplace_dressing_peak_bytes(naux, nbas);
            // Honor the CALLER's budget. This resolved `None`, which silently
            // discarded an explicit `[memory] budget_gb` in favour of an
            // env/auto-detected value.
            let budget = ferric_core::memory::resolve_budget_bytes(self.memory_budget_bytes);
            if peak_bytes > budget {
                return Err(FerricError::General(format!(
                    "laplace-MP2 AO path needs {:.2} GB resident (naux={naux}, nbas={nbas}: \
                     two co-resident naux*nbas^2 tensors during the metric dressing, or \
                     b_ao co-resident with a worst-case-dense b_sparse during sparsification, \
                     plus the naux^2 metric) but the budget is {:.2} GB. Raise \
                     [memory] budget_gb / FERRIC_MEM_BUDGET_GB, or use compute_mo.",
                    peak_bytes as f64 / 1e9,
                    budget as f64 / 1e9,
                )));
            }
        }
        // DEBIT the shared pool for the AO dressing/sparsify peak, BEFORE the
        // first of the two co-resident naux*nbas^2 tensors is allocated.
        //
        // The `peak_bytes > budget` check just above already refuses an
        // over-budget job, so this is not a new refusal -- it is the same
        // decision taken against the LEDGER instead of the ceiling. That is
        // the whole difference: the check compares against `budget`, which is
        // the full ceiling every other plane in the process is also comparing
        // against. `eri3_tensor` below does NOT go through `ThreeIndexSource`
        // (it is the unblocked dense builder), so nothing else charges these
        // bytes and the pool would otherwise never see the largest allocation
        // on this path.
        //
        // HARD: there is no fallback here. `compute_ao` is the dense AO
        // formulation by construction, and its own error message already
        // directs an over-budget caller to `compute_mo`. Charging the SAME
        // `laplace_dressing_peak_bytes` the pre-flight uses keeps the estimate
        // and the charge from drifting apart.
        let _dressing_charge = crate::rimp2::charge_mo_side(
            "Laplace-MP2 AO dressing peak (b_ao + eri3 + metric)",
            laplace_dressing_peak_bytes(naux, nbas),
        )?;
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
        let v_inv_sqrt = crate::rimp2::cholesky_inverse_sqrt(&v2c)?;
        let eri3_ao = ferric_integrals::threeindex::eri3_tensor(op, obs, dfbs)?;
        let eri3_flat = eri3_ao.into_shape_with_order((naux, nbas * nbas)).unwrap();
        let b_flat_ao = dress_with_metric(&v_inv_sqrt, &eri3_flat.view());
        drop(eri3_flat);
        let b_ao = b_flat_ao.into_shape_with_order((naux, nbas, nbas)).unwrap();

        let c = rhf.mos_r();
        let c_occ = c.slice(ndarray::s![.., frozen_core..nocc_total]).to_owned();
        let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();

        // Boys localization + domain construction (when requested).
        // Boys centers define orbital domains for spatial screening of P(t) and Q(t).
        //
        // FIXED 2026-07-27. This comment used to read "the pseudo-densities still
        // use canonical MO coefficients and orbital energies — the Boys rotation is
        // unitary so the AO P(t) is invariant to it". That invariance holds for the
        // UNTRUNCATED P(t) and is FALSE once a domain mask is applied: masking
        // canonical orbital i by LOCALIZED orbital i's domain mixes two unrelated
        // index sets. We therefore carry the localized coefficients together with
        // the occupied-block Fock in that same basis, so the orbital index and the
        // domain index refer to the same orbital.
        // NOTE: canonical occupied energies are no longer used by the sparse
        // path — the localized construction carries exp(+t F_loc) instead (see
        // build_pseudo_density_occ_sparse). Kept only where a dense/canonical
        // consumer still needs it.
        let _eps_occ: Vec<f64> = (frozen_core..nocc_total).map(|k| eps[k]).collect();
        let boys_domains = if let Some(cutoff) = domain_cutoff_bohr {
            let dip = ferric_integrals::oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
            let boys = boys_localize_checked(&c_occ, &dip, 200)?;
            let f_loc = boys.c_loc.t().dot(rhf.fock_r()).dot(&boys.c_loc);
            let shell_centers = obs.shell_centers();
            let nshells = obs.nshells();
            let mut offs = vec![0usize; nshells + 1];
            for s in 0..nshells {
                offs[s + 1] = offs[s] + obs.shell_dims()[s];
            }
            let domains = build_domains(&boys.centers, &shell_centers, &offs, cutoff);
            Some((domains, boys.c_loc, f_loc))
        } else {
            None
        };

        // Build sparse B^P slices for AO J computation.
        // Threshold 1e-12 retains all numerically significant RI integrals.
        // With localized orbitals and diffuse bases this will be much sparser.
        // Sparse B^P representation: threshold small elements of each B^P slice.
        // sto-3g decane: ~32% fill at 1e-12 (14% at 1e-6 with <1e-6 Ha error).
        // True linear scaling requires sparse P(t)/Q(t), which needs localized MOs.
        let b_sparse: Vec<SparseBSlice> = (0..naux)
            .map(|p| {
                SparseBSlice::from_dense(&b_ao.slice(ndarray::s![p, .., ..]).to_owned(), 1e-12)
            })
            .collect();

        // MO-basis integrals for K: b_mo[P, i*nvir+a] = (P|ia). Hoisted — constant
        // across quadrature points; only the diagonal τ-scaling depends on t.
        // The one AO→MO pass, undressed mode (b_ao is already dressed in the AO
        // basis): the same per-row GEMMs as `transform_3center_ov`, same bits.
        let b_mo_flat = crate::mo_factors::mo_blocks_dense(
            b_ao.view(),
            &[crate::mo_factors::MoPair::new(&c_occ, &c_vir)],
        )
        .pop()
        .expect("one pair in, one block out");
        // b_ao's last use is the MO transform above; free the dense (naux, nbas²)
        // tensor now instead of holding it across the whole quadrature loop next
        // to b_sparse (which duplicates its significant entries).
        drop(b_ao);
        let occ_scale: Vec<f64> = (0..nocc).map(|i| eps[frozen_core + i]).collect();
        let vir_scale: Vec<f64> = (0..nvir).map(|a| eps[nocc_total + a]).collect();

        // Per-task memory ceiling. Both the J-term panels and the K-term Gram
        // are allocated INSIDE the per-point par_iter, so every buffer is
        // multiplied by the active rayon thread count — the budget is already
        // divided by that count in per_task_budget_bytes().
        warn_if_task_workers_exceed_nominal(self.memory_budget_bytes, "AO quadrature");
        let task_budget = per_task_budget_bytes(self.memory_budget_bytes);
        // DEBIT the shared pool for the AGGREGATE per-worker panel set, i.e.
        // the thing `warn_if_task_workers_exceed_nominal` warns about but
        // cannot act on.
        //
        // SOFT, for the reason that function's doc gives: the aggregate is
        // `task_budget x live worker count`, and the live worker count is not
        // a configuration. A HARD gate here would refuse a job purely because
        // RAYON_NUM_THREADS was larger, which the pre-migration tree completes
        // -- it prints the warning and runs. Per the standing decision, that
        // stays a warning, and the pool now also RECORDS it so the occupancy
        // report names the plane instead of the process just being larger than
        // its ledger.
        //
        // The None branch genuinely streams: nothing below reads this guard,
        // and the quadrature loop already makes progress at whatever
        // concurrency rayon supplies. Critically, `task_budget` itself is
        // computed from `per_task_budget_bytes` -- the configured budget over
        // a COMPILE-TIME `NOMINAL_TASK_WORKERS`, never from the ledger -- so
        // charging here cannot feed back into `block_mu` or `block_p` and move
        // an energy.
        let _panel_charge = crate::rimp2::charge_mo_side_soft(
            "Laplace-MP2 AO per-worker quadrature panels",
            task_budget.saturating_mul(rayon::current_num_threads().max(1)),
        );
        // J-term panel width over the μ (leading AO) axis. Each open μ-row of the
        // M and N panels is (naux · nbas · 8) bytes; hold two panels (M, N), so
        //   block_mu · naux · nbas · 8 · 2 ≤ task_budget.
        // Blocking over μ keeps the P and Q (aux) axes full so the Gram
        //   J[P,Q] = Σ_μν M^P_μν N^Q_μν = Σ_{μ-panel} Σ_ν M_panel N_panel^T
        // accumulates exactly across panels. Clamp to [1, nbas].
        let mu_row_bytes = naux.max(1) * nbas.max(1) * 8 * 2;
        let block_mu = (task_budget / mu_row_bytes.max(1)).clamp(1, nbas.max(1));

        // Parallel over quadrature points — each point is independent. The
        // J-term panel fill (mat_mul_flat_rows/mat_mul_t_rows) is hand-rolled
        // sparse-times-dense, not BLAS. The two GEMMs that do run per point
        // (m_panel.dot(&n_panel.t()) below, and x_blk.dot(&x.t()) inside
        // laplace_exchange_energy) execute under this rayon map, i.e. nested
        // BLAS-under-rayon — callers must run with OPENBLAS_NUM_THREADS=1 (or
        // an equivalent with_blas_threads(1, ..) scope) per the project's
        // rayon/BLAS threading convention; nothing here raises BLAS threads.
        let e_terms: Vec<(f64, f64)> = self
            .points
            .par_iter()
            .zip(self.weights.par_iter())
            .map(|(&t, &w)| -> Result<(f64, f64), FerricError> {
                // --- J term in AO basis ---
                // Build pseudo-densities: sparse (domain-restricted) when Boys-localized,
                // dense (canonical) otherwise.
                let (pt, qt) = if let Some((ref domains, ref c_loc, ref f_loc)) = boys_domains {
                    let pt = build_pseudo_density_occ_sparse(c_loc, f_loc, t, domains)?;
                    let qt = build_pseudo_density_vir_sparse(&c_vir, eps, t, nocc_total, domains);
                    (pt, qt)
                } else {
                    let pt = build_pseudo_density_occ(c, eps, t, nocc, frozen_core);
                    let qt = build_pseudo_density_vir(c, eps, t, nvir, nocc_total);
                    (pt, qt)
                };

                // J[P,Q] = Tr(M^P·N^Q) = Σ_μ Σ_ν M^P_μν N^Q_νμ, with M^P = B^P·P(t),
                // N^Q = B^Q·Q(t). Block the μ axis: for each μ-panel [m0,m1), build the
                // (naux, pw·nbas) slabs
                //   m_panel[P, μν] = M^P[μ, ν]          (rows of B^P·P)
                //   n_panel[Q, μν] = N^Q[ν, μ]          (transposed slab, via Q(t)·B^Qᵀ
                //                                        with Q(t) symmetric)
                // and accumulate their Gram into j_mat — the shared μν column index then
                // realizes exactly the μ↔ν-swapped trace pairing of the old full-width
                // n_t_buf packing. This bounds the per-task footprint to
                // block_mu·naux·nbas·8·2 instead of the old (naux, nbas²) full-width
                // buffers (naux·nbas²·8 each — ~14 GB at nbf=900/naux=2200, ×2 ×threads
                // inside the par_iter).
                let e_os_k = laplace_ao_coulomb_energy(&b_sparse, &pt, &qt, naux, nbas, block_mu);

                // --- K term in MO basis ---
                // Apply Laplace weights B_ia(t) = B_ia·exp(-t(ε_a-ε_i)/2) to the
                // hoisted amplitudes, then contract via one blocked wide GEMM
                // (Y = X Xᵀ, X = b_t viewed as (naux·nocc)×nvir) instead of the
                // naux² tiny nocc×nocc GEMMs the previous loop used.
                let b_t = weighted_b_mo(&b_mo_flat, &occ_scale, &vir_scale, nocc, nvir, t);
                let e_exch_k = laplace_exchange_energy(&b_t, naux, nocc, nvir, task_budget);

                let e_ss_k = e_os_k - e_exch_k;
                Ok((-w * e_os_k, -w * e_ss_k))
                // `collect` then fold in ASCENDING QUADRATURE-POINT ORDER, not
                // `.reduce(|| (0.0,0.0), ..)`.
                //
                // rayon's `reduce` is a TREE fold: it combines partial results in
                // whatever shape the work-splitting produced, so the association of
                // this float sum depends on the worker count and on how rayon happened
                // to split the point range. That made the returned energy vary with
                // `RAYON_NUM_THREADS` independently of the panel-width defect fixed in
                // `per_task_budget_bytes` — same config, different last digits.
                //
                // "Deterministic" is not "bit-identical": a tree fold IS deterministic
                // for a fixed pool and split, and is still not reproducible across
                // pools. Collecting into a Vec (indexed, so the order is the point
                // order) and summing serially gives one fixed association for every
                // worker count. n_quad is small — 3 to 9 — so the serial sum is free.
                //
                // HONESTY NOTE on the evidence for this half of the change. Mutating
                // ONLY this fold back to `.par_iter().reduce(..)` — keeping the fixed
                // divisor — leaves `laplace_energy_is_thread_independent.rs` GREEN at
                // n_quad = 5 and 7 on benzene/cc-pVDZ across 1/2/3/12 workers. rayon
                // does not split a range that short into a differently-shaped tree at
                // those worker counts, so the reassociation never happens there.
                //
                // So this is a HARDENING change with no measured failure behind it, not
                // a demonstrated bugfix — unlike the divisor above, whose mutant shifts
                // the benzene correlation energy by 2.5e-13 Ha between 1 and 2 workers.
                // It is kept because the property it buys is structural (the fold order
                // is now a pure function of the point order, at any n_quad and any pool)
                // and it costs nothing at n_quad ≤ 9, not because a test caught it.
                // Do not cite this line as a fixed defect.
            })
            .collect::<Result<Vec<(f64, f64)>, FerricError>>()?;
        let (e_os, e_ss) = e_terms
            .iter()
            .fold((0.0f64, 0.0f64), |acc, &(os, ss)| (acc.0 + os, acc.1 + ss));

        Ok((e_os + e_ss, e_os, e_ss))
    }

    /// Laplace SOS-MP2, MO formulation. Returns the UNSCALED opposite-spin
    /// correlation energy `E_OS` (apply `c_os` at the caller).
    ///
    /// # Derivation
    ///
    /// For a closed-shell RHF reference the opposite-spin MP2 correlation energy
    /// in spatial orbitals is
    /// ```text
    /// E_OS = Σ_ijab (ia|jb)² / D_ij^ab,     D_ij^ab = ε_i + ε_j - ε_a - ε_b < 0.
    /// ```
    /// (the same-spin partner carries the exchange-like `-(ib|ja)` numerator).
    /// Substituting the Laplace identity for the POSITIVE denominator
    /// `x = ε_a + ε_b - ε_i - ε_j = -D`,
    /// ```text
    /// 1/x = ∫₀^∞ e^{-x t} dt ≈ Σ_k w_k e^{-t_k x},
    /// ```
    /// and splitting the exponential over the (i,a) and (j,b) index pairs —
    /// which is possible because `x` is a plain SUM of one-orbital energies:
    /// ```text
    /// e^{-t x} = e^{-t(ε_a-ε_i)} · e^{-t(ε_b-ε_j)}
    ///          = [e^{-t(ε_a-ε_i)/2}]² · [e^{-t(ε_b-ε_j)/2}]²
    /// ```
    /// gives, with the RI amplitude `(ia|jb) = Σ_P B^P_ia B^P_jb` and the
    /// τ-weighted amplitude `B^P_ia(t) = B^P_ia e^{-t(ε_a-ε_i)/2}`,
    /// ```text
    /// E_OS ≈ -Σ_k w_k Σ_PQ [ Σ_ia B^P_ia(t_k) B^Q_ia(t_k) ]²
    ///      = -Σ_k w_k Σ_PQ J_PQ(t_k)².
    /// ```
    ///
    /// **This is the whole reason SOS is the Laplace-friendly variant.** The
    /// (i,a) and (j,b) sums have completely decoupled: `J_PQ(t)` is a single
    /// contraction over one occupied-virtual pair, and the energy is the
    /// Frobenius norm of that `naux × naux` matrix. The same-spin numerator
    /// `(ia|jb)(ib|ja)` instead entangles the two pairs through the swapped
    /// index pattern (the `laplace_exchange_energy` Gram above), and no
    /// factorization of the denominator removes that coupling. Dropping SS is
    /// what leaves a product of independent contractions.
    ///
    /// Cost, in tensor dimensions rather than time: the τ-weighting is
    /// `naux·nocc·nvir` elements, `J = B(t)B(t)ᵀ` is formed on its lower
    /// triangle only (about half of the `naux² · nocc·nvir` product, see
    /// `sos_j_square_trace`), and the energy is a sum over those entries. No
    /// `nocc²nvir²` object and no `naux²nocc²` Gram is ever formed — those
    /// belong to the same-spin term this method omits.
    pub fn compute_sos_mo(
        &mut self,
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        frozen_core: usize,
    ) -> Result<f64, FerricError> {
        let nbas = obs.nbasis();
        let nocc_total = mol.nelec() as usize / 2;
        let nocc = active_occ(nocc_total, frozen_core)?;
        let nvir = nbas - nocc_total;
        let naux = dfbs.nbasis();

        let eps = rhf.eps_r();
        let nmo = eps.len();
        let ymin = 2.0 * (eps[nocc_total] - eps[nocc_total - 1]);
        let ymax = 2.0 * (eps[nmo - 1] - eps[0]);
        self.init_quadrature(ymin, ymax)?;

        let c = rhf.mos_r();
        let c_occ = c.slice(ndarray::s![.., frozen_core..nocc_total]).to_owned();
        let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();

        // (P|ia) RI amplitudes, dressed with V^{-1/2} — identical construction
        // to `compute_mo` (the AO tensor held within the eri3 budget).
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
        let v_inv_sqrt = crate::rimp2::cholesky_inverse_sqrt(&v2c)?;
        let eri3_mo = crate::rimp2::eri3_mo_ov_blocked(
            op,
            obs,
            dfbs,
            &c_occ,
            &c_vir,
            crate::rimp2::eri3_budget_bytes(self.memory_budget_bytes),
        )?;
        let eri3_mo_flat = eri3_mo.into_shape_with_order((naux, nocc * nvir)).unwrap();
        let b_flat = dress_with_metric(&v_inv_sqrt, &eri3_mo_flat.view());
        drop(eri3_mo_flat);

        let occ_scale: Vec<f64> = (0..nocc).map(|i| eps[frozen_core + i]).collect();
        let vir_scale: Vec<f64> = (0..nvir).map(|a| eps[nocc_total + a]).collect();

        // Parallel over quadrature points. Only the J (Coulomb) trace survives —
        // the `laplace_exchange_energy` call that `compute_mo` makes here is the
        // same-spin piece and is deliberately absent. The per-point terms are
        // collected and summed in point order: a rayon `.sum()` splits the
        // reduction by thread count and moves the last bits.
        let per_point: Vec<f64> = self
            .points
            .par_iter()
            .zip(self.weights.par_iter())
            .map(|(&t, &w)| {
                let b_t = weighted_b_mo(&b_flat, &occ_scale, &vir_scale, nocc, nvir, t);
                -w * sos_j_square_trace(&b_t)
            })
            .collect();
        let e_os: f64 = per_point.iter().sum();

        Ok(e_os)
    }

    /// Laplace SOS-MP2, AO formulation via pseudo-densities. Returns the
    /// UNSCALED opposite-spin correlation energy `E_OS`.
    ///
    /// Same energy as [`Self::compute_sos_mo`], different algebra. Starting from
    /// the point-wise MO trace `J_PQ(t) = Σ_ia B^P_ia(t) B^Q_ia(t)`, expand the
    /// MO amplitudes back into AOs, `B^P_ia = Σ_μν C_μi B^P_μν C_νa`, and absorb
    /// the τ weights into the coefficient products. The occupied and virtual
    /// sums then close independently into the pseudo-densities
    /// ```text
    /// P(t)_μν = Σ_i C_μi e^{+t ε_i} C_νi        (build_pseudo_density_occ)
    /// Q(t)_μν = Σ_a C_μa e^{-t ε_a} C_νa        (build_pseudo_density_vir)
    /// ```
    /// giving a pure-AO expression with NO occupied or virtual index left:
    /// ```text
    /// J_PQ(t) = Tr[ B^P P(t) B^Q Q(t) ] = Σ_μν (B^P P)_μν (B^Q Q)_νμ
    /// E_OS ≈ -Σ_k w_k Σ_PQ J_PQ(t_k)².
    /// ```
    ///
    /// This is the formulation that can in principle go sub-quintic: `P(t)` and
    /// `Q(t)` become sparse for localized occupied orbitals and local basis
    /// sets, and `B^P` is already stored row-sparse
    /// (`SparseBSlice`) — so the `B^P·P(t)` products are O(nnz) rather than
    /// O(nbas³), and no MO transform appears anywhere in the quadrature loop.
    /// The dense-`P`/`Q` path implemented here is the correctness reference for
    /// that sparse limit; `domain_cutoff_bohr` switches on the Boys-localized,
    /// domain-restricted pseudo-densities the way `compute_ao` does.
    ///
    /// Note the AO path's irreducible resident cost is the dressed
    /// `naux·nbas²` 3-index tensor (the quadrature points are the parallel axis
    /// and each randomly accesses every `B^P`), gated below exactly as in
    /// `compute_ao`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_sos_ao(
        &mut self,
        mol: &Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        frozen_core: usize,
        domain_cutoff_bohr: Option<f64>,
    ) -> Result<f64, FerricError> {
        let nbas = obs.nbasis();
        let nocc_total = mol.nelec() as usize / 2;
        let nocc = active_occ(nocc_total, frozen_core)?;
        let nvir = nbas - nocc_total;
        let naux = dfbs.nbasis();

        let eps = rhf.eps_r();
        let nmo = eps.len();
        let ymin = 2.0 * (eps[nocc_total] - eps[nocc_total - 1]);
        let ymax = 2.0 * (eps[nmo - 1] - eps[0]);
        self.init_quadrature(ymin, ymax)?;

        // Same resident-tensor pre-flight as compute_ao: charge the larger of
        // the dressing stage (eri3_flat + b_flat_ao + metric) and the
        // sparsify stage (b_ao + worst-case-dense b_sparse + metric) -- see
        // laplace_dressing_peak_bytes's doc for why both stages matter and
        // the measured magnitude of the previously-uncharged stage.
        {
            let peak_bytes = laplace_dressing_peak_bytes(naux, nbas);
            let budget = ferric_core::memory::resolve_budget_bytes(self.memory_budget_bytes);
            if peak_bytes > budget {
                return Err(FerricError::General(format!(
                    "laplace-SOS-MP2 AO path needs {:.2} GB resident (naux={naux}, nbas={nbas}: \
                     two co-resident naux*nbas^2 tensors during the metric dressing, or \
                     b_ao co-resident with a worst-case-dense b_sparse during sparsification, \
                     plus the naux^2 metric) but the budget is {:.2} GB. Raise \
                     [memory] budget_gb / FERRIC_MEM_BUDGET_GB, or use compute_sos_mo.",
                    peak_bytes as f64 / 1e9,
                    budget as f64 / 1e9,
                )));
            }
        }

        // Same charge, same reasoning as `compute_ao` above: the pre-flight
        // just above refuses against the ceiling, this debits the shared
        // ledger so the peak composes with whatever else the process holds.
        let _dressing_charge = crate::rimp2::charge_mo_side(
            "Laplace-SOS-MP2 AO dressing peak (b_ao + eri3 + metric)",
            laplace_dressing_peak_bytes(naux, nbas),
        )?;
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
        let v_inv_sqrt = crate::rimp2::cholesky_inverse_sqrt(&v2c)?;
        let eri3_ao = ferric_integrals::threeindex::eri3_tensor(op, obs, dfbs)?;
        let eri3_flat = eri3_ao.into_shape_with_order((naux, nbas * nbas)).unwrap();
        let b_flat_ao = dress_with_metric(&v_inv_sqrt, &eri3_flat.view());
        drop(eri3_flat);
        let b_ao = b_flat_ao.into_shape_with_order((naux, nbas, nbas)).unwrap();

        let c = rhf.mos_r();
        let c_occ = c.slice(ndarray::s![.., frozen_core..nocc_total]).to_owned();
        let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();
        // NOTE: canonical occupied energies are no longer used by the sparse
        // path — the localized construction carries exp(+t F_loc) instead (see
        // build_pseudo_density_occ_sparse). Kept only where a dense/canonical
        // consumer still needs it.
        let _eps_occ: Vec<f64> = (frozen_core..nocc_total).map(|k| eps[k]).collect();

        let boys_domains = if let Some(cutoff) = domain_cutoff_bohr {
            let dip = ferric_integrals::oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
            let boys = boys_localize_checked(&c_occ, &dip, 200)?;
            // See compute_ao: the domain index must refer to the SAME orbital as
            // the coefficient index, so carry the localized coefficients and the
            // occupied-block Fock in that basis rather than canonical ones.
            let f_loc = boys.c_loc.t().dot(rhf.fock_r()).dot(&boys.c_loc);
            let shell_centers = obs.shell_centers();
            let nshells = obs.nshells();
            let mut offs = vec![0usize; nshells + 1];
            for s in 0..nshells {
                offs[s + 1] = offs[s] + obs.shell_dims()[s];
            }
            let domains = build_domains(&boys.centers, &shell_centers, &offs, cutoff);
            Some((domains, boys.c_loc, f_loc))
        } else {
            None
        };

        let b_sparse: Vec<SparseBSlice> = (0..naux)
            .map(|p| {
                SparseBSlice::from_dense(&b_ao.slice(ndarray::s![p, .., ..]).to_owned(), 1e-12)
            })
            .collect();
        // b_ao's only consumer on this path is the sparse conversion above (the
        // SOS energy needs no MO transform at all — unlike compute_ao, which
        // still needs (P|ia) for its exchange term). Free the dense tensor
        // before entering the quadrature loop.
        drop(b_ao);

        warn_if_task_workers_exceed_nominal(self.memory_budget_bytes, "SOS AO quadrature");
        let task_budget = per_task_budget_bytes(self.memory_budget_bytes);
        let mu_row_bytes = naux.max(1) * nbas.max(1) * 8 * 2;
        let block_mu = (task_budget / mu_row_bytes.max(1)).clamp(1, nbas.max(1));

        // Parallel over quadrature points. Same nested-BLAS-under-rayon caveat
        // as compute_ao: run with OPENBLAS_NUM_THREADS=1.
        let e_os: f64 = self
            .points
            .par_iter()
            .zip(self.weights.par_iter())
            .map(|(&t, &w)| -> Result<f64, FerricError> {
                let (pt, qt) = if let Some((ref domains, ref c_loc, ref f_loc)) = boys_domains {
                    (
                        build_pseudo_density_occ_sparse(c_loc, f_loc, t, domains)?,
                        build_pseudo_density_vir_sparse(&c_vir, eps, t, nocc_total, domains),
                    )
                } else {
                    (
                        build_pseudo_density_occ(c, eps, t, nocc, frozen_core),
                        build_pseudo_density_vir(c, eps, t, nvir, nocc_total),
                    )
                };
                Ok(-w * laplace_ao_coulomb_energy(&b_sparse, &pt, &qt, naux, nbas, block_mu))
            })
            .collect::<Result<Vec<f64>, FerricError>>()?
            .into_iter()
            .sum();

        Ok(e_os)
    }
}

impl LaplaceMp2 {
    /// Laplace SOS-MP2, `local` formulation (see [`crate::laplace_local`]):
    /// Boys LMOs x VV-HV localized virtuals with orbital domains of the given
    /// radii. Returns the UNSCALED `E_OS` and the structural counters/timings.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_sos_local(
        &mut self,
        mol: &Molecule,
        obs: &PreparedBasis,
        obs_bs: &ferric_core::basis::BasisSet,
        dfbs: &PreparedBasis,
        op: Operator,
        rhf: &ScfResult,
        frozen_core: usize,
        radii: crate::laplace_local::LocalRadii,
    ) -> Result<(f64, crate::laplace_local::LocalStats), FerricError> {
        let nocc_total = mol.nelec() as usize / 2;
        active_occ(nocc_total, frozen_core)?;
        let eps = rhf.eps_r();
        let ymin = 2.0 * (eps[nocc_total] - eps[nocc_total - 1]);
        let ymax = 2.0 * (eps[eps.len() - 1] - eps[0]);
        self.init_quadrature(ymin, ymax)?;
        crate::laplace_local::sos_local_energy(
            mol,
            obs,
            obs_bs,
            dfbs,
            op,
            rhf,
            frozen_core,
            radii,
            &self.points,
            &self.weights,
            self.memory_budget_bytes,
        )
    }
}

/// Which Laplace SOS-MP2 formulation to evaluate.
///
/// Not `Eq`: the `AoSparse` payload is an `f64` cutoff. `PartialEq` is enough
/// for the tests, which compare against explicit variants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SosFormulation {
    /// MO basis: τ-weighted `(P|ia)` amplitudes, `J = B(t)B(t)ᵀ`.
    Mo,
    /// AO basis via occupied/virtual pseudo-densities. No MO transform inside
    /// the quadrature loop; the path that can exploit AO sparsity.
    Ao,
    /// AO basis with Boys-localized, domain-RESTRICTED pseudo-densities.
    ///
    /// The cutoff (Bohr) is the radius around each Boys center defining that
    /// orbital's AO domain. This is the only variant that is not exact: it
    /// DISCARDS contributions from AO pairs outside every domain, so it is a
    /// controlled approximation converging to [`Self::Ao`] as the cutoff grows.
    ///
    /// See [`SosMp2Config::domain_cutoff_bohr`] for why this is exposed as a
    /// separate variant rather than an option on `Ao`.
    AoSparse(f64),
    /// Boys LMOs x VV-HV localized virtuals, with per-LMO virtual domains of
    /// the given radius (Bohr); see [`crate::laplace_local`]. APPROXIMATE,
    /// exact as the radius grows. Unlike [`Self::AoSparse`], the radius sets
    /// the inner dimension of the dense Gram GEMM, so it changes the cost and
    /// the memory, not only the energy. Needs the orbital `BasisSet` (for the
    /// VV-HV minimal-basis projection): use [`laplace_sos_mp2_with_basis`].
    Local(f64),
}

impl SosFormulation {
    /// Parse a user-facing config string, STRICTLY.
    ///
    /// `None` resolves to the default (`Mo`). An unrecognized value is a hard
    /// error rather than a silent fallback — same convention as
    /// `QuadratureScheme`/`C6Source`/`Chi0Sparsity::parse_config_str`, and the
    /// reason CLI TOML uses `deny_unknown_fields`: a typo must never quietly
    /// give the user a different method than the one they asked for.
    /// `cutoff` supplies the domain radius for `"ao-sparse"`, which is
    /// meaningless for the other two — passing it with `"mo"`/`"ao"` is an
    /// error rather than a silently-ignored knob.
    pub fn parse_config_str(s: Option<&str>, cutoff: Option<f64>) -> Result<Self, FerricError> {
        let form = match s {
            None | Some("mo") => Self::Mo,
            Some("ao") => Self::Ao,
            Some(name @ ("ao-sparse" | "local")) => {
                let r = cutoff.ok_or_else(|| {
                    FerricError::General(format!(
                        "SOS-MP2 formulation \"{name}\" requires a domain cutoff \
                         (CLI: [mp2] domain_cutoff_bohr; Python: domain_cutoff_bohr=). \
                         There is no safe default: the right radius depends on the \
                         system and basis, and a wrong one silently changes the energy."
                    ))
                })?;
                if !(r.is_finite() && r > 0.0) {
                    return Err(FerricError::General(format!(
                        "SOS-MP2 domain_cutoff_bohr must be finite and > 0 (got {r})"
                    )));
                }
                if name == "ao-sparse" {
                    Self::AoSparse(r)
                } else {
                    Self::Local(r)
                }
            }
            Some(other) => {
                return Err(FerricError::General(format!(
                    "unknown SOS-MP2 formulation \"{other}\"; expected \"mo\" (default, \
                     tau-weighted (P|ia) amplitudes), \"ao\" (occupied/virtual \
                     pseudo-densities), \"ao-sparse\" (domain-restricted AO, \
                     APPROXIMATE — needs domain_cutoff_bohr) or \"local\" \
                     (Boys LMOs x VV-HV localized virtuals with orbital domains, \
                     APPROXIMATE — needs domain_cutoff_bohr)"
                )));
            }
        };
        if cutoff.is_some() && !matches!(form, Self::AoSparse(_) | Self::Local(_)) {
            return Err(FerricError::General(format!(
                "domain_cutoff_bohr is only meaningful with formulation \
                 \"ao-sparse\" or \"local\" (got formulation {:?}). Set formulation = \
                 \"ao-sparse\"/\"local\" or drop the cutoff — silently ignoring it would \
                 hand back a different (exact) method than the one configured.",
                s.unwrap_or("mo")
            )));
        }
        Ok(form)
    }
}

/// Laplace SOS-MP2: `E = c_os · E_OS`, with `E_OS` from the Laplace-transformed
/// opposite-spin MP2 expression.
///
/// `formulation` selects the MO or AO algebra; both compute the same quantity
/// and agree to quadrature/RI round-off (this is asserted in the module tests).
/// With `c_os = 1.0` the returned `e_os` reproduces
/// [`crate::rimp2::ri_mp2_spin_components`]'s `e_os` to the Laplace quadrature
/// error, which is the hard internal reference for this method.
///
/// [`SosFormulation::Local`] needs the orbital `BasisSet` and is rejected
/// here with a pointer to [`laplace_sos_mp2_with_basis`].
pub fn laplace_sos_mp2(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &SosMp2Config,
    formulation: SosFormulation,
) -> Result<SosMp2Result, FerricError> {
    sos_mp2_dispatch(mol, obs, None, dfbs, op, rhf, config, formulation)
}

/// [`laplace_sos_mp2_with_basis`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
/// A system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn laplace_sos_mp2_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &SosMp2Config,
    formulation: SosFormulation,
) -> Result<SosMp2Result, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("laplace_sos_mp2_on", rhf)?;
    laplace_sos_mp2_with_basis(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        sys.op(),
        rhf,
        config,
        formulation,
    )
}

/// [`laplace_sos_mp2`] with the orbital `BasisSet`, which every formulation
/// accepts and [`SosFormulation::Local`] requires.
#[allow(clippy::too_many_arguments)]
pub fn laplace_sos_mp2_with_basis(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &ferric_core::basis::BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &SosMp2Config,
    formulation: SosFormulation,
) -> Result<SosMp2Result, FerricError> {
    sos_mp2_dispatch(mol, obs, Some(obs_bs), dfbs, op, rhf, config, formulation)
}

#[allow(clippy::too_many_arguments)]
fn sos_mp2_dispatch(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: Option<&ferric_core::basis::BasisSet>,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &SosMp2Config,
    formulation: SosFormulation,
) -> Result<SosMp2Result, FerricError> {
    if !config.c_os.is_finite() {
        return Err(FerricError::General(format!(
            "laplace_sos_mp2: c_os must be finite (got {})",
            config.c_os
        )));
    }
    let mut laplace = LaplaceMp2::new(config.n_quad);
    laplace.memory_budget_bytes = config.memory_budget_bytes;
    let e_os = match formulation {
        SosFormulation::Mo => {
            laplace.compute_sos_mo(mol, obs, dfbs, op, rhf, config.frozen_core)?
        }
        SosFormulation::Ao => {
            laplace.compute_sos_ao(mol, obs, dfbs, op, rhf, config.frozen_core, None)?
        }
        SosFormulation::AoSparse(cutoff) => {
            laplace.compute_sos_ao(mol, obs, dfbs, op, rhf, config.frozen_core, Some(cutoff))?
        }
        SosFormulation::Local(cutoff) => {
            let obs_bs = obs_bs.ok_or_else(|| {
                FerricError::General(
                    "SOS-MP2 formulation \"local\" needs the orbital BasisSet (VV-HV \
                     localized virtuals); call laplace_sos_mp2_with_basis"
                        .to_string(),
                )
            })?;
            let (e, stats) = laplace.compute_sos_local(
                mol,
                obs,
                obs_bs,
                dfbs,
                op,
                rhf,
                config.frozen_core,
                crate::laplace_local::LocalRadii::from_cutoff(cutoff),
            )?;
            eprintln!("{stats}");
            e
        }
    };
    let sos_corr = config.c_os * e_os;
    Ok(SosMp2Result {
        total_energy: rhf.energy + sos_corr,
        sos_corr,
        e_os,
        c_os: config.c_os,
        n_quad: config.n_quad,
    })
}

/// Build the occupied pseudo-density P(t)_{μν} = Σ_i C_{μi} exp(t ε_i) C_{νi}.
pub fn build_pseudo_density_occ(
    c: &Array2<f64>,
    eps: &[f64],
    t: f64,
    nocc: usize,
    first_occ: usize,
) -> Array2<f64> {
    let n = c.nrows();
    let mut p = Array2::zeros((n, n));
    for i in 0..nocc {
        let factor = (t * eps[first_occ + i]).exp();
        for mu in 0..n {
            let c_mu_i = c[(mu, first_occ + i)] * factor;
            for nu in 0..n {
                p[(mu, nu)] += c_mu_i * c[(nu, first_occ + i)];
            }
        }
    }
    p
}

/// Build the virtual pseudo-density Q(t)_{μν} = Σ_a C_{μa} exp(-t ε_a) C_{νa}.
pub fn build_pseudo_density_vir(
    c: &Array2<f64>,
    eps: &[f64],
    t: f64,
    nvir: usize,
    nocc_total: usize,
) -> Array2<f64> {
    let n = c.nrows();
    let mut q = Array2::zeros((n, n));
    for a in 0..nvir {
        let factor = (-t * eps[nocc_total + a]).exp();
        for mu in 0..n {
            let c_mu_a = c[(mu, nocc_total + a)] * factor;
            for nu in 0..n {
                q[(mu, nu)] += c_mu_a * c[(nu, nocc_total + a)];
            }
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_integrals::operator::Operator;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    #[test]
    fn test_laplace_mp2_mo_vs_ao() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        let mut laplace = LaplaceMp2::new(3);
        let e_mo = laplace.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();
        let (e_ao, _, _) = laplace
            .compute_ao(&mol, &obs, &dfbs, op, &rhf, 0, None)
            .unwrap();

        eprintln!("Laplace RI-MP2 MO: {e_mo:.10}");
        eprintln!("Laplace RI-MP2 AO: {e_ao:.10}");

        assert!(
            (e_mo - e_ao).abs() < 1e-8,
            "MO and AO Laplace methods should give identical results: {e_mo} vs {e_ao}"
        );
    }

    #[test]
    fn test_laplace_mp2_water_ccpvdz() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        let mut laplace = LaplaceMp2::new(7);
        let e_mo = laplace.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();
        let (e_ao, _, _) = laplace
            .compute_ao(&mol, &obs, &dfbs, op, &rhf, 0, None)
            .unwrap();

        eprintln!("H2O Laplace RI-MP2 MO: {e_mo:.10}");
        eprintln!("H2O Laplace RI-MP2 AO: {e_ao:.10}");

        // MO vs AO: two independent assemblies over the SAME nodes, so this is
        // a round-off bar, not a method bar. Measured 1.3e-15 (release,
        // OPENBLAS_NUM_THREADS=1); bar set ~1000x above it to leave room for
        // summation-order drift across thread counts.
        assert!(
            (e_mo - e_ao).abs() < 1e-12,
            "MO ({e_mo:.14}) and AO ({e_ao:.14}) assemble the same quadrature and must \
             agree to round-off"
        );

        // EXACT density-fitted MP2 for this geometry/basis/aux, at full
        // precision: PySCF mp.dfmp2.DFMP2 fed ferric's own cc-pVDZ and
        // cc-pVDZ-RI JSON, reproduced by an independent dense numpy (i,a,j,b)
        // sum to 1.4e-16. Provenance and the generator:
        // testdata/reference/validation/laplace_mp2/h2o_cc-pvdz.json,
        // scripts/validation/gen_laplace_mp2.py. This replaces a 1e-3-era
        // hard-coded -0.20403347.
        let df_mp2_exact = -0.20403345705528;
        // The residual is minimax-QUADRATURE error at n_quad=7 for this
        // system's range R = 36.40, not implementation error: the same number
        // (-8.307e-8) is reproduced by a numpy sum using the identical nodes
        // (see crates/ferric-mp2/tests/validation_laplace_mp2.rs, which pins
        // ferric against that quadrature-isolated reference at 3.3e-12).
        // Measured |d| = 8.27e-8; bar ~10x above.
        assert!(
            (e_mo - df_mp2_exact).abs() < 1e-6,
            "Laplace RI-MP2 ({e_mo:.10}) vs exact DF-MP2 ({df_mp2_exact:.10}): the gap is \
             n_quad=7 minimax error, measured 8.3e-8"
        );
    }

    /// With a large domain cutoff (whole molecule), Boys LMP2 must reproduce
    /// the canonical Laplace result.  The Boys rotation is unitary so the
    /// energy is invariant; failure here means the pseudo-density build or
    /// domain masking is broken.
    #[test]
    fn test_lmp2_large_cutoff_matches_canonical() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        let mut laplace = LaplaceMp2::new(7);
        let (e_canonical, _, _) = laplace
            .compute_ao(&mol, &obs, &dfbs, op, &rhf, 0, None)
            .unwrap();
        // 20 Bohr (~10 Å) encompasses water entirely — Boys domains include all AOs
        let (e_lmp2, _, _) = laplace
            .compute_ao(&mol, &obs, &dfbs, op, &rhf, 0, Some(20.0))
            .unwrap();

        eprintln!("H2O Laplace canonical: {e_canonical:.10}");
        eprintln!("H2O Laplace LMP2 (20 Bohr cutoff): {e_lmp2:.10}");

        assert!((e_canonical - e_lmp2).abs() < 1e-6,
            "LMP2 with full-molecule domain ({e_lmp2:.8}) should match canonical ({e_canonical:.8})");
    }

    #[test]
    fn test_laplace_quadrature_convergence() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        // 3 points vs 5 points vs 7 points
        let mut lap3 = LaplaceMp2::new(3);
        let mut lap5 = LaplaceMp2::new(5);
        let mut lap7 = LaplaceMp2::new(7);

        let e3 = lap3.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();
        let e5 = lap5.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();
        let e7 = lap7.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();

        eprintln!("H2/cc-pVDZ Laplace MP2: k=3: {e3:.10}, k=5: {e5:.10}, k=7: {e7:.10}");

        // Successive quadrature refinements must CONVERGE, and the step must
        // shrink. Measured on H2/cc-pVDZ (release, OPENBLAS_NUM_THREADS=1):
        // |e3-e5| = 3.99e-6 and |e5-e7| = 3.50e-8, i.e. the 5->7 step is ~114x
        // smaller than the 3->5 step. Bars ~10x above each measurement.
        let d35 = (e3 - e5).abs();
        let d57 = (e5 - e7).abs();
        assert!(d35 < 4e-5, "|e3-e5| = {d35:.3e} (measured 3.99e-6)");
        assert!(d57 < 4e-7, "|e5-e7| = {d57:.3e} (measured 3.50e-8)");
        // The step must actually be shrinking: a flat sequence would pass the
        // two bars above while telling us nothing about convergence.
        assert!(
            d57 < 0.1 * d35,
            "the 5->7 refinement step ({d57:.3e}) must be far smaller than the 3->5 step \
             ({d35:.3e}); measured ratio 1/114"
        );
    }

    /// Widen the AO-Laplace-vs-RI-MP2 cross-check beyond H2/cc-pVDZ (see
    /// `docs/VALIDATION.md`'s "AO-Laplace MP2 (O(N))" row, previously graded
    /// "one molecule"). Methane/cc-pVDZ is a genuinely different test: Td
    /// symmetry, 5 occupied / 4 heavy-plus-H centers, and a much larger
    /// HOMO-LUMO gap than H2 or water — Laplace-quadrature error is
    /// gap-dependent (the minimax range is set by ymin = 2*(LUMO-HOMO)), so
    /// this exercises a different part of the quadrature's operating range.
    ///
    /// Cross-checked against ferric's OWN live `rimp2::ri_mp2` (not a
    /// hardcoded literature number) — this is an internal two-code-path
    /// agreement check, matching how `test_laplace_mp2_h2_sto3g_single_virtual`
    /// already validates against live RI-MP2 rather than a stored reference.
    #[test]
    fn test_laplace_mp2_methane_ccpvdz_vs_live_rimp2() {
        let mol = Molecule::load_xyz("../../testdata/molecules/methane.xyz").unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        let mut laplace = LaplaceMp2::new(7);
        let e_mo = laplace.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();
        let (e_ao, _, _) = laplace
            .compute_ao(&mol, &obs, &dfbs, op, &rhf, 0, None)
            .unwrap();

        let ri = crate::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &crate::rimp2::RiMp2Config::default(),
        )
        .unwrap();

        eprintln!(
            "CH4/cc-pVDZ Laplace MO: {e_mo:.10}  AO: {e_ao:.10}  live RI-MP2: {:.10}",
            ri.mp2_corr
        );

        // Round-off bar: same nodes, two assemblies. Measured < 1e-14.
        assert!(
            (e_mo - e_ao).abs() < 1e-12,
            "MO and AO Laplace methods should agree on methane to round-off: {e_mo:.14} vs {e_ao:.14}"
        );
        // vs live canonical RI-MP2: pure n_quad=7 minimax error for CH4's
        // range R = 19.04, the smallest of the validated set. Measured
        // |d| = 8.0e-9 (release, OPENBLAS_NUM_THREADS=1); bar ~10x above.
        let d = (e_mo - ri.mp2_corr).abs();
        assert!(d < 1e-7,
            "Laplace RI-MP2 ({e_mo:.10}) vs live RI-MP2 ({:.10}) on methane/cc-pVDZ: |d| = {d:.3e}, measured 8.0e-9",
            ri.mp2_corr);
    }

    /// Widen basis coverage: water/aug-cc-pVDZ adds diffuse functions (a
    /// wider, more diffuse virtual space than the plain cc-pVDZ case already
    /// covered), cross-checked against ferric's own live RI-MP2 rather than
    /// a stored reference number.
    #[test]
    fn test_laplace_mp2_water_augccpvdz_vs_live_rimp2() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("aug-cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs_set = basis::bundled("aug-cc-pvdz-rifit").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        let mut laplace = LaplaceMp2::new(7);
        let e_mo = laplace.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();
        let (e_ao, _, _) = laplace
            .compute_ao(&mol, &obs, &dfbs, op, &rhf, 0, None)
            .unwrap();

        let ri = crate::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &crate::rimp2::RiMp2Config::default(),
        )
        .unwrap();

        eprintln!(
            "H2O/aug-cc-pVDZ Laplace MO: {e_mo:.10}  AO: {e_ao:.10}  live RI-MP2: {:.10}",
            ri.mp2_corr
        );

        // Round-off bar: same nodes, two assemblies. Measured < 1e-14.
        assert!(
            (e_mo - e_ao).abs() < 1e-12,
            "MO and AO Laplace methods should agree on water/aug-cc-pVDZ to round-off: \
             {e_mo:.14} vs {e_ao:.14}"
        );
        // vs live canonical RI-MP2: n_quad=7 minimax error at R = 45.67, the
        // WIDEST range of the validated set (deep O 1s core AND a diffuse
        // basis), hence the largest error of the set. Measured |d| = 2.22e-7
        // (release, OPENBLAS_NUM_THREADS=1); bar ~10x above.
        let d = (e_mo - ri.mp2_corr).abs();
        assert!(d < 2e-6,
            "Laplace RI-MP2 ({e_mo:.10}) vs live RI-MP2 ({:.10}) on water/aug-cc-pVDZ: |d| = {d:.3e}, measured 2.22e-7",
            ri.mp2_corr);
    }

    // -----------------------------------------------------------------------
    // Laplace SOS-MP2
    //
    // The hard reference is `ri_mp2_spin_components(..).e_os` — the SAME
    // opposite-spin energy computed by an unrelated code path (canonical
    // denominators, no Laplace transform). c_os = 1.0 must reproduce it to the
    // quadrature error, and the MO and AO formulations must reproduce each
    // other to round-off.
    // -----------------------------------------------------------------------

    /// Small closed-shell setups. water/STO-3G and water/6-31G only — the
    /// algebra is what is under test, not scaling.
    fn setup_sos(basis_name: &str) -> (Molecule, PreparedBasis, PreparedBasis, ScfResult) {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled(basis_name).unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        // cc-pVDZ-RI is the bundled aux set; the RI error is common to both the
        // Laplace and the canonical reference, so it cancels in the comparison.
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        (mol, obs, dfbs, rhf)
    }

    /// c_os = 1.0 must reproduce `ri_mp2_spin_components(..).e_os`, and the
    /// deviation must SHRINK as n_quad goes 3 -> 5 -> 7. Both formulations.
    #[test]
    fn sos_cos_one_reproduces_ri_mp2_e_os_and_converges_in_n_quad() {
        for basis_name in ["sto-3g", "6-31g"] {
            let (mol, obs, dfbs, rhf) = setup_sos(basis_name);
            let op = Operator::coulomb();

            // Reference: canonical-denominator opposite-spin MP2.
            let (sc, _) = crate::rimp2::ri_mp2_spin_components(
                &mol,
                &obs,
                &dfbs,
                op,
                &rhf,
                &crate::rimp2::RiMp2Config::default(),
            )
            .unwrap();
            eprintln!(
                "\n=== water/{basis_name}: reference E_OS = {:.12} ===",
                sc.e_os
            );
            assert!(
                sc.e_os.abs() > 1e-4,
                "reference E_OS is ~0 — the comparison below would be vacuous"
            );

            let mut prev_mo = f64::INFINITY;
            for &n_quad in &[3usize, 5, 7] {
                let cfg = SosMp2Config {
                    c_os: 1.0,
                    n_quad,
                    ..Default::default()
                };
                let mo =
                    laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg, SosFormulation::Mo).unwrap();
                let ao =
                    laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg, SosFormulation::Ao).unwrap();

                let dev_mo = (mo.e_os - sc.e_os).abs();
                let dev_ao = (ao.e_os - sc.e_os).abs();
                eprintln!(
                    "n_quad={n_quad}: MO E_OS={:.12} (dev {dev_mo:.3e})  \
                     AO E_OS={:.12} (dev {dev_ao:.3e})  |MO-AO|={:.3e}",
                    mo.e_os,
                    ao.e_os,
                    (mo.e_os - ao.e_os).abs()
                );

                // MO and AO are different algebra for the same quantity.
                assert!(
                    (mo.e_os - ao.e_os).abs() < 1e-9,
                    "MO ({}) and AO ({}) SOS formulations must agree at n_quad={n_quad}",
                    mo.e_os,
                    ao.e_os
                );
                // c_os = 1 must be the bare OS energy, not a scaled one.
                assert!((mo.sos_corr - mo.e_os).abs() < 1e-14);
                assert!(
                    dev_mo < 1e-3,
                    "n_quad={n_quad}: Laplace SOS E_OS ({}) must match canonical \
                     E_OS ({}) to the quadrature error",
                    mo.e_os,
                    sc.e_os
                );
                // Quadrature must actually converge, not just be close once.
                assert!(
                    dev_mo <= prev_mo,
                    "increasing n_quad to {n_quad} made the deviation WORSE \
                     ({dev_mo:.3e} vs {prev_mo:.3e})"
                );
                prev_mo = dev_mo;
            }
            // The tightest grid must be tight.
            assert!(
                prev_mo < 1e-5,
                "n_quad=7 deviation {prev_mo:.3e} is too large"
            );
        }
    }

    /// The SOS energy must be the OPPOSITE-SPIN part alone — numerically
    /// distinct from the full MP2 correlation energy and from the same-spin
    /// part. Without this a mutation returning the total MP2 energy would still
    /// pass a loose "close to reference" check.
    #[test]
    fn sos_is_the_opposite_spin_part_not_the_total() {
        let (mol, obs, dfbs, rhf) = setup_sos("6-31g");
        let op = Operator::coulomb();
        let (sc, _) = crate::rimp2::ri_mp2_spin_components(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &crate::rimp2::RiMp2Config::default(),
        )
        .unwrap();
        let cfg = SosMp2Config {
            c_os: 1.0,
            ..Default::default()
        };
        let got = laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg, SosFormulation::Mo).unwrap();

        eprintln!(
            "water/6-31G: E_OS={:.12}, E_SS={:.12}, E_total={:.12}, Laplace SOS={:.12}",
            sc.e_os, sc.e_ss, sc.e_total, got.e_os
        );
        assert!(
            sc.e_ss.abs() > 1e-4,
            "E_SS must be nonzero for this test to discriminate"
        );
        assert!(
            (got.e_os - sc.e_total).abs() > 1e-4,
            "SOS E_OS ({}) must NOT be the total MP2 correlation energy ({})",
            got.e_os,
            sc.e_total
        );
        assert!(
            (got.e_os - sc.e_ss).abs() > 1e-4,
            "SOS E_OS ({}) must NOT be the same-spin energy ({})",
            got.e_os,
            sc.e_ss
        );
        // Opposite-spin correlation is negative and, for a closed shell, the
        // dominant share of the total.
        assert!(got.e_os < 0.0, "E_OS must be negative, got {}", got.e_os);
    }

    /// `c_os` must actually scale, the default must be Jung/Head-Gordon 1.3, and
    /// the total energy must be `E_SCF + c_os·E_OS`.
    #[test]
    fn sos_config_scales_and_defaults_to_jung_head_gordon() {
        let d = SosMp2Config::default();
        assert_eq!(
            d.c_os, 1.3,
            "SOS-MP2 default c_os must be 1.3 (Jung/Head-Gordon)"
        );
        assert_eq!(d.frozen_core, 0);
        assert_eq!(d.n_quad, 7);

        let (mol, obs, dfbs, rhf) = setup_sos("sto-3g");
        let op = Operator::coulomb();
        let unit = laplace_sos_mp2(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &SosMp2Config {
                c_os: 1.0,
                ..Default::default()
            },
            SosFormulation::Mo,
        )
        .unwrap();
        let scaled = laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &d, SosFormulation::Mo).unwrap();

        eprintln!(
            "water/STO-3G: E_OS={:.12}, c_os=1.3 -> sos_corr={:.12}",
            unit.e_os, scaled.sos_corr
        );
        // The UNSCALED component is the same regardless of c_os.
        assert!(
            (scaled.e_os - unit.e_os).abs() < 1e-14,
            "e_os must be reported unscaled"
        );
        assert!(
            (scaled.sos_corr - 1.3 * unit.e_os).abs() < 1e-12,
            "sos_corr must be c_os * e_os"
        );
        // Discrimination: 1.3x must be numerically distinguishable from 1.0x.
        assert!((scaled.sos_corr - unit.sos_corr).abs() > 1e-4);
        assert!(
            (scaled.total_energy - (rhf.energy + scaled.sos_corr)).abs() < 1e-12,
            "total_energy must be E_SCF + sos_corr"
        );
        assert_eq!(scaled.c_os, 1.3);
    }

    /// `select_minimax_points` hard-errors outside {3,5,7} by design. The SOS
    /// wrapper must propagate that as an error, not panic or silently coerce.
    #[test]
    fn sos_rejects_unsupported_n_quad() {
        let (mol, obs, dfbs, rhf) = setup_sos("sto-3g");
        let op = Operator::coulomb();
        for bad in [0usize, 1, 4, 6, 9] {
            let cfg = SosMp2Config {
                n_quad: bad,
                ..Default::default()
            };
            let r = laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg, SosFormulation::Mo);
            assert!(
                r.is_err(),
                "n_quad={bad} must be rejected, not silently coerced"
            );
        }
        // And a non-finite c_os is config, so it errors rather than producing NaN.
        for bad in [f64::NAN, f64::INFINITY] {
            let cfg = SosMp2Config {
                c_os: bad,
                ..Default::default()
            };
            assert!(
                laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg, SosFormulation::Mo).is_err()
            );
        }
    }

    /// nvir = 1 regression: with a single virtual orbital (H2/STO-3G) BOTH
    /// operands of the exchange-energy GEMM have row-stride 1, and ndarray's
    /// `dot` then allocates its output in COLUMN-major order
    /// (`(m, n).set_f(lhs_s0 == 1 && rhs_s0 == 1)` in impl_linalg.rs). The
    /// flat-index contraction assumed C order and `as_slice()` panicked.
    #[test]
    fn test_laplace_mp2_h2_sto3g_single_virtual() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        let mut laplace = LaplaceMp2::new(7);
        let e_laplace = laplace.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();

        let ri = crate::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &crate::rimp2::RiMp2Config::default(),
        )
        .unwrap();
        eprintln!("Laplace: {e_laplace:.10}  RI-MP2: {:.10}", ri.mp2_corr);
        assert!(
            (e_laplace - ri.mp2_corr).abs() < 1e-5,
            "Laplace-MP2 must match RI-MP2 on a single-virtual system: {e_laplace} vs {}",
            ri.mp2_corr
        );
    }

    /// The SOS formulation selector must be STRICT.
    ///
    /// Both the CLI (`[mp2] sos_formulation`) and the Python binding
    /// (`formulation=`) route through this, so a silent fallback here would
    /// hand a user a different algebra than the one they asked for. `"MO"` is
    /// the realistic typo: right word, wrong case.
    #[test]
    fn sos_formulation_parses_strictly() {
        let p = |s, c| SosFormulation::parse_config_str(s, c);
        assert_eq!(p(None, None).unwrap(), SosFormulation::Mo);
        assert_eq!(p(Some("mo"), None).unwrap(), SosFormulation::Mo);
        assert_eq!(p(Some("ao"), None).unwrap(), SosFormulation::Ao);
        assert_eq!(
            p(Some("ao-sparse"), Some(8.0)).unwrap(),
            SosFormulation::AoSparse(8.0)
        );
        assert_eq!(
            p(Some("local"), Some(6.0)).unwrap(),
            SosFormulation::Local(6.0)
        );
        let msg = p(Some("local"), None).unwrap_err().to_string();
        assert!(
            msg.contains("\"local\" requires a domain cutoff"),
            "got: {msg}"
        );

        for bad in [
            "MO",
            "AO",
            "Mo",
            "mo ",
            "",
            "molecular-orbital",
            "sos",
            "aosparse",
        ] {
            let msg = p(Some(bad), None).unwrap_err().to_string();
            assert!(
                msg.contains("unknown SOS-MP2 formulation") && msg.contains(bad),
                "{bad:?} must be rejected by name, got: {msg}"
            );
        }

        // "ao-sparse" without a cutoff must ERROR, not pick a default radius:
        // the right radius is system- and basis-dependent, and a wrong one
        // silently changes the energy.
        let msg = p(Some("ao-sparse"), None).unwrap_err().to_string();
        assert!(msg.contains("requires a domain cutoff"), "got: {msg}");

        for bad_cut in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let msg = p(Some("ao-sparse"), Some(bad_cut)).unwrap_err().to_string();
            assert!(msg.contains("must be finite and > 0"), "{bad_cut}: {msg}");
        }

        // A cutoff on an EXACT formulation is a configuration error, not a
        // no-op — silently ignoring it would run a different method than the
        // one the user configured.
        for exact in [None, Some("mo"), Some("ao")] {
            let msg = p(exact, Some(8.0)).unwrap_err().to_string();
            assert!(
                msg.contains("only meaningful with formulation"),
                "{exact:?} + cutoff must be rejected, got: {msg}"
            );
        }
    }

    /// The sparse AO path converges to the exact AO path as the domain radius
    /// grows, and reproduces it EXACTLY once the cutoff spans the molecule.
    ///
    /// Uses butane, not water: water's diameter is 2.9 Bohr, so every cutoff
    /// >= 3 already covers the whole molecule and the test would pass
    /// vacuously (measured: |d| = 0.0 at EVERY radius >= 3). Butane is 10.5
    /// Bohr across, so the small radii here genuinely truncate.
    ///
    /// The `r = 4` deviation is asserted to be SMALL (< 0.1%) but NONZERO: small
    /// because the localized construction truncates accurately, nonzero so the
    /// sweep provably contains a radius that masks something. (This doc used to
    /// say the r = 4 deviation was asserted LARGE and pointed at a test named
    /// `sos_ao_sparse_truncation_radius_tracks_molecular_diameter`; both
    /// predate the 2026-07-27 index-mismatch fix. That test is now
    /// `sos_ao_sparse_truncation_radius_is_transferable_across_sizes`.)
    #[test]
    fn sos_ao_sparse_converges_to_dense_as_cutoff_grows() {
        let mol = Molecule::load_xyz(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/alkane_4.xyz"
        ))
        .unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let aux = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();

        let sos = |form| {
            laplace_sos_mp2(
                &mol,
                &obs,
                &dfbs,
                op,
                &rhf,
                &SosMp2Config {
                    c_os: 1.0,
                    ..Default::default()
                },
                form,
            )
            .unwrap()
            .e_os
        };

        let dense = sos(SosFormulation::Ao);
        let radii = [4.0, 6.0, 8.0, 12.0];
        let devs: Vec<f64> = radii
            .iter()
            .map(|&r| (sos(SosFormulation::AoSparse(r)) - dense).abs())
            .collect();
        eprintln!("butane/STO-3G dense e_os = {dense:.12}");
        for (r, d) in radii.iter().zip(&devs) {
            eprintln!(
                "  cutoff {r:5.1} Bohr -> |d| = {d:.3e}  ({:.1}%)",
                100.0 * d / dense.abs()
            );
        }

        // Monotone: a larger domain can only ADD terms back.
        for w in devs.windows(2) {
            assert!(
                w[1] <= w[0] * 1.001,
                "sparse must approach dense as the cutoff grows, got {devs:?}"
            );
        }
        // A cutoff spanning the molecule is a vacuous mask => exact.
        assert!(
            devs[3] < 1e-10,
            "a cutoff spanning the molecule must reproduce the dense AO path \
             exactly, got |d| = {:.3e}",
            devs[3]
        );

        // THE POSITIVE CLAIM (rewritten 2026-07-27, see the index-mismatch fix
        // in boys::build_pseudo_density_occ_sparse). Truncation now PAYS: a
        // 4 Bohr domain on a 10.5 Bohr molecule already reaches well inside
        // chemical accuracy. Before the fix this same row was 63.3% error.
        assert!(
            devs[0] < 1e-3 * dense.abs(),
            "cutoff 4 Bohr on butane should be near-exact after the localized \
             exp(tF) fix; got {:.3e} of {dense:.6} ({:.3}%) — a large deviation \
             here means the canonical/localized index mismatch is BACK",
            devs[0],
            100.0 * devs[0] / dense.abs()
        );

        // TEETH: the sweep must still contain a radius that genuinely masks
        // something, or "near-exact everywhere" would be trivially true and
        // this test would prove nothing. r=4 must be a real restriction, i.e.
        // strictly worse than the vacuous r=12.
        assert!(
            devs[0] > devs[3],
            "r=4 must be a GENUINE restriction (worse than the vacuous r=12): \
             {:.3e} vs {:.3e} — if these are equal the mask is doing nothing \
             and the test is vacuous",
            devs[0],
            devs[3]
        );
    }

    /// TRUNCATION IS TRANSFERABLE — a fixed radius works across system sizes.
    ///
    /// # History: this test used to pin the OPPOSITE claim
    ///
    /// It formerly asserted that the radius needed for 1% accuracy TRACKS THE
    /// MOLECULAR DIAMETER, with a table showing r(1%) == r(exact) at every
    /// size, and concluded there was no accurate-and-profitable regime. That
    /// was an artifact of an index-mismatch bug in
    /// `boys::build_pseudo_density_occ_sparse`, which masked CANONICAL orbital
    /// i by LOCALIZED orbital i's domain. Because the two index sets are
    /// unrelated after a Jacobi rotation, exactness required every ball to
    /// cover every AO — which PREDICTS r(exact) ~ diameter a priori, with no
    /// physics involved. The old test faithfully pinned that prediction.
    ///
    /// The test did its job: it FAILED the moment the construction was fixed,
    /// with its own message saying the negative result "needs revisiting".
    /// This is what a tripwire is for.
    ///
    /// # What is asserted now
    ///
    /// A radius that is exact for butane (10.5 Bohr across) must ALSO be
    /// essentially exact for octane (19.9 Bohr) — i.e. the usable radius does
    /// NOT grow with the molecule. Measured after the fix: octane at 12 Bohr
    /// is exact to round-off, and danuglipron (71 atoms, 31.3 Bohr) reaches
    /// 0.05% at r = 4 Bohr, a domain spanning ~13% of its diameter.
    ///
    /// If this test ever fails again with octane badly wrong at a radius that
    /// suffices for butane, the index mismatch (or an equivalent masking
    /// error) has returned.
    #[test]
    fn sos_ao_sparse_truncation_radius_is_transferable_across_sizes() {
        let run = |name: &str, cutoff: f64| -> (f64, f64) {
            let mol = Molecule::load_xyz(&format!(
                "{}/../../testdata/molecules/{name}.xyz",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap();
            let bs = basis::bundled("sto-3g").unwrap();
            let aux = basis::bundled("cc-pvdz-ri").unwrap();
            let obs = PreparedBasis::new(&mol, &bs).unwrap();
            let dfbs = PreparedBasis::new(&mol, &aux).unwrap();
            let op = Operator::coulomb();
            let bounds = SchwarzBounds::compute(op, &obs).unwrap();
            let rhf = solve_rhf(
                &ferric_core::parallel::ParallelContext::default(),
                &mol,
                &obs,
                op,
                &bounds,
                &RhfConfig::default().with_energy_conv(1e-10),
            )
            .unwrap();
            let cfg = SosMp2Config {
                c_os: 1.0,
                ..Default::default()
            };
            let dense = laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg, SosFormulation::Ao)
                .unwrap()
                .e_os;
            let sparse = laplace_sos_mp2(
                &mol,
                &obs,
                &dfbs,
                op,
                &rhf,
                &cfg,
                SosFormulation::AoSparse(cutoff),
            )
            .unwrap()
            .e_os;
            (dense, (sparse - dense).abs() / dense.abs())
        };

        // A radius that is EXACT for butane (10.5 Bohr across) must ALSO be
        // essentially exact for octane (19.9 Bohr across): the usable radius
        // transfers between system sizes. (This comment previously stated the
        // retracted opposite claim; the assertions below were already the
        // corrected ones.)
        let (_, rel_butane) = run("alkane_4", 12.0);
        let (_, rel_octane) = run("alkane_8", 12.0);
        eprintln!(
            "cutoff 12 Bohr: butane rel err {rel_butane:.3e}, octane rel err {rel_octane:.3e}"
        );
        assert!(
            rel_butane < 1e-9,
            "12 Bohr spans butane, expected exact: {rel_butane:.3e}"
        );
        // THE CLAIM: the same radius transfers to a molecule ~2x the size.
        assert!(
            rel_octane < 1e-6,
            "a 12 Bohr radius that is exact for butane must also be essentially \
             exact for octane (transferability); got {rel_octane:.3e}. A LARGE \
             value here means the canonical/localized index mismatch in \
             build_pseudo_density_occ_sparse has returned — that bug made the \
             usable radius track the molecular diameter"
        );
        // TEETH: a radius far BELOW both diameters must still be a genuine
        // restriction on the larger molecule, or the sweep proves nothing.
        let (_, rel_octane_tight) = run("alkane_8", 3.0);
        eprintln!("cutoff  3 Bohr: octane rel err {rel_octane_tight:.3e}");
        assert!(
            rel_octane_tight > rel_octane,
            "a 3 Bohr domain must be a stricter restriction than 12 Bohr on \
             octane ({rel_octane_tight:.3e} vs {rel_octane:.3e}); if equal, the \
             mask is inert and this test is vacuous"
        );
    }

    /// EXACTNESS ANCHOR for the domain-truncated AO path, against the MO path.
    ///
    /// A cutoff larger than any interatomic distance makes every domain the
    /// whole basis (a vacuous mask), so `AoSparse` must reproduce
    /// `compute_sos_mo`, a different algebra for the same quantity, to
    /// round-off. The older tests compare `AoSparse` with `Ao` only, so a defect
    /// shared by both AO routes would pass them. This one compares across the
    /// AO/MO construction boundary.
    ///
    /// Butane (10.5 Bohr across) as well as water: on butane the Boys rotation
    /// is far from the identity, so `exp(t F_loc)` in the localized basis has
    /// to equal the canonical `exp(t eps)`. An index-mismatch bug of the
    /// 2026-07-27 kind breaks exactly that.
    #[test]
    fn sos_ao_sparse_infinite_cutoff_reproduces_mo() {
        let cases: [(&str, &str); 2] = [("water", "6-31g"), ("alkane_4", "sto-3g")];
        for (name, basis_name) in cases {
            let (mol, obs, dfbs, rhf) = if name == "water" {
                setup_sos(basis_name)
            } else {
                let mol = Molecule::load_xyz(&format!(
                    "{}/../../testdata/molecules/{name}.xyz",
                    env!("CARGO_MANIFEST_DIR")
                ))
                .unwrap();
                let obs = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
                let dfbs =
                    PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
                let op = Operator::coulomb();
                let bounds = SchwarzBounds::compute(op, &obs).unwrap();
                let rhf = solve_rhf(
                    &ferric_core::parallel::ParallelContext::default(),
                    &mol,
                    &obs,
                    op,
                    &bounds,
                    &RhfConfig::default().with_energy_conv(1e-10),
                )
                .unwrap();
                (mol, obs, dfbs, rhf)
            };
            let op = Operator::coulomb();
            let cfg = SosMp2Config {
                c_os: 1.0,
                ..Default::default()
            };
            let mo = laplace_sos_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg, SosFormulation::Mo)
                .unwrap()
                .e_os;
            let sparse = laplace_sos_mp2(
                &mol,
                &obs,
                &dfbs,
                op,
                &rhf,
                &cfg,
                SosFormulation::AoSparse(1.0e6),
            )
            .unwrap()
            .e_os;
            let d = (sparse - mo).abs();
            eprintln!("{name}/{basis_name}: MO {mo:.12}  AoSparse(inf) {sparse:.12}  |d| {d:.3e}");
            assert!(
                mo.abs() > 1e-3,
                "{name}: E_OS ~0, the anchor would be vacuous"
            );
            assert!(
                d <= 1e-9,
                "{name}/{basis_name}: AoSparse with a vacuous cutoff must reproduce \
                 compute_sos_mo to 1e-9, got |d| = {d:.3e}"
            );
        }
    }

    /// RHF on a bundled test molecule (Coulomb, cc-pVDZ-RI aux).
    fn setup_named(
        name: &str,
        basis_name: &str,
    ) -> (Molecule, PreparedBasis, PreparedBasis, ScfResult) {
        if name == "water" {
            return setup_sos(basis_name);
        }
        let mol = Molecule::load_xyz(&format!(
            "{}/../../testdata/molecules/{name}.xyz",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        (mol, obs, dfbs, rhf)
    }

    fn sos_local(
        sys: &(Molecule, PreparedBasis, PreparedBasis, ScfResult),
        basis_name: &str,
        radii: crate::laplace_local::LocalRadii,
        frozen_core: usize,
    ) -> (f64, crate::laplace_local::LocalStats) {
        let (mol, obs, dfbs, rhf) = sys;
        let bs = basis::bundled(basis_name).unwrap();
        let mut lp = LaplaceMp2::new(7);
        lp.compute_sos_local(
            mol,
            obs,
            &bs,
            dfbs,
            Operator::coulomb(),
            rhf,
            frozen_core,
            radii,
        )
        .unwrap()
    }

    fn radii(vir: f64, pair_tau: f64, occ: f64) -> crate::laplace_local::LocalRadii {
        crate::laplace_local::LocalRadii {
            vir,
            pair_tau,
            occ,
            energy_tau: 0.0,
        }
    }

    fn sos_mo(
        sys: &(Molecule, PreparedBasis, PreparedBasis, ScfResult),
        frozen_core: usize,
    ) -> f64 {
        let (mol, obs, dfbs, rhf) = sys;
        let mut lp = LaplaceMp2::new(7);
        lp.compute_sos_mo(mol, obs, dfbs, Operator::coulomb(), rhf, frozen_core)
            .unwrap()
    }

    /// EXACTNESS ANCHOR for `local`: with every radius larger than the
    /// molecule, the four truncations (see `laplace_local`) are vacuous and the
    /// LMO x LVO construction must reproduce `compute_sos_mo` to round-off.
    /// Butane/6-31G is the case where both rotations (Boys, VV-HV) are far
    /// from the identity and the basis has split valence; the frozen-core case
    /// checks the active-space slicing.
    #[test]
    fn sos_local_infinite_cutoff_reproduces_mo() {
        for (name, basis_name, fc) in [
            ("water", "6-31g", 0usize),
            ("alkane_4", "sto-3g", 0),
            ("alkane_4", "6-31g", 0),
            ("alkane_4", "6-31g", 4),
        ] {
            let sys = setup_named(name, basis_name);
            let mo = sos_mo(&sys, fc);
            let (loc, st) = sos_local(&sys, basis_name, radii(1e6, 0.0, 1e6), fc);
            let d = (loc - mo).abs();
            eprintln!(
                "{name}/{basis_name} fc={fc}: MO {mo:.12} local(inf) {loc:.12} |d| {d:.3e}  {st}"
            );
            assert!(mo.abs() > 1e-3, "E_OS ~0: vacuous anchor");
            assert_eq!(
                st.t_size,
                st.n_lmo * st.n_lvo,
                "r=inf must keep every (i,a)"
            );
            assert!(
                d <= 1e-9,
                "{name}/{basis_name} fc={fc}: local with vacuous radii must reproduce \
                 compute_sos_mo to 1e-9, got {d:.3e}"
            );
        }
    }

    /// EXACTNESS ANCHOR for the energy cut (TE): a positive but negligible
    /// threshold runs the selection/re-indexing code (0.0 skips it) and must
    /// keep every column and reproduce the MO energy; a real threshold must
    /// drop columns and change the energy. (Not asserted: a sign. With the
    /// non-diagonal E(t), Q(t) of localized bases, dropping columns is not
    /// term-wise monotone, even though every measured cut so far lowered |E_OS|.)
    #[test]
    fn sos_local_energy_cut_trivial_limit_and_teeth() {
        let sys = setup_named("alkane_4", "6-31g");
        let mo = sos_mo(&sys, 0);
        let mut rd = radii(1e6, 0.0, 1e6);
        rd.energy_tau = 1e-300;
        let (e, st) = sos_local(&sys, "6-31g", rd, 0);
        eprintln!("butane/6-31G tau=1e-300: |d| {:.3e}  {st}", (e - mo).abs());
        assert_eq!(
            st.t_size, st.t_size_geom,
            "a negligible tau must keep every column"
        );
        assert!(
            (e - mo).abs() <= 1e-9,
            "TE trivial limit: |d| = {:.3e}",
            (e - mo).abs()
        );
        rd.energy_tau = 1e-4;
        let (e, st) = sos_local(&sys, "6-31g", rd, 0);
        eprintln!(
            "butane/6-31G tau=1e-4: rel {:.3e}  {st}",
            (e - mo).abs() / mo.abs()
        );
        assert!(st.t_size < st.t_size_geom, "tau=1e-4 must drop columns");
        assert!((e - mo).abs() > 0.0, "a real cut cannot be bit-exact");
    }

    /// TEETH for `local`: on octane/6-31G (19.9 Bohr long; 6-31G, because
    /// STO-3G hid the AO-virtual failure recorded in `laplace_local`'s doc)
    /// each radius must be a GENUINE restriction (fewer inner columns, a
    /// nonzero error) and the error must shrink as the virtual radius grows.
    /// Without the restriction assertions a mask that does nothing would pass
    /// the anchor and this test alike.
    #[test]
    fn sos_local_radius_restricts_cost_and_converges() {
        let sys = setup_named("alkane_8", "6-31g");
        let mo = sos_mo(&sys, 0);
        let mut rels = Vec::new();
        let mut prev_t = 0usize;
        for r in [4.0, 6.0, 9.0] {
            let (e, st) = sos_local(
                &sys,
                "6-31g",
                crate::laplace_local::LocalRadii::from_cutoff(r),
                0,
            );
            let rel = (e - mo).abs() / mo.abs();
            eprintln!("octane/6-31G r={r}: rel err {rel:.3e}  {st}");
            assert!(
                st.t_size < st.n_lmo * st.n_lvo,
                "r={r} must truncate the inner index"
            );
            assert!(rel > 0.0, "r={r}: a real truncation cannot be bit-exact");
            assert!(st.t_size > prev_t, "|T| must grow with r");
            prev_t = st.t_size;
            rels.push(rel);
        }
        assert!(
            rels[2] < rels[0],
            "the error must shrink from r=4 to r=9: {rels:?}"
        );
        // T1 alone (vir vacuous, occ = 6 Bohr on a 20 Bohr chain) must be a real
        // restriction with a small error. (Schwarz TA at 1e-10 keeps every shell
        // pair on a molecule this short, so it is not what is restricted here.)
        let (e_ao, st) = sos_local(&sys, "6-31g", radii(1e6, 1e-10, 6.0), 0);
        let rel_ao = (e_ao - mo).abs() / mo.abs();
        eprintln!("octane/6-31G vir=inf occ=6 tau=1e-10: rel err {rel_ao:.3e}  {st}");
        assert!(rel_ao > 0.0 && rel_ao < 1e-3, "occ=6 alone: {rel_ao:.3e}");
    }

    // -----------------------------------------------------------------------
    // SOS-MP2 J trace from the lower triangle (`sos_j_square_trace`) against
    // the full-GEMM oracle (`sos_j_square_trace_full_gemm`).
    //
    // Not bitwise: the two arms form each J_PQ = Σ_k b_Pk b_Qk (k over the
    // n = nocc·nvir columns) with different GEMM shapes (the oracle's Ĵ_PQ and
    // Ĵ_QP need not even agree), and sum the m = naux² squares in a different
    // order. The bar is the summation-order bound (Higham, Accuracy and
    // Stability of Numerical Algorithms, 2nd ed., Lemma 3.1, eqs. (3.4)-(3.5)),
    // with u = f64::EPSILON / 2 and γ_k = k·u / (1 − k·u):
    //
    //   1. Any-order dot product: |Ĵ_PQ − J_PQ| ≤ γ_n A_PQ, A = |b| |b|ᵀ, for
    //      every element either arm computes.
    //   2. Squares, per arm x, with |J| ≤ |Ĵ_old| + γ_n A:
    //      |Ĵ_x² − J²| ≤ γ_n A (2|J| + γ_n A) ≤ γ_n A (2|Ĵ_old| + 3γ_n A).
    //      Summed over the m entries: E1 = γ_n Σ_PQ A_PQ (2|Ĵ_old,PQ| + 3γ_n A_PQ).
    //   3. Sum of m nonnegative terms, each one rounded product (the ×2 for
    //      the strict lower triangle is exact), in any order or tree: relative
    //      error ≤ γ_{m+1} of the exact sum of those terms, which is at most
    //      S_old + 2·E1 (taken as γ_{m+2} to absorb the second-order slack).
    //
    //   Per quadrature point, charging both arms against the exact S:
    //     |S_old − S_new| ≤ 2 [ E1 + γ_{m+2} (S_old + 2·E1) ].
    //   Energy: E = −Σ_k w_k S_k over n_quad points; the outer fold adds
    //   γ_{n_quad} Σ_k |w_k S_k| per arm, so
    //     |E_old − E_new| ≤ Σ_k |w_k| bound_k + 2 γ_{n_quad} Σ_k |w_k S_k|.
    //
    // A and Ĵ_old are evaluated from the same b the arms see. The tests print
    // the observed difference next to the bar.
    // -----------------------------------------------------------------------

    fn gamma(k: usize) -> f64 {
        let ku = k as f64 * (f64::EPSILON / 2.0);
        ku / (1.0 - ku)
    }

    /// The per-point summation-order bound on |S_old − S_new| (items 1-3).
    fn sos_j_trace_bound(b: &Array2<f64>) -> f64 {
        let (naux, n) = b.dim();
        let abs_b = b.mapv(f64::abs);
        let a = abs_b.dot(&abs_b.t());
        let j = b.dot(&b.t());
        let g_n = gamma(n);
        let mut e1 = 0.0;
        let mut s = 0.0;
        for (&aij, &jij) in a.iter().zip(j.iter()) {
            e1 += g_n * aij * (2.0 * jij.abs() + 3.0 * g_n * aij);
            s += jij * jij;
        }
        2.0 * (e1 + gamma(naux * naux + 2) * (s + 2.0 * e1))
    }

    /// Deterministic (naux × n) amplitudes with no symmetry and both signs.
    fn lcg_matrix(naux: usize, n: usize, seed: u64) -> Array2<f64> {
        let mut x = seed;
        Array2::from_shape_fn((naux, n), |_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
    }

    /// Ragged multi-tile shape (300 = 128 + 128 + 44 rows): the lower-triangle
    /// trace matches the full-GEMM oracle within the summation-order bound,
    /// and is bit-identical on pools of 1, 2 and 6 threads.
    ///
    /// FAILS if a tile's strictly-lower part is not doubled, the diagonal is
    /// counted twice, the upper part of a diagonal tile is counted, the ragged
    /// last tile is dropped, or the block sums are folded in a pool-dependent
    /// order.
    #[test]
    fn sos_j_lower_triangle_trace_matches_full_gemm_within_the_summation_bound() {
        for (naux, n, seed) in [(300usize, 517usize, 7u64), (128, 64, 11), (5, 40, 3)] {
            let b = lcg_matrix(naux, n, seed);
            let oracle = sos_j_square_trace_full_gemm(&b);
            let bound = sos_j_trace_bound(&b);
            let run = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| sos_j_square_trace(&b))
            };
            let got = run(1);
            eprintln!(
                "naux={naux} n={n}: S={oracle:.17e} |diff|={:.3e} bound={bound:.3e}",
                (got - oracle).abs()
            );
            assert!(
                (got - oracle).abs() <= bound,
                "naux={naux}: lower-triangle trace {got:.17e} vs full GEMM {oracle:.17e} \
                 differs by {:.3e}, above the summation-order bound {bound:.3e}",
                (got - oracle).abs()
            );
            for threads in [2, 6] {
                assert_eq!(
                    run(threads).to_bits(),
                    got.to_bits(),
                    "naux={naux}: {threads} threads changed the trace bits"
                );
            }
        }
    }

    /// End to end on water/cc-pVDZ: `compute_sos_mo` (lower-triangle J) against
    /// the full-GEMM oracle at every quadrature point and summed, within the
    /// bound in the section header.
    #[test]
    fn sos_mo_energy_matches_the_full_gemm_oracle_within_the_summation_bound() {
        let (mol, obs, dfbs, rhf) = setup_sos("cc-pvdz");
        let op = Operator::coulomb();
        let mut laplace = LaplaceMp2::new(7);
        let e_new = laplace
            .compute_sos_mo(&mol, &obs, &dfbs, op, &rhf, 0)
            .unwrap();

        // The same dressed amplitudes compute_sos_mo builds.
        let nbas = obs.nbasis();
        let nocc = mol.nelec() as usize / 2;
        let nvir = nbas - nocc;
        let naux = dfbs.nbasis();
        let eps = rhf.eps_r();
        let c = rhf.mos_r();
        let c_occ = c.slice(ndarray::s![.., ..nocc]).to_owned();
        let c_vir = c.slice(ndarray::s![.., nocc..]).to_owned();
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let v_inv_sqrt = crate::rimp2::cholesky_inverse_sqrt(&v2c).unwrap();
        let eri3_mo = crate::rimp2::eri3_mo_ov_blocked(
            op,
            &obs,
            &dfbs,
            &c_occ,
            &c_vir,
            crate::rimp2::eri3_budget_bytes(None),
        )
        .unwrap();
        let eri3_mo_flat = eri3_mo.into_shape_with_order((naux, nocc * nvir)).unwrap();
        let b_flat = dress_with_metric(&v_inv_sqrt, &eri3_mo_flat.view());
        let occ_scale: Vec<f64> = (0..nocc).map(|i| eps[i]).collect();
        let vir_scale: Vec<f64> = (0..nvir).map(|a| eps[nocc + a]).collect();

        let mut e_oracle = 0.0;
        let mut bar = 0.0;
        let mut abs_terms = 0.0;
        for (&t, &w) in laplace.points.iter().zip(laplace.weights.iter()) {
            let b_t = weighted_b_mo(&b_flat, &occ_scale, &vir_scale, nocc, nvir, t);
            let s_old = sos_j_square_trace_full_gemm(&b_t);
            let s_new = sos_j_square_trace(&b_t);
            let bound = sos_j_trace_bound(&b_t);
            assert!(
                (s_old - s_new).abs() <= bound,
                "t={t}: per-point trace differs by {:.3e}, bound {bound:.3e}",
                (s_old - s_new).abs()
            );
            e_oracle += -w * s_old;
            bar += w.abs() * bound;
            abs_terms += (w * s_old).abs();
        }
        bar += 2.0 * gamma(laplace.points.len()) * abs_terms;
        eprintln!(
            "water/cc-pVDZ SOS E_OS: new {e_new:.17e} oracle {e_oracle:.17e} \
             |diff|={:.3e} bar={bar:.3e}",
            (e_new - e_oracle).abs()
        );
        assert!(
            (e_new - e_oracle).abs() <= bar,
            "compute_sos_mo {e_new:.17e} vs full-GEMM oracle {e_oracle:.17e}: \
             |diff| {:.3e} above the summation-order bar {bar:.3e}",
            (e_new - e_oracle).abs()
        );
    }

    /// End to end on water/cc-pVDZ: `compute_mo` (lower-triangle Coulomb term)
    /// against the same energy with the full-GEMM Coulomb term, at every
    /// quadrature point and summed, within the summation-order bound in the
    /// section header (the exchange term is the identical call in both arms).
    /// The Coulomb term enters as `-2 w S`, so the bar is doubled.
    ///
    /// FAILS if the Coulomb trace is not doubled below the diagonal, the
    /// ragged tile is dropped, or the factor 2 on the Coulomb term is lost.
    #[test]
    fn mo_energy_matches_the_full_gemm_coulomb_oracle_within_the_summation_bound() {
        let (mol, obs, dfbs, rhf) = setup_sos("cc-pvdz");
        let op = Operator::coulomb();
        let mut laplace = LaplaceMp2::new(7);
        let e_new = laplace.compute_mo(&mol, &obs, &dfbs, op, &rhf, 0).unwrap();

        let nbas = obs.nbasis();
        let nocc = mol.nelec() as usize / 2;
        let nvir = nbas - nocc;
        let naux = dfbs.nbasis();
        let eps = rhf.eps_r();
        let c = rhf.mos_r();
        let c_occ = c.slice(ndarray::s![.., ..nocc]).to_owned();
        let c_vir = c.slice(ndarray::s![.., nocc..]).to_owned();
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let v_inv_sqrt = crate::rimp2::cholesky_inverse_sqrt(&v2c).unwrap();
        let eri3_mo = crate::rimp2::eri3_mo_ov_blocked(
            op,
            &obs,
            &dfbs,
            &c_occ,
            &c_vir,
            crate::rimp2::eri3_budget_bytes(None),
        )
        .unwrap();
        let eri3_mo_flat = eri3_mo.into_shape_with_order((naux, nocc * nvir)).unwrap();
        let b_flat = dress_with_metric(&v_inv_sqrt, &eri3_mo_flat.view());
        let occ_scale: Vec<f64> = (0..nocc).map(|i| eps[i]).collect();
        let vir_scale: Vec<f64> = (0..nvir).map(|a| eps[nocc + a]).collect();
        let k_budget = per_task_budget_bytes(None);

        let mut e_oracle = 0.0;
        let mut bar = 0.0;
        let mut abs_terms = 0.0;
        for (&t, &w) in laplace.points.iter().zip(laplace.weights.iter()) {
            let b_t = weighted_b_mo(&b_flat, &occ_scale, &vir_scale, nocc, nvir, t);
            let s_old = sos_j_square_trace_full_gemm(&b_t);
            let e_exch = laplace_exchange_energy(&b_t, naux, nocc, nvir, k_budget);
            e_oracle += -w * (2.0 * s_old - e_exch);
            bar += 2.0 * w.abs() * sos_j_trace_bound(&b_t);
            abs_terms += (w * (2.0 * s_old - e_exch)).abs();
        }
        bar += 2.0 * gamma(laplace.points.len()) * abs_terms;
        eprintln!(
            "water/cc-pVDZ Laplace-MP2 E: new {e_new:.17e} oracle {e_oracle:.17e} \
             |diff|={:.3e} bar={bar:.3e}",
            (e_new - e_oracle).abs()
        );
        assert!(
            (e_new - e_oracle).abs() <= bar,
            "compute_mo {e_new:.17e} vs full-GEMM Coulomb oracle {e_oracle:.17e}: \
             |diff| {:.3e} above the summation-order bar {bar:.3e}",
            (e_new - e_oracle).abs()
        );
    }
}
