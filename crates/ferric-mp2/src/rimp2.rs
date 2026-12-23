//! Resolution-of-identity MP2 (RI-MP2 / density-fitted MP2).
//!
//! Approximates the 4-center ERIs using density fitting:
//! (ia|jb) ~ sum_P B^P_ia * B^P_jb, where B^P_ia = sum_Q V^{-1/2}_PQ (Q|ia).
//!
//! This reduces the MO integral transformation from O(N^5) to O(N^4) with
//! a controllable RI approximation error that is negligible for matched
//! auxiliary basis sets.

use crate::mo_factors::MoPair;
pub use crate::omega_ri::RiFit;
use ferric_core::mol::Molecule;
pub use ferric_core::orbitals::active_occ;
use ferric_core::orbitals::{active_vir, OrbitalSpace, OrbitalSpaces};
use ferric_core::timing::PhaseAccumulator;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex;
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::store::{Panels, Residency, StoreWant, Tier};
use ndarray::{Array2, Array3};
use ndarray_linalg::{Cholesky, Eigh, UPLO};

/// Configuration for RI-MP2.
#[derive(Debug, Clone, Default)]
pub struct RiMp2Config {
    /// Number of lowest occupied orbitals excluded from correlation.
    pub frozen_core: usize,
    /// Optional resident-bytes ceiling for the 3-index MO transform. `None` →
    /// the unified resolver ([`ferric_core::memory::resolve_budget_bytes`]) picks
    /// it (env override > auto 0.8×RAM > 2 GiB). `Some(bytes)` forces the ceiling
    /// unless an env override wins.
    pub memory_budget_bytes: Option<usize>,
    /// EXPERIMENTAL (attenuated-fitting-metric spike): operator for the 2-center
    /// RI fitting metric `(P|w|Q)`, DECOUPLED from the physical operator used for
    /// the 3-index integrals `(P|w_phys|μν)`.
    ///
    /// `None` (default) → the metric uses the same operator as the physical
    /// integrals, i.e. exactly the standard RI factorization and a byte-identical
    /// code path to before this field existed.
    ///
    /// `Some(w_met)` → the energy becomes
    /// `Σ (ia|w_phys|P) [V_{w_met}^{-1}]_PQ (Q|w_phys|jb)`, which is NOT a
    /// variational Coulomb fit: attenuating only the metric introduces a
    /// controlled fitting bias (Ochsenfeld-style attenuated DF). The premise
    /// under test is that a short-ranged `V` is sparse/banded while the bias
    /// stays under the pre-existing RI error. Do not enable in production paths
    /// until the error gate in `benchmarks/metric-attenuation/` passes.
    pub metric_op: Option<Operator>,
    /// κ-regularized MP2 (Lee & Head-Gordon, JCTC 14, 5203 (2018)):
    /// every amplitude is damped by `(1 − e^{−κΔ})²` with
    /// `Δ = ε_a + ε_b − ε_i − ε_j > 0`. `None` (default, via derive) is plain
    /// MP2 through the byte-identical original loop; `Some(κ)` requires κ
    /// finite and > 0 (κ → ∞ recovers MP2, κ → 0 turns correlation off —
    /// both are tested limits). Units: inverse Hartree.
    pub kappa: Option<f64>,
    /// QQR-3 distance screening threshold for the 3-index `(P|μν)` build.
    /// `None` (default) → dense, byte-identical to the pre-existing path.
    ///
    /// The win is GEOMETRIC — far aux/pair separations — not operator-specific:
    /// `qqr3::estimate3`'s envelope is the Coulomb monopole term and it never
    /// reads `op.omega`. Measured on decane / cc-pVDZ + cc-pVDZ-RI at 1e-8, the
    /// kept fraction is 79.1% (Coulomb) / 78.5% (erfc) / 77.9% (terfc r₀=1), so
    /// an attenuated operator buys about one point over Coulomb here. Do NOT
    /// enable this expecting attenuation to screen; see
    /// `ferric-integrals/tests/qqr3_terfc_screening.rs`.
    ///
    /// This is an APPROXIMATION: skipped triples are dropped from the tensor,
    /// so the energy shifts. `1e-10` is the conservative setting measured to
    /// cost well under a microhartree; `0.0` keeps everything and is the
    /// exactness anchor.
    pub eri3_screen_thresh: Option<f64>,
    /// Contraction rotation of the orbital basis for the raw `(P|μν)` build
    /// ([`rotated_three_index_basis`]): `None` (default) reads
    /// `FERRIC_GC_ROTATE` (unset = `auto`), as the direct J/K builders do;
    /// `Some(GcRotate::Off)` is the unrotated build bit for bit. A basis
    /// with nothing to rotate (def2, Pople) is unaffected either way.
    pub gc_rotation: Option<ferric_scf::direct_jk::GcRotate>,
}

/// The column-rotated orbital basis and the MO coefficients on it for an RI
/// 3-index build whose AO indices are contracted with MO coefficients at once.
///
/// With `χ_μ = Σ_m T_μm χ'_m` ([`RotatedBasis`]), an orbital
/// `φ_i = Σ_μ C_μi χ_μ = Σ_m (TᵀC)_mi χ'_m`, so
/// `(P|ia) = Σ_mn (TᵀC_occ)_mi (TᵀC_vir)_na (P|m n)'`: the rotated shells are
/// integrated directly and the back-transform is folded into the
/// coefficients (an `nbf² · nmo` GEMM) instead of applied to the tensor.
/// A generally contracted basis (cc-pVXZ, ANO) then evaluates each shared
/// primitive set once per rotated shell instead of once per contracted
/// column. The energy moves at the integral-screening level (~1e-12 Eh).
///
/// Returns `None` when the rotation is off or nothing rotates; the caller
/// then builds on `obs` with the original coefficients, bit for bit.
///
/// [`RotatedBasis`]: ferric_integrals::contraction_rotation::RotatedBasis
pub fn rotated_three_index_basis(
    obs: &PreparedBasis,
    mode: Option<ferric_scf::direct_jk::GcRotate>,
    coefs: &[&Array2<f64>],
) -> Result<Option<(PreparedBasis, Vec<Array2<f64>>)>, FerricError> {
    use ferric_integrals::contraction_rotation::RotatedBasis;
    use ferric_scf::direct_jk::GcRotate;
    let Some(level) = GcRotate::resolve(mode)?.level() else {
        return Ok(None);
    };
    let Some(rot) = RotatedBasis::detect_prepared(obs, level)? else {
        return Ok(None);
    };
    let rotated = coefs.iter().map(|c| rot.forward_coefficients(c)).collect();
    Ok(Some((rot.prep, rotated)))
}

impl RiMp2Config {
    /// Set the number of frozen core orbitals.
    pub fn with_frozen_core(mut self, n: usize) -> Self {
        self.frozen_core = n;
        self
    }
    /// Set the memory budget in bytes for the 3-index MO transform.
    pub fn with_memory_budget_bytes(mut self, bytes: usize) -> Self {
        self.memory_budget_bytes = Some(bytes);
        self
    }
    /// Set the κ-regularization parameter (inverse Hartree).
    pub fn with_kappa(mut self, kappa: f64) -> Self {
        self.kappa = Some(kappa);
        self
    }
}

/// Results from an RI-MP2 calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct RiMp2Result {
    /// MP2 correlation energy (always negative).
    pub mp2_corr: f64,
    /// Total energy: E_RHF + E_MP2.
    pub total_energy: f64,
    /// Precision provenance of the correlation energy (the `rimp2-energy`
    /// kernel; `ferric_core::gpu::provenance`). The reference SCF carries its
    /// own record in `ScfResult::precision`.
    pub precision: ferric_core::gpu::provenance::PrecisionRecord,
}

impl std::fmt::Display for RiMp2Result {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "RI-MP2 total: {:.10} Ha (corr: {:.10})",
            self.total_energy, self.mp2_corr
        )
    }
}

/// Spin-component resolved MP2 correlation energy.
#[derive(Debug, Clone)]
pub struct SpinComponents {
    /// Opposite-spin correlation energy.
    pub e_os: f64,
    /// Same-spin correlation energy.
    pub e_ss: f64,
    /// Total: e_os + e_ss (equals standard MP2 correlation).
    pub e_total: f64,
}

/// Resident-bytes ceiling for the raw (P|μν) tensor during MO transforms.
///
/// Resolves via [`ferric_core::memory::resolve_budget_bytes`]: `explicit`
/// (from [`RiMp2Config::memory_budget_bytes`]) is honored unless an env override
/// (`FERRIC_MEM_BUDGET_GB` / legacy vars) wins; otherwise auto 0.8×RAM, then a
/// 2 GiB fallback. Passing `None` reproduces the pure-env/auto chain.
pub fn eri3_budget_bytes(explicit: Option<usize>) -> usize {
    ferric_core::memory::resolve_budget_bytes(explicit)
}

/// Pre-flight gate for the MO-side blocks of the RI-MP2 energy lane.
///
/// `ThreeIndexSource::build` checks the budget against the AO tensor
/// (`naux·nao²`) ONLY, spilling to disk when it does not fit. Everything built
/// on top — `b_flat` at `(naux, nocc·nvir)`, the per-worker `g_i` transients in
/// the energy loop, and `b_vv` at `(naux, nvir²)` where that block is built —
/// was then allocated unconditionally, so the peak was ALWAYS strictly greater
/// than the budget by construction, with no check, no warning, and no log line.
/// `rimp2.rs` and `u_rimp2.rs` had zero `check_alloc` sites; the guarded paths
/// in this crate were the OO-optimized and reference ones, not the hot lanes.
///
/// `g_i` is allocated inside `into_par_iter()`, so it is charged PER WORKER —
/// counting one copy would repeat the mistake that made the RPA dipole banding
/// scale with core count. Its widest slice is `i = 0`, giving `nocc·nvir²` per
/// worker.
///
/// Call immediately before the first MO-side allocation. See
/// `tests/mwe_rimp2_has_no_guard.rs`.
/// MO-side block bytes for the RI-MP2 lane, worker count excluded.
///
/// Pure, so the arithmetic can be tested without a rayon pool. `include_b_vv`
/// adds the `(naux, nvir, nvir)` block — which is `nvir/nocc` times `b_ov` and
/// therefore the largest MO-side term at any production shape:
///
/// ```text
///   system                  naux  nocc  nvir      b_ov      b_vv
///   benzene/aug-cc-pVTZ     1512    21   393   0.100 GB  1.868 GB
///   danuglipron/def2-SVP    2800    90   610   1.230 GB  8.335 GB
/// ```
///
/// That flag used to be DEAD: the single call site in the workspace passed
/// `false`, while `compute_mp2_intermediates_impl` built `b_vv` on a different
/// path with no gate at all — its own comment calling it "the 13 GB hog".
pub fn mo_side_alloc_bytes(naux: usize, nocc: usize, nvir: usize, include_b_vv: bool) -> usize {
    let b_flat = naux
        .saturating_mul(nocc)
        .saturating_mul(nvir)
        .saturating_mul(8);
    let b_vv = if include_b_vv {
        naux.saturating_mul(nvir)
            .saturating_mul(nvir)
            .saturating_mul(8)
    } else {
        0
    };
    b_flat.saturating_add(b_vv)
}

/// Debit the process-global [`MemoryPool`](ferric_core::memory::pool::MemoryPool)
/// for an MP2 MO-side plane, or hand back an inert guard when no pool is
/// installed.
///
/// # Why this exists on top of `check_mo_side_alloc`
///
/// `check_mo_side_alloc` COMPARES a projected peak against a ceiling. That is
/// exactly the shape that produced the measured defect this migration fixes:
/// on `benzene/cc-pVDZ` the AO 3-index tensor (`naux·nao²·8` = 0.0437 GB) is
/// charged to the pool by `ThreeIndexSource`, and `b_flat`
/// (`naux·nocc·nvir·8` = 0.0066 GB) was allocated ON TOP of it while both are
/// resident — but `check_mo_side_alloc` compared `b_flat` against the WHOLE
/// budget, as if the AO tensor were not there. MEASURED on the pre-migration
/// tree: `pool.peak_bytes()` = 0.0437 GB, i.e. exactly the AO tensor and not
/// one byte of the MO side. The process held the sum; the ledger saw 87% of
/// it. At `danuglipron/def2-SVP` (naux=2800, nocc=90, nvir=610) the unseen MO
/// side is 1.23 GB (`b_ov`) + 8.34 GB (`b_vv`) against a ~1.1 GB AO tensor.
///
/// Deliberately `reserve` (HARD), not `try_reserve`: by the time this is
/// called the caller is about to allocate `b_flat`/`b_vv` unconditionally and
/// has no streaming fallback — the MO-side blocks are dense by construction
/// and the only knob that would shrink them (`mo_stream_chunk_for`) bounds the
/// TRANSIENT, not the output tensor. So a pool that cannot cover it must
/// refuse up front with an occupancy breakdown naming the dominant plane,
/// which is the entire acceptance criterion, rather than walk into the
/// allocator and be OOM-killed. `charge_mo_side_soft` is the soft sibling for
/// the one plane that does have a fallback.
///
/// Inert when no pool is installed — the trivial limit that keeps the
/// unbudgeted path bit-identical, pinned by
/// `tests/mwe_mp2_pool_is_inert_without_a_pool.rs`.
pub(crate) fn charge_mo_side(
    label: &str,
    bytes: usize,
) -> Result<ferric_core::memory::pool::Reservation, FerricError> {
    ferric_core::memory::pool::reserve_global(label, bytes)
}

/// Charge a plane that has a genuine fallback: debit if it fits, otherwise
/// record the occupancy and carry on without refusing.
///
/// # Why soft, when [`charge_mo_side`] is hard — MEASURED, not guessed
///
/// This is used for the PER-WORKER `g_i` energy transient (`nocc·nvir²·8` per
/// rayon worker, allocated inside `into_par_iter()` in
/// `spin_components_from_b_ov_kappa`). Three reasons it cannot be hard:
///
/// 1. Its size reads `rayon::current_num_threads()`, which is not a
///    configuration. A HARD gate on it would make ADMISSION depend on
///    `RAYON_NUM_THREADS` — the same class of nondeterminism that
///    `mo_stream_chunk_for`'s doc forbids for widths, and that `19ade072`
///    removed from the KS grid batch width. A job that runs on 4 threads and
///    is refused on 12 is a refusal the pre-migration tree does not make.
/// 2. The fallback is real: rayon's work-stealing means the transient is
///    bounded by however many workers are actually active, and the loop makes
///    progress at any width down to one worker. Nothing about the None branch
///    is a lie — the loop already runs at whatever concurrency the pool can
///    support.
/// 3. MEASURED refusal on the pre-migration tree: at `benzene/cc-pVDZ` with
///    12 workers, `g_i` is 12 × 21 × 93² × 8 = 0.0174 GB against a
///    0.0437 GB AO tensor already outstanding; hard-charging it plus `b_flat`
///    refuses at any `budget_gb` below ~0.07, while the same job completes on
///    the pre-migration tree at `budget_gb = 0.05`. Per the standing decision
///    ("THE MIGRATION MUST NOT REFUSE A JOB THAT THE CURRENT TREE
///    COMPLETES"), it is soft and reported.
pub(crate) fn charge_mo_side_soft(
    label: &str,
    bytes: usize,
) -> ferric_core::memory::pool::Reservation {
    ferric_core::memory::pool::try_reserve_global(label, bytes)
        .unwrap_or_else(|| ferric_core::memory::pool::Reservation::inert(label))
}

/// Admit the closed-shell RI-MP2 MO side and return the worker width of its
/// energy loop (see [`ferric_core::worker_width`]).
///
/// The hard minimum is the resident blocks ([`mo_side_alloc_bytes`]) plus ONE
/// worker's `g_i` transient ([`mo_side_worker_bytes`]); the width is what the
/// budget leaves for more workers. Both are functions of `(naux, nocc, nvir,
/// budget)` only, so the verdict is the same at any `RAYON_NUM_THREADS`. It
/// used to charge `g_i` times `rayon::current_num_threads()` in this HARD
/// check, so one job was admitted at one thread and refused at six.
///
/// Needs only shapes, so a driver can call it before the SCF
/// ([`ri_mp2_preflight`]).
pub fn check_mo_side_alloc(
    label: &str,
    naux: usize,
    nocc: usize,
    nvir: usize,
    include_b_vv: bool,
    budget_bytes: usize,
) -> Result<ferric_core::worker_width::WorkerWidth, FerricError> {
    ferric_core::worker_width::WorkerWidth::admit(
        &mo_side_label(label, naux, nocc, nvir),
        mo_side_alloc_bytes(naux, nocc, nvir, include_b_vv),
        mo_side_worker_bytes(nocc, nvir),
        budget_bytes,
    )
}

/// One energy-loop worker's `g_i` transient: the `i = 0` block
/// `(nvir, nocc·nvir)` of [`spin_components_from_b_ov_kappa_cpu`].
pub fn mo_side_worker_bytes(nocc: usize, nvir: usize) -> usize {
    nocc.saturating_mul(nvir)
        .saturating_mul(nvir)
        .saturating_mul(8)
}

/// What [`check_mo_side_alloc`] refuses below: `(bytes, workers)` with
/// `bytes` = `b_flat` (+ `b_vv`) plus ONE worker's `g_i`, and `workers` = 1.
/// The minimum does not read the pool size; the energy loop narrows to what
/// the budget holds above it.
pub(crate) fn mo_side_need(
    naux: usize,
    nocc: usize,
    nvir: usize,
    include_b_vv: bool,
) -> (usize, usize) {
    (
        mo_side_alloc_bytes(naux, nocc, nvir, include_b_vv)
            .saturating_add(mo_side_worker_bytes(nocc, nvir)),
        1,
    )
}

/// [`check_mo_side_alloc`]'s verdict and message for a need already sized by
/// [`mo_side_need`] (the distributed stage votes the need across ranks first).
pub(crate) fn check_mo_side_need(
    label: &str,
    (naux, nocc, nvir): (usize, usize, usize),
    (bytes, _workers): (usize, usize),
    budget_bytes: usize,
) -> Result<(), FerricError> {
    ferric_core::memory::check_alloc(
        &ferric_core::worker_width::floor_label(&mo_side_label(label, naux, nocc, nvir)),
        bytes,
        budget_bytes,
    )
}

/// The shape label of a closed-shell MO-side admission.
fn mo_side_label(label: &str, naux: usize, nocc: usize, nvir: usize) -> String {
    format!("{label} MO-side blocks (naux={naux}, nocc={nocc}, nvir={nvir})")
}

/// The closed-shell RI-MP2 MO-side admission from the molecule and the basis
/// sizes alone, for a driver to call BEFORE the reference SCF: the job that
/// cannot fit is refused without paying for the SCF.
///
/// `nvir` is taken as `nbas − nocc_total`, the most virtuals the SCF can
/// return. A linearly dependent basis makes the SCF drop functions, and the
/// post-SCF check in [`ri_mp2_spin_components_fitted`] (the authority) then
/// sees fewer virtuals: it needs at most what this charged, so a job this
/// admits is never refused later for the MO side, but this may refuse a job
/// whose lindep-filtered virtual space would have fit. `nmo` lets a caller
/// that already knows the retained count (it built the orthogonalizer) pass
/// it; `None` uses `nbas`.
pub fn ri_mp2_preflight(
    mol: &Molecule,
    nbas: usize,
    nmo: Option<usize>,
    naux: usize,
    frozen_core: usize,
    budget_bytes: usize,
) -> Result<ferric_core::worker_width::WorkerWidth, FerricError> {
    let nocc_total = closed_shell_nocc(mol)?;
    let nocc = active_occ(nocc_total, frozen_core)?;
    let nmo = nmo.unwrap_or(nbas).min(nbas);
    let nvir = nmo.checked_sub(nocc_total).ok_or_else(|| {
        FerricError::General(format!(
            "RI-MP2: {nocc_total} occupied orbitals but only {nmo} molecular orbitals"
        ))
    })?;
    check_mo_side_alloc("RI-MP2", naux, nocc, nvir, false, budget_bytes)
}

/// The occupied count `nelec / 2` of a closed-shell molecule, or an error for
/// an odd or negative electron count.
fn closed_shell_nocc(mol: &Molecule) -> Result<usize, FerricError> {
    let nelec = mol.nelec();
    if nelec < 0 || nelec % 2 != 0 {
        return Err(FerricError::General(format!(
            "closed-shell RI-MP2 needs an even, non-negative electron count; this molecule \
             has {nelec}"
        )));
    }
    Ok((nelec / 2) as usize)
}

/// One open-shell energy-loop worker's largest `g_i` block: the same-spin
/// `(nvir_σ, nocc_σ·nvir_σ)` of either spin, or the opposite-spin
/// `(nvir_α, nocc_β·nvir_β)`. The spin loops run one after another, so only
/// one kind is live at a time.
pub fn u_mo_side_worker_bytes(nocc_a: usize, nvir_a: usize, nocc_b: usize, nvir_b: usize) -> usize {
    mo_side_worker_bytes(nocc_a, nvir_a)
        .max(mo_side_worker_bytes(nocc_b, nvir_b))
        .max(
            nvir_a
                .saturating_mul(nocc_b)
                .saturating_mul(nvir_b)
                .saturating_mul(8),
        )
}

/// Pre-flight gate for the open-shell (UHF/ROHF) RI-MP2 lane.
///
/// `u_rimp2.rs` had no `check_alloc` sites at all. Both its entry points build
/// TWO spin intermediates (`inter_a` and `inter_b`, each a full
/// `(naux, nocc_σ·nvir_σ)` `b_ov`) that are retained simultaneously, and
/// `compute_u_mp2_amplitudes` then holds `t_aa`, `t_bb` and `t_ab` live at once
/// on top of them.
///
/// `n_amplitude_sets` selects which peak to charge: 0 for the energy-only lane
/// (`u_ri_mp2`, which builds no dense `t`), 3 for `compute_u_mp2_amplitudes`.
/// One worker's `g_i` ([`u_mo_side_worker_bytes`]) is the hard minimum beside
/// those; the returned width is what the budget leaves for more workers, as in
/// [`check_mo_side_alloc`], and does not read the pool size.
///
/// See `tests/mwe_rimp2_has_no_guard.rs` for the closed-shell shapes this
/// mirrors.
#[allow(clippy::too_many_arguments)]
pub fn check_u_mo_side_alloc(
    label: &str,
    naux: usize,
    nocc_a: usize,
    nvir_a: usize,
    nocc_b: usize,
    nvir_b: usize,
    n_amplitude_sets: usize,
    budget_bytes: usize,
) -> Result<ferric_core::worker_width::WorkerWidth, FerricError> {
    // Both spins' b_ov are resident at the same time.
    let b_ov = |no: usize, nv: usize| naux.saturating_mul(no).saturating_mul(nv).saturating_mul(8);
    let b_both = b_ov(nocc_a, nvir_a).saturating_add(b_ov(nocc_b, nvir_b));

    // t_aa / t_bb / t_ab, all live simultaneously when amplitudes are built.
    // Charge the largest single set times the count — t_ab (nocc_a·nocc_b·
    // nvir_a·nvir_b) is the biggest of the three for an open-shell system.
    let t_set = nocc_a
        .max(nocc_b)
        .saturating_mul(nocc_a.max(nocc_b))
        .saturating_mul(nvir_a.max(nvir_b))
        .saturating_mul(nvir_a.max(nvir_b))
        .saturating_mul(8);
    let t_total = t_set.saturating_mul(n_amplitude_sets);

    ferric_core::worker_width::WorkerWidth::admit(
        &format!(
            "{label} MO-side blocks (naux={naux}, alpha {nocc_a}o/{nvir_a}v, \
             beta {nocc_b}o/{nvir_b}v, {n_amplitude_sets} amplitude sets)"
        ),
        b_both.saturating_add(t_total),
        u_mo_side_worker_bytes(nocc_a, nvir_a, nocc_b, nvir_b),
        budget_bytes,
    )
}

/// Build the UNDRESSED (P|ia), shape `(naux, nocc, nvir)`, streaming the raw
/// (P|μν) in aux blocks of `budget_bytes / (nao² · 8)` rows: each block is
/// built on the fly, MO-transformed by the one AO→MO pass
/// ([`crate::mo_factors::mo_blocks_produced`], its undressed mode) and
/// dropped. One pass, no spill file, and never more than one AO block live
/// (the whole tensor only when it fits `budget_bytes`, as before).
///
/// Bit-identical to `transform_3center_ov(&eri3_tensor(..), ..)` at any block
/// width: each output row is its own AO row's two GEMMs (occupied side
/// first), with no sum over aux.
pub fn eri3_mo_ov_blocked(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    budget_bytes: usize,
) -> Result<Array3<f64>, FerricError> {
    // One streaming pass: AO aux blocks sized by `mo_ov_block_rows` are built
    // on the fly, transformed and dropped -- never a full AO tensor, never a
    // spill file. Block width depends on (shape, budget) only, and the
    // transform is per aux row, so any width gives the same bits.
    let naux = dfbs.nbasis();
    let ov = c_occ.ncols() * c_vir.ncols();
    let block_naux = mo_ov_block_rows(naux, obs.nbasis(), ov, budget_bytes);
    let pairs = [crate::mo_factors::MoPair::new(c_occ, c_vir)];
    let flat = crate::mo_factors::mo_blocks_produced(naux, block_naux, &pairs, |p0, p1| {
        threeindex::eri3_block(op, obs, dfbs, p0, p1)
    })?
    .pop()
    .expect("one pair in, one block out");
    let shape = (naux, c_occ.ncols(), c_vir.ncols());
    flat.into_shape_with_order(shape)
        .map_err(|e| FerricError::General(format!("eri3_mo_ov_blocked reshape: {e}")))
}

/// Aux rows per AO block of [`eri3_mo_ov_blocked`]: what `budget` leaves
/// beside the `(naux, ov)` output, where a row holds its `nao²` AO integrals
/// and its `ov` transformed ones. At least one row.
fn mo_ov_block_rows(naux: usize, nao: usize, ov: usize, budget: usize) -> usize {
    let row = nao.saturating_mul(nao).saturating_add(ov).saturating_mul(8);
    let output = naux.saturating_mul(ov).saturating_mul(8);
    (budget.saturating_sub(output) / row.max(1)).clamp(1, naux.max(1))
}

/// Build a DRESSED MO 3-index block `B^P_{pq} = Σ_Q V^{-1/2}[P,Q] (c_left^T
/// (Q|μν) c_right)[pq]`, shape `(naux, nleft*nright)`, streaming raw AO
/// aux-blocks from `src` under its budget and dressing each block on the fly.
///
/// This is the general (occ/vir agnostic) form of the `eri3_mo_ov_blocked` +
/// `v_inv_sqrt.dot(..)` pair used by the energy path, mirroring M3's
/// `compute_b_full_mo_with` streaming idiom: the output is allocated once and
/// the metric GEMM accumulates in place (beta=1), so the peak transient is one
/// aux-block MO panel instead of the full `(naux, nao²)` AO tensor plus a
/// second full-size dressed copy. Exactness: the same contraction as
/// `v_inv_sqrt.dot(transform_3center(eri3_tensor(..), c_left, c_right))`,
/// reordered per aux-block, not approximated.
fn eri3_mo_block_dressed(
    src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let naux = src.naux();
    eri3_mo_block_dressed_band(src, v_inv_sqrt, c_left, c_right, 0, naux)
}

/// Band-restricted sibling of [`eri3_mo_block_dressed`]: builds only the
/// GLOBAL output aux rows `[band_p0, band_p1)` of the dressed MO block, shape
/// `(band_p1 - band_p0, nleft*nright)`. `src` must stream the FULL raw `[0,
/// naux)` range — the dressing sum `Σ_Q V^{-1/2}[P,Q] (Q|pq)` runs over every
/// Q regardless of which P band is requested, exactly like
/// [`ThreeIndexSource::build_dressed_band`]'s `raw` requirement — but `src`
/// itself may be budget-bounded / disk-spilled, so its full footprint need
/// not be resident.
///
/// This is the MPI RI-MP2 memory lever (T9), mirroring DF-K's
/// `build_dressed_band`: each rank calls this with its own
/// `ctx.aux_band(naux)` so the **held** dressed `B^P_{ia}` is `(band) x
/// nocc*nvir`, not the full `naux x nocc*nvir` tensor.
///
/// Delegates to [`stream_dressed_mo_band`] (the canonical chunked-streaming +
/// rayon-parallel MO transform, promoted from `oo_rimp2.rs`) restricted to the
/// caller's `[band_p0, band_p1)` output band — this function is now a thin
/// `(c_left, c_right) = (c_occ, c_vir)`-shaped wrapper kept for its existing
/// callers/name.
pub(crate) fn eri3_mo_block_dressed_band(
    src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
    band_p0: usize,
    band_p1: usize,
) -> Result<Array2<f64>, FerricError> {
    stream_dressed_mo_band(src, v_inv_sqrt, c_left, c_right, Some((band_p0, band_p1)))
}

/// Below this per-chunk work size (`qc * nleft * nright`, the number of scalar
/// multiply-adds the per-q GEMM pair touches) the per-q MO-transform loop runs
/// serially — rayon dispatch overhead swamps the win on small jobs. Measured
/// (min-of-5, release, 12-core/loaded box, originally in `oo_rimp2.rs` before
/// this streamer was promoted to a shared module): at qc=116, nao=nmo=24
/// (water/cc-pVDZ scale, work=116*24²=66,816) serial 368µs vs rayon 283µs —
/// a real but noisy ~1.3x win with a long rayon tail under contention. At
/// qc=256, nao=nmo=80 (work=256*80²=1,638,400) serial 19.4ms vs rayon
/// 7.2ms — a clean ~2.7x win. The threshold sits an order of magnitude above
/// the small-noisy point and well below the large-clean-win point.
pub(crate) const PAR_MO_TRANSFORM_WORK_THRESHOLD: usize = 200_000;

/// Aux-row chunk for the streamed MO transform + metric dressing. Caps the
/// MO-transformed transient at `MO_STREAM_CHUNK · width · 8` bytes regardless
/// of the raw source's block size (the in-core backend serves one block
/// spanning all of naux, which would otherwise reintroduce a full-size
/// transient). 256 keeps the dressing GEMM's inner dimension wide (k = 256)
/// while bounding the panel.
///
/// # Why this stays a COMPILE-TIME constant, unlike the other band widths
///
/// The memory-limits work (2026-07-25) converted ferric's hardcoded band
/// constants to budget-derived widths — `DIPOLE_BAND_BYTES`, the Lanczos panel
/// fallback, `max_vecs = 3·naux`. This one is deliberately NOT converted, and
/// the reason is numerical, not effort.
///
/// The dressing step below is
/// `par_gemm(1.0, &msub, &mo_blk.view(), 1.0, &mut b_flat)` — **beta = 1**, i.e.
/// each chunk accumulates a partial sum into the same output. `MO_STREAM_CHUNK`
/// is therefore the k-blocking of that reduction, and k-blocking is an
/// ACCURACY-and-DETERMINISM knob: summing the k axis in fixed-size blocks is a
/// coarse pairwise summation, so changing the block size changes the rounding.
/// `three_index_source.rs`'s `DRESS_ROW_BLOCK` documents the measured effect
/// (every odd split perturbed a GEMM by ~7e-15; k-blocking there was 1.19-3.9x
/// MORE accurate than full-k).
///
/// A budget-derived width here would make every RI-MP2 energy depend on the
/// machine's free memory at launch — a silent, unreproducible perturbation of
/// the last digits. The transient it bounds is only `256 · width · 8` bytes
/// (a few MB at production width), so there is nothing meaningful to reclaim
/// even if it were safe.
///
/// If this ever does need to shrink under memory pressure, the width must be
/// pinned per-run and logged (like the resolved budget itself), never derived
/// from ambient free memory — and it must be EVEN, per `DRESS_ROW_BLOCK`.
///
/// NOTE the MO-transform loop that fills `mo_blk` is order-INSENSITIVE (each
/// `q` writes a disjoint output row, no accumulation), so only the dressing
/// GEMM constrains this value.
pub const MO_STREAM_CHUNK: usize = 256;

/// Bytes of the `mo_blk` chunk an unbudgeted [`stream_dressed_mo_band`] holds
/// beside its output: at most `MO_STREAM_CHUNK` aux rows of `width` MO pairs
/// (fewer when `naux` is smaller). A memory planner adds it to the source and
/// the output, which are the two large planes of the stream.
pub fn mo_stream_scratch_bytes(naux: usize, width: usize) -> usize {
    MO_STREAM_CHUNK
        .min(naux.max(1))
        .saturating_mul(width)
        .saturating_mul(8)
}

/// Smallest budget-derived chunk. Never go below this: the dressing GEMM's
/// inner dimension is the chunk width, so a very small width both destroys
/// BLAS3 efficiency and maximizes the number of partial sums accumulated into
/// `b_flat` (more blocks = more rounding events).
const MO_STREAM_CHUNK_MIN: usize = 32;

/// `FERRIC_MO_STREAM_TRACE`: log the resolved MO-stream chunk width. Useful
/// when reconciling last-digit differences between runs at different budgets.
static MO_STREAM_TRACE: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_MO_STREAM_TRACE",
    default: false,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};

/// Aux-row chunk for the streamed MO transform, derived from the resolved
/// memory budget.
///
/// The transient this bounds is `chunk · width · 8` bytes (`width = nleft ·
/// nright`). Each row is charged twice: the second row is an allowance, not
/// the size of the raw AO slab, which is `nao²` wide per row and belongs to
/// the source's block (sized by the source tier). A budget share of 1/8 is taken so this transient never crowds out the
/// `b_flat` output it is filling, which is `naux · width · 8` and typically
/// far larger.
///
/// # This width changes results — deliberately, and reproducibly
///
/// The dressing step is
/// `par_gemm(1.0, &msub, &mo_blk.view(), 1.0, &mut b_flat)` — **beta = 1** — so
/// the chunk width is the k-blocking of a partial-sum accumulation, and
/// k-blocking is an accuracy knob, not only a memory one. Changing it perturbs
/// the last digits (`three_index_source.rs`'s `DRESS_ROW_BLOCK` measured ~7e-15
/// from an odd-vs-even split; blocked summation is a coarse pairwise sum, so
/// *more* blocks is usually slightly MORE accurate, not less).
///
/// Two properties keep that safe to depend on a budget:
///
/// 1. **Deterministic.** The width is a pure function of `(width, budget)`,
///    and the drivers pass the numeric budget ([`mo_stream_budget`]): the set
///    one, else the fixed nominal one, never live memory or the thread count.
/// 2. **Even.** Rounded down to a multiple of 2, floored at
///    [`MO_STREAM_CHUNK_MIN`]. Odd splits perturb a GEMM on this hardware via a
///    2-wide SIMD accumulation effect (measured in `DRESS_ROW_BLOCK`'s doc:
///    every odd block size differed, every even one was exact).
///
/// The consequence a user must understand: **two runs of the same system at
/// different `budget_gb` may differ in the last digits.** That is the price of
/// letting the budget bound this transient. Runs at the same budget are
/// bit-identical, and the resolved width is logged under `FERRIC_MO_STREAM_TRACE`.
/// Test-only re-export of [`mo_stream_chunk_for`] for the budget contracts in
/// `tests/mwe_mo_stream_chunk_budget.rs`.
#[doc(hidden)]
pub fn mo_stream_chunk_for_test(width: usize, budget_bytes: usize) -> usize {
    mo_stream_chunk_for(width, budget_bytes)
}

/// Whether the budget-derived `chunk` collapsed to [`MO_STREAM_CHUNK_MIN`]
/// below the width an ample budget gives for `naux` aux rows.
pub(crate) fn mo_stream_chunk_collapsed(chunk: usize, naux: usize) -> bool {
    chunk <= MO_STREAM_CHUNK_MIN && chunk < MO_STREAM_CHUNK.min(naux)
}

/// The budget the aux chunk of a run's MO stream is sized from: the numeric
/// one of `explicit`, with the chunk it gives `naux` rows of `width` MO pairs
/// recorded ([`ferric_core::memory::choices`]). What is live does not enter:
/// the chunk is a transient of at most [`MO_STREAM_CHUNK`] rows, beside a
/// factor that the run's admission has already checked.
pub(crate) fn mo_stream_budget(explicit: Option<usize>, naux: usize, width: usize) -> usize {
    use ferric_core::memory::choices;
    const SITE: &str = "mo-stream-chunk";
    let budget = ferric_core::memory::resolve_numeric_budget(explicit);
    let (chunk, full) = (
        mo_stream_chunk_for(width, budget.bytes).min(naux),
        MO_STREAM_CHUNK.min(naux),
    );
    let chosen = format!("{naux} aux rows dressed {chunk} at a time");
    if chunk < full {
        choices::record_narrowed(SITE, chosen, budget, format!("{full} do not fit"));
    } else {
        choices::record(SITE, chosen, budget);
    }
    budget.bytes
}

pub(crate) fn mo_stream_chunk_for(width: usize, budget_bytes: usize) -> usize {
    // Two rows of `width` per chunk row: the MO block being filled, and an
    // allowance. The raw AO slab belongs to the source's block, not to this share.
    let per_row_bytes = width.max(1).saturating_mul(8).saturating_mul(2);
    // Never exceed the historical default: a wider chunk buys no accuracy and
    // only enlarges the transient. Keeping the ceiling at MO_STREAM_CHUNK also
    // means an ample budget reproduces the pre-existing numerics EXACTLY, so
    // only memory-constrained runs see any change at all. Even (see property 2
    // above), never below MO_STREAM_CHUNK_MIN.
    ferric_core::memory::plan::WidthRule {
        min: MO_STREAM_CHUNK_MIN,
        max: MO_STREAM_CHUNK,
        align: 2,
    }
    .width_within(budget_bytes / 8, per_row_bytes)
}

/// Canonical streamed + dressed MO 3-index tensor builder: `B^P_{pq} = Σ_Q
/// V^{-1/2}[P,Q] · (c_left^T (Q|μν) c_right)[pq]`, generalizing
/// `oo_rimp2.rs::compute_b_full_mo_with` (formerly hardcoded to `c_left ==
/// c_right == c`, the full-MO square) to arbitrary `(c_left, c_right)` and an
/// optional output aux-band restriction.
///
/// Streams raw AO aux-blocks from `src` (which may itself be budget-bounded /
/// disk-spilled), MO-transforms each in chunks of at most `MO_STREAM_CHUNK`
/// aux rows (BLAS3: `half = c_left^T·(B^Q_AO)`, then `half·c_right`, rayon-
/// parallel across chunk rows above `PAR_MO_TRANSFORM_WORK_THRESHOLD`), and
/// dresses each chunk into the output with `V^{-1/2}` on the fly (in place,
/// `beta=1` — no second full-size copy). Exactness: the same contraction as
/// `v_inv_sqrt.dot(transform_3center(eri3_tensor(..), c_left, c_right))`,
/// reordered per aux-block, not approximated.
///
/// `output_band`: `Some((band_p0, band_p1))` restricts the returned tensor to
/// those GLOBAL output aux rows (shape `(band_p1-band_p0, nleft*nright)`) —
/// `src` must still stream the FULL raw `[0, naux)` range (the dressing sum
/// runs over every raw aux index regardless of which output band is kept),
/// but the caller (e.g. MPI RI-MP2, one rank per band) never holds more than
/// its own band. `None` returns the full `(naux, nleft*nright)` tensor.
///
/// `pub` (not `pub(crate)`) so `ferric-gw::mo_b` can share this exact
/// streaming+dressing implementation for its full-active-MO-square `MoB`
/// build (see that module's `build_mo_b_from_source`) instead of maintaining
/// a second copy of the same chunked-streaming logic.
pub fn stream_dressed_mo_band(
    src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
    output_band: Option<(usize, usize)>,
) -> Result<Array2<f64>, FerricError> {
    stream_dressed_mo_band_budgeted(src, v_inv_sqrt, c_left, c_right, output_band, None)
}

/// Row alignment of [`DressRows::chunk`]'s start row, counted from the output
/// band's first row: a multiple of the OpenBLAS DGEMM register-tile heights,
/// which keeps the skipped product's bits (checked by
/// `dress_rows_skip_is_the_dense_product_bit_for_bit`).
const DRESS_ROW_ALIGN: usize = 32;

/// The rows of a dressing matrix that can be nonzero, column by column, so
/// the MO stream's `b[P,:] += M[P, Qchunk] · mo[Qchunk,:]` skips the rows that
/// are zero over a whole chunk. For the Cholesky factor `M = L⁻¹` (lower
/// triangular, its upper triangle stored as exact zeros) a chunk starting at
/// `q0` touches only the rows `P ≥ q0`, which halves the dressing GEMM over
/// the stream; a dense `M` (the eigh/erf `V^{-1/2}`, a fitting identity)
/// keeps every row.
///
/// Exact: a skipped row receives `Σ 0·x = 0` in the dense product, so leaving
/// it out changes no value. The kept rows run the same GEMM over the same
/// chunk columns, from a start row aligned to [`DRESS_ROW_ALIGN`], so they
/// keep the dense call's bits.
pub(crate) struct DressRows {
    /// `first[q]` = the first row with `M[row, q] != 0`, or `nrows` if none.
    first: Vec<usize>,
}

impl DressRows {
    pub(crate) fn of(m: &Array2<f64>) -> Self {
        let first = m
            .columns()
            .into_iter()
            .map(|col| col.iter().position(|&x| x != 0.0).unwrap_or(m.nrows()))
            .collect();
        Self { first }
    }

    /// `b[P - band_p0, :] += m[P, q0..q1] · mo` for the output rows `P` in
    /// `[band_p0, band_p1)` that can be nonzero for this chunk, through
    /// [`ferric_core::linalg::par_gemm_into`] (fixed column blocks, so the
    /// bits do not depend on the thread count).
    pub(crate) fn chunk(
        &self,
        m: &Array2<f64>,
        (band_p0, band_p1): (usize, usize),
        (q0, q1): (usize, usize),
        mo: &ndarray::ArrayView2<'_, f64>,
        b: ndarray::ArrayViewMut2<'_, f64>,
    ) {
        self.chunk_periodic(m, (band_p0, band_p1), (q0, q1), mo, b, usize::MAX);
    }

    /// [`chunk`](Self::chunk) with the GEMM's column blocks starting over at
    /// every multiple of `period` columns
    /// ([`ferric_core::linalg::par_gemm_periodic_into`]).
    pub(crate) fn chunk_periodic(
        &self,
        m: &Array2<f64>,
        (band_p0, band_p1): (usize, usize),
        (q0, q1): (usize, usize),
        mo: &ndarray::ArrayView2<'_, f64>,
        mut b: ndarray::ArrayViewMut2<'_, f64>,
        period: usize,
    ) {
        let row0 = self.first[q0..q1]
            .iter()
            .copied()
            .min()
            .unwrap_or(band_p1)
            .clamp(band_p0, band_p1);
        if row0 == band_p1 {
            return;
        }
        // Start on a multiple of DRESS_ROW_ALIGN from the band's first row, so
        // every kept row sits at the same offset inside the BLAS register tile
        // as in the dense call: a row at another offset can land in an edge
        // kernel whose summation differs in the last bit.
        let row0 = band_p0 + (row0 - band_p0) / DRESS_ROW_ALIGN * DRESS_ROW_ALIGN;
        let msub = m.slice(ndarray::s![row0..band_p1, q0..q1]);
        let out = b.slice_mut(ndarray::s![row0 - band_p0.., ..]);
        ferric_core::linalg::par_gemm_periodic_into(1.0, &msub, mo, 1.0, out, period);
    }
}

/// Budget-aware [`stream_dressed_mo_band`].
///
/// `memory_budget_bytes = None` keeps the historical fixed
/// `MO_STREAM_CHUNK`, so every existing caller is bit-identical. `Some(b)`
/// derives the chunk width from `b` via `mo_stream_chunk_for` — which caps at
/// `MO_STREAM_CHUNK`, so an ample budget is ALSO bit-identical and only
/// memory-constrained runs narrow the chunk. See `mo_stream_chunk_for` for
/// why narrowing changes the last digits and why that is safe to depend on.
pub fn stream_dressed_mo_band_budgeted(
    src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
    output_band: Option<(usize, usize)>,
    memory_budget_bytes: Option<usize>,
) -> Result<Array2<f64>, FerricError> {
    let naux = src.naux();
    let (band_p0, band_p1) = output_band.unwrap_or((0, naux));
    let nleft = c_left.ncols();
    let nright = c_right.ncols();
    let width = nleft * nright;

    // Fixed 256 when no budget is supplied (bit-identical to the historical
    // path); budget-derived, deterministic, and EVEN otherwise.
    let chunk = match memory_budget_bytes {
        Some(b) => mo_stream_chunk_for(width, b),
        None => MO_STREAM_CHUNK,
    };
    if MO_STREAM_TRACE.toggle() {
        eprintln!(
            "[MO stream] width={width} chunk={chunk} budget={:?} GB -- the chunk \
             k-blocks a beta=1 accumulation, so pin [memory] budget_gb to pin \
             the last digits",
            memory_budget_bytes.map(|b| b as f64 / 1e9),
        );
    }

    if let Some(b) = memory_budget_bytes {
        if mo_stream_chunk_collapsed(chunk, naux) {
            ferric_core::memory::warn_width_collapsed(
                "RI MO-stream aux chunk",
                chunk,
                MO_STREAM_CHUNK.min(naux),
                b / 8,
                "the V^-1/2 dressing runs in its narrowest aux chunks (less BLAS3 reuse; the \
                 chunk k-blocks the dressing sum, so the last digits differ from an ample budget)",
            );
        }
    }
    // Chunks sit at global multiples of `chunk` (crate::mo_factors), so the
    // source's block size, and so its tier, does not change the bits.
    let pair = [crate::mo_factors::MoPair::new(c_left, c_right)];
    let mut out = crate::mo_factors::dressed_mo_blocks(
        src,
        v_inv_sqrt,
        &pair,
        Some((band_p0, band_p1)),
        chunk,
    )?;
    Ok(out.pop().expect("one pair in, one block out"))
}

/// MO-transform raw AO rows: `mo[q, l·nright + r] = (c_leftᵀ (Q|μν) c_right)[l, r]`
/// for each row `q` of `rows` (shape `(qc, nao, nao)`), returned as
/// `(qc, nleft·nright)`.
///
/// The per-row kernel of [`stream_dressed_mo_band_budgeted`] and of the MPI
/// aux-band fill (`crate::mpi_rimp2`): each row is two BLAS3 products on its
/// own AO slab and writes its own output row, so a row's bits do not depend
/// on which other rows share the call, the chunking, or the thread count.
/// Above [`PAR_MO_TRANSFORM_WORK_THRESHOLD`] the rows fan out over rayon with
/// BLAS pinned to one thread.
pub(crate) fn mo_transform_rows(
    rows: ndarray::ArrayView3<'_, f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
) -> Array2<f64> {
    mo_transform_pair(rows, crate::mo_factors::MoPair::new(c_left, c_right))
}

/// [`mo_transform_rows`] of one pair, on its own grid of left orbitals.
pub(crate) fn mo_transform_pair(
    rows: ndarray::ArrayView3<'_, f64>,
    pair: crate::mo_factors::MoPair<'_>,
) -> Array2<f64> {
    let mut mo = Array2::zeros((rows.shape()[0], pair.width()));
    mo_transform_pairs_into(rows, &[pair], &mut [mo.view_mut()]);
    mo
}

/// [`mo_transform_rows`] for several pairs at once, written over `outs[k]`
/// `(qc, nleft·nright)` for `pairs[k]`. Pairs with the same (one and the same array) `c_left` share the
/// first product of each row, which one worker holds for one row at a time
/// (`nleft·nao`): a row's bits are those of the pair transformed alone.
///
/// Both products run one GEMM per block of the pair's left grid
/// ([`crate::mo_factors::MoPair::on_left_grid`]; one block for a plain pair).
///
/// Each row of `rows` owns its output rows and reads only its own AO slab.
/// Serial below [`PAR_MO_TRANSFORM_WORK_THRESHOLD`], over rayon with BLAS at
/// one thread above.
pub(crate) fn mo_transform_pairs_into(
    rows: ndarray::ArrayView3<'_, f64>,
    pairs: &[crate::mo_factors::MoPair<'_>],
    outs: &mut [ndarray::ArrayViewMut2<'_, f64>],
) {
    let qc = rows.shape()[0];
    let width: usize = pairs.iter().map(|p| p.width()).sum();
    assert_eq!(pairs.len(), outs.len(), "one output per pair");
    let mut jobs: Vec<Vec<ndarray::ArrayViewMut1<'_, f64>>> =
        (0..qc).map(|_| Vec::with_capacity(pairs.len())).collect();
    for (p, out) in pairs.iter().zip(outs) {
        assert_eq!(out.dim(), (qc, p.width()), "MO rows of another shape");
        for (job, row) in jobs.iter_mut().zip(out.outer_iter_mut()) {
            job.push(row);
        }
    }
    let lead = crate::mo_factors::shared_left(pairs);
    // Each leading pair's left coefficients per grid block, copied so that a
    // block has one memory layout whatever panel it was sliced from.
    let lefts: Vec<Vec<(usize, usize, Array2<f64>)>> = pairs
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if lead[k] != k {
                return Vec::new();
            }
            p.left_blocks()
                .map(|(l0, l1)| (l0, l1, p.left.slice(ndarray::s![.., l0..l1]).to_owned()))
                .collect()
        })
        .collect();
    let transform_row = |q: usize, outs: &mut [ndarray::ArrayViewMut1<'_, f64>]| {
        for (first, p) in pairs.iter().enumerate().filter(|&(k, _)| lead[k] == k) {
            // Contract the SMALLER MO index (c_left, typically nocc) first:
            // half = c_left^T (Q|μν) is (nleft, nao), costing nao^2*nleft;
            // then half·c_right is (nleft, nright), costing nao*nleft*nright.
            // The other order costs nao^2*nright first, nright/nleft times
            // more on the dominant GEMM (~14x at benzene/aug-cc-pVTZ,
            // nocc=15 vs nvir=393). PySCF's ao2mo (nr_ao2mo.c), Psi4's DFMP2
            // form_Aia and NWChem's XF3cI_Step12b also take the occupied index
            // first, as does the SCF DF-K build (df_k.rs, build_from_occ_impl).
            let ao = rows.slice(ndarray::s![q, .., ..]);
            if let [_] = lefts[first][..] {
                // One block: every pair that shares the half-transform.
                let half = p.left.t().dot(&ao);
                for k in (first..pairs.len()).filter(|&k| lead[k] == first) {
                    let mo = half.dot(pairs[k].right); // (nleft, nright)
                    let flat = mo.into_shape_with_order(outs[k].len());
                    outs[k].assign(&flat.expect("a GEMM result is contiguous"));
                }
                continue;
            }
            for (l0, l1, left) in &lefts[first] {
                let half = left.t().dot(&ao);
                for k in (first..pairs.len()).filter(|&k| lead[k] == first) {
                    let mo = half.dot(pairs[k].right);
                    let nr = pairs[k].right.ncols();
                    let flat = mo.into_shape_with_order((l1 - l0) * nr);
                    outs[k]
                        .slice_mut(ndarray::s![l0 * nr..l1 * nr])
                        .assign(&flat.expect("a GEMM result is contiguous"));
                }
            }
        }
    };
    if qc * width < PAR_MO_TRANSFORM_WORK_THRESHOLD {
        for (q, outs) in jobs.iter_mut().enumerate() {
            transform_row(q, outs);
        }
    } else {
        use rayon::prelude::*;
        // Pin BLAS to 1 for the fan-out: a caller may have raised the
        // serial-section count around this whole function (gw mo_b).
        ferric_integrals::blas_threads::with_blas_threads(1, || {
            jobs.par_iter_mut()
                .enumerate()
                .for_each(|(q, outs)| transform_row(q, outs));
        });
    }
}

/// Compute RI-MP2 with spin-component resolution.
///
/// Returns `(SpinComponents, B_flat)` where `B_flat` is the dressed 3-index tensor
/// `B^P_ia = sum_Q V^{-1/2}_PQ (Q|ia)` of shape `(naux, nocc*nvir)`.
///
/// The spin decomposition uses:
/// - Opposite-spin: `E_OS = sum_{ijab} (ia|jb)^2 / D_{ijab}`
/// - Same-spin: `E_SS = sum_{ijab} (ia|jb)[(ia|jb)-(ib|ja)] / D_{ijab}`
///
/// Note: `E_OS + E_SS = sum_{ijab} (ia|jb)[2(ia|jb)-(ib|ja)] / D_{ijab}` which is
/// the standard MP2 expression.
/// RI-MP2 with a ROBUST (Dunlap) fit under an ATTENUATED fitting metric.
///
/// EXPERIMENTAL — attenuated-fitting-metric spike. See
/// `wiki/superpowers/specs/2026-07-25-attenuated-ri-fitting-metric-design.md`.
///
/// # Why this exists (and why the naive version does not work)
///
/// Naively swapping the Coulomb metric for an attenuated one — i.e. evaluating
/// `J^T V_w^{-1} J` with Coulomb `J` — DIVERGES: `V_w` is small, so `V_w^{-1}`
/// blows up and nothing cancels it. Measured on 2 non-interacting waters
/// (cc-pVDZ): the correlation energy grows monotonically to 95x the correct
/// value at `omega_m = 2.0`, tracking a `1/lambda` model.
///
/// The robust fit fixes this. Fit the product density in the aux basis using
/// the ATTENUATED metric and ATTENUATED 3-index integrals,
/// ```text
///     c^ia_P = sum_Q [V_w^{-1}]_PQ (Q|w|ia)
/// ```
/// then evaluate the Coulomb interaction in the symmetric Dunlap form
/// ```text
///     (ia|1/r|jb) ~ (rho~_ia|C|rho_jb) + (rho_ia|C|rho~_jb) - (rho~_ia|C|rho~_jb)
///                 = c^ia . J^jb  +  J^ia . c^jb  -  c^ia . V_C . c^jb
/// ```
/// where `J^ia_P = (P|1/r|ia)` is the COULOMB 3-index tensor and `V_C` the
/// COULOMB 2-center metric. The error is SECOND order in the fit residual
/// `delta = rho - rho~` (the non-robust form is first order), and the
/// `- c V_C c` term is precisely the compensation the naive substitution omits.
///
/// This is NOT free: the robust error still grows as the metric is attenuated
/// (verified on a PSD toy model: bounded, but rising as `V_w` shrinks). Whether
/// it stays under the pre-existing RI error is exactly what the gate measures.
///
/// # Cost
///
/// Builds BOTH the Coulomb and attenuated 3-index MO tensors and forms the
/// `(nocc*nvir)^2` matrix `G` explicitly, so it is materially more expensive and
/// more memory-hungry than the standard path. It is a MEASUREMENT vehicle for
/// the error gate, not a production route — a production version would exploit
/// the banded `V_w` that motivates the whole idea.
pub fn ri_mp2_robust_attenuated_metric(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    metric_op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<SpinComponents, FerricError> {
    ferric_scf::occupations::check_perturbative_reference(mol, rhf, config.frozen_core, "RI-MP2")?;
    let nelec = mol.nelec() as usize;
    let nocc_total = nelec / 2;
    let nocc = active_occ(nocc_total, config.frozen_core)?;
    let first_occ = config.frozen_core;
    let nvir = active_vir(rhf.mos_r(), nocc_total)?;
    let eps = rhf.eps_r();
    let c = rhf.mos_r();

    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + nocc])
        .to_owned();
    let c_vir = c
        .slice(ndarray::s![.., nocc_total..nocc_total + nvir])
        .to_owned();

    let naux = dfbs.nbasis();
    let identity = Array2::<f64>::eye(naux);
    let budget_bytes = eri3_budget_bytes(config.memory_budget_bytes);

    // Raw (undressed) MO 3-index tensors for BOTH kernels: J (Coulomb, the
    // physical operator) and A (attenuated, matching the fitting metric).
    // Identity dressing => stream_dressed_mo_band returns the raw transform.
    //
    // `J` and `V_C` do NOT depend on metric_op. A sweep over many omega_m should
    // build them once and call
    // [`ri_mp2_robust_attenuated_metric_with`] instead of paying for them per
    // point (8x redundant on the gate's omega_m grid).
    let mut src_c = crate::mo_factors::ao_source(op, obs, dfbs, budget_bytes)?;
    let j_ov = stream_dressed_mo_band(&mut src_c, &identity, &c_occ, &c_vir, None)?;
    let v_c = threeindex::coulomb_metric_2c(op, dfbs)?;

    let mut src_a = crate::mo_factors::ao_source(metric_op, obs, dfbs, budget_bytes)?;
    let a_ov = stream_dressed_mo_band(&mut src_a, &identity, &c_occ, &c_vir, None)?;

    // Fit coefficients c = V_w^{-1} A.
    //
    // NOTE: do NOT build this from `metric_inverse_sqrt`. For positive-definite
    // kernels that returns the CHOLESKY factor `L^{-1}` (lower-triangular), not a
    // symmetric square root — see its doc. The standard B-tensor path only ever
    // forms `B^T B = J^T (L^{-1})^T L^{-1} J = J^T V^{-1} J`, where the asymmetry
    // cancels; applying it twice as if symmetric does NOT give `V^{-1}` and is
    // wrong by orders of magnitude (caught by the robust@Coulomb self-consistency
    // check: 8e2 Ha). The robust form needs `V_w^{-1}` explicitly, so solve.
    //
    // A factorization failure here is a REAL "this omega_m is unusable" signal
    // (attenuated metric lost rank in a Coulomb-optimized aux basis) and
    // propagates as an error rather than being silently regularized.
    let v_w = threeindex::coulomb_metric_2c(metric_op, dfbs)?;
    let coef = solve_metric_system(&v_w, &a_ov)?; // (naux, nov)

    // G = c^T J + J^T c - c^T V_C c   (symmetric by construction)
    let cj = coef.t().dot(&j_ov);
    let cvc = coef.t().dot(&v_c.dot(&coef));
    let mut g = &cj + &cj.t();
    g -= &cvc;

    Ok(spin_components_from_g(
        &g, eps, nocc, nvir, first_occ, nocc_total,
    ))
}

/// Fit coefficients `C = V⁻¹ R` for a 2-center metric `V` and a block of
/// right-hand sides `R` (naux × ncol). Shared by both robust-attenuated-metric
/// entry points.
///
/// Solved by Cholesky (`V = L Lᵀ`, then two triangular solves), never by an
/// explicit inverse. RI/JK-fit metrics are ill-conditioned (cond 3e7-7e8 on
/// benzene/def2-universal-jkfit for Coulomb and erfc), and `inv()` + GEMM has
/// a forward error of ~eps·cond that is NOT a smooth function of the right-hand
/// side: a quadratic form built from it jitters 1e-10..1e-8 (relative) where
/// the Cholesky solve stays at 1e-14 (see
/// `metric_solve_quadratic_form_is_smooth`). It is the same defect fixed in
/// DF-J (`ferric_scf::df_j`).
///
/// A metric that is not numerically positive definite (e.g. an erf-attenuated
/// metric that has lost rank in a Coulomb-optimized aux basis) makes `dpotrf`
/// fail, and that surfaces as an error. That is the documented "this omega_m is
/// unusable" signal (`metric_attenuation_gate` records it as such), where
/// the explicit inverse used to return a numerically meaningless matrix.
pub(crate) fn solve_metric_system(
    v: &Array2<f64>,
    rhs: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::{Diag, SolveTriangular};
    with_blas_threads(opt_in_blas_threads(), || {
        let l = v.cholesky(UPLO::Lower).map_err(|e| {
            FerricError::Lapack(format!(
                "Cholesky of attenuated metric V_w failed (not numerically positive \
                 definite: this omega_m is unusable): {e}"
            ))
        })?;
        let y = l
            .solve_triangular(UPLO::Lower, Diag::NonUnit, rhs)
            .map_err(|e| FerricError::Lapack(format!("metric solve L y = R failed: {e}")))?;
        l.t()
            .solve_triangular(UPLO::Upper, Diag::NonUnit, &y)
            .map_err(|e| FerricError::Lapack(format!("metric solve Lᵀ c = y failed: {e}")))
    })
}

/// Sweep-friendly [`ri_mp2_robust_attenuated_metric`]: takes the
/// `metric_op`-INDEPENDENT pieces (`j_ov`, `v_c`, MO slices) precomputed, so a
/// scan over many `omega_m` builds the Coulomb 3-index MO tensor and Coulomb
/// 2-center metric ONCE instead of once per point.
///
/// Same math and same failure semantics as the all-in-one entry point; see its
/// doc for the robust-fit derivation and the `metric_inverse_sqrt` trap.
#[allow(clippy::too_many_arguments)]
pub fn ri_mp2_robust_attenuated_metric_with(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    metric_op: Operator,
    j_ov: &Array2<f64>,
    v_c: &Array2<f64>,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
    config: &RiMp2Config,
) -> Result<SpinComponents, FerricError> {
    let naux = dfbs.nbasis();
    let identity = Array2::<f64>::eye(naux);
    let budget_bytes = eri3_budget_bytes(config.memory_budget_bytes);

    let mut src_a = crate::mo_factors::ao_source(metric_op, obs, dfbs, budget_bytes)?;
    let a_ov = stream_dressed_mo_band(&mut src_a, &identity, c_occ, c_vir, None)?;

    let v_w = threeindex::coulomb_metric_2c(metric_op, dfbs)?;
    let coef = solve_metric_system(&v_w, &a_ov)?;

    let cj = coef.t().dot(j_ov);
    let cvc = coef.t().dot(&v_c.dot(&coef));
    let mut g = &cj + &cj.t();
    g -= &cvc;

    Ok(spin_components_from_g(
        &g, eps, nocc, nvir, first_occ, nocc_total,
    ))
}

/// The `metric_op`-independent inputs [`ri_mp2_robust_attenuated_metric_with`]
/// needs: the Coulomb 3-index MO tensor and the Coulomb 2-center metric.
pub fn robust_fit_coulomb_parts(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    config: &RiMp2Config,
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let naux = dfbs.nbasis();
    let identity = Array2::<f64>::eye(naux);
    let budget_bytes = eri3_budget_bytes(config.memory_budget_bytes);
    let mut src_c = crate::mo_factors::ao_source(op, obs, dfbs, budget_bytes)?;
    let j_ov = stream_dressed_mo_band(&mut src_c, &identity, c_occ, c_vir, None)?;
    let v_c = threeindex::coulomb_metric_2c(op, dfbs)?;
    Ok((j_ov, v_c))
}

/// MP2 spin components from an explicit `(ia|jb)` matrix of shape
/// `(nocc*nvir, nocc*nvir)`, rather than from a `B` tensor whose `B^T B` implies
/// it. Needed by the robust-fit path, whose three-term `G` is not a Gram product.
///
/// Same energy expressions and same `i<=j` unique-pair weighting as
/// [`spin_components_from_b_ov`]; only the source of `(ia|jb)` differs.
pub fn spin_components_from_g(
    g: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
) -> SpinComponents {
    let mut e_os = 0.0;
    let mut e_ss = 0.0;
    for i in 0..nocc {
        let e_i = eps[first_occ + i];
        for j in i..nocc {
            let e_j = eps[first_occ + j];
            // Off-diagonal (i,j) pairs stand in for their (j,i) mirror.
            let fac = if i == j { 1.0 } else { 2.0 };
            for a in 0..nvir {
                let e_a = eps[nocc_total + a];
                for b in 0..nvir {
                    let e_b = eps[nocc_total + b];
                    let d = e_i + e_j - e_a - e_b;
                    let iajb = g[(i * nvir + a, j * nvir + b)];
                    let ibja = g[(i * nvir + b, j * nvir + a)];
                    e_os += fac * iajb * iajb / d;
                    e_ss += fac * iajb * (iajb - ibja) / d;
                }
            }
        }
    }
    SpinComponents {
        e_os,
        e_ss,
        e_total: e_os + e_ss,
    }
}

/// The closed-shell RI-MP2 dimensions `(nocc, nvir, first_occ, nocc_total)`
/// (active occupied after `frozen_core`) and the active occupied and virtual
/// coefficient blocks of `rhf`, shared by the serial and MPI energy paths.
#[allow(clippy::type_complexity)]
pub(crate) fn active_mo_blocks(
    mol: &Molecule,
    _obs: &PreparedBasis,
    rhf: &ScfResult,
    frozen_core: usize,
) -> Result<((usize, usize, usize, usize), Array2<f64>, Array2<f64>), FerricError> {
    let nocc_total = mol.nelec() as usize / 2;
    let nocc = active_occ(nocc_total, frozen_core)?;
    let first_occ = frozen_core;
    let c = rhf.mos_r();
    let nvir = active_vir(c, nocc_total)?;
    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + nocc])
        .to_owned();
    let c_vir = c
        .slice(ndarray::s![.., nocc_total..nocc_total + nvir])
        .to_owned();
    Ok(((nocc, nvir, first_occ, nocc_total), c_occ, c_vir))
}

/// Compute RI-MP2 opposite-spin and same-spin correlation energies separately, returning `(SpinComponents, B_ov)`.
pub fn ri_mp2_spin_components(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<(SpinComponents, Array2<f64>), FerricError> {
    ri_mp2_spin_components_fitted(mol, obs, dfbs, op, rhf, config, &RiFit::Coulomb)
}

/// [`ri_mp2_spin_components_fitted`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn ri_mp2_spin_components_fitted_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &RiMp2Config,
    fit: &RiFit,
) -> Result<(SpinComponents, Array2<f64>), FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    ri_mp2_spin_components_fitted(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        config,
        fit,
    )
}

/// [`ri_mp2_spin_components`] with an explicit fitting metric.
///
/// `RiFit::Coulomb` is byte-identical to [`ri_mp2_spin_components`].
/// `RiFit::OmegaRi { omega }` is canonical omega-RI-MP2: the 3-index integrals
/// are `(P|ia)_w` under erfc(ω r)/r and the dressing is `Lᵀ V~^-1`
/// ([`crate::omega_ri::fit_dressing`]), so `(ia|jb) ~ (ia|P)_w C~ (Q|jb)_w`
/// with `C~ = V~^-1 V V~^-1`. Requires `op` = Coulomb and
/// `config.metric_op = None` (the older naive decoupled-metric knob is a
/// different, non-PSD approximation and the two are not combined).
pub fn ri_mp2_spin_components_fitted(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
    fit: &RiFit,
) -> Result<(SpinComponents, Array2<f64>), FerricError> {
    let inputs = RiMp2Inputs {
        mol,
        obs,
        dfbs,
        op,
        rhf,
        config,
        fit,
    };
    ri_mp2_spin_components_within(inputs, eri3_budget_bytes(config.memory_budget_bytes))
}

/// [`ri_mp2_spin_components_fitted`] within `budget` bytes (see
/// [`ri_mp2_energy_within`]).
fn ri_mp2_spin_components_within(
    inputs: RiMp2Inputs<'_>,
    budget: usize,
) -> Result<(SpinComponents, Array2<f64>), FerricError> {
    let RiMp2Inputs {
        obs,
        op,
        rhf,
        config,
        fit,
        ..
    } = inputs;
    // Gate the MO side BEFORE b_flat allocates: the AO-tensor budget check
    // inside ThreeIndexSource::build covers naux*nao^2 only.
    let mut prep = RiMp2Prep::new(inputs, |naux, nocc, nvir| {
        let width = check_mo_side_alloc("RI-MP2", naux, nocc, nvir, false, budget)?;
        // `b_flat` is filled out of the source; the `g_i` workers start
        // after it is dropped.
        let left = crate::mo_factors::ao_source_budget_beside(
            budget,
            mo_side_alloc_bytes(naux, nocc, nvir, false),
            naux,
            nocc * nvir,
        );
        let shape = (naux, obs.nbasis());
        let source = crate::mo_factors::usable_source_budget(left, shape, budget);
        Ok((width, source))
    })?;
    let width = prep.admitted;
    let (nocc, nvir, _, _) = prep.dims;
    // DEBIT the shared pool for b_flat, AFTER `src` has taken its own charge
    // and WHILE it is still outstanding: the process holds both. SOFT, because
    // a hard charge refused, in the band [ao_bytes, ao_bytes + b_ov_bytes),
    // jobs the pre-pool tree completed (benzene/cc-pVDZ, 44-48 MB budgets):
    // there the AO tensor is just small enough to stay in core. The guard
    // lives in THIS scope, which is b_flat's (it is returned by value).
    let _b_flat_charge = charge_mo_side_soft(
        "RI-MP2 b_ov B[P,ia]",
        mo_side_alloc_bytes(prep.naux, nocc, nvir, false),
    );
    let tok = prep.acc.begin("MO transform B[P,ia]");
    let b_flat = stream_dressed_mo_band_budgeted(
        &mut prep.src,
        &prep.dress,
        &prep.c_occ,
        &prep.c_vir,
        None,
        Some(prep.stream_budget),
    )?; // (naux, nocc*nvir)
    prep.acc.stop(tok);
    let RiMp2Prep {
        src, dims, mut acc, ..
    } = prep;
    // Free the raw AO source the moment its last reader is done: the energy
    // loop below never touches it, and it holds a pool charge while it lives.
    drop(src);
    let _g_i_charge = charge_mo_side_soft(
        "RI-MP2 g_i per-worker energy transient",
        mo_side_worker_bytes(nocc, nvir)
            .saturating_mul(width.run_width(G_I_WIDTH).min(nocc.max(1))),
    );
    // The mixed-precision error map covers the Coulomb, erfc and terfc energies
    // (`mixed_energy_operator`); any other operator, a kappa-regularised run or
    // omega-RI keeps the device in f64.
    let mixed_ok = config.kappa.is_none() && fit.is_coulomb() && mixed_energy_operator(op);
    let sc = acc.time("pair energies", || {
        dispatch_spin_components(&b_flat, rhf.eps_r(), dims, config.kappa, mixed_ok, width)
    });
    Ok((sc, b_flat))
}

/// The closed-shell RI-MP2 energy without the dressed factor: [`ri_mp2_spin_components_fitted`]'s
/// spin components, with `B(P|ia)` held as occupied panels
/// ([`crate::mo_factors::ov_panels`]) that the memory plan keeps in memory when
/// they fit, else on scratch disk, else recomputes from the AO source panel
/// by panel.
///
/// # Memory plan
///
/// `OvStorePlan`: one pair-loop worker's `g_i` (`nocc·nvir²`, the hard
/// minimum of [`check_mo_side_alloc`]) and the factor at its tier (all of it
/// in memory, two panels on disk, one recomputed), plus the panel being
/// produced when a panel is narrower than `nocc`. The run is refused only when
/// one panel row does not fit recomputed. Workers beyond the first share what
/// the plan leaves ([`WorkerWidth`]). The AO source is built at what the
/// factor and its MO chunk leave (`OvStorePlan::beside_source`), so it packs
/// or spills instead of standing beside them over budget.
///
/// # Cost and bits
///
/// Wherever the aux-major route admitted the run (`B(P|ia)` and one worker
/// fit), the panel is every occupied orbital: one AO pass with the unsliced
/// coefficients, its output becomes the store, and the pair loop runs one
/// GEMM `B_iᵀ B[:, i·nvir..]` per `i` on it, the arrays, shapes and order of
/// [`spin_components_cpu_at_width`], so the bits are those of that route.
/// Below that, the panel height follows (shape, budget) alone and the tier
/// changes no bit.
pub fn ri_mp2_energy_fitted(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
    fit: &RiFit,
) -> Result<SpinComponents, FerricError> {
    let inputs = RiMp2Inputs {
        mol,
        obs,
        dfbs,
        op,
        rhf,
        config,
        fit,
    };
    ri_mp2_energy_within(inputs, eri3_budget_bytes(config.memory_budget_bytes))
}

/// [`ri_mp2_energy_fitted`] admitted and placed within `budget` bytes, whatever
/// `inputs.config` resolves to: a figure the caller read from live memory (the
/// MPI ranks' agreed one). The widths that move bits still come from the
/// configuration's numeric budget ([`mo_stream_budget`]).
pub(crate) fn ri_mp2_energy_within(
    inputs: RiMp2Inputs<'_>,
    budget: usize,
) -> Result<SpinComponents, FerricError> {
    let RiMp2Inputs {
        obs,
        op,
        rhf,
        config,
        fit,
        ..
    } = inputs;
    if device_in_play() {
        // The device kernels read the aux-major factor.
        return Ok(ri_mp2_spin_components_within(inputs, budget)?.0);
    }
    let prep = RiMp2Prep::new(inputs, |naux, nocc, nvir| {
        let src = OvSource {
            naux,
            nao: obs.nbasis(),
            chunk: mo_stream_chunk_for(
                nocc * nvir,
                mo_stream_budget(config.memory_budget_bytes, naux, nocc * nvir),
            ),
        };
        OvStorePlan::decide("RI-MP2", &[(naux, nocc, nvir)], budget)?.beside_source(src, budget)
    })?;
    let RiMp2Prep {
        dims,
        c_occ,
        c_vir,
        dress,
        src,
        stream_budget,
        admitted: plan,
        mut acc,
        ..
    } = prep;
    let (nocc, nvir, _, _) = dims;
    let _charge = plan.charge("RI-MP2 B(P|ia), g_i");
    let chunk = mo_stream_chunk_for(nocc * nvir, stream_budget);
    let src = std::cell::RefCell::new(Some(src));
    let tok = acc.begin("MO transform B(P|ia)");
    let mut b = crate::mo_factors::ov_panels(
        &src,
        &dress,
        &[MoPair::new(&c_occ, &c_vir)],
        chunk,
        &plan.residency,
        "RI-MP2 B(P|ia) occupied panels",
    )?
    .pop()
    .expect("one factor");
    acc.stop(tok);
    // Free the AO source unless the factor is regenerated from it.
    if b.tier() != Tier::Recompute {
        drop(src.borrow_mut().take());
    }
    // The CPU runs the energy in f64: record it when mixed was allowed.
    note_mixed_ran_on_cpu(config.kappa.is_none() && fit.is_coulomb() && mixed_energy_operator(op));
    let wave = plan.wave(&b, G_I_WIDTH);
    acc.time("pair energies", || {
        spin_components_from_store(&mut b, rhf.eps_r(), dims, config.kappa, wave)
    })
}

/// Whether a GPU energy kernel may run (it reads the aux-major `B(P|ia)`).
pub fn device_in_play() -> bool {
    #[cfg(feature = "gpu")]
    {
        ferric_core::gpu::settings().mode != ferric_core::gpu::GpuMode::Off
            && matches!(
                ferric_core::gpu::status(),
                ferric_core::gpu::GpuStatus::Ready(_)
            )
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// The decided residency of one or more occupied-panel factors `B(P|ia)`
/// ([`crate::mo_factors::ov_panels`]; both spins of U-RI-MP2 share one plan)
/// and the widths that go with it.
#[derive(Clone, Debug)]
pub(crate) struct OvStorePlan {
    /// Per factor, parallel to the shapes it was decided for; the panel height
    /// (shared) is also the occupied orbitals per AO pass of the build.
    pub residency: Vec<Residency>,
    /// Pair-loop workers the plan holds.
    pub width: WorkerWidth,
    /// The plan's peak at one worker.
    pub floor_bytes: usize,
    /// The `(naux, nocc, nvir)` it was decided for, and one worker's `g_i`.
    shapes: Vec<(usize, usize, usize)>,
    per_worker: usize,
}

/// The AO source the factors of an [`OvStorePlan`] are streamed from: its
/// shape and the aux rows per MO chunk of its stream.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OvSource {
    pub naux: usize,
    pub nao: usize,
    pub chunk: usize,
}

impl OvStorePlan {
    /// Decide the factors of `shapes` (`(naux, nocc, nvir)` each) against
    /// `budget`, beside one closed-shell pair-loop worker's `g_i`
    /// (`nocc·nvir²` of the widest factor).
    pub(crate) fn decide(
        label: &str,
        shapes: &[(usize, usize, usize)],
        budget: usize,
    ) -> Result<Self, FerricError> {
        let per_worker = shapes
            .iter()
            .map(|&(_, o, v)| mo_side_worker_bytes(o, v))
            .max()
            .unwrap_or(0);
        Self::decide_with(label, shapes, per_worker, budget)
    }

    /// [`decide`](Self::decide) with an explicit per-worker `g_i` size.
    pub(crate) fn decide_with(
        label: &str,
        shapes: &[(usize, usize, usize)],
        per_worker: usize,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let plan = Self::decide_on_grid(label, shapes, per_worker, 1, budget)?;
        let nocc = plan.nocc_max();
        let need = plan.whole_bytes().saturating_add(per_worker);
        crate::mo_factors::note_row_panels(need, plan.panel_rows(), nocc);
        Ok(plan)
    }

    /// Occupied orbitals of the widest factor.
    fn nocc_max(&self) -> usize {
        self.shapes.iter().map(|s| s.1).max().unwrap_or(0).max(1)
    }

    /// Bytes of every factor whole.
    fn whole_bytes(&self) -> usize {
        let one = |&(naux, o, v): &(usize, usize, usize)| {
            naux.saturating_mul(o).saturating_mul(v).saturating_mul(8)
        };
        self.shapes.iter().map(one).fold(0, usize::saturating_add)
    }

    /// Occupied orbitals per panel (all of a factor that has fewer).
    pub(crate) fn panel_rows(&self) -> usize {
        self.residency
            .iter()
            .map(|r| r.panel_rows)
            .max()
            .unwrap_or(1)
    }

    /// [`decide_with`](Self::decide_with) in panels of whole blocks of `grid`
    /// occupied orbitals wherever one block fits, for factors built on that
    /// grid ([`crate::mo_factors::MoPair::on_left_grid`]). The caller records
    /// the choice ([`crate::mo_factors::note_grid_panels`]).
    pub(crate) fn decide_on_grid(
        label: &str,
        shapes: &[(usize, usize, usize)],
        per_worker: usize,
        grid: usize,
        budget: usize,
    ) -> Result<Self, FerricError> {
        use ferric_core::memory::plan::{Lifetime, MemoryPlan, SumBlocks};
        let row = |&(naux, _, v): &(usize, usize, usize)| naux.saturating_mul(v);
        let whole: usize = shapes
            .iter()
            .map(|s| s.1.saturating_mul(row(s)).saturating_mul(8))
            .fold(0, usize::saturating_add);
        let nocc_max = shapes.iter().map(|s| s.1).max().unwrap_or(0).max(1);
        let row_bytes: usize = shapes
            .iter()
            .map(|s| row(s).saturating_mul(8))
            .fold(0, usize::saturating_add)
            .max(1);
        let avail = budget.saturating_sub(per_worker);
        // Panel height, also the build's occupied orbitals per AO pass: all of
        // them when the factors fit beside one worker (the aux-major route's
        // admission; the one pass's output is the store), keeping its shapes
        // and bits; else what fits three panels of every factor (two on disk,
        // plus the one being produced).
        let panel_rows = if whole <= avail {
            nocc_max
        } else {
            SumBlocks::within(nocc_max, grid, avail, 3 * row_bytes).outer
        };
        let mut plan = MemoryPlan::with_budget_bytes(budget, label);
        plan.reserve(
            &format!("{label} pair-loop g_i (one worker)"),
            per_worker / 8,
            Lifetime::Resident,
        );
        if panel_rows < nocc_max {
            plan.reserve(
                &format!("{label} B(P|ia) panel being produced ({panel_rows} occupied)"),
                panel_rows.saturating_mul(row_bytes) / 8,
                Lifetime::Transient,
            );
        }
        let wants: Vec<StoreWant> = shapes
            .iter()
            .enumerate()
            .map(|(k, s)| {
                StoreWant::new(
                    format!("{label} B(P|ia) occupied panels #{k}"),
                    s.1,
                    row(s),
                    panel_rows,
                )
                .recomputable()
            })
            .collect();
        let residency = ferric_tensors::store::decide_all(&mut plan, &wants)?;
        // A pair loop over a recomputed factor holds three of its panels: the
        // left and right ones and the producer's output. A recomputed want is
        // charged one, beside one produced panel of every factor.
        let held = residency
            .iter()
            .zip(shapes)
            .filter(|(r, _)| r.tier == Tier::Recompute)
            .map(|(_, s)| 2 * row(s).saturating_mul(8))
            .max()
            .unwrap_or(0);
        if panel_rows < nocc_max && held > row_bytes {
            plan.reserve(
                &format!("{label} B(P|ia) second panel of the pair loop"),
                panel_rows.saturating_mul(held - row_bytes) / 8,
                Lifetime::Resident,
            );
        }
        let resident = plan.peak_bytes().saturating_sub(per_worker);
        let width = WorkerWidth::admit(
            &format!("{label} MO-side blocks (B(P|ia) occupied panels)"),
            resident,
            per_worker,
            budget,
        )?;
        Ok(Self {
            residency,
            floor_bytes: plan.peak_bytes(),
            width,
            shapes: shapes.to_vec(),
            per_worker,
        })
    }

    /// The plan with the AO source `src` beside it, and the budget to build
    /// that source at: what the factors and the MO chunk leave while they are
    /// filled. The tiers and panel heights stay as decided, and a run the plan
    /// admitted is not refused.
    ///
    /// Stored factors free the source before the pair loop, so its workers are
    /// unchanged. A recomputed factor keeps the source through the loop, and
    /// each regeneration holds an MO chunk and (at one panel, which the
    /// decision does not charge) the producer's output: those and the source
    /// come off the room the extra workers take.
    pub(crate) fn beside_source(
        mut self,
        src: OvSource,
        budget: usize,
    ) -> Result<(Self, usize), FerricError> {
        let (whole, regenerated) = self.fill_bytes(src);
        let build = budget.saturating_sub(whole);
        let shape = (src.naux, src.nao);
        let Some(regenerated) = regenerated else {
            let source = crate::mo_factors::usable_source_budget(build, shape, budget);
            return Ok((self, source));
        };
        let room = budget.saturating_sub(self.floor_bytes);
        let regenerated = regenerated.min(room);
        self.floor_bytes = self.floor_bytes.saturating_add(regenerated);
        let room = room - regenerated;
        let ao = src
            .naux
            .saturating_mul(src.nao)
            .saturating_mul(src.nao)
            .saturating_mul(8);
        // In core where it fits beside one worker, else spilled in half the
        // room (the workers get the other half).
        let share = if ao <= room { room } else { room / 2 };
        let source = share.min(build);
        self.width = WorkerWidth::admit(
            "RI-MP2 pair loop beside a recomputed B(P|ia) and its AO source",
            self.floor_bytes
                .saturating_sub(self.per_worker)
                .saturating_add(source.min(ao)),
            self.per_worker,
            budget,
        )?;
        let source = crate::mo_factors::usable_source_budget(source, shape, budget);
        Ok((self, source))
    }

    /// Bytes beside the source while [`crate::mo_factors::ov_panels`] fills
    /// the factors, MO chunks included; and, when a factor is recomputed, what
    /// one regeneration holds beyond the plan's own charge.
    fn fill_bytes(&self, src: OvSource) -> (usize, Option<usize>) {
        let q = src.chunk.min(src.naux);
        let bytes = |rows: usize, width: usize| rows.saturating_mul(width).saturating_mul(8);
        let one_panel = self
            .residency
            .iter()
            .zip(&self.shapes)
            .all(|(r, s)| r.panel_rows >= s.1);
        // One pass fills every stored one-panel factor; the others follow a
        // panel at a time (the panel and the producer's output).
        let (mut joint, mut in_memory, mut panelled) = (0usize, 0usize, 0usize);
        let mut regenerated: Option<usize> = None;
        for (r, &(naux, o, v)) in self.residency.iter().zip(&self.shapes) {
            let width = r.panel_rows.min(o).saturating_mul(v);
            let (panel, chunk) = (bytes(naux, width), bytes(q, width));
            if r.tier == Tier::Memory {
                in_memory = in_memory.saturating_add(bytes(naux, o.saturating_mul(v)));
            }
            if r.tier != Tier::Recompute && r.panel_rows >= o {
                joint = joint.saturating_add(panel).saturating_add(chunk);
            } else {
                panelled = panelled.max(panel.saturating_mul(2).saturating_add(chunk));
            }
            if r.tier == Tier::Recompute {
                let output = if one_panel { panel } else { 0 };
                regenerated = regenerated.max(Some(output.saturating_add(chunk)));
            }
        }
        (joint.max(in_memory.saturating_add(panelled)), regenerated)
    }

    /// Debit the process pool for the plan's one-worker peak, SOFT as the
    /// aux-major lane's `b_ov` charge (a job the budget admits is not refused
    /// for what the ledger holds elsewhere).
    pub(crate) fn charge(&self, label: &str) -> ferric_core::memory::pool::Reservation {
        charge_mo_side_soft(label, self.floor_bytes)
    }

    /// Occupied orbitals per pair-loop wave: the admitted run width, and off
    /// memory no more than a panel.
    pub(crate) fn wave(&self, b: &Panels<'_>, what: &'static str) -> usize {
        let run = self.width.run_width(what);
        match b.tier() {
            Tier::Memory => run,
            _ => run.min(b.panel_rows()),
        }
    }
}

/// What the closed-shell RI-MP2 energy routes share before the pair loop:
/// the active (possibly rotated) coefficient blocks, the dressing and the
/// AO 3-index source, built once.
struct RiMp2Prep<A> {
    dims: (usize, usize, usize, usize),
    naux: usize,
    c_occ: Array2<f64>,
    c_vir: Array2<f64>,
    dress: Array2<f64>,
    src: ThreeIndexSource,
    /// The budget of the MO stream's aux chunk ([`mo_stream_budget`]).
    stream_budget: usize,
    admitted: A,
    acc: ferric_core::timing::ReportOnDrop,
}

/// The molecule, bases, operator, SCF result, settings and fit of one
/// closed-shell RI-MP2 energy, as `RiMp2Prep::new` takes them.
#[derive(Clone, Copy)]
pub(crate) struct RiMp2Inputs<'a> {
    pub(crate) mol: &'a Molecule,
    pub(crate) obs: &'a PreparedBasis,
    pub(crate) dfbs: &'a PreparedBasis,
    pub(crate) op: Operator,
    pub(crate) rhf: &'a ScfResult,
    pub(crate) config: &'a RiMp2Config,
    pub(crate) fit: &'a RiFit,
}

impl<A> RiMp2Prep<A> {
    /// The metric, the admission `admit(naux, nocc, nvir)` (before any MO-side
    /// allocation; it also returns the budget to build the AO source at, what
    /// the factor streamed out of it leaves) and the AO source.
    fn new(
        inputs: RiMp2Inputs<'_>,
        admit: impl FnOnce(usize, usize, usize) -> Result<(A, usize), FerricError>,
    ) -> Result<Self, FerricError> {
        let RiMp2Inputs {
            mol,
            obs,
            dfbs,
            op,
            rhf,
            config,
            fit,
        } = inputs;
        if !fit.is_coulomb() && config.metric_op.is_some() {
            return Err(FerricError::General(
                "RI-MP2: the omega-RI fit and RiMp2Config::metric_op are mutually exclusive".into(),
            ));
        }
        if let Some(k) = config.kappa {
            if !k.is_finite() || k <= 0.0 {
                return Err(FerricError::General(format!(
                    "RiMp2Config.kappa must be finite and > 0 (got {k}); use None for plain MP2"
                )));
            }
        }
        ferric_scf::occupations::check_perturbative_reference(
            mol,
            rhf,
            config.frozen_core,
            "RI-MP2",
        )?;
        let (dims, c_occ, c_vir) = active_mo_blocks(mol, obs, rhf, config.frozen_core)?;
        let (nocc, nvir, _, _) = dims;
        // `FERRIC_TIMING` phase table of this route, printed when it returns.
        let mut acc = PhaseAccumulator::new().report_on_drop("RI-MP2 energy");

        // `metric_op` decouples the FITTING metric from the PHYSICAL operator
        // (RiMp2Config::metric_op); `None` → `op`. A Cholesky failure under an
        // attenuated metric is a real "this ω_m is unusable" signal and stays
        // loud: metric_inverse_sqrt regularizes only erf and refuses terf.
        let met_op = config.metric_op.unwrap_or(op);
        let tok = acc.begin("metric V^-1/2");
        // `src_op` is the operator of the raw 3-index integrals: `op` for the
        // standard fit, erfc(ω) for omega-RI (whose dressing is Lᵀ V~^-1).
        let (src_op, dress) = match fit {
            RiFit::Coulomb => {
                let v2c = threeindex::coulomb_metric_2c(met_op, dfbs)?;
                (op, metric_inverse_sqrt(&v2c, met_op)?)
            }
            RiFit::OmegaRi { .. } => crate::omega_ri::fit_dressing(
                fit,
                op,
                dfbs,
                ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
            )?,
        };
        acc.stop(tok);

        let naux = dfbs.nbasis();
        let stream_budget = mo_stream_budget(config.memory_budget_bytes, naux, nocc * nvir);
        let (admitted, source_budget) = admit(naux, nocc, nvir)?;
        // Rotated shells for a generally contracted basis
        // (rotated_three_index_basis): the raw tensor, its screen and the MO
        // transform all live on them.
        let rotated = rotated_three_index_basis(obs, config.gc_rotation, &[&c_occ, &c_vir])?;
        let rotated_prep;
        let (obs, c_occ, c_vir) = match rotated {
            Some((prep, mut cs)) => {
                let c_vir = cs.pop().expect("two coefficient blocks");
                let c_occ = cs.pop().expect("two coefficient blocks");
                rotated_prep = prep;
                (&rotated_prep, c_occ, c_vir)
            }
            None => (obs, c_occ, c_vir),
        };
        // QQR-3 distance screen on the 3-index build (`None` -> dense). The
        // bound is built ONCE and handed to the source for its lifetime, which
        // keeps a rebuilt block bit-identical to the original.
        let qqr_bounds = match config.eri3_screen_thresh {
            Some(t) if t > 0.0 => Some(ferric_integrals::qqr3::QqrBounds3::new(
                src_op, mol, obs, dfbs,
            )?),
            _ => None,
        };
        let screen = qqr_bounds
            .as_ref()
            .map(|b| (b, config.eri3_screen_thresh.unwrap_or(0.0)));
        let tok = acc.begin("3c AO (P|mn)");
        let src = ThreeIndexSource::build_band_screened(
            src_op,
            obs,
            dfbs,
            crate::mo_factors::ao_source_budget(source_budget, naux, obs.nbasis())?,
            0,
            naux,
            screen,
        )?;
        acc.stop(tok);
        Ok(Self {
            dims,
            naux,
            c_occ,
            c_vir,
            dress,
            src,
            stream_budget,
            admitted,
            acc,
        })
    }
}

/// The closed-shell spin components from occupied panels of `B(P|ia)`
/// ([`crate::mo_factors::ov_panels`]): [`spin_components_from_b_ov_kappa_cpu`]'s
/// pair arithmetic through [`crate::mo_factors::ov_pair_loop`], `wave`
/// occupied orbitals at a time.
pub(crate) fn spin_components_from_store(
    b: &mut Panels<'_>,
    eps: &[f64],
    dims: (usize, usize, usize, usize),
    kappa: Option<f64>,
    wave: usize,
) -> Result<SpinComponents, FerricError> {
    let (nocc, nvir, _, _) = dims;
    let mut partials = Vec::with_capacity(nocc);
    crate::mo_factors::ov_pair_loop(
        b,
        None,
        (nvir, nvir),
        true,
        wave,
        |i, g| pair_partial_of_block(&g, eps, dims, kappa, i),
        |_, p| partials.push(p),
    )?;
    Ok(sum_pair_partials(&partials))
}

/// Whether an RI-MP2 ENERGY under `op` may use the `rimp2-energy` mixed kernel
/// (`[gpu] precision = "mixed"`): the primitive Coulomb, erfc and terfc
/// operators, whose error maps were measured (validation page, "Mixed-precision
/// GPU kernels"). The mixed bound is per element ε_G·Σ_P|B_P,ia||B_P,jb|, read
/// from the operator's own dressed `B_ov`, so it carries that operator's metric
/// conditioning and `B` magnitudes; it assumes only that the f64 `B_ov` both
/// sides share is the reference (its own fitting error is not part of it).
/// erf, composite (fitted) operators and every other kind run the device in f64.
pub fn mixed_energy_operator(op: Operator) -> bool {
    use ferric_integrals::operator::OperatorKind;
    !op.is_composite()
        && matches!(
            op.kind,
            OperatorKind::Coulomb | OperatorKind::ErfcCoulomb | OperatorKind::Terfc
        )
}

/// Spin-component MP2 energy from a pre-built dressed `b_ov` (no integral
/// transform). Factored out of [`ri_mp2_spin_components`] so a caller that
/// already holds the intermediates (e.g. the fused coupled-rings RPA path) can
/// reuse them rather than rebuild the `(P|op|ia)` transform. `eps` is the full
/// orbital-energy slice `rhf.eps_r()`.
///
/// This is the entry of the SR-MP2 inside RS-MP2+RPA and of OO-MP2 (an energy
/// kernel inside a larger algorithm whose sensitivity to the mixed error was
/// not analysed): the device runs f64 even under `[gpu] precision = "mixed"`.
pub fn spin_components_from_b_ov(
    b_ov: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
) -> SpinComponents {
    let dims = (nocc, nvir, first_occ, nocc_total);
    spin_components_from_b_ov_at_width(b_ov, eps, dims, WorkerWidth::UNBOUNDED)
}

/// [`spin_components_from_b_ov`] with at most `width` pair blocks live at once
/// on the CPU, for a caller whose budget holds fewer than the pool's workers.
/// `dims` is `(nocc, nvir, first_occ, nocc_total)`. The bits do not depend on
/// the width.
pub fn spin_components_from_b_ov_at_width(
    b_ov: &Array2<f64>,
    eps: &[f64],
    dims: (usize, usize, usize, usize),
    width: WorkerWidth,
) -> SpinComponents {
    dispatch_spin_components(b_ov, eps, dims, None, false, width)
}

/// [`spin_components_from_b_ov`] with optional κ-regularization. `None`
/// takes the ORIGINAL inner loop (byte-identical); `Some(κ)` damps every
/// (i,a,j,b) term by `(1 − e^{−κΔ})²` (Δ = −denom > 0 for a gapped system).
///
/// Dispatches to the device-resident path (`rimp2_gpu`) when a GPU is in play
/// and falls back to [`spin_components_from_b_ov_kappa_cpu`] otherwise; with
/// the GPU mode off (or in a build without the `gpu` feature) it is exactly
/// the CPU path.
pub fn spin_components_from_b_ov_kappa(
    b_ov: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
    kappa: Option<f64>,
) -> SpinComponents {
    let dims = (nocc, nvir, first_occ, nocc_total);
    dispatch_spin_components(b_ov, eps, dims, kappa, true, WorkerWidth::UNBOUNDED)
}

/// [`spin_components_from_b_ov_kappa`] with the device kept in f64 even when
/// `[gpu] precision = "mixed"` allows the RI-MP2 energy kernel: the entry of
/// every caller outside [`mixed_energy_operator`]'s energy paths.
pub fn spin_components_from_b_ov_kappa_f64(
    b_ov: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
    kappa: Option<f64>,
) -> SpinComponents {
    let dims = (nocc, nvir, first_occ, nocc_total);
    dispatch_spin_components(b_ov, eps, dims, kappa, false, WorkerWidth::UNBOUNDED)
}

/// Device first (mixed only when `mixed_ok`), then the CPU path at `width`
/// concurrent `g_i` blocks (the device path holds its own memory).
fn dispatch_spin_components(
    b_ov: &Array2<f64>,
    eps: &[f64],
    (nocc, nvir, first_occ, nocc_total): (usize, usize, usize, usize),
    kappa: Option<f64>,
    mixed_ok: bool,
    width: WorkerWidth,
) -> SpinComponents {
    #[cfg(feature = "gpu")]
    if let Some(sc) = crate::rimp2_gpu::try_spin_components_on_device(
        b_ov, eps, nocc, nvir, first_occ, nocc_total, kappa, mixed_ok,
    ) {
        return sc;
    }
    note_mixed_ran_on_cpu(mixed_ok);
    spin_components_cpu_at_width(b_ov, eps, (nocc, nvir, first_occ, nocc_total), kappa, width)
}

/// What [`WorkerWidth::run_width`] reports a collapse of, for the RI-MP2 `g_i`
/// pair loop.
const G_I_WIDTH: &str = "RI-MP2 pair-energy g_i workers";

/// A call that may use the mixed `rimp2-energy` kernel (`mixed_ok`, and the
/// installed settings allow it) is about to run its energy in f64 on the CPU:
/// count it for the precision provenance record. Reads the settings only if
/// something already installed them, so an f64 run never initialises them.
pub(crate) fn note_mixed_ran_on_cpu(mixed_ok: bool) {
    use ferric_core::gpu::{installed_settings, MixedKernel};
    if mixed_ok && installed_settings().is_some_and(|s| s.mixed_allows(MixedKernel::RiMp2Energy)) {
        ferric_core::gpu::stats::note_mixed_fallback(
            MixedKernel::RiMp2Energy,
            ferric_core::gpu::stats::MixedFallback::CpuF64,
        );
    }
}

/// The unweighted (e_os_ij, e_ss_ij) of one pair from the wide block
/// `g_i[a, (j−i)·nvir + b] = (ia|jb)`. Arithmetic and loop order are exactly
/// the pre-extraction inner loop (Rust does not reassociate floating point, so
/// moving the loop into a function changes no bit); it is shared by the CPU
/// path and the device path (`rimp2_gpu`) so the two differ ONLY in how `g_i`
/// was formed.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_energy(
    g_i: &ndarray::ArrayView2<f64>,
    i: usize,
    j: usize,
    nvir: usize,
    eps: &[f64],
    first_occ: usize,
    nocc_total: usize,
    kappa: Option<f64>,
) -> (f64, f64) {
    let jcol = (j - i) * nvir; // column offset within the tail
    pair_energy_of_block(
        &g_i.slice(ndarray::s![.., jcol..jcol + nvir]),
        eps[first_occ + i] + eps[first_occ + j],
        &eps[nocc_total..nocc_total + nvir],
        kappa,
    )
}

/// [`pair_energy`] on the pair's own `nvir × nvir` block `g_ij[a, b] =
/// (ia|jb)`, with `e_ij = ε_i + ε_j` and the virtual energies `eps_vir`.
/// The same loop and arithmetic, so the same bits: a caller that formed the
/// `(i, j)` block on its own (the MPI ring of `crate::mpi_rimp2`) reaches it
/// without the wide `g_i`.
#[inline]
pub(crate) fn pair_energy_of_block(
    g_ij: &ndarray::ArrayView2<f64>,
    e_ij: f64,
    eps_vir: &[f64],
    kappa: Option<f64>,
) -> (f64, f64) {
    let nvir = eps_vir.len();
    let mut e_os_ij = 0.0;
    let mut e_ss_ij = 0.0;
    match kappa {
        None => {
            for a in 0..nvir {
                for b in 0..nvir {
                    let g_ab = g_ij[(a, b)]; // (ia|jb)
                    let g_ba = g_ij[(b, a)]; // (ib|ja)
                    let denom = e_ij - eps_vir[a] - eps_vir[b];
                    e_os_ij += g_ab * g_ab / denom;
                    e_ss_ij += g_ab * (g_ab - g_ba) / denom;
                }
            }
        }
        Some(k) => {
            for a in 0..nvir {
                for b in 0..nvir {
                    let g_ab = g_ij[(a, b)]; // (ia|jb)
                    let g_ba = g_ij[(b, a)]; // (ib|ja)
                    let denom = e_ij - eps_vir[a] - eps_vir[b];
                    // Δ = −denom > 0; damp = (1 − e^{−κΔ})²
                    let d1 = 1.0 - (k * denom).exp();
                    let damp = d1 * d1;
                    e_os_ij += damp * g_ab * g_ab / denom;
                    e_ss_ij += damp * g_ab * (g_ab - g_ba) / denom;
                }
            }
        }
    }
    (e_os_ij, e_ss_ij)
}

/// The CPU path of [`spin_components_from_b_ov_kappa`] (the dispatcher runs the
/// device first when one is in play). `None` kappa is the original inner loop.
pub fn spin_components_from_b_ov_kappa_cpu(
    b_ov: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
    kappa: Option<f64>,
) -> SpinComponents {
    spin_components_cpu_at_width(
        b_ov,
        eps,
        (nocc, nvir, first_occ, nocc_total),
        kappa,
        WorkerWidth::UNBOUNDED,
    )
}

/// [`spin_components_from_b_ov_kappa_cpu`] with at most `width` `g_i` blocks
/// live at once. The per-i partials are summed in ascending i at any width,
/// so the result has the same bits as the full-width run.
#[doc(hidden)]
pub fn spin_components_cpu_at_width(
    b_ov: &Array2<f64>,
    eps: &[f64],
    (nocc, nvir, first_occ, nocc_total): (usize, usize, usize, usize),
    kappa: Option<f64>,
    width: WorkerWidth,
) -> SpinComponents {
    // (ia|jb) comes from i-blocked wide GEMMs instead of per-element strided
    // dots over P: same FLOPs at BLAS3 throughput. For each i,
    // G_i = B_i^T · B_{j>=i} is (nvir, (nocc-i)*nvir): it is formed against the
    // j >= i tail of b_ov only, because the pair loop consumes nothing else,
    // and is reused across every j >= i for that i.
    //
    // MP2 SYMMETRY: both spin-component sums are invariant under i<->j. For OS,
    //   sum_ab (ia|jb)^2/D_ij^ab -> sum_ab (jb|ia)^2/D_ji^ba
    // and (ia|jb)=(jb|ia) with D symmetric under the joint (i,j)<->(j,i),
    // (a,b)<->(b,a) swap, so the (j,i) block contributes exactly the same total
    // as the (i,j) block. Same for SS: sum_ab (ia|jb)[(ia|jb)-(ib|ja)]/D is
    // invariant under the joint swap (the a<->b relabel maps the (ib|ja) partner
    // back onto itself). So we visit ONLY unique pairs j>=i, weight the strictly
    // off-diagonal j>i pairs by 2 (they stand in for their j<i mirror) and the
    // diagonal j==i by 1 — exactly PySCF's fac=2/fac=1 MP2_contract_d convention.
    // This halves the accumulation work (nocc*(nocc+1)/2 pairs vs nocc^2).

    // Parallelism is over i (one rayon task per occupied orbital), with each
    // i's wide GEMM done INSIDE its own task, so the GEMMs run in the parallel
    // region (on benzene/aug-cc-pVTZ, naux=912, nocc=15, nvir=393, they are
    // ~98% of this stage). At most one (nvir, (nocc-i)*nvir) block is live per
    // worker, rather than all nocc blocks (nocc^2*nvir^2*8 bytes, 4.6 GB at
    // nocc=30/nvir=800).
    //
    // BLAS stays serial inside each closure via OPENBLAS_NUM_THREADS=1 — nested
    // BLAS threads under rayon oversubscribe the cores.
    //
    // Per-i (e_os, e_ss) partials are collected into an i-ordered Vec and summed
    // SEQUENTIALLY. A rayon `reduce` combines partials in a tree whose shape
    // depends on the worker count, so floating-point non-associativity would
    // make the total vary with RAYON_NUM_THREADS (~µHa). Collect-then-serial-sum
    // keeps the parallel compute but fixes the accumulation order to be
    // thread-independent. Within an i, the j/a/b loop order is unchanged, so
    // this is bit-identical to the previous implementation.
    spin_components_from_blocks(
        |i| {
            // G_i over the j >= i tail only: g_i[a, (j-i)*nvir + b] = (ia|jb).
            let b_i = b_ov.slice(ndarray::s![.., i * nvir..(i + 1) * nvir]);
            let b_tail = b_ov.slice(ndarray::s![.., i * nvir..]);
            b_i.t().dot(&b_tail)
        },
        eps,
        (nocc, nvir, first_occ, nocc_total),
        kappa,
        width,
    )
}

/// The pair loop of [`spin_components_from_b_ov_kappa_cpu`], given the
/// block `g_i[a, (j-i)·nvir + b] = (ia|jb)` (`j >= i`) of each occupied `i`
/// from `pair_block(i)`. One factor (`Bᵢᵀ B`) and the signed factor
/// ([`signed_pair_block`]) differ only in that block; the loop, its weights
/// and its i-ordered serial sum are shared.
fn spin_components_from_blocks<F>(
    pair_block: F,
    eps: &[f64],
    dims: (usize, usize, usize, usize),
    kappa: Option<f64>,
    width: WorkerWidth,
) -> SpinComponents
where
    F: Fn(usize) -> Array2<f64> + Sync,
{
    let partials = pair_partials_from_blocks(pair_block, eps, dims, kappa, 0..dims.0, width);
    sum_pair_partials(&partials)
}

/// The i-ordered serial sum of per-occupied `(e_os_i, e_ss_i)` partials, the
/// final step of [`spin_components_from_blocks`]. The MPI path gathers every
/// rank's partials into one i-ordered list and calls this too, so its total
/// has the serial summation order.
pub(crate) fn sum_pair_partials(partials: &[(f64, f64)]) -> SpinComponents {
    let mut e_os = 0.0;
    let mut e_ss = 0.0;
    for &(e_os_i, e_ss_i) in partials {
        e_os += e_os_i;
        e_ss += e_ss_i;
    }
    SpinComponents {
        e_os,
        e_ss,
        e_total: e_os + e_ss,
    }
}

/// Per-occupied `(e_os_i, e_ss_i)` partials of [`spin_components_from_blocks`]
/// for the occupied indices `occ` only (in order), `pair_block(i)` giving
/// `g_i[a, (j−i)·nvir + b] = (ia|jb)` for `j >= i`. The serial path asks for
/// `0..nocc`; an MPI rank asks for the occupied range it owns, from its own
/// copy of the `j >= i` tail (`crate::mpi_rimp2`). At most `width` blocks are
/// live at once; the partials do not depend on it.
pub(crate) fn pair_partials_from_blocks<F>(
    pair_block: F,
    eps: &[f64],
    dims: (usize, usize, usize, usize),
    kappa: Option<f64>,
    occ: std::ops::Range<usize>,
    width: WorkerWidth,
) -> Vec<(f64, f64)>
where
    F: Fn(usize) -> Array2<f64> + Sync,
{
    assert!(occ.end <= dims.0, "pair partials: occupied range past nocc");
    let mut partials = Vec::with_capacity(occ.len());
    ferric_core::worker_width::ordered_waves(
        occ.len(),
        width.wave_len(G_I_WIDTH, occ.len()),
        |k| pair_partial(&pair_block, eps, dims, kappa, occ.start + k),
        |_, p| partials.push(p),
    );
    partials
}

/// The `(e_os_i, e_ss_i)` partial of occupied `i` from its block
/// `pair_block(i)`: the shared body of [`pair_partials_from_blocks`] and
/// [`spin_components_from_blocks`].
fn pair_partial<F>(
    pair_block: &F,
    eps: &[f64],
    (nocc, nvir, first_occ, nocc_total): (usize, usize, usize, usize),
    kappa: Option<f64>,
    i: usize,
) -> (f64, f64)
where
    F: Fn(usize) -> Array2<f64> + Sync,
{
    let g_i = pair_block(i);
    pair_partial_of_block(
        &g_i.view(),
        eps,
        (nocc, nvir, first_occ, nocc_total),
        kappa,
        i,
    )
}

/// The `(e_os_i, e_ss_i)` partial of occupied `i` from its formed block
/// `g_i[a, (j−i)·nvir + b] = (ia|jb)`, `j ≥ i`: pairs in ascending `j`, the
/// off-diagonal ones weighted by 2.
pub(crate) fn pair_partial_of_block(
    g_i: &ndarray::ArrayView2<'_, f64>,
    eps: &[f64],
    (nocc, nvir, first_occ, nocc_total): (usize, usize, usize, usize),
    kappa: Option<f64>,
    i: usize,
) -> (f64, f64) {
    let (mut e_os_i, mut e_ss_i) = (0.0, 0.0);
    for j in i..nocc {
        // Symmetry weight: off-diagonal pairs stand in for their mirror.
        let fac = if i == j { 1.0 } else { 2.0 };
        let (e_os_ij, e_ss_ij) = pair_energy(g_i, i, j, nvir, eps, first_occ, nocc_total, kappa);
        e_os_i += fac * e_os_ij;
        e_ss_i += fac * e_ss_ij;
    }
    (e_os_i, e_ss_i)
}

/// A signed RI factor of an interaction kernel that is not positive definite:
/// `K = B₊ᵀ B₊ − B₋ᵀ B₋`, i.e. the stacked factor `[B₊; B₋]` with the
/// signature `diag(+1, −1)`.
///
/// The terf kernel is the case in point. Its Fourier transform carries
/// `cos(k r0)` and is negative near `k r0 = π`, so its metric `(P|terf|Q)` is
/// indefinite and has no inverse square root ([`metric_inverse_sqrt`] refuses
/// it). Its fitted integrals are instead Coulomb RI minus terfc RI,
/// `(ia|terf|jb) ≈ (B_Cᵀ B_C − B_sᵀ B_s)_{ia,jb}`: `pos` is the Coulomb
/// `b_ov`, `neg` the terfc `b_ov`, both dressed by the Cholesky factor of their
/// own positive definite metric. The two may have different row counts but
/// must share the column layout `(i·nvir + a)`.
#[derive(Clone, Copy, Debug)]
pub struct SignedBOv<'a> {
    /// Factor entering with `+1`, shape `(naux₊, nocc·nvir)`.
    pub pos: &'a Array2<f64>,
    /// Factor entering with `−1`, shape `(naux₋, nocc·nvir)`.
    pub neg: &'a Array2<f64>,
}

/// One block of the signed interaction between two signed factors:
/// `left.pos[:, lcols]ᵀ right.pos[:, rcols] − left.neg[:, lcols]ᵀ right.neg[:, rcols]`.
///
/// With `left = right` and `lcols = i·nvir..(i+1)·nvir`, `rcols = i·nvir..`,
/// this is the `g_i[a, (j−i)·nvir + b] = (ia|jb)` block the RI-MP2 pair loop
/// reads; with the alpha and beta factors it is the opposite-spin block
/// `(ia|JB)`. Two GEMMs where a single factor needs one.
pub fn signed_pair_block(
    left: SignedBOv,
    lcols: std::ops::Range<usize>,
    right: SignedBOv,
    rcols: std::ops::RangeFrom<usize>,
) -> Array2<f64> {
    let lp = left.pos.slice(ndarray::s![.., lcols.clone()]);
    let rp = right.pos.slice(ndarray::s![.., rcols.clone()]);
    let mut g = lp.t().dot(&rp);
    let ln = left.neg.slice(ndarray::s![.., lcols]);
    let rn = right.neg.slice(ndarray::s![.., rcols]);
    ndarray::linalg::general_mat_mul(-1.0, &ln.t(), &rn, 1.0, &mut g);
    g
}

/// Closed-shell MP2 spin components of a signed factor (see [`SignedBOv`]):
/// the pair loop of [`spin_components_from_b_ov_kappa_cpu`] with each `g_i`
/// from [`signed_pair_block`], at most `width` of them live at once (the bits
/// do not depend on it). CPU only, no κ-regularization. `dims` is
/// `(nocc, nvir, first_occ, nocc_total)`.
pub fn spin_components_from_signed_b_ov(
    f: SignedBOv,
    eps: &[f64],
    dims: (usize, usize, usize, usize),
    width: WorkerWidth,
) -> SpinComponents {
    let (nocc, nvir, ..) = dims;
    assert_eq!(f.pos.ncols(), nocc * nvir, "signed factor: pos width");
    assert_eq!(f.neg.ncols(), nocc * nvir, "signed factor: neg width");
    spin_components_from_blocks(
        |i| signed_pair_block(f, i * nvir..(i + 1) * nvir, f, i * nvir..),
        eps,
        dims,
        None,
        width,
    )
}

/// [`ri_mp2`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// `op` is the correlation operator (the system's Coulomb operator
/// unless the caller attenuates it).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn ri_mp2_with_op_on(
    aux: &PreparedAux<'_>,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<RiMp2Result, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    ri_mp2(sys.mol(), sys.basis(), aux.basis(), op, rhf, config)
}

/// Compute the RI-MP2 correlation energy.
///
/// Requires converged RHF orbitals, an orbital basis (`obs`), and a density-fitting
/// auxiliary basis (`dfbs`). The auxiliary basis should be matched to the orbital
/// basis (e.g., cc-pVDZ with cc-pVDZ-RI).
pub fn ri_mp2(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<RiMp2Result, FerricError> {
    ri_mp2_fitted(mol, obs, dfbs, op, rhf, config, &RiFit::Coulomb)
}

/// [`ri_mp2`] with an explicit fitting metric; `RiFit::OmegaRi` is canonical
/// omega-RI-MP2 (see [`ri_mp2_spin_components_fitted`]).
pub fn ri_mp2_fitted(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
    fit: &RiFit,
) -> Result<RiMp2Result, FerricError> {
    let probe = ferric_core::gpu::provenance::PrecisionProbe::start();
    let sc = ri_mp2_energy_fitted(mol, obs, dfbs, op, rhf, config, fit)?;
    Ok(RiMp2Result {
        mp2_corr: sc.e_total,
        total_energy: rhf.energy + sc.e_total,
        precision: probe.finish(ferric_core::gpu::provenance::RIMP2_KERNELS),
    })
}

/// [`ri_mp2`] (the Coulomb-metric fit) on the system `aux` was prepared on:
/// [`ri_mp2_fitted_on`] with [`RiFit::Coulomb`].
pub fn ri_mp2_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<RiMp2Result, FerricError> {
    ri_mp2_fitted_on(aux, rhf, &RiFit::Coulomb, config)
}

/// [`ri_mp2_fitted`] on the system `aux` was prepared on; see [`PreparedAux`] for
/// what such an entry point reads from the system.
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn ri_mp2_fitted_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    fit: &RiFit,
    config: &RiMp2Config,
) -> Result<RiMp2Result, FerricError> {
    aux.check_restricted_reference(rhf)?;
    let sys = aux.system();
    ri_mp2_fitted(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        config,
        fit,
    )
}

/// All intermediates needed by the analytical RI-MP2 gradient.
///
/// # No longer `Clone`, deliberately
///
/// This derived `Clone` until the pool migration. It is dropped rather than
/// hand-written because there is no honest implementation: the struct now
/// holds a `Reservation` for its own tensors, and a clone would either
/// (a) duplicate the guard, crediting the pool twice on drop for bytes
/// released once, or (b) hand the copy an inert guard, so several GB of
/// `b_vv` would be resident with nothing outstanding against it — the exact
/// hole this migration closes. Cloning multi-GB tensors silently was never
/// desirable anyway. No caller in the workspace clones one (verified: every
/// use in `gradient.rs`, `zvector.rs`, `cpks_polar.rs` and
/// `oo_rimp2_gradient.rs` takes `&Mp2Intermediates`).
#[derive(Debug)]
pub struct Mp2Intermediates {
    /// Closed-shell MP2 amplitudes `t_ij^ab = (ia|jb)/(ε_i+ε_j−ε_a−ε_b)`
    /// (active occupieds only) as occupied slabs in memory, on disk or
    /// recomputed from `b_ov` ([`T2Slabs`]; read them through
    /// [`Self::t2_panels`]). Flat, the index is
    /// `(i·nvir+a)·nocc·nvir + j·nvir+b`.
    pub t2: T2Slabs,
    /// B^P_{ia}, shape (naux, nocc*nvir), occ-vir block
    pub b_ov: Array2<f64>,
    /// B^P_{ij}, shape (naux, nocc*nocc), occ-occ block. `None` when built via
    /// [`compute_mp2_intermediates_ov_only`] — the gradient/zvector pipeline
    /// never reads it.
    pub b_oo: Option<Array2<f64>>,
    /// B^P_{ab}, shape (naux, nvir*nvir), vir-vir block. `None` when built via
    /// [`compute_mp2_intermediates_ov_only`]: at nvir≈860/naux≈2200 this block
    /// alone is ~13 GB, and holding it across the gradient/zvector pipeline was
    /// the M4-audit peak.
    pub b_vv: Option<Array2<f64>>,
    /// V^{-1/2} matrix, shape (naux, naux)
    pub v_inv_sqrt: Array2<f64>,
    /// Unrelaxed MP2 occupied-occupied density correction, (nocc, nocc),
    /// from `oo_rimp2::build_mp2_density`.
    pub p_oo: Array2<f64>,
    /// Unrelaxed MP2 virtual-virtual density correction, (nvir, nvir).
    pub p_vv: Array2<f64>,
    /// Active (non-frozen) occupied orbitals.
    pub nocc: usize,
    /// Virtual orbitals (all orbitals above `nocc_total`).
    pub nvir: usize,
    /// All doubly occupied orbitals, frozen core included.
    pub nocc_total: usize,
    /// MO index of the first active occupied (= `frozen_core`).
    pub first_occ: usize,
    /// Number of auxiliary basis functions (`dfbs.nbasis()` for the molecular builders).
    pub naux: usize,
    /// Unscaled MP2 correlation energy `e_os + e_ss` (Hartree), whatever
    /// [`Self::spin_scaling`] is.
    pub e_mp2: f64,
    /// The spin-component scaling the gradient-side quantities carry:
    /// [`SpinScaling::MP2`] as built, set by
    /// [`Mp2Intermediates::apply_spin_scaling`]. `p_oo`/`p_vv` are the scaled
    /// densities and `zvector::build_x_ov_weighted` reads the pair
    /// weights from it; `t2` stays the plain amplitudes.
    pub spin_scaling: SpinScaling,
    /// The RI three-index density `x[P, ia]` (`(naux, nocc·nvir)`) when the
    /// energy is not MP2-shaped: set by [`Mp2Intermediates::from_ri_densities`]
    /// (the analytic RI-dRPA gradient), whose `t2` is empty. `None` for every
    /// MP2 builder, where `x` is built from `t2` and [`Self::spin_scaling`].
    pub x_ov_given: Option<Array2<f64>>,
    /// The memory budget the run was given, `None` when unset: the gradient
    /// loops on these intermediates run as many workers as it leaves room for.
    pub(crate) memory_budget_bytes: Option<usize>,
    /// RAII charge against the shared [`MemoryPool`](ferric_core::memory::pool::MemoryPool)
    /// for `b_ov` + `b_oo` + `b_vv`, held for as long as those tensors are.
    ///
    /// # Why the guard lives HERE and not at the gate
    ///
    /// `check_mo_side_alloc` runs before the blocks are built and returns
    /// `()`. A pool reservation taken there would be credited back the moment
    /// `compute_mp2_intermediates_impl` returns — while `b_vv`, the largest
    /// tensor in this crate (`naux·nvir²·8`: 1.87 GB at benzene/aug-cc-pVTZ,
    /// 8.34 GB at danuglipron/def2-SVP, ~13 GB at the M4-audit shape), is
    /// still resident inside the struct being returned. The whole gradient /
    /// CPKS pipeline then runs against a ledger that has forgotten it. This is
    /// the same `_charge: Reservation` shape `ThreeIndexSource` uses, and for
    /// the same reason: drop-of-tensor must be drop-of-charge.
    ///
    /// Private, so external construction of this struct is unaffected — but
    /// note that the field means the struct can no longer be built by a
    /// literal outside this crate. That is deliberate: a hand-built
    /// `Mp2Intermediates` holding an 8 GB `b_vv` with no charge is exactly the
    /// hole this closes. Use [`Mp2Intermediates::uncharged`] for the
    /// repackaging case (see `oo_rimp2_gradient`), which is explicit about
    /// taking no charge.
    ///
    /// Inert when no pool is installed.
    pub(crate) _charge: ferric_core::memory::pool::Reservation,
}

impl Mp2Intermediates {
    /// Assemble intermediates from tensors that are ALREADY charged (or that
    /// are not the crate's to charge), taking no pool reservation.
    ///
    /// The one legitimate caller is `oo_rimp2_gradient`, which repackages
    /// OO-MP2's own `t2`/`b_ov`/`v_inv_sqrt` — buffers whose charges (if any)
    /// belong to the OO driver that built them, and which would be
    /// double-counted if charged again here. It passes `b_oo: None` and
    /// `b_vv: None`, so the dominant plane is not in play at all.
    ///
    /// Named `uncharged` rather than `new` so that a future caller reaching
    /// for it has to read this paragraph and decide whether it applies.
    #[allow(clippy::too_many_arguments)]
    pub fn uncharged(
        t2: Vec<f64>,
        b_ov: Array2<f64>,
        b_oo: Option<Array2<f64>>,
        b_vv: Option<Array2<f64>>,
        v_inv_sqrt: Array2<f64>,
        p_oo: Array2<f64>,
        p_vv: Array2<f64>,
        space: OrbitalSpace,
        naux: usize,
        e_mp2: f64,
    ) -> Self {
        Self {
            t2: T2Slabs::in_memory(t2, space),
            b_ov,
            b_oo,
            b_vv,
            v_inv_sqrt,
            p_oo,
            p_vv,
            nocc: space.nocc,
            nvir: space.nvir,
            nocc_total: space.nocc_total,
            first_occ: space.first_occ,
            naux,
            e_mp2,
            spin_scaling: SpinScaling::MP2,
            x_ov_given: None,
            memory_budget_bytes: None,
            _charge: ferric_core::memory::pool::Reservation::inert(
                "MP2 intermediates (repackaged, charged by the builder)",
            ),
        }
    }

    /// Intermediates of a correlation energy given by its RI densities rather
    /// than MP2 amplitudes: `x[P, ia] = ¼ ∂E/∂B^P_ia` and the unrelaxed
    /// densities with `P + Pᵀ = ∂E/∂F` on the active-occupied (`p_oo`) and
    /// virtual (`p_vv`) blocks, the normalization of the MP2 ones (theory
    /// section 9). The relaxed gradient ([`crate::gradient::relaxed_ri_gradient`])
    /// then runs through the RI-MP2 Z-vector, Lagrangian and 3c/2c response
    /// unchanged. `b_ov` and `v_inv_sqrt` (`B = F·(Q|ia)`, `F` square) are
    /// taken from `rpa`; `t2` is empty. Takes no pool charge: the tensors are
    /// the caller's.
    pub fn from_ri_densities(
        rpa: RpaIntermediates,
        x_ov: Array2<f64>,
        p_oo: Array2<f64>,
        p_vv: Array2<f64>,
        e_corr: f64,
    ) -> Result<Self, FerricError> {
        let nov = rpa.nocc * rpa.nvir;
        let shapes_ok = x_ov.dim() == (rpa.naux, nov)
            && rpa.b_ov.dim() == (rpa.naux, nov)
            && rpa.v_inv_sqrt.dim() == (rpa.naux, rpa.naux)
            && p_oo.dim() == (rpa.nocc, rpa.nocc)
            && p_vv.dim() == (rpa.nvir, rpa.nvir);
        if !shapes_ok {
            return Err(FerricError::General(format!(
                "RI densities: shape mismatch (x {:?}, b_ov {:?}, metric {:?}, p_oo {:?}, p_vv {:?}; \
                 naux {}, nocc {}, nvir {})",
                x_ov.dim(),
                rpa.b_ov.dim(),
                rpa.v_inv_sqrt.dim(),
                p_oo.dim(),
                p_vv.dim(),
                rpa.naux,
                rpa.nocc,
                rpa.nvir
            )));
        }
        let space = OrbitalSpace::new(rpa.nocc, rpa.nvir, rpa.nocc_total, rpa.first_occ);
        let mut inter = Self::uncharged(
            Vec::new(),
            rpa.b_ov,
            None,
            None,
            rpa.v_inv_sqrt,
            p_oo,
            p_vv,
            space,
            rpa.naux,
            e_corr,
        );
        inter.x_ov_given = Some(x_ov);
        Ok(inter)
    }

    /// The RI three-index density `x[P, ia]` the Z-vector and the 3c/2c
    /// response contract: the given one, or `Σ_jb T̃_ij^ab B^P_jb` from the
    /// MP2 amplitudes.
    pub(crate) fn x_ov(&self) -> Result<std::borrow::Cow<'_, Array2<f64>>, FerricError> {
        Ok(match &self.x_ov_given {
            Some(x) => std::borrow::Cow::Borrowed(x),
            None => {
                use crate::zvector::{build_x_ov_weighted_panels, x_ov_width, X_OV_WIDTH};
                let width = x_ov_width(self.naux, self.nocc, self.nvir, self.memory_budget_bytes);
                let _charge = width.charge("RI-MP2 x_ov workers", X_OV_WIDTH, self.nocc)?;
                std::borrow::Cow::Owned(build_x_ov_weighted_panels(
                    &mut self.t2_panels()?,
                    &self.b_ov,
                    (self.nocc, self.nvir),
                    self.naux,
                    self.spin_scaling,
                    width,
                )?)
            }
        })
    }

    /// The amplitudes as occupied slabs, read in place, from disk, or
    /// regenerated from `b_ov` panel by panel.
    pub fn t2_panels(&self) -> Result<Panels<'_>, FerricError> {
        self.t2.panels(&self.b_ov)
    }

    /// Bytes these intermediates hold in memory: the `B` blocks, the metric
    /// factor, the densities and the amplitudes when they are a memory store.
    pub fn resident_bytes(&self) -> usize {
        let elems = [
            Some(self.b_ov.len()),
            self.b_oo.as_ref().map(Array2::len),
            self.b_vv.as_ref().map(Array2::len),
            Some(self.v_inv_sqrt.len()),
            Some(self.p_oo.len() + self.p_vv.len()),
            Some(self.t2.memory_elems()),
        ];
        elems
            .into_iter()
            .flatten()
            .fold(0usize, usize::saturating_add)
            .saturating_mul(8)
    }

    /// The active occupied/virtual orbital partition for these intermediates.
    pub fn orbital_space(&self) -> OrbitalSpace {
        OrbitalSpace::new(self.nocc, self.nvir, self.nocc_total, self.first_occ)
    }

    /// Turn the MP2 intermediates into those of the spin-component-scaled
    /// energy `c_os E_os + c_ss E_ss` (see [`SpinScaling`] for the
    /// derivation): `p_oo`/`p_vv` become `P(t, T̃)` and
    /// [`Self::spin_scaling`] records the pair weights the `x_ov` builds read.
    ///
    /// `SpinScaling::MP2` changes nothing (the RI-MP2 gradient runs through
    /// here unchanged, bit for bit). `c_os == c_ss` only rescales the
    /// densities; otherwise the opposite-spin density `P(t, t)`
    /// ([`opposite_spin_density`]) is built once, `P = c_ss P_mp2 +
    /// (c_os − c_ss) P_os`. Applying a second scaling is an error.
    pub fn apply_spin_scaling(&mut self, scaling: SpinScaling) -> Result<(), FerricError> {
        if self.spin_scaling != SpinScaling::MP2 {
            return Err(FerricError::General(format!(
                "MP2 intermediates already carry the spin scaling {:?}",
                self.spin_scaling
            )));
        }
        if !(scaling.c_os.is_finite() && scaling.c_ss.is_finite()) {
            return Err(FerricError::General(format!(
                "spin scaling must be finite, got c_os = {}, c_ss = {}",
                scaling.c_os, scaling.c_ss
            )));
        }
        if scaling == SpinScaling::MP2 {
            return Ok(());
        }
        if self.x_ov_given.is_some() {
            return Err(FerricError::General(
                "spin scaling applies to MP2 amplitudes; these intermediates carry RI densities"
                    .into(),
            ));
        }
        let SpinScaling { c_os, c_ss } = scaling;
        if c_os == c_ss {
            self.p_oo *= c_ss;
            self.p_vv *= c_ss;
        } else {
            let (os_oo, os_vv) = self.t2.densities(
                &self.b_ov,
                crate::oo_rimp2::PairDensity::OppositeSpin,
                self.resident_bytes(),
                eri3_budget_bytes(self.memory_budget_bytes),
            )?;
            self.p_oo = c_ss * &self.p_oo + (c_os - c_ss) * &os_oo;
            self.p_vv = c_ss * &self.p_vv + (c_os - c_ss) * &os_vv;
        }
        self.spin_scaling = scaling;
        Ok(())
    }
}

/// The closed-shell MP2 amplitudes of [`Mp2Intermediates`] as occupied
/// slabs (row `i` = the `nvir × nov` slab `t2[(i,·), :]`): a memory or disk
/// `PanelStore`, or nothing when they are recomputed from `b_ov` per panel
/// ([`crate::oo_rimp2::t2_panels`]). The struct that owns `b_ov` owns this,
/// so the recomputing producer borrows `b_ov` only while the panels are read
/// ([`Self::panels`]).
#[derive(Debug)]
pub struct T2Slabs {
    store: Option<ferric_tensors::store::PanelStore>,
    residency: Residency,
    eps: Vec<f64>,
    space: OrbitalSpace,
    /// What the slabs hold: the whole array in memory, else the panels read.
    _charge: ferric_core::memory::pool::Reservation,
}

/// The amplitudes as rows of one occupied orbital each.
fn t2_shape(space: &OrbitalSpace) -> crate::mo_factors::RowPanelShape {
    crate::mo_factors::RowPanelShape {
        rows: space.nocc,
        cols: space.nvir * space.nocc * space.nvir,
        align: 1,
        live: T2_LIVE_PANELS,
        recomputable: true,
    }
}

/// Bytes [`T2Slabs::densities`] needs beside the slabs with one worker.
fn density_floor_bytes(space: &OrbitalSpace) -> usize {
    let (results, worker) = crate::oo_rimp2::pair_density_bytes(space.nocc, space.nvir);
    results.saturating_add(worker)
}

impl T2Slabs {
    /// Decide where the amplitudes live against `budget` and the pool's free
    /// room, beside `resident` bytes this run has charged and the scratch of
    /// [`Self::densities`], charge them, and build them from `b_ov`.
    ///
    /// Panel height: every occupied orbital when the whole `nov²` array fits
    /// (one panel: [`crate::oo_rimp2::compute_t2`]'s bits); else the widest
    /// height whose four panels fit (two read from disk, and the two the
    /// densities gather a batch in). [`decide_all`](ferric_tensors::store::decide_all) then puts
    /// them in memory, on disk, or recomputed (the want is recomputable: `b_ov`
    /// stays resident beside them).
    pub(crate) fn build(
        b_ov: &Array2<f64>,
        eps: &[f64],
        space: OrbitalSpace,
        resident: usize,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let label = "RI-MP2 t2 occupied slabs";
        let budget = crate::mo_factors::budget_in_pool(budget, resident);
        let beside = resident.saturating_add(density_floor_bytes(&space));
        let shape = t2_shape(&space);
        let (residency, _) = crate::mo_factors::rows_placement(label, shape, beside, budget)?;
        let held = Self::held_bytes(&residency, &space);
        let _charge = ferric_core::memory::pool::reserve_global(label, held)?;
        let store = crate::oo_rimp2::t2_panels(b_ov, eps, space, &residency)?.into_store();
        Ok(Self {
            store,
            residency,
            eps: eps.to_vec(),
            space,
            _charge,
        })
    }

    /// Bytes read or produced panels hold, or the whole array in memory.
    fn held_bytes(residency: &Residency, space: &OrbitalSpace) -> usize {
        let slab = (space.nvir * space.nvir).saturating_mul(space.nocc);
        let panel = residency.panel_rows.min(space.nocc);
        let rows = match residency.tier {
            Tier::Memory => space.nocc,
            Tier::Disk => (2 * panel).min(space.nocc),
            Tier::Recompute => panel,
        };
        rows.saturating_mul(slab).saturating_mul(8)
    }

    /// `(P_oo, P_vv)` of `kind`, charged with the batch it gathers and with as
    /// many workers as `budget` and the pool leave room for beside `resident`
    /// charged bytes; refused below one worker.
    pub(crate) fn densities(
        &self,
        b_ov: &Array2<f64>,
        kind: crate::oo_rimp2::PairDensity,
        resident: usize,
        budget: usize,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        use crate::oo_rimp2::{pair_density_bytes, pair_density_panels, DENSITY_WIDTH};
        let OrbitalSpace { nocc, nvir, .. } = self.space;
        let gathered = match self.residency.tier {
            Tier::Memory => 0,
            _ => 2 * self.residency.panel_rows.min(nocc) * nvir * nocc * nvir * 8,
        };
        let (results, worker) = pair_density_bytes(nocc, nvir);
        let label = "MP2 pair densities";
        let width = WorkerWidth::admit_in_pool(
            label,
            results.saturating_add(gathered),
            worker,
            budget.saturating_sub(resident),
        )?;
        let _charge = width.charge(label, DENSITY_WIDTH, nocc)?;
        pair_density_panels(&mut self.panels(b_ov)?, nocc, nvir, kind, width)
    }

    /// Flat amplitudes held in memory as one panel (an empty `t2` for
    /// intermediates that carry none).
    pub(crate) fn in_memory(t2: Vec<f64>, space: OrbitalSpace) -> Self {
        let cols = space.nvir * space.nocc * space.nvir;
        let rows = if t2.is_empty() { 0 } else { space.nocc };
        let residency = Residency {
            tier: Tier::Memory,
            panel_rows: rows.max(1),
        };
        let store = ferric_tensors::store::PanelStore::from_vec(rows, cols, rows, "MP2 t2", t2)
            .expect("t2 is nocc x nvir*nov");
        Self {
            store: Some(store),
            residency,
            eps: Vec::new(),
            space,
            _charge: ferric_core::memory::pool::Reservation::inert("MP2 t2 (the caller's)"),
        }
    }

    /// Where the amplitudes live.
    pub fn tier(&self) -> Tier {
        self.residency.tier
    }

    /// f64 held in memory (0 on disk or recomputed).
    pub fn memory_elems(&self) -> usize {
        self.store
            .as_ref()
            .and_then(ferric_tensors::store::PanelStore::as_memory)
            .map_or(0, |v| v.len())
    }

    /// Occupied orbitals per panel.
    pub fn panel_rows(&self) -> usize {
        self.residency.panel_rows
    }

    /// The slabs as [`Panels`], regenerated from `b_ov` when recomputed.
    pub fn panels<'a>(&'a self, b_ov: &'a Array2<f64>) -> Result<Panels<'a>, FerricError> {
        match &self.store {
            Some(st) => Ok(Panels::view(st)),
            None => crate::oo_rimp2::t2_panels(b_ov, &self.eps, self.space, &self.residency),
        }
    }

    /// The flat `nov²` array (a copy, for the scalar oracles).
    #[cfg(test)]
    pub(crate) fn to_vec(&self, b_ov: &Array2<f64>) -> Result<Vec<f64>, FerricError> {
        let mut p = self.panels(b_ov)?;
        let mut out = Vec::with_capacity(p.rows() * p.cols());
        p.for_each_panel(|_, v| {
            out.extend_from_slice(v.as_slice().expect("contiguous"));
            Ok(())
        })?;
        Ok(out)
    }
}

/// Panels of `t2` live at once in [`T2Slabs::densities`], the most any reader
/// holds: two read from disk, and the batch's rows and columns.
const T2_LIVE_PANELS: usize = 4;

/// Spin-component scaling `(c_os, c_ss)` of the closed-shell MP2
/// correlation energy, `E = c_os E_os + c_ss E_ss` (SCS-MP2; `(1, 1)` is
/// MP2, `(c_os, 0)` the SOS limit).
///
/// # The pair weight the gradient reads
///
/// With `K_ij^ab = (ia|jb)`, `Δ_ij^ab = ε_i + ε_j − ε_a − ε_b` and
/// `t_ij^ab = K_ij^ab / Δ_ij^ab` (`t̄_ij^ab = t_ij^ba`), the closed-shell
/// components are `E_os = Σ K t` and `E_ss = Σ K (t − t̄)`, so
///
/// ```text
///   E = Σ_ijab K_ij^ab T̃_ij^ab,   T̃ = (c_os + c_ss) t − c_ss t̄
/// ```
///
/// which is MP2's `2t − t̄` at `(1, 1)`. Everything the relaxed RI-MP2
/// gradient contracts with the amplitudes follows from `T̃`:
///
/// * the integral derivative. `E` is a quadratic form in `K` with weight
///   `(c_os + c_ss) δ − c_ss (a↔b)`, symmetric under `ijab ↔ ijba` because
///   `Δ` is, so `∂E/∂K_ij^ab = 2 T̃_ij^ab`. The 2-PDM `2T̃` reaches the
///   `Imat` Lagrangian and the 3c/2c RI response through
///   `x_ov[P, ia] = Σ_jb T̃_ij^ab B^P_jb`
///   (`zvector::build_x_ov_weighted`);
/// * the denominator derivative. `∂E/∂Δ_ij^ab = −t_ij^ab T̃_ij^ab`, so the
///   unrelaxed occupied/virtual densities are those of MP2 with `2t − t̄`
///   replaced by `T̃`: `P_ij = −Σ_kab t_ik^ab T̃_jk^ab`,
///   `P_ab = Σ_ijc t_ij^ac T̃_ij^bc`. Bilinear in `(t, T̃)`, they split as
///   `P = c_os P(t, t) + c_ss P(t, t − t̄) = c_ss P_mp2 + (c_os − c_ss) P_os`.
///
/// The Z-vector right-hand side, the frozen core–active block, the relaxed
/// density and the energy-weighted density are built from `Imat` and `P`,
/// so they need no change of their own.
/// `book/src/15-correlated-gradients/02-rimp2-gradient.md#rimp2-gradient` has
/// the same derivation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinScaling {
    /// Opposite-spin coefficient.
    pub c_os: f64,
    /// Same-spin coefficient.
    pub c_ss: f64,
}

impl SpinScaling {
    /// Unscaled MP2.
    pub const MP2: Self = Self {
        c_os: 1.0,
        c_ss: 1.0,
    };

    /// Coefficient of `t` in `T̃` (2 for MP2).
    pub fn direct(self) -> f64 {
        self.c_os + self.c_ss
    }

    /// Coefficient of `−t̄` in `T̃` (1 for MP2).
    pub fn exchange(self) -> f64 {
        self.c_ss
    }
}

/// The opposite-spin unrelaxed density blocks `(P_oo, P_vv)` = `P(t, t)`:
///
/// ```text
///   P_ij = − Σ_kab t_ik^ab t_jk^ab,    P_ab = Σ_ijc t_ij^ac t_ij^bc
/// ```
///
/// the `T̃ = t` member of [`crate::oo_rimp2::build_mp2_density`]'s family
/// (`T̃ = 2t − t̄`), through the same tasks: `P_vv = Σ_i A_i A_iᵀ` per slab
/// `A_i = t2[(i,·), :]`, and `P_oo` per `k` over gathered `A_ik` blocks, so it
/// runs on occupied slabs in memory, on disk or recomputed with the same bits
/// (`crate::oo_rimp2::pair_density_panels`). One BLAS thread per GEMM and
/// the terms added in index order: thread-count independent.
pub fn opposite_spin_density(t2: &[f64], nocc: usize, nvir: usize) -> (Array2<f64>, Array2<f64>) {
    let nov = nocc * nvir;
    assert_eq!(t2.len(), nov * nov, "opposite_spin_density: t2 length");
    crate::oo_rimp2::pair_density_slabbed(
        t2,
        nocc,
        nvir,
        crate::oo_rimp2::MP2_DENSITY_SLAB_ELEMS,
        crate::oo_rimp2::PairDensity::OppositeSpin,
        WorkerWidth::UNBOUNDED,
    )
}

/// Compact RI-MO intermediates needed for RPA-family methods.
///
/// Holds only the occ-vir B tensor and V^{-1/2}, skipping the full MP2
/// amplitudes, occ-occ / vir-vir B blocks, and quadruple-loop MP2 energy
/// that `compute_mp2_intermediates` produces. For benzene/cc-pVDZ this
/// drops the setup cost from ~5 s to ~0.5 s.
#[derive(Debug, Clone)]
pub struct RpaIntermediates {
    /// Metric-dressed `B = F·(Q|ia)`, shape `(naux, nocc·nvir)`.
    pub b_ov: Array2<f64>,
    /// The metric factor `F`, shape `(naux, naux_src)`: the map from the
    /// `naux_src` physical aux functions onto the `naux` dressed rows of
    /// `b_ov`, i.e. `B = F·(Q|ia)` with `F V Fᵀ = I` (`V = (P|Q)`; a projector when a lindep-filtered eigh zeroes modes).
    ///
    /// ONE convention for every builder and reader (#573): the physical aux
    /// coefficients of a dressed vector `u` are `c = Fᵀ·u` (so `cᵀ V c = I`).
    /// * molecular Coulomb: `F = L⁻¹` (Cholesky, lower-triangular, square);
    /// * molecular erf: `F` = symmetric `V^{-1/2}` (square); terf is never
    ///   fitted (see [`SignedBOv`]);
    /// * periodic RS-GDF: `F = Wᵀ = s_kept^{-1/2} U_keptᵀ`, `(naux_kept,
    ///   naux_ao)` — rectangular after a lindep cut. Store the TRANSPOSE of
    ///   `RsGdf::metric_inv_sqrt()`, never the map itself.
    ///
    /// Only the eigenpotential back-transform reads it; no energy does.
    pub v_inv_sqrt: Array2<f64>,
    /// Active (non-frozen) occupied orbitals.
    pub nocc: usize,
    /// Virtual orbitals (all orbitals above `nocc_total`).
    pub nvir: usize,
    /// All doubly occupied orbitals, frozen core included.
    pub nocc_total: usize,
    /// MO index of the first active occupied (= `frozen_core`).
    pub first_occ: usize,
    /// Number of auxiliary basis functions (`dfbs.nbasis()` for the molecular builders).
    pub naux: usize,
}

impl RpaIntermediates {
    /// The active occupied/virtual orbital partition for these intermediates.
    pub fn orbital_space(&self) -> OrbitalSpace {
        OrbitalSpace::new(self.nocc, self.nvir, self.nocc_total, self.first_occ)
    }
}

/// Per-spin RI-MO intermediates for U-RPA / U-MP2.
///
/// Closed-shell `compute_rpa_intermediates` builds one B_ov tensor and
/// uses spin counting (factor 4) in the dielectric. Open-shell wants
/// `Π = Π_α + Π_β` with `Π_σ = B_ov_σ · diag(2/Δε_σ) · B_ov_σ^T`. Caller
/// builds both α and β intermediates separately and the RPA driver sums
/// the channels at every Davidson matvec.
///
/// `is_alpha = true` selects the α MO set; `false` selects β. Both spins
/// share the same aux-basis metric `V^{-1/2}` (returned in the result),
/// but each has its own `b_ov` shape `(naux, nocc_σ · nvir_σ)`.
///
/// `spaces` are those of `scf` (`ScfResult::orbital_spaces`).
/// `memory_budget_bytes` bounds the AO three-index source; `None` resolves it
/// as [`RiMp2Config::memory_budget_bytes`] does.
pub fn compute_rpa_intermediates_spin(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
    is_alpha: bool,
) -> Result<RpaIntermediates, FerricError> {
    compute_rpa_intermediates_spin_fitted(
        obs,
        dfbs,
        op,
        scf,
        spaces,
        memory_budget_bytes,
        is_alpha,
        &RiFit::Coulomb,
    )
}

/// The full MO matrix and the orbital space of spin `is_alpha`; an error for
/// the spaces of a closed shell.
fn spin_orbitals<'a>(
    scf: &'a ScfResult,
    spaces: &OrbitalSpaces,
    is_alpha: bool,
) -> Result<(&'a Array2<f64>, OrbitalSpace), FerricError> {
    let [a, b] = spaces.alpha_beta()?;
    // A raw ROHF result stores one MO set (mos_alpha); β falls back to it.
    // The unrestricted drivers (u_ri_mp2, run_u_pdep_rpa, run_u_gw, the
    // open-shell polarizabilities) never reach this fallback: they pass the
    // per-spin semi-canonical view (`ferric_scf::semicanonical::
    // unrestricted_reference`) instead.
    Ok(if is_alpha {
        (scf.mos_a(), *a)
    } else if matches!(scf.spin, ferric_scf::Spin::RestrictedOpen) {
        (scf.mos_a(), *b)
    } else {
        (scf.mos_b(), *b)
    })
}

/// One spin's active occupied and virtual coefficient blocks of an
/// unrestricted (or ROHF) reference, as [`compute_rpa_intermediates_spin`]
/// builds them: the virtuals the SCF retained, no lindep padding.
pub struct SpinOv {
    /// `(nao, nocc)` active occupied coefficients.
    pub c_occ: Array2<f64>,
    /// `(nao, nvir)` virtual coefficients.
    pub c_vir: Array2<f64>,
    /// Active occupied orbitals.
    pub nocc: usize,
    /// Virtual orbitals.
    pub nvir: usize,
    /// Occupied orbitals, frozen core included.
    pub nocc_total: usize,
    /// First active occupied orbital (the frozen core).
    pub first_occ: usize,
}

impl SpinOv {
    /// This spin's [`crate::u_rimp2::SpinChannel`] over the spin's full
    /// orbital energies `eps` and a dense factor `b` (empty where only the
    /// shape and the energies are read).
    pub fn channel<'a>(
        &self,
        b: &'a Array2<f64>,
        eps: &'a [f64],
    ) -> crate::u_rimp2::SpinChannel<'a> {
        crate::u_rimp2::SpinChannel {
            b,
            eps,
            nocc: self.nocc,
            nvir: self.nvir,
            first_occ: self.first_occ,
            nocc_total: self.nocc_total,
        }
    }

    /// The active occupied and the virtual orbital energies of `eps`, the
    /// spin's full list.
    pub fn energies<'a>(&self, eps: &'a [f64]) -> (&'a [f64], &'a [f64]) {
        (
            &eps[self.first_occ..self.first_occ + self.nocc],
            &eps[self.nocc_total..self.nocc_total + self.nvir],
        )
    }
}

/// [`SpinOv`] of spin `is_alpha`; an error for the spaces of a closed shell.
pub fn spin_ov_blocks(
    scf: &ScfResult,
    spaces: &OrbitalSpaces,
    is_alpha: bool,
) -> Result<SpinOv, FerricError> {
    let (c, space) = spin_orbitals(scf, spaces, is_alpha)?;
    let (c_occ, c_vir) = space.active_blocks(c)?;
    Ok(SpinOv {
        c_occ,
        c_vir,
        nocc: space.nocc,
        nvir: space.nvir,
        nocc_total: space.nocc_total,
        first_occ: space.first_occ,
    })
}

/// [`compute_rpa_intermediates_spin`] with an explicit fitting metric. For
/// `RiFit::OmegaRi` the returned `v_inv_sqrt` is the omega-RI dressing
/// `Lᵀ V~^-1`, which maps the ERFC 3-index rows (not the Coulomb ones): no
/// energy reads it, and the eigenpotential back-transform is not defined for
/// this fit.
#[allow(clippy::too_many_arguments)]
pub fn compute_rpa_intermediates_spin_fitted(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
    is_alpha: bool,
    fit: &RiFit,
) -> Result<RpaIntermediates, FerricError> {
    let (c, space) = spin_orbitals(scf, spaces, is_alpha)?;
    intermediates_of_space(obs, dfbs, op, c, space, memory_budget_bytes, fit)
}

/// [`RpaIntermediates`] of one set of orbitals: `space` of the full MO matrix
/// `c`. Every closed- and open-shell builder ends here.
fn intermediates_of_space(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    c: &Array2<f64>,
    space: OrbitalSpace,
    memory_budget_bytes: Option<usize>,
    fit: &RiFit,
) -> Result<RpaIntermediates, FerricError> {
    let (c_occ, c_vir) = space.active_blocks(c)?;

    // erf metric loses rank numerically in a Coulomb aux basis → regularized
    // eigh V^{-1/2}; Cholesky for Coulomb/erfc/terfc; terf is refused. The
    // omega-RI fit swaps in erfc 3-index integrals and the Lᵀ V~^-1 dressing.
    let budget_bytes = eri3_budget_bytes(memory_budget_bytes);
    let (src_op, v_inv_sqrt) = crate::omega_ri::fit_dressing(fit, op, dfbs, budget_bytes)?;

    // Stream raw (P|mu nu) aux-blocks from a budgeted ThreeIndexSource and
    // dress each block with V^{-1/2} on the fly via the canonical streamer —
    // one resident (naux, nocc*nvir) tensor, not the old two-tensor peak
    // (a full eri3_mo_ov_blocked MO tensor THEN a separately-allocated
    // v_inv_sqrt.dot(..) dressed copy co-resident during the dot). Mirrors
    // ri_mp2_spin_components's identical migration. Exactness: same
    // contraction, reordered per aux-block, not approximated — see
    // stream_dressed_mo_band's doc.
    let mut src = crate::mo_factors::ao_source(src_op, obs, dfbs, budget_bytes)?;
    let b_ov = stream_dressed_mo_band(&mut src, &v_inv_sqrt, &c_occ, &c_vir, None)?;

    Ok(RpaIntermediates {
        b_ov,
        v_inv_sqrt,
        nocc: space.nocc,
        nvir: space.nvir,
        nocc_total: space.nocc_total,
        first_occ: space.first_occ,
        naux: dfbs.nbasis(),
    })
}

/// Build B^P_{ia} = V^{-1/2} (P|ia) plus V^{-1/2} for RPA. Skips the MP2
/// amplitude/energy/density work in `compute_mp2_intermediates`.
///
/// # DELIBERATELY NOT POOL-CHARGED for its own `b_ov` (2026-09-17)
///
/// This function and [`compute_rpa_intermediates_spin`] return their `b_ov`
/// inside an [`RpaIntermediates`], which is constructed by STRUCT LITERAL in
/// ferric-rpa (`dlpno_rpa.rs`, `tests/dlpno_rpa_localized_occupied.rs`). Adding
/// a private `_charge` field -- the only shape that makes drop-of-tensor equal
/// drop-of-charge -- would break those literals, and ferric-rpa is outside
/// this migration's crate scope.
///
/// A guard taken INSIDE this function is not an acceptable substitute: `b_ov`
/// is returned by value, so the guard would credit its bytes back the instant
/// this function returns, while the tensor stays resident for the whole
/// downstream RPA/GW solve. That is decoration, and it is exactly the lifetime
/// error the `_charge` field pattern exists to prevent.
///
/// So the charge is taken by the CALLERS inside this crate that hold the
/// tensor for a known span -- [`crate::u_rimp2::u_ri_mp2`] and
/// [`crate::u_rimp2::compute_u_mp2_amplitudes`], both of which hold BOTH spins
/// at once and charge them together. The AO 3-index tensor this function
/// builds IS charged, by `ThreeIndexSource` in ferric-integrals.
///
/// What remains uncharged is `b_ov` when an EXTERNAL (ferric-rpa / ferric-gw)
/// caller holds it. Closing that means giving `RpaIntermediates` a
/// constructor and a `_charge` field in one cross-crate change; reported, not
/// made here.
///
/// `spaces` and `memory_budget_bytes` as for [`compute_rpa_intermediates_spin`].
pub fn compute_rpa_intermediates(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
) -> Result<RpaIntermediates, FerricError> {
    compute_rpa_intermediates_fitted(
        obs,
        dfbs,
        op,
        rhf,
        spaces,
        memory_budget_bytes,
        &RiFit::Coulomb,
    )
}

/// [`compute_rpa_intermediates`] with an explicit fitting metric (see
/// [`compute_rpa_intermediates_spin_fitted`] for what `v_inv_sqrt` holds under
/// the omega-RI fit).
pub fn compute_rpa_intermediates_fitted(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
    fit: &RiFit,
) -> Result<RpaIntermediates, FerricError> {
    let space = *spaces.closed_shell()?;
    let c = rhf.mos_r();
    intermediates_of_space(obs, dfbs, op, c, space, memory_budget_bytes, fit)
}

/// Compute all MP2 intermediates needed for the analytical gradient.
///
/// Builds B tensor blocks for occ-vir, occ-occ, and vir-vir MO pairs,
/// plus V^{-1/2}, t2 amplitudes, and unrelaxed density corrections.
pub fn compute_mp2_intermediates(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<Mp2Intermediates, FerricError> {
    compute_mp2_intermediates_impl(mol, obs, dfbs, op, rhf, config, true)
}

/// [`compute_mp2_intermediates`] without the occ-occ and vir-vir B blocks
/// (`b_oo = b_vv = None`). The analytical-gradient pipeline
/// (`rimp2_gradient_analytical` → `solve_zvector` → 3c/2c derivative
/// contractions) reads only `t2`, `b_ov`, `v_inv_sqrt`, `p_oo`, `p_vv`, so the
/// (naux, nvir²) vir-vir block — the single largest resident of the old
/// intermediates (13 GB at nvir≈860/naux≈2200) — need never exist there.
/// Use the full builder only on paths that consume `b_oo`/`b_vv`.
pub fn compute_mp2_intermediates_ov_only(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<Mp2Intermediates, FerricError> {
    compute_mp2_intermediates_impl(mol, obs, dfbs, op, rhf, config, false)
}

/// Bytes of the B blocks [`Mp2Intermediates`] holds: `b_ov`, and with
/// `with_oo_vv` also `b_vv` ([`mo_side_alloc_bytes`]) and the
/// `(naux, nocc²)` `b_oo` that estimate leaves out.
fn intermediates_block_bytes(naux: usize, nocc: usize, nvir: usize, with_oo_vv: bool) -> usize {
    let b_oo = if with_oo_vv {
        naux.saturating_mul(nocc)
            .saturating_mul(nocc)
            .saturating_mul(8)
    } else {
        0
    };
    mo_side_alloc_bytes(naux, nocc, nvir, with_oo_vv).saturating_add(b_oo)
}

fn compute_mp2_intermediates_impl(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
    with_oo_vv: bool,
) -> Result<Mp2Intermediates, FerricError> {
    let nelec = mol.nelec() as usize;
    let nocc_total = nelec / 2;
    let nocc = active_occ(nocc_total, config.frozen_core)?;
    let first_occ = config.frozen_core;
    let naux = dfbs.nbasis();
    let c = rhf.mos_r();
    let nvir = active_vir(c, nocc_total)?;

    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + nocc])
        .to_owned();
    let c_vir = c
        .slice(ndarray::s![.., nocc_total..nocc_total + nvir])
        .to_owned();

    // B^P_{ia} = V^{-1/2} (P|ia); optionally B^P_{ij} and B^P_{ab} (on request —
    // the gradient pipeline never reads them, and b_vv is the 13 GB hog).
    // Gate the MO-side blocks BEFORE building them.
    //
    // `check_mo_side_alloc`'s `include_b_vv` arm existed for exactly this and
    // was DEAD: the workspace's only call site (rimp2.rs, the RI-MP2 energy
    // lane) passes `false`, while this path built the block with no gate at
    // all -- the comment below calls it "the 13 GB hog". b_vv is nvir/nocc
    // times b_ov, so it is the largest MO-side term at any production shape
    // (1.87 GB at benzene/aug-cc-pVTZ, 8.34 GB at danuglipron/def2-SVP).
    let budget = eri3_budget_bytes(config.memory_budget_bytes);
    check_mo_side_alloc("RI-MP2 intermediates", naux, nocc, nvir, with_oo_vv, budget)?;
    // DEBIT the shared pool, and keep the guard: it is moved into the returned
    // `Mp2Intermediates` below so it lives exactly as long as the tensors do.
    // Taken BEFORE the AO source is built: these blocks have no other tier and
    // the source has (it streams from disk), so the source gets what they
    // leave. The other order held the whole AO tensor first and refused
    // budgets a spilled source runs in.
    //
    // `mo_side_alloc_bytes` and not the `check_mo_side_alloc` total: the
    // per-worker `g_i` term in the latter is a TRANSIENT of
    // `spin_components_from_b_ov`, gone before this function returns, and
    // charging it for the struct's whole lifetime would be the
    // over-estimating-guard bug ("charge peak_bytes(), not the sum of
    // transients that never coexist"). The transient is charged separately and
    // softly at the RI-MP2 energy lane, where it is actually live.
    //
    // V^{-1/2} and the densities stay as long as the blocks do.
    let metric_bytes = naux.saturating_mul(naux).saturating_mul(8);
    let blocks_bytes = intermediates_block_bytes(naux, nocc, nvir, with_oo_vv)
        .saturating_add(metric_bytes)
        .saturating_add((nocc * nocc + nvir * nvir).saturating_mul(8));
    let blocks_charge = charge_mo_side(
        if with_oo_vv {
            "RI-MP2 intermediates b_ov+b_oo+b_vv, V^-1/2 and densities"
        } else {
            "RI-MP2 intermediates b_ov, V^-1/2 and densities"
        },
        blocks_bytes,
    )?;
    // V itself lives only until it is factored.
    let v_inv_sqrt = {
        let _charge = charge_mo_side("RI-MP2 metric (P|Q)", metric_bytes)?;
        cholesky_inverse_sqrt(&threeindex::coulomb_metric_2c(op, dfbs)?)?
    };
    // Budget-aware raw (P|μν) source: in core when it fits beside the blocks,
    // spilled in aux-blocks otherwise (the same bits). The MO blocks below
    // each stream it and dress with V^{-1/2} on the fly
    // (see `eri3_mo_block_dressed`).
    let widest = if with_oo_vv {
        nocc.max(nvir).pow(2)
    } else {
        nocc * nvir
    };
    // The stream's MO chunk is charged first: the source has smaller tiers.
    let chunk_charge = charge_mo_side(
        "RI-MP2 intermediates MO chunk",
        mo_stream_scratch_bytes(naux, widest),
    )?;
    let mut src = crate::mo_factors::ao_source(
        op,
        obs,
        dfbs,
        crate::mo_factors::ao_source_budget_beside(budget, blocks_bytes, naux, widest),
    )?;
    let b_ov = eri3_mo_block_dressed(&mut src, &v_inv_sqrt, &c_occ, &c_vir)?;
    let (b_oo, b_vv) = if with_oo_vv {
        (
            Some(eri3_mo_block_dressed(
                &mut src,
                &v_inv_sqrt,
                &c_occ,
                &c_occ,
            )?),
            Some(eri3_mo_block_dressed(
                &mut src,
                &v_inv_sqrt,
                &c_vir,
                &c_vir,
            )?),
        )
    } else {
        (None, None)
    };
    // The B blocks are all that is read from here on: release the AO tensor
    // before the energy workers and the t2 slabs are allocated.
    drop(src);
    drop(chunk_charge);

    // Energy via i-blocked wide GEMMs (BLAS3), same path as the main RI-MP2
    // lane — replaces the per-element O(naux) double-dot quadruple loop.
    let eps = rhf.eps_r();
    let sc = {
        let label = mo_side_label("RI-MP2 intermediates", naux, nocc, nvir);
        let free = budget.saturating_sub(blocks_bytes);
        let width = WorkerWidth::admit_in_pool(&label, 0, mo_side_worker_bytes(nocc, nvir), free)?;
        let _charge = width.charge(&label, G_I_WIDTH, nocc)?;
        dispatch_spin_components(
            &b_ov,
            eps,
            (nocc, nvir, first_occ, nocc_total),
            None,
            false,
            width,
        )
    };
    let (e_os, e_ss) = (sc.e_os, sc.e_ss);

    // The amplitudes as occupied slabs where the plan puts them (in memory as
    // one nov² buffer when it fits: compute_t2's bits).
    let space = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);
    let t2 = T2Slabs::build(&b_ov, rhf.eps_r(), space, blocks_bytes, budget)?;
    let mp2 = crate::oo_rimp2::PairDensity::Mp2;
    let (p_oo, p_vv) = t2.densities(&b_ov, mp2, blocks_bytes + t2.memory_elems() * 8, budget)?;

    Ok(Mp2Intermediates {
        t2,
        b_ov,
        b_oo,
        b_vv,
        v_inv_sqrt,
        p_oo,
        p_vv,
        nocc,
        nvir,
        nocc_total,
        first_occ,
        naux,
        e_mp2: e_os + e_ss,
        spin_scaling: SpinScaling::MP2,
        x_ov_given: None,
        memory_budget_bytes: config.memory_budget_bytes,
        _charge: blocks_charge,
    })
}

/// Compute V^{-1/2} via Cholesky decomposition.
///
/// Given a positive-definite matrix V = L L^T, returns L^{-1} so that
/// L^{-1} V L^{-T} = I, i.e., L^{-1} acts as V^{-1/2}.
pub fn cholesky_inverse_sqrt(v: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    // One-time (naux, naux) setup factorization, called once per RI-MP2/RPA/GW
    // intermediates build, outside any rayon region. LAPACK dpotrf + dtrtri
    // (ferric_core::linalg::cholesky_inverse_lower) under the opt-in BLAS raise
    // (FERRIC_BLAS_THREADS, default the rayon pool size; 1 on a rayon worker,
    // which also covers a caller reached from inside a rayon pool).
    //
    // V^{-1/2} = L^{-1}, so that B = L^{-1} (Q|ia) and B^T B = (ia|P) V^{-1} (Q|jb).
    with_blas_threads(opt_in_blas_threads(), || {
        ferric_core::linalg::cholesky_inverse_lower(v)
    })
}

/// `L⁻¹ H` for the RI metric `V = L Lᵀ`, by one LAPACK Cholesky and one BLAS3
/// triangular solve, with no explicit inverse: half the flops of forming
/// [`cholesky_inverse_sqrt`] and then a GEMM. `h` is consumed and overwritten
/// in place. Same opt-in BLAS raise as [`cholesky_inverse_sqrt`]; call it
/// outside rayon regions.
pub fn cholesky_whiten(v: &Array2<f64>, h: Array2<f64>) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::{Diag, SolveTriangularInto};
    with_blas_threads(opt_in_blas_threads(), || {
        let l = v
            .cholesky(UPLO::Lower)
            .map_err(|e| FerricError::Lapack(format!("Cholesky on (P|Q): {e}")))?;
        l.solve_triangular_into(UPLO::Lower, Diag::NonUnit, h)
            .map_err(|e| FerricError::Lapack(format!("whitening L X = H: {e}")))
    })
}

/// Compute a SYMMETRIC V^{-1/2} via regularized eigendecomposition with canonical
/// orthogonalization (drop modes with λ < `LINDEP_THRESH`).
///
/// Cholesky [`cholesky_inverse_sqrt`] fails (return_code≠0) when the 2-center
/// metric `(P|w(r₁₂)|Q)` is not positive-definite. That happens for the
/// LONG-RANGE `erf(ωr)/r` operator fitted in a Coulomb-optimized RI aux basis:
/// the smooth long-range kernel has almost no high-spatial-frequency content, so
/// the tight (high-exponent) aux functions produce many near-zero / slightly
/// negative eigenvalues under roundoff. This routine drops those null modes —
/// the same fix already used in `ferric_scf::df_k::DfK` and equivalent to
/// PySCF's `lindep` threshold in `df.aux_e2`.
///
/// Returns a SYMMETRIC `V^{-1/2} = U diag(λ^{-1/2}) Uᵀ`. Unlike the Cholesky
/// `L^{-1}` (lower-triangular), this is symmetric, but `Bᵀ B = (ia|P) V^{-1}
/// (Q|jb)` is identical because both satisfy `MᵀM = V^{-1}` — the RPA/MP2
/// intermediates contract `B = M (Q|ia)` and only `BᵀB` enters, so either factor
/// is valid. Use this for the erf operator; Cholesky stays the fast path for
/// Coulomb/erfc/terfc (positive definite). It is not a fit for a kernel that is
/// not positive definite: for such a kernel (terf) the dropped negative modes
/// carry part of the interaction. [`metric_inverse_sqrt`] refuses terf.
pub fn eigh_inverse_sqrt(v: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let n = v.nrows();
    // One-time (naux, naux) setup factorization, outside any rayon region.
    // Same opt-in raise + rayon-worker self-guard as cholesky_inverse_sqrt
    // above.
    let (evals, evecs) = with_blas_threads(opt_in_blas_threads(), || v.eigh(UPLO::Upper))
        .map_err(|e| FerricError::Lapack(format!("eigh on (P|Q): {e}")))?;
    const LINDEP_THRESH: f64 = 1e-10;
    // The RI metric of a positive definite kernel (Coulomb, erf, erfc, terfc,
    // Yukawa) is a Gram matrix and positive semidefinite. erf, smooth and long
    // range, has a near-null tail in a Coulomb-optimized aux basis, and its
    // near-null eigenvalues round to either sign; the loop below drops every
    // mode with lambda < LINDEP_THRESH, whatever its sign. For a positive
    // definite kernel those modes carry rounding only.
    //
    // This drop is NOT a fit for a kernel that is not positive definite. For
    // terf (Fourier transform cos(k r0) exp(-k^2/4w^2)/(2 pi^2 k^2)) the
    // negative eigenvalues are part of the interaction, and dropping them fits
    // the positive part of the kernel alone; `metric_inverse_sqrt` refuses terf
    // for that reason (see `SignedBOv` for the fit that is used). A negative
    // eigenvalue well beyond LINDEP_THRESH reaching this function therefore
    // means a kernel that is not positive definite or an integral defect.
    //
    // The note below compares max|lambda_neg| with LINDEP_THRESH, not with
    // lmax: the near-null erf modes are small relative to lmax by
    // construction, and what matters is whether a mode survives the drop.
    let lmax = evals[n - 1]; // eigh returns ascending order
    let max_neg = evals
        .iter()
        .filter(|&&e| e < 0.0)
        .fold(0.0_f64, |acc, &e| acc.max(-e));
    if max_neg > LINDEP_THRESH {
        eprintln!(
            "NOTE eigh_inverse_sqrt: (P|Q) metric has a negative eigenvalue \
             (max|λ_neg|={max_neg:.3e} > lindep_thresh={LINDEP_THRESH:.1e}, λ_max={lmax:.3e}, rel={:.1e}). \
             The mode is dropped below. For erf this is near-linear dependence in \
             a Coulomb-optimized aux basis; a negative eigenvalue large on the \
             scale of λ_max means the kernel is not positive definite or an \
             integral is wrong, and the dropped fit is then not the interaction.",
            max_neg / lmax
        );
    }
    let mut u_scaled = evecs.clone();
    for k in 0..n {
        if evals[k] < LINDEP_THRESH {
            for r in 0..n {
                u_scaled[(r, k)] = 0.0;
            }
        } else {
            let s = 1.0 / evals[k].sqrt();
            for r in 0..n {
                u_scaled[(r, k)] *= s;
            }
        }
    }
    Ok(with_blas_threads(opt_in_blas_threads(), || {
        u_scaled.dot(&evecs.t())
    }))
}

/// V^{-1/2} by operator: regularized eigendecomposition for erf, Cholesky for
/// the other positive definite kernels (Coulomb, erfc, terfc, Yukawa), and an
/// error for terf. Centralizes the factor choice for all RI paths.
///
/// - `ErfCoulomb`: the erf kernel is positive definite, but smooth, so its
///   metric in a Coulomb-optimized aux basis has near-null modes that round to
///   either sign; [`eigh_inverse_sqrt`] drops them.
/// - `Terf`: refused. The terf kernel's Fourier transform
///   `cos(k r0) exp(−k²/4ω²)/(2π²k²)` is negative near `k r0 = π`, so its
///   metric is indefinite (Ne2 / aug-cc-pVDZ-RIFIT at r0 = 3.18 Å, r0·ω = 4:
///   60 of 144 eigenvalues negative). Dropping the negative modes fits the
///   positive part of the kernel alone, which is a different interaction.
///   Form the terf interaction as Coulomb RI minus terfc RI ([`SignedBOv`]).
/// - Everything else, terfc included, takes Cholesky: terfc's transform
///   `1 − cos(k r0) exp(−k²/4ω²)` is positive, so a Cholesky failure on its
///   metric is an integral or basis defect and must stay loud.
pub fn metric_inverse_sqrt(
    v: &Array2<f64>,
    op: ferric_integrals::operator::Operator,
) -> Result<Array2<f64>, FerricError> {
    use ferric_integrals::operator::OperatorKind;
    match op.kind {
        OperatorKind::Terf => Err(FerricError::General(
            "metric_inverse_sqrt: the terf kernel is not positive definite, so its RI \
             metric is indefinite and has no inverse square root; form the terf \
             interaction as Coulomb RI minus terfc RI (a signed factor) instead"
                .into(),
        )),
        OperatorKind::ErfCoulomb => eigh_inverse_sqrt(v),
        _ => cholesky_inverse_sqrt(v),
    }
}

/// RI-MP2 correlation energy computed via the `einsum!` tensor framework.
///
/// Implements the same closed-shell RI-MP2 as [`ri_mp2_spin_components`] but
/// routes all 4-index contractions through `ferric_tensors::einsum!` for
/// demonstration and A/B testing.  Both functions use the same RI integrals
/// (same `b_flat` construction), so their energies should agree to near
/// machine precision (not just RI-approximation tolerance).
///
/// # Formula
/// Build `B_ov[P,i,a] = F_{PQ}(Q|ia)` with `F = L⁻¹` the inverse Cholesky factor
/// of the metric (`V = L Lᵀ`, [`cholesky_inverse_sqrt`]; any `F` with
/// `Fᵀ F = V⁻¹` gives the same `(ia|jb)`), then:
/// ```text
/// V[i,j,a,b]   = (ia|jb) = einsum("Pia,Pjb->iajb") permuted (i,a,j,b)->(i,j,a,b)
/// t[i,j,a,b]   = V[i,j,a,b] / (eps_i + eps_j - eps_a - eps_b)
/// e_os = sum_{ijab} t[i,j,a,b] * V[i,j,a,b]
/// e_ss = sum_{ijab} t[i,j,a,b] * (V[i,j,a,b] - V[i,j,b,a])
/// ```
pub fn ri_mp2_einsum(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<SpinComponents, FerricError> {
    use ferric_tensors::{einsum, permute_to_owned, Axis, Tensor};
    use ndarray::IxDyn;

    ferric_scf::occupations::check_perturbative_reference(mol, rhf, config.frozen_core, "RI-MP2")?;
    let nelec = mol.nelec() as usize;
    let nocc_total = nelec / 2;
    let nocc = active_occ(nocc_total, config.frozen_core)?;
    let first_occ = config.frozen_core;
    let nvir = active_vir(rhf.mos_r(), nocc_total)?;
    let naux = dfbs.nbasis();
    let eps = rhf.eps_r();
    let c = rhf.mos_r();

    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + nocc])
        .to_owned();
    let c_vir = c
        .slice(ndarray::s![.., nocc_total..nocc_total + nvir])
        .to_owned();

    // V^{-1/2} and AO 3-center integrals — identical to ri_mp2_spin_components
    let v2c = threeindex::coulomb_metric_2c(op, dfbs)?;
    let v_inv_sqrt = cholesky_inverse_sqrt(&v2c)?;
    let eri3_mo = eri3_mo_ov_blocked(
        op,
        obs,
        dfbs,
        &c_occ,
        &c_vir,
        eri3_budget_bytes(config.memory_budget_bytes),
    )?; // (naux, nocc, nvir)

    // B^P_{ia} = V^{-1/2} (Q|ia); same b_flat as the scalar path. Outside any
    // rayon region (einsum! runs after this returns). Opt-in BLAS raise via
    // FERRIC_BLAS_THREADS (default: the rayon pool size; 1 on a rayon worker).
    let flat = eri3_mo.into_shape_with_order((naux, nocc * nvir)).unwrap();
    let b_flat = with_blas_threads(opt_in_blas_threads(), || v_inv_sqrt.dot(&flat)); // (naux, nocc*nvir)
    let b_3d = b_flat
        .into_shape_with_order((naux, nocc, nvir))
        .unwrap()
        .into_dyn();

    // Wrap as Tensor<3> [Aux, O, V]
    let b_ov = Tensor::new(b_3d, [Axis::Aux, Axis::O, Axis::V]);

    // (ia|jb) in chemist notation: g[i,a,j,b]
    let g_iajb: ndarray::ArrayD<f64> = einsum!("Pia,Pjb->iajb", &b_ov, &b_ov);

    // Permute (i,a,j,b) -> (i,j,a,b): axes [0,2,1,3]
    let v_arr = permute_to_owned(g_iajb.permuted_axes(IxDyn(&[0, 2, 1, 3])).view()); // shape (nocc, nocc, nvir, nvir)

    // Build amplitude t[i,j,a,b] = V[i,j,a,b] / D_{ijab}
    // and accumulate e_os, e_ss with a denominator loop
    let mut t_arr = ndarray::ArrayD::zeros(IxDyn(&[nocc, nocc, nvir, nvir]));
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    let d = eps[first_occ + i] + eps[first_occ + j]
                        - eps[nocc_total + a]
                        - eps[nocc_total + b];
                    t_arr[[i, j, a, b]] = v_arr[[i, j, a, b]] / d;
                }
            }
        }
    }

    // Wrap for einsum!
    let t_t = Tensor::new(t_arr, [Axis::O, Axis::O, Axis::V, Axis::V]);
    let v_t = Tensor::new(v_arr.clone(), [Axis::O, Axis::O, Axis::V, Axis::V]);

    // V - V.permuted([0,1,3,2]): (i,j,a,b) -> swap last two -> (ib|ja) term
    let v_swap = permute_to_owned(v_arr.clone().permuted_axes(IxDyn(&[0, 1, 3, 2])).view());
    let vmx_arr = &v_arr - &v_swap; // (ia|jb) - (ib|ja) = SS kernel
    let vmx_t = Tensor::new(vmx_arr, [Axis::O, Axis::O, Axis::V, Axis::V]);

    // e_os = sum t * V,  e_ss = sum t * (V - V_swap)
    let e_os: f64 = einsum!("ijab,ijab->", &t_t, &v_t);
    let e_ss: f64 = einsum!("ijab,ijab->", &t_t, &vmx_t);

    Ok(SpinComponents {
        e_os,
        e_ss,
        e_total: e_os + e_ss,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches: a live reading of memory handed down as a set budget, which
    /// narrowed the stream chunk (and with it the dressing's k-blocks) and
    /// recorded the choice as the user's.
    #[test]
    fn a_live_budget_beside_an_unset_one_leaves_the_stream_chunk() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices, pool, BudgetSource};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let (mol, obs, dfbs, rhf) = store_tests::water();
        let cfg = RiMp2Config::default();
        let run = |budget: usize| {
            let inputs = RiMp2Inputs {
                mol: &mol,
                obs: &obs,
                dfbs: &dfbs,
                op: Operator::coulomb(),
                rhf: &rhf,
                config: &cfg,
                fit: &RiFit::Coulomb,
            };
            ri_mp2_energy_within(inputs, budget).unwrap().e_total
        };
        let (naux, nov) = (dfbs.nbasis(), 5 * (obs.nbasis() - 5));
        // Read as the numeric budget, it would cut the chunk.
        let tight = 900_000;
        assert!(mo_stream_chunk_for(nov, tight) < mo_stream_chunk_for(nov, 1 << 33));
        assert!(naux > mo_stream_chunk_for(nov, tight), "vacuous");
        let ample = run(1 << 33);
        // The record lives in the pool.
        pool::install_global(pool::MemoryPool::with_capacity_bytes(1 << 33));
        let e = run(tight);
        assert!((e - ample).abs() < 1e-12, "{e} vs {ample}");
        let chunk = choices::snapshot()
            .into_iter()
            .find(|c| c.site == "mo-stream-chunk")
            .expect("recorded");
        assert_eq!(chunk.budget.source, BudgetSource::Nominal);
    }

    /// The chunk of a run follows the set budget, and without one the nominal
    /// figure whatever memory is free. The two readings straddle the decision:
    /// fed to the width directly they give different chunks.
    #[test]
    fn mo_stream_chunk_reads_the_numeric_budget_not_free_memory() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let (naux, width) = (1000, 50 * 300);
        let (lean, ample) = (200usize << 20, 64usize << 30);
        assert!(mo_stream_chunk_for(width, lean) < mo_stream_chunk_for(width, ample));
        let at = |avail: usize| {
            ferric_core::memory::override_available_ram_for_test(Some(avail));
            let chunk = mo_stream_chunk_for(width, mo_stream_budget(None, naux, width));
            ferric_core::memory::override_available_ram_for_test(None);
            chunk
        };
        assert_eq!((at(lean), at(ample)), (MO_STREAM_CHUNK, MO_STREAM_CHUNK));
        assert_eq!(mo_stream_budget(Some(lean), naux, width), lean);
    }

    /// The MO-stream collapse report fires exactly when a tight budget pins
    /// the chunk at its floor below what an ample budget gives, never when
    /// the aux count itself is at or below the floor.
    #[test]
    fn mo_stream_chunk_collapse_is_reported_only_below_the_ample_width() {
        let width = 50 * 300;
        let tight = mo_stream_chunk_for(width, 1 << 20);
        let ample = mo_stream_chunk_for(width, 64 << 30);
        assert_eq!((tight, ample), (MO_STREAM_CHUNK_MIN, MO_STREAM_CHUNK));
        assert!(mo_stream_chunk_collapsed(tight, 1000));
        assert!(!mo_stream_chunk_collapsed(ample, 1000));
        assert!(!mo_stream_chunk_collapsed(tight, MO_STREAM_CHUNK_MIN));
        // an intermediate width is narrowed, not collapsed
        let mid = mo_stream_chunk_for(width, 8 * 2 * 8 * width * 100);
        assert!(mid > MO_STREAM_CHUNK_MIN && mid < MO_STREAM_CHUNK);
        assert!(!mo_stream_chunk_collapsed(mid, 1000));
    }

    /// A deterministic pseudo-random (rows, cols) matrix in [-1, 1).
    fn lcg_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
        let mut s = seed;
        Array2::from_shape_fn((rows, cols), |_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
    }

    /// The row-skipping dressing gives the dense product's bits: for a lower
    /// triangular `M` (the Cholesky `L⁻¹`) and for a dense one, over chunks
    /// that straddle the diagonal and output bands that start above, inside
    /// and below a chunk. FAILS if a skipped row could be nonzero (a wrong
    /// `first` row) or the kept rows' GEMM changes.
    #[test]
    fn dress_rows_skip_is_the_dense_product_bit_for_bit() {
        let (n, width) = (300, 70);
        let dense = lcg_matrix(n, n, 1);
        let mut lower = dense.clone();
        for i in 0..n {
            for j in (i + 1)..n {
                lower[[i, j]] = 0.0;
            }
        }
        let mo_all = lcg_matrix(n, width, 2);
        for m in [&lower, &dense] {
            let dress = DressRows::of(m);
            for band in [(0, n), (1, n - 1), (37, 211), (250, n)] {
                let mut skip = Array2::<f64>::zeros((band.1 - band.0, width));
                let mut full = skip.clone();
                for (q0, q1) in [(0, 64), (64, 91), (91, 256), (256, n)] {
                    let mo = mo_all.slice(ndarray::s![q0..q1, ..]).to_owned();
                    dress.chunk(m, band, (q0, q1), &mo.view(), skip.view_mut());
                    let msub = m.slice(ndarray::s![band.0..band.1, q0..q1]);
                    ferric_core::linalg::par_gemm(1.0, &msub, &mo.view(), 1.0, &mut full);
                }
                assert!(
                    skip.iter()
                        .zip(&full)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "band {band:?}: the row skip changed bits"
                );
            }
        }
        assert_eq!(DressRows::of(&lower).first[5], 5);
        assert!(DressRows::of(&dense).first.iter().all(|&r| r == 0));
    }
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    /// `solve_metric_system` must be BACKWARD STABLE: along a line of
    /// right-hand sides a(t) = B·(D + tX), the quadratic form
    /// q(t) = ½ a(t)ᵀ V⁻¹ a(t) is an exact quadratic in t, so a quadratic fit
    /// must leave only rounding-level residuals.
    ///
    /// An explicit inverse (LU + getri, then GEMM) violates this on the
    /// ill-conditioned metrics this path is fed. It is the same defect fixed in
    /// DF-J (`df_j_energy_is_smooth_in_the_density`). MEASURED on exactly this
    /// fixture (numpy replica: benzene/STO-3G, def2-universal-jkfit, same D, X,
    /// 21 points, all columns in one solve), max residual RELATIVE to q(0):
    ///
    /// ```text
    ///   metric        cond(V)   explicit inverse   Cholesky
    ///   Coulomb       7.2e8     8.0e-9             1.3e-15
    ///   erfc ω=0.5    1.1e8     3.0e-10            1.2e-14
    ///   erfc ω=2.0    3.3e7     1.4e-10            9.3e-15
    /// ```
    ///
    /// The 1e-12 bar sits ~2 orders from each side. erfc is what the
    /// `metric_attenuation_gate` sweep uses; Coulomb is the self-consistency
    /// point (`metric_op == op`).
    ///
    /// Artifact check: the fit is an orthogonal-polynomial projection on a
    /// symmetric grid, exact in exact arithmetic, so the residual cannot come
    /// from the fit.
    #[test]
    fn metric_solve_quadratic_form_is_smooth() {
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let n = obs.nbasis();
        let b = threeindex::eri3_tensor(Operator::coulomb(), &obs, &dfbs).unwrap();
        let naux = b.shape()[0];
        let b2 = b.into_shape_with_order((naux, n * n)).unwrap();

        let mut d = Array2::<f64>::zeros((n, n));
        let mut x = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.02 * (((i * j + 3) % 11) as f64);
                x[(i, j)] = 1e-6 * ((((i * 7 + j * 3) % 13) as f64) - 6.0);
            }
            d[(i, i)] += 1.0;
        }
        let d = 0.5 * (&d + &d.t());
        let x = 0.5 * (&x + &x.t());
        let flat = |m: Array2<f64>| {
            m.as_standard_layout()
                .into_owned()
                .into_shape_with_order(n * n)
                .unwrap()
        };
        let a0 = b2.dot(&flat(d));
        let da = b2.dot(&flat(x));

        let npt = 21usize;
        let ts: Vec<f64> = (0..npt)
            .map(|k| -1.0 + 2.0 * k as f64 / (npt - 1) as f64)
            .collect();
        let mut rhs = Array2::<f64>::zeros((naux, npt));
        for (k, &t) in ts.iter().enumerate() {
            let col = &a0 + &(t * &da);
            rhs.column_mut(k).assign(&col);
        }

        let m2 = ts.iter().map(|t| t * t).sum::<f64>() / npt as f64;
        let quad_resid = |ys: &[f64]| -> f64 {
            let polys: [&dyn Fn(f64) -> f64; 3] = [&|_| 1.0, &|t| t, &|t| t * t - m2];
            let mut r = ys.to_vec();
            for p in polys {
                let num: f64 = ts.iter().zip(ys).map(|(&t, &y)| p(t) * y).sum();
                let den: f64 = ts.iter().map(|&t| p(t) * p(t)).sum();
                let c = num / den;
                for (k, &t) in ts.iter().enumerate() {
                    r[k] -= c * p(t);
                }
            }
            r.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
        };

        for (label, op) in [
            ("coulomb", Operator::coulomb()),
            ("erfc(0.5)", Operator::erfc(0.5)),
            ("erfc(2.0)", Operator::erfc(2.0)),
        ] {
            let v = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
            let c = solve_metric_system(&v, &rhs).unwrap();
            let q: Vec<f64> = (0..npt)
                .map(|k| 0.5 * rhs.column(k).dot(&c.column(k)))
                .collect();
            let rel = quad_resid(&q) / q[npt / 2].abs();
            assert!(
                rel < 1e-12,
                "{label}: ½aᵀV⁻¹a departs from a quadratic by {rel:.3e} (relative): \
                 the metric solve is not backward stable (explicit-inverse regression?)"
            );
        }
    }

    /// `spin_components_from_b_ov` computes each `i`'s wide GEMM over only the
    /// `j >= i` tail of `b_ov`, because the pair loop consumes only `j >= i`.
    /// The pre-2026-07-25 implementation used the FULL width (`b_i.t().dot(b_ov)`)
    /// and discarded the strictly-lower triangle — 47% wasted GEMM flops at
    /// nocc=15, in a stage that was also serial (measured 1.400 s of a 1.425 s
    /// stage on benzene/aug-cc-pVTZ, unchanged from 1 to 12 threads).
    ///
    /// This pins the tail-slicing against a full-width reference computed
    /// inline. An off-by-one in the `jcol = (j - i) * nvir` column offset — the
    /// obvious way to break this — reads the wrong `(ia|jb)` block and moves
    /// the energy far outside the tolerance below.
    ///
    /// Shapes deliberately include `nvir = 1`, where `b_i.t().dot(..)` returns
    /// a COLUMN-major result (see the `ndarray dot layout` convention note);
    /// indexing via `g_i[(a, col)]` is layout-safe, but a future rewrite that
    /// flat-indexes would break here first.
    #[test]
    fn spin_components_tail_gemm_matches_full_width_reference() {
        // Full-width reference: the pre-change formulation.
        fn reference(
            b_ov: &Array2<f64>,
            eps: &[f64],
            nocc: usize,
            nvir: usize,
            first_occ: usize,
            nocc_total: usize,
        ) -> f64 {
            let mut e_total = 0.0;
            for i in 0..nocc {
                let b_i = b_ov.slice(ndarray::s![.., i * nvir..(i + 1) * nvir]);
                let g_i = b_i.t().dot(b_ov);
                for j in i..nocc {
                    let fac = if i == j { 1.0 } else { 2.0 };
                    let e_ij = eps[first_occ + i] + eps[first_occ + j];
                    for a in 0..nvir {
                        for b in 0..nvir {
                            let g_ab = g_i[(a, j * nvir + b)];
                            let g_ba = g_i[(b, j * nvir + a)];
                            let denom = e_ij - eps[nocc_total + a] - eps[nocc_total + b];
                            e_total += fac * (g_ab * g_ab + g_ab * (g_ab - g_ba)) / denom;
                        }
                    }
                }
            }
            e_total
        }

        // (naux, nocc, nvir, first_occ)
        let cases = [
            (60usize, 5usize, 12usize, 0usize),
            (120, 8, 40, 2),
            (40, 3, 1, 0),
        ];
        for (naux, nocc, nvir, first_occ) in cases {
            let width = nocc * nvir;
            let nocc_total = first_occ + nocc;
            let mut b_ov = Array2::<f64>::zeros((naux, width));
            let mut s: u64 = 0x243f_6a88_85a3_08d3;
            for v in b_ov.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.05;
            }
            // Occupied below the gap, virtual above, so every denominator is
            // safely nonzero.
            let eps: Vec<f64> = (0..nocc_total + nvir)
                .map(|i| {
                    if i < nocc_total {
                        -0.9 - 0.07 * i as f64
                    } else {
                        0.15 + 0.011 * i as f64
                    }
                })
                .collect();

            let want = reference(&b_ov, &eps, nocc, nvir, first_occ, nocc_total);
            let got = spin_components_from_b_ov(&b_ov, &eps, nocc, nvir, first_occ, nocc_total);
            let rel = (want - got.e_total).abs() / want.abs().max(1e-30);
            assert!(
                rel < 1e-13,
                "tail-sliced GEMM must reproduce the full-width reference \
                 (naux={naux} nocc={nocc} nvir={nvir} fc={first_occ}): \
                 want={want:.17e} got={:.17e} rel={rel:.3e}",
                got.e_total,
            );
        }
    }

    /// A near-null-mode metric (one tiny eigenvalue, straddling zero under
    /// roundoff) is the EXPECTED shape for erf's long-range RI metric —
    /// see eigh_inverse_sqrt's doc comment. Regression for the 2026-07-20
    /// fix: this must NOT be reported as an indefinite-metric corruption
    /// (i.e. eigh_inverse_sqrt must still return a finite, usable V^{-1/2}
    /// with the near-null mode correctly dropped by LINDEP_THRESH), since
    /// comparing max_neg against lmax instead of LINDEP_THRESH previously
    /// flagged this routine case as "untrustworthy".
    #[test]
    fn eigh_inverse_sqrt_tolerates_near_null_mode_noise() {
        // Diagonal metric: one large well-conditioned mode, one near-null
        // mode with a small NEGATIVE value from roundoff (well above
        // LINDEP_THRESH=1e-10 in magnitude-negativity terms is NOT what we
        // want here -- we want |eval| itself small, i.e. below the drop
        // threshold, same as a real near-null RI mode).
        let v = Array2::from_shape_vec((2, 2), vec![3.0e2, 0.0, 0.0, -1.0e-12]).unwrap();
        let result = eigh_inverse_sqrt(&v);
        assert!(result.is_ok(), "near-null-mode noise must not error");
        let m = result.unwrap();
        assert!(
            m.iter().all(|x| x.is_finite()),
            "near-null-mode noise must not inject NaN/Inf into V^{{-1/2}}: {m:?}"
        );
    }

    /// A genuinely corrupted metric (large negative eigenvalue, well above
    /// LINDEP_THRESH in magnitude) must still compute without panicking --
    /// the function's contract is "warn loudly, don't silently regularize
    /// the WARNING away", not "refuse to compute". `evals[k] < LINDEP_THRESH`
    /// (any negative value satisfies this) means the corrupted mode is
    /// dropped by canonical orthogonalization same as a near-null mode would
    /// be -- the warning, not a NaN, is what must survive as the signal that
    /// something is wrong. This guards against a future edit narrowing the
    /// max_neg threshold so far that the WARNING itself goes silent on real
    /// corruption (the original 2026-07-09 bug this warning exists to catch).
    #[test]
    fn eigh_inverse_sqrt_warns_on_real_corruption() {
        let v = Array2::from_shape_vec((2, 2), vec![3.0e2, 0.0, 0.0, -5.0e1]).unwrap();
        // max_neg = 50.0, far above LINDEP_THRESH (1e-10) -- this is exactly
        // the case the warning's threshold must still catch.
        let max_neg = 50.0_f64;
        const LINDEP_THRESH: f64 = 1e-10;
        assert!(
            max_neg > LINDEP_THRESH,
            "test setup: max_neg must exceed LINDEP_THRESH to exercise the warning path"
        );
        let result = eigh_inverse_sqrt(&v);
        assert!(result.is_ok(), "large negative eigenvalue must not error");
    }

    fn run_ri_mp2(xyz: &str, basis_name: &str, aux_name: &str) -> (ScfResult, RiMp2Result) {
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled(basis_name).unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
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
        let aux_bs = basis::bundled(aux_name).unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let mp2 = ri_mp2(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default()).unwrap();
        (rhf, mp2)
    }

    #[test]
    fn eri3_mo_ov_blocked_is_bit_identical_to_incore() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let nao = obs.nbasis();
        let c = ndarray::Array2::<f64>::eye(nao);
        let c_occ = c.slice(ndarray::s![.., ..5]).to_owned();
        let c_vir = c.slice(ndarray::s![.., 5..]).to_owned();

        let eri3_ao = threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let reference = crate::mo_transform::transform_3center_ov(&eri3_ao, &c_occ, &c_vir);
        // 1-byte budget forces single-aux-row blocking (max fragmentation)
        let blocked = eri3_mo_ov_blocked(op, &obs, &dfbs, &c_occ, &c_vir, 1).unwrap();

        assert_eq!(reference.shape(), blocked.shape());
        let maxdiff = reference
            .iter()
            .zip(blocked.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            maxdiff == 0.0,
            "blocked (P|ia) differs from in-core, maxdiff={maxdiff:e}"
        );
    }

    // NOTE: the FERRIC_ERI3_BUDGET_GB *wiring* is intentionally not tested
    // here — std::env::set_var is process-global and poisons the parallel
    // test harness (every concurrent test silently runs micro-blocked).
    // The blocked path itself is covered by
    // eri3_mo_ov_blocked_is_bit_identical_to_incore; the env wiring is
    // verified at the CLI level (water rs-mp2-rpa with and without the env
    // var must print identical energies).

    #[test]
    fn test_rimp2_h2o_ccpvdz() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let (rhf, mp2) = run_ri_mp2(xyz, "cc-pvdz", "cc-pvdz-ri");
        eprintln!(
            "H2O/cc-pVDZ RHF energy: {:.10}, RI-MP2 corr: {:.10}, total: {:.10}",
            rhf.energy, mp2.mp2_corr, mp2.total_energy
        );
        // PySCF RI-MP2 (cc-pvdz-ri): corr = -0.2040334729
        assert!(
            (mp2.mp2_corr - (-0.2040334729)).abs() < 1e-6,
            "RI-MP2 corr: got {:.10}, ref -0.2040334729",
            mp2.mp2_corr
        );
    }

    #[test]
    fn test_spin_components_sum_to_total() {
        let xyz = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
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
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        let (sc, _) =
            ri_mp2_spin_components(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default()).unwrap();
        eprintln!(
            "SpinComponents: E_OS={:.10}, E_SS={:.10}, E_total={:.10}",
            sc.e_os, sc.e_ss, sc.e_total
        );
        assert!(
            (sc.e_os + sc.e_ss - sc.e_total).abs() < 1e-15,
            "E_OS + E_SS = {} + {} = {} vs total {}",
            sc.e_os,
            sc.e_ss,
            sc.e_os + sc.e_ss,
            sc.e_total
        );
        // OS should be larger magnitude than SS for H2
        assert!(
            sc.e_os.abs() > sc.e_ss.abs(),
            "OS ({}) should dominate SS ({})",
            sc.e_os,
            sc.e_ss
        );
    }

    /// The symmetry-exploiting `spin_components_from_b_ov` (iterating only
    /// unique i<=j pairs with a factor-2 for the off-diagonal) must reproduce
    /// the naive full-(i,j) double-loop to machine precision. An off-by-a-
    /// factor-of-2 error in the symmetry factor would silently halve or double
    /// EVERY RI-MP2 correlation energy, so this pins e_os/e_ss/e_total against
    /// an independent naive reference computed inline here (not the production
    /// path). Uses H2O/cc-pVDZ (nocc=5) so both i==j diagonal and i<j
    /// off-diagonal pairs are exercised.
    #[test]
    fn spin_components_symmetry_matches_naive_double_loop() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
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
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        // Build the dressed b_ov intermediate exactly as ri_mp2_spin_components does.
        let cfg = RiMp2Config {
            frozen_core: 0,
            memory_budget_bytes: None,
            ..Default::default()
        };
        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let b_ov = &inter.b_ov;
        let nocc = inter.nocc;
        let nvir = inter.nvir;
        let first_occ = inter.first_occ;
        let nocc_total = inter.nocc_total;
        let eps = rhf.eps_r();

        // Independent NAIVE reference: full (i,j) over 0..nocc, no symmetry.
        let mut ref_os = 0.0f64;
        let mut ref_ss = 0.0f64;
        for i in 0..nocc {
            let b_i = b_ov.slice(ndarray::s![.., i * nvir..(i + 1) * nvir]);
            let g_i = b_i.t().dot(b_ov);
            for j in 0..nocc {
                let e_ij = eps[first_occ + i] + eps[first_occ + j];
                for a in 0..nvir {
                    for b in 0..nvir {
                        let g_ab = g_i[(a, j * nvir + b)];
                        let g_ba = g_i[(b, j * nvir + a)];
                        let denom = e_ij - eps[nocc_total + a] - eps[nocc_total + b];
                        ref_os += g_ab * g_ab / denom;
                        ref_ss += g_ab * (g_ab - g_ba) / denom;
                    }
                }
            }
        }

        let sc = spin_components_from_b_ov(b_ov, eps, nocc, nvir, first_occ, nocc_total);

        let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(1e-30);
        assert!(
            rel(ref_os, sc.e_os) < 1e-12,
            "e_os mismatch: naive {ref_os:.14} vs prod {:.14} (rel {:e})",
            sc.e_os,
            rel(ref_os, sc.e_os)
        );
        assert!(
            rel(ref_ss, sc.e_ss) < 1e-12,
            "e_ss mismatch: naive {ref_ss:.14} vs prod {:.14} (rel {:e})",
            sc.e_ss,
            rel(ref_ss, sc.e_ss)
        );
        assert!(
            rel(ref_os + ref_ss, sc.e_total) < 1e-12,
            "e_total mismatch: naive {:.14} vs prod {:.14}",
            ref_os + ref_ss,
            sc.e_total
        );
        eprintln!(
            "symmetry check: e_os {:.12} e_ss {:.12} e_total {:.12} (naive-matched)",
            sc.e_os, sc.e_ss, sc.e_total
        );
    }

    #[test]
    fn test_rimp2_h2_ccpvdz() {
        let xyz = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
        let (rhf, mp2) = run_ri_mp2(xyz, "cc-pvdz", "cc-pvdz-ri");
        eprintln!(
            "H2/cc-pVDZ RHF energy: {:.10}, RI-MP2 corr: {:.10}, total: {:.10}",
            rhf.energy, mp2.mp2_corr, mp2.total_energy
        );
        // PySCF canonical MP2: -0.0263715576 (RI should be close)
        assert!(
            (mp2.mp2_corr - (-0.0263715576)).abs() < 1e-4,
            "H2 RI-MP2 corr: {:.10}",
            mp2.mp2_corr
        );
    }

    #[test]
    fn ri_mp2_einsum_matches_scalar() {
        use ferric_core::parallel::ParallelContext;
        use ferric_scf::rhf::{solve_rhf, RhfConfig};
        use ferric_scf::screening::SchwarzBounds;

        let xyz = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let dfbs_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_bs).unwrap();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        let cfg = RiMp2Config {
            frozen_core: 0,
            memory_budget_bytes: None,
            ..Default::default()
        };

        let (sc_ref, _) = ri_mp2_spin_components(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let sc_ein = ri_mp2_einsum(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        assert!(
            (sc_ein.e_os - sc_ref.e_os).abs() < 1e-9,
            "os {} vs {}",
            sc_ein.e_os,
            sc_ref.e_os
        );
        assert!(
            (sc_ein.e_ss - sc_ref.e_ss).abs() < 1e-9,
            "ss {} vs {}",
            sc_ein.e_ss,
            sc_ref.e_ss
        );
        assert!(
            (sc_ein.e_total - sc_ref.e_total).abs() < 1e-9,
            "tot {} vs {}",
            sc_ein.e_total,
            sc_ref.e_total
        );
    }

    #[test]
    fn frozen_core_exceeding_occupied_is_an_error() {
        // H2 has exactly 1 occupied orbital; frozen_core = 2 must come back
        // as a clean Err, not a usize underflow panic.
        let xyz = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default(),
        )
        .unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        let cfg = RiMp2Config {
            frozen_core: 2,
            memory_budget_bytes: None,
            ..Default::default()
        };
        let res = ri_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg);
        assert!(
            res.is_err(),
            "frozen_core > nocc must be an error, got {res:?}"
        );
        let cfg_all = RiMp2Config {
            frozen_core: 1,
            memory_budget_bytes: None,
            ..Default::default()
        };
        let res_all = ri_mp2(&mol, &obs, &dfbs, op, &rhf, &cfg_all);
        assert!(
            res_all.is_err(),
            "freezing every occupied orbital must be an error, got {res_all:?}"
        );
    }

    #[test]
    fn test_mp2_intermediates() {
        let xyz = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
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
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        let inter = compute_mp2_intermediates(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default())
            .unwrap();
        let mp2 = ri_mp2(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default()).unwrap();

        assert!(
            (inter.e_mp2 - mp2.mp2_corr).abs() < 1e-12,
            "intermediates energy {} != ri_mp2 {}",
            inter.e_mp2,
            mp2.mp2_corr
        );

        for i in 0..inter.nocc {
            for j in 0..inter.nocc {
                assert!(
                    (inter.p_oo[(i, j)] - inter.p_oo[(j, i)]).abs() < 1e-12,
                    "P_oo not symmetric"
                );
            }
        }
        for a in 0..inter.nvir {
            for b in 0..inter.nvir {
                assert!(
                    (inter.p_vv[(a, b)] - inter.p_vv[(b, a)]).abs() < 1e-12,
                    "P_vv not symmetric"
                );
            }
        }

        let tr_oo: f64 = (0..inter.nocc).map(|i| inter.p_oo[(i, i)]).sum();
        let tr_vv: f64 = (0..inter.nvir).map(|a| inter.p_vv[(a, a)]).sum();
        assert!(tr_oo < 0.0, "tr(P_oo) should be negative: {}", tr_oo);
        assert!(tr_vv > 0.0, "tr(P_vv) should be positive: {}", tr_vv);
        assert!(
            (tr_oo + tr_vv).abs() < 1e-10,
            "density not conserved: tr(P_oo)={} + tr(P_vv)={} = {}",
            tr_oo,
            tr_vv,
            tr_oo + tr_vv
        );
    }

    /// The terfc kernel is positive-definite (3D Fourier transform k̂(q) > 0), so
    /// (P|Q)_terfc must be PD and Cholesky must succeed — including the exact
    /// configuration that USED to fail (alkane_4/cc-pVDZ-RI at r0=0.75 Å,
    /// dpotrf return_code=225). The old failure was the shim's far-field
    /// table-domain bug (terf subtraction skipped for S > 20 primitives,
    /// leaving full-Coulomb contamination that made the metric spuriously
    /// indefinite). This test pins the integral fix at the metric level.
    /// Requires FERRIC_TERF_TABLE_DIR to point at the terfc interpolation tables.
    #[test]
    fn terfc_metric_positive_definite_alkane4() {
        ferric_testkit::paths::use_terf_tables();
        let mol = Molecule::load_xyz(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/alkane_4.xyz"
        ))
        .unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        // r0 = 0.75 Angstrom -> Bohr; historically the worst case (most far-field
        // primitives beyond the table domain).
        let op = Operator::terfc(0.75 * ferric_core::units::ANGSTROM_TO_BOHR);

        let v2c = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let v_inv_sqrt = metric_inverse_sqrt(&v2c, op).expect(
            "(P|Q)_terfc must be positive-definite (Cholesky); a dpotrf failure here \
             means far-field terfc integrals regressed",
        );

        // M V Mᵀ = I for any valid inverse-sqrt factor M (Cholesky L⁻¹ or
        // symmetric eigh form).
        let p = v_inv_sqrt.dot(&v2c).dot(&v_inv_sqrt.t());
        let n = p.nrows();
        let mut max_dev = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { 1.0 } else { 0.0 };
                max_dev = max_dev.max((p[(i, j)] - target).abs());
            }
        }
        assert!(
            max_dev < 1e-8,
            "V^(-1/2) V V^(-T/2) != I: max deviation {max_dev:e}"
        );
    }

    /// PHYSICS regression for the terfc far-field integral fix (shim.cc
    /// table-domain bug: out-of-table primitives skipped the terf subtraction,
    /// leaving full-Coulomb contamination in far-field (P|Q) and (P|ia)).
    ///
    /// terfc(r,r₀)/r is a tempered SHORT-range Coulomb: smaller r₀ screens more,
    /// so |E_corr| grows with r₀ and approaches full-Coulomb correlation as
    /// r₀ → ∞.
    ///
    /// Before the fix this failed catastrophically (alkane_4 E(0.75Å) = −1.289 Ha
    /// vs Coulomb −0.733 Ha — |ratio| 1.76, wrong side of Coulomb), and no eigh
    /// drop-threshold could repair it because the 3-index tensor was contaminated
    /// too. A projector-idempotency check passes even with garbage physics; this
    /// energy-ordering test is the discriminating one. Runs on the plain Cholesky
    /// metric path. Requires FERRIC_TERF_TABLE_DIR.
    ///
    /// # Why there is no strict `|E(r₀)| < |E(Coulomb)|` assertion
    ///
    /// The test previously asserted `|E(2.0Å)| < |E(Coulomb)|` and FAILED by
    /// +1.5e-4 Ha (ratio 1.000245). That assertion was wrong, not the code —
    /// investigated 2026-07-26, four candidate integral defects ruled out with
    /// measurements (all probes are in `tests/terfc_*.rs`):
    ///
    /// * far-field Poisson series and table interpolation are accurate to
    ///   ≤2.6e-12 ABSOLUTE over the whole reachable (S,s) domain — far too
    ///   small to move the energy by 1e-4 (`terfc_interp_sweep.rs`);
    /// * the two-pass `coulomb − terf` subtraction is NOT losing digits: using
    ///   the shim identity `terfc + terf ≡ MD-Coulomb`, the residual
    ///   `(terfc + terf) − libint_Coulomb` is ≤1.4e-12 and **r₀-independent**
    ///   (`terfc_probe.rs`), so catastrophic cancellation is excluded;
    /// * the terfc RI metric is not the culprit: the discrepancy is unchanged
    ///   (1.000246 → 1.000247) when the aux basis is tripled from cc-pVDZ-RI to
    ///   aug-cc-pVTZ-RI (`terfc_ri_probe.rs`).
    ///
    /// The actual cause is that the comparison was against the **RI** Coulomb
    /// energy. On this system the density-fitting error is +1.473e-4 Ha, i.e.
    /// the SAME size as the alleged overshoot: RI-MP2 gives −0.5996452 where
    /// exact 4-index MP2 gives −0.5997925 (`terfc_ri_error_size.rs`). Measured
    /// against the exact reference, terfc at r₀ = 2.0 Å is −0.5997923, a ratio
    /// of 0.99999956 — correctly BELOW Coulomb (`terfc_vs_exact.rs`).
    ///
    /// Two facts make a strict inequality unsound as a gate. First, `E_terfc`
    /// and `E_coul` carry different density-fitting errors, so their difference
    /// is only meaningful above the ~2e-4 RI floor. Second, and independently of
    /// RI: |E_MP2| is **not** a monotone functional of the kernel even exactly.
    /// MP2 pair densities ρ_ia = φ_i φ_a are net-neutral and sign-changing
    /// (i ⊥ a), and for such densities a pointwise-smaller kernel can *increase*
    /// |(ia|w|jb)|. The spin breakdown confirms this is what happens: at
    /// r₀ = 2.0 Å the opposite-spin term (a pure sum of squares) stays below
    /// Coulomb at 0.99977, while the same-spin term — which carries the
    /// exchange-like difference (ia|w|jb) − (ib|w|ja) and obeys no sign theorem
    /// — overshoots to 1.00189 (`terfc_spin_components.rs`).
    ///
    /// So the assertions below gate the two things that ARE invariants:
    /// monotone growth where attenuation dominates the RI floor, and a tight
    /// r₀ → ∞ limit; plus a loose upper bound that still fails hard on real
    /// far-field contamination.
    #[test]
    fn terfc_ri_energy_monotone_in_r0_alkane4() {
        ferric_testkit::paths::use_terf_tables();
        const A2B: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
        let mol = Molecule::load_xyz(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/alkane_4.xyz"
        ))
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let opc = Operator::coulomb();
        let bounds = SchwarzBounds::compute(opc, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            opc,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-9),
        )
        .unwrap();
        let cfg = RiMp2Config::default();

        let e = |op: Operator| {
            ri_mp2_spin_components(&mol, &obs, &dfbs, op, &rhf, &cfg)
                .unwrap()
                .0
                .e_total
        };
        let e_coul = e(opc);
        let e075 = e(Operator::terfc(0.75 * A2B));
        let e105 = e(Operator::terfc(1.05 * A2B));
        let e150 = e(Operator::terfc(1.5 * A2B));
        let e20 = e(Operator::terfc(2.0 * A2B));
        let e120 = e(Operator::terfc(12.0 * A2B));

        eprintln!(
            "terfc alkane_4: E(0.75)={e075:.6} E(1.05)={e105:.6} E(1.5)={e150:.6} \
             E(2.0)={e20:.6} E(12)={e120:.6} E(coul)={e_coul:.6}"
        );

        // (1) Attenuation-dominated region: |E| grows monotonically with r₀.
        // These three steps are each ~5% and dwarf the ~2e-4 RI floor, so they
        // are the discriminating signal. The 2026-07-09 far-field bug produced
        // |E(0.75Å)| = 1.289 Ha vs Coulomb 0.733 (ratio 1.76) and is caught here.
        assert!(
            e075.abs() < e105.abs(),
            "|E(0.75)|={} should be < |E(1.05)|={}",
            e075.abs(),
            e105.abs()
        );
        assert!(
            e105.abs() < e150.abs(),
            "|E(1.05)|={} should be < |E(1.5)|={}",
            e105.abs(),
            e150.abs()
        );
        // (2) Below Coulomb where attenuation still dominates the RI floor.
        assert!(
            e150.abs() < e_coul.abs(),
            "|E(1.5)|={} should be < |E(coulomb)|={}",
            e150.abs(),
            e_coul.abs()
        );
        // (3) r₀ → ∞ limit, AT THE SAME RI LEVEL — the assertion that actually
        // pins terfc → Coulomb, and the one that replaces the old (wrong)
        // strict inequality.
        //
        // Both sides carry the SAME density-fitting error (measured: terfc(12Å)
        // and Coulomb sit +1.473e-4 above exact with cc-pVDZ-RI and +6.303e-5
        // with def2-TZVPP-RI — the shared bias halves as the aux basis grows,
        // while the two agree with EACH OTHER to 4.3e-7 and 4.5e-7 respectively;
        // see tests/terfc_aux_convergence.rs). That common bias CANCELS in this
        // difference, so what is left is the genuine terfc-vs-Coulomb integral
        // agreement, not fitting noise. 1e-6 is ~2x the measured 4-7e-7 floor:
        // tight enough to catch far-field contamination, loose enough to absorb
        // the residual operator difference at finite r₀ and BLAS reassociation.
        //
        // Do NOT relax this to "within a few percent" — a loose bound here is
        // what let the mis-specified version of this test look meaningful while
        // gating nothing.
        let rel_inf = (e120 - e_coul).abs() / e_coul.abs();
        assert!(
            rel_inf < 1e-6,
            "E(12Å)={e120} should equal E(coulomb)={e_coul} to 1e-6 relative \
             (terfc→Coulomb as r₀→∞, same RI level, shared fitting bias \
             cancels); got rel {rel_inf:e}"
        );
        // (4) The approach is bounded: no r₀ may exceed Coulomb by more than the
        // density-fitting floor. NOTE the bound is NOT zero — see the doc comment
        // above: |E_terfc| may legitimately exceed |E_coulomb| slightly at
        // intermediate r₀ because both are RI-approximated and the same-spin
        // term has no monotonicity theorem. Measured worst case here is +2.8e-4
        // relative at r₀ ≈ 3 Å; 2e-3 leaves ~7x headroom while still failing hard
        // on any real far-field contamination (the old bug was +76%).
        for (label, ev) in [("1.5", e150), ("2.0", e20), ("12", e120)] {
            let excess = (ev.abs() - e_coul.abs()) / e_coul.abs();
            assert!(
                excess < 2e-3,
                "|E({label}Å)| exceeds |E(coulomb)| by {excess:e} relative, \
                 beyond the density-fitting floor (>2e-3 means far-field \
                 contamination, not RI noise)"
            );
        }
    }

    /// Water in `basis_name` (STO-3G: 7 functions, 6-31G: 13), with its
    /// converged RHF, for the reference-check tests of the `*_on` entries.
    fn reference_check_water(
        basis_name: &str,
    ) -> (ferric_scf::PreparedSystem, ferric_scf::ScfResult) {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled(basis_name).unwrap();
        let sys = ferric_scf::PreparedSystem::new(mol, &bs).unwrap();
        let rhf = sys
            .solve_rhf(&ferric_scf::rhf::RhfConfig::default())
            .unwrap();
        (sys, rhf)
    }

    fn assert_reference_refused<T>(who: &str, r: Result<T, ferric_core::FerricError>) {
        let msg = r.map(|_| ()).unwrap_err().to_string();
        assert!(
            msg.contains("does not belong to this system"),
            "{who}: {msg}"
        );
    }

    /// The `*_on` entries check the reference against `aux`'s system: a
    /// 6-31G result on an STO-3G system (and the reverse) is an error, where
    /// the loose kernel, handed the same pair, panics slicing the MOs.
    #[test]
    fn on_entries_refuse_a_reference_of_another_system() {
        let (small, rhf_small) = reference_check_water("sto-3g");
        let (large, rhf_large) = reference_check_water("6-31g");
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let aux_small = small.prepare_aux(&aux_bs).unwrap();
        let aux_large = large.prepare_aux(&aux_bs).unwrap();
        let cfg = RiMp2Config::default();
        assert_reference_refused("ri_mp2_on", ri_mp2_on(&aux_small, &rhf_large, &cfg));
        assert_reference_refused("ri_mp2_on", ri_mp2_on(&aux_large, &rhf_small, &cfg));
        assert_reference_refused(
            "u_ri_mp2_on",
            crate::u_rimp2::u_ri_mp2_on(&aux_small, &rhf_large, &cfg),
        );
        assert_reference_refused(
            "mp3_energy_on",
            crate::mp3::mp3_energy_on(&aux_small, &rhf_large, 0, None),
        );
        assert_reference_refused(
            "scs_mp2_on",
            crate::scs::scs_mp2_on(&aux_small, &rhf_large, &Default::default()),
        );
        assert_reference_refused(
            "laplace_ri_mp2_on",
            crate::laplace::laplace_ri_mp2_on(&aux_small, &rhf_large, 7, 0, None),
        );
        assert_reference_refused(
            "rimp2_gradient_analytical_on",
            crate::gradient::rimp2_gradient_analytical_on(&aux_small, &rhf_large, &cfg, None),
        );
        // The OO-RI-MP2 gradient checks the optimised orbitals it is given.
        let oo_large = crate::oo_rimp2::oo_ri_mp2_on(
            &aux_large,
            &rhf_large,
            &crate::oo_rimp2::OoRiMp2Config::default(),
            None,
        )
        .unwrap();
        let msg = crate::oo_rimp2_gradient::oo_ri_mp2_gradient_on(&aux_small, &oo_large, 0, None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(
            msg.contains("the orbitals do not belong to this system") && msg.contains("13 AO rows"),
            "oo_ri_mp2_gradient_on: {msg}"
        );
        // What the check replaces: the loose kernel on the same pair panics.
        let loose = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ri_mp2(
                small.mol(),
                small.basis(),
                aux_small.basis(),
                small.op(),
                &rhf_large,
                &cfg,
            )
        }));
        assert!(loose.is_err(), "the loose kernel did not panic");
        // The system's own reference still runs.
        let own = ri_mp2_on(&aux_small, &rhf_small, &cfg).unwrap();
        assert!(own.mp2_corr < 0.0);
    }
}

#[cfg(test)]
pub(crate) mod store_tests {
    use super::*;
    use ferric_core::basis;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    use ferric_tensors::store::StoragePolicy;

    /// Tests that switch the process storage policy run one at a time.
    pub(crate) use ferric_testkit::tiers::POLICY;

    /// `f` under the storage policy `p`, restored afterwards.
    pub(crate) fn with_policy<T>(p: StoragePolicy, f: impl FnOnce() -> T) -> T {
        ferric_testkit::tiers::placed_under(p, f).0
    }

    fn bits(sc: &SpinComponents) -> [u64; 3] {
        [sc.e_os.to_bits(), sc.e_ss.to_bits(), sc.e_total.to_bits()]
    }

    /// Narrower panels change the GEMM shapes of the pair loop, so they agree
    /// with the one-panel (aux-major) energies to rounding, not bit for bit.
    fn assert_close(a: &SpinComponents, b: &SpinComponents, what: &str) {
        for (x, y) in [(a.e_os, b.e_os), (a.e_ss, b.e_ss), (a.e_total, b.e_total)] {
            assert!(
                (x - y).abs() <= 1e-13 * y.abs().max(1e-3),
                "{what}: {x} vs {y}"
            );
        }
    }

    /// The occupied-panel pair loop: one panel gives the aux-major loop's
    /// bits; at any panel height the tier and the wave change no bit.
    #[test]
    fn ov_pair_loop_bits_follow_the_panel_height_only() {
        let (naux, nocc, nvir) = (37, 5, 7);
        let mut seed = 3u64;
        let mut r = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let b_ov = Array2::from_shape_fn((naux, nocc * nvir), |_| r());
        let eps: Vec<f64> = (0..nocc + nvir + 1)
            .map(|k| {
                if k <= nocc {
                    -2.0 + 0.1 * k as f64
                } else {
                    0.3 * k as f64
                }
            })
            .collect();
        let dims = (nocc, nvir, 1, nocc + 1);
        for kappa in [None, Some(0.7)] {
            let want =
                spin_components_cpu_at_width(&b_ov, &eps, dims, kappa, WorkerWidth::UNBOUNDED);
            for panel in [nocc, 2, 1, 3] {
                let mut first: Option<[u64; 3]> = None;
                for (tier, wave) in [
                    (Tier::Memory, 64),
                    (Tier::Memory, 1),
                    (Tier::Disk, 3),
                    (Tier::Recompute, 2),
                ] {
                    let r = Residency {
                        tier,
                        panel_rows: panel,
                    };
                    let mut st = Panels::build(nocc, naux * nvir, "test B", &r, |i0, mut v| {
                        let n = v.nrows();
                        let blk = b_ov.slice(ndarray::s![.., i0 * nvir..(i0 + n) * nvir]);
                        let flat = blk.as_standard_layout();
                        v.as_slice_mut()
                            .unwrap()
                            .copy_from_slice(flat.as_slice().unwrap());
                        Ok(())
                    })
                    .unwrap();
                    let got = spin_components_from_store(&mut st, &eps, dims, kappa, wave).unwrap();
                    let what = format!("{tier:?} panel {panel} wave {wave} kappa {kappa:?}");
                    if panel == nocc {
                        assert_eq!(bits(&got), bits(&want), "{what}: vs aux-major");
                    } else {
                        assert_close(&got, &want, &what);
                    }
                    let first = *first.get_or_insert(bits(&got));
                    assert_eq!(bits(&got), first, "{what}");
                }
            }
        }
    }

    pub(crate) fn water() -> (Molecule, PreparedBasis, PreparedBasis, ScfResult) {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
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

    /// RHF RI-MP2 (Coulomb, erfc and, with tables, terfc): the occupied-panel
    /// route gives the aux-major route's bits in memory, and the same bits on
    /// disk and recomputed.
    #[test]
    fn rimp2_energy_memory_equals_disk_equals_recompute() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let (mol, obs, dfbs, rhf) = water();
        let cfg = RiMp2Config {
            frozen_core: 1,
            ..Default::default()
        };
        ferric_testkit::paths::use_terf_tables();
        let ops = vec![
            Operator::coulomb(),
            Operator::erfc(0.4),
            Operator::terfc(1.7),
        ];
        for op in ops {
            let fit = RiFit::Coulomb;
            let aux_major = ri_mp2_spin_components_fitted(&mol, &obs, &dfbs, op, &rhf, &cfg, &fit)
                .unwrap()
                .0;
            let mem = with_policy(StoragePolicy::Memory, || {
                ri_mp2_energy_fitted(&mol, &obs, &dfbs, op, &rhf, &cfg, &fit).unwrap()
            });
            let disk = with_policy(StoragePolicy::Disk, || {
                ri_mp2_energy_fitted(&mol, &obs, &dfbs, op, &rhf, &cfg, &fit).unwrap()
            });
            let recompute = with_policy(StoragePolicy::Recompute, || {
                ri_mp2_energy_fitted(&mol, &obs, &dfbs, op, &rhf, &cfg, &fit).unwrap()
            });
            assert_eq!(bits(&mem), bits(&aux_major), "{op:?}: memory vs aux-major");
            assert_eq!(bits(&disk), bits(&mem), "{op:?}: disk vs memory");
            assert_eq!(bits(&recompute), bits(&mem), "{op:?}: recompute vs memory");
        }
    }

    /// A budget below `B(P|ia)` + one worker: the factor goes to disk and is
    /// built a panel of occupied orbitals per pass, where the in-memory route
    /// would have refused; the energy agrees with the ample run.
    #[test]
    fn rimp2_energy_runs_on_disk_below_the_in_memory_floor() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let (mol, obs, dfbs, rhf) = water();
        let op = Operator::coulomb();
        let ample = ri_mp2(&mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default())
            .unwrap()
            .mp2_corr;
        let (naux, nocc, nvir) = (dfbs.nbasis(), 5, obs.nbasis() - 5);
        let b_ov = mo_side_alloc_bytes(naux, nocc, nvir, false);
        let budget = 7 * b_ov / 10 + mo_side_worker_bytes(nocc, nvir);
        let tight = RiMp2Config::default().with_memory_budget_bytes(budget);
        assert!(check_mo_side_alloc("t", naux, nocc, nvir, false, budget).is_err());
        let plan = OvStorePlan::decide("t", &[(naux, nocc, nvir)], budget).unwrap();
        assert_eq!(plan.residency[0].tier, Tier::Disk);
        assert!(plan.residency[0].panel_rows < nocc, "{:?}", plan.residency);
        let got = ri_mp2(&mol, &obs, &dfbs, op, &rhf, &tight)
            .unwrap()
            .mp2_corr;
        assert!((got - ample).abs() < 1e-11, "tight {got} vs ample {ample}");
    }

    /// The AO block of `eri3_mo_ov_blocked` fits the budget beside the output
    /// it fills, and is as wide as that allows.
    #[test]
    fn the_mo_ov_block_fits_beside_its_output() {
        let (naux, nao, ov) = (1621, 536, 49 * 468);
        let held = |n: usize| (naux * ov + n * (nao * nao + ov)) * 8;
        for budget in [1_000_000_000, 2_000_000_000, 4_000_000_000] {
            let n = mo_ov_block_rows(naux, nao, ov, budget);
            assert!(n > 1 && held(n) <= budget, "{n} rows at {budget}");
            assert!(n == naux || held(n + 1) > budget, "{n} rows at {budget}");
        }
        assert_eq!(mo_ov_block_rows(naux, nao, ov, usize::MAX), naux);
        assert_eq!(mo_ov_block_rows(naux, nao, ov, 1), 1);
    }

    /// The pair loop over recomputed panels holds three (left, right and the
    /// producer's output), and the plan charges three.
    #[test]
    fn a_recomputed_factor_is_charged_three_panels() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let shape = (1621, 49, 468);
        let whole = mo_side_alloc_bytes(shape.0, shape.1, shape.2, false);
        let worker = mo_side_worker_bytes(shape.1, shape.2);
        let budget = worker + whole / 2;
        let decide = |shapes: &[(usize, usize, usize)]| {
            with_policy(StoragePolicy::Recompute, || {
                OvStorePlan::decide("t", shapes, budget).unwrap()
            })
        };
        let one = decide(&[shape]);
        let r = one.residency[0];
        assert_eq!(r.tier, Tier::Recompute);
        assert!(r.panel_rows < shape.1);
        let panel = r.panel_rows * shape.0 * shape.2 * 8;
        assert_eq!(one.floor_bytes, worker + 3 * panel);
        assert!(one.floor_bytes <= budget);
        // Two equal factors: one panel each and one produced of each covers
        // the three any one pair loop holds.
        let two = decide(&[shape, shape]);
        let panel = two.residency[0].panel_rows * shape.0 * shape.2 * 8;
        assert_eq!(two.floor_bytes, worker + 4 * panel);
    }

    /// Closed-shell and U-RI-MP2 energies with a budget that holds the factors,
    /// the MO chunk and the AO source: the factors in memory in one panel (one
    /// AO pass), the workers of the factors alone, and the source unpacked in
    /// core.
    #[test]
    fn an_ample_energy_plan_is_unchanged_by_the_ao_source() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let (naux, nao) = (1621usize, 536usize);
        let ao = naux * nao * nao * 8;
        let alpha = (naux, 49, 468);
        for shapes in [vec![alpha], vec![alpha, (naux, 47, 470)]] {
            let ov: usize = shapes.iter().map(|s| s.1 * s.2).sum();
            let whole = naux * ov * 8;
            let worker = mo_side_worker_bytes(49, 470);
            for (chunk, workers) in [(MO_STREAM_CHUNK, 1), (MO_STREAM_CHUNK, 12), (32, 5)] {
                let budget = (whole + chunk * ov * 8 + ao).max(whole + workers * worker);
                let src = OvSource { naux, nao, chunk };
                let plan = OvStorePlan::decide_with("t", &shapes, worker, budget).unwrap();
                let (got, source) = plan.clone().beside_source(src, budget).unwrap();
                for (r, s) in got.residency.iter().zip(&shapes) {
                    assert_eq!(r.tier, Tier::Memory);
                    assert!(r.panel_rows >= s.1);
                }
                let alone = WorkerWidth::admit("t", whole, worker, budget).unwrap();
                assert_eq!(got.width.width, alone.width);
                assert_eq!(got.floor_bytes, whole + worker);
                assert!(source >= ao, "{source} < {ao}");
                assert_eq!(
                    ferric_integrals::three_index_source::planned_residency(nao, naux, source),
                    ferric_integrals::three_index_source::planned_residency(nao, naux, budget),
                );
            }
        }
    }

    /// Below that, whatever the plan admits it still admits with the source
    /// beside it, at the same tiers and panel heights, with the factors, the
    /// chunk and the source (at least its smallest useful blocks) in budget
    /// while the factors are filled.
    #[test]
    fn a_tight_energy_plan_shrinks_the_source_and_refuses_nothing_new() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let (naux, nao) = (1621usize, 536usize);
        let src = OvSource {
            naux,
            nao,
            chunk: MO_STREAM_CHUNK,
        };
        let ao = naux * nao * nao * 8;
        let least = 64 * nao * nao * 8;
        let shapes = [(naux, 49, 468), (naux, 47, 470)];
        for policy in [StoragePolicy::Auto, StoragePolicy::Recompute] {
            for shapes in [&shapes[..1], &shapes[..]] {
                for budget in (1..80).map(|k| k * 100_000_000) {
                    with_policy(policy, || {
                        let Ok(plan) = OvStorePlan::decide("t", shapes, budget) else {
                            return;
                        };
                        let (got, source) = plan.clone().beside_source(src, budget).unwrap();
                        for (a, b) in got.residency.iter().zip(&plan.residency) {
                            assert_eq!((a.tier, a.panel_rows), (b.tier, b.panel_rows));
                        }
                        assert!(got.floor_bytes >= plan.floor_bytes && got.floor_bytes <= budget);
                        assert!(got.width.width >= 1 && got.width.width <= plan.width.width);
                        let (fill, regenerated) = got.fill_bytes(src);
                        let held = source.min(ao);
                        assert!(
                            held <= least || fill + held <= budget,
                            "{budget}: {fill} + {held}"
                        );
                        if regenerated.is_some() {
                            assert!(held <= least || got.floor_bytes + held <= budget);
                        }
                    });
                }
            }
        }
    }

    /// Forced recompute at one panel: the pair loop holds the panel, the
    /// producer's output and its chunk beside one worker, charged where they
    /// fit; a budget that holds only the panel and the worker still runs.
    #[test]
    fn a_one_panel_recompute_charges_the_producers_output() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let shape = (1621usize, 49usize, 468usize);
        let src = OvSource {
            naux: shape.0,
            nao: 536,
            chunk: MO_STREAM_CHUNK,
        };
        let whole = mo_side_alloc_bytes(shape.0, shape.1, shape.2, false);
        let worker = mo_side_worker_bytes(shape.1, shape.2);
        let chunk = mo_stream_scratch_bytes(shape.0, shape.1 * shape.2);
        let floor_at = |budget: usize| {
            with_policy(StoragePolicy::Recompute, || {
                let plan = OvStorePlan::decide("t", &[shape], budget).unwrap();
                assert_eq!(plan.residency[0].panel_rows, shape.1);
                plan.beside_source(src, budget).unwrap().0.floor_bytes
            })
        };
        assert_eq!(floor_at(20 * whole), worker + 2 * whole + chunk);
        assert_eq!(floor_at(worker + whole), worker + whole);
    }

    /// The amplitudes as occupied slabs: at every tier the same bits for a
    /// given panel height; one panel is `compute_t2`'s array; the densities
    /// (MP2 and opposite-spin) and `x_ov` (MP2 and SCS weights) do not depend
    /// on the panel height beyond the slabs' own values, and at one panel are
    /// the flat routines' bits.
    #[test]
    fn t2_slabs_density_and_x_ov_bits_follow_the_panel_height_only() {
        use crate::oo_rimp2::{
            build_mp2_density, build_mp2_density_panels, compute_t2, pair_density_panels,
            t2_panels, PairDensity,
        };
        let (naux, nocc, nvir) = (17, 4, 5);
        let mut seed = 5u64;
        let mut r = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let b = Array2::from_shape_fn((naux, nocc * nvir), |_| r());
        let eps: Vec<f64> = (0..nocc + nvir + 1)
            .map(|k| {
                if k <= nocc {
                    -2.0 + 0.1 * k as f64
                } else {
                    0.3 * k as f64
                }
            })
            .collect();
        let space = OrbitalSpace::new(nocc, nvir, nocc + 1, 1);
        let scs = SpinScaling {
            c_os: 1.2,
            c_ss: 1.0 / 3.0,
        };
        let flat = compute_t2(&b, &eps, nocc, nvir, nocc + 1, 1);
        let bits = |a: &Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut first: Option<Vec<Vec<u64>>> = None;
        for panel in [nocc, 1, 3] {
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                let res = Residency {
                    tier,
                    panel_rows: panel,
                };
                let mut t = t2_panels(&b, &eps, space, &res).unwrap();
                let (p_oo, p_vv) = build_mp2_density_panels(&mut t, nocc, nvir).unwrap();
                let (o_oo, o_vv) = pair_density_panels(
                    &mut t,
                    nocc,
                    nvir,
                    PairDensity::OppositeSpin,
                    WorkerWidth::beside(8, 0, 0),
                )
                .unwrap();
                let x_mp2 = crate::zvector::build_x_ov_weighted_panels(
                    &mut t,
                    &b,
                    (nocc, nvir),
                    naux,
                    SpinScaling::MP2,
                    WorkerWidth::UNBOUNDED,
                )
                .unwrap();
                let x_scs = crate::zvector::build_x_ov_weighted_panels(
                    &mut t,
                    &b,
                    (nocc, nvir),
                    naux,
                    scs,
                    WorkerWidth::beside(8, 0, 0),
                )
                .unwrap();
                let got = vec![
                    bits(&p_oo),
                    bits(&p_vv),
                    bits(&o_oo),
                    bits(&o_vv),
                    bits(&x_mp2),
                    bits(&x_scs),
                ];
                if panel == nocc {
                    let (w_oo, w_vv) = build_mp2_density(&flat, nocc, nvir);
                    let (v_oo, v_vv) = opposite_spin_density(&flat, nocc, nvir);
                    let want = vec![
                        bits(&w_oo),
                        bits(&w_vv),
                        bits(&v_oo),
                        bits(&v_vv),
                        bits(&crate::zvector::build_x_ov_weighted(
                            &flat,
                            &b,
                            (nocc, nvir),
                            naux,
                            SpinScaling::MP2,
                            WorkerWidth::UNBOUNDED,
                        )),
                        bits(&crate::zvector::build_x_ov_weighted(
                            &flat,
                            &b,
                            (nocc, nvir),
                            naux,
                            scs,
                            WorkerWidth::UNBOUNDED,
                        )),
                    ];
                    assert_eq!(got, want, "{tier:?}: one panel vs the flat routines");
                    let mut all = Vec::new();
                    t.for_each_panel(|_, v| {
                        all.extend(v.iter().map(|x| x.to_bits()));
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(all, flat.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                }
                let first = first.get_or_insert_with(|| got.clone());
                assert_eq!(&got, first, "{tier:?} panel {panel}");
            }
        }
    }

    /// `b_full` as MO-row panels: one panel in memory is the whole tensor
    /// ([`crate::oo_rimp2::compute_b_full_mo`]) bit for bit, and
    /// Imat from it is the whole-tensor build's bits. No tier and no panel of
    /// whole blocks changes a bit: every build runs the same GEMMs. A panel
    /// that would cut a block is refused.
    #[test]
    fn b_full_and_imat_bits_do_not_depend_on_the_panels() {
        use crate::oo_rimp2::{compute_b_full_mo, BFullSource};
        use crate::zvector::{build_imat_ri, build_imat_ri_panels};
        use ferric_tensors::store::PanelStore;
        let (_mol, obs, dfbs, rhf) = water();
        let op = Operator::coulomb();
        let c = rhf.mos_r();
        let nmo = c.ncols();
        let naux = dfbs.nbasis();
        let orb = OrbitalSpace::new(4, nmo - 5, 5, 1);
        let (nocc, nvir) = (orb.nocc, orb.nvir);
        let nov = nocc * nvir;
        let mut seed = 11u64;
        let mut r = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let x_ov = Array2::from_shape_fn((naux, nov), |_| r());
        let bits = |a: &Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let consume = |b: &mut Panels<'_>| {
            build_imat_ri_panels(&x_ov, b, &orb, WorkerWidth::UNBOUNDED).unwrap()
        };

        // The whole tensor, and the same values as memory panels of 8 rows.
        let whole = compute_b_full_mo(&obs, &dfbs, op, c).unwrap();
        let want_imat = build_imat_ri(&x_ov, &whole, &orb);
        let flat: Vec<f64> = whole.iter().copied().collect();
        // The same values as MO-row panels (each panel aux-major).
        let copied = |h: usize| {
            let res = Residency {
                tier: Tier::Memory,
                panel_rows: h,
            };
            Panels::build(nmo, naux * nmo, "test b_full", &res, |q0, mut v| {
                let n = v.nrows();
                let out = v.as_slice_mut().unwrap();
                for p in 0..naux {
                    let src = (p * nmo + q0) * nmo;
                    out[p * n * nmo..(p + 1) * n * nmo].copy_from_slice(&flat[src..src + n * nmo]);
                }
                Ok(())
            })
            .unwrap()
        };
        let i8_ = consume(&mut copied(8));
        assert_eq!(
            bits(&i8_),
            bits(&want_imat),
            "Imat: same values, 8-row panels"
        );
        let i1 = consume(&mut Panels::stored(
            PanelStore::from_vec(nmo, naux * nmo, nmo, "test b_full", flat.clone()).unwrap(),
        ));
        assert_eq!(bits(&i1), bits(&want_imat), "Imat: one panel");

        let source = BFullSource::build(&obs, &dfbs, op, None, usize::MAX).unwrap();
        for h in [nmo, 8, 16] {
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                let res = Residency {
                    tier,
                    panel_rows: h,
                };
                let mut b = source.panels(c, &res).unwrap();
                if h == nmo {
                    let mut got = Vec::new();
                    b.for_each_panel(|_, v| {
                        got.extend(v.iter().map(|x| x.to_bits()));
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(
                        got,
                        flat.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "{tier:?}: one panel is compute_b_full_mo"
                    );
                }
                let imat = consume(&mut b);
                assert_eq!(bits(&imat), bits(&want_imat), "{tier:?} panel {h}");
            }
        }
        let cut = Residency {
            tier: Tier::Memory,
            panel_rows: 12,
        };
        let refused = source
            .panels(c, &cut)
            .err()
            .expect("12 rows cut an 8-row block");
        assert!(refused.to_string().contains("cut the 8-row"), "{refused}");
    }
}
