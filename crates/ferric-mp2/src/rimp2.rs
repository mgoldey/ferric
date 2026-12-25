//! Resolution-of-identity MP2 (RI-MP2 / density-fitted MP2).
//!
//! Approximates the 4-center ERIs using density fitting:
//! (ia|jb) ~ sum_P B^P_ia * B^P_jb, where B^P_ia = sum_Q V^{-1/2}_PQ (Q|ia).
//!
//! This reduces the MO integral transformation from O(N^5) to O(N^4) with
//! a controllable RI approximation error that is negligible for matched
//! auxiliary basis sets.

pub use crate::intermediates::{
    compute_rpa_intermediates, compute_rpa_intermediates_fitted, compute_rpa_intermediates_spin,
    compute_rpa_intermediates_spin_fitted, spin_ov_blocks, RpaIntermediates, SpinOv,
};
pub(crate) use crate::metric::solve_metric_system;
pub use crate::metric::{
    cholesky_inverse_sqrt, cholesky_whiten, eigh_inverse_sqrt, metric_inverse_sqrt,
};
use crate::mo_factors::MoPair;
pub(crate) use crate::mo_rows::mo_transform_rows;
#[cfg(test)]
pub(crate) use crate::mo_rows::PAR_MO_TRANSFORM_WORK_THRESHOLD;
pub use crate::mo_rows::{mo_stream_scratch_bytes, MO_STREAM_CHUNK};
use crate::mo_stream::eri3_mo_block_dressed;
pub use crate::mo_stream::{
    eri3_budget_bytes, eri3_mo_ov_blocked, rotated_three_index_basis, stream_dressed_mo_band,
};
pub use crate::omega_ri::RiFit;
pub(crate) use crate::ov_store::{charge_mo_side, charge_mo_side_soft, OvSource, OvStorePlan};
pub use crate::ov_store::{mo_side_alloc_bytes, mo_side_worker_bytes, u_mo_side_worker_bytes};
pub(crate) use crate::pair_blocks::pair_block;
pub use crate::pair_blocks::{signed_pair_block, SignedBOv};
use ferric_core::mol::Molecule;
pub use ferric_core::orbitals::active_occ;
use ferric_core::orbitals::OrbitalSpace;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex;
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::store::{Panels, Residency, Tier};
use ndarray::Array2;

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
    let nmo = nmo.unwrap_or(nbas).min(nbas);
    let space = OrbitalSpace::of_closed_shell(mol, nmo, frozen_core)?;
    check_mo_side_alloc("RI-MP2", naux, space.nocc, space.nvir, false, budget_bytes)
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
/// `book/src/06-density-fitting/03-robust-fit.md`.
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
    let space = rhf.closed_shell_space(mol, config.frozen_core)?;
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = space;
    let eps = rhf.eps_r();
    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;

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
    let b_flat =
        stream_dressed_mo_band(&mut prep.src, &prep.dress, &prep.c_occ, &prep.c_vir, None)?; // (naux, nocc*nvir)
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
/// MPI ranks' agreed one). It moves no bit: every width that does follows the
/// shape.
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
            chunk: MO_STREAM_CHUNK,
        };
        OvStorePlan::decide("RI-MP2", &[(naux, nocc, nvir)], budget)?.beside_source(src, budget)
    })?;
    let RiMp2Prep {
        dims,
        c_occ,
        c_vir,
        dress,
        src,
        admitted: plan,
        mut acc,
        ..
    } = prep;
    let _charge = plan.charge("RI-MP2 B(P|ia), g_i");
    let src = std::cell::RefCell::new(Some(src));
    let tok = acc.begin("MO transform B(P|ia)");
    let mut b = crate::mo_factors::ov_panels(
        &src,
        &dress,
        &[MoPair::new(&c_occ, &c_vir)],
        MO_STREAM_CHUNK,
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
        let space = rhf.closed_shell_space(mol, config.frozen_core)?;
        let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;
        let (nocc, nvir) = (space.nocc, space.nvir);
        let dims = (nocc, nvir, space.first_occ, space.nocc_total);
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
            pair_block(&b_i, &b_tail, (i, nvir))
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
        |i| signed_pair_block(f, i * nvir..(i + 1) * nvir, f, (i, nvir)),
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
        live: crate::oo_rimp2::T2_LIVE_PANELS,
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
    /// height whose two panels fit (the one in use and the one being read). [`decide_all`](ferric_tensors::store::decide_all) then puts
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

    /// `(P_oo, P_vv)` of `kind`, charged with as many workers as `budget` and the pool leave room for beside `resident`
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
        let (results, worker) = pair_density_bytes(nocc, nvir);
        let label = "MP2 pair densities";
        let width =
            WorkerWidth::admit_in_pool(label, results, worker, budget.saturating_sub(resident))?;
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
/// `A_i = t2[(i,·), :]`, and `P_oo` per `k` over the `A_ik` blocks. On occupied
/// slabs, with the same bits on every tier, it is
/// `crate::oo_rimp2::pair_density_panels`. One BLAS thread per GEMM and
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
    let space = rhf.closed_shell_space(mol, config.frozen_core)?;
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = space;
    let naux = dfbs.nbasis();
    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;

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
    let space = rhf.closed_shell_space(mol, config.frozen_core)?;
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = space;
    let naux = dfbs.nbasis();
    let eps = rhf.eps_r();
    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;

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

    /// Catches: a live reading of memory handed down as a set budget that moves a
    /// width of a sum. The tight one places the factor in panels.
    #[test]
    fn a_live_budget_beside_an_unset_one_moves_no_bit() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        let _slot = ferric_testkit::pool::UnsetBudget::acquire();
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
        let (naux, nvir) = (dfbs.nbasis(), obs.nbasis() - 5);
        // One byte short of the whole factor beside one worker.
        let tight = naux * 5 * nvir * 8 + mo_side_worker_bytes(5, nvir) - 1;
        let plan = OvStorePlan::decide("RI-MP2", &[(naux, 5, nvir)], tight).unwrap();
        assert!(plan.panel_rows() < 5, "vacuous: {plan:?}");
        let (tight, ample) = (run(tight), run(1 << 33));
        assert_eq!(tight.to_bits(), ample.to_bits(), "{tight} vs {ample}");
    }

    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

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
    pub(crate) use ferric_testkit::tiers::{with_policy, POLICY};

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
                    let want = [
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
                    // P_oo reads A_ik as A_kiᵀ. The flat routine does not use
                    // that symmetry and stays so on purpose: as an independent
                    // check it is worth more than as a copy that agrees to the
                    // bit. So equal to rounding here; the rest, and every tier
                    // against the others, to the bit.
                    for (m, w) in [(&p_oo, &w_oo), (&o_oo, &v_oo)] {
                        let d = m.iter().zip(w).map(|(a, b)| (a - b).abs());
                        assert!(d.fold(0.0, f64::max) < 1e-14, "{tier:?}: P_oo");
                    }
                    for k in [1, 3, 4, 5] {
                        assert_eq!(got[k], want[k], "{tier:?}: item {k} vs the flat routines");
                    }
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
