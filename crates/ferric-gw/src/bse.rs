//! BSE (Bethe–Salpeter) singlet excitation energies: Tamm–Dancoff
//! ([`crate::bse::run_bse_tda`]) and full, with the B block ([`crate::bse::run_bse_full`]).
//!
//! # Full (non-Tamm–Dancoff) BSE
//!
//! [`crate::bse::run_bse_full`] solves, on the SAME G0W0@HF quasiparticles, static W and
//! `(ia)` window as [`crate::bse::run_bse_tda`] (it shares the whole driver, so the TDA
//! matrix A is built by the same code), the coupled singlet problem
//!
//! ```text
//!   A_{ia,jb} = (ε_a^QP − ε_i^QP) δ_ij δ_ab + 2(ia|jb)_v − (ab|W|ij)
//!   B_{ia,jb} =                               2(ia|bj)_v − (ib|W|aj)
//!   (A−B)^{1/2} (A+B) (A−B)^{1/2} Z = Ω² Z,   X+Y = Ω^{-1/2} (A−B)^{1/2} Z
//! ```
//!
//! the form `ferric_tddft` solves for Casida TDDFT. B couples excitations to
//! de-excitations; the same static W enters both blocks (no dynamical
//! screening). Oscillator strengths use `X+Y` with `|X|² − |Y|² = 1`. The
//! `(A−B)` matrix must be positive definite and every `Ω²` positive: a
//! violation is an RPA-type instability of the kernel and is an error, not a
//! dropped root. Dense `O(n²)` storage and `O(n³)` solve, `n = nocc·nvir`,
//! about 8 `n×n` matrices at the peak.
//!
//! The Tamm–Dancoff text below describes the shared A matrix.
//!
//! Solves the BSE-TDA eigenproblem `A·X = Ω·X` on the GW reference, where the
//! singlet TDA matrix in the particle–hole `(ia)` space is
//!
//! ```text
//!   A_{ia,jb} = (ε_a^QP − ε_i^QP) δ_ij δ_ab  +  2(ia|jb)_v  −  (ab|W|ij)
//! ```
//!
//! Conventions (verified against the COHSEX self-energy, `cohsex.rs:88`):
//!   * the **Hartree/coupling** term `2(ia|jb)` uses the BARE Coulomb v;
//!   * the **screened-exchange** term uses the static screened interaction
//!     `(ab|W|ij) = (ab|v|ij) + Σ_α w_α M[α,a,b] M[α,i,j]` with the reduced
//!     weight `w_α = 1/λ_α(0) − 1`: the bare Coulomb `v` from the complete RI
//!     basis plus the PDEP-mode correction. This equals the full weight
//!     `1/λ_α(0)` when the PDEP mode set is complete, and stays correct when it
//!     is truncated (modes dropped by `trunc_thresh` have `w_α ≈ 0` and `v`
//!     is not projected onto them), which a bare `Σ 1/λ_α M M` would not.
//!   * `M[α,p,q] = Σ_P (Ṽ_α)_P b̃^P_{pq}` is `cohsex::projection`, identical to
//!     the GW self-energy projection — reuses the validated dressed-basis path.
//!
//! The GW quasiparticle energies are taken from `run_gw` (G0W0@HF for the first
//! gate). Validation target: lowest singlet of H₂O / cc-pVDZ vs MOLGW BSE@G0W0.
//!
//! This module also holds the related TDHF/RPAx dense-(A±B) polarizability
//! family (`run_bse_c6`, `run_bse_c6_ks`, `run_rpax_static_polarizability`).
//! Of these, only `run_rpax_static_polarizability` is wired into the
//! CLI/Python surface — it is **static (ω=0) polarizability only**.
//! `run_bse_c6`/`run_bse_c6_ks` (dynamic α(iω) and C6) are deliberately
//! library-only: `docs/VALIDATION.md` records a validated negative result
//! (C6 from this exact kernel stays ~63% low regardless of the HOMO-LUMO
//! gap, worse than ferric's production dRPA/PDEP C6). See
//! `run_rpax_static_polarizability`'s doc for the full caveat.

use crate::bse_pcm::{BsePcm, PcmBlock};
use ferric_core::davidson::DavidsonSettings;
use ferric_core::mol::Molecule;
use ferric_core::orbitals::{ActiveOccupied, OrbitalSpace, Virtuals};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_rpa::PdepRpaConfig;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_solve::casida::davidson_casida;
use ferric_solve::response::davidson_tda;
use ndarray::{Array1, Array2, Array3, Axis};
use ndarray_linalg::{Eigh, Solve, UPLO};

use crate::cohsex::projection;
use crate::method::GwMethod;
use crate::{mo_b, w_pdep, GwConfig};

/// Fail-fast pre-flight guard for the dense particle–hole matrices these BSE/CIS
/// drivers build over the (ia) space of size `n = nocc·nvir`. `n_dense` is the
/// number of co-resident n×n f64 buffers at the peak: 1 for the single TDA
/// `a_mat` (:162, :243), 3 for the C6 drivers (apb + amb + per-frequency sysm,
/// :370-371/:409, :547-548/:584). Placed here so an M3/M5 restructure updates
/// the count in the same diff.
fn check_bse_dense_alloc(
    label: &str,
    n: usize,
    n_dense: usize,
    explicit_budget: Option<usize>,
) -> Result<(), FerricError> {
    let peak = n
        .saturating_mul(n)
        .saturating_mul(n_dense)
        .saturating_mul(8); // f64
    ferric_core::memory::check_alloc(
        &format!("{label} (dense (ia) matrix, n=nocc·nvir={n})"),
        peak,
        ferric_core::memory::resolve_budget_bytes(explicit_budget),
    )
}

/// Roots of [`BseSolver::Davidson`] unless a count is named.
pub const DEFAULT_DAVIDSON_ROOTS: usize = 8;

/// How the BSE eigenproblem is solved.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum BseSolver {
    /// Build the dense `(ia)` matrices (`n = nocc·nvir`) and diagonalize them:
    /// every root, `O(n²)` memory and `O(n³)` time. The default.
    #[default]
    Dense,
    /// Matrix-free block Davidson for the lowest `n_roots`. The products never
    /// form the `(ia)` matrices: the Coulomb term runs through the RI factors
    /// `B^P_ia`, and the screened exchange `(ab|W|ij)` through the bare RI
    /// factors plus the low-rank PDEP modes `w_α M^α` (`W = v + Σ_α w_α M^α M^α`,
    /// truncated by the PDEP `trunc_thresh`). Memory is `O((N_aux + N_pdep) ·
    /// nmo²)` plus the Davidson subspace, and each product costs
    /// `O((N_aux + N_pdep) · nocc · nvir · nmo)`.
    Davidson {
        /// Roots wanted (the lowest). An unconverged root is an error.
        n_roots: usize,
        /// Iteration controls.
        settings: DavidsonSettings,
    },
}

/// The choices of a BSE run beyond the problem (`BseMethod`) and the starting
/// point: the eigensolver and an optional implicit solvent. `default()` is the
/// dense solver in vacuum.
#[derive(Debug, Clone, Default)]
pub struct BseOptions {
    /// The eigensolver.
    pub solver: BseSolver,
    /// IEF-PCM response term of the kernel ([`BsePcm`]); `None` is vacuum. The
    /// reference SCF must have been converged with `BsePcm::pcm`.
    pub pcm: Option<BsePcm>,
}

impl BseSolver {
    /// `"dense"` or `"davidson"`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Davidson { .. } => "davidson",
        }
    }
}

/// Which singlet BSE eigenproblem was solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BseMethod {
    /// Tamm–Dancoff: `A X = Ω X` ([`run_bse_tda`]).
    Tda,
    /// Full: A and B coupled, `(A−B)^{1/2}(A+B)(A−B)^{1/2} Z = Ω² Z`
    /// ([`run_bse_full`]).
    Full,
}

impl BseMethod {
    /// `"tda"` or `"full"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Tda => "tda",
            Self::Full => "full",
        }
    }

    /// The driver's name in messages (`run_bse_tda` / `run_bse_full`).
    pub(crate) fn driver(self) -> &'static str {
        match self {
            Self::Tda => "run_bse_tda",
            Self::Full => "run_bse_full",
        }
    }

    /// The label in diagnostics (`BSE-TDA` / `BSE-full`).
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Tda => "BSE-TDA",
            Self::Full => "BSE-full",
        }
    }
}

/// Result of a BSE singlet excitation calculation ([`run_bse_tda`] or
/// [`run_bse_full`]; [`Self::method`] says which).
#[derive(Debug, Clone)]
#[must_use]
pub struct BseResult {
    /// The eigenproblem solved: Tamm–Dancoff or full.
    pub method: BseMethod,
    /// Singlet excitation energies Ω_n (Hartree), ascending.
    pub omega: Vec<f64>,
    /// Tamm–Dancoff roots at or below zero (Hartree), ascending. The dense
    /// solver's `omega` holds them too; the Davidson solver leaves them out of
    /// it, and these are unconverged upper bounds. Always empty for the full
    /// problem, where a negative `Ω²` is an error.
    pub nonpositive_roots: Vec<f64>,
    /// Number of active occupied orbitals in the BSE window (frozen core excluded).
    pub nocc: usize,
    /// Number of virtual orbitals in the BSE window (all virtuals).
    pub nvir: usize,
    /// GW quasiparticle energies used for the diagonal (Ha), active orbitals
    /// only: entry `p` is absolute MO `frozen_core + p`, the HOMO is
    /// `eps_qp[nocc - 1]` and the LUMO `eps_qp[nocc]`. A frozen orbital gets no
    /// quasiparticle energy and has no entry.
    pub eps_qp: Vec<f64>,
    /// Length-gauge oscillator strengths f_n (dimensionless), same ordering
    /// and length as `omega`. See `tda_oscillator_strengths` for the
    /// convention and its PySCF cross-check.
    pub oscillator_strength: Vec<f64>,
    /// ABSOLUTE MO indices whose G0W0 quasiparticle solve is flagged as
    /// poorly determined and which nonetheless entered the TDA diagonal.
    /// See [`flag_suspect_qp`] for the criteria and
    /// `reference/bse/qp-window-hypotheses.md` for the measurement that sets
    /// the scale of their effect on Ω. Empty in the healthy case.
    ///
    /// This is observability only: the returned `omega` is unaffected by the
    /// flag, and a non-empty list does NOT by itself mean the excitation
    /// energies are wrong — the measured attenuation from a far-from-Fermi
    /// QP energy to the lowest Ω is ~4 orders of magnitude.
    pub qp_suspect_mos: Vec<usize>,
    /// The eigensolver that ran: `"dense"` (every root) or `"davidson"` (the
    /// lowest `n_roots`, matrix-free).
    pub solver: &'static str,
    /// Davidson iterations (0 for the dense solver).
    pub iterations: usize,
    /// Final residual norm of each Davidson root (empty for the dense solver).
    pub residuals: Vec<f64>,
    /// Dielectric of the PCM response term (`None` in vacuum).
    pub pcm_response_epsilon: Option<f64>,
    /// Whether the solvent also entered the quasiparticle energies and the
    /// direct term (`BsePcm::state_specific`), not only the local-field term.
    pub pcm_state_specific: bool,
    /// Whether that polarisation self-energy was the full static COHSEX sum
    /// (`BsePcm::full_self_energy`) and not its `n = p` term.
    pub pcm_full_self_energy: bool,
}

impl BseResult {
    /// Lowest singlet excitation energy in eV.
    pub fn lowest_ev(&self) -> f64 {
        self.omega[0] * 27.211_386_245_988
    }

    /// Oscillator strength of the lowest singlet.
    pub fn lowest_oscillator_strength(&self) -> f64 {
        self.oscillator_strength[0]
    }
}

impl std::fmt::Display for BseResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: {} excitations, lowest {:.4} eV (f = {:.6})",
            self.method.label(),
            self.omega.len(),
            self.lowest_ev(),
            self.lowest_oscillator_strength()
        )
    }
}

/// Length-gauge TDA/CIS oscillator strengths for every state in a solved
/// singlet particle–hole eigenproblem.
///
/// Standard closed-shell singlet TDA/CIS transition-dipole convention
/// (Szabo & Ostlund; Dreuw & Head-Gordon, Chem. Rev. 105, 4009 (2005) §2;
/// numerically cross-checked against PySCF's
/// `tdscf.rhf.TDA.oscillator_strength`, length gauge — see
/// `crates/ferric-gw/tests/bse_oscillator_strength.rs`):
///
/// ```text
///   <0|r|n> = sqrt(2) * sum_{ia} X_n(i,a) * <i|r|a>
///   f_n     = (2/3) * Omega_n * |<0|r|n>|^2
/// ```
///
/// `X_n(i,a)` is column `n` of the eigenvector matrix returned by the dense
/// `a_mat.eigh(...)` solve in [`run_bse_tda`]/[`run_cis_tda`] — LAPACK
/// `dsyev`/`dsyevd` normalizes each column to unit L2 norm
/// (`sum_{ia} X_n(i,a)^2 = 1`), which is the normalization this formula
/// assumes. The `sqrt(2)` factor is the closed-shell singlet spin-adaptation
/// factor (both spin channels contribute identically to a singlet
/// particle–hole excitation) — verified numerically against PySCF: PySCF's
/// internally-stored `xy` amplitude is `x1 * sqrt(0.5)` where `x1` is the
/// same unit-normalized eigenvector ferric's `eigh` returns, and
/// `_contract_multipole` contracts with an extra explicit factor of 2, i.e.
/// PySCF's effective prefactor is `2 * sqrt(0.5) = sqrt(2)` — matching this
/// implementation exactly (not just approximately) once the eigenvector
/// normalization convention is aligned.
///
/// `evecs` is `(n, n)` with `n = nocc*nvir`, row-major flat index
/// `ia = i*nvir + a` (LOCAL occ/vir indices within the active window, same
/// convention as `fill_row` in [`run_bse_tda`]/[`run_cis_tda`]). `mu_ao` are
/// the 3 AO dipole matrices about an arbitrary common origin (irrelevant —
/// occ/vir transition dipoles are origin-independent by orbital
/// orthogonality, also verified numerically). `mo_coeff` is the FULL
/// nbasis×nmo MO coefficient matrix, of which `(occ, vir)` are the columns of
/// the `(ia)` space.
fn tda_oscillator_strengths(
    evals: &Array1<f64>,
    evecs: &Array2<f64>,
    mu_ao: &[Array2<f64>; 3],
    mo_coeff: &Array2<f64>,
    (occ, vir): (ActiveOccupied, Virtuals),
) -> Vec<f64> {
    let (nocc, nvir) = (occ.len(), vir.len());
    let n = nocc * nvir;
    debug_assert_eq!(evecs.shape(), &[n, evals.len()]);

    // Occ-virt dipole block <i|r|a> for i in the active occ window, a in the
    // active virt window (local indices), one Array2 per Cartesian axis.
    let orbo = occ.columns(mo_coeff);
    let orbv = vir.columns(mo_coeff);
    let dip_ia: [Array2<f64>; 3] = std::array::from_fn(|d| orbo.t().dot(&mu_ao[d]).dot(&orbv));

    let mut f = Vec::with_capacity(evals.len());
    for state in 0..evals.len() {
        let x = evecs.column(state);
        let mut mu = [0.0_f64; 3];
        for (d, dip) in dip_ia.iter().enumerate() {
            let mut acc = 0.0;
            for i in 0..nocc {
                for a in 0..nvir {
                    acc += x[i * nvir + a] * dip[(i, a)];
                }
            }
            mu[d] = std::f64::consts::SQRT_2 * acc;
        }
        let mu2 = mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2];
        f.push((2.0 / 3.0) * evals[state] * mu2);
    }
    f
}

/// Flag MOs whose G0W0 quasiparticle solve is poorly determined, among those
/// that will enter a BSE/TDA diagonal.
///
/// Two criteria, both already computed by `sigma::solve_qp_for_mo` and carried
/// on [`crate::GwResult`]:
///
/// 1. `qp_converged[k] == false` — the Newton iteration exhausted its 30-step
///    budget or bailed out on a near-singular slope `|1 − Σc′(ε)| < 1e-3`. The
///    returned `eps_qp` is the last iterate, not a root.
/// 2. `z_factor[k]` sits on a boundary of the clamp `solve_qp_for_mo` applies,
///    `Z = (1 − Σc′)⁻¹ clamped to [0, 1.5]`. A Z pinned at 0.0 or 1.5 means the
///    unclamped renormalization was outside the physical range, i.e. the Padé
///    model of Σc has a near-pole or a wrong-sign slope at the mean-field
///    energy. `Z_LO_FLAG`/`Z_HI_FLAG` test the clamp boundaries exactly,
///    because the clamp writes the boundary value bit-exactly when it fires.
///
/// Returned indices are ABSOLUTE MO indices and ascending. `mo_indices` and
/// the two arrays are the aligned `GwResult` fields.
///
/// # Why this is a diagnostic and not a correction
///
/// Measured on the four validation systems (H₂O/cc-pVDZ, NH₃/cc-pVDZ,
/// CH₂O/cc-pVDZ, H₂O/aug-cc-pVDZ), two independent runs of the reference
/// generator move individual far-from-Fermi QP energies by up to 3.8e-3 Ha
/// while the lowest five Ω move by at most 1.1e-7 Ha — the lowest TDA
/// eigenvectors carry ≲ 7e-3 of their norm on the rows those MOs touch, so the
/// first-order response is ~4 orders of magnitude smaller than the QP noise.
/// Replacing the out-of-window QP energies by the usual rigid scissor instead
/// moves the lowest five Ω by 1.5e-4 to 9.4e-3 Ha, i.e. the "fix" is larger
/// than the defect at every window size measured. So the right action is to
/// SAY which MOs are poorly determined, not to substitute a coarser model for
/// them. Numbers and recipe: `reference/bse/qp-window-hypotheses.md`.
pub fn flag_suspect_qp(
    mo_indices: &[usize],
    z_factor: &[f64],
    qp_converged: &[bool],
) -> Vec<usize> {
    /// Lower clamp boundary in `solve_qp_for_mo`'s `(1.0 / (1.0 - dsig)).clamp(0.0, 1.5)`.
    const Z_LO_FLAG: f64 = 0.0;
    /// Upper clamp boundary of the same expression.
    const Z_HI_FLAG: f64 = 1.5;
    let mut out: Vec<usize> = mo_indices
        .iter()
        .enumerate()
        .filter(|&(k, _)| !qp_converged[k] || z_factor[k] <= Z_LO_FLAG || z_factor[k] >= Z_HI_FLAG)
        .map(|(_, &mo)| mo)
        .collect();
    out.sort_unstable();
    out
}

/// One stderr line naming the suspect MOs that entered a BSE/TDA diagonal, with
/// the measured attenuation so a reader can judge the consequence instead of
/// guessing. Pure observability; `label` identifies the caller.
fn warn_suspect_qp_in_diagonal(label: &str, suspect: &[usize], n_total: usize) {
    if suspect.is_empty() {
        return;
    }
    eprintln!(
        "ferric-gw WARNING: {label} put {} of {n_total} quasiparticle energies on its \
         diagonal whose G0W0 Newton solve is poorly determined (MO indices {suspect:?}): \
         Newton did not converge, or the Z renormalization was clamped to a boundary of \
         [0, 1.5]. These are typically core and high-virtual MOs far from the Fermi \
         level, where the Thiele/Pade continuation of Sigma_c is ill-conditioned. \
         Measured consequence on the lowest excitations is small (run-to-run movement of \
         the lowest 5 Omega <= 1.1e-7 Ha on the validation systems, against QP movement \
         up to 3.8e-3 Ha), but the absolute QP energies of these MOs should not be quoted.",
        suspect.len(),
    );
}

/// The orbital window of a closed-shell BSE / RPAx calculation, the one place
/// that says what a frozen core removes. With `frozen_core = n` the `n` lowest
/// occupied orbitals are absent from
///
/// 1. the polarizability behind W (`PdepRpaConfig::frozen_core`),
/// 2. the intermediate states of the G0W0 self-energy and its quasiparticle
///    window ([`GwConfig::frozen_core`], [`bse_gw_config`]), and
/// 3. the `(ia)` space of the BSE itself.
///
/// The SCF stays all-electron. Absolute MO `p` is active index `p - frozen_core`,
/// the index of the dressed RI tensor, of its PDEP projection and of
/// [`BseResult::eps_qp`].
#[derive(Debug, Clone, Copy)]
struct ResponseWindow {
    space: OrbitalSpace,
}

impl ResponseWindow {
    /// The window of `scf` with `frozen_core` orbitals frozen. An error when
    /// the freeze or the basis leaves no `(ia)` pair, or when W would be built
    /// with another frozen core than the self-energy and the `(ia)` space.
    fn new(
        who: &str,
        mol: &Molecule,
        scf: &ScfResult,
        pdep_cfg: &PdepRpaConfig,
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        if pdep_cfg.frozen_core != frozen_core {
            return Err(FerricError::General(format!(
                "{who}: frozen_core = {frozen_core} but the screening (PdepRpaConfig) freezes {}; \
                 W, the self-energy and the (ia) window must freeze the same orbitals",
                pdep_cfg.frozen_core
            )));
        }
        let space = *scf.orbital_spaces(mol, frozen_core)?.closed_shell()?;
        if space.nov() == 0 {
            return Err(FerricError::General(format!("{who}: empty (ia) space")));
        }
        ferric_scf::occupations::require_gap(mol, scf, who)?;
        Ok(Self { space })
    }

    /// Quasiparticle energies by absolute MO index, from a GW run over exactly
    /// the active MOs (an error otherwise). A frozen orbital has none: its
    /// entry is NaN, so reading it by a wrong offset cannot pass for a number.
    fn qp_by_mo(&self, gw: &crate::GwResult) -> Result<Vec<f64>, FerricError> {
        let active = self.space.frozen_core()..self.space.nmo();
        if !gw.mo_indices.iter().copied().eq(active.clone()) {
            return Err(FerricError::General(format!(
                "BSE: GW returned quasiparticle energies for MOs {:?}, not for the active {active:?}",
                gw.mo_indices
            )));
        }
        let mut eps = vec![f64::NAN; active.start];
        eps.extend(gw.eps_qp.iter().copied());
        Ok(eps)
    }
}

/// The G0W0 step of a BSE: every active MO, `frozen_core..nmo`, so each `(ia)`
/// pair has a quasiparticle energy and the dressed RI tensor GW hands back
/// holds every active row. [`crate::preflight::bse`] sizes the same
/// configuration, with the basis size as `nmo`.
///
/// Padé for every state, as before the continuation option: the all-MO
/// diagonal would put every core and high virtual on contour deformation, at
/// many real-frequency W builds per state, and the lowest Ω move by
/// <= 1.1e-7 Ha under QP changes of these MOs ([`flag_suspect_qp`]). Whether
/// BSE should take the hybrid gate is left open. (That is the
/// `QpContinuation::Hybrid` option, not a hybrid functional: a KS reference
/// takes this same continuation.)
pub(crate) fn bse_gw_config(nmo: usize, frozen_core: usize, pdep_cfg: &PdepRpaConfig) -> GwConfig {
    GwConfig {
        method: GwMethod::G0W0,
        qp_mos: Some(frozen_core..nmo),
        max_ev_iter: 0,
        ev_conv_thresh: 1e-4,
        pade_npts: 0,
        qp_newton_damp: 1.0,
        qp_continuation: crate::QpContinuation::Pade,
        frozen_core,
        memory_budget_bytes: pdep_cfg.memory_budget_bytes,
        ..Default::default()
    }
}

/// `pdep`'s modes on `mob`'s dressed functions, with `mob` rotated to them when
/// they are complete ([`mo_b::MoB::rotate_to`]); [`projection`] then reads them.
fn modes_in_place(
    mob: &mut mo_b::MoB,
    pdep: &ferric_rpa::PdepRpaResult,
) -> Result<Array2<f64>, FerricError> {
    let (v_dressed, _dev) = w_pdep::redress_with_check(&mob.v_inv_sqrt, &pdep.eigenpotentials)?;
    mob.rotate_to(&v_dressed)?;
    Ok(v_dressed)
}

/// BSE reads every (p, q) pair of the dressed RI tensor: refuse one that
/// holds only some rows (its GW window must span every active MO).
fn full_rows(label: &str, mob: &mo_b::MoB) -> Result<(), FerricError> {
    if mob.rows == (0..mob.n_act) {
        Ok(())
    } else {
        Err(FerricError::General(format!(
            "{label}: the dressed MO tensor holds rows {:?} of {}, BSE needs all",
            mob.rows, mob.n_act
        )))
    }
}

/// [`run_bse_tda`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// A closed-shell system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn run_bse_tda_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    run_bse_on(
        aux,
        rhf,
        None,
        pdep_cfg,
        frozen_core,
        BseMethod::Tda,
        &BseOptions::default(),
    )
}

/// [`run_bse_full`] on the system `aux` was prepared on; the checks of
/// [`run_bse_tda_on`].
pub fn run_bse_full_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    run_bse_on(
        aux,
        rhf,
        None,
        pdep_cfg,
        frozen_core,
        BseMethod::Full,
        &BseOptions::default(),
    )
}

/// [`run_bse_tda_on`] on a closed-shell Kohn–Sham reference: G0W0@KS
/// quasiparticle energies (Σx − v_mf inside the QP equation, `vxc_diag` from
/// [`crate::vxc_mo::vxc_diagonal_mo_on_grids`] on the reference's own grids,
/// the same shift [`crate::run_gw`] takes), then the statically screened BSE
/// on the KS orbitals. `rks` is any closed-shell reference `vxc_diag` was
/// built from: a pure functional, a global hybrid or a range-separated hybrid.
///
/// The BSE kernel has no exchange–correlation term of its own: the reference
/// enters through the orbitals, the quasiparticle energies and the RPA
/// screening, as in every BSE@GW@KS code. The result is therefore a different
/// approximation from the HF-based [`run_bse_tda_on`], not a refinement of it.
pub fn run_bse_tda_ks_on(
    aux: &PreparedAux<'_>,
    rks: &ScfResult,
    vxc_diag: &ndarray::Array1<f64>,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    run_bse_on(
        aux,
        rks,
        Some(vxc_diag),
        pdep_cfg,
        frozen_core,
        BseMethod::Tda,
        &BseOptions::default(),
    )
}

/// [`run_bse_full_on`] on a closed-shell Kohn–Sham reference: the coupled A/B
/// problem on G0W0@KS quasiparticle energies. See [`run_bse_tda_ks_on`].
pub fn run_bse_full_ks_on(
    aux: &PreparedAux<'_>,
    rks: &ScfResult,
    vxc_diag: &ndarray::Array1<f64>,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    run_bse_on(
        aux,
        rks,
        Some(vxc_diag),
        pdep_cfg,
        frozen_core,
        BseMethod::Full,
        &BseOptions::default(),
    )
}

/// BSE on the system `aux` was prepared on, with every choice made explicit:
/// the starting point (`vxc_diag` `None` for the G0W0@HF route on an RHF
/// reference, `Some` for G0W0@KS on a Kohn–Sham one, the diagonal built as for
/// [`crate::run_gw`]), the problem (`method`) and the eigensolver (`solver`).
/// [`run_bse_tda_on`], [`run_bse_full_on`], [`run_bse_tda_ks_on`] and
/// [`run_bse_full_ks_on`] are this with the dense solver.
pub fn run_bse_solver_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    vxc_diag: Option<&ndarray::Array1<f64>>,
    method: BseMethod,
    opts: &BseOptions,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    run_bse_on(aux, rhf, vxc_diag, pdep_cfg, frozen_core, method, opts)
}

fn run_bse_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    vxc_diag: Option<&ndarray::Array1<f64>>,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    method: BseMethod,
    opts: &BseOptions,
) -> Result<BseResult, FerricError> {
    let sys = aux.system();
    aux.check_reference(rhf)?;
    // The kernel refuses an open-shell reference with its own message.
    if rhf.spin == ferric_scf::Spin::Restricted {
        let name = match method {
            BseMethod::Tda => "run_bse_tda_on",
            BseMethod::Full => "run_bse_full_on",
        };
        aux.check_virtual_orbitals(name, rhf)?;
    }
    run_bse(
        (sys.mol(), sys.basis(), aux.basis(), sys.op()),
        rhf,
        vxc_diag,
        pdep_cfg,
        frozen_core,
        method,
        opts,
    )
}

/// Run a BSE-TDA singlet calculation on a closed-shell RHF reference.
///
/// Computes G0W0@HF quasiparticle energies for every active MO (so every
/// particle–hole pair has a real QP energy), builds the static-screened TDA
/// matrix, and returns its eigenvalues. The lowest `frozen_core` occupied
/// orbitals are absent from W, from the sum over states of the self-energy and
/// from the (ia) space; `pdep_cfg.frozen_core` must be the same number.
///
/// The all-MO QP solve is deliberate and measured. Core and high-virtual QP
/// energies are individually ill-conditioned (the Thiele/Padé continuation of
/// Σc far from the Fermi level: two runs of the reference generator differ by
/// up to 3.8e-3 Ha on one such MO), but their effect on the lowest excitation
/// energies is ≤ 1.1e-7 Ha, whereas replacing them by a rigid scissor outside
/// a HOMO−k…LUMO+k window shifts the lowest Ω by 1.5e-4 to 9.4e-3 Ha. So every
/// QP energy is solved, and the poorly-determined ones are reported in
/// [`BseResult::qp_suspect_mos`] instead of being replaced. Measurement:
/// `reference/bse/qp-window-hypotheses.md`.
pub fn run_bse_tda(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    run_bse(
        (mol, obs, dfbs, op),
        rhf,
        None,
        pdep_cfg,
        frozen_core,
        BseMethod::Tda,
        &BseOptions::default(),
    )
}

/// Run the FULL (non-Tamm–Dancoff) singlet BSE on a closed-shell RHF
/// reference: [`run_bse_tda`]'s G0W0@HF quasiparticles, static W, frozen core
/// and `(ia)` window, with the coupling block B added and the Casida form
/// solved (module docs). Same arguments and same refusals as [`run_bse_tda`];
/// [`BseResult::omega`] is the lowest Ω of the coupled problem, and the
/// oscillator strengths use the normalized `X+Y`.
///
/// `run_bse_tda` and this function share one driver, so the QP energies, the
/// A matrix and the window are identical by construction; the full result is
/// lower than the TDA one by the B-block coupling.
pub fn run_bse_full(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    run_bse(
        (mol, obs, dfbs, op),
        rhf,
        None,
        pdep_cfg,
        frozen_core,
        BseMethod::Full,
        &BseOptions::default(),
    )
}

/// The shared driver of [`run_bse_tda`] and [`run_bse_full`].
/// Refuse Davidson controls that cannot make a converged solve, before any
/// SCF or GW work: a NaN tolerance makes every `residual > tol` test false, so
/// the iteration would "converge" on its first pass.
fn validate_solver(method: BseMethod, solver: &BseSolver) -> Result<(), FerricError> {
    if let BseSolver::Davidson { n_roots, settings } = solver {
        if *n_roots == 0 {
            return Err(FerricError::General(format!(
                "{}: Davidson n_roots must be at least 1",
                method.driver()
            )));
        }
        if !(settings.conv_tol.is_finite() && settings.conv_tol > 0.0) {
            return Err(FerricError::General(format!(
                "{}: Davidson conv_tol must be finite and positive (got {})",
                method.driver(),
                settings.conv_tol
            )));
        }
        if settings.max_iter == 0 {
            return Err(FerricError::General(format!(
                "{}: Davidson max_iter must be at least 1",
                method.driver()
            )));
        }
    }
    Ok(())
}

fn run_bse(
    (mol, obs, dfbs, op): (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    rhf: &ScfResult,
    vxc_diag: Option<&ndarray::Array1<f64>>,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    method: BseMethod,
    opts: &BseOptions,
) -> Result<BseResult, FerricError> {
    validate_solver(method, &opts.solver)?;
    if let Some(p) = &opts.pcm {
        p.check_reference(rhf.pcm.as_ref(), method.driver())?;
        if !rhf.converged {
            return Err(FerricError::General(format!(
                "{}: the solvated reference SCF did not converge; a PCM response on its orbitals \
                 would be meaningless",
                method.driver()
            )));
        }
    }
    if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(format!(
            "{}: closed-shell (RHF) only",
            method.driver()
        )));
    }
    let rhf = &*rhf.retained()?;
    let win = ResponseWindow::new(method.driver(), mol, rhf, pdep_cfg, frozen_core)?;
    let space = win.space;
    let (nocc, nvir, nmo) = (space.nocc, space.nvir, space.nmo());
    let n = space.nov();

    // 1. GW for every active MO, so every (i,a) in the window has a QP energy.
    let gw_cfg = bse_gw_config(nmo, frozen_core, pdep_cfg);
    let (mut gw, mut mob) = crate::run_gw_keep_b(
        crate::GwSystem::new(mol, obs, dfbs, op),
        rhf,
        pdep_cfg,
        &gw_cfg,
        vxc_diag,
    )?;
    // The inverse-dielectric stack (n_quad·M² doubles) is dead from here: BSE
    // reads the static eigenvalues and the eigenpotentials only. Its charge
    // ended when `run_gw` returned, so free it rather than hold it uncharged
    // through b_full, m_proj, the dense A and its eigensolve.
    gw.pdep.inv_dielectric_freq = None;

    // Conditioning diagnostic: name the MOs whose QP solve is poorly determined
    // and which are about to land on the TDA diagonal. Observability only — the
    // diagonal below is unchanged. See `flag_suspect_qp` for why this is a
    // warning rather than a substitution.
    let qp_suspect_mos = flag_suspect_qp(
        &gw.mo_indices,
        gw.z_factor.as_slice().expect("z_factor is contiguous"),
        &gw.qp_converged,
    );
    warn_suspect_qp_in_diagonal(method.label(), &qp_suspect_mos, gw.mo_indices.len());

    // QP energies by absolute MO index (NaN on a frozen orbital).
    let mut eps_qp_full = win.qp_by_mo(&gw)?;

    // 2. Active particle–hole window.
    // Fail-fast on the dense matrices: the TDA matrix a_mat (:162, one n×n
    // f64 buffer), or for the full problem A, B and the Casida solve's
    // co-resident copies ([`FULL_DENSE_MATS`]).
    // (+1: the dense PCM term is one more `n x n` matrix; the state-specific
    // direct terms hold two more beside it, see below.)
    let n_mats = dense_matrix_count(method, opts);
    if matches!(opts.solver, BseSolver::Dense) {
        check_bse_dense_alloc(method.label(), n, n_mats, pdep_cfg.memory_budget_bytes)?;
    }
    // The solvent's response term (the reference's orbitals are the solvated
    // ones; see `crate::bse_pcm`). Its planes stay charged until the driver
    // returns.
    let (pcm_block, _pcm_charge) = match opts.pcm.as_ref() {
        Some(p) => {
            let (blk, charge) = PcmBlock::build(
                p,
                mol,
                obs,
                rhf.mos_r(),
                (space.active_occupied(), space.virtuals()),
                pdep_cfg.memory_budget_bytes,
                matches!(method, BseMethod::Full),
            )?;
            (Some(blk), Some(charge))
        }
        None => (None, None),
    };
    // The dense contraction `L^T Q L` runs in column blocks beside the live A
    // matrix: fail fast on that scratch, which the `n x n` count above omits.
    if let (BseSolver::Dense, Some(blk)) = (&opts.solver, pcm_block.as_ref()) {
        ferric_core::memory::check_alloc(
            "BSE PCM dense assembly scratch",
            blk.dense_scratch_words().saturating_mul(8),
            ferric_core::memory::resolve_budget_bytes(pdep_cfg.memory_budget_bytes),
        )?;
    }
    let pcm_response_epsilon = opts.pcm.as_ref().map(|p| p.response_epsilon);
    let pcm_state_specific = pcm_block.as_ref().is_some_and(PcmBlock::is_state_specific);
    let pcm_full_self_energy = pcm_block
        .as_ref()
        .is_some_and(PcmBlock::is_full_self_energy);
    // State-specific solvent: the polarisation self-energy of every orbital of
    // the window, as the first-order-exact quasiparticle shift Z * Sigma_pol
    // (see `crate::bse_pcm`). The direct-term halves enter the kernels below.
    if let Some((sig_occ, sig_vir)) = pcm_block
        .as_ref()
        .and_then(PcmBlock::polarisation_self_energy)
    {
        let mut z_full = vec![1.0_f64; nmo];
        for (k, &mo) in gw.mo_indices.iter().enumerate() {
            // Z = 0 (a clamped solve) gives no shift, as `Z * Sigma_pol` says;
            // only a non-finite Z falls back to 1.
            let z = gw.z_factor[k];
            if z.is_finite() && z >= 0.0 {
                z_full[mo] = z;
            }
        }
        for (i, sg) in sig_occ.iter().enumerate() {
            eps_qp_full[space.occ_mo(i)] += z_full[space.occ_mo(i)] * sg;
        }
        for (a, sg) in sig_vir.iter().enumerate() {
            eps_qp_full[space.vir_mo(a)] += z_full[space.vir_mo(a)] * sg;
        }
        let ev = 27.211_386_245_988;
        eprintln!(
            "ferric BSE PCM (state-specific): polarisation shift of HOMO {:+.3} eV, LUMO {:+.3} eV",
            z_full[space.occ_mo(nocc - 1)] * sig_occ[nocc - 1] * ev,
            z_full[space.vir_mo(0)] * sig_vir[0] * ev
        );
    }

    // 3. Dressed B̃^P_{pq} over all active MO pairs (the one GW built: its
    //    window is every active MO) and its projection M[α,p,q] = Σ_P Ṽ_α b̃^P_pq,
    //    which at full rank is the same tensor rotated in place.
    full_rows(method.label(), &mob)?;
    let v_dressed = modes_in_place(&mut mob, &gw.pdep)?;
    let m_proj = projection(&mob, &v_dressed, pdep_cfg.memory_budget_bytes)?; // (M, n_act, n_act), local MO indices
    let m_modes = m_proj.shape()[0];

    // Reduced screening weight w_α = 1/λ_α(0) − 1; screened W = bare v + Σ w_α MM
    // (robust to an incomplete PDEP mode set — see run_bse_c6_ks for the rationale
    // and the basis-check diagnostic).
    let w_red: Vec<f64> = gw
        .pdep
        .eigenvalues_static
        .iter()
        .map(|&l| 1.0 / l - 1.0)
        .collect();
    assert_eq!(w_red.len(), m_modes);
    {
        let lmax = gw
            .pdep
            .eigenvalues_static
            .iter()
            .cloned()
            .fold(f64::MIN, f64::max);
        let homo = eps_qp_full[space.occ_mo(nocc - 1)];
        let lumo = eps_qp_full[space.vir_mo(0)];
        eprintln!(
            "ferric BSE diag: λ_max(0)={lmax:.4}  GW gap={:.4} Ha ({:.3} eV)  IP={:.3} eV",
            lumo - homo,
            (lumo - homo) * 27.211_386_245_988,
            -homo * 27.211_386_245_988
        );
    }

    // Diagnostic only (never changes a result, never aborts the solve): the
    // additive and the coupled static solvent self-energy of the frontier
    // orbitals (see `PcmBlock::coupled_wsolv`).
    if std::env::var_os("FERRIC_BSE_COUPLED_SCREENING_DIAG").is_some() {
        if let Some(blk) = pcm_block.as_ref().filter(|b| b.is_state_specific()) {
            // The report allocates `(n_tess, n)` planes: charge them, and skip
            // the report (never the solve) when the pool cannot hold them.
            let report_words = blk.cohsex_workspace_words();
            match ferric_core::memory::pool::reserve_global(
                "BSE static COHSEX report",
                report_words.saturating_mul(8),
            ) {
                Ok(_guard) => blk.report_static_cohsex(),
                Err(e) => eprintln!("ferric BSE PCM static COHSEX report skipped: {e}"),
            }
            let b = &mob.b_full;
            let naux = b.shape()[0];
            let words = naux * (nocc * nvir + nocc + nvir) + nocc * nvir;
            let label = "BSE coupled-screening diagnostic copies";
            match ferric_core::memory::pool::reserve_global(label, words * 8) {
                Ok(_guard) => {
                    let (o, v) = (0..nocc, nocc..nocc + nvir);
                    let b_ov = b
                        .slice(ndarray::s![.., o.clone(), v.clone()])
                        .to_owned()
                        .into_shape_with_order((naux, nocc * nvir))
                        .expect("contiguous");
                    let b_oo = Array2::from_shape_fn((naux, nocc), |(q, i)| b[[q, i, i]]);
                    let b_vv =
                        Array2::from_shape_fn((naux, nvir), |(q, a)| b[[q, nocc + a, nocc + a]]);
                    let mut delta = Array1::<f64>::zeros(nocc * nvir);
                    for i in 0..nocc {
                        for a in 0..nvir {
                            delta[i * nvir + a] =
                                rhf.eps_r()[space.vir_mo(a)] - rhf.eps_r()[space.occ_mo(i)];
                        }
                    }
                    if let Err(e) = blk.report_coupled_screening(&b_ov, &delta, &b_oo, &b_vv) {
                        eprintln!("ferric BSE PCM coupled screening diagnostic skipped: {e}");
                    }
                }
                Err(e) => eprintln!("ferric BSE PCM coupled screening diagnostic skipped: {e}"),
            }
        }
    }

    // Matrix-free route: never forms the (ia) matrices.
    if let BseSolver::Davidson { n_roots, settings } = &opts.solver {
        let out = bse_davidson(
            method,
            (&mob.b_full, m_proj.beside_b_full(), &w_red),
            &eps_qp_full,
            &space,
            (*n_roots, settings, pdep_cfg.memory_budget_bytes),
            pcm_block.as_ref(),
        )?;
        let mu_ao = oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
        let omega = out.eigenvalues.to_vec();
        ferric_core::davidson::warn_nonpositive(method.label(), &out.nonpositive, true);
        let oscillator_strength = tda_oscillator_strengths(
            &out.eigenvalues,
            &out.vectors,
            &mu_ao,
            rhf.mos_r(),
            (space.active_occupied(), space.virtuals()),
        );
        let eps_qp_act: Vec<f64> = eps_qp_full[space.frozen_core()..].to_vec();
        return Ok(BseResult {
            method,
            omega,
            nonpositive_roots: out.nonpositive,
            nocc,
            nvir,
            eps_qp: eps_qp_act,
            oscillator_strength,
            qp_suspect_mos,
            solver: "davidson",
            iterations: out.iterations,
            residuals: out.residuals,
            pcm_response_epsilon,
            pcm_state_specific,
            pcm_full_self_energy,
        });
    }

    // Bare Coulomb (pq|rs) = Σ_P b̃^P_pq b̃^P_rs from the dressed RI tensor.
    // mob.b_full indices are LOCAL (relative to the first active MO).
    // Occupied-active local indices: 0..nocc ; virtual local indices: nocc..n_act.
    let b = &mob.b_full; // (naux, n_act, n_act)
    let naux = mob.naux;
    let bare = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = 0.0;
        for pp in 0..naux {
            acc += b[(pp, p, q)] * b[(pp, r, s)];
        }
        acc
    };
    let screened = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = bare(p, q, r, s); // bare v (complete RI basis)
        for alpha in 0..m_modes {
            acc += w_red[alpha] * m_proj[(alpha, p, q)] * m_proj[(alpha, r, s)];
        }
        acc
    };

    // 4. Assemble the singlet BSE-TDA matrix A (n × n), Hermitian.
    //    local occ i: 0..nocc   local vir a: nocc + a_loc, a_loc in 0..nvir
    //    A_{ia,jb} = (ε_a − ε_i) δ + 2(ia|jb)_v − (ab|W|ij)
    //
    // Rows are independent: row `ia` is written exactly once, in full, by a
    // single (i,a) pair. Parallelize over the flat `ia` row axis of the SAME
    // preallocated matrix (order-preserving `par_chunks_mut`, no per-worker
    // copies, no reduction — bit-identical by construction). The `bare`/
    // `screened` closures are scalar contractions (no BLAS), so no
    // with_blas_threads guard is needed. Serial below PAR_ROWS_THRESHOLD.
    // Bind the guard (not `_`): the charge must live as long as the matrices,
    // and `let _ = ..` would credit the bytes back at this semicolon.
    let _dense = check_dense_response_alloc(
        match method {
            BseMethod::Tda => "BSE/TDA",
            BseMethod::Full => "BSE/full",
        },
        n,
        n_mats,
        None,
    )?;
    let mut a_mat = Array2::<f64>::zeros((n, n));
    let fill_row = |ia: usize, row: &mut [f64]| {
        let i = ia / nvir;
        let a = ia % nvir;
        let i_loc = i; // occupied-active local index
        let eps_i = eps_qp_full[space.occ_mo(i)];
        let a_loc = nocc + a; // virtual local index in the active block
        let eps_a = eps_qp_full[space.vir_mo(a)];
        for j in 0..nocc {
            let j_loc = j;
            for bb in 0..nvir {
                let b_loc = nocc + bb;
                let jb = j * nvir + bb;
                let coul = bare(i_loc, a_loc, j_loc, b_loc); // (ia|jb)
                let scr = screened(a_loc, b_loc, i_loc, j_loc); // (ab|W|ij)
                row[jb] = 2.0 * coul - scr;
            }
        }
        row[ia] += eps_a - eps_i;
    };
    const PAR_ROWS_THRESHOLD: usize = 8;
    if n >= PAR_ROWS_THRESHOLD {
        use rayon::prelude::*;
        a_mat
            .as_slice_mut()
            .expect("a_mat is contiguous (row-major default)")
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(ia, row)| fill_row(ia, row));
    } else {
        let flat = a_mat
            .as_slice_mut()
            .expect("a_mat is contiguous (row-major default)");
        for (ia, row) in flat.chunks_mut(n).enumerate() {
            fill_row(ia, row);
        }
    }

    // 4b. The full problem's coupling block, same row-independent structure:
    //     B_{ia,jb} = 2(ia|bj)_v − (ib|W|aj), symmetric in (ia) <-> (jb).
    //     (ia|bj) = (ia|jb) for real orbitals; (ib|W|aj) puts the OCC-VIRT
    //     pairs (i,b) and (a,j) on the screened operator, where A has the
    //     occ-occ / virt-virt pairs (ab|W|ij).
    let mut b_mat = (method == BseMethod::Full).then(|| {
        let mut b_mat = Array2::<f64>::zeros((n, n));
        let fill_b_row = |ia: usize, row: &mut [f64]| {
            let i = ia / nvir;
            let a = ia % nvir;
            let a_loc = nocc + a;
            for j in 0..nocc {
                for bb in 0..nvir {
                    let b_loc = nocc + bb;
                    let coul = bare(i, a_loc, j, b_loc); // (ia|jb) = (ia|bj)
                    let scr = screened(i, b_loc, a_loc, j); // (ib|W|aj)
                    row[j * nvir + bb] = 2.0 * coul - scr;
                }
            }
        };
        if n >= PAR_ROWS_THRESHOLD {
            use rayon::prelude::*;
            b_mat
                .as_slice_mut()
                .expect("b_mat is contiguous (row-major default)")
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(ia, row)| fill_b_row(ia, row));
        } else {
            let flat = b_mat
                .as_slice_mut()
                .expect("b_mat is contiguous (row-major default)");
            for (ia, row) in flat.chunks_mut(n).enumerate() {
                fill_b_row(ia, row);
            }
        }
        b_mat
    });

    // 4c. The solvent's response term sits where c_J (ia|jb) does, in A and in B
    //     (c_J = 2 for singlets), as in the TDDFT kernel.
    if let Some(p) = &pcm_block {
        {
            let term = 2.0 * p.dense();
            a_mat += &term;
            if let Some(b) = b_mat.as_mut() {
                *b += &term;
            }
        } // `term` is dropped before the direct contraction below is formed.
          // State-specific: the solvent's screening of the electron-hole
          // attraction (the self-energy half is already in `eps_qp_full`).
        if let Some((a_dir, b_dir)) = p.dense_direct() {
            a_mat += &a_dir;
            if let (Some(b), Some(bd)) = (b_mat.as_mut(), b_dir) {
                *b += &bd;
            }
        }
    }

    // 5. Eigenvalues (Hermitian). The nov×nov dense eigendecomposition is the
    //    dominant serial cost of BSE-TDA — raise BLAS threads on it under the
    //    opt-in guard.
    //    Call-path proof: this eigh runs AFTER the row-parallel `a_mat` fill
    //    above (that par region has fully joined — `a_mat` is consumed here) and
    //    `run_bse_tda` is a top-level driver invoked only from serial callers
    //    (CLI/Python/tests), never from inside a rayon par_iter. So no enclosing
    //    parallel region; opt_in_blas_threads() self-guards to 1 from a rayon
    //    worker regardless, and defaults to 1 (bit-identical to today).
    //    The full problem takes the Casida form of those same eigensolves
    //    ([`solve_bse_casida`]); `evecs` is then `X+Y` (|X|²−|Y|² = 1), which
    //    is what the oscillator strengths below contract.
    let (evals, evecs) = match b_mat.as_ref() {
        None => with_blas_threads(opt_in_blas_threads(), || a_mat.eigh(UPLO::Upper))
            .map_err(|e| FerricError::Lapack(format!("BSE-TDA eigh: {e}")))?,
        Some(b) => with_blas_threads(opt_in_blas_threads(), || solve_bse_casida(&a_mat, b))?,
    };
    // LAPACK dsyev/dsyevd (what ndarray-linalg's eigh wraps) returns
    // eigenvalues already ascending, with evecs columns in the matching
    // order — no re-sort needed, and re-sorting `omega` alone (as this used
    // to do) would have silently DEsynchronized it from `evecs`'s column
    // order once oscillator strengths needed both together. Assert the
    // ascending invariant instead of re-deriving it.
    debug_assert!(
        evals
            .as_slice()
            .unwrap()
            .windows(2)
            .all(|w| w[0] <= w[1] + 1e-9),
        "eigh eigenvalues expected ascending"
    );
    let omega: Vec<f64> = evals.to_vec();
    let nonpositive_roots = nonpositive_of(&omega);
    ferric_core::davidson::warn_nonpositive(method.label(), &nonpositive_roots, false);

    let mu_ao = oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
    let oscillator_strength = tda_oscillator_strengths(
        &evals,
        &evecs,
        &mu_ao,
        rhf.mos_r(),
        (space.active_occupied(), space.virtuals()),
    );

    let eps_qp_act: Vec<f64> = eps_qp_full[space.frozen_core()..].to_vec();
    Ok(BseResult {
        method,
        omega,
        nonpositive_roots,
        nocc,
        nvir,
        eps_qp: eps_qp_act,
        oscillator_strength,
        qp_suspect_mos,
        solver: "dense",
        iterations: 0,
        residuals: Vec::new(),
        pcm_response_epsilon,
        pcm_state_specific,
        pcm_full_self_energy,
    })
}

/// The entries of the ascending `omega` at or below zero.
fn nonpositive_of(omega: &[f64]) -> Vec<f64> {
    let cut = ferric_core::davidson::POSITIVE_ROOT;
    omega.iter().copied().take_while(|&w| w <= cut).collect()
}

/// The RI factors of the BSE kernel, sliced into the blocks the products
/// contract. Row `Q` of every tensor is one factor: the first `naux` are the
/// bare Coulomb RI factors (weight 1, the `v` of `W = v + Σ_α w_α M^α M^α`),
/// the rest the PDEP modes (weight `w_α = 1/λ_α(0) − 1`). At full rank the bare
/// factors are rotated to the modes ([`mo_b::MoB::rotate_to`]) and the two sums
/// are one: `naux` factors of weight `1 + w_α` in the screened exchange.
struct BseFactors {
    nocc: usize,
    nvir: usize,
    /// Number of bare RI factors (the Coulomb term uses only these).
    naux: usize,
    /// `(nq, nocc, nvir)`: `L^Q_{ia}`.
    ov: Array3<f64>,
    /// `(nq, nocc, nocc)`: `L^Q_{ij}`.
    oo: Array3<f64>,
    /// `(nq, nvir, nvir)`: `L^Q_{ab}`.
    vv: Array3<f64>,
    /// Weight of each factor in the screened exchange (`1` for the bare ones).
    w: Vec<f64>,
    /// The caller's memory budget (`None`: the run's, see
    /// `ferric_core::memory::numeric_budget`).
    budget: Option<usize>,
}

impl BseFactors {
    /// From the bare factors `b` and the modes `m` of weights `w_red`, or `None`
    /// when `b` is rotated to the modes.
    fn new(
        b: &Array3<f64>,
        m: Option<&Array3<f64>>,
        w_red: &[f64],
        nocc: usize,
        nvir: usize,
    ) -> Self {
        let naux = b.shape()[0];
        let nq = naux + m.map_or(0, |m| m.shape()[0]);
        let (o, v) = (0..nocc, nocc..nocc + nvir);
        let mut ov = Array3::<f64>::zeros((nq, nocc, nvir));
        let mut oo = Array3::<f64>::zeros((nq, nocc, nocc));
        let mut vv = Array3::<f64>::zeros((nq, nvir, nvir));
        for (src, off) in std::iter::once((b, 0)).chain(m.map(|m| (m, naux))) {
            let n = src.shape()[0];
            ov.slice_mut(ndarray::s![off..off + n, .., ..])
                .assign(&src.slice(ndarray::s![.., o.clone(), v.clone()]));
            oo.slice_mut(ndarray::s![off..off + n, .., ..])
                .assign(&src.slice(ndarray::s![.., o.clone(), o.clone()]));
            vv.slice_mut(ndarray::s![off..off + n, .., ..])
                .assign(&src.slice(ndarray::s![.., v.clone(), v.clone()]));
        }
        let w = match m {
            Some(_) => [vec![1.0; naux], w_red.to_vec()].concat(),
            None => w_red.iter().map(|w| 1.0 + w).collect(),
        };
        Self {
            nocc,
            nvir,
            naux,
            ov,
            oo,
            vv,
            w,
            budget: None,
        }
    }

    /// `A`'s diagonal: `Δ_ia + 2 Σ_P (L^P_ia)² − Σ_Q w_Q L^Q_ii L^Q_aa`.
    fn diagonal(&self, delta: &Array1<f64>) -> Array1<f64> {
        let (nocc, nvir) = (self.nocc, self.nvir);
        let mut d = delta.clone();
        for q in 0..self.w.len() {
            for i in 0..nocc {
                for a in 0..nvir {
                    let mut t = -self.w[q] * self.oo[(q, i, i)] * self.vv[(q, a, a)];
                    if q < self.naux {
                        t += 2.0 * self.ov[(q, i, a)] * self.ov[(q, i, a)];
                    }
                    d[i * nvir + a] += t;
                }
            }
        }
        d
    }

    /// `(C X, S_A X, S_B X)` for a block of `(ia)` vectors `x` `(n, nvec)`:
    /// the Coulomb term `C x = Σ_P L^P_ia (L^P·x)`, and the screened
    /// exchanges `S_A = Σ_Q w_Q L^Q_oo X L^Q_vv` (the `(ab|W|ij)` of `A`) and
    /// `S_B = Σ_Q w_Q L^Q_ov Xᵀ L^Q_ov` (the `(ib|W|aj)` of `B`, `None`
    /// unless `with_b`). Each is `(n, nvec)`.
    ///
    /// Batched over the factors and the whole block of vectors, so every
    /// contraction is a large GEMM ([`ferric_core::linalg::par_gemm`]: fixed
    /// column blocks, so the bits do not depend on the thread count):
    ///
    /// * Coulomb: `G = L_ov X` `(naux, nvec)`, `C = L_ovᵀ G` (K = `n`, then `naux`).
    /// * `S_A`, per chunk of `qc` factors: `Y = X_(n,i),a · [L^q_ab]_a,(q,b)`
    ///   (K = `v`), then `S_A += [w_q L^q_ij]_i,(q,j) · Y_(q,j),(n,b)` (K = `qc·o`).
    /// * `S_B`, per chunk: `T = [L^q_ia]_(q,i),a · Xᵀ_a,(n,j)` (K = `v`), then
    ///   `S_B += [w_q T]_(n,i),(q,j) · [L^q_jb]_(q,j),b` (K = `qc·o`).
    ///
    /// The factor sum runs in fixed chunks in order ([`Self::factor_chunk`]),
    /// the same at every budget that holds one chunk. Cost: the same FLOPs as the
    /// per-factor products, `≈ 2·nq·nvec·o·v·(o + v)` for `S_A` and `4·nq·nvec·o²·v`
    /// for `S_B`; memory `≈ 3·qc·nvec·o·v` doubles of chunk intermediates.
    fn products_block(
        &self,
        x: &Array2<f64>,
        with_b: bool,
    ) -> (Array2<f64>, Array2<f64>, Option<Array2<f64>>) {
        use ferric_core::linalg::par_gemm;
        let (o, v) = (self.nocc, self.nvir);
        let (n, nvec) = x.dim();
        assert_eq!(n, o * v, "BSE products: x is (nocc*nvir, nvec)");
        let nq = self.w.len();
        // Coulomb.
        let lov_all = self
            .ov
            .view()
            .into_shape_with_order((nq, n))
            .expect("ov is contiguous");
        let l = lov_all.slice(ndarray::s![..self.naux, ..]);
        let mut g = Array2::<f64>::zeros((self.naux, nvec));
        par_gemm(1.0, &l, &x.view(), 0.0, &mut g);
        let mut c = Array2::<f64>::zeros((n, nvec));
        par_gemm(1.0, &l.t(), &g.view(), 0.0, &mut c);
        // The block as X_(n,i),a and Xᵀ_a,(n,j).
        let mut xs = Array2::<f64>::zeros((nvec * o, v));
        let mut xt = Array2::<f64>::zeros((v, nvec * o));
        for k in 0..nvec {
            for i in 0..o {
                for a in 0..v {
                    let val = x[(i * v + a, k)];
                    xs[(k * o + i, a)] = val;
                    xt[(a, k * o + i)] = val;
                }
            }
        }
        let mut sa = Array2::<f64>::zeros((o, nvec * v)); // [i, (n,b)]
        let mut sb = Array2::<f64>::zeros((nvec * o, v)); // [(n,i), b]
        let qc = self.factor_chunk(nvec);
        let mut q0 = 0;
        while q0 < nq {
            let q1 = (q0 + qc).min(nq);
            let k = q1 - q0;
            // S_A.
            let mut lvv = Array2::<f64>::zeros((v, k * v)); // [a, (q,b)]
            let mut loo = Array2::<f64>::zeros((o, k * o)); // [i, (q,j)], weighted
            for (dq, q) in (q0..q1).enumerate() {
                lvv.slice_mut(ndarray::s![.., dq * v..(dq + 1) * v])
                    .assign(&self.vv.index_axis(Axis(0), q));
                loo.slice_mut(ndarray::s![.., dq * o..(dq + 1) * o])
                    .assign(&(&self.oo.index_axis(Axis(0), q) * self.w[q]));
            }
            let mut y = Array2::<f64>::zeros((nvec * o, k * v)); // [(n,j), (q,b)]
            par_gemm(1.0, &xs.view(), &lvv.view(), 0.0, &mut y);
            drop(lvv);
            let mut z = Array2::<f64>::zeros((k * o, nvec * v)); // [(q,j), (n,b)]
            for nn in 0..nvec {
                for j in 0..o {
                    for dq in 0..k {
                        z.slice_mut(ndarray::s![dq * o + j, nn * v..(nn + 1) * v])
                            .assign(&y.slice(ndarray::s![nn * o + j, dq * v..(dq + 1) * v]));
                    }
                }
            }
            drop(y);
            par_gemm(1.0, &loo.view(), &z.view(), 1.0, &mut sa);
            drop(z);
            // S_B.
            if with_b {
                let lov = lov_all
                    .slice(ndarray::s![q0..q1, ..])
                    .into_shape_with_order((k * o, v))
                    .expect("ov chunk is contiguous");
                let mut t = Array2::<f64>::zeros((k * o, nvec * o)); // [(q,i), (n,j)]
                par_gemm(1.0, &lov, &xt.view(), 0.0, &mut t);
                let mut aw = Array2::<f64>::zeros((nvec * o, k * o)); // [(n,i), (q,j)]
                for dq in 0..k {
                    let wq = self.w[q0 + dq];
                    for i in 0..o {
                        for nn in 0..nvec {
                            for j in 0..o {
                                aw[(nn * o + i, dq * o + j)] = wq * t[(dq * o + i, nn * o + j)];
                            }
                        }
                    }
                }
                drop(t);
                par_gemm(1.0, &aw.view(), &lov, 1.0, &mut sb);
            }
            q0 = q1;
        }
        // Back to (n, nvec) columns.
        let mut sa_out = Array2::<f64>::zeros((n, nvec));
        let mut sb_out = with_b.then(|| Array2::<f64>::zeros((n, nvec)));
        for nn in 0..nvec {
            for i in 0..o {
                for b in 0..v {
                    sa_out[(i * v + b, nn)] = sa[(i, nn * v + b)];
                    if let Some(sbo) = sb_out.as_mut() {
                        sbo[(i * v + b, nn)] = sb[(nn * o + i, b)];
                    }
                }
            }
        }
        (c, sa_out, sb_out)
    }

    /// Factors per chunk of [`Self::products_block`]: [`PAIR_SUM_BLOCK`],
    /// a constant because it sets where the ordered factor sum is cut into
    /// GEMMs. Narrowed (and reported) only when the chunk intermediates (`Y`,
    /// `Z`, `T`, the weighted copy and the sliced factors: about
    /// `3·nvec·o·v + v² + 2·nvec·o² + o²` doubles per factor) do not fit an
    /// eighth of the numeric budget.
    ///
    /// [`PAIR_SUM_BLOCK`]: ferric_core::memory::plan::PAIR_SUM_BLOCK
    fn factor_chunk(&self, nvec: usize) -> usize {
        let (o, v) = (self.nocc, self.nvir);
        let per_q = 3usize
            .saturating_mul(nvec)
            .saturating_mul(o * v)
            .saturating_add(v * v)
            .saturating_add(2usize.saturating_mul(nvec).saturating_mul(o * o))
            .saturating_add(o * o)
            .saturating_mul(8);
        use ferric_core::memory::plan::{SumBlocks, PAIR_SUM_BLOCK};
        SumBlocks::for_site(
            "bse-factor-chunks",
            self.w.len(),
            PAIR_SUM_BLOCK,
            (self.budget, 8),
            per_q.max(1),
        )
        .block
    }

    /// The per-factor products of one vector, factor by factor in order: the
    /// reference [`Self::products_block`] is checked against.
    #[cfg(test)]
    fn products_reference(&self, x: &Array1<f64>) -> (Array1<f64>, Array2<f64>, Array2<f64>) {
        let (nocc, nvir) = (self.nocc, self.nvir);
        let xm = x
            .view()
            .into_shape_with_order((nocc, nvir))
            .expect("x is (nocc*nvir)")
            .to_owned();
        let xt = xm.t().to_owned();
        let mut acc = (
            Array1::<f64>::zeros(nocc * nvir),
            Array2::<f64>::zeros((nocc, nvir)),
            Array2::<f64>::zeros((nocc, nvir)),
        );
        for q in 0..self.w.len() {
            let lov = self.ov.index_axis(Axis(0), q);
            if q < self.naux {
                let g: f64 = lov.iter().zip(xm.iter()).map(|(l, v)| l * v).sum();
                acc.0
                    .iter_mut()
                    .zip(lov.iter())
                    .for_each(|(c, l)| *c += g * l);
            }
            let w = self.w[q];
            let loo = self.oo.index_axis(Axis(0), q);
            let lvv = self.vv.index_axis(Axis(0), q);
            acc.1.scaled_add(w, &loo.dot(&xm.dot(&lvv)));
            acc.2.scaled_add(w, &lov.dot(&xt.dot(&lov)));
        }
        acc
    }
}

/// Bytes the matrix-free route holds: the sliced factors plus the Davidson
/// subspace (a few `n × max_space` blocks).
fn davidson_bytes(nq: usize, nocc: usize, nvir: usize, max_space: usize, blocks: usize) -> usize {
    let factors = nq.saturating_mul(nocc * nvir + nocc * nocc + nvir * nvir);
    let space = nocc
        .saturating_mul(nvir)
        .saturating_mul(max_space)
        .saturating_mul(blocks);
    // The projected problem: the subspace matrices, a symmetric copy, the
    // eigensolver's own copy and its divide-and-conquer work are `max_space`
    // squared each (the full problem holds two projected matrices).
    let projected = max_space
        .saturating_mul(max_space)
        .saturating_mul(2 * blocks + 2);
    factors
        .saturating_add(space)
        .saturating_add(projected)
        .saturating_mul(8)
}

/// The lowest `n_roots` BSE roots, matrix-free (see [`BseSolver::Davidson`]).
/// `eps_qp_full` is indexed by absolute MO; `(b, m, w_red)` are the bare RI
/// factors, the PDEP-projected modes (`None` when `b` is rotated to them) and
/// their reduced weights.
fn bse_davidson(
    method: BseMethod,
    (b, m, w_red): (&Array3<f64>, Option<&Array3<f64>>, &[f64]),
    eps_qp_full: &[f64],
    space: &OrbitalSpace,
    (n_roots, settings, budget): (usize, &DavidsonSettings, Option<usize>),
    pcm: Option<&PcmBlock>,
) -> Result<ferric_core::davidson::DavidsonOutcome, FerricError> {
    let (nocc, nvir, n) = (space.nocc, space.nvir, space.nov());
    // The subspace blocks as the core solver sizes them (its guess count floor
    // and its cap), not as the request words them: `B`, `A B` (and `A-B` for
    // the full problem) plus the Ritz vectors and residual correction.
    let max_space = ferric_core::davidson::workspace_columns(settings, n_roots, n);
    let blocks = match method {
        BseMethod::Tda => 4,
        BseMethod::Full => 7,
    };
    let own_modes = m.map_or(0, |m| m.shape()[0]);
    let bytes = davidson_bytes(b.shape()[0] + own_modes, nocc, nvir, max_space, blocks);
    let label = format!(
        "{} matrix-free (nocc={nocc}, nvir={nvir}, {} RI factors + {} PDEP modes)",
        method.label(),
        b.shape()[0],
        own_modes
    );
    // The historical ceiling check first (the only gate on the unbudgeted
    // path), then the shared pool: the sliced factors and the subspace are
    // charged beside the live `b_full` and `m_proj` (whose own charges are
    // already in the pool, so they are not added here) and the charge is held
    // until the solve returns.
    ferric_core::memory::check_alloc(
        &label,
        bytes,
        ferric_core::memory::resolve_budget_bytes(budget),
    )?;
    let _reservation = ferric_core::memory::pool::reserve_global(&label, bytes)?;
    let f = BseFactors {
        budget,
        ..BseFactors::new(b, m, w_red, nocc, nvir)
    };
    let mut delta = Array1::<f64>::zeros(n);
    for i in 0..nocc {
        for a in 0..nvir {
            delta[i * nvir + a] = eps_qp_full[space.vir_mo(a)] - eps_qp_full[space.occ_mo(i)];
        }
    }
    let mut diag = f.diagonal(&delta);
    if let Some(p) = pcm {
        diag.scaled_add(2.0, &p.diagonal());
        diag += &p.direct_a_diagonal();
    }
    // The reservation above assumed the lower bound of the guess count; a
    // tied diagonal starts from more columns. Reserve the difference now that
    // the diagonal is known (held with the first reservation's lifetime).
    let nominal = n_roots
        .min(n)
        .saturating_mul(2)
        .max(n_roots.min(n).saturating_add(8))
        .min(n);
    let actual = ferric_core::davidson::guess_count(&diag, n_roots);
    let _tie_reservation = if actual > nominal {
        let extra = (actual - nominal).saturating_mul(n).saturating_mul(blocks) * 8;
        Some(ferric_core::memory::pool::reserve_global(
            &format!("{label} (tied-diagonal guess columns)"),
            extra,
        )?)
    } else {
        None
    };
    match method {
        BseMethod::Tda => davidson_tda(
            |x: &Array2<f64>| {
                let mut out = Array2::<f64>::zeros(x.raw_dim());
                let (c_all, sa_all, _) =
                    f.products_block(&x.as_standard_layout().to_owned(), false);
                for (k, col) in x.columns().into_iter().enumerate() {
                    let col = col.to_owned();
                    let (c, sa) = (c_all.column(k), sa_all.column(k));
                    let mut y = &delta * &col + 2.0 * &c - sa;
                    if let Some(p) = pcm {
                        // c_J = 2 (singlet) times the PCM term.
                        y.scaled_add(2.0, &p.apply(&col));
                        y += &p.direct_a_apply(&col);
                    }
                    out.column_mut(k).assign(&y);
                }
                Ok(out)
            },
            &diag,
            n_roots,
            settings,
        ),
        BseMethod::Full => davidson_casida(
            |x: &Array2<f64>| {
                let mut apb = Array2::<f64>::zeros(x.raw_dim());
                let mut amb = Array2::<f64>::zeros(x.raw_dim());
                let (c_all, sa_all, sb_all) =
                    f.products_block(&x.as_standard_layout().to_owned(), true);
                let sb_all = sb_all.expect("with_b");
                for (k, col) in x.columns().into_iter().enumerate() {
                    let col = col.to_owned();
                    let (c, sa, sb) = (c_all.column(k), sa_all.column(k), sb_all.column(k));
                    let dx = &delta * &col;
                    let mut sum = &dx + 4.0 * &c - sa - sb;
                    let mut dif = &dx - &sa + sb;
                    if let Some(p) = pcm {
                        // A and B both carry 2 (L^T Q L): (A+B) gets 4, (A-B) none.
                        sum.scaled_add(4.0, &p.apply(&col));
                        // State-specific direct terms: A_d x and B_d x.
                        let (ad, bd) = (p.direct_a_apply(&col), p.direct_b_apply(&col));
                        sum += &ad;
                        sum += &bd;
                        dif += &ad;
                        dif -= &bd;
                    }
                    apb.column_mut(k).assign(&sum);
                    amb.column_mut(k).assign(&dif);
                }
                Ok((apb, amb))
            },
            &diag,
            n_roots,
            settings,
        ),
    }
}

/// The co-resident `(ia)` matrices of the dense solver: the TDA matrix `A`
/// (one `n x n` f64 buffer), or for the full problem A, B and the Casida
/// solve's copies ([`FULL_DENSE_MATS`]); +1 for the dense PCM term, +3 for the
/// state-specific solvent (the term, the direct contraction, `A_direct`).
/// [`crate::preflight::bse`] sizes the same count before the SCF.
pub(crate) fn dense_matrix_count(method: BseMethod, opts: &BseOptions) -> usize {
    (match method {
        BseMethod::Tda => 1,
        BseMethod::Full => FULL_DENSE_MATS,
    }) + match opts.pcm.as_ref() {
        None => 0,
        Some(p) if p.state_specific => 3,
        Some(_) => 1,
    }
}

/// `n×n` matrices held besides the `eigh` output at the peak of the full-BSE
/// Casida solve: A, B, A+B, A−B, the eigenvectors of A−B, (A−B)^{1/2}, M and
/// `X+Y` (`ferric_tddft` counts nine for the same solve, its Z being the
/// ninth); [`check_dense_response_alloc`] adds one for the `eigh` output.
const FULL_DENSE_MATS: usize = 8;

/// A negative `Ω²` smaller in magnitude than this (Ha²) is round-off of a
/// zero mode, not an instability.
const NEGATIVE_OMEGA_SQ: f64 = 1e-10;

/// The Casida form of the singlet BSE: `Ω` ascending and `X+Y` (columns, unit
/// `|X|²−|Y|²`) of `(A−B)^{1/2} (A+B) (A−B)^{1/2} Z = Ω² Z`,
/// `X+Y = Ω^{-1/2} (A−B)^{1/2} Z`. Errors, rather than drops a root, on a
/// non-positive-definite `A−B` or an `Ω² < 0` (an RPA instability of the
/// kernel on these quasiparticle gaps).
fn solve_bse_casida(
    a: &Array2<f64>,
    b: &Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), FerricError> {
    let n = a.nrows();
    let (amb_vals, amb_vecs) = (a - b)
        .eigh(UPLO::Upper)
        .map_err(|e| FerricError::Lapack(format!("BSE-full: (A-B) eigh: {e}")))?;
    if let Some(&lo) = amb_vals.iter().find(|&&v| v <= 0.0) {
        return Err(FerricError::General(format!(
            "run_bse_full: A-B has a non-positive eigenvalue {lo:.3e} Ha: the static BSE              kernel is unstable on these quasiparticle energies (Casida form undefined)"
        )));
    }
    // (A−B)^{1/2} = U diag(√λ) Uᵀ
    let mut scaled = amb_vecs.clone();
    for (mut col, &l) in scaled.columns_mut().into_iter().zip(&amb_vals) {
        col.mapv_inplace(|v| v * l.sqrt());
    }
    let amb_sqrt = scaled.dot(&amb_vecs.t());
    let m = amb_sqrt.dot(&(a + b)).dot(&amb_sqrt);
    let (omega_sq, z) = m
        .eigh(UPLO::Upper)
        .map_err(|e| FerricError::Lapack(format!("BSE-full: Casida eigh: {e}")))?;
    if let Some(&w2) = omega_sq.iter().find(|&&v| v < -NEGATIVE_OMEGA_SQ) {
        return Err(FerricError::General(format!(
            "run_bse_full: Casida form has an imaginary root (Omega^2 = {w2:.3e} Ha^2): the \
             static BSE kernel is unstable on these quasiparticle energies"
        )));
    }
    let omega = omega_sq.mapv(|v| if v > 0.0 { v.sqrt() } else { 0.0 });
    let mut xpy = amb_sqrt.dot(&z);
    for (k, mut col) in xpy.columns_mut().into_iter().enumerate() {
        let scale = if omega[k] > 0.0 {
            1.0 / omega[k].sqrt()
        } else {
            0.0
        };
        col.mapv_inplace(|v| v * scale);
    }
    debug_assert_eq!(xpy.nrows(), n);
    Ok((omega, xpy))
}

/// CIS / TDHF-TDA cross-check: the SAME singlet-TDA assembly as `run_bse_tda`
/// but with the BARE Coulomb exchange (no screening, W → v) and HF orbital
/// energies (no GW). This isolates the kernel ASSEMBLY from the GW input:
///
/// ```text
///   A_{ia,jb} = (ε_a − ε_i)^{HF} δ + 2(ia|jb)_v − (ab|ij)_v
/// ```
///
/// If this reproduces an independent CIS-TDA (e.g. PySCF), the (ia)-space layout,
/// the 2v−exchange convention, and the integral contraction are all correct, and
///
/// Pre-flight for the dense BSE/TDHF response matrices.
///
/// These paths build dense `(n, n)` matrices with `n = nocc · nvir` and then
/// diagonalize them, so the resident peak is `n_mats` matrices plus the `eigh`
/// output (eigenvectors, another `n²`). `bse.rs` had no guard at all: the
/// matrices were allocated and the OOM killer decided.
///
/// Modest next to the other offenders in this crate family — 0.206 GB for the
/// two-matrix path at benzene/aug-cc-pVDZ (n = 3591) — but it grows as
/// `(nocc·nvir)²`, i.e. the fourth power of system size, so the headroom
/// disappears quickly. `dense O(nmo⁴)` is exactly what the module docs already
/// warn about; this makes the warning enforced.
/// # Pool charge and its lifetime
///
/// Returns the RAII guard for these matrices' bytes. It is bound in the caller
/// (`let _dense = check_dense_response_alloc(..)?;`) immediately before the
/// `Array2::zeros` calls it accounts for, so the charge is released at the end
/// of the driver — which is where the matrices themselves are dropped. Binding
/// it to `_` instead of `_dense` would drop it AT THE SEMICOLON, crediting the
/// bytes back before a single one was allocated; the mutation ledger records
/// that exact change (M4) and which test catches it.
///
/// HARD (`reserve_global`), not soft. There is no fallback: `run_bse_tda` and
/// the C6 drivers fill a dense `(n, n)` matrix row-by-row and hand it to
/// LAPACK `dsyev`, which needs the whole matrix. The crate has no iterative or
/// blocked BSE solver to fall back to, so a `None` branch could only pretend.
fn check_dense_response_alloc(
    label: &str,
    n: usize,
    n_mats: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<ferric_core::memory::pool::Reservation, ferric_core::FerricError> {
    // +1 for the eigh eigenvector output, which is co-resident with the input.
    let bytes = crate::budget::dense_ab_bytes(n, n_mats.saturating_add(1));
    let label = format!(
        "{label} dense response matrices (n = nocc*nvir = {n}, {n_mats} matrices + eigh output)"
    );
    // The historical ceiling check, unchanged and first: it is the only gate on
    // the unbudgeted path, where the pool below is inert.
    ferric_core::memory::check_alloc(
        &label,
        bytes,
        ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
    )?;
    ferric_core::memory::pool::reserve_global(&label, bytes)
}

/// any `run_bse_tda` discrepancy is attributable to the screening / GW gap, not
/// the assembly. No GW, no PDEP — pure HF integrals.
pub fn run_cis_tda(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    frozen_core: usize,
) -> Result<BseResult, FerricError> {
    if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "run_cis_tda: closed-shell (RHF) only".into(),
        ));
    }
    ferric_scf::occupations::require_gap(mol, rhf, "run_cis_tda")?;
    let rhf = &*rhf.retained()?;
    let space = *rhf.orbital_spaces(mol, frozen_core)?.closed_shell()?;
    let (nocc, nvir, n) = (space.nocc, space.nvir, space.nov());
    let eps = rhf.eps_r();
    // Fail-fast on the dense TDA matrix a_mat (:243, one n×n f64 buffer). No
    // config budget on this reference path, so resolve from env/auto.
    check_bse_dense_alloc("CIS-TDA", n, 1, None)?;

    // Same "no config budget on this reference path" reasoning as the guard
    // above: `run_cis_tda` takes no config struct, so the RI build resolves
    // from env/auto rather than from a caller ceiling.
    let mob = mo_b::build_full_b(mol, obs, dfbs, op, rhf, frozen_core, None)?;
    let b = &mob.b_full;
    let naux = mob.naux;
    let bare = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = 0.0;
        for pp in 0..naux {
            acc += b[(pp, p, q)] * b[(pp, r, s)];
        }
        acc
    };

    // Same row-independent structure as `run_bse_tda` (see the comment there):
    // row `ia` is written exactly once by a single (i,a) pair, so parallelize
    // over the flat `ia` axis with order-preserving `par_chunks_mut` into the
    // SAME preallocated matrix. No BLAS inside `bare`, so no
    // with_blas_threads guard needed. Serial below PAR_ROWS_THRESHOLD.
    // Bind the guard (not `_`): the charge must live as long as the matrices,
    // and `let _ = ..` would credit the bytes back at this semicolon.
    let _dense = check_dense_response_alloc("BSE/TDA", n, 1, None)?;
    let mut a_mat = Array2::<f64>::zeros((n, n));
    let fill_row = |ia: usize, row: &mut [f64]| {
        let i = ia / nvir;
        let a = ia % nvir;
        let eps_i = eps[space.occ_mo(i)];
        let a_loc = nocc + a;
        let eps_a = eps[space.vir_mo(a)];
        for j in 0..nocc {
            for bb in 0..nvir {
                let b_loc = nocc + bb;
                let jb = j * nvir + bb;
                let coul = bare(i, a_loc, j, b_loc); // (ia|jb)
                let exch = bare(a_loc, b_loc, i, j); // (ab|ij)  bare
                row[jb] = 2.0 * coul - exch;
            }
        }
        row[ia] += eps_a - eps_i;
    };
    const PAR_ROWS_THRESHOLD: usize = 8;
    if n >= PAR_ROWS_THRESHOLD {
        use rayon::prelude::*;
        a_mat
            .as_slice_mut()
            .expect("a_mat is contiguous (row-major default)")
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(ia, row)| fill_row(ia, row));
    } else {
        let flat = a_mat
            .as_slice_mut()
            .expect("a_mat is contiguous (row-major default)");
        for (ia, row) in flat.chunks_mut(n).enumerate() {
            fill_row(ia, row);
        }
    }
    // nov×nov Hermitian eigendecomposition — same BLAS-raise treatment and
    // call-path proof as run_bse_tda's eigh: it runs after the row-parallel
    // a_mat fill (joined; a_mat consumed here) and run_cis_tda is a top-level
    // serial driver, never called from a rayon par_iter. opt_in_blas_threads()
    // self-guards to 1 from a rayon worker and defaults to 1.
    let (evals, evecs) = with_blas_threads(opt_in_blas_threads(), || a_mat.eigh(UPLO::Upper))
        .map_err(|e| FerricError::Lapack(format!("CIS-TDA eigh: {e}")))?;
    // See run_bse_tda's identical comment: eigh already returns evals
    // ascending with evecs columns in matching order; don't re-sort omega
    // alone (that would desync it from evecs before oscillator strengths are
    // built from both).
    let omega: Vec<f64> = evals.to_vec();

    let mu_ao = oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
    let oscillator_strength = tda_oscillator_strengths(
        &evals,
        &evecs,
        &mu_ao,
        rhf.mos_r(),
        (space.active_occupied(), space.virtuals()),
    );

    let eps_act = eps[space.frozen_core()..space.nmo()].to_vec();
    Ok(BseResult {
        method: BseMethod::Tda,
        nonpositive_roots: nonpositive_of(&omega),
        omega,
        nocc,
        nvir,
        eps_qp: eps_act,
        oscillator_strength,
        // CIS/TDHF-TDA runs on HF orbital energies: there is no QP solve and so
        // nothing that can be ill-conditioned. Always empty, by construction.
        qp_suspect_mos: Vec::new(),
        solver: "dense",
        iterations: 0,
        residuals: Vec::new(),
        pcm_response_epsilon: None,
        pcm_state_specific: false,
        pcm_full_self_energy: false,
    })
}

/// Result of a BSE dynamic-polarizability / C6 calculation (gate 2).
#[derive(Debug, Clone)]
#[must_use]
pub struct BseC6Result {
    /// Molecular isotropic C6 (a.u.).
    pub c6: f64,
    /// Isotropic α(iω_k) at each Casimir–Polder grid point.
    pub alpha_iso: Vec<f64>,
    /// Static isotropic α (= α(iω=0)).
    pub alpha_static: f64,
    /// Number of active occupied orbitals in the (ia) space (frozen core excluded).
    pub nocc: usize,
    /// Number of virtual orbitals in the (ia) space (all virtuals).
    pub nvir: usize,
}

/// BSE dynamic polarizability α(iω) and molecular C6 (gate 2 of the design ladder).
///
/// Uses the W-screened FULL (A±B) (not TDA) on the G0W0@HF reference and the
/// imaginary-frequency response identical in form to `dynamic_cphf_alpha_iw`:
///
/// ```text
///   (A+B)_W = Δε^GW δ + 4(ia|jb)_v − (ab|W|ij) − (ib|W|aj)
///   (A−B)_W = Δε^GW δ            + (ib|W|aj) − (ab|W|ij)
///   α(iω)   = 4 μᵀ [ (A−B)_W (A+B)_W + ω² ]⁻¹ (A−B)_W μ
///   C6      = (3/π) Σ_k w_k α_iso(iω_k)²        (Casimir–Polder)
/// ```
///
/// C6 is far less sensitive to the absolute GW gap than excitation energies (it
/// weights the whole α(iω) tail), so this is the meaningful dispersion target
/// even while the GW EA side is being tightened. `freqs`/`weights` are the
/// Casimir–Polder imaginary-frequency grid.
#[allow(clippy::too_many_arguments)]
pub fn run_bse_c6(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    freqs: &[f64],
    weights: &[f64],
) -> Result<BseC6Result, FerricError> {
    use std::f64::consts::PI;
    if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "run_bse_c6: closed-shell (RHF) only".into(),
        ));
    }
    let rhf = &*rhf.retained()?;
    let win = ResponseWindow::new("run_bse_c6", mol, rhf, pdep_cfg, frozen_core)?;
    let space = win.space;
    let (nocc, nvir, nmo) = (space.nocc, space.nvir, space.nmo());
    let n = space.nov();
    let c = rhf.mos_r();

    // GW@HF for every active MO.
    let gw_cfg = bse_gw_config(nmo, frozen_core, pdep_cfg);
    let (mut gw, mut mob) = crate::run_gw_keep_b(
        crate::GwSystem::new(mol, obs, dfbs, op),
        rhf,
        pdep_cfg,
        &gw_cfg,
        None,
    )?;
    // Dead from here, as in run_bse_tda: C6 reads the static modes only.
    gw.pdep.inv_dielectric_freq = None;
    // Same all-MO QP diagonal as run_bse_tda, so the same conditioning
    // diagnostic applies. C6 weights the whole α(iω) tail rather than one
    // low-lying root, so a single poorly-determined high-virtual QP energy
    // matters even less here than it does for Ω — this warns, and like
    // run_bse_tda it does not substitute a coarser model.
    warn_suspect_qp_in_diagonal(
        "BSE-C6",
        &flag_suspect_qp(
            &gw.mo_indices,
            gw.z_factor.as_slice().expect("z_factor is contiguous"),
            &gw.qp_converged,
        ),
        gw.mo_indices.len(),
    );
    let eps_qp = win.qp_by_mo(&gw)?;

    // Fail-fast on the dense (A±B) + per-frequency sysm buffers (:398-399, :437 —
    // 3 co-resident n×n f64 buffers).
    check_bse_dense_alloc("BSE-C6", n, 3, pdep_cfg.memory_budget_bytes)?;

    // Projected screened modes + bare integrals (same path as run_bse_tda),
    // on the dressed tensor GW built (its window is every active MO).
    full_rows("BSE-C6", &mob)?;
    let v_dressed = modes_in_place(&mut mob, &gw.pdep)?;
    let m_proj = projection(&mob, &v_dressed, pdep_cfg.memory_budget_bytes)?;
    let m_modes = m_proj.shape()[0];
    // Reduced screening weight; screened W = bare v + Σ w_α MM (mode-set-robust,
    // see run_bse_c6_ks).
    let w_red: Vec<f64> = gw
        .pdep
        .eigenvalues_static
        .iter()
        .map(|&l| 1.0 / l - 1.0)
        .collect();
    let b = &mob.b_full;
    let naux = mob.naux;
    let bare = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = 0.0;
        for pp in 0..naux {
            acc += b[(pp, p, q)] * b[(pp, r, s)];
        }
        acc
    };
    let screened = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = bare(p, q, r, s); // bare v (complete RI basis)
        for alpha in 0..m_modes {
            acc += w_red[alpha] * m_proj[(alpha, p, q)] * m_proj[(alpha, r, s)];
        }
        acc
    };

    // Full screened (A±B) in (ia)-space. local occ i:0..nocc ; vir a: nocc+a.
    // (A+B) = Δε δ + 4(ia|jb)_v − (ab|W|ij) − (ib|W|aj)
    // (A−B) = Δε δ            + (ib|W|aj) − (ab|W|ij)
    //
    // Row `ia` of BOTH apb and amb is written exactly once by a single (i,a)
    // pair — independent rows. Zip the two matrices' row-chunk iterators and
    // parallelize over the flat `ia` axis, filling the SAME two preallocated
    // matrices (order-preserving, no reduction, bit-identical by
    // construction). No BLAS inside `bare`/`screened`. Serial below
    // PAR_ROWS_THRESHOLD.
    // Bind the guard (not `_`): the charge must live as long as the matrices,
    // and `let _ = ..` would credit the bytes back at this semicolon.
    let _dense = check_dense_response_alloc("BSE/TDHF", n, 2, None)?;
    let mut apb = Array2::<f64>::zeros((n, n));
    let mut amb = Array2::<f64>::zeros((n, n));
    let fill_row = |ia: usize, apb_row: &mut [f64], amb_row: &mut [f64]| {
        let i = ia / nvir;
        let a = ia % nvir;
        let eps_i = eps_qp[space.occ_mo(i)];
        let a_loc = nocc + a;
        let eps_a = eps_qp[space.vir_mo(a)];
        for j in 0..nocc {
            for bb in 0..nvir {
                let b_loc = nocc + bb;
                let jb = j * nvir + bb;
                let coul = bare(i, a_loc, j, b_loc); // (ia|jb)
                let w_abij = screened(a_loc, b_loc, i, j); // (ab|W|ij)
                let w_ibaj = screened(i, b_loc, a_loc, j); // (ib|W|aj)
                apb_row[jb] = 4.0 * coul - w_abij - w_ibaj;
                amb_row[jb] = w_ibaj - w_abij;
            }
        }
        apb_row[ia] += eps_a - eps_i;
        amb_row[ia] += eps_a - eps_i;
    };
    const PAR_ROWS_THRESHOLD: usize = 8;
    if n >= PAR_ROWS_THRESHOLD {
        use rayon::prelude::*;
        let apb_flat = apb
            .as_slice_mut()
            .expect("apb is contiguous (row-major default)");
        let amb_flat = amb
            .as_slice_mut()
            .expect("amb is contiguous (row-major default)");
        apb_flat
            .par_chunks_mut(n)
            .zip(amb_flat.par_chunks_mut(n))
            .enumerate()
            .for_each(|(ia, (apb_row, amb_row))| fill_row(ia, apb_row, amb_row));
    } else {
        let apb_flat = apb
            .as_slice_mut()
            .expect("apb is contiguous (row-major default)");
        let amb_flat = amb
            .as_slice_mut()
            .expect("amb is contiguous (row-major default)");
        for (ia, (apb_row, amb_row)) in apb_flat
            .chunks_mut(n)
            .zip(amb_flat.chunks_mut(n))
            .enumerate()
        {
            fill_row(ia, apb_row, amb_row);
        }
    }

    // Dipole μ in (ia)-space (bare operator), per Cartesian axis.
    let dip_ao = oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
    let r_mo: [Array2<f64>; 3] = std::array::from_fn(|d| c.t().dot(&dip_ao[d]).dot(c));
    let mut mu: [Array1<f64>; 3] = std::array::from_fn(|_| Array1::zeros(n));
    for (d, m) in mu.iter_mut().enumerate() {
        for i in 0..nocc {
            for a in 0..nvir {
                m[i * nvir + a] = r_mo[d][(space.occ_mo(i), space.vir_mo(a))];
            }
        }
    }

    // α(iω) = 4 μᵀ [(A−B)(A+B)+ω²]⁻¹ (A−B) μ, isotropic average over axes.
    // Frequencies are independent (each does a full n×n GEMM + solve) — par
    // over freqs, order-preserving collect (energy.rs pattern), BLAS pinned
    // to 1 inside the rayon region to avoid nested-thread oversubscription /
    // the dgetrf stack-overflow crash site.
    let alpha_iso: Vec<f64> = {
        use rayon::prelude::*;
        const PAR_FREQ_THRESHOLD: usize = 4;
        let compute_one = |&w: &f64| -> Result<f64, FerricError> {
            let mut sysm = amb.dot(&apb);
            for k in 0..n {
                sysm[(k, k)] += w * w;
            }
            let mut iso = 0.0;
            for axis in mu.iter() {
                let rhs = amb.dot(axis);
                let t = sysm
                    .solve(&rhs)
                    .map_err(|e| FerricError::Lapack(format!("BSE α(iω) solve: {e}")))?;
                iso += 4.0 * axis.dot(&t);
            }
            Ok(iso / 3.0)
        };
        if freqs.len() >= PAR_FREQ_THRESHOLD {
            with_blas_threads(1, || {
                freqs
                    .par_iter()
                    .map(compute_one)
                    .collect::<Result<Vec<f64>, FerricError>>()
            })?
        } else {
            freqs
                .iter()
                .map(compute_one)
                .collect::<Result<Vec<f64>, FerricError>>()?
        }
    };

    let c6 = 3.0 / PI
        * (0..freqs.len())
            .map(|k| weights[k] * alpha_iso[k] * alpha_iso[k])
            .sum::<f64>();
    let alpha_static = *alpha_iso.first().unwrap_or(&0.0);
    Ok(BseC6Result {
        c6,
        alpha_iso,
        alpha_static,
        nocc,
        nvir,
    })
}

/// RPAx@KS spike: BSE-form screened-(A±B) α(iω)/C6 on a Kohn–Sham (e.g. PBE)
/// reference, using KS orbital energies DIRECTLY on the diagonal (no GW) and the
/// PDEP screening modes built from the SAME KS response. This isolates the
/// REFERENCE variable from gate 2: gate 2 was HF energies + HF-W (water C6 −64%);
/// if a PBE reference + PBE-W fixes the α deficit (α_static → ~DOSD), the
/// W-as-kernel dispersion lane is alive; if not, the screened kernel itself
/// under-polarizes and the lane is dead.
///
/// Same kernel as `run_bse_c6`:
/// ```text
///   (A+B) = Δε^KS δ + 4(ia|jb)_v − (ab|W|ij) − (ib|W|aj)
///   (A−B) = Δε^KS δ            + (ib|W|aj) − (ab|W|ij)
/// ```
/// with W from `run_pdep_rpa` on the KS reference. NB: this is RPAx-flavoured
/// TDDFT-with-screened-exchange, not a formally consistent GW@PBE BSE — the
/// cheap reference-isolation spike, deliberately.
/// `scissor` (Hartree) is added to every VIRTUAL orbital energy before assembling
/// the diagonal — a cheap proxy for the GW gap correction (KS gaps are too small;
/// the true GW gap is known exactly from run_gw). Pass 0.0 for plain KS. This
/// tests the α(iω)-falloff hypothesis: if widening the gap to the GW value fixes
/// the C6, the falloff is a gap problem (→ full GW@PBE worth building); if not,
/// it is intrinsic to the static-screened kernel.
#[allow(clippy::too_many_arguments)]
pub fn run_bse_c6_ks(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    ks: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    freqs: &[f64],
    weights: &[f64],
    scissor: f64,
) -> Result<BseC6Result, FerricError> {
    use std::f64::consts::PI;
    if !matches!(ks.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "run_bse_c6_ks: closed-shell only".into(),
        ));
    }
    let ks = &*ks.retained()?;
    let ResponseWindow { space } =
        ResponseWindow::new("run_bse_c6_ks", mol, ks, pdep_cfg, frozen_core)?;
    let (nocc, nvir, n) = (space.nocc, space.nvir, space.nov());
    let c = ks.mos_r();
    let mut eps = ks.eps_r().to_vec(); // KS orbital energies, used on the diagonal
    for e in &mut eps[space.virtuals().range()] {
        *e += scissor; // scissor: shift virtuals up to the GW gap (cheap QP proxy)
    }

    // PDEP screening modes from the KS response.
    let pdep = ferric_rpa::run_pdep_rpa(mol, obs, dfbs, op, ks, pdep_cfg)?;
    {
        let lmax = pdep
            .eigenvalues_static
            .iter()
            .cloned()
            .fold(f64::MIN, f64::max);
        let homo = eps[space.occ_mo(nocc - 1)];
        let lumo = eps[space.vir_mo(0)];
        eprintln!(
            "RPAx@KS diag: λ_max(0)={lmax:.4}  n_modes={}  KS gap={:.3} eV",
            pdep.eigenvalues_static.len(),
            (lumo - homo) * 27.211_386_245_988
        );
    }

    // Fail-fast on the dense (A±B) + per-frequency sysm buffers (:575-576, :614 —
    // 3 co-resident n×n f64 buffers).
    check_bse_dense_alloc("BSE-C6 (KS)", n, 3, pdep_cfg.memory_budget_bytes)?;

    let mut mob = mo_b::build_full_b(
        mol,
        obs,
        dfbs,
        op,
        ks,
        frozen_core,
        pdep_cfg.memory_budget_bytes,
    )?;
    let v_dressed = modes_in_place(&mut mob, &pdep)?;
    let m_proj = projection(&mob, &v_dressed, pdep_cfg.memory_budget_bytes)?;
    let m_modes = m_proj.shape()[0];
    // Screened W = bare v + reduced-screening correction. Using the COMPLETE
    // b_full for the bare part and the reduced weight w_α = 1/λ_α − 1 for the
    // mode correction makes the screened integral robust to an INCOMPLETE PDEP
    // mode set (run_pdep_rpa drops near-unit modes, so eigenpotentials span only
    // M<naux dimensions; the naive Σ(1/λ)MM form then loses bare-exchange weight
    // — see the basis-check diagnostic). The reduced weight only multiplies the
    // genuine screening, which vanishes for the dropped λ≈1 modes.
    let w_red: Vec<f64> = pdep
        .eigenvalues_static
        .iter()
        .map(|&l| 1.0 / l - 1.0)
        .collect();
    let b = &mob.b_full;
    let naux = mob.naux;
    let bare = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = 0.0;
        for pp in 0..naux {
            acc += b[(pp, p, q)] * b[(pp, r, s)];
        }
        acc
    };
    let screened = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = bare(p, q, r, s); // bare v (complete RI basis)
        for alpha in 0..m_modes {
            acc += w_red[alpha] * m_proj[(alpha, p, q)] * m_proj[(alpha, r, s)];
        }
        acc
    };
    {
        // DIAGNOSTIC: compare bare vs screened exchange on the LUMO-LUMO element,
        // and the bare (HOMO a=0,a=0 | ...) — checks M-projection consistency vs PySCF.
        let a0 = nocc; // first virtual local index
        let i0 = nocc - 1; // HOMO local
                           // BARE-LIMIT check on the off-diagonal pair coupling: Σ_α M[α,aa] M[α,ii]
                           // (unit weights) MUST equal bare(aa|ii) if m_proj spans the full RI space.
        let mproj_bare_aaii: f64 = (0..m_modes)
            .map(|al| m_proj[(al, a0, a0)] * m_proj[(al, i0, i0)])
            .sum();
        eprintln!(
            "RPAx@KS xch diag: bare(aa|ii)={:.5} W(aa|ii)={:.5}  bare(ai|ai)={:.5} W(ai|ai)={:.5}",
            bare(a0, a0, i0, i0),
            screened(a0, a0, i0, i0),
            bare(a0, i0, a0, i0),
            screened(a0, i0, a0, i0),
        );
        eprintln!(
            "RPAx@KS basis check: Σ_α M[aa]M[ii] (unit wt) = {:.5}  vs bare(aa|ii) {:.5}  (m_modes={}, naux={})",
            mproj_bare_aaii,
            bare(a0, a0, i0, i0),
            m_modes,
            naux,
        );
    }

    // Same row-independent structure as `run_bse_c6` (see the comment there):
    // row `ia` of both apb/amb written exactly once by a single (i,a) pair.
    // Bind the guard (not `_`): the charge must live as long as the matrices,
    // and `let _ = ..` would credit the bytes back at this semicolon.
    let _dense = check_dense_response_alloc("BSE/TDHF", n, 2, None)?;
    let mut apb = Array2::<f64>::zeros((n, n));
    let mut amb = Array2::<f64>::zeros((n, n));
    let fill_row = |ia: usize, apb_row: &mut [f64], amb_row: &mut [f64]| {
        let i = ia / nvir;
        let a = ia % nvir;
        let eps_i = eps[space.occ_mo(i)];
        let a_loc = nocc + a;
        let eps_a = eps[space.vir_mo(a)];
        for j in 0..nocc {
            for bb in 0..nvir {
                let b_loc = nocc + bb;
                let jb = j * nvir + bb;
                let coul = bare(i, a_loc, j, b_loc);
                let w_abij = screened(a_loc, b_loc, i, j);
                let w_ibaj = screened(i, b_loc, a_loc, j);
                apb_row[jb] = 4.0 * coul - w_abij - w_ibaj;
                amb_row[jb] = w_ibaj - w_abij;
            }
        }
        apb_row[ia] += eps_a - eps_i;
        amb_row[ia] += eps_a - eps_i;
    };
    const PAR_ROWS_THRESHOLD: usize = 8;
    if n >= PAR_ROWS_THRESHOLD {
        use rayon::prelude::*;
        let apb_flat = apb
            .as_slice_mut()
            .expect("apb is contiguous (row-major default)");
        let amb_flat = amb
            .as_slice_mut()
            .expect("amb is contiguous (row-major default)");
        apb_flat
            .par_chunks_mut(n)
            .zip(amb_flat.par_chunks_mut(n))
            .enumerate()
            .for_each(|(ia, (apb_row, amb_row))| fill_row(ia, apb_row, amb_row));
    } else {
        let apb_flat = apb
            .as_slice_mut()
            .expect("apb is contiguous (row-major default)");
        let amb_flat = amb
            .as_slice_mut()
            .expect("amb is contiguous (row-major default)");
        for (ia, (apb_row, amb_row)) in apb_flat
            .chunks_mut(n)
            .zip(amb_flat.chunks_mut(n))
            .enumerate()
        {
            fill_row(ia, apb_row, amb_row);
        }
    }

    let dip_ao = oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
    let r_mo: [Array2<f64>; 3] = std::array::from_fn(|d| c.t().dot(&dip_ao[d]).dot(c));
    let mut mu: [Array1<f64>; 3] = std::array::from_fn(|_| Array1::zeros(n));
    for (d, m) in mu.iter_mut().enumerate() {
        for i in 0..nocc {
            for a in 0..nvir {
                m[i * nvir + a] = r_mo[d][(space.occ_mo(i), space.vir_mo(a))];
            }
        }
    }

    // Frequencies independent — same par-over-freqs pattern as run_bse_c6.
    let alpha_iso: Vec<f64> = {
        use rayon::prelude::*;
        const PAR_FREQ_THRESHOLD: usize = 4;
        let compute_one = |&w: &f64| -> Result<f64, FerricError> {
            let mut sysm = amb.dot(&apb);
            for k in 0..n {
                sysm[(k, k)] += w * w;
            }
            let mut iso = 0.0;
            for axis in mu.iter() {
                let rhs = amb.dot(axis);
                let t = sysm
                    .solve(&rhs)
                    .map_err(|e| FerricError::Lapack(format!("RPAx α(iω) solve: {e}")))?;
                iso += 4.0 * axis.dot(&t);
            }
            Ok(iso / 3.0)
        };
        if freqs.len() >= PAR_FREQ_THRESHOLD {
            with_blas_threads(1, || {
                freqs
                    .par_iter()
                    .map(compute_one)
                    .collect::<Result<Vec<f64>, FerricError>>()
            })?
        } else {
            freqs
                .iter()
                .map(compute_one)
                .collect::<Result<Vec<f64>, FerricError>>()?
        }
    };
    let c6 = 3.0 / PI
        * (0..freqs.len())
            .map(|k| weights[k] * alpha_iso[k] * alpha_iso[k])
            .sum::<f64>();
    let alpha_static = *alpha_iso.first().unwrap_or(&0.0);
    Ok(BseC6Result {
        c6,
        alpha_iso,
        alpha_static,
        nocc,
        nvir,
    })
}

/// Acceptance floor (a.u.) for a α diagonal element: `α_dd` must exceed this,
/// not merely be `> 0.0`.
///
/// A diagonal element of the static polarizability is a physical response
/// magnitude, strictly positive for any bound electronic system. Anything in
/// `(-∞, ALPHA_DIAGONAL_ZERO_TOL]` is REJECTED. The window around zero is not a
/// slack band — it is *extra* strictness: a diagonal of, say, `+1e-12` a.u. is
/// not a small polarizability, it is a degenerate solve, and accepting it just
/// because it clears a bare sign test would put the guard's pass condition at
/// the mercy of rounding. The sign of such a value is arbitrary.
///
/// The error message still distinguishes "vanishing" from "negative", because
/// the two have different likely causes (a collapsed/zero-response axis vs. the
/// known excitonic instability), but both are refusals.
///
/// Scale rationale: measured α diagonals on the systems this path is used for
/// are O(0.05)–O(20) a.u. (water/cc-pVDZ (−2.68, +14.60, +16.49); water/STO-3G
/// at scissor=0.36 has an α_xx of +0.051), and the dense ω=0 solve's own
/// residual is ~1e-10. 1e-8 a.u. sits many orders below the smallest physical
/// value observed and above solver noise.
pub const ALPHA_DIAGONAL_ZERO_TOL: f64 = 1e-8;

/// Honest-failure guard on a static polarizability tensor: every Cartesian
/// diagonal element must be strictly positive.
///
/// A negative α_dd says the molecule polarizes *against* an applied field along
/// axis d, which is physically impossible for a bound closed-shell system. On
/// the RPAx@KS path it is a real, understood signal about the INPUT — a genuine
/// BSE/TDDFT excitonic instability caused by pairing a strongly static-screened
/// exchange kernel with the SAME narrow, GW-uncorrected KS gap on the response
/// diagonal, which drives `(A−B)` (and sometimes even the TDA `A`) non-positive
/// -definite. It is NOT an assembly bug: an independent numpy build of the same
/// kernel gives the same negative α_xx (−2.680881, water/cc-pVDZ@PBE, scissor
/// 0), ferric matches that build to 5e-9 relative where α is positive, and the
/// bare-exchange limit equals PySCF CPHF (see
/// `crates/ferric-gw/tests/validation_rpax_alpha.rs`). The root-cause
/// investigation is in `docs/rpax-negative-diagonal-investigation.md`.
///
/// Following the workspace "honest failure over silent-wrong" convention (see
/// CLAUDE.md Reliability Conventions: solver honesty, TS/MBD honesty), this
/// REFUSES rather than warning, clamping, or taking an absolute value: the
/// isotropic average can look perfectly reasonable while hiding an unphysical
/// tensor (water/cc-pVDZ: iso +9.47 a.u., within 2% of the DOSD reference,
/// while α_xx is −2.68), so a warning on stderr would be trivially missed by
/// any programmatic consumer and the number would be used as if valid.
///
/// The error message names the known remedies because they are established, not
/// speculative: a nonzero `scissor` (~0.3–0.4 Ha for small molecules) or a
/// diagonal sourced from real `run_gw` G0W0 QP energies both restore
/// positive-definiteness on every system that fails without one.
///
/// `context` is prefixed to the message so callers of different entry points
/// are distinguishable in a log.
pub fn check_alpha_diagonal_positive(
    context: &str,
    tensor: &[[f64; 3]; 3],
) -> Result<(), FerricError> {
    const AXES: [&str; 3] = ["x", "y", "z"];
    // `!(x > tol)` rather than `x <= tol` so NaN is REJECTED (NaN fails every
    // ordered comparison, so `x <= tol` would silently let it through).
    let bad: Vec<usize> = (0..3)
        .filter(|&d| !(tensor[d][d] > ALPHA_DIAGONAL_ZERO_TOL))
        .collect();
    if bad.is_empty() {
        return Ok(());
    }
    let detail = bad
        .iter()
        .map(|&d| {
            let v = tensor[d][d];
            let kind = if v.is_nan() {
                "NaN"
            } else if v.abs() < ALPHA_DIAGONAL_ZERO_TOL {
                "vanishing (|a| < 1e-8)"
            } else {
                "negative"
            };
            format!("alpha_{0}{0} = {v:+.6e} ({kind})", AXES[d])
        })
        .collect::<Vec<_>>()
        .join(", ");
    Err(FerricError::General(format!(
        "{context}: unphysical static polarizability -- every Cartesian diagonal element must be \
         strictly positive, but {detail}. A non-positive alpha_dd means the system responds \
         against the applied field along that axis, which cannot happen for a bound closed-shell \
         molecule. On the RPAx@KS path this is a genuine BSE/TDDFT excitonic instability from \
         pairing a static-screened exchange kernel with the same GW-uncorrected KS gap on the \
         response diagonal (NOT an assembly bug -- an independent build of the same kernel \
         reproduces it, and the bare-exchange limit matches PySCF CPHF). REMEDY: re-run with a nonzero scissor (~0.3-0.4 Ha for small \
         molecules; [gw] scissor in the CLI TOML, scissor= in Python) to widen the diagonal \
         toward the true GW gap, or source the diagonal from real G0W0 quasiparticle energies. \
         Full diagonal: ({:+.6e}, {:+.6e}, {:+.6e}). See \
         site/src/methods/rpa-gw.md",
        tensor[0][0], tensor[1][1], tensor[2][2]
    )))
}

/// Result of a static-only RPAx@KS polarizability calculation.
///
/// **Scope: static (ω=0) polarizability only.** This is deliberately narrow —
/// see the module-level and function-level docs on [`run_rpax_static_polarizability`]
/// for why the dynamic α(iω)/C6 variant (`run_bse_c6_ks`) is NOT exposed as a
/// production capability alongside this one.
#[derive(Debug, Clone)]
#[must_use]
pub struct RpaxStaticPolarizabilityResult {
    /// Cartesian α_ij(0) tensor, i,j ∈ {x,y,z}, in a.u. (e²·a₀²/E_h).
    pub tensor: [[f64; 3]; 3],
    /// Isotropic average (1/3) Tr α.
    pub iso: f64,
    /// Number of active occupied orbitals in the (ia) space (frozen core excluded).
    pub nocc: usize,
    /// Number of virtual orbitals in the (ia) space (all virtuals).
    pub nvir: usize,
}

/// [`run_rpax_static_polarizability`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `ks` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// A closed-shell system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn run_rpax_static_polarizability_on(
    aux: &PreparedAux<'_>,
    ks: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    scissor: f64,
) -> Result<RpaxStaticPolarizabilityResult, FerricError> {
    let sys = aux.system();
    aux.check_reference(ks)?;
    // The kernel refuses an open-shell reference with its own message.
    if ks.spin == ferric_scf::Spin::Restricted {
        aux.check_virtual_orbitals("run_rpax_static_polarizability_on", ks)?;
    }
    run_rpax_static_polarizability(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        ks,
        pdep_cfg,
        frozen_core,
        scissor,
    )
}

/// RPAx@KS **static** polarizability (ω=0 only) on a Kohn–Sham reference.
///
/// Same screened-(A±B) kernel as [`run_bse_c6_ks`] (KS orbital energies on the
/// diagonal, PDEP screening modes built from the SAME KS response — no GW),
/// but solves the CPHF-like linear response ONLY at ω=0 instead of looping
/// over a Casimir–Polder imaginary-frequency grid. That keeps this entry
/// point cheap (one dense linear solve per Cartesian axis, not one per
/// frequency point) and, more importantly, keeps it HONEST about what it
/// computes: static polarizability, nothing else.
///
/// ```text
///   (A+B) = Δε^KS δ + 4(ia|jb)_v − (ab|W|ij) − (ib|W|aj)
///   (A−B) = Δε^KS δ            + (ib|W|aj) − (ab|W|ij)
///   α_ij(0) = 4 μ_iᵀ [(A−B)(A+B)]⁻¹ (A−B) μ_j = 4 μ_iᵀ (A+B)⁻¹ μ_j
/// ```
///
/// # Scope — READ BEFORE USING FOR ANYTHING BEYOND α(0)
///
/// This function and its CLI/Python wiring are **static polarizability
/// only**. Do **not** use this method, or extrapolate from its output, for
/// C6/dispersion coefficients. `docs/VALIDATION.md`'s "Correlation / response
/// (RPA, GW, BSE)" table records a validated NEGATIVE result for the dynamic
/// extension of this exact kernel: the C6 built from α(iω) on the
/// same kernel stays ~63% low regardless of the HOMO-LUMO gap (a scissor-
/// shift scan from the KS gap to the true GW gap ruled out "just a gap
/// problem" — α(iω) itself falls off ~2× too fast at higher imaginary
/// frequency). That is a *worse*, mechanistically *different* C6 failure
/// than ferric's existing production dRPA/PDEP C6 pipeline (~−12 to −16%
/// deficit). The dynamic/C6 variant (`run_bse_c6_ks`) remains library-only
/// and unwired from the CLI/Python surface for exactly this reason.
///
/// The static α is implemented as specified but not physically established.
/// It matches an independent numpy build of the same kernel to 5e-9 relative
/// (H2O and NH3 at RHF, water at PBE + 0.36 Ha scissor; full-rank PDEP,
/// `crates/ferric-gw/tests/validation_rpax_alpha.rs`). Physically, at
/// `scissor = 0.36` Ha, the shift matching water's GW gap at PBE/cc-pVDZ,
/// α_iso = 5.20 a.u., 46% below DOSD 9.64, and the independent build gives
/// the same 5.20, so the deficit belongs to the kernel, not the code. At
/// `scissor = 0.0` the tensor has α_xx = −2.68 and is refused (see Errors
/// below).
///
/// `scissor` (Hartree) is added to every virtual orbital energy before
/// assembling the diagonal, matching `run_bse_c6_ks`'s knob (a cheap proxy
/// for widening the KS gap toward the true GW gap). Pass 0.0 for plain KS.
///
/// # Errors — unphysical α diagonal at `scissor = 0.0`
///
/// At the default `scissor = 0.0` this kernel can produce an α tensor with a
/// **negative diagonal element** even for small closed-shell molecules at
/// equilibrium geometry (water/cc-pVDZ, water/STO-3G, LiH/cc-pVDZ all do). That
/// is a real excitonic instability, not an assembly bug, and this function now
/// **returns `Err`** rather than handing the caller a physically impossible
/// tensor — see [`check_alpha_diagonal_positive`] for the full rationale and
/// the remedies (a nonzero `scissor` ~0.3–0.4 Ha, or a GW-corrected diagonal).
/// The refusal is deliberate: the isotropic average can look accurate while the
/// tensor is unphysical, so a silent return would be used as if valid.
#[allow(clippy::too_many_arguments)]
pub fn run_rpax_static_polarizability(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    ks: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    scissor: f64,
) -> Result<RpaxStaticPolarizabilityResult, FerricError> {
    rpax_static_polarizability_with_screening(
        mol,
        obs,
        dfbs,
        op,
        ks,
        pdep_cfg,
        frozen_core,
        scissor,
        RpaxScreening::StaticPdep,
        false,
    )
    .map(|d| d.result)
}

/// Which interaction enters the exchange-type blocks of the RPAx kernel.
///
/// VALIDATION HOOK ONLY (`crates/ferric-gw/tests/validation_rpax_alpha.rs`);
/// not exposed through the CLI or Python.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpaxScreening {
    /// The shipped kernel: static PDEP-screened W(0) of the same reference.
    StaticPdep,
    /// W → v (bare exchange, no PDEP run): the TDHF kernel. At an HF
    /// reference its static α is the coupled-perturbed HF α.
    Bare,
}

/// [`RpaxStaticPolarizabilityResult`] plus the lowest eigenvalue of each of
/// A+B and A−B. VALIDATION HOOK ONLY.
///
/// The static α depends only on A+B (`t = (A+B)⁻¹(A−B)⁻¹(A−B)μ`), so A−B is
/// observable only through `min_eig_amb`.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct RpaxStaticAlphaDetail {
    pub result: RpaxStaticPolarizabilityResult,
    /// Lowest eigenvalue of A+B (`None` unless requested).
    pub min_eig_apb: Option<f64>,
    /// Lowest eigenvalue of A−B (`None` unless requested).
    pub min_eig_amb: Option<f64>,
}

/// [`run_rpax_static_polarizability`] with the screening selectable and the
/// A±B lowest eigenvalues optionally reported. VALIDATION HOOK ONLY: with
/// `RpaxScreening::StaticPdep` and `kernel_spectrum = false` this IS the
/// public function, bit for bit. The α diagonal guard applies in every mode.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn rpax_static_polarizability_with_screening(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    ks: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    scissor: f64,
    screening: RpaxScreening,
    kernel_spectrum: bool,
) -> Result<RpaxStaticAlphaDetail, FerricError> {
    if !matches!(ks.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "run_rpax_static_polarizability: closed-shell only".into(),
        ));
    }
    let ks = &*ks.retained()?;
    let ResponseWindow { space } = ResponseWindow::new(
        "run_rpax_static_polarizability",
        mol,
        ks,
        pdep_cfg,
        frozen_core,
    )?;
    let (nocc, nvir, n) = (space.nocc, space.nvir, space.nov());
    let c = ks.mos_r();
    let mut eps = ks.eps_r().to_vec();
    for e in &mut eps[space.virtuals().range()] {
        *e += scissor;
    }

    // PDEP screening modes from the KS response (same as run_bse_c6_ks).
    let pdep = match screening {
        RpaxScreening::StaticPdep => {
            Some(ferric_rpa::run_pdep_rpa(mol, obs, dfbs, op, ks, pdep_cfg)?)
        }
        RpaxScreening::Bare => None,
    };

    // Fail-fast on the dense (A±B) buffers: apb + amb + sysm co-resident, same
    // 3 n×n f64 buffers as run_bse_c6_ks's per-frequency solve (here there's
    // only ONE "frequency", ω=0, so peak residency is identical).
    check_bse_dense_alloc(
        "RPAx static polarizability (KS)",
        n,
        3,
        pdep_cfg.memory_budget_bytes,
    )?;

    let mut mob = mo_b::build_full_b(
        mol,
        obs,
        dfbs,
        op,
        ks,
        frozen_core,
        pdep_cfg.memory_budget_bytes,
    )?;
    // `None` = RpaxScreening::Bare: W -> v, the screened closure below is
    // then the bare integral.
    let screening_modes = match &pdep {
        Some(pdep) => {
            let v_dressed = modes_in_place(&mut mob, pdep)?;
            let m_proj = projection(&mob, &v_dressed, pdep_cfg.memory_budget_bytes)?;
            let w_red: Vec<f64> = pdep
                .eigenvalues_static
                .iter()
                .map(|&l| 1.0 / l - 1.0)
                .collect();
            Some((m_proj, w_red))
        }
        None => None,
    };
    let b = &mob.b_full;
    let naux = mob.naux;
    let bare = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = 0.0;
        for pp in 0..naux {
            acc += b[(pp, p, q)] * b[(pp, r, s)];
        }
        acc
    };
    let screened = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let mut acc = bare(p, q, r, s);
        if let Some((m_proj, w_red)) = &screening_modes {
            for alpha in 0..m_proj.shape()[0] {
                acc += w_red[alpha] * m_proj[(alpha, p, q)] * m_proj[(alpha, r, s)];
            }
        }
        acc
    };

    // Bind the guard (not `_`): the charge must live as long as the matrices,
    // and `let _ = ..` would credit the bytes back at this semicolon.
    let _dense = check_dense_response_alloc("BSE/TDHF", n, 2, None)?;
    let mut apb = Array2::<f64>::zeros((n, n));
    let mut amb = Array2::<f64>::zeros((n, n));
    let fill_row = |ia: usize, apb_row: &mut [f64], amb_row: &mut [f64]| {
        let i = ia / nvir;
        let a = ia % nvir;
        let eps_i = eps[space.occ_mo(i)];
        let a_loc = nocc + a;
        let eps_a = eps[space.vir_mo(a)];
        for j in 0..nocc {
            for bb in 0..nvir {
                let b_loc = nocc + bb;
                let jb = j * nvir + bb;
                let coul = bare(i, a_loc, j, b_loc);
                let w_abij = screened(a_loc, b_loc, i, j);
                let w_ibaj = screened(i, b_loc, a_loc, j);
                apb_row[jb] = 4.0 * coul - w_abij - w_ibaj;
                amb_row[jb] = w_ibaj - w_abij;
            }
        }
        apb_row[ia] += eps_a - eps_i;
        amb_row[ia] += eps_a - eps_i;
    };
    const PAR_ROWS_THRESHOLD: usize = 8;
    if n >= PAR_ROWS_THRESHOLD {
        use rayon::prelude::*;
        let apb_flat = apb
            .as_slice_mut()
            .expect("apb is contiguous (row-major default)");
        let amb_flat = amb
            .as_slice_mut()
            .expect("amb is contiguous (row-major default)");
        apb_flat
            .par_chunks_mut(n)
            .zip(amb_flat.par_chunks_mut(n))
            .enumerate()
            .for_each(|(ia, (apb_row, amb_row))| fill_row(ia, apb_row, amb_row));
    } else {
        let apb_flat = apb
            .as_slice_mut()
            .expect("apb is contiguous (row-major default)");
        let amb_flat = amb
            .as_slice_mut()
            .expect("amb is contiguous (row-major default)");
        for (ia, (apb_row, amb_row)) in apb_flat
            .chunks_mut(n)
            .zip(amb_flat.chunks_mut(n))
            .enumerate()
        {
            fill_row(ia, apb_row, amb_row);
        }
    }

    let dip_ao = oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
    let r_mo: [Array2<f64>; 3] = std::array::from_fn(|d| c.t().dot(&dip_ao[d]).dot(c));
    let mut mu: [Array1<f64>; 3] = std::array::from_fn(|_| Array1::zeros(n));
    for (d, m) in mu.iter_mut().enumerate() {
        for i in 0..nocc {
            for a in 0..nvir {
                m[i * nvir + a] = r_mo[d][(space.occ_mo(i), space.vir_mo(a))];
            }
        }
    }

    // ω=0 ONLY: a single dense solve, no frequency loop. sysm = (A−B)(A+B)
    // (the ω²·I shift vanishes at ω=0).
    let sysm = amb.dot(&apb);
    // α_ij(0) = 4 μ_iᵀ sysm⁻¹ (A−B) μ_j, full 3×3 tensor (not just the
    // isotropic average run_bse_c6_ks reports).
    let mut t: [Array1<f64>; 3] = std::array::from_fn(|_| Array1::zeros(n));
    for d in 0..3 {
        let rhs = amb.dot(&mu[d]);
        t[d] = sysm
            .solve(&rhs)
            .map_err(|e| FerricError::Lapack(format!("RPAx static α(0) solve: {e}")))?;
    }
    let mut tensor = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tensor[i][j] = 4.0 * mu[i].dot(&t[j]);
        }
    }
    // HONEST FAILURE: refuse to hand back a physically impossible tensor. This
    // sits in the LIBRARY function, not in the CLI arm, so the CLI, the Python
    // binding (`run_tdhf_static_polarizability`) and any direct Rust caller are
    // all covered by the one check -- a CLI-only guard would leave the other
    // two silently wrong. See `check_alpha_diagonal_positive`.
    check_alpha_diagonal_positive("run_rpax_static_polarizability", &tensor)?;
    let iso = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
    let (min_eig_apb, min_eig_amb) = if kernel_spectrum {
        let lowest = |m: &Array2<f64>, what: &str| -> Result<f64, FerricError> {
            let (w, _) = m
                .eigh(UPLO::Upper)
                .map_err(|e| FerricError::Lapack(format!("RPAx {what} eigh: {e}")))?;
            Ok(w.iter().copied().fold(f64::INFINITY, f64::min))
        };
        (Some(lowest(&apb, "A+B")?), Some(lowest(&amb, "A-B")?))
    } else {
        (None, None)
    };
    Ok(RpaxStaticAlphaDetail {
        result: RpaxStaticPolarizabilityResult {
            tensor,
            iso,
            nocc,
            nvir,
        },
        min_eig_apb,
        min_eig_amb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    // FERRIC_MEM_BUDGET_GB is process-global; serialize env-mutating tests
    // (blas_threads.rs / ferric-core memory.rs pattern).
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Catches: a chunk of screened factors that follows the budget (it was
    /// every factor that fitted an eighth of it, read again at each product and
    /// never the caller's), so that two budgets cut the factor sum differently.
    #[test]
    fn bse_products_have_the_same_bits_at_every_budget_that_holds_a_chunk() {
        use ferric_core::memory::plan::PAIR_SUM_BLOCK;
        let (naux, nm, nocc, nvir, nvec) = (110, 40, 4, 11, 5);
        let nmo = nocc + nvir;
        let wave = |a: usize, b: usize, c: usize| {
            ((a * 7919 + b * 104_729 + c * 1_299_709) as f64 * 0.37).sin()
        };
        let b = Array3::from_shape_fn((naux, nmo, nmo), |(q, r, s)| wave(q, r, s));
        let m = Array3::from_shape_fn((nm, nmo, nmo), |(q, r, s)| wave(s, q, r));
        let w_red: Vec<f64> = (0..nm).map(|k| 0.3 + 0.01 * k as f64).collect();
        let xb = Array2::from_shape_fn((nocc * nvir, nvec), |(p, q)| wave(q, p, 1));
        let mut f = BseFactors::new(&b, Some(&m), &w_red, nocc, nvir);
        let (o, v) = (nocc, nvir);
        let per_q = (3 * nvec * o * v + v * v + 2 * nvec * o * o + o * o) * 8;
        // Budgets at which the old chunk was 40, 90 and every factor.
        let budget = |q: usize| Some(8 * per_q * q);
        let mut run = |b: Option<usize>| {
            f.budget = b;
            (f.factor_chunk(nvec), f.products_block(&xb, true))
        };
        let first = run(budget(40));
        assert_eq!(first.0, PAIR_SUM_BLOCK);
        for q in [90, naux + nm] {
            assert_eq!(run(budget(q)), first, "{q}");
        }
        // The cut does move bits, and the caller's budget reaches it.
        let narrow = run(budget(7));
        assert_eq!(narrow.0, 7);
        assert_ne!(narrow.1, first.1, "vacuous sums");
    }

    /// With a complete orthonormal set of modes, one set of factors rotated to
    /// them gives the products of the two sets (bare functions beside modes).
    #[test]
    fn factors_rotated_to_every_mode_give_the_products_of_both_sets() {
        use ndarray_linalg::{Eigh, UPLO};
        let (naux, nocc, nvir) = (13, 3, 5);
        let nmo = nocc + nvir;
        let wave = |k: usize| ((k * 7919 % 1009) as f64 * 0.37).sin();
        let b = Array3::from_shape_fn((naux, nmo, nmo), |(q, r, s)| {
            wave(q * 64 + r.min(s) * 8 + r.max(s))
        });
        let a = Array2::from_shape_fn((naux, naux), |(p, q)| wave(2000 + p * naux + q));
        let (_, v) = (&a + &a.t()).eigh(UPLO::Lower).unwrap();
        let flat = b.to_shape((naux, nmo * nmo)).unwrap();
        let m = v
            .t()
            .dot(&flat)
            .into_shape_with_order((naux, nmo, nmo))
            .unwrap();
        let w_red: Vec<f64> = (0..naux).map(|k| -0.05 * k as f64).collect();
        let xb = Array2::from_shape_fn((nocc * nvir, 4), |(p, q)| wave(p * 4 + q));
        let two = BseFactors::new(&b, Some(&m), &w_red, nocc, nvir);
        let one = BseFactors::new(&m, None, &w_red, nocc, nvir);
        assert_eq!((two.w.len(), one.w.len()), (2 * naux, naux));
        let (want, got) = (two.products_block(&xb, true), one.products_block(&xb, true));
        for (x, y) in [
            (&got.0, &want.0),
            (&got.1, &want.1),
            (got.2.as_ref().unwrap(), want.2.as_ref().unwrap()),
        ] {
            let worst = (x - y).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
            assert!(worst < 1e-11, "{worst:e}");
            assert!(y.iter().any(|v| v.abs() > 0.1), "vacuous");
        }
    }

    /// The batched BSE products are within the a-priori rounding bound of a
    /// compensated reference sum, element by element (as is the former
    /// factor-by-factor product, for comparison), and the same bits at 1 and
    /// 4 threads (fixed GEMM column blocks, no fold).
    #[test]
    fn batched_bse_products_match_a_compensated_reference() {
        use ferric_core::linalg::{compensated_sum_with_abs, contraction_tolerance};
        let (naux, nm, nocc, nvir, nvec) = (23, 9, 4, 11, 5);
        let nmo = nocc + nvir;
        let mut x = 3u64;
        let mut next = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let b = Array3::from_shape_fn((naux, nmo, nmo), |_| next());
        let m = Array3::from_shape_fn((nm, nmo, nmo), |_| next());
        let w_red: Vec<f64> = (0..nm).map(|k| 0.3 + 0.05 * k as f64).collect();
        let f = BseFactors::new(&b, Some(&m), &w_red, nocc, nvir);
        let xb = Array2::from_shape_fn((nocc * nvir, nvec), |_| next());
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| f.products_block(&xb, true))
        };
        let (c1, sa1, sb1) = at(1);
        let (c4, sa4, sb4) = at(4);
        let bits = |a: &Array2<f64>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&c1), bits(&c4));
        assert_eq!(bits(&sa1), bits(&sa4));
        assert_eq!(bits(&sb1.clone().unwrap()), bits(&sb4.unwrap()));
        let sb1 = sb1.unwrap();
        let (o, v, nq) = (nocc, nvir, naux + nm);
        let (lov, loo, lvv, w) = (&f.ov, &f.oo, &f.vv, &f.w);
        let mut worst = 0.0_f64;
        let mut check =
            |got: f64, old: f64, (exact, abs): (f64, f64), n_terms: usize, what: &str| {
                let tol = contraction_tolerance(n_terms, 4, abs);
                let err = (got - exact).abs();
                assert!(err <= tol, "{what}: {err:e} > {tol:e}");
                assert!((old - exact).abs() <= tol, "{what} (per-factor reference)");
                worst = worst.max(err / tol);
            };
        for k in 0..nvec {
            let xk = xb.column(k);
            let (c, sa, sb) = f.products_reference(&xk.to_owned());
            for i in 0..o {
                for a in 0..v {
                    let ia = i * v + a;
                    let cref = compensated_sum_with_abs((0..naux).flat_map(|p| {
                        (0..o * v).map(move |jb| lov[(p, i, a)] * lov[(p, jb / v, jb % v)] * xk[jb])
                    }));
                    check(c1[(ia, k)], c[ia], cref, naux * o * v, "C");
                    // S_A[i,b] = Σ_q w_q Σ_j Σ_a L_oo[q,i,j] X[j,a] L_vv[q,a,b] (b = a here).
                    let saref = compensated_sum_with_abs((0..nq).flat_map(|q| {
                        (0..o * v).map(move |jc| {
                            w[q] * loo[(q, i, jc / v)] * xk[jc] * lvv[(q, jc % v, a)]
                        })
                    }));
                    check(sa1[(ia, k)], sa[(i, a)], saref, nq * o * v, "S_A");
                    // S_B[i,b] = Σ_q w_q Σ_j Σ_c L_ov[q,i,c] X[j,c] L_ov[q,j,b].
                    let sbref = compensated_sum_with_abs((0..nq).flat_map(|q| {
                        (0..o * v).map(move |jc| {
                            w[q] * lov[(q, i, jc % v)] * xk[jc] * lov[(q, jc / v, a)]
                        })
                    }));
                    check(sb1[(ia, k)], sb[(i, a)], sbref, nq * o * v, "S_B");
                }
            }
        }
        assert!(worst > 0.0, "vacuous: every element exact");
    }

    // ── alpha-diagonal positivity guard (unit level) ──────────────────────
    //
    // These are the CHEAP half of the guard's evidence. The expensive half --
    // that the guard actually fires on a real SCF-derived negative diagonal at
    // scissor=0.0 and stays quiet at scissor=0.36 -- lives in
    // tests/rpax_alpha_diagonal_guard.rs, which runs the full RPAx path.

    /// The guard must stay QUIET on a healthy tensor. Uses the MEASURED
    /// scissor-corrected water/cc-pVDZ diagonal, not a made-up one, so this
    /// pass condition is reachable for the right reason. Off-diagonals are
    /// deliberately nonzero and one is large+negative: an off-diagonal element
    /// of alpha is NOT sign-constrained and must not trip the guard.
    #[test]
    fn alpha_diagonal_guard_quiet_on_healthy_tensor() {
        let t = [
            [7.2461, -0.5, 0.1],
            [-0.5, 9.8842, -3.0],
            [0.1, -3.0, 8.6013],
        ];
        assert!(
            check_alpha_diagonal_positive("unit", &t).is_ok(),
            "guard fired on a physically fine tensor -- an always-firing guard is useless"
        );
    }

    /// The guard must FIRE on the measured water/cc-pVDZ scissor=0.0 diagonal,
    /// and the message must name the axis, the value AND the remedy.
    #[test]
    fn alpha_diagonal_guard_fires_on_measured_negative_water_tensor() {
        // Measured, docs/rpax-negative-diagonal-investigation.md step 1:
        // water/cc-pVDZ/PBE at scissor=0.0 -> diag (-2.6828, +14.5994, +16.4902),
        // iso +9.4690 (which on its own looks like a GOOD answer vs DOSD 9.64 --
        // exactly why a warning is not enough).
        let t = [
            [-2.6828, 0.0, 0.0],
            [0.0, 14.5994, 0.0],
            [0.0, 0.0, 16.4902],
        ];
        let err = check_alpha_diagonal_positive("unit-water", &t)
            .expect_err("guard failed to fire on a measured negative diagonal");
        let msg = err.to_string();
        assert!(msg.contains("unit-water"), "context missing: {msg}");
        assert!(msg.contains("alpha_xx"), "offending axis not named: {msg}");
        assert!(msg.contains("negative"), "not classified negative: {msg}");
        assert!(
            msg.contains("scissor"),
            "message must name the known remedy: {msg}"
        );
        // The healthy axes must NOT be reported as offenders.
        assert!(!msg.contains("alpha_yy"), "false positive on yy: {msg}");
        assert!(!msg.contains("alpha_zz"), "false positive on zz: {msg}");
    }

    /// Exactly-zero and near-zero diagonals are REJECTED too (strict
    /// positivity), but classified distinctly from clearly-negative ones.
    #[test]
    fn alpha_diagonal_guard_rejects_zero_and_near_zero() {
        for v in [0.0, 1e-12, -1e-12] {
            let t = [[v, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
            let msg = check_alpha_diagonal_positive("unit-zero", &t)
                .expect_err("near-zero diagonal must be rejected, not accepted")
                .to_string();
            assert!(
                msg.contains("vanishing"),
                "near-zero should be classified 'vanishing', got: {msg}"
            );
        }
        // Clearly below the floor on the negative side is classified "negative".
        let neg = [
            [-1.0 * (ALPHA_DIAGONAL_ZERO_TOL * 10.0), 0.0, 0.0],
            [0.0, 9.0, 0.0],
            [0.0, 0.0, 9.0],
        ];
        assert!(check_alpha_diagonal_positive("unit", &neg)
            .unwrap_err()
            .to_string()
            .contains("negative"));
        // ALPHA_DIAGONAL_ZERO_TOL is an ACCEPTANCE FLOOR, not just a message
        // split: a tiny POSITIVE diagonal is rejected too. A degenerate solve
        // must not pass merely by landing on the lucky side of zero.
        let tiny_pos = [
            [ALPHA_DIAGONAL_ZERO_TOL * 0.01, 0.0, 0.0],
            [0.0, 9.0, 0.0],
            [0.0, 0.0, 9.0],
        ];
        assert!(
            check_alpha_diagonal_positive("unit", &tiny_pos).is_err(),
            "a +1e-10 a.u. diagonal is a degenerate solve, not a small polarizability"
        );
        // Just ABOVE the floor is accepted -- the floor must be crossable, or
        // the guard would reject everything and prove nothing.
        let just_above = [
            [ALPHA_DIAGONAL_ZERO_TOL * 100.0, 0.0, 0.0],
            [0.0, 9.0, 0.0],
            [0.0, 0.0, 9.0],
        ];
        assert!(
            check_alpha_diagonal_positive("unit", &just_above).is_ok(),
            "values above the acceptance floor must pass"
        );
    }

    /// A NaN diagonal must be caught, not silently pass. `!(x > 0.0)` is used
    /// precisely so NaN is rejected; `x <= 0.0` would let it through.
    #[test]
    fn alpha_diagonal_guard_rejects_nan() {
        let t = [
            [f64::NAN, 0.0, 0.0],
            [0.0, 9.0, 0.0],
            [0.0, 0.0, f64::NEG_INFINITY],
        ];
        let msg = check_alpha_diagonal_positive("unit-nan", &t)
            .expect_err("NaN diagonal must be rejected")
            .to_string();
        assert!(msg.contains("NaN"), "NaN not classified: {msg}");
        assert!(msg.contains("alpha_zz"), "-inf axis not caught: {msg}");
        // The NaN axis must be named EXPLICITLY. Without this, a comparison
        // written as `x <= tol` (which NaN fails, so NaN would slip through)
        // still passes the asserts above via the -inf axis alone -- a mutation
        // that survived exactly once during development.
        assert!(
            msg.contains("alpha_xx"),
            "NaN axis leaked through the comparison: {msg}"
        );
        // And NaN alone, with both other axes healthy, must still be refused.
        let only_nan = [[f64::NAN, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
        let m2 = check_alpha_diagonal_positive("unit-nan-only", &only_nan)
            .expect_err("a lone NaN diagonal must be rejected")
            .to_string();
        assert!(m2.contains("alpha_xx") && m2.contains("NaN"), "{m2}");
    }

    /// All three axes bad -> all three reported (not just the first).
    #[test]
    fn alpha_diagonal_guard_reports_every_offending_axis() {
        // Measured LiH/cc-pVDZ/PBE scissor=0.0: (-452.46, -452.46, -14.16).
        let t = [[-452.46, 0.0, 0.0], [0.0, -452.46, 0.0], [0.0, 0.0, -14.16]];
        let msg = check_alpha_diagonal_positive("unit-lih", &t)
            .unwrap_err()
            .to_string();
        for axis in ["alpha_xx", "alpha_yy", "alpha_zz"] {
            assert!(msg.contains(axis), "{axis} not reported: {msg}");
        }
    }

    #[test]
    fn cis_tda_fails_fast_under_tiny_env_budget() {
        // M2 size guard: the dense (ia)×(ia) TDA matrix must ERROR cleanly under
        // a tiny budget, before build_full_b / the a_mat allocation. RHF runs
        // BEFORE the env var is set so only the guarded path sees the tiny budget.
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
        std::env::set_var("FERRIC_MEM_BUDGET_GB", "0.0000001");
        let res = run_cis_tda(&mol, &obs, &dfbs, op, &rhf, 0);
        std::env::remove_var("FERRIC_MEM_BUDGET_GB");
        let err = res.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("CIS-TDA") && msg.contains("budget is"),
            "unexpected: {msg}"
        );
    }

    #[test]
    fn cis_tda_a_matrix_bit_identical_across_thread_counts() {
        // run_cis_tda reads the process-global FERRIC_MEM_BUDGET_GB
        // internally; hold ENV_LOCK so this can't observe
        // cis_tda_fails_fast_under_tiny_env_budget's temporary tiny-budget
        // mutation under cargo test's default parallelism (found 2026-07-18,
        // same class of bug as gto_eval.rs).
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // P4: the row-parallel A-matrix fill (par_chunks_mut over the flat
        // `ia` axis) must be bit-identical regardless of RAYON_NUM_THREADS —
        // each row is written by exactly one worker, no reduction, so thread
        // count must not perturb a single f64 bit. CIS-TDA is the cheapest
        // path that exercises the row-fill (no GW needed). H2/cc-pVDZ gives
        // nocc=1, nvir=9 → n=9 rows, above PAR_ROWS_THRESHOLD=8 so the
        // parallel branch actually runs at 4 threads.
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();

        let run_with_threads = |n: usize| -> BseResult {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| run_cis_tda(&mol, &obs, &dfbs, op, &rhf, 0).unwrap())
        };

        let r1 = run_with_threads(1);
        let r4 = run_with_threads(4);

        assert_eq!(r1.nocc, r4.nocc);
        assert_eq!(r1.nvir, r4.nvir);
        assert!(
            r1.nocc * r1.nvir >= 8,
            "test must exercise the parallel branch (n>=8), got n={}",
            r1.nocc * r1.nvir
        );
        assert_eq!(r1.omega.len(), r4.omega.len());
        for (k, (a, b)) in r1.omega.iter().zip(r4.omega.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "CIS-TDA eigenvalue {k} not bit-identical across thread counts: \
                 1-thread={a:.17e} (0x{:016x}), 4-thread={b:.17e} (0x{:016x})",
                a.to_bits(),
                b.to_bits(),
            );
        }
    }
    // ---- flag_suspect_qp (issue #280 conditioning diagnostic) -------------
    //
    // The flag criteria are not tuned thresholds: they are the EXACT clamp
    // boundaries `sigma::solve_qp_for_mo` writes, `(1.0 / (1.0 - dsig))
    // .clamp(0.0, 1.5)`. A Z that fired the clamp carries 0.0 or 1.5
    // bit-exactly, so the tests below pin bit-exact boundary behaviour and the
    // just-inside values that must NOT flag. Mutation ledger for this block is
    // in `reference/bse/qp-window-hypotheses.md`.

    #[test]
    fn flag_suspect_qp_is_empty_when_every_solve_is_healthy() {
        let mos = [0usize, 1, 2, 3];
        let z = [0.95, 0.88, 0.91, 0.80];
        let conv = [true; 4];
        assert_eq!(flag_suspect_qp(&mos, &z, &conv), Vec::<usize>::new());
    }

    #[test]
    fn flag_suspect_qp_catches_unconverged_newton() {
        let mos = [5usize, 6, 7];
        let z = [0.9, 0.9, 0.9]; // all Z healthy; only the flag differs
        let conv = [true, false, true];
        assert_eq!(flag_suspect_qp(&mos, &z, &conv), vec![6]);
    }

    #[test]
    fn flag_suspect_qp_catches_both_z_clamp_boundaries_and_not_just_inside() {
        // 0.0 and 1.5 are the clamp boundaries in solve_qp_for_mo; the values
        // just inside must stay unflagged, or every ordinary MO would warn.
        let mos = [0usize, 1, 2, 3];
        let z = [
            0.0,
            1.5,
            f64::from_bits(0.0f64.to_bits() + 1),
            1.5 - f64::EPSILON,
        ];
        let conv = [true; 4];
        assert_eq!(flag_suspect_qp(&mos, &z, &conv), vec![0, 1]);
    }

    #[test]
    fn flag_suspect_qp_returns_absolute_ascending_mo_indices() {
        // mo_indices need not start at 0 (frozen core) nor be ascending in the
        // caller's order; the returned list is absolute and sorted, so a
        // caller can print it or index eps_qp_full with it directly.
        let mos = [12usize, 4, 9];
        let z = [1.5, 0.9, 0.0];
        let conv = [true, true, true];
        assert_eq!(flag_suspect_qp(&mos, &z, &conv), vec![9, 12]);
    }

    #[test]
    fn flag_suspect_qp_flags_an_mo_once_when_both_criteria_fire() {
        let mos = [3usize];
        let z = [1.5];
        let conv = [false];
        assert_eq!(flag_suspect_qp(&mos, &z, &conv), vec![3]);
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

    #[test]
    fn on_entries_refuse_a_reference_of_another_system() {
        let (small, _) = reference_check_water("sto-3g");
        let (_large, rhf_large) = reference_check_water("6-31g");
        let aux = small
            .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
            .unwrap();
        let pdep = ferric_rpa::PdepRpaConfig::default();
        assert_reference_refused("run_bse_tda_on", run_bse_tda_on(&aux, &rhf_large, &pdep, 0));
        assert_reference_refused(
            "run_gw_on",
            crate::run_gw_on(&aux, &rhf_large, None, &pdep, &crate::GwConfig::default()),
        );
        assert_reference_refused(
            "run_rpax_static_polarizability_on",
            run_rpax_static_polarizability_on(&aux, &rhf_large, &pdep, 0, 0.0),
        );
    }

    /// BSE reuses the dressed RI tensor GW built (`run_gw_keep_b`) instead of
    /// building it again. With the all-MO window BSE asks for, that tensor
    /// must be `build_full_b`'s, rotated to the same modes, to the bit (same
    /// left orbitals, same GEMM shapes) and the GW result must be `run_gw`'s; and a window build is
    /// refused by `full_rows` rather than read past its rows.
    #[test]
    fn bse_reuses_the_full_b_gw_built_bit_for_bit() {
        let mol = Molecule::parse_xyz(
            "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n",
            0,
            1,
        )
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default(),
        )
        .unwrap();
        let nmo = rhf.eps_r().len();
        let pdep_cfg = PdepRpaConfig {
            quadrature: ferric_rpa::config::QuadratureConfig {
                scheme: ferric_rpa::config::QuadratureScheme::GaussLegendre,
                n_points: 8,
                u0: 0.5,
            },
            trunc_thresh: 0.0,
            ..Default::default()
        };
        let gw_cfg = bse_gw_config(nmo, 0, &pdep_cfg);
        let (gw, mob) = crate::run_gw_keep_b(
            crate::GwSystem::new(&mol, &obs, &dfbs, op),
            &rhf,
            &pdep_cfg,
            &gw_cfg,
            None,
        )
        .unwrap();
        full_rows("test", &mob).unwrap();
        let mut full = mo_b::build_full_b(&mol, &obs, &dfbs, op, &rhf, 0, None).unwrap();
        // GW rotated its tensor to the modes; the same rotation of the other one.
        let v = modes_in_place(&mut full, &gw.pdep).unwrap();
        assert!(mob.is_rotated_to(&v) && full.is_rotated_to(&v));
        assert_eq!(mob.b_full.dim(), full.b_full.dim());
        for (x, y) in mob.b_full.iter().zip(full.b_full.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "reused b_full vs build_full_b");
        }
        let plain = crate::run_gw(&mol, &obs, &dfbs, op, &rhf, &pdep_cfg, &gw_cfg, None).unwrap();
        for (x, y) in gw.eps_qp.iter().zip(plain.eps_qp.iter()) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "run_gw_keep_b vs run_gw QP energy"
            );
        }
        let window = mo_b::build_window_b(
            crate::GwSystem::new(&mol, &obs, &dfbs, op),
            &rhf,
            0,
            None,
            2..8,
        )
        .unwrap();
        assert!(full_rows("test", &window).is_err());
    }
}
