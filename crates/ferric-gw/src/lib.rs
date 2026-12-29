#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Ferric GW: G0W0, COHSEX, evGW₀, evGW and sc-COHSEX on closed-shell
//! (RHF/RKS) and open-shell (UHF/UKS, ROHF/ROKS) references, plus BSE-TDA.
//!
//! Built on top of `ferric-rpa`'s PDEP eigenpotential basis as a low-rank
//! representation of the screened Coulomb interaction W(iω). Equations are in
//! `crates/ferric-gw/theory.md`.

// Self-energy kernels intrinsically thread many quantities (G, W, orbital
// energies, frequency grid, QP indices); bundling them into structs would only
// move the boilerplate to the call sites. type_complexity likewise flags the
// multi-array return tuples, which are self-documenting and used once.
#![allow(clippy::type_complexity)]

// NOTE: no `///` summary here on purpose. `assign.rs` carries its own `//!`
// module docs, and those are the only module docs in this crate that use
// intra-doc links. When a `pub mod` has BOTH an outer `///` here and inner
// `//!` docs in the file, rustdoc merges them and resolves the merged block in
// THIS (crate-root) scope, where `assign_states` / `Assignment` do not exist —
// which made `-D warnings` rustdoc fail with three unresolved links and no
// source span. The summary line lives at the top of assign.rs instead.
pub mod assign;
/// Bethe-Salpeter equation (BSE-TDA) for optical excitations.
pub mod bse;
// The RI factors of the matrix-free BSE kernel, in memory or on scratch disk.
mod bse_factors;
/// IEF-PCM response term of the BSE kernel.
pub mod bse_pcm;
/// Plane sizes for ferric-gw's large tensors, shared by the pool gates and
/// their tests so the two cannot drift.
pub mod budget;
/// Result certificates of GW, BSE-TDA and RPAx polarizability runs.
pub mod certificate;
/// Closed-shell COHSEX (static screened exchange + Coulomb hole).
pub mod cohsex;
// Contour deformation (Σ_c on the real axis with the real-frequency W). No
// outer `///` here, for the reason given above `assign`: contour.rs's module
// docs use intra-doc links.
pub mod contour;
/// GW method variants: G0W0, evGW0, evGW, COHSEX, sc-COHSEX.
pub mod method;
/// Full MO-basis B-tensor (B^P_{mn}) construction for GW self-energy.
pub mod mo_b;
/// MPI-distributed GW self-energy evaluation.
pub mod mpi_gw;
/// Pade continued-fraction analytic continuation from imaginary to real axis.
pub mod pade;
/// Placeholder module; the quasiparticle Newton solve lives in [`sigma`].
pub mod qp;
/// Closed-shell GW self-energy: Sigma_c, QP solver, G0W0/evGW0/evGW dispatch.
pub mod sigma;
/// `FERRIC_TIMING` stage timers of the GW drivers.
mod timing;
/// Spin-unrestricted COHSEX.
pub mod u_cohsex;
/// Spin-unrestricted GW self-energy (U-G0W0, U-evGW0, U-evGW).
pub mod u_sigma;
/// V_xc diagonal in MO basis (for GW@KS correction).
pub mod vxc_mo;
/// PDEP-as-W: screened Coulomb from dielectric eigenpotentials.
pub mod w_pdep;

// Documented by its inner module doc (the GW/BSE memory pre-flight, before
// the reference SCF); an outer doc here would move its intra-doc links into
// this file's scope.
pub mod preflight;

pub use contour::{
    QpContinuation, CD_MAX_AMPLIFICATION, CD_WINDOW_HA, DEFAULT_CONTOUR_MAX_W_EVALS,
};
pub use method::GwMethod;

use ferric_core::mol::Molecule;
use ferric_core::orbitals::{ActiveOccupied, OrbitalSpace, OrbitalSpaces};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_rpa::{run_pdep_rpa, PdepRpaResult};
use ferric_scf::{PreparedAux, ScfResult};
use ndarray::Array1;

/// The PDEP-RPA config a GW run screens with: `cfg` on
/// [`self_energy_quadrature`], with `need_inv_dielectric_freq` forced on. Every
/// GW method's Σ_c reads `PdepRpaResult.inv_dielectric_freq`, so the GW crate
/// sets the flag itself rather than trusting the external caller to have set it
/// (M9 memory gate: energy-only RPA runs default it off).
fn with_inv_dielectric(cfg: &PdepRpaConfig) -> PdepRpaConfig {
    PdepRpaConfig {
        need_inv_dielectric_freq: true,
        quadrature: self_energy_quadrature(&cfg.quadrature),
        ..cfg.clone()
    }
}

/// Default number of frequency points of the W grid for GW, U-GW and BSE, as
/// the CLI kinds `gw` and `bse-tda` and Python `run_gw`, `run_u_gw` and
/// `run_bse_*` use it when `n_quad` is unset.
pub const DEFAULT_N_QUAD: usize = 48;

/// Scale u₀ (Eₕ) of the default W grid's Gauss–Legendre map.
pub const DEFAULT_QUAD_U0: f64 = 1.0;

/// The default W grid of every GW and BSE run: Gauss–Legendre with
/// [`DEFAULT_N_QUAD`] points and u₀ = [`DEFAULT_QUAD_U0`].
///
/// Σ_c integrates its kernel exactly against W interpolated on mapped
/// Gauss–Legendre nodes (`sigma::sigma_c_at_z_product`), so the grid is not the
/// elliptic rule of the RPA correlation energies, which is built for the
/// energy integrand and not for Σ_c.
///
/// The pair was chosen on G0W0@HF and G0W0@PBE at full rank, every occupied
/// state and the lowest virtual ones, against 120 points: H2O, NH3, CO, CH2O,
/// C2H4, HCl, Ne and LiH at cc-pVDZ, H2O at aug-cc-pVDZ and HCl at cc-pVTZ. The
/// error is at most 0.0001 meV on valence and 0.002 meV on core states, and
/// nowhere above that of 40 or 20 points at u₀ = 0.5 except for LiH, where both
/// are below 1e-6 meV (the table is in `book/src/18-rpa/02-quadratures.md`).
/// Fewer points at u₀ = 1.5 (28) are worse than 40 at u₀ = 0.5 for LiH, Ne and
/// NH3. `tests/validation_gw_defaults.rs` pins the frontier states against 100
/// points at u₀ = 0.5.
pub fn default_quadrature() -> QuadratureConfig {
    QuadratureConfig {
        scheme: QuadratureScheme::GaussLegendre,
        n_points: DEFAULT_N_QUAD,
        u0: DEFAULT_QUAD_U0,
    }
}

/// The W grid the user keys `quadrature`, `n_quad` and `u0` ask for
/// ([`QuadratureConfig::from_keys`] over [`default_quadrature`]), for the CLI
/// `[rpa]` section and Python alike. The default is a pair: a named `n_quad`
/// without `u0` runs at u₀ = 0.5, the map of the PySCF comparisons. Naming the
/// elliptic rule is an error.
pub fn quadrature_from_keys(
    scheme: Option<&str>,
    n_points: Option<usize>,
    u0: Option<f64>,
) -> Result<QuadratureConfig, String> {
    let default = match n_points {
        None => default_quadrature(),
        Some(_) => QuadratureConfig::default(),
    };
    let q = QuadratureConfig::from_keys(scheme, n_points, u0, default)?;
    if q.scheme == QuadratureScheme::Elliptic {
        return Err(
            "quadrature = \"elliptic\" is the rule of the RPA correlation energies, not of \
             the GW self-energy; use \"gauss-legendre\" (the GW default), \"minimax\" or \
             \"chebyshev-tan\""
                .to_string(),
        );
    }
    Ok(q)
}

/// The W grid a run with `q` uses. [`PdepRpaConfig::default`] carries the
/// elliptic rule of the RPA energies, which Σ_c cannot use
/// ([`default_quadrature`]): that default becomes the GW default, and an
/// elliptic rule with another number of points keeps the number, at u₀ = 0.5
/// ([`QuadratureConfig::range_free`]). Any other scheme runs as given.
pub fn self_energy_quadrature(q: &QuadratureConfig) -> QuadratureConfig {
    if *q == QuadratureConfig::elliptic_default() {
        default_quadrature()
    } else {
        q.range_free()
    }
}

/// The system every GW stage reads: the molecule, the orbital and
/// auxiliary bases, and the two-electron operator of the RI factorization.
#[derive(Clone, Copy)]
pub struct GwSystem<'a> {
    pub mol: &'a Molecule,
    pub obs: &'a PreparedBasis,
    pub dfbs: &'a PreparedBasis,
    pub op: Operator,
}

impl<'a> GwSystem<'a> {
    /// The system of `mol` in the orbital basis `obs`, RI basis `dfbs`, operator `op`.
    pub fn new(
        mol: &'a Molecule,
        obs: &'a PreparedBasis,
        dfbs: &'a PreparedBasis,
        op: Operator,
    ) -> Self {
        Self { mol, obs, dfbs, op }
    }
}

/// Top-level GW configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct GwConfig {
    /// GW variant to run. Default [`GwMethod::G0W0`].
    pub method: GwMethod,
    /// Range of MOs (absolute indices into the full MO set) for which to
    /// compute quasiparticle energies. Defaults to {HOMO-2..LUMO+2}.
    ///
    /// evGW₀ and evGW update the orbital energies of THESE states only: every
    /// other state keeps its mean-field energy in G (and, for evGW, in the χ₀
    /// of W) at every outer iteration. A wider window therefore changes the
    /// evGW₀/evGW energies of the states inside the default one.
    ///
    /// The dressed RI tensor and its projection onto W are built for these
    /// rows only (`mo_b::build_window_b`); the sums over intermediate states
    /// still run over every active MO.
    pub qp_mos: Option<std::ops::Range<usize>>,
    /// Max evGW outer iterations (ignored for G0W0/COHSEX).
    pub max_ev_iter: usize,
    /// evGW convergence threshold on |Δε^QP|_max (Ha).
    pub ev_conv_thresh: f64,
    /// Number of Padé (Thiele) nodes, picked with PySCF's `_get_ac_idx` rule
    /// from a fixed {0} ∪ 100-point Gauss–Legendre grid (u₀ = 0.5) that does
    /// not depend on the W quadrature. 0 → 18 nodes (`sigma::solve_qp_for_mo`),
    /// the PySCF `gw_ac` default.
    pub pade_npts: usize,
    /// Newton-step damping for QP solver.
    pub qp_newton_damp: f64,
    /// How Σ_c(ω) is obtained on the real axis for the QP equation
    /// ([`QpContinuation`]): contour deformation everywhere (default),
    /// Thiele–Padé everywhere, or the hybrid gate (Thiele–Padé near ε_F,
    /// contour deformation outside [`CD_WINDOW_HA`] or above
    /// [`CD_MAX_AMPLIFICATION`]). Except under Padé, [`run_gw`] / [`run_u_gw`]
    /// build the dressed MO tensor over every occupied row as well as the
    /// quasiparticle window, since the real-frequency W is built from its
    /// occupied–virtual block.
    pub qp_continuation: QpContinuation,
    /// Cap on real-frequency W evaluations per QP state solved by contour
    /// deformation; a state that reaches it is reported unconverged.
    /// Ignored for Padé. Default [`DEFAULT_CONTOUR_MAX_W_EVALS`].
    pub contour_max_w_evals: usize,
    /// Frozen core for both PDEP and GW (must match for self-consistency).
    pub frozen_core: usize,
    /// Optional resident-bytes ceiling propagated into the underlying
    /// `PdepRpaConfig`/`RiMp2Config` transforms. `None` → resolved via
    /// [`ferric_core::memory::resolve_budget_bytes`].
    pub memory_budget_bytes: Option<usize>,
    /// Print one line per evGW/evGW₀ outer (eigenvalue self-consistency)
    /// iteration to stdout while the job runs (iteration number, max QP
    /// energy change) — live progress for a long-running job, opt-in and
    /// additive. Default `false` (unchanged, silent-until-done output).
    /// Mirrors `ferric_scf::rhf::RhfConfig::verbose`. No-op for G0W0/COHSEX
    /// (non-iterative — there is no outer loop to trace).
    pub verbose: bool,
}

impl Default for GwConfig {
    fn default() -> Self {
        Self {
            method: GwMethod::G0W0,
            qp_mos: None,
            max_ev_iter: 20,
            ev_conv_thresh: 1e-4,
            pade_npts: 0,
            qp_newton_damp: 1.0,
            qp_continuation: QpContinuation::default(),
            contour_max_w_evals: DEFAULT_CONTOUR_MAX_W_EVALS,
            frozen_core: 0,
            memory_budget_bytes: None,
            verbose: false,
        }
    }
}

impl GwConfig {
    /// Set the GW method variant (G0W0, evGW0, evGW, COHSEX, etc.).
    pub fn with_method(mut self, method: GwMethod) -> Self {
        self.method = method;
        self
    }
    /// Set the MO range for quasiparticle calculations.
    pub fn with_qp_mos(mut self, range: std::ops::Range<usize>) -> Self {
        self.qp_mos = Some(range);
        self
    }
    /// Set the maximum number of evGW outer iterations.
    pub fn with_max_ev_iter(mut self, n: usize) -> Self {
        self.max_ev_iter = n;
        self
    }
    /// Set the number of frozen core orbitals.
    pub fn with_frozen_core(mut self, n: usize) -> Self {
        self.frozen_core = n;
        self
    }
    /// Enable verbose per-iteration output.
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }
    /// Select the real-axis continuation of Σ_c ([`QpContinuation`]).
    pub fn with_qp_continuation(mut self, c: QpContinuation) -> Self {
        self.qp_continuation = c;
        self
    }
}

/// Per-MO quasiparticle result.
#[derive(Debug, Clone)]
#[must_use]
pub struct GwResult {
    /// MO indices for which QP energies were computed (absolute).
    pub mo_indices: Vec<usize>,
    /// Mean-field (input) orbital energies for those MOs.
    pub eps_mf: Array1<f64>,
    /// QP energies (final), Ha.
    pub eps_qp: Array1<f64>,
    /// Exchange self-energy Σ_x (diagonal MO), Ha: every occupied orbital, a
    /// frozen core included (it is frozen in W and Σ_c only).
    pub sigma_x: Array1<f64>,
    /// Correlation self-energy Σ_c, Ha: evaluated at the final QP energy for
    /// the Newton-solved methods; the static ΔΣ_SEX + Σ_COH for COHSEX.
    pub sigma_c: Array1<f64>,
    /// Renormalization factor Z = 1/(1 − ∂Σ_c/∂ω), dimensionless, evaluated
    /// at the mean-field energy (not the QP root) and clamped to [0, 1.5].
    /// All 1 for COHSEX.
    pub z_factor: Array1<f64>,
    /// Per-state QP Newton-solve convergence flag, aligned with `mo_indices`.
    /// `false` means the Newton iteration exhausted its step budget (or hit a
    /// near-pole `|f'|` bailout) without reaching its step-size tolerance and
    /// the root scan found no root either; under
    /// [`QpContinuation::Contour`] also that no root of weight above one
    /// half exists in the scanned window (the state is not
    /// quasiparticle-like) or the W-evaluation cap was reached. The
    /// corresponding `eps_qp`/`sigma_c`/`z_factor` entries are the last
    /// iterate, not a converged root. Always `true` for COHSEX (closed-form,
    /// no Newton solve). See `sigma::solve_qp_for_mo`.
    pub qp_converged: Vec<bool>,
    /// Iteration count for ev-loops (0 for non-iterative methods).
    pub n_ev_iter: usize,
    /// Whether the evGW/evGW₀ outer (eigenvalue self-consistency) loop met
    /// `ev_conv_thresh` within `max_ev_iter`. Always `true` for non-iterative
    /// methods (G0W0, COHSEX).
    pub outer_converged: bool,
    /// Underlying PDEP result (so callers can inspect W).
    pub pdep: PdepRpaResult,
}

impl std::fmt::Display for GwResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n_conv = self.qp_converged.iter().filter(|&&c| c).count();
        let n_total = self.qp_converged.len();
        write!(
            f,
            "GW: {}/{} QP converged, {} ev-iters, outer converged: {}",
            n_conv, n_total, self.n_ev_iter, self.outer_converged
        )
    }
}

/// Spin-unrestricted GW result. Per-spin QP energies on a shared MO-index list.
///
/// The MO indices are *absolute* and shared between channels (so MO `i` here
/// refers to the i-th α MO and i-th β MO, which for UHF/UKS are different
/// orbitals — caller should be aware when interpreting). For HOMO-α vs
/// HOMO-β identification, use `eps_qp_a[idx]` vs `eps_qp_b[idx]` separately.
#[derive(Debug, Clone)]
#[must_use]
pub struct UGwResult {
    /// Absolute MO indices for which QP energies were computed, shared by both spins.
    pub mo_indices: Vec<usize>,
    /// α mean-field (input) orbital energies for `mo_indices`, Ha.
    pub eps_mf_a: Array1<f64>,
    /// α QP energies (final), Ha.
    pub eps_qp_a: Array1<f64>,
    /// α exchange self-energy Σ_x (diagonal MO), Ha, over every occupied α
    /// orbital, frozen ones included.
    pub sigma_x_a: Array1<f64>,
    /// α correlation self-energy Σ_c, Ha: at the final QP energy for the
    /// Newton-solved methods, the static ΔΣ_SEX + Σ_COH for COHSEX.
    pub sigma_c_a: Array1<f64>,
    /// α renormalization factor Z = 1/(1 − ∂Σ_c/∂ω) evaluated at the
    /// mean-field energy and clamped to [0, 1.5]; all 1 for COHSEX.
    pub z_factor_a: Array1<f64>,
    /// β mean-field (input) orbital energies for `mo_indices`, Ha.
    pub eps_mf_b: Array1<f64>,
    /// β QP energies (final), Ha.
    pub eps_qp_b: Array1<f64>,
    /// β exchange self-energy Σ_x (diagonal MO), Ha, over every occupied β
    /// orbital, frozen ones included.
    pub sigma_x_b: Array1<f64>,
    /// β correlation self-energy Σ_c, Ha (same convention as `sigma_c_a`).
    pub sigma_c_b: Array1<f64>,
    /// β renormalization factor Z (same convention as `z_factor_a`).
    pub z_factor_b: Array1<f64>,
    /// Per-state QP Newton-solve convergence flags, aligned with `mo_indices`
    /// (α/β channels separately — see `GwResult::qp_converged` for the
    /// per-flag meaning). Always all-`true` for COHSEX.
    pub qp_converged_a: Vec<bool>,
    /// β-channel counterpart of `qp_converged_a`.
    pub qp_converged_b: Vec<bool>,
    /// Iteration count for the U-evGW/U-evGW₀ outer loop (0 for non-iterative methods).
    pub n_ev_iter: usize,
    /// Whether the U-evGW/U-evGW₀ outer loop met `ev_conv_thresh` within
    /// `max_ev_iter`. Always `true` for non-iterative methods.
    pub outer_converged: bool,
    /// Underlying spin-summed PDEP result (so callers can inspect W).
    pub pdep: PdepRpaResult,
}

impl std::fmt::Display for UGwResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let na = self.qp_converged_a.iter().filter(|&&c| c).count();
        let nb = self.qp_converged_b.iter().filter(|&&c| c).count();
        let n = self.qp_converged_a.len();
        write!(
            f,
            "U-GW: α {}/{} β {}/{} QP converged, {} ev-iters",
            na, n, nb, n, self.n_ev_iter
        )
    }
}

/// [`run_u_gw`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `scf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
pub fn run_u_gw_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    vxc_diag: Option<(&Array1<f64>, &Array1<f64>)>,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
) -> Result<UGwResult, FerricError> {
    let sys = aux.system();
    aux.check_reference(scf)?;
    run_u_gw(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        scf,
        pdep_cfg,
        gw_cfg,
        vxc_diag,
    )
}

/// Top-level dispatch — spin-unrestricted. Accepts UHF, ROHF, UKS or ROKS reference.
///
/// A ROHF/ROKS reference is first semi-canonicalized
/// ([`ferric_scf::semicanonical::unrestricted_reference`]): each spin's orbitals and
/// mean-field energies are those of its own Fock operator `F_σ` in its occupied and
/// virtual blocks, and both W and Σ are built from them. A caller passing `vxc_diag`
/// for a ROKS reference must evaluate `vxc_diagonal_mo` on that same semi-canonical
/// result (call `unrestricted_reference` itself and pass the result to both).
///
/// `vxc_diag`: per-spin `(v_xc^α, v_xc^β)` absolute-MO-indexed diagonals of
/// the exchange-correlation potential for a KS (UKS) reference, each of
/// length `nmo`, in the same MO basis as `scf` (build them with
/// `vxc_mo::vxc_diagonal_mo`). When given, the per-spin QP equation is
///
///   ω − ε_σp − (Σ_x,σp − v_xc,σp) − Re Σ_c,σp(ω) = 0,
///
/// i.e. the static shift Σ_x − v_xc enters INSIDE the QP self-consistency, so
/// Σ_c is evaluated at the shifted root — the same contract as `run_gw`'s
/// `vxc_diag`. For U-evGW₀/U-evGW the shift is computed once from the starting
/// KS orbitals and held fixed across the outer loop; for U-COHSEX (static, no
/// QP root search) it is added to ε_mf + Σ_c. `None` ⇒ HF reference (UHF/ROHF):
/// no shift, and the QP solve is exactly the shift-zero path.
#[allow(clippy::too_many_arguments)]
pub fn run_u_gw(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
    vxc_diag: Option<(&Array1<f64>, &Array1<f64>)>,
) -> Result<UGwResult, FerricError> {
    use ferric_rpa::run_u_pdep_rpa;
    if matches!(scf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "run_u_gw: closed-shell ScfResult — use run_gw instead".into(),
        ));
    }
    ferric_scf::occupations::require_gap(mol, scf, "run_u_gw")?;
    // ROHF/ROKS -> per-spin semi-canonical orbitals and energies; UHF borrowed.
    // Everything below (W, B̃, Σ, evGW's shifted reference) sees the same view.
    let scf_view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    let scf = &*scf_view.retained()?;
    let spaces = scf.orbital_spaces(mol, gw_cfg.frozen_core)?;
    let [alpha, beta] = spaces.alpha_beta()?;

    // Fail fast on an out-of-range qp_mos BEFORE the expensive RPA/B̃-tensor
    // work below — same reasoning as run_gw's identical check (an
    // out-of-range upper bound would panic deep inside a
    // rayon closure in u_sigma.rs/u_cohsex.rs instead of surfacing a clean
    // error).
    let qp_range = gw_cfg
        .qp_mos
        .clone()
        .unwrap_or_else(|| default_qp_range(&spaces));
    // The range indexes both spins: bound it by the smaller MO count.
    let (nmo, nmo_beta) = (alpha.nmo(), beta.nmo());
    let nmo_both = nmo.min(nmo_beta);
    if qp_range.end > nmo_both {
        return Err(FerricError::General(format!(
            "run_u_gw: qp_mos upper bound {} exceeds the number of MOs ({nmo_both})",
            qp_range.end
        )));
    }
    let vxc_kept = vxc_diag
        .map(|(va, vb)| -> Result<_, FerricError> {
            Ok((
                retained_vxc("run_u_gw", "α ", va, nmo, obs.nbasis())?,
                retained_vxc("run_u_gw", "β ", vb, nmo_beta, obs.nbasis())?,
            ))
        })
        .transpose()?;
    let vxc_diag = vxc_kept.as_ref().map(|(va, vb)| (va, vb));

    // GW Σ_c requires the per-frequency inverse-dielectric stack; force it on
    // regardless of what the external caller left in `pdep_cfg` (M9 gate).
    let pdep_cfg = &with_inv_dielectric(pdep_cfg);
    let t = timing::Stage::start("ugw:pdep(U-PDEP-RPA, W)");
    let mut pdep = run_u_pdep_rpa(mol, obs, dfbs, op, scf, pdep_cfg)?;
    t.end();
    // n_α ≥ n_β: the alpha window covers both spins' occupied rows.
    let rows = sigma_rows(&qp_range, alpha.active_occupied(), gw_cfg);
    let coming = [nmo, nmo_beta].map(|n| {
        let shape = (dfbs.nbasis(), rows.len(), n - gw_cfg.frozen_core);
        stage_bytes(shape, gw_cfg.frozen_core, &pdep)
    });
    let coming = coming[0]
        .saturating_add(coming[1])
        .saturating_add(carried_bytes(dfbs.nbasis(), 2, &pdep));
    budget::make_room(&mut pdep, (0, coming), gw_cfg.memory_budget_bytes)?;
    // As in `run_gw`: the stack is charged for its life, guards see the rest.
    let stack = budget::StackCharge::of(&pdep)?;
    let gw_cfg_beside = &GwConfig {
        memory_budget_bytes: stack.beside(gw_cfg.memory_budget_bytes),
        ..gw_cfg.clone()
    };
    let t = timing::Stage::start("ugw:mo_b(both spins)");
    let mo_b_pair = mo_b::build_window_b_both_spins(
        GwSystem::new(mol, obs, dfbs, op),
        scf,
        gw_cfg.frozen_core,
        gw_cfg_beside.memory_budget_bytes,
        rows,
    );
    t.end();
    let (mut mo_b_a, mut mo_b_b) = mo_b_pair?;
    let t = timing::Stage::start("gw:redress");
    let (v_dressed, dress_dev) =
        w_pdep::redress_with_check(&mo_b_a.v_inv_sqrt, &pdep.eigenpotentials)?;
    let modes = budget::count_modes(&v_dressed);
    t.end();
    eprintln!("ferric-gw [U]: redressed eigenpotentials, max |‖V_α‖² − 1| = {dress_dev:.3e}");
    // At full rank the projection M replaces b_full in place (`MoB::rotate_to`).
    mo_b_a.rotate_to(&v_dressed)?;
    mo_b_b.rotate_to(&v_dressed)?;

    let result = match gw_cfg.method {
        GwMethod::G0W0 => u_sigma::run_u_g0w0(
            &mo_b_a,
            &mo_b_b,
            pdep,
            qp_range,
            gw_cfg_beside,
            &v_dressed,
            vxc_diag,
        ),
        GwMethod::Cohsex => u_cohsex::run_u_cohsex(
            &mo_b_a,
            &mo_b_b,
            pdep,
            qp_range,
            gw_cfg_beside,
            &v_dressed,
            vxc_diag,
        ),
        GwMethod::EvGw0 => u_sigma::run_u_evgw0(
            &mo_b_a,
            &mo_b_b,
            pdep,
            qp_range,
            gw_cfg_beside,
            &v_dressed,
            vxc_diag,
        ),
        // evGW dresses its own modes.
        GwMethod::EvGw => {
            drop((v_dressed, modes));
            u_sigma::run_u_evgw(
                mol,
                obs,
                dfbs,
                op,
                scf,
                pdep_cfg,
                &mut mo_b_a,
                &mut mo_b_b,
                (pdep, stack),
                qp_range,
                gw_cfg,
                vxc_diag,
            )
        }
        GwMethod::ScCohsex => Err(FerricError::General(
            "U-sc-COHSEX not implemented; see plan P2.".into(),
        )),
    }?;
    warn_unconverged(&result, gw_cfg);
    Ok(result)
}

/// What one spin's Σ stage allocates beside the inverse-dielectric stack:
/// `b_full` of `shape` `(naux, rows, n_act)`, then one frozen orbital's exchange
/// block while it is built or the projection onto `pdep`'s modes after.
fn stage_bytes(shape: (usize, usize, usize), frozen_core: usize, pdep: &PdepRpaResult) -> usize {
    let (naux, rows, n_act) = shape;
    let core = budget::core_exchange_bytes(naux, rows, frozen_core.min(1), 1);
    budget::b_full_rows_bytes(naux, rows, n_act).saturating_add(core.max(
        budget::projection_shape_bytes(shape, pdep.eigenpotentials.ncols()),
    ))
}

/// Say on stderr which loops of an unrestricted run did not converge.
/// Bytes a stage counts and is not refused for: the modes and one dressing
/// factor a spin. They decide whether the stack stays in memory.
fn carried_bytes(naux: usize, n_spins: usize, pdep: &PdepRpaResult) -> usize {
    budget::mode_bytes(naux, pdep.eigenpotentials.ncols())
        .saturating_add(budget::factor_bytes(naux).saturating_mul(n_spins))
}

fn warn_unconverged(result: &UGwResult, gw_cfg: &GwConfig) {
    if !result.outer_converged {
        eprintln!(
            "warning: U-{:?} eigenvalue self-consistency did NOT converge in {} \
             iterations (thresh {:.1e}); QP energies are the last sweep",
            gw_cfg.method, result.n_ev_iter, gw_cfg.ev_conv_thresh
        );
    }
    for (spin, flags) in [
        ("alpha", &result.qp_converged_a),
        ("beta", &result.qp_converged_b),
    ] {
        let bad: Vec<usize> = flags
            .iter()
            .enumerate()
            .filter(|(_, &c)| !c)
            .map(|(i, _)| result.mo_indices[i])
            .collect();
        if !bad.is_empty() {
            eprintln!(
                "warning: QP Newton solve did not converge for {spin} MO(s) {bad:?}; \
                 those QP energies are best-effort"
            );
        }
    }
}

/// The v_xc diagonal of the `nmo` retained MOs. A caller's diagonal is
/// absolute-MO-indexed over the retained MOs or over every MO column of the
/// SCF result (`nbas`, the padded ones last); any other length is an error
/// (it would index out of range inside the rayon QP sweep, or silently read
/// the wrong MO), which names the `spin` it came with (`"α "`, `"β "`, or empty).
fn retained_vxc(
    who: &str,
    spin: &str,
    v: &Array1<f64>,
    nmo: usize,
    nbas: usize,
) -> Result<Array1<f64>, FerricError> {
    if v.len() != nmo && v.len() != nbas {
        return Err(FerricError::General(format!(
            "{who}: vxc_diag length {spin}{} must equal the number of MOs ({nmo})",
            v.len()
        )));
    }
    Ok(v.slice(ndarray::s![..nmo]).to_owned())
}

/// Top-level dispatch.
/// `vxc_diag`: absolute-MO-indexed diagonal v_xc for a KS (RKS) reference. When
/// given, the QP equation includes Σ_x − v_xc *inside* the self-consistency
/// (correct for a KS reference; Σ_c is then evaluated at the shifted QP root).
/// `None` ⇒ HF reference (no shift). Use `vxc_mo::vxc_diagonal_mo` to build it.
/// Wired for `GwMethod::Cohsex` (static: the shift is a plain additive term),
/// `GwMethod::G0W0`, `GwMethod::EvGw0`, and `GwMethod::EvGw`: for the
/// latter two, the Σ_x − v_xc shift is computed once from the frozen starting
/// KS orbitals and held fixed across the outer eigenvalue (and, for evGW, W)
/// self-consistency loop — it is a property of the KS reference, not
/// something that evolves with QP self-consistency (see the doc comments on
/// `sigma::run_evgw0`/`sigma::run_evgw`).
#[allow(clippy::too_many_arguments)]
pub fn run_gw(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&ndarray::Array1<f64>>,
) -> Result<GwResult, FerricError> {
    let sys = GwSystem::new(mol, obs, dfbs, op);
    run_gw_keep_b(sys, rhf, pdep_cfg, gw_cfg, vxc_diag).map(|(gw, _)| gw)
}

/// [`run_gw`], also handing back the dressed RI tensor it built (the
/// quasiparticle window's rows of `b_full`, every row when `qp_mos` spans all
/// MOs; rotated to the run's modes at full rank, [`mo_b::MoB::rotate_to`]), so
/// BSE reuses it instead of building it a second time.
pub(crate) fn run_gw_keep_b(
    sys: GwSystem<'_>,
    rhf: &ScfResult,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&ndarray::Array1<f64>>,
) -> Result<(GwResult, mo_b::MoB), FerricError> {
    let GwSystem { mol, obs, dfbs, op } = sys;
    if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "ferric-gw: spike supports closed-shell (RHF) only".into(),
        ));
    }
    ferric_scf::occupations::require_gap(mol, rhf, "run_gw")?;
    // Every state below is a retained MO: a lindep-padded column has no
    // quasiparticle.
    let rhf = &*rhf.retained()?;
    let spaces = rhf.orbital_spaces(mol, gw_cfg.frozen_core)?;
    let space = spaces.closed_shell()?;
    // Fail fast on an out-of-range qp_mos BEFORE the expensive RPA/B̃-tensor
    // work below — qp_range is a plain user-suppliable Range<usize> with no
    // upper-bound validation anywhere else, and an out-of-range upper bound
    // would panic deep inside a rayon closure in sigma.rs/cohsex.rs
    // instead of surfacing a clean error.
    let qp_range = gw_cfg
        .qp_mos
        .clone()
        .unwrap_or_else(|| default_qp_range(&spaces));
    let nmo = space.nmo();
    if qp_range.end > nmo {
        return Err(FerricError::General(format!(
            "run_gw: qp_mos upper bound {} exceeds the number of MOs ({nmo})",
            qp_range.end
        )));
    }
    let vxc_kept = vxc_diag
        .map(|v| retained_vxc("run_gw", "", v, nmo, obs.nbasis()))
        .transpose()?;
    let vxc_diag = vxc_kept.as_ref();

    // 1. Run PDEP-RPA to get {λ_α(iω_k), V_α^dressed, B̃^P_ia}.
    //    GW Σ_c needs the inverse-dielectric stack — force the flag (M9 gate).
    let pdep_cfg = &with_inv_dielectric(pdep_cfg);
    let t = timing::Stage::start("gw:pdep(PDEP-RPA, W)");
    let mut pdep = run_pdep_rpa(mol, obs, dfbs, op, rhf, pdep_cfg)?;
    t.end();
    let rows = sigma_rows(&qp_range, space.active_occupied(), gw_cfg);
    let shape = (dfbs.nbasis(), rows.len(), nmo - gw_cfg.frozen_core);
    let coming = stage_bytes(shape, gw_cfg.frozen_core, &pdep).saturating_add(carried_bytes(
        dfbs.nbasis(),
        1,
        &pdep,
    ));
    budget::make_room(&mut pdep, (0, coming), gw_cfg.memory_budget_bytes)?;
    // The stack stays resident through Σc: charge it for its life and guard
    // every later tensor against what it leaves (`budget::StackCharge`).
    let stack = budget::StackCharge::of(&pdep)?;
    let gw_cfg_beside = &GwConfig {
        memory_budget_bytes: stack.beside(gw_cfg.memory_budget_bytes),
        ..gw_cfg.clone()
    };

    // 2. Build the dressed B̃ tensor for the pairs (m, n) Σ reads: m in the
    //    quasiparticle window, n over every active MO.
    let t = timing::Stage::start("gw:mo_b");
    let mo_b = mo_b::build_window_b(
        sys,
        rhf,
        gw_cfg.frozen_core,
        gw_cfg_beside.memory_budget_bytes,
        rows,
    );
    t.end();
    let mut mo_b = mo_b?;

    // 3. Re-dress the eigenpotentials from physical aux coefficients into
    //    mo_b's dressed basis: with B̃ = F·(Q|mn), F = mo_b.v_inv_sqrt, the
    //    dressed vector is V_dressed = F⁻ᵀ · eigenpotentials_phys.
    let t = timing::Stage::start("gw:redress");
    let (v_dressed, dress_dev) =
        w_pdep::redress_with_check(&mo_b.v_inv_sqrt, &pdep.eigenpotentials)?;
    let modes = budget::count_modes(&v_dressed);
    t.end();
    eprintln!("ferric-gw: redressed eigenpotentials, max |‖V_α‖² − 1| = {dress_dev:.3e}");
    // At full rank the projection M replaces b_full in place (`MoB::rotate_to`).
    mo_b.rotate_to(&v_dressed)?;

    // 4. Dispatch by method.
    let result = match gw_cfg.method {
        GwMethod::Cohsex => cohsex::run_cohsex(
            mol,
            rhf,
            &mo_b,
            &v_dressed,
            pdep,
            qp_range,
            gw_cfg_beside,
            vxc_diag,
        ),
        GwMethod::G0W0 => sigma::run_g0w0(
            mol,
            rhf,
            &mo_b,
            &v_dressed,
            pdep,
            qp_range,
            gw_cfg_beside,
            vxc_diag,
        ),
        GwMethod::EvGw0 => sigma::run_evgw0(
            mol,
            rhf,
            &mo_b,
            &v_dressed,
            pdep,
            qp_range,
            gw_cfg_beside,
            vxc_diag,
        ),
        // evGW rebuilds the stack: it takes the charge over and releases it
        // with the old stack before each rebuild. It dresses its own modes.
        GwMethod::EvGw => {
            drop((v_dressed, modes));
            sigma::run_evgw(
                mol,
                obs,
                dfbs,
                op,
                rhf,
                pdep_cfg,
                &mut mo_b,
                (pdep, stack),
                qp_range,
                gw_cfg,
                vxc_diag,
            )
        }
        GwMethod::ScCohsex => Err(FerricError::General(
            "sc-COHSEX not implemented in spike P0; see plan P2.".into(),
        )),
    }?;
    warn_gw_unconverged(&result, gw_cfg);
    Ok((result, mo_b))
}

/// The rows (absolute MO indices) of the dressed MO tensor a Σ driver
/// builds: the quasiparticle window `qp_range`, and when the continuation
/// may use contour deformation (G0W0, evGW₀, evGW) also every row of
/// `occupied`, the active occupied orbitals, which the real-frequency W reads
/// (`contour::ScreeningChannel::of`). COHSEX reads the window only.
fn sigma_rows(
    qp_range: &std::ops::Range<usize>,
    occupied: ActiveOccupied,
    gw_cfg: &GwConfig,
) -> std::ops::Range<usize> {
    let sigma = matches!(
        gw_cfg.method,
        GwMethod::G0W0 | GwMethod::EvGw0 | GwMethod::EvGw
    );
    if sigma && gw_cfg.qp_continuation.may_use_contour() {
        let occ = occupied.range();
        occ.start.min(qp_range.start)..occ.end.max(qp_range.end)
    } else {
        qp_range.clone()
    }
}

/// [`run_gw`] on the system `aux` was prepared on; see [`PreparedAux`] for
/// what such an entry point reads from the system.
/// A closed-shell system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn run_gw_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    vxc_diag: Option<&Array1<f64>>,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
) -> Result<GwResult, FerricError> {
    aux.check_reference(rhf)?;
    // The kernel refuses an open-shell reference with its own message.
    if rhf.spin == ferric_scf::Spin::Restricted {
        aux.check_virtual_orbitals("run_gw_on", rhf)?;
    }
    let sys = aux.system();
    run_gw(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        pdep_cfg,
        gw_cfg,
        vxc_diag,
    )
}

/// Surface non-convergence (reliability audit: unreported flags hide that
/// a stalled evGW or a Newton solve stuck at a Σc pole printed the
/// same table as a converged run).
fn warn_gw_unconverged(result: &GwResult, gw_cfg: &GwConfig) {
    if !result.outer_converged {
        eprintln!(
            "warning: {:?} eigenvalue self-consistency did NOT converge in {} \
             iterations (thresh {:.1e}); QP energies are the last sweep",
            gw_cfg.method, result.n_ev_iter, gw_cfg.ev_conv_thresh
        );
    }
    let bad: Vec<usize> = result
        .qp_converged
        .iter()
        .enumerate()
        .filter(|(_, &c)| !c)
        .map(|(i, _)| result.mo_indices[i])
        .collect();
    if !bad.is_empty() {
        eprintln!(
            "warning: QP Newton solve did not converge for MO(s) {bad:?} \
             (root near a Σc pole?); those QP energies are best-effort"
        );
    }
}

/// The quasiparticle window of a run that names none: three occupied and three
/// virtual orbitals around the gap, of the spin with more occupied ones.
fn default_qp_range(spaces: &OrbitalSpaces) -> std::ops::Range<usize> {
    let window = |s: &OrbitalSpace| {
        let nocc = s.all_occupied().len();
        nocc.saturating_sub(3)..(nocc + 3).min(s.nmo())
    };
    let widest = spaces.spins().max_by_key(|s| s.all_occupied().len());
    widest.map_or(0..0, window)
}

#[cfg(test)]
mod sigma_rows_tests {
    use super::*;

    fn rows(cont: QpContinuation) -> std::ops::Range<usize> {
        rows_with_core(cont, 0)
    }

    fn rows_with_core(cont: QpContinuation, frozen_core: usize) -> std::ops::Range<usize> {
        let gw = GwConfig {
            method: GwMethod::G0W0,
            qp_continuation: cont,
            ..GwConfig::default()
        };
        // 100 occupied, QP window 97..103
        let space = OrbitalSpace::checked(100, 1000, frozen_core).unwrap();
        sigma_rows(&(97..103), space.active_occupied(), &gw)
    }

    #[test]
    fn contour_and_hybrid_read_every_occupied_row() {
        assert_eq!(rows(QpContinuation::Contour).start, 0);
        assert_eq!(rows(QpContinuation::Hybrid).start, 0);
    }

    /// The frozen orbitals are not in the screening, so contour deformation
    /// reads the active occupied rows only.
    #[test]
    fn contour_reads_no_frozen_row() {
        assert_eq!(rows_with_core(QpContinuation::Contour, 12), 12..103);
    }

    /// Three below and three above the gap, of the larger spin, within the MOs.
    #[test]
    fn the_default_window_straddles_the_gap() {
        let xyz = "3\nh2o\nO 0 0 0\nH 0 0.7 0.6\nH 0 -0.7 0.6\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        for (nmo, want) in [(24, 2..8), (7, 2..7)] {
            let s = OrbitalSpaces::restricted(&mol, nmo, 1).unwrap();
            assert_eq!(default_qp_range(&s), want);
        }
        let triplet = Molecule::parse_xyz(xyz, 0, 3).unwrap();
        let s = OrbitalSpaces::unrestricted(&triplet, [24, 24], 1).unwrap();
        assert_eq!(default_qp_range(&s), 3..9, "alpha has 6 occupied");
    }

    #[test]
    fn pade_keeps_the_window() {
        assert_eq!(rows(QpContinuation::Pade), 97..103);
    }
}
