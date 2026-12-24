//! Opt-in analytic Hessian of closed-shell Kohn-Sham LDA/GGA, pure or global
//! hybrid, with exact four-centre J/K or RI-J (density-fitted Coulomb, exact K)
//! on a grid FIXED IN SPACE (issue #407).
//!
//! The energy differentiated is
//!
//! ```text
//!   E = V_nn + Tr[D h] + ½ Tr[D J(D)] − (a/4) Tr[D K(D)] + Σ_g w_g f(ρ(r_g), σ(r_g)),
//!   D = 2 C_occ C_occᵀ,
//! ```
//!
//! with `a` the exact-exchange fraction (0 for a pure functional) and the grid
//! points and weights frozen at the reference geometry (PySCF
//! `grid_response=False`; see [`crate::ks_fixed_grid`]). It is NOT the
//! derivative of the energy the production KS SCF minimizes on an atom-following
//! grid: that gradient carries the Becke weight response, which this Hessian
//! omits, so the two differ by the grid's translation error and weight
//! derivatives (measured in `tests/ks_fixed_grid_hessian.rs`).
//!
//! The moving-grid variant [`rks_moving_grid_hessian`] (issue #490)
//! differentiates that production energy instead: the same Hessian with the
//! XC skeleton and first-order Fock matrix replaced by their moving-grid
//! versions (points riding their home atom, Becke weights differentiated with
//! the point fixed, home rows filled by translation invariance; see
//! [`crate::ks_fixed_grid`]), everything else shared. It matches central
//! differences of the production gradient (`tests/ks_moving_grid_hessian.rs`).
//! [`HessianMethod::Analytic`] reaches neither. The moving-grid one is what
//! `harmonic_frequencies` runs for a closed-shell KS reference under
//! [`HessianMethod::Auto`] wherever [`rks_moving_grid_hessian_available`]
//! accepts the system (finite differences otherwise), and under the explicit
//! [`HessianMethod::AnalyticMovingGrid`] (CLI `[frequencies] hessian =
//! "analytic-moving-grid"`, Python `run_frequencies(hessian=
//! "analytic-moving-grid")`). The fixed-grid one is library-only.
//!
//! The Hessian is the RHF one with `G(D) = J(D) − ½K(D)` replaced by
//! `G(D) = J(D) − (a/2)K(D) + V1_xc[D]`:
//!
//! * skeleton: the RHF terms with `Γ = ½ D D − (a/4) D D`, plus the XC second
//!   derivative at fixed `D` ([`FixedGridKs::skeleton_hessian`]);
//! * `F^x` gains `∂V_xc/∂x|_D` ([`FixedGridKs::first_order_fock`]) and the
//!   exchange of `F^x` is scaled by `a`;
//! * the CPHF `G` (right-hand side, matrix-vector product and the first-order
//!   orbital energies) gains the XC kernel response `V1_xc[D1]`
//!   ([`crate::ks_fixed_grid::XcResponse`]; for a GGA it includes the `σ`
//!   couplings) and carries the exchange scaled by `a`.
//!
//! # RI-J
//!
//! When the SCF's Coulomb matrix is the fitted one (`df_j_aux` named, or a
//! recorded RI-J route), the energy differentiated has `½ Tr[D J_DF(D)]` in
//! place of the exact Coulomb term and everything else is unchanged: the
//! four-centre `Γ_J` skeleton is replaced by the RI-J skeleton of
//! [`crate::hessian_df::rij_terms`] (3c, 2c-metric and fit-response pieces),
//! `J^x` of `F^x` by the fitted one (including the auxiliary-fit part), and the
//! CPHF `G` takes the SCF's own `DfJ` for its Coulomb part. The XC, exact-K
//! and kernel pieces are the exact-J ones, untouched.
//!
//! # RI-K (global hybrids)
//!
//! When the SCF's exchange matrix is the fitted one (`df_k_aux` named or
//! auto-defaulted for a hybrid, or a recorded RI-K route), the exchange energy is
//! `−(a/4) Tr[D K_DF(D)]`, i.e. the one closed-shell channel of
//! [`crate::hessian_df_k`] with weight `α = −a/4` (the Hartree-Fock `−¼`
//! scaled by `a`) and `X = √2 C_occ`. Every RI-K piece is linear in `α` at fixed
//! `X`, so the HF RI-K terms are reused unchanged with that weight: the
//! four-centre `Γ_K` skeleton is replaced by the RI-K skeleton (3c, 2c-metric
//! and fit-response pieces), the exchange of `F^x` by `2α K^x_DF = −(a/2)K^x_DF`,
//! and the CPHF `G` takes the SCF's own `DfK` (scaled by `a/2`) for its exchange
//! part. A pure functional (`a = 0`) never builds K, so a named `df_k_aux` is
//! inert there, as in the SCF. RI-K composes with exact or RI-J Coulomb.
//!
//! # ECPs
//!
//! `V_ECP` is part of the core Hamiltonian, so it adds the same two terms as in
//! the Hartree-Fock Hessian (`crate::hessian_ecp`): the skeleton
//! `Σ D ∂²V_ECP` to the one-electron part and `∂V_ECP/∂x` to `F^x`. The XC,
//! J/K and fitted pieces do not change: the grid and the density are the
//! valence ones the SCF used.
//!
//! Refused with a typed error naming the next unit: meta-GGA, VV10,
//! range-separated hybrids (and so range-separated RI-K), open-shell
//! references (here; UKS has [`crate::hessian::uks_moving_grid_hessian`]) and
//! external potentials.
//!
//! [`HessianMethod::Auto`]: crate::frequencies::HessianMethod::Auto
//! [`HessianMethod::Analytic`]: crate::frequencies::HessianMethod::Analytic
//! [`HessianMethod::AnalyticMovingGrid`]: crate::frequencies::HessianMethod::AnalyticMovingGrid

use super::{
    add_extra_first_order, check_supported_except_functional, cpks_response_with, extra_skeleton,
    first_order_ao, hessian_band_bytes, max_abs, nuclear_term, parts_from_terms, rank_local,
    skeleton_hess_1e, skeleton_hess_2e, skeleton_hess_overlap, Fock1Budget, FockSpec, Reference,
    RhfHessianParts, TwoElectronBuilder,
};
use crate::gradient::build_energy_weighted_density;
use crate::hessian_df::RijMutants;
use crate::hessian_df_k::RikMutants;
use crate::ks_fixed_grid::{FixedGridKs, GridMode, XcGeometry, XcMutants};
use crate::options::AuxBasis;
use crate::result::{ScfResult, Spin};
use crate::rhf::RhfConfig;
use crate::screening::SchwarzBounds;
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_dft::libxc::{k_mix_from_xc_def, xc_def_from_name, FunctionalFamily};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::Array2;

/// Deliberately broken constructions for the mutation tests; `Default` is
/// production.
#[derive(Debug, Clone, Copy)]
pub struct KsFixedGridMutants {
    /// Scale factors on the four XC pieces of skeleton and first-order Fock.
    pub xc: XcMutants,
    /// Scale factor on the kernel response inside the CPHF (0 drops it).
    pub response_fxc: f64,
    /// Scale factor on the exact-exchange fraction `a` in the four-centre
    /// skeleton `Γ_K` (0 treats the hybrid as pure, 1 is production).
    pub skeleton_exx: f64,
    /// The same for the exact-exchange part of the fixed-density first-order
    /// Fock matrix.
    pub fock_exx: f64,
    /// The same for the exact-exchange part of the CPHF `G`.
    pub response_exx: f64,
    /// Scale on the gradient-dependent kernel derivatives (`f_σ`, `f_ρσ`,
    /// `f_σσ`) inside the CPHF `G` (0 treats a GGA kernel as an LDA one).
    pub response_gradient: f64,
    /// RI-J constructions broken one at a time (see [`RijMutants`]).
    pub rij: RijMutants,
    /// RI-J: keep the exact four-centre `Γ_J` skeleton instead of the fitted one.
    pub exact_j_skeleton: bool,
    /// RI-J: build `J^x` of the first-order Fock matrix from exact integrals.
    pub exact_j_first_order: bool,
    /// RI-J: CPHF Coulomb from the exact four-centre `J` instead of the SCF's `DfJ`.
    pub exact_j_response: bool,
    /// RI-K constructions broken one at a time (see [`RikMutants`]; its
    /// `cphf_*` fields act only on the Hartree-Fock path).
    pub rik: RikMutants,
    /// RI-K: keep the exact four-centre `Γ_K` skeleton instead of the fitted one.
    pub exact_k_skeleton: bool,
    /// RI-K: build the exchange of the first-order Fock matrix from exact integrals.
    pub exact_k_first_order: bool,
    /// RI-K: CPHF exchange from the exact four-centre `K` instead of the SCF's `DfK`.
    pub exact_k_response: bool,
    /// RI-K: the fitted skeleton and `K^x` with the Hartree-Fock weight `−¼`
    /// instead of `−a/4` (the exact-exchange fraction forgotten).
    pub rik_alpha_ignores_exx: bool,
    /// RI-K: the skeleton and `K^x` fitted over the RI-J auxiliary basis
    /// instead of the exchange one (visible only when the two differ).
    pub rik_terms_from_j_aux: bool,
    /// RI-K: the CPHF `DfK` built over the RI-J auxiliary basis instead of
    /// the exchange one (visible only when the two differ).
    pub cphf_dfk_from_j_aux: bool,
    /// Not a defect: the CPHF fitted K through the density path instead of
    /// the factored route (the oracle the factored route is anchored
    /// against).
    pub cphf_density_path_k: bool,
}

impl Default for KsFixedGridMutants {
    fn default() -> Self {
        KsFixedGridMutants {
            xc: XcMutants::default(),
            response_fxc: 1.0,
            skeleton_exx: 1.0,
            fock_exx: 1.0,
            response_exx: 1.0,
            response_gradient: 1.0,
            rij: RijMutants::default(),
            exact_j_skeleton: false,
            exact_j_first_order: false,
            exact_j_response: false,
            rik: RikMutants::default(),
            exact_k_skeleton: false,
            exact_k_first_order: false,
            exact_k_response: false,
            rik_alpha_ignores_exx: false,
            rik_terms_from_j_aux: false,
            cphf_dfk_from_j_aux: false,
            cphf_density_path_k: false,
        }
    }
}

pub(super) fn unsupported(what: &str, next: &str) -> FerricError {
    FerricError::General(format!(
        "the analytic Kohn-Sham Hessian (fixed or moving grid) does not support {what} (not yet \
         implemented; next unit: {next}); use the finite-difference Hessian"
    ))
}

/// Typed refusals for everything outside closed-shell LDA/GGA (pure or global hybrid)
/// with exact or RI-J Coulomb and exact or RI-K exchange.
fn ks_refusal(rks: &ScfResult, config: &RhfConfig) -> Result<(), FerricError> {
    let name = config.xc.as_deref().ok_or_else(|| {
        FerricError::General(
            "the analytic Kohn-Sham Hessian needs a Kohn-Sham configuration \
             (RhfConfig::xc is unset); use rhf_hessian for Hartree-Fock"
                .into(),
        )
    })?;
    let xc = xc_def_from_name(name)
        .map_err(|e| FerricError::General(format!("fixed-grid KS Hessian: libxc: {e:?}")))?;
    functional_refusal(name, &xc)?;
    if rks.spin != Spin::Restricted {
        return Err(unsupported(
            "an open-shell (UKS/ROKS) reference (a UKS result is differentiated by \
             uks_moving_grid_hessian)",
            "the ROKS Roothaan-coupled response",
        ));
    }
    let route = crate::gradient::active_df_route(rks);
    if route.is_some_and(|r| r.rsh_k.is_some()) {
        return Err(unsupported(
            "range-separated density-fitted exchange",
            "range-separated exchange (erfc/erf pair) in the CPHF",
        ));
    }
    embedding_refusal(config)
}

/// An external potential (point charges, a field, smeared charges) is refused.
/// An ECP is supported: it is a one-electron operator of the core Hamiltonian,
/// so its skeleton and `∂V_ECP/∂x` enter exactly as in the Hartree-Fock
/// Hessian ([`super::extra_skeleton`], [`super::add_extra_first_order`]); the
/// ECP-specific limits (shells above f, the libecpint backend, an ECP not
/// applied to the molecule) are the closed- and open-shell checklists'.
pub(super) fn embedding_refusal(config: &RhfConfig) -> Result<(), FerricError> {
    if config.external_potential.is_some() {
        return Err(unsupported(
            "an external potential",
            "embedding terms with the XC kernel",
        ));
    }
    Ok(())
}

/// The refusals of [`rks_moving_grid_hessian`] that need no SCF, so a driver
/// can refuse an unsupported request before paying for one: no functional
/// (Hartree-Fock has no XC grid), meta-GGA, VV10, range-separated or double
/// hybrids, an external potential, and everything the closed-shell RHF Hessian
/// refuses before its SCF (a non-Coulomb operator, COSX, implicit solvation,
/// polarizable embedding, fractional occupations, cDFT, MOM). The production
/// SCF grid is always the atom-centred one, so an explicit-point grid cannot
/// reach this route. The
/// checks that need the SCF (open shell, the recorded fitting route, Fock
/// consistency) stay in the Hessian itself.
pub fn rks_moving_grid_hessian_preflight(
    _mol: &Molecule,
    _bs: &BasisSet,
    op: Operator,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    let name = config.xc.as_deref().ok_or_else(|| {
        FerricError::General(
            "the analytic moving-grid Kohn-Sham Hessian needs a Kohn-Sham functional \
             (RhfConfig::xc is unset): Hartree-Fock has no XC grid; use the analytic RHF \
             Hessian (hessian = \"analytic\" or \"auto\")"
                .into(),
        )
    })?;
    let xc = xc_def_from_name(name)
        .map_err(|e| FerricError::General(format!("moving-grid KS Hessian: libxc: {e:?}")))?;
    functional_refusal(name, &xc)?;
    embedding_refusal(config)?;
    // Everything but the functional is the closed-shell checklist (operator,
    // COSX, solvation, embedding, fractional occupations, cDFT, MOM), which
    // the Hessian runs again after the SCF.
    let hf = RhfConfig {
        xc: None,
        ..config.clone()
    };
    if let Some(what) = super::preflight_problem(Reference::Rhf, op, &hf)? {
        return Err(unsupported(
            &what,
            "support for it in the closed-shell analytic Hessian",
        ));
    }
    Ok(())
}

/// THE pre-SCF support predicate of [`rks_moving_grid_hessian`]: `Ok` when
/// the analytic moving-grid Kohn-Sham Hessian supports the system as far as
/// can be decided without an SCF. It is
/// [`rks_moving_grid_hessian_preflight`] plus the molecule- and basis-level
/// checks of the closed-shell analytic Hessian (a closed shell, no ghost
/// atoms, the RI-J / RI-K engines and metric probes, RI-K memory, libint2
/// second-derivative engines for this basis) on the fitting bases the SCF
/// will use (resolved exactly as `solve_rhf` does: unset means the default
/// `def2-universal-jkfit` for J, and for K of a hybrid; `Some("")` means
/// exact; a pure functional builds no K). The size of the grid and basis does
/// not enter: the response's orbitals on the grid go to disk, or are
/// recomputed, when memory does not hold them. Both [`crate::frequencies::HessianMethod::AnalyticMovingGrid`]
/// (which returns the error) and [`crate::frequencies::HessianMethod::Auto`]
/// for a closed-shell KS reference (which runs finite differences instead)
/// consult this one function, so the two cannot drift.
pub fn rks_moving_grid_hessian_available(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    rks_moving_grid_hessian_check(mol, prep, op, config, super::MetricGate::Auto).map(|_| ())
}

/// [`rks_moving_grid_hessian_available`] with the RI-K conditioning gate
/// applied as `gate` says (`Auto` refuses a metric whose roundoff bound
/// exceeds the finite-difference route's error, `Explicit` accepts and the Hessian
/// warns, as the explicit Hartree-Fock route does). Returns the exchange
/// metric's conditioning when K is fitted, for the certificate.
pub fn rks_moving_grid_hessian_check(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
    gate: super::MetricGate,
) -> Result<Option<crate::hessian_df_k::RikConditioning>, FerricError> {
    rks_moving_grid_hessian_preflight(mol, prep.basis_set(), op, config)?;
    let name = config.xc.as_deref().unwrap_or_default();
    let grid = FixedGridKs::new(
        mol,
        name,
        &config
            .dft_grid
            .clone()
            .unwrap_or_else(ferric_dft::grid::AtomicGridConfig::production),
    )?;
    let resolve = |requested: &Option<AuxBasis>, needed: bool| match requested {
        None if needed => Some(AuxBasis::default_jk()),
        None => Some(AuxBasis::Off),
        Some(a) => Some(a.clone()),
    };
    let hf = RhfConfig {
        xc: None,
        df_j_aux: resolve(&config.df_j_aux, true),
        df_k_aux: resolve(&config.df_k_aux, grid.exact_exchange() > 0.0),
        ..config.clone()
    };
    // A pure functional builds no K, whatever `df_k_aux` names.
    let hf = if grid.exact_exchange() == 0.0 {
        RhfConfig {
            df_k_aux: Some(AuxBasis::Off),
            ..hf
        }
    } else {
        hf
    };
    super::available(
        Reference::Rhf,
        mol,
        prep,
        op,
        &hf,
        grid.exact_exchange() > 0.0,
        gate,
    )
    .map_err(|e| {
        FerricError::General(format!(
            "the analytic Kohn-Sham Hessian (fixed or moving grid) does not support this system \
             (the closed-shell analytic Hessian's check: {e}); use the finite-difference Hessian"
        ))
    })
}

pub(super) fn functional_refusal(
    name: &str,
    xc: &ferric_dft::libxc::XcDef,
) -> Result<(), FerricError> {
    let mix = k_mix_from_xc_def(xc);
    if xc.vv10.is_some() {
        return Err(unsupported(
            &format!("VV10 nonlocal correlation ('{name}')"),
            "VV10 response kernel",
        ));
    }
    if xc.is_double_hybrid() {
        return Err(unsupported(
            &format!("a double hybrid ('{name}'): its MP2 term is not differentiated"),
            "double-hybrid MP2 Hessian",
        ));
    }
    if mix.omega > 0.0 {
        return Err(unsupported(
            &format!("a range-separated hybrid ('{name}')"),
            "range-separated exchange (erfc/erf pair) in the CPHF",
        ));
    }
    if xc
        .funcs
        .iter()
        .any(|f| f.family() == FunctionalFamily::MetaGga)
    {
        return Err(unsupported(
            &format!("a meta-GGA ('{name}')"),
            "tau-dependent XC nuclear derivatives (V_xc^x and the XC skeleton)",
        ));
    }
    if mix.sr != mix.lr {
        return Err(unsupported(
            &format!("a functional with unequal short- and long-range exchange ('{name}')"),
            "range-separated exchange (erfc/erf pair) in the CPHF",
        ));
    }
    Ok(())
}

/// `config` as the closed-shell checklist sees it: no functional, and an unset
/// `df_j_aux` resolved the way `solve_rhf` resolves it (a Kohn-Sham SCF fits J
/// over the default basis), so the SAME `RhfConfig` serves the SCF and the
/// Hessian. A stated basis that differs from the recorded route is refused here
/// with a Kohn-Sham message.
pub(super) fn checklist_config(
    rks: &ScfResult,
    config: &RhfConfig,
    exx: f64,
) -> Result<RhfConfig, FerricError> {
    let mut hf = RhfConfig {
        xc: None,
        ..config.clone()
    };
    // A pure functional never builds K (the SCF's consumption gate), so a named
    // `df_k_aux` is inert for it and the route records no exchange fit.
    if exx == 0.0 {
        hf.df_k_aux = Some(AuxBasis::Off);
    }
    let Some(route) = crate::gradient::active_df_route(rks) else {
        return Ok(hf);
    };
    let default = Some(crate::FitBasis::default_jk());
    if hf.df_j_aux.is_none() && route.j_aux == default {
        hf.df_j_aux = route.j_aux.clone().map(AuxBasis::Fit);
    }
    if hf.df_k_aux.is_none() && route.k_aux == default {
        hf.df_k_aux = route.k_aux.clone().map(AuxBasis::Fit);
    }
    for (what, stated, recorded, named) in [
        ("J", &hf.df_j_aux, &route.j_aux, &config.df_j_aux),
        ("K", &hf.df_k_aux, &route.k_aux, &config.df_k_aux),
    ] {
        if stated.as_ref().and_then(AuxBasis::fit) != recorded.as_ref() {
            let key = if what == "J" { "df_j_aux" } else { "df_k_aux" };
            return Err(FerricError::General(format!(
                "the analytic Kohn-Sham Hessian: the SCF fitted {what} over {recorded:?} but the \
                 configuration states {key} = {named:?}. Pass the RhfConfig the SCF ran with \
                 ({key} = None means the default {:?} where the SCF fits {what}, as in \
                 solve_rhf; Some(\"\") means exact {what}). Do not fall back to \
                 harmonic_frequencies for a KS result: it differentiates the moving-grid surface \
                 (with the Becke weight response), a different one; rks_moving_grid_hessian is \
                 the analytic Hessian of that surface.",
                crate::fock_assembly::DEFAULT_JK_AUX
            )));
        }
    }
    Ok(hf)
}

/// One density fit (RI-J or RI-K) of the SCF being differentiated: a factory
/// for its auxiliary basis (called once per consumer; the basis is cheap to
/// prepare) and the three-index budget. NOT public API beyond the exactness
/// anchors.
#[doc(hidden)]
pub struct KsFit<'a> {
    /// Prepares the auxiliary basis at the reference geometry.
    pub aux: &'a dyn Fn() -> Result<PreparedBasis, FerricError>,
    /// Resident three-index budget handed to the fitters, bytes.
    pub budget_bytes: usize,
    /// Storage precision of the SCF's RI-J tensor, which the RI-J terms and
    /// the response J follow (unused for the RI-K fit; f64 for the injected
    /// fixed-grid SCF, whose `DfJ` is f64).
    pub precision: crate::df_j::RiJPrecision,
}

/// The RI-J fit (the same type as the RI-K one).
#[doc(hidden)]
pub type KsJFit<'a> = KsFit<'a>;

/// The fits of the SCF: Coulomb (`None` = exact J) and exchange (`None` =
/// exact K, or a pure functional, which has no K).
#[doc(hidden)]
#[derive(Clone, Copy, Default)]
pub struct KsFits<'a> {
    /// RI-J.
    pub j: Option<&'a KsFit<'a>>,
    /// RI-K.
    pub k: Option<&'a KsFit<'a>>,
}

/// The RI-J auxiliary basis name and budget of the SCF, or `None` for exact J:
/// the recorded route when the SCF ran the production path, else the name the
/// configuration states (the injected fixed-grid SCF records no route).
fn resolve_j_fit(
    rks: &ScfResult,
    config: &RhfConfig,
) -> Option<(crate::FitBasis, usize, crate::df_j::RiJPrecision)> {
    if let Some(r) = crate::gradient::active_df_route(rks) {
        return r
            .j_aux
            .clone()
            .map(|n| (n, r.budget_bytes, r.ri_j_precision));
    }
    // No route: the injected fixed-grid SCF, whose `DfJ::new` is f64.
    let name = config.df_j_aux.as_ref().and_then(AuxBasis::fit).cloned()?;
    Some((
        name,
        crate::rhf::resolve_three_index_budget(config.three_index_budget_bytes),
        crate::df_j::RiJPrecision::F64,
    ))
}

/// [`resolve_j_fit`] for the exchange: `None` for exact K and for a pure
/// functional (`exx = 0`, whose SCF never builds K).
fn resolve_k_fit(
    rks: &ScfResult,
    config: &RhfConfig,
    exx: f64,
) -> Option<(crate::FitBasis, usize)> {
    if exx == 0.0 {
        return None;
    }
    if let Some(r) = crate::gradient::active_df_route(rks) {
        return r.k_aux.clone().map(|n| (n, r.budget_bytes));
    }
    let name = config.df_k_aux.as_ref().and_then(AuxBasis::fit).cloned()?;
    Some((
        name,
        crate::rhf::resolve_three_index_budget(config.three_index_budget_bytes),
    ))
}

/// Largest `|F_rebuilt − F_scf|` (Hartree) for which `rks` is accepted as a
/// converged SCF of the energy this Hessian differentiates. The SCF stores the
/// Fock matrix built from its FINAL density, so for the right energy the
/// rebuilt matrix agrees to rounding whatever the density convergence:
/// measured 0 to 3.6e-15 Ha (injected SCF at density_conv 1e-11, production
/// SCF at 1e-11 and at the library default 1e-6). The bar is 1e-8, seven
/// orders above that; the wrong-reference scenarios sit at 0.14 (a point charge
/// of 0.5 the configuration lacks), 0.17 (a PBE result) and 2.0 (an HF result).
pub(super) const FOCK_CONSISTENCY_TOL: f64 = 1e-8;

/// The Fock matrix rebuilt from `rks.density_r()` with the (exact or RI-J) J,
/// (exact or RI-K) K and fixed-grid KS energy this Hessian differentiates must
/// reproduce `rks.fock_r()`. The configuration only names the functional, so an
/// HF result, a result of another functional, or one converged with an external
/// potential or field that `config` does not carry would otherwise return a
/// silently wrong Hessian.
fn fock_consistency(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    grid: &FixedGridKs,
    fits: KsFits<'_>,
) -> Result<(), FerricError> {
    let diff = rks_fixed_grid_fock_residual(ctx, mol, prep, bounds, rks, grid, fits)?;
    if diff > FOCK_CONSISTENCY_TOL {
        return Err(FerricError::General(format!(
            "the SCF result is not a converged closed-shell Kohn-Sham solution (with the Coulomb \
             and exchange matrices the fits state) of the molecule, basis and functional passed \
             (the Fock matrix rebuilt at its density differs from the stored one by {diff:.2e} \
             Ha > {FOCK_CONSISTENCY_TOL:.0e}): a Hartree-Fock or other-functional result, a \
             missing external potential, or an unconverged SCF"
        )));
    }
    Ok(())
}

/// `max |F_rebuilt(D) − F_scf|` of [`fock_consistency`], Hartree. With
/// `fits.j` the Coulomb matrix is the fitted one, with `fits.k` the exchange.
#[doc(hidden)]
pub fn rks_fixed_grid_fock_residual(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    grid: &FixedGridKs,
    fits: KsFits<'_>,
) -> Result<f64, FerricError> {
    use crate::fock::{JBuilder, KBuilder};
    let d = rks.density_r();
    let mut j = Array2::<f64>::zeros(d.dim());
    let mut k = Array2::<f64>::zeros(d.dim());
    crate::rhf::build_jk(ctx, prep, bounds, 1e-14, d, &mut j, &mut k)?;
    if let Some(fit) = fits.j {
        j.fill(0.0);
        let dfbs = (fit.aux)()?;
        crate::df_j::DfJ::new_with_precision_on(
            Some(ctx),
            bounds.op,
            prep,
            &dfbs,
            fit.budget_bytes,
            fit.precision,
        )?
        .build(d, &mut j)?;
    }
    if let Some(fit) = fits.k {
        k.fill(0.0);
        let dfbs = (fit.aux)()?;
        crate::df_k::DfK::new(bounds.op, prep, &dfbs, fit.budget_bytes)?.build(d, &mut k)?;
    }
    let h =
        ferric_integrals::oneelectron::hcore_ecp_with_external(prep, mol, prep.basis_set(), None)?;
    let (_exc, v) = grid.energy_vxc(&XcGeometry::new(mol, prep)?, d)?;
    let f = h + j + v - &(0.5 * grid.exact_exchange() * &k);
    Ok(max_abs(&(f - rks.fock_r())))
}

/// The analytic Hessian of the fixed-grid closed-shell KS energy, (3N, 3N).
/// See the module doc for what it is and is not the Hessian of.
pub fn rks_fixed_grid_hessian(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
) -> Result<Array2<f64>, FerricError> {
    Ok(rks_fixed_grid_hessian_parts(ctx, mol, prep, op, bounds, rks, config)?.total())
}

/// [`rks_fixed_grid_hessian`] with the per-term breakdown. The XC second
/// derivative is reported in `two_electron`.
pub fn rks_fixed_grid_hessian_parts(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
) -> Result<RhfHessianParts, FerricError> {
    crate::x2c::refuse_relativistic(rks.relativistic, "analytic Hessian")?;
    ks_refusal(rks, config)?;
    let name = config.xc.as_deref().unwrap_or_default();
    let cfg = config
        .dft_grid
        .clone()
        .unwrap_or_else(ferric_dft::grid::AtomicGridConfig::production);
    let grid = FixedGridKs::new(mol, name, &cfg)?;
    rks_fixed_grid_hessian_parts_with(
        ctx,
        mol,
        prep,
        op,
        bounds,
        rks,
        config,
        &grid,
        &KsFixedGridMutants::default(),
    )
}

/// [`rks_fixed_grid_hessian_parts`] on a caller-built grid and with
/// deliberately broken constructions (mutation tests).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn rks_fixed_grid_hessian_parts_with(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
    grid: &FixedGridKs,
    mutants: &KsFixedGridMutants,
) -> Result<RhfHessianParts, FerricError> {
    crate::x2c::refuse_relativistic(rks.relativistic, "analytic Hessian")?;
    ks_hessian_parts_in_mode(
        ctx,
        mol,
        prep,
        op,
        bounds,
        rks,
        config,
        grid,
        mutants,
        GridMode::Fixed,
    )
}

/// The analytic Hessian of the closed-shell KS energy on the PRODUCTION
/// (moving) grid, (3N, 3N): the surface `ks_gradient_closed` differentiates,
/// with the Becke weight response (issue #490). `HessianMethod::Auto` (for a
/// closed-shell KS reference [`rks_moving_grid_hessian_available`] accepts)
/// and `HessianMethod::AnalyticMovingGrid` reach it; `Analytic` does not.
/// Same functionals, fits and refusals as [`rks_fixed_grid_hessian`] (the
/// SCF-free ones also in [`rks_moving_grid_hessian_preflight`]); the XC skeleton and first-order Fock matrix are
/// the moving-grid ones ([`FixedGridKs::skeleton_hessian_moving`],
/// [`FixedGridKs::first_order_fock_moving`]) and everything else is shared.
pub fn rks_moving_grid_hessian(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
) -> Result<Array2<f64>, FerricError> {
    Ok(rks_moving_grid_hessian_parts(ctx, mol, prep, op, bounds, rks, config)?.total())
}

/// [`rks_moving_grid_hessian`] with the per-term breakdown (the XC second
/// derivative is reported in `two_electron`).
pub fn rks_moving_grid_hessian_parts(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
) -> Result<RhfHessianParts, FerricError> {
    crate::x2c::refuse_relativistic(rks.relativistic, "analytic Hessian")?;
    ks_refusal(rks, config)?;
    let name = config.xc.as_deref().unwrap_or_default();
    let cfg = config
        .dft_grid
        .clone()
        .unwrap_or_else(ferric_dft::grid::AtomicGridConfig::production);
    let grid = FixedGridKs::new(mol, name, &cfg)?;
    rks_moving_grid_hessian_parts_with(
        ctx,
        mol,
        prep,
        op,
        bounds,
        rks,
        config,
        &grid,
        &KsFixedGridMutants::default(),
    )
}

/// [`rks_moving_grid_hessian_parts`] on a caller-built grid (built by
/// [`FixedGridKs::new`] at this geometry) and with deliberately broken
/// constructions (mutation tests).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn rks_moving_grid_hessian_parts_with(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
    grid: &FixedGridKs,
    mutants: &KsFixedGridMutants,
) -> Result<RhfHessianParts, FerricError> {
    crate::x2c::refuse_relativistic(rks.relativistic, "analytic Hessian")?;
    ks_hessian_parts_in_mode(
        ctx,
        mol,
        prep,
        op,
        bounds,
        rks,
        config,
        grid,
        mutants,
        GridMode::Moving,
    )
}

#[allow(clippy::too_many_arguments)]
fn ks_hessian_parts_in_mode(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
    grid: &FixedGridKs,
    mutants: &KsFixedGridMutants,
    mode: GridMode,
) -> Result<RhfHessianParts, FerricError> {
    ks_refusal(rks, config)?;
    let nbf = prep.nbasis();
    if rks.density_total.dim() != (nbf, nbf) {
        return Err(FerricError::General(format!(
            "KS Hessian: the SCF result has a {:?} density but the basis has {nbf} functions; \
             pass the result converged for this molecule and basis",
            rks.density_total.dim()
        )));
    }
    // Everything but the functional is the closed-shell checklist; a stated or
    // recorded RI-J / RI-K basis goes through the same engine and metric probes
    // as RHF.
    let exx = grid.exact_exchange();
    let j_fit = resolve_j_fit(rks, config);
    let k_fit = resolve_k_fit(rks, config, exx);
    let hf_config = checklist_config(rks, config, exx)?;
    check_supported_except_functional(Reference::Rhf, mol, prep, op, bounds, rks, &hf_config)?;
    let aux = |fit: crate::FitBasis| move || fit.prepare(mol);
    let j_factory = j_fit.clone().map(|(n, _, _)| aux(n));
    let k_factory = k_fit.clone().map(|(n, _)| aux(n));
    let jf = j_factory
        .as_ref()
        .zip(j_fit)
        .map(|(f, (_, budget_bytes, precision))| KsFit {
            aux: f,
            budget_bytes,
            precision,
        });
    let kf = k_factory
        .as_ref()
        .zip(k_fit)
        .map(|(f, (_, budget_bytes))| KsFit {
            aux: f,
            budget_bytes,
            precision: crate::df_j::RiJPrecision::F64,
        });
    let fits = KsFits {
        j: jf.as_ref(),
        k: kf.as_ref(),
    };
    rks_fixed_grid_hessian_core(
        ctx,
        mol,
        prep,
        op,
        bounds,
        rks,
        config,
        (grid, mode),
        fits,
        mutants,
    )
}

/// [`rks_fixed_grid_hessian_parts_with`] for an SCF whose Coulomb and/or
/// exchange matrices are fitted over the caller's auxiliary bases (exactness
/// anchors: a basis that spans the density's products, a richer basis, a
/// mutated fit). The caller owns the checks `check_supported` would run for a
/// named basis.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn rks_fixed_grid_hessian_parts_with_aux(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
    grid: &FixedGridKs,
    fits: KsFits<'_>,
    mutants: &KsFixedGridMutants,
) -> Result<RhfHessianParts, FerricError> {
    crate::x2c::refuse_relativistic(rks.relativistic, "analytic Hessian")?;
    ks_refusal(rks, config)?;
    let hf_config = RhfConfig {
        xc: None,
        df_j_aux: None,
        df_k_aux: None,
        ..config.clone()
    };
    check_supported_except_functional(Reference::Rhf, mol, prep, op, bounds, rks, &hf_config)?;
    rks_fixed_grid_hessian_core(
        ctx,
        mol,
        prep,
        op,
        bounds,
        rks,
        config,
        (grid, GridMode::Fixed),
        fits,
        mutants,
    )
}

/// The fitted Coulomb and exchange pieces of the skeleton and of `F^x`.
struct FittedTerms {
    /// Sum of the RI-J and RI-K skeletons (zero when nothing is fitted).
    skeleton: Array2<f64>,
    /// Fitted `J^x` and `−(a/2) K^x_DF` added to the fixed-density `F^x`.
    first_order: Vec<Array2<f64>>,
    /// The global-pool charge of the first-order Fock / CPHF phase that
    /// follows the RI-K terms (held until the Hessian returns).
    cphf_charge: Option<ferric_core::memory::pool::Reservation>,
}

/// RI-J (`rij_terms_with_aux`) and RI-K (`rik_channel_terms_with_aux`, the one
/// closed-shell channel `X = √2 C_occ` with weight `α = −a/4`) pieces. The RI-K
/// pieces are linear in `α` at fixed `X`, so the exact-exchange mutants scale
/// the skeleton and `K^x` separately exactly as a scaled `α` would.
#[allow(clippy::too_many_arguments)]
fn fitted_terms(
    natoms: usize,
    prep: &PreparedBasis,
    op: Operator,
    rks: &ScfResult,
    nocc: usize,
    exx: f64,
    fits: KsFits<'_>,
    mutants: &KsFixedGridMutants,
) -> Result<FittedTerms, FerricError> {
    let d = rks.density_r();
    let n3 = 3 * natoms;
    let mut skeleton = Array2::<f64>::zeros((n3, n3));
    let mut first_order = vec![Array2::<f64>::zeros(d.dim()); n3];
    if let Some(fit) = fits.j {
        let rij = crate::hessian_df::rij_terms_with_aux_at_precision(
            natoms,
            prep,
            (fit.aux)()?,
            op,
            fit.budget_bytes,
            d,
            &mutants.rij,
            fit.precision,
        )?;
        if !mutants.exact_j_skeleton {
            skeleton += &rij.skeleton;
        }
        if !mutants.exact_j_first_order {
            for (f, j) in first_order.iter_mut().zip(&rij.first_order_j) {
                *f += j;
            }
        }
    }
    let mut cphf_charge = None;
    if let Some(fit) = fits.k {
        let x = super::rik_occupied_factor(rks, nocc, d)?;
        let channel = crate::hessian_df_k::RikChannel {
            x: &x,
            alpha: crate::hessian_df_k::RIK_ALPHA
                * if mutants.rik_alpha_ignores_exx {
                    1.0
                } else {
                    exx
                },
        };
        let dfbs = (fit.aux)()?;
        let naux = dfbs.nbasis();
        let mut rik = crate::hessian_df_k::rik_channel_terms_with_aux(
            natoms,
            prep,
            dfbs,
            op,
            fit.budget_bytes,
            &[channel],
            &mutants.rik,
        )?;
        cphf_charge = Some(crate::hessian_df_k::reserve_cphf_phase(
            natoms,
            prep.nbasis(),
            &[nocc],
            naux,
        )?);
        if !mutants.exact_k_skeleton {
            skeleton.scaled_add(mutants.skeleton_exx, &rik.skeleton);
        }
        if !mutants.exact_k_first_order {
            let kx = rik.channels.remove(0).first_order_fock;
            for (f, k) in first_order.iter_mut().zip(&kx) {
                f.scaled_add(mutants.fock_exx, k);
            }
        }
    }
    Ok(FittedTerms {
        skeleton,
        first_order,
        cphf_charge,
    })
}

/// The RI-J fitter the CPHF `G` uses: the SCF's own `DfJ` (a mutant swaps in
/// the exact four-centre matrix). A collective (its f32 decision is agreed).
fn cphf_dfj(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    op: Operator,
    fits: KsFits<'_>,
    mutants: &KsFixedGridMutants,
) -> Result<Option<crate::df_j::DfJ<'static>>, FerricError> {
    match fits.j {
        Some(fit) if !mutants.exact_j_response => {
            Ok(Some(crate::df_j::DfJ::new_with_precision_on(
                Some(ctx),
                op,
                prep,
                &(fit.aux)()?,
                fit.budget_bytes,
                fit.precision,
            )?))
        }
        _ => Ok(None),
    }
}

/// The RI-K fitter the CPHF `G` uses: the SCF's own `DfK` (a mutant swaps in
/// the exact four-centre matrix). Rank-local.
fn cphf_dfk(
    prep: &PreparedBasis,
    op: Operator,
    fits: KsFits<'_>,
    mutants: &KsFixedGridMutants,
) -> Result<Option<crate::df_k::DfK<'static>>, FerricError> {
    match fits.k {
        Some(fit) if !mutants.exact_k_response => Ok(Some(crate::df_k::DfK::new(
            op,
            prep,
            &(fit.aux)()?,
            fit.budget_bytes,
        )?)),
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn rks_fixed_grid_hessian_core(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
    (grid, mode): (&FixedGridKs, GridMode),
    fits: KsFits<'_>,
    mutants: &KsFixedGridMutants,
) -> Result<RhfHessianParts, FerricError> {
    let mut phases = ferric_core::timing::PhaseAccumulator::new().report_on_drop("RKS Hessian");
    let t = phases.begin("Fock consistency check");
    fock_consistency(ctx, mol, prep, bounds, rks, grid, fits)?;
    phases.stop(t);

    let nocc = (mol.nelec() / 2) as usize;
    let exx = grid.exact_exchange();
    let nuclear = nuclear_term(mol, config);
    // Mutants: the RI-K pieces or the CPHF DfK fitted over the RI-J basis.
    let j_for_k = |on: bool| match (on, fits.j, fits.k) {
        (true, Some(j), Some(_)) => KsFits {
            j: fits.j,
            k: Some(j),
        },
        _ => fits,
    };
    let geo = XcGeometry::new(mol, prep)?;
    // The rank-local steps between the Fock check's collectives and the
    // CPKS's.
    let (one_electron, overlap, two_electron, first, _cphf_charge, df_k, g) =
        rank_local(ctx, || {
            let natoms = mol.atoms.len();
            let d = rks.density_r();
            let w = build_energy_weighted_density(rks, nocc);
            let t = phases.begin("1e + overlap skeleton");
            // `extra_skeleton` is the ECP skeleton here (an external potential is refused).
            let one_electron =
                skeleton_hess_1e(prep, natoms, &[], d)? + extra_skeleton(mol, prep, config, d)?;
            let overlap = skeleton_hess_overlap(prep, natoms, &w)?;
            phases.stop(t);
            let t = phases.begin("2e skeleton + J/K first-order");
            let sub = phases.begin("  fitted RI-J / RI-K terms");
            let fitted = fitted_terms(
                natoms,
                prep,
                op,
                rks,
                nocc,
                exx,
                j_for_k(mutants.rik_terms_from_j_aux),
                mutants,
            )?;
            phases.stop_nested(sub);
            // A fitted Coulomb (exchange) term replaces the four-centre Gamma_J
            // (Gamma_K); the mutants keep the exact one.
            let keep_j = fits.j.is_none() || mutants.exact_j_skeleton;
            let keep_k = fits.k.is_none() || mutants.exact_k_skeleton;
            let c_j = if keep_j { 0.5 } else { 0.0 };
            let c_k = if keep_k {
                -0.25 * exx * mutants.skeleton_exx
            } else {
                0.0
            };
            let sub = phases.begin("  four-centre 2e skeleton");
            let mut two_electron = if c_j == 0.0 && c_k == 0.0 {
                Array2::<f64>::zeros((3 * natoms, 3 * natoms))
            } else {
                let gam = crate::gradient::Gamma::new()
                    .coulomb(c_j, d, d)
                    .exchange(c_k, d, d);
                skeleton_hess_2e(prep, op, bounds, natoms, &gam, hessian_band_bytes(config))?
            };
            phases.stop_nested(sub);
            phases.stop(t);
            let t = phases.begin("XC skeleton (2nd derivative)");
            two_electron += &grid.skeleton_hessian_for(mode, &geo, d, &mutants.xc)?;
            phases.stop(t);
            two_electron += &fitted.skeleton;
            let t = phases.begin("2e skeleton + J/K first-order");

            let no_density = Array2::<f64>::zeros(d.dim());
            let fitted_j_first = fits.j.is_some() && !mutants.exact_j_first_order;
            let fitted_k_first = fits.k.is_some() && !mutants.exact_k_first_order;
            let spec = FockSpec {
                coulomb: if fitted_j_first { &no_density } else { d },
                exchange: if fitted_k_first { &no_density } else { d },
                k_scale: 0.5 * exx * mutants.fock_exx,
            };
            let sub = phases.begin("  first-order 1e + four-centre Fock");
            let fock1 = Fock1Budget::for_run(config, fitted.cphf_charge.is_some());
            let mut first = first_order_ao(prep, op, bounds, natoms, &[], &[spec], fock1)?;
            add_extra_first_order(&mut first, mol, prep, config)?;
            phases.stop_nested(sub);
            first.add(0, &fitted.first_order)?;
            phases.stop(t);
            super::first_order::xc_storage_notice(natoms, prep.nbasis(), 1)?;
            let t = phases.begin("XC first-order Fock");
            let vx = grid.first_order_fock_for(mode, &geo, d, &mutants.xc)?;
            phases.stop(t);
            first.add(0, &vx)?;
            drop(vx);
            let t = phases.begin("CPKS fitted J/K construction");
            let df_k = cphf_dfk(prep, op, j_for_k(mutants.cphf_dfk_from_j_aux), mutants)?;
            phases.stop(t);
            let g = TwoElectronBuilder::new(ctx, prep, bounds)?;
            Ok((
                one_electron,
                overlap,
                two_electron,
                first,
                fitted.cphf_charge,
                df_k,
                g,
            ))
        })?;
    let df_j = cphf_dfj(ctx, prep, op, j_for_k(mutants.cphf_dfk_from_j_aux), mutants)?;
    // After the fitted J and K, which so find the memory they always had.
    let t = phases.begin("XC response kernel build");
    let kernel = rank_local(ctx, || {
        let n3 = 3 * mol.atoms.len();
        let budget =
            super::ks_response_budget(config, prep.nbasis(), (2, n3), df_k.as_ref(), &[nocc]);
        grid.response_mo(
            &geo,
            rks.density_r(),
            (rks.mos_r(), nocc),
            mutants.response_fxc,
            mutants.response_gradient,
            budget,
        )
    })?;
    phases.stop(t);
    let g = g
        .with_run_budget(config)
        .fitted(df_j, df_k, false)
        .with_xc_mo_response(&kernel, exx * mutants.response_exx)
        .with_density_path_k_if(mutants.cphf_density_path_k);
    let t = phases.begin("CPKS");
    let resp = cpks_response_with(&g, rks, nocc, first)?;
    phases.stop(t);
    g.report_phases("RKS CPKS G builds");
    super::report_cphf_iterations("RKS", &resp);
    Ok(parts_from_terms(
        [nuclear, one_electron, overlap, two_electron],
        resp,
    ))
}

/// The XC pieces of the analytic closed-shell Kohn-Sham Hessian, one at a
/// time, as `crate::hessian::blocks` exposes the Hartree-Fock ones: the
/// fixed-density XC skeleton and first-order XC matrix that
/// [`rks_moving_grid_hessian`] adds, on the MOVING (production) grid (points
/// riding their home atom, Becke weights differentiated), i.e. the second
/// derivatives of the surface `ks_gradient::xc_gradient_closed`
/// differentiates.
///
/// The `*_polarized` functions are the spin-polarized pieces at fixed
/// `(D^α, D^β)` that [`crate::hessian::uks::uks_moving_grid_hessian`] adds, the second
/// derivatives of the surface `ks_gradient::xc_gradient_open` differentiates.
///
/// Refused with the Hessian's own typed errors: meta-GGA, VV10, range-
/// separated and double hybrids, unequal short/long-range exchange and ghost
/// atoms. An ECP is accepted (V_ECP is not an XC term). A pruned grid is supported: every point still rides its
/// home atom (`atomic_quadrature_points` follows `cfg.prune`).
pub mod xc_blocks {
    use super::*;

    /// `Ok` when every function of this module supports `xc_name` on a grid
    /// built with `cfg` for `mol` in basis `bs`; otherwise the analytic KS
    /// Hessian's typed refusal (no SCF or grid is built).
    pub fn check(
        mol: &Molecule,
        bs: &BasisSet,
        xc_name: &str,
        // Every grid is supported (pruned or flat, with or without a weight
        // cutoff); the argument is kept so callers state the grid they mean.
        _cfg: &ferric_dft::grid::AtomicGridConfig,
    ) -> Result<(), FerricError> {
        let xc = xc_def_from_name(xc_name)
            .map_err(|e| FerricError::General(format!("XC Hessian pieces: libxc: {e:?}")))?;
        functional_refusal(xc_name, &xc)?;
        if mol.atoms.iter().any(|a| a.ghost) {
            return Err(unsupported("ghost atoms", "ghost-atom XC grid response"));
        }
        // An ECP is not refused: these pieces are the XC grid terms at a
        // fixed density, and neither the grid nor the AOs depend on V_ECP.
        let _ = bs;
        Ok(())
    }

    /// The production grid of `mol` for `xc_name` with `cfg`, after [`check`].
    fn moving_grid(
        mol: &Molecule,
        prep: &PreparedBasis,
        xc_name: &str,
        cfg: &ferric_dft::grid::AtomicGridConfig,
    ) -> Result<FixedGridKs, FerricError> {
        check(mol, prep.basis_set(), xc_name, cfg)?;
        FixedGridKs::new(mol, xc_name, cfg)
    }

    /// `∂²E_xc/∂x∂y` at fixed total density `d`, (3N, 3N), moving grid
    /// (the XC part of the skeleton of [`rks_moving_grid_hessian`]).
    pub fn hess_xc(
        mol: &Molecule,
        prep: &PreparedBasis,
        xc_name: &str,
        cfg: &ferric_dft::grid::AtomicGridConfig,
        d: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        let grid = moving_grid(mol, prep, xc_name, cfg)?;
        let geo = XcGeometry::new(mol, prep)?;
        grid.skeleton_hessian_moving(&geo, d, &XcMutants::default())
    }

    /// `∂V_xc/∂x` at fixed total density `d` for every coordinate
    /// `x = 3·atom + axis` (length 3N, each `nbf × nbf`), moving grid (the XC
    /// part of the first-order Fock matrix of [`rks_moving_grid_hessian`]).
    pub fn vxc_deriv(
        mol: &Molecule,
        prep: &PreparedBasis,
        xc_name: &str,
        cfg: &ferric_dft::grid::AtomicGridConfig,
        d: &Array2<f64>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let grid = moving_grid(mol, prep, xc_name, cfg)?;
        let geo = XcGeometry::new(mol, prep)?;
        grid.first_order_fock_moving(&geo, d, &XcMutants::default())
    }

    /// `∂²E_xc/∂x∂y` at fixed spin densities `(d_a, d_b)`, (3N, 3N), moving
    /// grid (the XC part of the skeleton of [`crate::hessian::uks::uks_moving_grid_hessian`]).
    /// At `d_a = d_b = D/2` it equals [`hess_xc`] at `D`.
    pub fn hess_xc_polarized(
        mol: &Molecule,
        prep: &PreparedBasis,
        xc_name: &str,
        cfg: &ferric_dft::grid::AtomicGridConfig,
        d: [&Array2<f64>; 2],
    ) -> Result<Array2<f64>, FerricError> {
        let grid = moving_grid(mol, prep, xc_name, cfg)?;
        let geo = XcGeometry::new(mol, prep)?;
        grid.polarized()?
            .skeleton_hessian_moving(&geo, d, &XcMutants::default())
    }

    /// `[∂V^α_xc/∂x, ∂V^β_xc/∂x]` at fixed spin densities `(d_a, d_b)`, each
    /// of length 3N with `nbf × nbf` entries, moving grid (the XC part of the
    /// first-order Fock matrices of [`crate::hessian::uks::uks_moving_grid_hessian`]). At
    /// `d_a = d_b = D/2` each spin's list equals [`vxc_deriv`] at `D`.
    pub fn vxc_deriv_polarized(
        mol: &Molecule,
        prep: &PreparedBasis,
        xc_name: &str,
        cfg: &ferric_dft::grid::AtomicGridConfig,
        d: [&Array2<f64>; 2],
    ) -> Result<[Vec<Array2<f64>>; 2], FerricError> {
        let grid = moving_grid(mol, prep, xc_name, cfg)?;
        let geo = XcGeometry::new(mol, prep)?;
        grid.polarized()?
            .first_order_fock_moving(&geo, d, &XcMutants::default())
    }
}
