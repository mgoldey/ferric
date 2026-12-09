//! Gamma-point meta-GGA nuclear forces and stress (closed shell, and the
//! open-shell UKS / ROKS SCAN / r2SCAN / TPSS; mgoldey/ferric#492), routed through
//! the 1x1x1 k-point machinery.
//!
//! # Route
//!
//! The Gamma XC derivatives ([`crate::grad`], [`crate::stress`]) have no tau
//! term; the k-point ones ([`crate::kxcgrad`], [`crate::kxcstress`]) do. The
//! Gamma point IS the 1x1x1 Gamma-centred mesh: the Gamma density, Fock and
//! MOs are the `k = 0` ones (complex copies of the real matrices), and the
//! Gamma meta-GGA energy equals the 1x1x1 one (TPSS to 4.9e-15 Ha,
//! `tests/pbc_krks.rs`). So the Gamma meta-GGA force and stress are
//! [`crate::kxcgrad::kpoint_rks_gradient`] / [`crate::kxcstress::kpoint_rks_stress`]
//! on 1x1x1, fed the Gamma result, with plain (not range-separated) dense-AFT
//! kernels built here, exactly as [`crate::gamma_rsh`] routes the
//! range-separated hybrids.
//!
//! The open-shell Gamma SCF ([`crate::dft::gamma_uks`],
//! [`crate::rohf::gamma_roks`]; pure SCAN / r2SCAN / TPSS, dense-AFT or RS-GDF J)
//! is routed the same way into [`crate::kuxcgrad::kpoint_uks_gradient`] /
//! [`crate::kuxcgrad::kpoint_roks_gradient`] and the stress twins
//! ([`gamma_uks_mgga_gradient`], [`gamma_uks_mgga_stress`],
//! [`gamma_roks_mgga_gradient`], [`gamma_roks_mgga_stress`] on the dense-AFT J,
//! their `_jk` twins on either J): the Gamma spin densities and spin Focks are
//! the `k = 0` ones. TPSS has the same anchors
//! as SCAN (FD of the Gamma energy, Gamma == an independent 1x1x1 SCF and
//! derivative: `tests/pbc_gamma_open_mgga_derivs.rs`); every other meta-GGA
//! (a raw component name) is refused by the k-point gates. The closed-shell
//! SCAN0 / TPSSh hybrids run on the dense-AFT J
//! (`tests/pbc_gamma_mgga_hybrid_derivs.rs`) and, since #731, on the RS-GDF J
//! (`tests/pbc_gamma_mgga_hybrid_rsgdf_derivs.rs`: the rebuilt `k = 0` fit is
//! the J AND the exchange `a * K` of the SCF, the Fock guard compares `h + J - (a/2) K +
//! V_xc`, FD of the Gamma RS-GDF energy, Gamma == 1x1x1, the K and tau mutants,
//! the budget charge, and a range-split J). They run open shell too (#731: the
//! `a * K` exchange per spin is the k-point derivative's own; FD of the Gamma
//! energy and Gamma == the independent 1x1x1 derivative,
//! `tests/pbc_gamma_open_hybrid_mgga_derivs.rs`, and on the RS-GDF J
//! `tests/pbc_gamma_open_mgga_rsgdf.rs`). The range-separated meta-GGA
//! LC-TMLYP routes through [`crate::gamma_rsh`], not here.
//!
//! # Plain ROHF / ROKS stress on the RS-GDF J
//!
//! The native Gamma ROHF / ROKS stress ([`crate::stress`]) is dense-AFT only. On
//! the RS-GDF J the stress of plain ROHF and of LDA / GGA / global-hybrid ROKS is
//! this module's [`gamma_rohf_stress_jk`] / [`gamma_roks_stress_jk`], the same
//! route as the meta-GGA ROKS stress (and as
//! [`crate::gamma_rsh::gamma_roks_rsh_stress`] for a range-separated hybrid):
//! the 1x1x1 k-point stress on the `k = 0` fit rebuilt from the SCF's own aux
//! basis and config, with the Fock guard, the split gate and the derivative
//! budget below. Anchors: `tests/pbc_gamma_ro_rsgdf_stress.rs`.
//!
//! # RS-GDF J
//!
//! The closed-shell and open-shell (UKS, ROKS) routes also run on an RS-GDF
//! Gamma SCF ([`GammaMggaJk::RsGdf`]; the open-shell `_jk` entries since #492,
//! anchored by `tests/pbc_gamma_open_mgga_rsgdf.rs`: central FD of the Gamma
//! RS-GDF energy, Gamma == the independent 1x1x1 RS-GDF derivative, the Fock
//! guard, the resident-fit budget charge; the SCAN0 / TPSSh hybrids have the
//! same anchors since #731, LC-TMLYP has no open-shell RS-GDF energy and stays
//! refused): the routed derivative builds the `k = 0`
//! [`crate::rsgdf::kpoint::KRsGdf`] fit with the SAME aux basis and
//! [`crate::rsgdf::kpoint::KRsGdfConfig`] the Gamma J was built with (the plain,
//! not attenuated, fit: a pure meta-GGA uses it for J alone, a global hybrid
//! meta-GGA SCAN0 / TPSSh also for its `a * K`), and
//! differentiates THAT as the J. The Fock guard compares the rebuilt
//! `h + J + V_xc` (this J) with the Gamma SCF's stored Fock, so a Gamma J
//! from another aux, omega or split is refused, not differentiated.
//!
//! The k-point Fock guard rebuilds `h + J + V_xc` (meta-GGA: with `V^tau`)
//! from the Gamma density and compares it with the Gamma SCF's stored Fock
//! (bar [`crate::kgrad::FOCK_CONSISTENCY_BAR`]), so a Gamma SCF on another
//! grid, functional or J source (RS-GDF) is refused, not silently
//! differentiated. Because the derivative is the k-point code, the anchors
//! (`tests/pbc_gamma_mgga_derivs.rs`) are FD of the GAMMA SCF energy (the
//! independent construction: real lattice-summed AOs, the Gamma J and XC)
//! and, for a plain GGA, equality with the native Gamma force and stress.
//!
//! # Cost
//!
//! The 1x1x1 dense kernels are complex, `2 nao^4 x 16` bytes (4x the real
//! Gamma tensor, which stays resident in a binding), capped by
//! [`GammaMggaDerivConfig::kdense`]`.max_bytes`. A pure meta-GGA needs only
//! the J kernel, but [`KDenseAftEri::build`] always builds both J and K
//! (there is no J-only mode), so half of it is unused here; adding one is a
//! change to `kdense_aft`, left out. Every routed J/K object (and the 1x1x1
//! hcore) stays resident through the derivative, so the force / stress
//! budget is `budget_bytes` minus those bytes
//! ([`crate::budget::derivative_budget`]); the caller deducts what ITS Gamma
//! J/K holds, as [`crate::gamma_rsh::derivative_budget`] does.

use crate::dft::{GammaRksConfig, GammaUksConfig};
use crate::hcore::PeriodicHcoreConfig;
use crate::kdense_aft::{KDenseAftConfig, KDenseAftEri};
use crate::kgrad::{KGradConfig, KGradJk, KRsGdfGradSource};
use crate::kstress::{KStressConfig, KStressJk};
use crate::kuxcgrad::{KUksGradConfig, KUksGradient};
use crate::kuxcstress::{KUksStress, KUksStressConfig};
use crate::kxcgrad::{KRksGradConfig, KRksGradient, KXcGrid, KXcMutation};
use crate::kxcstress::{KRksStress, KRksStressConfig, KXcStressMutation};
use crate::lattice::Cell;
use crate::rohf::GammaRoksConfig;
use crate::rsgdf::kpoint::{KRsGdf, KRsGdfConfig};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_scf::result::ScfResult;

/// Settings of the routed Gamma meta-GGA derivatives.
#[derive(Clone, Copy, Default)]
pub struct GammaMggaDerivConfig {
    /// The 1x1x1 dense-AFT kernels (precision, hard cap, budget). Its
    /// `precision` must be the Gamma J's (the default is the default of
    /// [`crate::dense_aft::DenseAftEri::build`]'s callers); `rsh` must be
    /// `None` (range-separated hybrids route through [`crate::gamma_rsh`]).
    pub kdense: KDenseAftConfig,
    /// Force settings (budget, nucleus exponent).
    pub grad: KGradConfig,
    /// Stress settings (budget, nucleus exponent).
    pub stress: KStressConfig,
    /// TEST ONLY: a deliberate XC force defect.
    #[doc(hidden)]
    pub xc_grad_mutation: Option<KXcMutation>,
    /// TEST ONLY: a deliberate XC stress defect.
    #[doc(hidden)]
    pub xc_stress_mutation: Option<KXcStressMutation>,
    /// TEST ONLY: a deliberate per-spin force defect of the open-shell routes
    /// (the k-point UKS / ROKS `spin_mutation`).
    #[doc(hidden)]
    pub spin_grad_mutation: Option<crate::kuxcgrad::KUSpinMutation>,
    /// TEST ONLY: a deliberate per-spin stress defect of the open-shell routes.
    #[doc(hidden)]
    pub spin_stress_mutation: Option<crate::kuxcstress::KUStressMutation>,
}

impl GammaMggaDerivConfig {
    /// The config of a binding (Python, CLI): the 1x1x1 kernels at the
    /// default precision (the bindings' Gamma J precision), capped by the
    /// binding's dense-AFT cap `max_eri_bytes`; every derivative piece on the
    /// binding's memory budget.
    pub fn for_binding(max_eri_bytes: usize, budget_bytes: Option<usize>) -> Self {
        Self {
            kdense: KDenseAftConfig {
                max_bytes: max_eri_bytes,
                budget_bytes,
                ..Default::default()
            },
            grad: KGradConfig {
                budget_bytes,
                ..Default::default()
            },
            stress: KStressConfig {
                budget_bytes,
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

/// The J source of a routed Gamma meta-GGA derivative (closed shell, UKS or
/// ROKS): the one the Gamma SCF's own J was built on.
#[derive(Clone, Copy)]
pub enum GammaMggaJk<'a> {
    /// The dense-AFT J (the 1x1x1 [`KDenseAftEri`] kernels, built here).
    Dense,
    /// The RS-GDF J: `aux` and `cfg` are the aux basis and the config
    /// (`cfg.gdf` the [`crate::rsgdf::RsGdfConfig`]: omega, `range_split`,
    /// `sr_column_rotation`, budget) the Gamma [`crate::RsGdf`] was built
    /// with. The `k = 0` fit is rebuilt from them and differentiated; a
    /// config that is not the SCF's fails the Fock guard.
    RsGdf {
        /// The Gamma J's aux basis (re-prepared on the cell's atoms).
        aux: &'a PreparedBasis,
        /// The Gamma J's RS-GDF config.
        cfg: KRsGdfConfig,
    },
}

/// Closed-shell Gamma RKS nuclear gradient of a meta-GGA (SCAN, r2SCAN,
/// TPSS; any functional [`crate::kxcgrad::kpoint_rks_gradient`] accepts
/// except a range-separated hybrid), `scf` from [`crate::dft::gamma_rks`] on
/// the dense-AFT Gamma J, routed through the 1x1x1 k-point force (module doc).
///
/// * `hcore_cfg` — the hcore config of the energy (the 1x1x1 hcore is
///   rebuilt from it).
/// * `dft` — the SAME config the SCF ran with: functional, `grid` (the
///   atom-centred grid is rebuilt from it; a run on a caller-supplied grid is
///   not covered and is refused by the Fock guard), `xc.ao_threshold`,
///   `exxdiv`.
///
/// `grad` is `natoms x 3`, dE/dR in Hartree/Bohr per cell. Refuses an
/// open-shell result, a range-separated functional or kernel, and (Fock
/// guard) an SCF whose Fock the rebuilt one does not reproduce.
pub fn gamma_rks_mgga_gradient(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRksConfig,
    cfg: &GammaMggaDerivConfig,
) -> Result<KRksGradient, FerricError> {
    gamma_rks_mgga_gradient_jk(cell, prep, hcore_cfg, scf, dft, GammaMggaJk::Dense, cfg)
}

/// [`gamma_rks_mgga_gradient`] on the J of `jk` ([`GammaMggaJk`]: the
/// dense-AFT kernels or the RS-GDF fit the Gamma SCF's J was built on).
pub fn gamma_rks_mgga_gradient_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KRksGradient, FerricError> {
    let who = "gamma_rks_mgga_gradient";
    let req = RouteReq {
        who,
        jk,
        kdense: &cfg.kdense,
    };
    let r = route(req, cell, prep, hcore_cfg, scf, dft)?;
    let kcfg = KRksGradConfig {
        grad: r.grad_cfg(cfg.grad),
        grid: KXcGrid::Atom(dft.grid.clone()),
        ao_threshold: dft.xc.ao_threshold,
        exxdiv: Some(dft.exxdiv),
        mutation: cfg.xc_grad_mutation,
        ..Default::default()
    };
    crate::kxcgrad::kpoint_rks_gradient(
        cell,
        prep,
        &r.mesh,
        hcore_cfg,
        &r.hk,
        r.jk.grad_jk(),
        &r.kscf,
        &dft.functional,
        &kcfg,
    )
}

/// Closed-shell Gamma RKS STRESS of a meta-GGA, routed through the 1x1x1
/// k-point stress exactly as [`gamma_rks_mgga_gradient`] routes the force:
/// same arguments, same refusals. `sigma` is `(1/Ω) dE/dε` (Hartree/Bohr³),
/// unsymmetrised (the atom-centred grid is not rotation invariant).
pub fn gamma_rks_mgga_stress(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRksConfig,
    cfg: &GammaMggaDerivConfig,
) -> Result<KRksStress, FerricError> {
    gamma_rks_mgga_stress_jk(cell, prep, hcore_cfg, scf, dft, GammaMggaJk::Dense, cfg)
}

/// [`gamma_rks_mgga_stress`] on the J of `jk` ([`GammaMggaJk`]).
pub fn gamma_rks_mgga_stress_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KRksStress, FerricError> {
    let who = "gamma_rks_mgga_stress";
    let req = RouteReq {
        who,
        jk,
        kdense: &cfg.kdense,
    };
    let r = route(req, cell, prep, hcore_cfg, scf, dft)?;
    let kcfg = KRksStressConfig {
        stress: r.stress_cfg(cfg.stress),
        grid: KXcGrid::Atom(dft.grid.clone()),
        ao_threshold: dft.xc.ao_threshold,
        exxdiv: Some(dft.exxdiv),
        mutation: cfg.xc_stress_mutation,
        ..Default::default()
    };
    crate::kxcstress::kpoint_rks_stress(
        cell,
        prep,
        &r.mesh,
        hcore_cfg,
        &r.hk,
        r.jk.stress_jk(),
        &r.kscf,
        &dft.functional,
        &kcfg,
    )
}

/// Open-shell Gamma UKS nuclear gradient of the pure SCAN / r2SCAN / TPSS (`scf`
/// from [`crate::dft::gamma_uks`] on the dense-AFT J; RS-GDF is
/// [`gamma_uks_mgga_gradient_jk`]), routed through the
/// 1x1x1 k-point UKS force ([`crate::kuxcgrad::kpoint_uks_gradient`]) as
/// [`gamma_rks_mgga_gradient`] routes the closed shell: the Gamma spin
/// densities and spin Focks are the `k = 0` ones, with plain dense-AFT
/// kernels built here at the Gamma J's precision.
///
/// Arguments as [`gamma_rks_mgga_gradient`] with `dft` the
/// [`GammaUksConfig`] of the SCF (functional, `grid` rebuilt as an
/// atom-centred grid, `xc.ao_threshold`, `exxdiv`). Both spin Focks pass the
/// routed Fock guard and the UKS stationarity gate. Refuses a restricted or
/// restricted-open-shell result, a range-separated functional or kernel (see
/// [`crate::gamma_rsh::gamma_uks_rsh_gradient`]) and any meta-GGA but SCAN /
/// r2SCAN / TPSS (the k-point open-shell gate).
pub fn gamma_uks_mgga_gradient(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaUksConfig,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksGradient, FerricError> {
    gamma_uks_mgga_gradient_jk(cell, prep, hcore_cfg, scf, dft, GammaMggaJk::Dense, cfg)
}

/// [`gamma_uks_mgga_gradient`] on the J of `jk` ([`GammaMggaJk`]: the dense-AFT
/// kernels or the RS-GDF fit the Gamma UKS SCF's J was built on). On RS-GDF the
/// rebuilt `k = 0` fit is differentiated as the J and the routed Fock guard
/// refuses an SCF whose J is not that fit (module doc "RS-GDF J").
pub fn gamma_uks_mgga_gradient_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaUksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksGradient, FerricError> {
    let who = "gamma_uks_mgga_gradient";
    let req = RouteReq {
        who,
        jk,
        kdense: &cfg.kdense,
    };
    let r = open_route(req, cell, prep, hcore_cfg, scf, dft)?;
    crate::kuxcgrad::kpoint_uks_gradient(
        cell,
        prep,
        &r.mesh,
        hcore_cfg,
        &r.hk,
        r.jk.grad_jk(),
        &r.kscf,
        &dft.functional,
        &open_grad_cfg(
            r.resident(),
            dft.grid.clone(),
            dft.xc.ao_threshold,
            dft.exxdiv,
            cfg,
        ),
    )
}

/// Open-shell Gamma UKS STRESS of the pure SCAN / r2SCAN / TPSS, routed through the
/// 1x1x1 k-point UKS stress ([`crate::kuxcstress::kpoint_uks_stress`]) as
/// [`gamma_uks_mgga_gradient`] routes the force: same arguments, same
/// refusals. `sigma` is unsymmetrised.
pub fn gamma_uks_mgga_stress(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaUksConfig,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksStress, FerricError> {
    gamma_uks_mgga_stress_jk(cell, prep, hcore_cfg, scf, dft, GammaMggaJk::Dense, cfg)
}

/// [`gamma_uks_mgga_stress`] on the J of `jk` ([`GammaMggaJk`]), as
/// [`gamma_uks_mgga_gradient_jk`].
pub fn gamma_uks_mgga_stress_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaUksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksStress, FerricError> {
    let who = "gamma_uks_mgga_stress";
    let req = RouteReq {
        who,
        jk,
        kdense: &cfg.kdense,
    };
    let r = open_route(req, cell, prep, hcore_cfg, scf, dft)?;
    crate::kuxcstress::kpoint_uks_stress(
        cell,
        prep,
        &r.mesh,
        hcore_cfg,
        &r.hk,
        r.jk.stress_jk(),
        &r.kscf,
        &dft.functional,
        &open_stress_cfg(
            r.resident(),
            dft.grid.clone(),
            dft.xc.ao_threshold,
            dft.exxdiv,
            cfg,
        ),
    )
}

/// Restricted-open-shell Gamma ROKS nuclear gradient of the pure SCAN /
/// r2SCAN / TPSS (`scf` from [`crate::rohf::gamma_roks`] on the dense-AFT J, DIIS
/// solver; RS-GDF is [`gamma_roks_mgga_gradient_jk`]), routed through the 1x1x1 k-point ROKS force
/// ([`crate::kuxcgrad::kpoint_roks_gradient`]) as
/// [`gamma_uks_mgga_gradient`] routes UKS: the Gamma ROHF spin densities and
/// the one MO set are the `k = 0` ones, `W = W_RO`, and the ROHF
/// orbital-gradient gate applies. The routed Fock guard compares the rebuilt
/// spin Focks with `ScfResult::rohf_spin_focks` (a hand-built result without
/// them falls back to the Roothaan `F_eff`, see
/// [`crate::gamma_rsh::gamma_roks_rsh_gradient`]). Refuses a restricted or
/// unrestricted result.
pub fn gamma_roks_mgga_gradient(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRoksConfig,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksGradient, FerricError> {
    gamma_roks_mgga_gradient_jk(cell, prep, hcore_cfg, scf, dft, GammaMggaJk::Dense, cfg)
}

/// [`gamma_roks_mgga_gradient`] on the J of `jk` ([`GammaMggaJk`]), as
/// [`gamma_uks_mgga_gradient_jk`].
pub fn gamma_roks_mgga_gradient_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRoksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksGradient, FerricError> {
    let who = "gamma_roks_mgga_gradient";
    let o = crate::gamma_rsh::RoOnePoint::new(who, cell, prep, hcore_cfg, scf)?;
    refuse_rsh(who, &dft.functional, &cfg.kdense)?;
    let jk = route_jk(jk, &ro_build(cell, prep, &o, dft, cfg))?;
    let parts = crate::kuxcgrad::RoParts {
        cell,
        prep,
        mesh: &o.mesh,
        hcore_cfg,
        hk: &o.hk,
    };
    let resident = jk.resident_bytes() + o.hk.resident_bytes();
    parts.roks_gradient(
        who,
        jk.grad_jk(),
        &o.grad_input(),
        &dft.functional,
        &open_grad_cfg(
            resident,
            dft.grid.clone(),
            dft.xc.ao_threshold,
            dft.exxdiv,
            cfg,
        ),
    )
}

/// Restricted-open-shell Gamma ROKS STRESS of the pure SCAN / r2SCAN / TPSS, routed
/// through the 1x1x1 k-point ROKS stress
/// ([`crate::kuxcstress::kpoint_roks_stress`]) as [`gamma_roks_mgga_gradient`]
/// routes the force. Needs the SCF's spin Focks (`rohf_spin_focks`, which
/// [`crate::rohf::gamma_roks`] always stores). `sigma` is unsymmetrised.
pub fn gamma_roks_mgga_stress(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRoksConfig,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksStress, FerricError> {
    gamma_roks_mgga_stress_jk(cell, prep, hcore_cfg, scf, dft, GammaMggaJk::Dense, cfg)
}

/// [`gamma_roks_mgga_stress`] on the J of `jk` ([`GammaMggaJk`]), as
/// [`gamma_uks_mgga_gradient_jk`].
pub fn gamma_roks_mgga_stress_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRoksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksStress, FerricError> {
    let io = RoStressIo {
        cell,
        prep,
        hcore_cfg,
        scf,
    };
    roks_stress_routed("gamma_roks_mgga_stress", &io, dft, jk, cfg)
}

/// The Gamma ROKS / ROHF result a routed stress differentiates: the cell,
/// basis, hcore config and the converged SCF.
#[derive(Clone, Copy)]
struct RoStressIo<'a> {
    cell: &'a Cell,
    prep: &'a PreparedBasis,
    hcore_cfg: &'a PeriodicHcoreConfig,
    scf: &'a ScfResult,
}

/// The routed Gamma ROKS stress shared by [`gamma_roks_mgga_stress_jk`] (any
/// meta-GGA) and [`gamma_roks_stress_jk`] (LDA, GGA, global hybrid): the 1x1x1
/// k-point ROKS stress on the J of `jk`, `who` the entry's name in a refusal.
/// Range-separated hybrids are refused here ([`refuse_rsh`]).
fn roks_stress_routed(
    who: &str,
    io: &RoStressIo<'_>,
    dft: &GammaRoksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksStress, FerricError> {
    let RoStressIo {
        cell,
        prep,
        hcore_cfg,
        scf,
    } = *io;
    let o = crate::gamma_rsh::RoOnePoint::new(who, cell, prep, hcore_cfg, scf)?;
    refuse_rsh(who, &dft.functional, &cfg.kdense)?;
    let jk = route_jk(jk, &ro_build(cell, prep, &o, dft, cfg))?;
    let parts = crate::kuxcstress::RoStressParts {
        cell,
        prep,
        mesh: &o.mesh,
        hcore_cfg,
        hk: &o.hk,
    };
    let resident = jk.resident_bytes() + o.hk.resident_bytes();
    parts.roks_stress(
        who,
        jk.stress_jk(),
        &o.stress_input(who)?,
        &dft.functional,
        &open_stress_cfg(
            resident,
            dft.grid.clone(),
            dft.xc.ao_threshold,
            dft.exxdiv,
            cfg,
        ),
    )
}

/// Restricted-open-shell Gamma ROKS STRESS of an LDA, GGA or global-hybrid
/// functional (the same code as [`gamma_roks_mgga_stress_jk`], which names the
/// meta-GGA use) on the J of `jk` ([`GammaMggaJk`]), `scf` from
/// [`crate::rohf::gamma_roks`]: the 1x1x1 k-point ROKS stress
/// ([`crate::kuxcstress::kpoint_roks_stress`]) on the SCF's own J, exactly as
/// [`gamma_roks_mgga_stress_jk`] routes a meta-GGA (same `Fock` guard, same
/// split gate, same budget charge: the routed fit and the 1x1x1 hcore are
/// subtracted from `cfg.stress.budget_bytes`). It exists for the RS-GDF J, where
/// the native Gamma ROKS stress ([`crate::stress::gamma_roks_stress`]) has no
/// entry; on the dense-AFT J the native entry is the reference. A
/// range-separated hybrid is refused (route it through
/// [`crate::gamma_rsh::gamma_roks_rsh_stress`]).
pub fn gamma_roks_stress_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRoksConfig,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksStress, FerricError> {
    let io = RoStressIo {
        cell,
        prep,
        hcore_cfg,
        scf,
    };
    roks_stress_routed("gamma_roks_stress", &io, dft, jk, cfg)
}

/// Restricted-open-shell Gamma ROHF STRESS on the J of `jk`, `scf` from
/// [`crate::rohf::gamma_rohf`] with `exxdiv` its `GammaRohfConfig::exxdiv`: the
/// 1x1x1 k-point ROHF stress ([`crate::kuxcstress::kpoint_rohf_stress`]) on the
/// SCF's own J, as [`gamma_roks_stress_jk`] routes ROKS (a zero XC, `a = 1`).
/// The split gate is the ROHF row of [`crate::rsgdf::split_gate`].
pub fn gamma_rohf_stress_jk(
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    exxdiv: crate::dense_aft::ExxDiv,
    jk: GammaMggaJk<'_>,
    cfg: &GammaMggaDerivConfig,
) -> Result<KUksStress, FerricError> {
    let who = "gamma_rohf_stress";
    let o = crate::gamma_rsh::RoOnePoint::new(who, cell, prep, hcore_cfg, scf)?;
    let jk = route_jk(
        jk,
        &JkBuild {
            cell,
            prep,
            mesh: &o.mesh,
            hk: &o.hk,
            exxdiv,
            kdense: &cfg.kdense,
            split_route: crate::rsgdf::split_gate::SplitDerivRoute::Rohf,
            functional: "HF",
        },
    )?;
    let parts = crate::kuxcstress::RoStressParts {
        cell,
        prep,
        mesh: &o.mesh,
        hcore_cfg,
        hk: &o.hk,
    };
    let resident = jk.resident_bytes() + o.hk.resident_bytes();
    parts.rohf_stress(
        who,
        jk.stress_jk(),
        &o.stress_input(who)?,
        exxdiv,
        &open_stress_cfg(
            resident,
            crate::dft::PeriodicGridConfig::default(),
            crate::dft::PeriodicXcConfig::default().ao_threshold,
            exxdiv,
            cfg,
        ),
    )
}

/// The 1x1x1 J/K a routed derivative differentiates, kept resident.
enum RouteJk {
    Dense(KDenseAftEri),
    RsGdf(Box<RsGdfJk>),
}

/// The rebuilt `k = 0` RS-GDF fit with the config and aux it was built from.
struct RsGdfJk {
    gdf: KRsGdf,
    cfg: KRsGdfConfig,
    aux: PreparedBasis,
}

impl RouteJk {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Dense(e) => e.resident_bytes(),
            Self::RsGdf(r) => r.gdf.resident_bytes(),
        }
    }

    fn grad_jk(&self) -> KGradJk<'_> {
        match self {
            Self::Dense(e) => KGradJk::Dense(e),
            Self::RsGdf(r) => KGradJk::RsGdf(KRsGdfGradSource {
                gdf: &r.gdf,
                cfg: &r.cfg,
                aux: &r.aux,
            }),
        }
    }

    fn stress_jk(&self) -> KStressJk<'_> {
        match self.grad_jk() {
            KGradJk::Dense(e) => KStressJk::Dense(e),
            KGradJk::RsGdf(s) => KStressJk::RsGdf(s),
        }
    }
}

/// The routed J/K and 1x1x1 hcore stay resident through the derivative:
/// charge them against the force / stress budget (`explicit` = the caller's,
/// already net of ITS Gamma J/K; `None` = the unified budget).
fn net_budget(explicit: Option<usize>, resident: usize) -> Option<usize> {
    Some(crate::budget::derivative_budget(explicit, resident))
}

/// The 1x1x1 inputs of the routed closed-shell derivative.
struct Route {
    jk: RouteJk,
    mesh: crate::kpts::KPointMesh,
    hk: crate::hcore::kpoint::PeriodicHcoreK,
    kscf: crate::kscf::KScfResult,
}

impl Route {
    fn resident(&self) -> usize {
        self.jk.resident_bytes() + self.hk.resident_bytes()
    }

    fn grad_cfg(&self, g: KGradConfig) -> KGradConfig {
        KGradConfig {
            budget_bytes: net_budget(g.budget_bytes, self.resident()),
            ..g
        }
    }

    fn stress_cfg(&self, s: KStressConfig) -> KStressConfig {
        KStressConfig {
            budget_bytes: net_budget(s.budget_bytes, self.resident()),
            ..s
        }
    }
}

/// The 1x1x1 inputs of the routed UKS derivative (either J).
struct OpenRoute {
    jk: RouteJk,
    mesh: crate::kpts::KPointMesh,
    hk: crate::hcore::kpoint::PeriodicHcoreK,
    kscf: crate::kuscf::KUScfResult,
}

impl OpenRoute {
    fn resident(&self) -> usize {
        self.jk.resident_bytes() + self.hk.resident_bytes()
    }
}

fn open_grad_cfg(
    resident: usize,
    grid: crate::dft::PeriodicGridConfig,
    ao_threshold: f64,
    exxdiv: crate::dense_aft::ExxDiv,
    cfg: &GammaMggaDerivConfig,
) -> KUksGradConfig {
    KUksGradConfig {
        base: KRksGradConfig {
            grad: KGradConfig {
                budget_bytes: net_budget(cfg.grad.budget_bytes, resident),
                ..cfg.grad
            },
            grid: KXcGrid::Atom(grid),
            ao_threshold,
            exxdiv: Some(exxdiv),
            mutation: cfg.xc_grad_mutation,
            ..Default::default()
        },
        spin_mutation: cfg.spin_grad_mutation,
    }
}

fn open_stress_cfg(
    resident: usize,
    grid: crate::dft::PeriodicGridConfig,
    ao_threshold: f64,
    exxdiv: crate::dense_aft::ExxDiv,
    cfg: &GammaMggaDerivConfig,
) -> KUksStressConfig {
    KUksStressConfig {
        base: KRksStressConfig {
            stress: KStressConfig {
                budget_bytes: net_budget(cfg.stress.budget_bytes, resident),
                ..cfg.stress
            },
            grid: KXcGrid::Atom(grid),
            ao_threshold,
            exxdiv: Some(exxdiv),
            mutation: cfg.xc_stress_mutation,
            ..Default::default()
        },
        spin_mutation: cfg.spin_stress_mutation,
    }
}

/// The [`JkBuild`] of a routed ROKS derivative (`o` = its 1x1x1 inputs).
fn ro_build<'a>(
    cell: &'a Cell,
    prep: &'a PreparedBasis,
    o: &'a crate::gamma_rsh::RoOnePoint,
    dft: &'a GammaRoksConfig,
    cfg: &'a GammaMggaDerivConfig,
) -> JkBuild<'a> {
    JkBuild {
        cell,
        prep,
        mesh: &o.mesh,
        hk: &o.hk,
        exxdiv: dft.exxdiv,
        kdense: &cfg.kdense,
        split_route: crate::rsgdf::split_gate::SplitDerivRoute::Roks,
        functional: &dft.functional,
    }
}

/// What [`route_jk`] builds the routed 1x1x1 J/K from.
struct JkBuild<'a> {
    cell: &'a Cell,
    prep: &'a PreparedBasis,
    mesh: &'a crate::kpts::KPointMesh,
    hk: &'a crate::hcore::kpoint::PeriodicHcoreK,
    exxdiv: crate::dense_aft::ExxDiv,
    kdense: &'a KDenseAftConfig,
    /// The Gamma route (RKS / UKS / ROKS) the split gate names in a refusal.
    split_route: crate::rsgdf::split_gate::SplitDerivRoute,
    functional: &'a str,
}

/// The 1x1x1 J/K a routed derivative differentiates: the plain (not
/// range-separated) dense-AFT kernels, or the `k = 0` RS-GDF fit of the Gamma
/// SCF's own aux and config (module doc "RS-GDF J"). Shared by the closed- and
/// open-shell routes.
fn route_jk(jk: GammaMggaJk<'_>, b: &JkBuild<'_>) -> Result<RouteJk, FerricError> {
    let JkBuild {
        cell,
        prep,
        mesh,
        hk,
        exxdiv,
        kdense,
        split_route,
        functional,
    } = *b;
    Ok(match jk {
        GammaMggaJk::Dense => RouteJk::Dense(KDenseAftEri::build(
            cell, prep, mesh, &hk.s, exxdiv, kdense,
        )?),
        GammaMggaJk::RsGdf { aux, cfg } => {
            // A split HYBRID meta-GGA derivative has no anchor: the same gate the
            // bindings run, so a direct library caller cannot reach it.
            crate::rsgdf::split_gate::check_library_split(
                split_route,
                functional,
                cfg.gdf.range_split,
                true,
            )?;
            // The SCF's own fit (module doc "RS-GDF J"): the plain `k = 0` fit
            // on the Gamma J's aux and config. The aux is re-prepared on the
            // cell's atoms, as the range-separated route does.
            let aux = PreparedBasis::new(cell.mol(), aux.basis_set())?;
            // The 1x1x1 hcore is already resident while the fit is built:
            // charge it to the fit's ledger. Only the build sees the netted
            // budget; the kept `cfg` is the SCF's, which the Fock guard and
            // the derivative read.
            let uncharged =
                cfg.mutation == Some(crate::rsgdf::kpoint::KRsGdfMutation::RoutedHcoreUncharged);
            // The hook is read here and not carried on: the derivative refuses
            // a fit mutation it does not know.
            let cfg = KRsGdfConfig {
                mutation: cfg.mutation.filter(|_| !uncharged),
                ..cfg
            };
            let hcore_charge = if uncharged {
                0 // TEST ONLY defect: the hcore left uncharged.
            } else {
                hk.resident_bytes()
            };
            let mut fit_cfg = cfg;
            fit_cfg.gdf.budget_bytes = Some(crate::budget::derivative_budget(
                cfg.gdf.budget_bytes,
                hcore_charge,
            ));
            let gdf = KRsGdf::build(cell, prep, &aux, mesh, &hk.s, &fit_cfg)?.with_exxdiv(exxdiv);
            RouteJk::RsGdf(Box::new(RsGdfJk { gdf, cfg, aux }))
        }
    })
}

fn refuse_rsh(who: &str, functional: &str, kdense: &KDenseAftConfig) -> Result<(), FerricError> {
    if kdense.rsh.is_some() || crate::rsh::is_range_separated(functional) {
        return Err(FerricError::General(format!(
            "{who}: {functional:?} / range-separated kernels: route range-separated hybrids \
             through gamma_rsh::gamma_{{rks,uks,roks}}_rsh_gradient / _stress"
        )));
    }
    Ok(())
}

fn open_route(
    req: RouteReq<'_>,
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaUksConfig,
) -> Result<OpenRoute, FerricError> {
    let RouteReq { who, jk, kdense } = req;
    refuse_rsh(who, &dft.functional, kdense)?;
    let (mesh, hk, kscf) = crate::gamma_rsh::uks_one_point_inputs(who, cell, prep, hcore_cfg, scf)?;
    let jk = route_jk(
        jk,
        &JkBuild {
            cell,
            prep,
            mesh: &mesh,
            hk: &hk,
            exxdiv: dft.exxdiv,
            kdense,
            split_route: crate::rsgdf::split_gate::SplitDerivRoute::Uks,
            functional: &dft.functional,
        },
    )?;
    Ok(OpenRoute { jk, mesh, hk, kscf })
}

/// What the closed-shell route is asked for: the entry's name (for refusals),
/// the J source and the dense-kernel settings.
struct RouteReq<'a> {
    who: &'a str,
    jk: GammaMggaJk<'a>,
    kdense: &'a KDenseAftConfig,
}

fn route(
    req: RouteReq<'_>,
    cell: &Cell,
    prep: &PreparedBasis,
    hcore_cfg: &PeriodicHcoreConfig,
    scf: &ScfResult,
    dft: &GammaRksConfig,
) -> Result<Route, FerricError> {
    let RouteReq { who, jk, kdense } = req;
    refuse_rsh(who, &dft.functional, kdense)?;
    let (mesh, hk, kscf) = crate::gamma_rsh::one_point_inputs(
        who,
        "an unrestricted result takes gamma_uks_mgga_gradient / gamma_uks_mgga_stress, a \
         restricted-open-shell one gamma_roks_mgga_gradient / gamma_roks_mgga_stress",
        cell,
        prep,
        hcore_cfg,
        scf,
    )?;
    let jk = route_jk(
        jk,
        &JkBuild {
            cell,
            prep,
            mesh: &mesh,
            hk: &hk,
            exxdiv: dft.exxdiv,
            kdense,
            split_route: crate::rsgdf::split_gate::SplitDerivRoute::Rks,
            functional: &dft.functional,
        },
    )?;
    Ok(Route { jk, mesh, hk, kscf })
}

/// The refusal of the NATIVE Gamma force / stress entries ([`crate::grad`],
/// [`crate::stress`]) for a meta-GGA, pointing at this module for closed
/// shell (the native XC derivatives have no tau term) and at the routed
/// open-shell entries ([`gamma_uks_mgga_gradient`] / [`gamma_roks_mgga_gradient`]).
pub(crate) fn refuse_native_mgga(who: &str, functional: &str) -> Result<(), FerricError> {
    if crate::dft::is_meta_gga_name(functional) {
        return Err(FerricError::General(format!(
            "{who}: {functional} is a meta-GGA; the Gamma XC derivatives here have no tau \
             term: closed shell, use gamma_mgga::gamma_rks_mgga_gradient / \
             gamma_rks_mgga_stress; open shell (UKS / ROKS SCAN / r2SCAN / TPSS), \
             gamma_mgga::gamma_{{uks,roks}}_mgga_gradient / _stress and their _jk twins \
             (the 1x1x1 k-point route, dense-AFT or RS-GDF J)"
        )));
    }
    Ok(())
}
