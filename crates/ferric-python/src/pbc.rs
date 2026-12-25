//! Python bindings for the periodic (`ferric-pbc`) drivers beyond
//! `run_rhf_gamma`: Gamma-point UHF / RKS / UKS / ROHF / ROKS, Gamma-point
//! MP2 / dRPA (SCF + correlation in one call), and k-point RHF / UHF / MP2 /
//! dRPA.
//!
//! Conventions (shared with `run_rhf_gamma`, whose helpers this module
//! reuses): `Molecule` coordinates and `lattice` rows in Ångström, every
//! `omega` in Å⁻¹ (the hcore `omega` and the RS-GDF `gdf_omega`, which
//! `jk="dense"` refuses), energies in Hartree per cell. Strict parsing: an unknown
//! string knob, or a knob the chosen path would ignore, is a `ValueError`.
//! A refusal from the Rust side (`FerricError::General`, which is how every
//! `ferric-pbc` config/shape/budget check reports) is a `ValueError` carrying
//! its message; numerical failures (LAPACK, libint, SCF non-convergence) are
//! `RuntimeError`s. Charged cells are refused for every driver: no
//! `ferric-pbc` path implements the electronic neutralising background.
//! ECP bases are supported by every driver: the ECP is applied to the cell's
//! molecule (`Molecule::apply_ecp`, as the molecular bindings do) before the
//! `Cell` is built, and every path's one-electron Hamiltonian comes from
//! `periodic_hcore` / `periodic_hcore_kpts`, which add the lattice-summed
//! V_ECP (`ferric_pbc::ecp`) behind the `check_ecp_applied` guard. Electron
//! counts (and `frozen_core`) are VALENCE counts under an ECP.

use super::*;
use crate::frozen_core::FrozenCoreArg;
use ferric_core::FerricError;
use ferric_pbc::dense_aft::{DEFAULT_DENSE_AFT_MAX_BYTES, DEFAULT_DENSE_AFT_PRECISION};
use ferric_pbc::drpa::DEFAULT_GAMMA_DRPA_QUAD_POINTS;
use ferric_pbc::kcorr::DEFAULT_KDRPA_QUAD_POINTS;
use ferric_pbc::kroks::KRoScfResult;
use ferric_pbc::kstress::{kpoint_rhf_stress, kpoint_uhf_stress, KStressConfig};
use ferric_pbc::kxcgrad::{kpoint_rks_gradient, KRksGradConfig, KXcGrid};
use ferric_pbc::kxcstress::{kpoint_rks_stress, KRksStressConfig};
use ferric_pbc::rsgdf::auto_omega::auto_rsgdf_omega;
use ferric_pbc::rsgdf::split_gate::{check_range_split_deriv, SplitDerivRequest, SplitDerivRoute};
use ferric_pbc::rsgdf::{DEFAULT_RANGE_SPLIT_LAMBDA, DEFAULT_RSGDF_OMEGA};
use ferric_pbc::SrColumnRotation;
use ferric_pbc::{
    gamma_drpa, gamma_mp2, gamma_rohf, gamma_uhf, kpoint_drpa, kpoint_mp2, periodic_hcore,
    periodic_hcore_kpts, solve_krhf_injected, Cell, DenseAftEri, EwaldStart, ExxDiv,
    GammaDrpaConfig, GammaDrpaIntegrals, GammaMp2Config, GammaMp2Integrals, GammaRksConfig,
    GammaRohfConfig, GammaRoksConfig, GammaUhfConfig, GammaUhfIntegrals, GammaUksConfig,
    GammaUksGridInfo, KCorrIntegrals, KDenseAftConfig, KDenseAftEri, KDenseAftPairs, KDrpaConfig,
    KDrpaEnergy, KJkKind, KMp2Config, KPointInjection, KPointMesh, KRhfConfig, KRsGdf,
    KRsGdfConfig, KScfConfig, KScfResult, KUhfConfig, LindepReport, MeshCentring, Mp2Denominators,
    PbcTimings, PeriodicGridConfig, PeriodicHcore, PeriodicHcoreConfig, RangeSplit, RsGdf,
    RsGdfConfig, SpinGapReport, StageClock,
};
use ferric_pbc::{
    gamma_rhf_gradient_rsgdf, gamma_rhf_gradient_with, gamma_rhf_stress, gamma_rhf_stress_rsgdf,
    gamma_rks_gradient_rsgdf, gamma_rks_gradient_with, gamma_rks_stress, gamma_rks_stress_rsgdf,
    gamma_rohf_gradient_rsgdf, gamma_rohf_gradient_with, gamma_rohf_stress,
    gamma_roks_gradient_rsgdf, gamma_roks_gradient_with, gamma_roks_stress,
    gamma_uhf_gradient_rsgdf, gamma_uhf_gradient_with, gamma_uhf_stress, gamma_uhf_stress_rsgdf,
    gamma_uks_gradient_rsgdf, gamma_uks_gradient_with, gamma_uks_stress, gamma_uks_stress_rsgdf,
    GammaGradConfig, GammaStressConfig, RsGdfGradSource,
};
use ferric_pbc::{
    kpoint_rhf_gradient, kpoint_uhf_gradient, solve_krhf_keep, solve_kuhf_keep, KGradConfig,
    KRetained, KUScfResult,
};
use ferric_pbc::{
    kpoint_rohf_gradient, kpoint_rohf_stress, kpoint_roks_gradient, kpoint_roks_stress,
    kpoint_uks_gradient, kpoint_uks_stress, solve_krohf_keep, solve_kroks_keep, solve_kuks_keep,
    KUksGradConfig, KUksStressConfig,
};

// ─────────────────────────────────────────────────────────────── helpers ──

fn val_err(m: String) -> PyErr {
    crate::errors::input_err(m)
}

/// Map a `ferric-pbc` error: refusals (`General`) are `ValueError`s with the
/// Rust message, anything numerical is a `RuntimeError`.
fn pbc_err(fname: &'static str) -> impl Fn(FerricError) -> PyErr {
    move |e| match refusal_text(e) {
        Ok(m) => crate::errors::input_err(format!("{fname}: {m}")),
        Err(other) => crate::errors::from_core_msg(&other, format!("{fname}: {other}")),
    }
}

/// The message of a refusal, or the error back when it is not one.
fn refusal_text(e: FerricError) -> Result<String, FerricError> {
    match e {
        FerricError::General(m) | FerricError::MemoryExhausted(m) => Ok(m),
        other => Err(other),
    }
}

fn exx_name(exx: ExxDiv) -> String {
    match exx {
        ExxDiv::Ewald => "ewald".into(),
        ExxDiv::None => "none".into(),
    }
}

/// `ewald_start` is only read for `exxdiv="ewald"`: passing it with
/// `"none"` is a knob the run would ignore, hence an error.
fn parse_ewald_start(
    fname: &str,
    exx: ExxDiv,
    start: Option<&str>,
) -> PyResult<(EwaldStart, Option<String>)> {
    match (start, exx) {
        (Some(v), ExxDiv::None) => Err(val_err(format!(
            "{fname}: ewald_start={v:?} only applies to exxdiv=\"ewald\"; \
             exxdiv=\"none\" would ignore it"
        ))),
        (None, ExxDiv::None) => Ok((EwaldStart::Staged, None)),
        (None, ExxDiv::Ewald) => Ok((EwaldStart::Staged, Some("staged".into()))),
        (Some(v), ExxDiv::Ewald) => {
            let s =
                EwaldStart::parse_config_str(v).map_err(|e| val_err(format!("{fname}: {e}")))?;
            Ok((s, Some(v.to_ascii_lowercase())))
        }
    }
}

fn parse_denominators(fname: &str, s: &str) -> PyResult<Mp2Denominators> {
    Mp2Denominators::parse_config_str(s).map_err(|e| val_err(format!("{fname}: {e}")))
}

fn parse_centring(fname: &str, s: &str) -> PyResult<MeshCentring> {
    match s.to_ascii_lowercase().as_str() {
        "gamma" => Ok(MeshCentring::Gamma),
        "mp" => Ok(MeshCentring::MonkhorstPack),
        other => Err(val_err(format!(
            "{fname}: centring must be \"gamma\" or \"mp\", got {other:?}"
        ))),
    }
}

fn parse_kdrpa_energy(fname: &str, s: &str) -> PyResult<KDrpaEnergy> {
    match s.to_ascii_lowercase().as_str() {
        "quadrature" => Ok(KDrpaEnergy::Quadrature),
        "plasmon" => Ok(KDrpaEnergy::Plasmon),
        "second-order" => Ok(KDrpaEnergy::SecondOrder),
        other => Err(val_err(format!(
            "{fname}: energy must be \"quadrature\", \"plasmon\" or \"second-order\", \
             got {other:?}"
        ))),
    }
}

/// `{name: {"wall_s", "cpu_s", "calls"}}` of a stage list.
fn stage_dict<'py>(
    py: Python<'py>,
    list: &[ferric_pbc::timing::StageTiming],
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyDict>> {
    let out = pyo3::types::PyDict::new(py);
    for st in list {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("wall_s", st.wall_s)?;
        d.set_item("cpu_s", st.cpu_s)?;
        d.set_item("calls", st.calls)?;
        out.set_item(st.name, d)?;
    }
    Ok(out)
}

/// The `timings` attribute of every periodic result: `{"wall_s": float,
/// "cpu_s": float | None, "unattributed_wall_s": float, "stages": {name:
/// {"wall_s", "cpu_s", "calls"}}, "substages": {same form}, "counters":
/// {name: int}}`. Stages are disjoint leaves (`ferric_pbc::timing`), in the
/// order they first ran; substages break some of them down (not leaves);
/// `unattributed_wall_s` = total minus the stages' sum (SCF linear algebra and
/// bookkeeping). Observation only: timing never touches a number.
pub(crate) fn timings_dict(py: Python<'_>, t: &PbcTimings) -> PyResult<Py<pyo3::types::PyDict>> {
    use pyo3::types::PyDict;
    let stages = stage_dict(py, &t.stages)?;
    let substages = stage_dict(py, &t.substages)?;
    let counters = PyDict::new(py);
    for (name, v) in &t.counters {
        counters.set_item(*name, *v)?;
    }
    let out = PyDict::new(py);
    out.set_item("wall_s", t.wall_s)?;
    out.set_item("cpu_s", t.cpu_s)?;
    out.set_item(
        "unattributed_wall_s",
        (t.wall_s - t.stage_wall_sum()).max(0.0),
    )?;
    out.set_item("stages", stages)?;
    out.set_item("substages", substages)?;
    out.set_item("counters", counters)?;
    Ok(out.into())
}

fn kdrpa_energy_name(e: KDrpaEnergy) -> String {
    match e {
        KDrpaEnergy::Quadrature => "quadrature".into(),
        KDrpaEnergy::Plasmon => "plasmon".into(),
        KDrpaEnergy::SecondOrder => "second-order".into(),
    }
}

/// A finite, strictly positive float knob.
fn positive(fname: &str, name: &str, v: f64) -> PyResult<f64> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(val_err(format!(
            "{fname}: {name} must be finite and > 0, got {v}"
        )))
    }
}

/// A length `v` (Angstrom) if finite and `>= 0`, else a `ValueError` naming `name`.
fn non_negative_angstrom(fname: &str, name: &str, v: f64) -> PyResult<f64> {
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(val_err(format!(
            "{fname}: {name} must be finite and >= 0 (Angstrom), got {v}"
        )))
    }
}

fn gamma_scf_config(max_iter: usize, density_conv: f64) -> RhfConfig {
    RhfConfig::periodic(density_conv, max_iter)
}

/// SCF knobs of `run_roks_gamma`: `GammaRoksConfig::new(functional).scf`
/// (which carries the hybrid level-shift / max_iter default, see its doc)
/// with the caller's `density_conv`, and `max_iter` only when given.
fn roks_scf_config(functional: &str, max_iter: Option<usize>, density_conv: f64) -> RhfConfig {
    let mut scf = GammaRoksConfig::new(functional).scf;
    scf.density_conv = density_conv;
    if let Some(m) = max_iter {
        scf.max_iter = m;
    }
    scf
}

fn kscf_config(
    fname: &str,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
) -> PyResult<KScfConfig> {
    Ok(KScfConfig {
        max_iter,
        energy_conv: positive(fname, "energy_conv", energy_conv)?,
        grad_conv: positive(fname, "grad_conv", grad_conv)?,
        ..Default::default()
    })
}

/// Periodic XC grid from the Python knobs (`neighbour_cutoff` in Ångström;
/// `None` = no cutoff, the exact partition weights; `neighbour_switch` W in
/// Ångström, `PeriodicGridConfig::neighbour_switch`: `0.0` = no taper,
/// `W > 0` the smooth taper over the last W before the cutoff; anything not
/// finite or negative is a `ValueError` here). `n_radial`/`n_angular` are
/// validated by the Rust grid builder (a refusal → `ValueError`).
fn periodic_grid(
    fname: &str,
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    neighbour_switch: f64,
) -> PyResult<PeriodicGridConfig> {
    let cutoff = match neighbour_cutoff {
        None => None,
        Some(d) => Some(positive(fname, "neighbour_cutoff", d)? * ANGSTROM_TO_BOHR),
    };
    let switch = non_negative_angstrom(fname, "neighbour_switch", neighbour_switch)?;
    Ok(PeriodicGridConfig {
        neighbour_cutoff: cutoff,
        neighbour_switch: switch * ANGSTROM_TO_BOHR,
        ..PeriodicGridConfig::with_size(n_radial, n_angular)
    })
}

// ───────────────────────────────────────────────────────────────── setup ──

/// The raw periodic kwargs every binding shares.
struct PbcArgs<'a, 'py> {
    fname: &'static str,
    mol: &'a PyMolecule,
    lattice: &'a [Vec<f64>],
    basis: &'a PyBasisSet,
    exxdiv: &'a str,
    omega: Option<f64>,
    /// RS-GDF Ewald split, Å⁻¹ (`None` = `DEFAULT_RSGDF_OMEGA`); rsgdf only.
    gdf_omega: Option<f64>,
    jk: &'a str,
    auxbasis: Option<&'a Bound<'py, PyAny>>,
    max_eri_gb: Option<f64>,
    memory_budget_gb: Option<f64>,
    /// What the binding runs; decides the cell's electron-count gate and,
    /// for an SCF, the method the shared prologues read.
    role: PbcRole<'a>,
}

/// What a [`PbcArgs`] is for: the one place a binding names its method.
#[derive(Clone, Copy)]
enum PbcRole<'f> {
    /// A periodic SCF binding and the method it runs.
    Scf(PbcKind<'f>),
    /// The closed-shell correlation bindings (MP2 / dRPA).
    Correlation,
    /// A cell-only utility (`auto_gdf_omega`): no closed-shell gate.
    CellOnly,
}

impl<'a> PbcArgs<'a, '_> {
    /// RHF/RKS/MP2/dRPA: multiplicity 1 and an even electron count.
    fn closed_shell(&self) -> bool {
        match self.role {
            PbcRole::Scf(k) => k.closed_shell(),
            PbcRole::Correlation => true,
            PbcRole::CellOnly => false,
        }
    }

    /// The SCF method of an SCF binding's args (the shared prologues are
    /// only ever handed those).
    fn scf_kind(&self) -> PyResult<PbcKind<'a>> {
        match self.role {
            PbcRole::Scf(k) => Ok(k),
            PbcRole::Correlation | PbcRole::CellOnly => Err(crate::make_err(format!(
                "{}: internal: SCF prologue on non-SCF args",
                self.fname
            ))),
        }
    }

    /// The open-shell method of an open-shell SCF binding's args.
    fn open_method(&self) -> PyResult<OpenMethod> {
        Ok(match self.scf_kind()? {
            PbcKind::Uhf => OpenMethod::Uhf,
            PbcKind::Rohf => OpenMethod::Rohf,
            PbcKind::Uks(f) => OpenMethod::Uks(f.to_string()),
            PbcKind::Roks(f) => OpenMethod::Roks(f.to_string()),
            PbcKind::Rhf | PbcKind::Rks(_) => {
                return Err(crate::make_err(format!(
                    "{}: internal: open-shell entry on a closed-shell kind",
                    self.fname
                )))
            }
        })
    }
}

/// The [`PbcArgs`] of a `run_*` binding from its kwargs, which every binding
/// names alike: `pbc_args!(fname, kind = k; mol, lattice, basis_set, exxdiv,
/// omega, gdf_omega, jk, auxbasis, max_eri_gb, memory_budget_gb)`.
///
/// SCF bindings name their [`PbcKind`] here and only here (`kind = k`): the
/// closed-shell gate and the SCF prologues read it from the args. The MP2 /
/// dRPA bindings have no kind: `pbc_args!(fname, correlation; ...)`.
macro_rules! pbc_args {
    (
        @build $fname:expr, $role:expr; $mol:ident, $lattice:ident, $basis:ident,
        $exxdiv:ident, $omega:ident, $gdf_omega:ident, $jk:ident, $auxbasis:ident,
        $max_eri_gb:ident, $memory_budget_gb:ident $(,)?
    ) => {
        PbcArgs {
            fname: $fname,
            mol: $mol,
            lattice: &$lattice,
            basis: $basis,
            exxdiv: $exxdiv,
            omega: $omega,
            gdf_omega: $gdf_omega,
            jk: $jk,
            auxbasis: $auxbasis,
            max_eri_gb: $max_eri_gb,
            memory_budget_gb: $memory_budget_gb,
            role: $role,
        }
    };
    (
        $fname:expr, kind = $kind:expr; $($rest:tt)*
    ) => {
        pbc_args!(@build $fname, PbcRole::Scf($kind); $($rest)*)
    };
    (
        $fname:expr, correlation; $($rest:tt)*
    ) => {
        pbc_args!(@build $fname, PbcRole::Correlation; $($rest)*)
    };
}

/// A validated cell, orbital basis and J/K choice.
struct PbcSetup {
    fname: &'static str,
    cell: Cell,
    prep: PreparedBasis,
    exx: ExxDiv,
    /// Nuclear-attraction Ewald split (Bohr⁻¹), resolved.
    omega_bohr: f64,
    /// Explicit RS-GDF Ewald split (Bohr⁻¹); `None` = `DEFAULT_RSGDF_OMEGA`
    /// (bit for bit) or dense AFT. Read through [`PbcSetup::rsgdf_omega`].
    gdf_omega_bohr: Option<f64>,
    /// RS-GDF aux basis on the cell's atoms; `None` = dense AFT.
    aux: Option<PreparedBasis>,
    aux_name: Option<String>,
    /// Dense-AFT hard cap (bytes).
    max_eri_bytes: usize,
    /// RS-GDF / correlation budget (`None` = ferric's unified budget).
    budget_bytes: Option<usize>,
    /// Analytic derivatives requested (the Gamma SCF bindings and the k-point
    /// `run_rhf_kpts` / `run_uhf_kpts`; all-false everywhere else).
    derivs: DerivRequest,
    /// Opt-in RS-GDF range split (resolved by [`parse_range_split`]; a force
    /// or stress with it goes through [`check_split_derivs`]).
    range_split: Option<RangeSplit>,
    /// SR column rotation of the Gamma hcore and RS-GDF builds, RESOLVED by
    /// [`parse_sr_column_rotation`] (`On` / `Off`; on by default for a Gamma
    /// rsgdf run, forces and stress included). Unused by the k-point bindings,
    /// which take no such kwarg and run the library default (`Auto`: rotated
    /// k-point energy builds).
    sr_column_rotation: SrColumnRotation,
}

impl PbcSetup {
    fn jk_name(&self) -> String {
        if self.aux.is_some() { "rsgdf" } else { "dense" }.into()
    }

    /// Sizing of the Gamma range-separated exchange: this call's own knobs.
    fn rsh_sizing(&self) -> ferric_pbc::gamma_rsh::GammaRshSizing {
        ferric_pbc::gamma_rsh::GammaRshSizing {
            rsgdf_omega: self.rsgdf_omega(),
            budget_bytes: self.budget_bytes,
            max_eri_bytes: self.max_eri_bytes,
            range_split: self.range_split,
        }
    }

    /// The RS-GDF Ewald split every build of this call uses (Bohr⁻¹).
    fn rsgdf_omega(&self) -> f64 {
        self.gdf_omega_bohr.unwrap_or(DEFAULT_RSGDF_OMEGA)
    }

    /// Resolve the Gamma bindings' opt-in SR knobs (`range_split`,
    /// `sr_column_rotation`) against this setup's J/K and derivative request
    /// (set `derivs` first).
    fn set_sr_knobs(
        &mut self,
        range_split: Option<&Bound<'_, PyAny>>,
        sr_column_rotation: Option<bool>,
    ) -> PyResult<()> {
        let rsgdf = self.aux.is_some();
        self.range_split = parse_range_split(self.fname, range_split, rsgdf)?;
        self.sr_column_rotation = parse_sr_column_rotation(self.fname, sr_column_rotation, rsgdf)?;
        Ok(())
    }
}

/// The `gdf_omega` kwarg (Å⁻¹, like `omega`) -> Bohr⁻¹. Strict: with
/// jk="dense" (which has no RS-GDF split) it is a `ValueError`, as is a
/// non-finite or non-positive value.
pub(crate) fn parse_gdf_omega(
    fname: &str,
    gdf_omega: Option<f64>,
    rsgdf: bool,
) -> PyResult<Option<f64>> {
    let Some(w) = gdf_omega else {
        return Ok(None);
    };
    if !rsgdf {
        return Err(val_err(format!(
            "{fname}: gdf_omega={w} is the RS-GDF Ewald split and is ignored by \
             jk=\"dense\"; pass jk=\"rsgdf\" (with auxbasis) or drop gdf_omega. The \
             nuclear-attraction split is omega"
        )));
    }
    Ok(Some(positive(fname, "gdf_omega", w)? / ANGSTROM_TO_BOHR))
}

fn pbc_setup(a: &PbcArgs<'_, '_>) -> PyResult<PbcSetup> {
    let GammaOptions {
        exx,
        lattice_bohr,
        omega_bohr,
    } = parse_gamma_options(
        a.fname,
        a.exxdiv,
        a.jk,
        a.auxbasis.is_some(),
        a.max_eri_gb,
        a.memory_budget_gb,
        a.lattice,
        a.omega,
    )?;
    // parse_gamma_options made auxbasis <=> jk="rsgdf".
    let gdf_omega_bohr = parse_gdf_omega(a.fname, a.gdf_omega, a.auxbasis.is_some())?;
    // The ECP (if the basis carries one) is applied here, before the Cell is
    // built; `periodic_hcore(_kpts)` adds V_ECP and re-checks it.
    let emol = if a.closed_shell() {
        validate_gamma_cell(a.fname, &a.mol.inner, &a.basis.inner)?
    } else {
        validate_periodic_cell(a.fname, &a.mol.inner, &a.basis.inner)?
    };
    let cell = Cell::new(emol, lattice_bohr).map_err(pbc_err(a.fname))?;
    let prep = PreparedBasis::new(cell.mol(), &a.basis.inner).map_err(make_err)?;
    let (aux, aux_name) = match a.auxbasis {
        None => (None, None),
        Some(obj) => {
            let bs = gamma_auxbasis(a.fname, obj)?;
            let p = PreparedBasis::new(cell.mol(), &bs).map_err(|e| {
                crate::errors::input_err_msg(
                    &e,
                    format!(
                        "{}: auxbasis '{}' cannot be placed on this cell: {e}",
                        a.fname, bs.name
                    ),
                )
            })?;
            (Some(p), Some(bs.name))
        }
    };
    // The default hcore split is capped by the RS-GDF LR sphere, so it
    // follows an explicit gdf_omega (absent: `for_cell`, bit for bit).
    let omega_bohr = match omega_bohr {
        Some(w) => w,
        None => PeriodicHcoreConfig::for_cell_and_gdf_omega(&cell, gdf_omega_bohr).omega,
    };
    Ok(PbcSetup {
        fname: a.fname,
        cell,
        prep,
        exx,
        omega_bohr,
        gdf_omega_bohr,
        aux,
        aux_name,
        max_eri_bytes: a
            .max_eri_gb
            .map(ferric_core::memory::gib_to_bytes)
            .unwrap_or(DEFAULT_DENSE_AFT_MAX_BYTES),
        budget_bytes: budget_bytes_from_gb(a.memory_budget_gb),
        derivs: DerivRequest::default(),
        range_split: None,
        sr_column_rotation: SrColumnRotation::Off,
    })
}

// ──────────────────────────────────────────────────── SCF entry plumbing ──

/// The method a periodic SCF binding runs (its functional for Kohn-Sham).
#[derive(Clone, Copy)]
enum PbcKind<'f> {
    Rhf,
    Uhf,
    Rohf,
    Rks(&'f str),
    Uks(&'f str),
    Roks(&'f str),
}

impl<'f> PbcKind<'f> {
    fn functional(self) -> Option<&'f str> {
        match self {
            PbcKind::Rks(f) | PbcKind::Uks(f) | PbcKind::Roks(f) => Some(f),
            PbcKind::Rhf | PbcKind::Uhf | PbcKind::Rohf => None,
        }
    }

    /// RHF / RKS: no `ewald_start` (the staged start is open-shell only).
    fn closed_shell(self) -> bool {
        matches!(self, PbcKind::Rhf | PbcKind::Rks(_))
    }

    /// The route the range-split derivative gate keys on.
    fn split_route(self) -> SplitDerivRoute {
        match self {
            PbcKind::Rhf => SplitDerivRoute::Rhf,
            PbcKind::Uhf => SplitDerivRoute::Uhf,
            PbcKind::Rohf => SplitDerivRoute::Rohf,
            PbcKind::Rks(_) => SplitDerivRoute::Rks,
            PbcKind::Uks(_) => SplitDerivRoute::Uks,
            PbcKind::Roks(_) => SplitDerivRoute::Roks,
        }
    }

    fn ks_kind(self) -> KKsKind {
        match self {
            PbcKind::Rhf | PbcKind::Rks(_) => KKsKind::Closed,
            PbcKind::Uhf | PbcKind::Uks(_) => KKsKind::Unrestricted,
            PbcKind::Rohf | PbcKind::Roks(_) => KKsKind::RestrictedOpen,
        }
    }
}

/// The XC-grid kwargs of the Kohn-Sham bindings (see [`periodic_grid`]).
#[derive(Clone, Copy)]
struct GridKw {
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    neighbour_switch: f64,
}

impl GridKw {
    fn config(&self, fname: &str) -> PyResult<PeriodicGridConfig> {
        periodic_grid(
            fname,
            self.n_radial,
            self.n_angular,
            self.neighbour_cutoff,
            self.neighbour_switch,
        )
    }
}

/// The SCF kwargs the Gamma and k-point SCF bindings share.
struct ScfKw<'a, 'py> {
    /// Open shells only (`None` for RHF / RKS, which take no such kwarg).
    ewald_start: Option<&'a str>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&'a Bound<'py, PyAny>>,
    /// Kohn-Sham only; `None` = `PeriodicGridConfig::default()` (unused).
    grid: Option<GridKw>,
}

/// A validated SCF request, before any integral is built.
struct ScfPrep {
    s: PbcSetup,
    start: EwaldStart,
    start_name: Option<String>,
    grid: PeriodicGridConfig,
}

impl ScfKw<'_, '_> {
    /// [`pbc_setup`] with this request's derivatives.
    fn setup(&self, a: &PbcArgs<'_, '_>) -> PyResult<PbcSetup> {
        let mut s = pbc_setup(a)?;
        s.derivs = DerivRequest {
            gradient: self.with_gradient,
            stress: self.with_stress,
        };
        Ok(s)
    }

    fn grid_config(&self, fname: &str) -> PyResult<PeriodicGridConfig> {
        match &self.grid {
            Some(g) => g.config(fname),
            None => Ok(PeriodicGridConfig::default()),
        }
    }

    /// `(Staged, None)` for a closed shell, which has no `ewald_start`.
    fn ewald_start(
        &self,
        kind: PbcKind<'_>,
        s: &PbcSetup,
    ) -> PyResult<(EwaldStart, Option<String>)> {
        if kind.closed_shell() {
            Ok((EwaldStart::Staged, None))
        } else {
            parse_ewald_start(s.fname, s.exx, self.ewald_start)
        }
    }
}

/// The shared prologue of the Gamma SCF bindings (`run_rhf_gamma` lives in
/// `gamma.rs`): setup, the functional / derivative gate, the SR knobs, then
/// `ewald_start` and the grid, in that order (the first refusal wins).
fn gamma_scf_prep(
    a: &PbcArgs<'_, '_>,
    kw: &ScfKw<'_, '_>,
    sr_column_rotation: Option<bool>,
) -> PyResult<ScfPrep> {
    let fname = a.fname;
    let kind = a.scf_kind()?;
    let mut s = kw.setup(a)?;
    match kind {
        // Before any integral is built: the meta-GGA allowlist (SCAN / r2SCAN /
        // TPSS; their force / stress is the 1x1x1 route) and the meta-GGA and
        // range-separated derivative J/K (dense AFT only).
        PbcKind::Rks(f) => {
            ferric_pbc::dft::check_gamma_rks_request(f, &s.derivs.kinds(), s.aux.is_some())
                .map_err(|e| val_err(format!("{fname}: functional {f:?}: {e}")))?
        }
        PbcKind::Uks(f) => check_gamma_open_ks(&s, f, false)?,
        PbcKind::Roks(f) => check_gamma_open_ks(&s, f, true)?,
        PbcKind::Rhf | PbcKind::Uhf | PbcKind::Rohf => {}
    }
    s.set_sr_knobs(kw.range_split, sr_column_rotation)?;
    check_split_derivs(
        fname,
        s.range_split,
        s.derivs,
        kind.split_route(),
        kind.functional(),
        true,
    )?;
    let (start, start_name) = kw.ewald_start(kind, &s)?;
    let grid = kw.grid_config(fname)?;
    Ok(ScfPrep {
        s,
        start,
        start_name,
        grid,
    })
}

/// The mesh and SCF-threshold kwargs of the k-point SCF bindings.
struct KpointKw<'a> {
    mesh: (usize, usize, usize),
    centring: &'a str,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
}

impl<'a> KpointKw<'a> {
    fn new(
        mesh: (usize, usize, usize),
        centring: &'a str,
        max_iter: usize,
        energy_conv: f64,
        grad_conv: f64,
    ) -> Self {
        KpointKw {
            mesh,
            centring,
            max_iter,
            energy_conv,
            grad_conv,
        }
    }
}

/// A validated k-point SCF request, before any integral is built.
struct KScfPrep {
    p: ScfPrep,
    mesh: KPointMesh,
    scf: KScfConfig,
}

/// The shared prologue of the k-point SCF bindings: setup, the functional
/// gate, `range_split`, the mesh, the grid, `ewald_start`, then the SCF
/// thresholds, in that order (the first refusal wins).
fn kpoint_scf_prep(
    a: &PbcArgs<'_, '_>,
    kw: &ScfKw<'_, '_>,
    k: &KpointKw<'_>,
) -> PyResult<KScfPrep> {
    let fname = a.fname;
    let kind = a.scf_kind()?;
    let mut s = kw.setup(a)?;
    if let Some(f) = kind.functional() {
        check_kpoint_ks_support(fname, f, kind.ks_kind(), &s)?;
    }
    s.range_split = parse_range_split(fname, kw.range_split, s.aux.is_some())?;
    check_split_derivs(
        fname,
        s.range_split,
        s.derivs,
        kind.split_route(),
        kind.functional(),
        false,
    )?;
    let mesh = k_mesh(&s, k.mesh, k.centring)?;
    let grid = kw.grid_config(fname)?;
    let (start, start_name) = kw.ewald_start(kind, &s)?;
    let scf = kscf_config(fname, k.max_iter, k.energy_conv, k.grad_conv)?;
    Ok(KScfPrep {
        p: ScfPrep {
            s,
            start,
            start_name,
            grid,
        },
        mesh,
        scf,
    })
}

// ──────────────────────────────────────────────────── Gamma integrals ──

/// The Gamma J/K (and ov-integral) source. Built with the run's `exxdiv`;
/// the open-shell drivers and the correlation methods ignore the object's
/// own Madelung setting (they take it from their configs), so one object
/// serves the SCF and the correlation step.
enum GammaInts {
    Dense(Box<DenseAftEri>),
    RsGdf(Box<RsGdf>),
}

impl GammaInts {
    /// Bytes of the SCF's own J/K object, resident while a derivative runs.
    fn resident_bytes(&self) -> usize {
        match self {
            GammaInts::Dense(e) => e.resident_bytes(),
            GammaInts::RsGdf(g) => g.resident_bytes(),
        }
    }

    fn scf(&self) -> GammaUhfIntegrals<'_> {
        match self {
            GammaInts::Dense(e) => GammaUhfIntegrals::DenseAft(e),
            GammaInts::RsGdf(g) => GammaUhfIntegrals::RsGdf(g),
        }
    }
    fn mp2(&self) -> GammaMp2Integrals<'_> {
        match self {
            GammaInts::Dense(e) => GammaMp2Integrals::DenseAft(e),
            GammaInts::RsGdf(g) => GammaMp2Integrals::RsGdf(g),
        }
    }
    fn drpa(&self) -> GammaDrpaIntegrals<'_> {
        match self {
            GammaInts::Dense(e) => GammaDrpaIntegrals::DenseAft(e),
            GammaInts::RsGdf(g) => GammaDrpaIntegrals::RsGdf(g),
        }
    }
}

struct GammaSystem {
    /// The hcore config `hc` was built with (the derivatives rebuild the
    /// SR/LR truncation from it).
    hcfg: PeriodicHcoreConfig,
    hc: PeriodicHcore,
    ints: GammaInts,
}

impl GammaSystem {
    /// hcore + J/K build stages and the SCF J/K calls so far, plus `extra`
    /// (driver stages), with the total measured from `total`.
    fn timings(&self, extra: &[&PbcTimings], total: &StageClock) -> PbcTimings {
        let mut t = PbcTimings::default();
        t.absorb(&self.hc.timings);
        t.absorb(&self.ints.scf().timings());
        for x in extra {
            t.absorb(x);
        }
        t.finish(total);
        t
    }
}

/// Refuse an oversize dense cell before any lattice sum (the Rust builder
/// re-checks the same bound after hcore).
/// Pre-integral checks of `run_rks_gamma` / `run_uks_gamma` beyond the
/// functional gate: the dense tensor budget, which counts the attenuated
/// tensors (and the 1x1x1 kernels of a meta-GGA force / stress; the RS-GDF
/// refusal of that force is `check_gamma_rks_request`'s). `range_split` with a
/// range-separated hybrid needs no check: it partitions the exchange's
/// full-Coulomb fit (`GammaRshSizing::range_split`), and `jk="dense"` with a
/// split is refused by `parse_range_split`.
fn gamma_rks_preflight(s: &PbcSetup, functional: &str) -> PyResult<()> {
    // A routed meta-GGA derivative builds the same 1x1x1 complex kernels as
    // the attenuated exchange (32 nao^4 bytes on top of the Gamma ERI).
    let extra = ferric_pbc::rsh::is_range_separated(functional)
        || (s.derivs.any() && ferric_pbc::dft::is_meta_gga_name(functional));
    gamma_dense_preflight(s, extra)
}

fn gamma_dense_preflight(s: &PbcSetup, range_separated: bool) -> PyResult<()> {
    if s.aux.is_some() {
        return Ok(());
    }
    let nao = s.prep.nbasis();
    let need = ferric_pbc::gamma_rsh::gamma_dense_bytes(nao, range_separated);
    if need > s.max_eri_bytes as u128 {
        return Err(val_err(format!(
            "{}: the dense AFT ERI tensors need {need} bytes (nao = {nao}) > max_eri_gb \
             cap {} bytes. This path is a toy-scale oracle; use jk=\"rsgdf\" with an \
             auxbasis for larger cells.",
            s.fname, s.max_eri_bytes
        )));
    }
    Ok(())
}

/// The `range_split` kwarg of the RS-GDF energy bindings (Gamma, and the
/// k-point `run_rhf_kpts` / `run_uhf_kpts`; `ferric_pbc::rsgdf::RangeSplit`):
/// `None` / `False` = off (today's build bit for bit), `True` = λ =
/// `DEFAULT_RANGE_SPLIT_LAMBDA` (1), a number > 0 = λ. Strict: a split with
/// `jk="dense"` (nothing to split) is a `ValueError`, a non-number a
/// `TypeError`; whether a force or stress may be asked of the split is
/// [`check_split_derivs`]'s.
pub(crate) fn parse_range_split(
    fname: &str,
    v: Option<&Bound<'_, PyAny>>,
    rsgdf: bool,
) -> PyResult<Option<RangeSplit>> {
    let Some(v) = v else {
        return Ok(None);
    };
    // bool first: Python's bool is an int, so `extract::<f64>` accepts it.
    let lambda = if let Ok(b) = v.cast::<pyo3::types::PyBool>() {
        if !b.is_true() {
            return Ok(None);
        }
        DEFAULT_RANGE_SPLIT_LAMBDA
    } else if let Ok(l) = v.extract::<f64>() {
        positive(fname, "range_split", l)?
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{fname}: range_split must be None, a bool or a number > 0 (the split's lambda)"
        )));
    };
    if !rsgdf {
        return Err(val_err(format!(
            "{fname}: range_split partitions the RS-GDF short-range sums and requires \
             jk=\"rsgdf\"; jk=\"dense\" would ignore it"
        )));
    }
    Ok(Some(RangeSplit::new(lambda)))
}

/// The request gate of a range-split force / stress
/// (`ferric_pbc::rsgdf::split_gate::check_range_split_deriv`, the one the CLI
/// runs): which routes have an anchored split derivative is library policy.
/// No split or no derivative passes.
pub(crate) fn check_split_derivs(
    fname: &str,
    split: Option<RangeSplit>,
    want: DerivRequest,
    route: SplitDerivRoute,
    functional: Option<&str>,
    gamma_point: bool,
) -> PyResult<()> {
    let Some(split) = split else {
        return Ok(());
    };
    let req = SplitDerivRequest {
        route,
        functional,
        lambda: split.lambda,
        gamma_point,
    };
    check_range_split_deriv(&req, &want.kinds()).map_err(|e| val_err(format!("{fname}: {e}")))
}

/// The `sr_column_rotation` kwarg of the Gamma bindings, resolved to an
/// explicit `On` / `Off` (never the library's `Auto`, so the hcore and the
/// RS-GDF build of one run always agree). `True` / `None` run the Gamma
/// hcore SR attraction and the RS-GDF SR 3-centre walk on column-rotated
/// generally contracted shells (`ferric_pbc::SrColumnRotation`; same energy
/// to the screening precision, fewer SR integral calls); `False` is the
/// unrotated build bit for bit. The analytic forces and stress
/// (with_gradient / with_stress) differentiate the same rotated walks.
///
/// * `None` (the default): on for a jk="rsgdf" run (energy, forces and
///   stress alike); silently off with jk="dense" (the dense oracle stays
///   unrotated).
/// * `True`: a `ValueError` with jk="dense" (the rotation is an RS-GDF cost
///   knob and is not half-applied to the dense oracle).
///
/// The k-point bindings do not take it (their energy builds run the library
/// default, `Auto` = rotated).
pub(crate) fn parse_sr_column_rotation(
    fname: &str,
    on: Option<bool>,
    rsgdf: bool,
) -> PyResult<SrColumnRotation> {
    match on {
        Some(false) => return Ok(SrColumnRotation::Off),
        None if !rsgdf => return Ok(SrColumnRotation::Off),
        None => return Ok(SrColumnRotation::on()),
        Some(true) => {}
    }
    if !rsgdf {
        return Err(val_err(format!(
            "{fname}: sr_column_rotation rotates the RS-GDF short-range walks and requires \
             jk=\"rsgdf\" (with auxbasis); jk=\"dense\" would ignore it"
        )));
    }
    Ok(SrColumnRotation::on())
}

/// The config of the Gamma RS-GDF J (also what a routed meta-GGA derivative
/// rebuilds its `k = 0` fit from, so the two are the same fit).
fn gamma_rsgdf_config(s: &PbcSetup) -> RsGdfConfig {
    RsGdfConfig {
        omega: s.rsgdf_omega(),
        exxdiv: s.exx,
        budget_bytes: s.budget_bytes,
        range_split: s.range_split,
        sr_column_rotation: s.sr_column_rotation,
        ..Default::default()
    }
}

fn gamma_system(s: &PbcSetup) -> Result<GammaSystem, FerricError> {
    let hcfg = PeriodicHcoreConfig {
        sr_column_rotation: s.sr_column_rotation,
        ..PeriodicHcoreConfig::with_omega(s.omega_bohr)
    };
    let hc = periodic_hcore(&s.cell, &s.prep, &hcfg)?;
    let ints = match &s.aux {
        None => GammaInts::Dense(Box::new(DenseAftEri::build(
            &s.cell,
            &s.prep,
            &hc.s,
            s.exx,
            DEFAULT_DENSE_AFT_PRECISION,
            s.max_eri_bytes,
        )?)),
        Some(aux) => {
            let cfg = gamma_rsgdf_config(s);
            // The gradient build is bitwise the energy's B plus the metric
            // pieces the RS-GDF forces/stress need.
            let gdf = if s.derivs.any() {
                RsGdf::build_for_gradient(&s.cell, &s.prep, aux, &hc.s, &cfg)?
            } else {
                RsGdf::build(&s.cell, &s.prep, aux, &hc.s, &cfg)?
            };
            GammaInts::RsGdf(Box::new(gdf))
        }
    };
    Ok(GammaSystem { hcfg, hc, ints })
}

// ─────────────────────────────────────────── Gamma forces / stress ──

/// Which analytic derivatives a Gamma SCF binding computes after its SCF
/// (`with_gradient` / `with_stress`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DerivRequest {
    pub(crate) gradient: bool,
    pub(crate) stress: bool,
}

impl DerivRequest {
    pub(crate) fn any(self) -> bool {
        self.gradient || self.stress
    }

    /// The requested derivatives, each with the binding keyword that asked
    /// for it (the library gates take one [`Deriv`] at a time).
    ///
    /// [`Deriv`]: ferric_pbc::kxcgrad::Deriv
    pub(crate) fn named(self) -> Vec<(ferric_pbc::kxcgrad::Deriv, &'static str)> {
        use ferric_pbc::kxcgrad::Deriv;
        let mut v = Vec::new();
        if self.gradient {
            v.push((Deriv::Force, "with_gradient"));
        }
        if self.stress {
            v.push((Deriv::Stress, "with_stress"));
        }
        v
    }

    /// The requested derivatives (empty = energy only).
    pub(crate) fn kinds(self) -> Vec<ferric_pbc::kxcgrad::Deriv> {
        self.named().into_iter().map(|(d, _)| d).collect()
    }
}

/// The J/K the derivative differentiates: the SCF's own.
#[derive(Clone, Copy)]
pub(crate) enum DerivJk<'a> {
    Dense(&'a DenseAftEri),
    Fit(RsGdfGradSource<'a>),
}

/// The SCF being differentiated, with the config its energy used.
#[derive(Clone, Copy)]
pub(crate) enum DerivMethod<'a> {
    Rhf(ExxDiv),
    Uhf(ExxDiv),
    Rohf(ExxDiv),
    Rks(&'a GammaRksConfig),
    Uks(&'a GammaUksConfig),
    Roks(&'a GammaRoksConfig),
}

/// Everything the `ferric_pbc` derivative entry points share: the SAME cell,
/// basis, hcore config/output, J/K and converged SCF the energy used.
pub(crate) struct DerivCtx<'a> {
    pub(crate) cell: &'a Cell,
    pub(crate) prep: &'a PreparedBasis,
    pub(crate) hcfg: &'a PeriodicHcoreConfig,
    pub(crate) hc: &'a PeriodicHcore,
    pub(crate) jk: DerivJk<'a>,
    pub(crate) scf: &'a ScfResult,
    /// Derivative memory budget (`None` = ferric's unified budget).
    pub(crate) budget_bytes: Option<usize>,
    /// Dense-AFT cap (`max_eri_gb`) of the extra 1x1x1 kernels a routed
    /// meta-GGA derivative builds (`ferric_pbc::gamma_mgga`).
    pub(crate) max_eri_bytes: usize,
    /// The config the Gamma RS-GDF J was built with (`None` for dense AFT):
    /// a routed meta-GGA derivative rebuilds the `k = 0` fit from it.
    pub(crate) rsgdf_cfg: Option<RsGdfConfig>,
}

/// `dE/dR` (natoms x 3, Hartree/Bohr per cell) and `σ = (1/Ω) dE/dε`
/// (3 x 3, Hartree/Bohr³), each `None` unless requested.
#[derive(Default)]
pub(crate) struct Derivs {
    pub(crate) gradient: Option<Array2<f64>>,
    pub(crate) stress: Option<Array2<f64>>,
}

/// Analytic Gamma-point forces / stress of a converged SCF (`ferric_pbc::grad`,
/// `ferric_pbc::stress`). The Rust side refuses a non-converged or
/// non-stationary SCF (a derivative is only meaningful at a stationary
/// density), a mismatched hcore config, and an RS-GDF built without
/// `build_for_gradient`.
pub(crate) fn gamma_derivatives(
    c: &DerivCtx<'_>,
    m: DerivMethod<'_>,
    want: DerivRequest,
) -> Result<Derivs, FerricError> {
    use DerivMethod as M;
    // The SCF's J/K stays resident during the derivative: charge it.
    let resident = match &c.jk {
        DerivJk::Dense(e) => e.resident_bytes(),
        DerivJk::Fit(f) => f.gdf.resident_bytes(),
    };
    let left = Some(ferric_pbc::budget::derivative_budget(
        c.budget_bytes,
        resident,
    ));
    let gcfg = GammaGradConfig {
        budget_bytes: left,
        ..Default::default()
    };
    let scfg = GammaStressConfig {
        budget_bytes: left,
        ..Default::default()
    };
    let (cell, prep, hcfg, hc, scf) = (c.cell, c.prep, c.hcfg, c.hc, c.scf);
    // A meta-GGA force / stress is the 1x1x1 k-point route (closed shell on
    // either J, open-shell SCAN / r2SCAN / TPSS on either J).
    let is_mgga = |f: &str| ferric_pbc::dft::is_meta_gga_name(f);
    match m {
        M::Rks(d) if is_mgga(&d.functional) => return gamma_mgga_derivatives(c, d, want, left),
        M::Uks(d) if is_mgga(&d.functional) => {
            return gamma_open_mgga_derivatives(c, m, want, left)
        }
        M::Roks(d) if is_mgga(&d.functional) => {
            return gamma_open_mgga_derivatives(c, m, want, left)
        }
        _ => {}
    }
    let mut out = Derivs::default();
    if want.gradient {
        let g = match c.jk {
            DerivJk::Dense(eri) => match m {
                M::Rhf(x) => gamma_rhf_gradient_with(cell, prep, hcfg, hc, eri, scf, x, &gcfg)?,
                M::Uhf(x) => gamma_uhf_gradient_with(cell, prep, hcfg, hc, eri, scf, x, &gcfg)?,
                M::Rohf(x) => gamma_rohf_gradient_with(cell, prep, hcfg, hc, eri, scf, x, &gcfg)?,
                M::Rks(d) => gamma_rks_gradient_with(cell, prep, hcfg, hc, eri, scf, d, &gcfg)?,
                M::Uks(d) => gamma_uks_gradient_with(cell, prep, hcfg, hc, eri, scf, d, &gcfg)?,
                M::Roks(d) => gamma_roks_gradient_with(cell, prep, hcfg, hc, eri, scf, d, &gcfg)?,
            },
            DerivJk::Fit(ref f) => match m {
                M::Rhf(x) => gamma_rhf_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, x, &gcfg)?,
                M::Uhf(x) => gamma_uhf_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, x, &gcfg)?,
                M::Rohf(x) => gamma_rohf_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, x, &gcfg)?,
                M::Rks(d) => gamma_rks_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, d, &gcfg)?,
                M::Uks(d) => gamma_uks_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, d, &gcfg)?,
                M::Roks(d) => gamma_roks_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, d, &gcfg)?,
            },
        };
        out.gradient = Some(g.grad);
    }
    if want.stress {
        let sigma = match c.jk {
            DerivJk::Dense(eri) => match m {
                M::Rhf(x) => gamma_rhf_stress(cell, prep, hcfg, hc, eri, scf, x, &scfg)?.sigma,
                M::Uhf(x) => gamma_uhf_stress(cell, prep, hcfg, hc, eri, scf, x, &scfg)?.sigma,
                M::Rohf(x) => gamma_rohf_stress(cell, prep, hcfg, hc, eri, scf, x, &scfg)?.sigma,
                M::Rks(d) => gamma_rks_stress(cell, prep, hcfg, hc, eri, scf, d, &scfg)?.sigma,
                M::Uks(d) => gamma_uks_stress(cell, prep, hcfg, hc, eri, scf, d, &scfg)?.sigma,
                M::Roks(d) => gamma_roks_stress(cell, prep, hcfg, hc, eri, scf, d, &scfg)?.sigma,
            },
            DerivJk::Fit(ref f) => match m {
                M::Rhf(x) => gamma_rhf_stress_rsgdf(cell, prep, hcfg, hc, f, scf, x, &scfg)?.sigma,
                M::Uhf(x) => gamma_uhf_stress_rsgdf(cell, prep, hcfg, hc, f, scf, x, &scfg)?.sigma,
                M::Rks(d) => gamma_rks_stress_rsgdf(cell, prep, hcfg, hc, f, scf, d, &scfg)?.sigma,
                M::Uks(d) => gamma_uks_stress_rsgdf(cell, prep, hcfg, hc, f, scf, d, &scfg)?.sigma,
                // No native RS-GDF ROHF/ROKS stress entry: the 1x1x1 k-point
                // stress on the SCF's own fit (`ferric_pbc::gamma_mgga`).
                M::Rohf(_) | M::Roks(_) => gamma_ro_rsgdf_stress(c, m, left)?,
            },
        };
        out.stress = Some(Array2::from_shape_fn((3, 3), |(a, b)| sigma[a][b]));
    }
    Ok(out)
}

/// The J the routed 1x1x1 derivative of a Gamma SCF differentiates
/// (`ferric_pbc::gamma_mgga::GammaMggaJk`): the dense-AFT kernels, or the
/// `k = 0` RS-GDF fit rebuilt from the Gamma J's aux basis and config.
fn routed_jk<'a>(
    c: &DerivCtx<'a>,
    budget_bytes: Option<usize>,
) -> Result<ferric_pbc::gamma_mgga::GammaMggaJk<'a>, FerricError> {
    use ferric_pbc::gamma_mgga::GammaMggaJk;
    Ok(match &c.jk {
        DerivJk::Dense(_) => GammaMggaJk::Dense,
        DerivJk::Fit(f) => {
            let gdf = c.rsgdf_cfg.ok_or_else(|| {
                FerricError::General("internal: RS-GDF J without its config".into())
            })?;
            GammaMggaJk::RsGdf {
                aux: f.aux,
                cfg: KRsGdfConfig {
                    gdf: RsGdfConfig {
                        budget_bytes,
                        ..gdf
                    },
                    ..Default::default()
                },
            }
        }
    })
}

/// The Gamma ROHF / ROKS stress on the RS-GDF J: the 1x1x1 k-point stress on
/// the SCF's own fit (`ferric_pbc::gamma_mgga::gamma_rohf_stress_jk` /
/// `gamma_roks_stress_jk`; a range-separated or meta-GGA ROKS never reaches
/// here, it has its own routed entry). `budget_bytes` as
/// [`gamma_mgga_derivatives`].
fn gamma_ro_rsgdf_stress(
    c: &DerivCtx<'_>,
    m: DerivMethod<'_>,
    budget_bytes: Option<usize>,
) -> Result<[[f64; 3]; 3], FerricError> {
    let jk = routed_jk(c, budget_bytes)?;
    let cfg =
        ferric_pbc::gamma_mgga::GammaMggaDerivConfig::for_binding(c.max_eri_bytes, budget_bytes);
    let (cell, prep, hcfg, scf) = (c.cell, c.prep, c.hcfg, c.scf);
    let st = match m {
        DerivMethod::Rohf(x) => {
            ferric_pbc::gamma_mgga::gamma_rohf_stress_jk(cell, prep, hcfg, scf, x, jk, &cfg)?
        }
        DerivMethod::Roks(d) => {
            ferric_pbc::gamma_mgga::gamma_roks_stress_jk(cell, prep, hcfg, scf, d, jk, &cfg)?
        }
        _ => unreachable!("only ROHF / ROKS have no native RS-GDF stress"),
    };
    Ok(st.sigma)
}

/// The closed-shell Gamma meta-GGA force / stress: the Gamma SCF routed
/// through the 1x1x1 k-point derivatives (`ferric_pbc::gamma_mgga`) on the
/// J the SCF ran on: the dense-AFT kernels, or (jk="rsgdf") the `k = 0` fit
/// rebuilt from the Gamma J's aux basis and config
/// (`ferric_pbc::gamma_mgga::GammaMggaJk`; the routed Fock guard refuses a J
/// that is not the SCF's). `budget_bytes`: the derivative allowance left after
/// the SCF J/K that stays resident (`budget::derivative_budget`, as the other
/// Gamma branches); the library charges its own routed J/K on top.
fn gamma_mgga_derivatives(
    c: &DerivCtx<'_>,
    d: &GammaRksConfig,
    want: DerivRequest,
    budget_bytes: Option<usize>,
) -> Result<Derivs, FerricError> {
    use ferric_pbc::gamma_mgga::{
        gamma_rks_mgga_gradient_jk, gamma_rks_mgga_stress_jk, GammaMggaJk,
    };
    let jk = match &c.jk {
        DerivJk::Dense(_) => GammaMggaJk::Dense,
        DerivJk::Fit(f) => {
            ferric_pbc::dft::check_gamma_mgga_deriv_jk(&d.functional, true)?;
            let gdf = c.rsgdf_cfg.ok_or_else(|| {
                FerricError::General("internal: RS-GDF J without its config".into())
            })?;
            GammaMggaJk::RsGdf {
                aux: f.aux,
                cfg: KRsGdfConfig {
                    gdf: RsGdfConfig {
                        budget_bytes,
                        ..gdf
                    },
                    ..Default::default()
                },
            }
        }
    };
    let cfg =
        ferric_pbc::gamma_mgga::GammaMggaDerivConfig::for_binding(c.max_eri_bytes, budget_bytes);
    let mut out = Derivs::default();
    if want.gradient {
        out.gradient =
            Some(gamma_rks_mgga_gradient_jk(c.cell, c.prep, c.hcfg, c.scf, d, jk, &cfg)?.grad);
    }
    if want.stress {
        let st = gamma_rks_mgga_stress_jk(c.cell, c.prep, c.hcfg, c.scf, d, jk, &cfg)?;
        out.stress = Some(Array2::from_shape_fn((3, 3), |(a, b)| st.sigma[a][b]));
    }
    Ok(out)
}

/// The open-shell Gamma SCAN / r2SCAN / TPSS force / stress (UKS or ROKS, `m`): the
/// SCF routed through the 1x1x1 k-point UKS / ROKS derivatives on the J the SCF
/// ran on, the dense-AFT kernels or the `k = 0` RS-GDF fit rebuilt from the
/// Gamma J's aux basis and config
/// (`ferric_pbc::gamma_mgga::gamma_{uks,roks}_mgga_{gradient,stress}_jk`; the
/// routed Fock guard refuses a J that is not the SCF's). `budget_bytes` as
/// [`gamma_mgga_derivatives`].
fn gamma_open_mgga_derivatives(
    c: &DerivCtx<'_>,
    m: DerivMethod<'_>,
    want: DerivRequest,
    budget_bytes: Option<usize>,
) -> Result<Derivs, FerricError> {
    use ferric_pbc::gamma_mgga::{
        gamma_roks_mgga_gradient_jk, gamma_roks_mgga_stress_jk, gamma_uks_mgga_gradient_jk,
        gamma_uks_mgga_stress_jk,
    };
    let jk = routed_jk(c, budget_bytes)?;
    let cfg =
        ferric_pbc::gamma_mgga::GammaMggaDerivConfig::for_binding(c.max_eri_bytes, budget_bytes);
    let (cell, prep, hcfg, scf) = (c.cell, c.prep, c.hcfg, c.scf);
    let mut out = Derivs::default();
    if want.gradient {
        let g = match m {
            DerivMethod::Uks(d) => gamma_uks_mgga_gradient_jk(cell, prep, hcfg, scf, d, jk, &cfg)?,
            DerivMethod::Roks(d) => {
                gamma_roks_mgga_gradient_jk(cell, prep, hcfg, scf, d, jk, &cfg)?
            }
            _ => unreachable!("open-shell meta-GGA derivatives are routed for UKS / ROKS only"),
        };
        out.gradient = Some(g.grad);
    }
    if want.stress {
        let st = match m {
            DerivMethod::Uks(d) => gamma_uks_mgga_stress_jk(cell, prep, hcfg, scf, d, jk, &cfg)?,
            DerivMethod::Roks(d) => gamma_roks_mgga_stress_jk(cell, prep, hcfg, scf, d, jk, &cfg)?,
            _ => unreachable!("open-shell meta-GGA derivatives are routed for UKS / ROKS only"),
        };
        out.stress = Some(Array2::from_shape_fn((3, 3), |(a, b)| st.sigma[a][b]));
    }
    Ok(out)
}

/// [`gamma_derivatives`] on a [`GammaSystem`] built by [`gamma_system`].
fn system_derivatives(
    s: &PbcSetup,
    sys: &GammaSystem,
    scf: &ScfResult,
    m: DerivMethod<'_>,
) -> Result<Derivs, FerricError> {
    if !s.derivs.any() {
        return Ok(Derivs::default());
    }
    let jk = match &sys.ints {
        GammaInts::Dense(e) => DerivJk::Dense(e),
        GammaInts::RsGdf(g) => DerivJk::Fit(RsGdfGradSource {
            gdf: g,
            aux: s.aux.as_ref().ok_or_else(|| {
                FerricError::General("internal: RS-GDF J/K without an aux basis".into())
            })?,
            aux_jac: None,
        }),
    };
    let ctx = DerivCtx {
        cell: &s.cell,
        prep: &s.prep,
        hcfg: &sys.hcfg,
        hc: &sys.hc,
        jk,
        scf,
        budget_bytes: s.budget_bytes,
        max_eri_bytes: s.max_eri_bytes,
        rsgdf_cfg: s.aux.is_some().then(|| gamma_rsgdf_config(s)),
    };
    gamma_derivatives(&ctx, m, s.derivs)
}

/// numpy view of an optional derivative.
fn opt_array<'py>(py: Python<'py>, a: &Option<Array2<f64>>) -> Option<Bound<'py, PyArray2<f64>>> {
    a.as_ref().map(|m| PyArray2::from_array(py, m))
}

/// Closed-shell Gamma RHF on injected J/K (the `run_rhf_gamma` assembly).
fn inject_rhf<'a>(
    s: &PbcSetup,
    hc: &PeriodicHcore,
    cfg: &RhfConfig,
    j: Box<dyn ferric_scf::fock::JBuilder + 'a>,
    k: Box<dyn ferric_scf::fock::KBuilder + 'a>,
) -> Result<ScfResult, FerricError> {
    let inj = ferric_scf::rhf::PeriodicInjection {
        s: hc.s.clone(),
        h: hc.h.clone(),
        vnn: hc.enn,
        j,
        k,
        xc: None,
    };
    let op = Operator::coulomb();
    // Never read on the injected path; required by the signature.
    let bounds = SchwarzBounds::compute(op, &s.prep)?;
    let ctx = ParallelContext::default();
    ferric_scf::rhf::solve_rhf_injected(&ctx, s.cell.mol(), &s.prep, op, &bounds, cfg, inj)
}

/// Closed-shell Gamma RHF reference on `sys`, required to converge.
fn gamma_rhf_reference(
    s: &PbcSetup,
    sys: &GammaSystem,
    cfg: &RhfConfig,
) -> Result<ScfResult, FerricError> {
    let r = match &sys.ints {
        GammaInts::Dense(e) => inject_rhf(
            s,
            &sys.hc,
            cfg,
            Box::new(e.j_builder()),
            Box::new(e.k_builder()),
        )?,
        GammaInts::RsGdf(g) => inject_rhf(
            s,
            &sys.hc,
            cfg,
            Box::new(g.j_builder()),
            Box::new(g.k_builder()),
        )?,
    };
    if !r.converged {
        return Err(FerricError::Convergence(format!(
            "the Gamma RHF reference did not converge in {} iterations (last E = {})",
            r.iterations, r.energy
        )));
    }
    Ok(r)
}

// ─────────────────────────────────────────── Gamma open-shell results ──

/// Result of `run_uhf_gamma` / `run_rohf_gamma` / `run_uks_gamma` /
/// `run_roks_gamma`. Energies per cell, Hartree.
#[pyclass(frozen)]
#[pyo3(name = "GammaOpenShellResult")]
struct PyGammaOpenShellResult {
    /// `"uhf"`, `"rohf"`, `"uks"` or `"roks"`.
    #[pyo3(get)]
    method: String,
    /// XC functional (KS methods); `None` for UHF/ROHF.
    #[pyo3(get)]
    functional: Option<String>,
    /// Total energy per cell in the requested exxdiv convention.
    #[pyo3(get)]
    energy: f64,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    iterations: usize,
    /// Ewald nuclear repulsion per cell.
    #[pyo3(get)]
    e_nuc: f64,
    /// Gamma-point Madelung constant `v_M` (applied iff exxdiv="ewald").
    #[pyo3(get)]
    madelung: f64,
    #[pyo3(get)]
    exxdiv: String,
    /// `"staged"` / `"direct"` for exxdiv="ewald"; `None` for "none".
    #[pyo3(get)]
    ewald_start: Option<String>,
    /// Energy of the exxdiv="none" first stage of a staged ewald run.
    #[pyo3(get)]
    none_stage_energy: Option<f64>,
    #[pyo3(get)]
    nalpha: usize,
    #[pyo3(get)]
    nbeta: usize,
    /// `<S^2>` with the lattice overlap.
    #[pyo3(get)]
    s2: f64,
    /// Per-spin HOMO-LUMO gaps from the actual occupations (Hartree).
    #[pyo3(get)]
    gap_alpha: Option<f64>,
    #[pyo3(get)]
    gap_beta: Option<f64>,
    /// Whether every per-spin gap is at least the applied Madelung shift
    /// (the Ewald-trap diagnostic).
    #[pyo3(get)]
    gaps_satisfied: bool,
    /// XC energy (KS methods only).
    #[pyo3(get)]
    e_xc: Option<f64>,
    /// Exact-exchange fraction (KS methods only).
    #[pyo3(get)]
    exact_exchange_fraction: Option<f64>,
    /// Periodic XC grid points (KS methods only).
    #[pyo3(get)]
    n_grid_points: Option<usize>,
    /// Electrons integrated on the grid (KS methods only).
    #[pyo3(get)]
    electrons_on_grid: Option<f64>,
    #[pyo3(get)]
    nao: usize,
    #[pyo3(get)]
    jk: String,
    #[pyo3(get)]
    auxbasis: Option<String>,
    scf_data: ScfResult,
    timings_data: PbcTimings,
    gradient_data: Option<Array2<f64>>,
    stress_data: Option<Array2<f64>>,
}

periodic_method_result!(PyGammaOpenShellResult, |r| capability: format!("{}-gamma", r.method), mesh: None);

#[pymethods]
impl PyGammaOpenShellResult {
    #[doc = alias_doc!(energy)]
    #[getter]
    fn total_energy(&self) -> f64 {
        crate::method_result::total_energy_getter(self)
    }
    /// Validation certificate (schema of `RhfResult.certificate`). Periodic
    /// capabilities have no validation-page row, so `grade` is `"ungraded"`;
    /// `approximations` record the J/K route, `exxdiv` and the k-point mesh.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Stage timings and counters (see `timings_dict`).
    #[getter]
    fn timings(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        crate::pbc::timings_dict(py, &self.timings_data)
    }
    /// Analytic nuclear gradient `dE/dR` (natoms x 3, Hartree/Bohr per
    /// cell, rows in the Molecule's atom order) of the final SCF stage;
    /// `None` unless `with_gradient=True`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.gradient_data)
    }
    /// Analytic stress `σ_ab = (1/Ω) dE/dε_ab` (3 x 3, Hartree/Bohr³; strain
    /// of the lattice rows AND the atoms, fixed fractional coordinates;
    /// pressure = -tr(σ)/3). Not symmetrised (a KS grid leaves a grid-error
    /// antisymmetric part). `None` unless `with_stress=True`.
    fn stress<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.stress_data)
    }
    /// Alpha MO energies (Hartree), ascending.
    fn mo_energy_alpha<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.scf_data.eps_alpha.clone())
    }
    /// Beta MO energies, or `None` when the SCF has one MO set (ROHF/ROKS).
    fn mo_energy_beta<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.scf_data
            .eps_beta
            .as_ref()
            .map(|e| PyArray1::from_vec(py, e.clone()))
    }
    /// Total AO density (nao x nao); `tr(D S) = N_e`.
    fn density<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.scf_data.density_total)
    }
    fn __repr__(&self) -> String {
        format!(
            "GammaOpenShellResult(method={:?}, energy={:.10}, s2={:.6}, exxdiv={:?}, \
             converged={})",
            self.method, self.energy, self.s2, self.exxdiv, self.converged
        )
    }
}

/// The common part of every Gamma open-shell driver's result.
struct OpenParts {
    scf: ScfResult,
    none_stage: Option<ScfResult>,
    madelung: f64,
    nocc: (usize, usize),
    s2: f64,
    gaps: SpinGapReport,
    e_xc: Option<f64>,
    a_x: Option<f64>,
    grid: Option<GammaUksGridInfo>,
    /// KS only: the driver's grid / AO-cache / XC stages (else empty).
    ks_timings: PbcTimings,
    /// Analytic forces / stress of the final SCF stage (when requested).
    derivs: Derivs,
}

enum OpenMethod {
    Uhf,
    Rohf,
    Uks(String),
    Roks(String),
}

impl OpenMethod {
    fn name(&self) -> &'static str {
        match self {
            OpenMethod::Uhf => "uhf",
            OpenMethod::Rohf => "rohf",
            OpenMethod::Uks(_) => "uks",
            OpenMethod::Roks(_) => "roks",
        }
    }
    fn functional(&self) -> Option<String> {
        match self {
            OpenMethod::Uks(f) | OpenMethod::Roks(f) => Some(f.clone()),
            _ => None,
        }
    }
    fn kind(&self) -> PbcKind<'_> {
        match self {
            OpenMethod::Uhf => PbcKind::Uhf,
            OpenMethod::Rohf => PbcKind::Rohf,
            OpenMethod::Uks(f) => PbcKind::Uks(f),
            OpenMethod::Roks(f) => PbcKind::Roks(f),
        }
    }
}

struct OpenOpts {
    method: OpenMethod,
    start: EwaldStart,
    scf: RhfConfig,
    grid: PeriodicGridConfig,
}

/// The [`OpenParts`] of a Gamma UKS / ROKS result (the two result types
/// share these field names).
macro_rules! ks_open_parts {
    ($r:expr, $derivs:expr) => {{
        let r = $r;
        OpenParts {
            derivs: $derivs,
            ks_timings: r.timings,
            e_xc: Some(r.e_xc),
            a_x: Some(r.exact_exchange_fraction),
            grid: r.grid,
            scf: r.scf,
            none_stage: r.none_stage,
            madelung: r.madelung,
            nocc: r.nocc,
            s2: r.s2,
            gaps: r.gaps,
        }
    }};
}

/// Gamma UKS / ROKS through the bindings' shared library entries
/// (`gamma_rsh::gamma_uks_any_keep` / `gamma_roks_any_keep`): a
/// range-separated hybrid takes the attenuated K of the k = 0 exchange (dense
/// AFT or RS-GDF); its derivatives are [`gamma_uks_rsh_derivs`] /
/// [`gamma_roks_rsh_derivs`] on that exchange (the unvalidated functionals
/// were refused up front).
fn run_open_ks(s: &PbcSetup, sys: &GammaSystem, o: &OpenOpts) -> Result<OpenParts, FerricError> {
    match &o.method {
        OpenMethod::Uks(f) => run_open_uks(s, sys, o, f),
        _ => run_open_roks(s, sys, o, &o.method.functional().unwrap_or_default()),
    }
}

/// The UKS branch of [`run_open_ks`].
fn run_open_uks(
    s: &PbcSetup,
    sys: &GammaSystem,
    o: &OpenOpts,
    f: &str,
) -> Result<OpenParts, FerricError> {
    let (ints, aux, sizing) = (sys.ints.scf(), s.aux.as_ref(), s.rsh_sizing());
    let mut cfg = GammaUksConfig::new(f);
    (cfg.grid, cfg.exxdiv, cfg.ewald_start) = (o.grid.clone(), s.exx, o.start);
    cfg.scf = o.scf.clone();
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_uks_any_keep(
        &s.cell, &s.prep, &sys.hc, ints, aux, sizing, &cfg,
    )?;
    let derivs = match &rsh_k {
        Some(ex) => gamma_uks_rsh_derivs(s, sys, &r.scf, &cfg, ex)?,
        None => system_derivatives(s, sys, &r.scf, DerivMethod::Uks(&cfg))?,
    };
    Ok(ks_open_parts!(r, derivs))
}

/// The ROKS branch of [`run_open_ks`].
fn run_open_roks(
    s: &PbcSetup,
    sys: &GammaSystem,
    o: &OpenOpts,
    f: &str,
) -> Result<OpenParts, FerricError> {
    let (ints, aux, sizing) = (sys.ints.scf(), s.aux.as_ref(), s.rsh_sizing());
    let mut cfg = GammaRoksConfig::new(f);
    (cfg.grid, cfg.exxdiv, cfg.ewald_start) = (o.grid.clone(), s.exx, o.start);
    cfg.scf = o.scf.clone();
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_roks_any_keep(
        &s.cell, &s.prep, &sys.hc, ints, aux, sizing, &cfg,
    )?;
    let derivs = match &rsh_k {
        Some(ex) => gamma_roks_rsh_derivs(s, sys, &r.scf, &cfg, ex)?,
        None => system_derivatives(s, sys, &r.scf, DerivMethod::Roks(&cfg))?,
    };
    Ok(ks_open_parts!(r, derivs))
}

/// The derivative budget of a routed Gamma range-separated derivative: the
/// setup's budget minus the kept exchange `ex` and the SCF's own J/K
/// (`sys.ints`), both alive beside the k-point workspace
/// (`ferric_pbc::gamma_rsh::derivative_budget`).
fn routed_budget(
    s: &PbcSetup,
    sys: &GammaSystem,
    ex: &ferric_pbc::gamma_rsh::GammaRshExchange,
) -> Option<usize> {
    Some(ferric_pbc::gamma_rsh::derivative_budget(
        s.budget_bytes,
        ex,
        sys.ints.resident_bytes(),
    ))
}

/// The gradient config of a routed Gamma range-separated derivative.
fn routed_kgrad(
    s: &PbcSetup,
    sys: &GammaSystem,
    ex: &ferric_pbc::gamma_rsh::GammaRshExchange,
) -> KGradConfig {
    KGradConfig {
        budget_bytes: routed_budget(s, sys, ex),
        ..Default::default()
    }
}

/// Open-shell Gamma UKS force / stress of a range-separated hybrid
/// (`ferric_pbc::gamma_rsh::gamma_uks_rsh_gradient` / `_stress`): the 1x1x1
/// k-point UKS derivative on the exchange the SCF ran on (dense AFT or
/// RS-GDF; the library's routed Fock guard re-checks the Gamma J).
fn gamma_uks_rsh_derivs(
    s: &PbcSetup,
    sys: &GammaSystem,
    scf: &ScfResult,
    cfg: &GammaUksConfig,
    ex: &ferric_pbc::gamma_rsh::GammaRshExchange,
) -> Result<Derivs, FerricError> {
    use ferric_pbc::gamma_rsh::{gamma_uks_rsh_gradient, gamma_uks_rsh_stress};
    let mut out = Derivs::default();
    if s.derivs.gradient {
        let g = gamma_uks_rsh_gradient(
            &s.cell,
            &s.prep,
            &sys.hcfg,
            scf,
            cfg,
            ex,
            &routed_kgrad(s, sys, ex),
        )?;
        out.gradient = Some(g.grad);
    }
    if s.derivs.stress {
        let scfg = KStressConfig {
            budget_bytes: routed_budget(s, sys, ex),
            ..Default::default()
        };
        let st = gamma_uks_rsh_stress(&s.cell, &s.prep, &sys.hcfg, scf, cfg, ex, &scfg)?;
        out.stress = Some(Array2::from_shape_fn((3, 3), |(a, b)| st.sigma[a][b]));
    }
    Ok(out)
}

/// Restricted-open-shell Gamma ROKS force / stress of a range-separated
/// hybrid (`ferric_pbc::gamma_rsh::gamma_roks_rsh_gradient` / `_stress`): the
/// 1x1x1 k-point ROKS derivative on the exchange the SCF ran on (dense AFT or
/// RS-GDF; the library's routed Fock guard re-checks the Gamma J).
fn gamma_roks_rsh_derivs(
    s: &PbcSetup,
    sys: &GammaSystem,
    scf: &ScfResult,
    cfg: &GammaRoksConfig,
    ex: &ferric_pbc::gamma_rsh::GammaRshExchange,
) -> Result<Derivs, FerricError> {
    let mut out = Derivs::default();
    if s.derivs.gradient {
        let g = ferric_pbc::gamma_rsh::gamma_roks_rsh_gradient(
            &s.cell,
            &s.prep,
            &sys.hcfg,
            scf,
            cfg,
            ex,
            &routed_kgrad(s, sys, ex),
        )?;
        out.gradient = Some(g.grad);
    }
    if s.derivs.stress {
        let scfg = KStressConfig {
            budget_bytes: routed_budget(s, sys, ex),
            ..Default::default()
        };
        let st = ferric_pbc::gamma_rsh::gamma_roks_rsh_stress(
            &s.cell, &s.prep, &sys.hcfg, scf, cfg, ex, &scfg,
        )?;
        out.stress = Some(Array2::from_shape_fn((3, 3), |(a, b)| st.sigma[a][b]));
    }
    Ok(out)
}

fn run_open_hf(s: &PbcSetup, sys: &GammaSystem, o: &OpenOpts) -> Result<OpenParts, FerricError> {
    let ints = sys.ints.scf();
    let (scf, none_stage, madelung, nocc, s2, gaps, derivs) = match o.method {
        OpenMethod::Uhf => {
            let cfg = GammaUhfConfig {
                exxdiv: s.exx,
                ewald_start: o.start,
                scf: o.scf.clone(),
                initial_mos: None,
            };
            let r = gamma_uhf(&s.cell, &s.prep, &sys.hc, ints, &cfg)?;
            let d = system_derivatives(s, sys, &r.scf, DerivMethod::Uhf(s.exx))?;
            (r.scf, r.none_stage, r.madelung, r.nocc, r.s2, r.gaps, d)
        }
        _ => {
            let cfg = GammaRohfConfig {
                exxdiv: s.exx,
                ewald_start: o.start,
                scf: o.scf.clone(),
                initial_mos: None,
                solver: Default::default(),
            };
            let r = gamma_rohf(&s.cell, &s.prep, &sys.hc, ints, &cfg)?;
            let d = system_derivatives(s, sys, &r.scf, DerivMethod::Rohf(s.exx))?;
            (r.scf, r.none_stage, r.madelung, r.nocc, r.s2, r.gaps, d)
        }
    };
    Ok(OpenParts {
        scf,
        none_stage,
        madelung,
        nocc,
        s2,
        gaps,
        e_xc: None,
        a_x: None,
        grid: None,
        ks_timings: PbcTimings::default(),
        derivs,
    })
}

fn open_shell_driver(
    s: &PbcSetup,
    o: &OpenOpts,
) -> Result<(OpenParts, f64, PbcTimings), FerricError> {
    let total = StageClock::start();
    let sys = gamma_system(s)?;
    let parts = match o.method {
        OpenMethod::Uhf | OpenMethod::Rohf => run_open_hf(s, &sys, o)?,
        OpenMethod::Uks(_) | OpenMethod::Roks(_) => run_open_ks(s, &sys, o)?,
    };
    let t = sys.timings(&[&parts.ks_timings], &total);
    Ok((parts, sys.hc.enn, t))
}

/// Shared body of the four Gamma open-shell bindings.
fn run_open_shell(
    py: Python<'_>,
    s: PbcSetup,
    o: OpenOpts,
    ewald_start: Option<String>,
) -> PyResult<PyGammaOpenShellResult> {
    match &o.method {
        OpenMethod::Uks(f) | OpenMethod::Roks(f) => gamma_rks_preflight(&s, f)?,
        _ => gamma_dense_preflight(&s, false)?,
    }
    let (p, e_nuc, timings_data) = py
        .detach(|| open_shell_driver(&s, &o))
        .map_err(pbc_err(s.fname))?;
    Ok(PyGammaOpenShellResult {
        method: o.method.name().into(),
        functional: o.method.functional(),
        energy: p.scf.energy,
        converged: p.scf.converged,
        iterations: p.scf.iterations,
        e_nuc,
        madelung: p.madelung,
        exxdiv: exx_name(s.exx),
        ewald_start,
        none_stage_energy: p.none_stage.as_ref().map(|r| r.energy),
        nalpha: p.nocc.0,
        nbeta: p.nocc.1,
        s2: p.s2,
        gap_alpha: p.gaps.gap_alpha,
        gap_beta: p.gaps.gap_beta,
        gaps_satisfied: p.gaps.satisfied(),
        e_xc: p.e_xc,
        exact_exchange_fraction: p.a_x,
        n_grid_points: p.grid.as_ref().map(|g| g.n_grid_points),
        electrons_on_grid: p.grid.as_ref().map(|g| g.electrons_on_grid),
        nao: s.prep.nbasis(),
        jk: s.jk_name(),
        auxbasis: s.aux_name.clone(),
        scf_data: p.scf,
        timings_data,
        gradient_data: p.derivs.gradient,
        stress_data: p.derivs.stress,
    })
}

/// Shared body of the four Gamma open-shell bindings: [`gamma_scf_prep`],
/// then [`run_open_shell`].
fn gamma_open_entry(
    py: Python<'_>,
    a: &PbcArgs<'_, '_>,
    kw: ScfKw<'_, '_>,
    sr_column_rotation: Option<bool>,
    scf: RhfConfig,
) -> PyResult<PyGammaOpenShellResult> {
    let method = a.open_method()?;
    let p = gamma_scf_prep(a, &kw, sr_column_rotation)?;
    let o = OpenOpts {
        method,
        start: p.start,
        scf,
        grid: p.grid,
    };
    run_open_shell(py, p.s, o, p.start_name)
}

/// Gamma-point periodic **UHF** (spin state from the Molecule's
/// multiplicity). Same cell/J-K/units/strictness contract as
/// `run_rhf_gamma` (lattice rows in Å, omega in Å⁻¹, jk "dense"|"rsgdf",
/// auxbasis/memory_budget_gb only with rsgdf, max_eri_gb only with dense,
/// `range_split` = the opt-in RS-GDF range split on an rsgdf run:
/// None/False off, True lambda 1, a number > 0 = lambda; a ValueError with
/// jk="dense". With `with_gradient` / `with_stress` it is differentiated
/// along the split partition on every Gamma route (RHF, UHF, RKS, UKS: force
/// and stress; ROHF, ROKS: force and stress, the latter the routed 1x1x1
/// k-point stress on the SCF's own fit) for any lambda and any non-meta-GGA
/// functional and the pure meta-GGAs SCAN / r2SCAN / TPSS (a hybrid meta-GGA
/// with a split is a ValueError: no anchor; the library gate is
/// `ferric_pbc::rsgdf::split_gate`). Every Gamma binding below shares the
/// `range_split` contract.
///
/// `ewald_start` ("staged" | "direct"; exxdiv="ewald" only — passing it with
/// "none" is a ValueError). Default "staged": converge with exxdiv="none",
/// then continue with ewald from those MOs (avoids the Gamma Ewald trap,
/// where a direct ewald SCF from the core guess lands in a hole state).
/// The result reports the per-spin gaps against the applied Madelung shift
/// (`gaps_satisfied`).
///
/// Hard errors (ValueError): charged cell, incompatible electron
/// count / multiplicity, and every refusal of the Rust driver.
///
/// `with_gradient` / `with_stress` (default False): after the SCF, compute
/// the analytic Gamma-point nuclear gradient (`result.gradient()`, natoms x 3,
/// dE/dR in Hartree/Bohr per cell, the molecular `gradient()` convention)
/// and/or stress (`result.stress()`, 3 x 3 σ = (1/Ω) dE/dε in Hartree/Bohr³)
/// of the energy the result reports, on the SAME J/K (dense AFT, or RS-GDF
/// built with its gradient pieces). Each is `None` when not requested. The
/// SCF must converge (a derivative at a non-stationary density is refused).
///
/// Validated (tests/test_pbc_bindings.py vs crates/ferric-pbc/tests/pbc_uhf.rs):
/// H atom / STO-3G (PySCF digits), a = 4 Bohr cube, PySCF 2.13 pbc.scf.UHF
/// AFTDF: E = -0.402177788224 (none) / -0.756839973159 (ewald), <S^2> 0.75.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, exxdiv="ewald", ewald_start=None, omega=None,
    max_eri_gb=None, max_iter=200, density_conv=1e-10, jk="dense",
    auxbasis=None, memory_budget_gb=None, with_gradient=false, with_stress=false,
    range_split=None,
    gdf_omega=None, sr_column_rotation=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_uhf_gamma(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    exxdiv: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    density_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    sr_column_rotation: Option<bool>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyGammaOpenShellResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_uhf_gamma",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_uhf_gamma", kind = PbcKind::Uhf;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: None,
    };
    gamma_open_entry(
        py,
        &a,
        kw,
        sr_column_rotation,
        gamma_scf_config(max_iter, density_conv),
    )
}

/// Gamma-point periodic **ROHF** (Guest-Saunders Roothaan coupling on one
/// MO set). Same contract as `run_uhf_gamma` (ewald_start, jk, units,
/// strictness, with_gradient/with_stress); `with_stress=True` with jk="rsgdf"
/// is the routed 1x1x1 k-point ROHF stress on the SCF's own fit
/// (`ferric_pbc::gamma_mgga::gamma_rohf_stress_jk`; the native ROHF stress
/// exists on the dense AFT J/K only).
///
/// KNOWN LIMITATION: ferric's DIIS ROHF does not converge on the periodic
/// triclinic 4H s+p triplet (the Rust suite's `pbc_rohf.rs` case is
/// `#[ignore]`d; PySCF converges there to -0.581222768976). A non-converged
/// SCF stage is an error, never a silently returned energy. ROKS through the
/// same injected path converges and matches its pins.
///
/// Validated: for one electron (H atom, a = 4 Bohr, STO-3G PySCF digits)
/// ROHF == UHF == the PySCF pins -0.402177788224 / -0.756839973159.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, exxdiv="ewald", ewald_start=None, omega=None,
    max_eri_gb=None, max_iter=200, density_conv=1e-10, jk="dense",
    auxbasis=None, memory_budget_gb=None, with_gradient=false, with_stress=false,
    range_split=None,
    gdf_omega=None, sr_column_rotation=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_rohf_gamma(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    exxdiv: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    density_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    sr_column_rotation: Option<bool>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyGammaOpenShellResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_rohf_gamma",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_rohf_gamma", kind = PbcKind::Rohf;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: None,
    };
    gamma_open_entry(
        py,
        &a,
        kw,
        sr_column_rotation,
        gamma_scf_config(max_iter, density_conv),
    )
}

/// The Gamma UKS / ROKS (`restricted_open`) request gate, before any integral
/// is built (`pbc_setup` builds none): the library request gate (the
/// validated RSH force and stress, the SCAN / r2SCAN / TPSS energy, force and
/// stress on either J, and the SCAN0 / TPSSh / LC-TMLYP hybrids since #731) and
/// the meta-GGA J/K gate (the LC-TMLYP hybrid is dense-AFT only).
fn check_gamma_open_ks(s: &PbcSetup, functional: &str, restricted_open: bool) -> PyResult<()> {
    use ferric_pbc::dft::check_gamma_uks_request;
    use ferric_pbc::dft::{check_gamma_open_mgga_jk, check_gamma_roks_request};
    let kinds = s.derivs.kinds();
    let (gate, route) = if restricted_open {
        (check_gamma_roks_request(functional, &kinds), "ROKS")
    } else {
        (check_gamma_uks_request(functional, &kinds), "UKS")
    };
    gate.and_then(|()| check_gamma_open_mgga_jk(functional, route, s.aux.is_some()))
        .map_err(|e| val_err(format!("{}: functional {functional:?}: {e}", s.fname)))
}

/// Gamma-point periodic **UKS**. `functional`: LDA/GGA/global hybrids
/// (e.g. "LDA", "PBE", "PBE0") and range-separated (CAM) GGA hybrids (any
/// libxc one is accepted; "HSE06" and "HYB_GGA_XC_CAM_B3LYP" are pinned,
/// open-shell "HYB_GGA_XC_WB97X" is accepted, not pinned: J from the Gamma
/// J/K, the attenuated K per spin from the k = 0 point of the k-point
/// range-separated exchange, dense AFT or an RS-GDF fit on `auxbasis`;
/// `with_gradient` / `with_stress` run for HSE06 / CAM-B3LYP on either J/K
/// (`ferric_pbc::gamma_rsh::gamma_uks_rsh_gradient` / `_stress`, the 1x1x1
/// k-point UKS force and stress on the SCF's own exchange); either for
/// another range-separated hybrid is a ValueError (`range_split` partitions
/// the exchange's full-Coulomb fit, as it does the Gamma J);
/// `exact_exchange_fraction` is the short-range `c_sr`,
/// `madelung` the mixed constant). The pure meta-GGAs SCAN / r2SCAN / TPSS run as an
/// ENERGY on either `jk` (`ferric_pbc::dft::gamma_uks`, per-spin tau) and with
/// `with_gradient` / `with_stress` (`ferric_pbc::gamma_mgga::gamma_uks_mgga_
/// {gradient,stress}_jk`, the 1x1x1 k-point UKS force and stress on the Gamma
/// SCF, on the dense-AFT J or, with `jk="rsgdf"`, the `k = 0` RS-GDF fit
/// rebuilt from the Gamma J's aux basis and config); the SCAN0 / TPSSh hybrids
/// run with the same energy, `with_gradient` and `with_stress` on either J
/// (#731: the per-spin `a K[D_sigma]` exchange derivative of the global hybrid
/// with the per-spin tau terms); the range-separated LC-TMLYP runs with energy,
/// `with_gradient` and `with_stress` on `jk="dense"` only (`jk="rsgdf"` is a
/// ValueError); any other meta-GGA (a raw component such as MGGA_X_TPSS) is a
/// ValueError;
/// VV10 and double hybrids are refused. Grid: Treutler-Ahlrichs `n_radial` x
/// Lebedev `n_angular` per atom with SSF partitioning over periodic images.
/// By default (`neighbour_cutoff=None`) every point uses the images that affect
/// its weight, so the weights are those of the infinite crystal and the energy
/// is smooth in the atoms and the cell. A `neighbour_cutoff` (Å) keeps only
/// the images within it: the energy then jumps as an image crosses it.
/// `neighbour_switch` W (Å, default 0.0 = no taper, issue
/// #495) tapers each image atom's presence to zero over the last W before
/// the cutoff, so the energy stays continuous as images cross it; the force
/// and stress carry the taper's derivative. With W > 0 the automatic cutoff
/// is max(10 Bohr, covering-radius bound) + W and an explicit one must exceed the covering bound by W
/// (`ferric_pbc::dft::PeriodicGridConfig::neighbour_switch`); a negative or
/// non-finite W is a ValueError. Every KS binding (`run_rks_gamma`,
/// `run_roks_gamma`, `run_rks_kpts`, `run_uks_kpts`, `run_roks_kpts`) takes
/// it with this contract. Otherwise the `run_uhf_gamma` contract
/// (ewald_start, jk, units).
///
/// Validated vs crates/ferric-pbc/tests/pbc_uks.rs: H atom, a = 4 Bohr,
/// STO-3G PySCF digits, SSF 75x302 D = 10 Bohr, ewald: LDA -0.667583328116.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, functional, exxdiv="ewald", ewald_start=None,
    omega=None, max_eri_gb=None, max_iter=200, density_conv=1e-10, jk="dense",
    auxbasis=None, memory_budget_gb=None, n_radial=75, n_angular=302,
    neighbour_cutoff=None, with_gradient=false, with_stress=false,
    range_split=None,
    gdf_omega=None, sr_column_rotation=None,
    neighbour_switch=0.0, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_uks_gamma(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    functional: &str,
    exxdiv: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    density_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    sr_column_rotation: Option<bool>,
    neighbour_switch: f64,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyGammaOpenShellResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_uks_gamma",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_uks_gamma", kind = PbcKind::Uks(functional);
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: Some(GridKw {
            n_radial,
            n_angular,
            neighbour_cutoff,
            neighbour_switch,
        }),
    };
    gamma_open_entry(
        py,
        &a,
        kw,
        sr_column_rotation,
        gamma_scf_config(max_iter, density_conv),
    )
}

/// Gamma-point periodic **ROKS** (spin-polarized XC, Roothaan coupling on
/// one MO set). Same functional/grid contract as `run_uks_gamma`, range-
/// separated hybrids included (`ferric_pbc::gamma_rsh::gamma_roks_any_keep`):
/// their `with_gradient` runs for HSE06 / CAM-B3LYP on either J/K
/// (`ferric_pbc::gamma_rsh::gamma_roks_rsh_gradient`, the 1x1x1 k-point ROKS
/// force on the SCF's own exchange), and so does their `with_stress`
/// (`ferric_pbc::gamma_rsh::gamma_roks_rsh_stress`, the 1x1x1 k-point ROKS
/// stress on the SCF's own exchange, dense AFT or RS-GDF), and SCAN / r2SCAN /
/// TPSS's (the routed 1x1x1 k-point ROKS stress); so does the plain
/// (LDA / GGA / global-hybrid) ROKS `with_stress=True` with jk="rsgdf"
/// (`ferric_pbc::gamma_mgga::gamma_roks_stress_jk`, as for ROHF: the native
/// stress has no RS-GDF entry, the routed one rebuilds the `k = 0` fit).
///
/// KNOWN LIMITATION (shared with `run_rohf_gamma`): the zero-XC ROHF limit
/// does not converge on the triclinic 4H s+p triplet; ROKS with a real
/// functional converges there (pinned in crates/ferric-pbc/tests/pbc_rohf.rs).
///
/// Validated: for one electron ROKS == UKS (H atom, a = 4 Bohr, SSF 75x302,
/// LDA -0.667583328116).
///
/// The pure meta-GGAs SCAN / r2SCAN / TPSS run as an ENERGY on either `jk`
/// (`ferric_pbc::rohf::gamma_roks`, DIIS solver) and with `with_gradient` /
/// `with_stress` (`ferric_pbc::gamma_mgga::gamma_roks_mgga_{gradient,stress}_jk`,
/// the 1x1x1 k-point ROKS force and stress on the Gamma SCF, on the SCF's own
/// J: the dense-AFT kernels or the rebuilt `k = 0` RS-GDF fit); the SCAN0 / TPSSh
/// hybrids run with the same energy, `with_gradient` and `with_stress` on either
/// J (#731) and LC-TMLYP on `jk="dense"` only (`jk="rsgdf"` is a ValueError);
/// any other meta-GGA (a raw component such as MGGA_X_TPSS) is a ValueError.
///
/// `max_iter=None` takes the `GammaRoksConfig::new` default: 600 with a
/// 0.05 Ha ramped level shift for a hybrid (a > 0, a DIIS robustness default
/// that vanishes at convergence), 200 and no shift otherwise. An explicit
/// `max_iter` overrides only the iteration cap.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, functional, exxdiv="ewald", ewald_start=None,
    omega=None, max_eri_gb=None, max_iter=None, density_conv=1e-10, jk="dense",
    auxbasis=None, memory_budget_gb=None, n_radial=75, n_angular=302,
    neighbour_cutoff=None, with_gradient=false, with_stress=false,
    range_split=None,
    gdf_omega=None, sr_column_rotation=None,
    neighbour_switch=0.0, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_roks_gamma(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    functional: &str,
    exxdiv: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: Option<usize>,
    density_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    sr_column_rotation: Option<bool>,
    neighbour_switch: f64,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyGammaOpenShellResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_roks_gamma",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_roks_gamma", kind = PbcKind::Roks(functional);
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: Some(GridKw {
            n_radial,
            n_angular,
            neighbour_cutoff,
            neighbour_switch,
        }),
    };
    gamma_open_entry(
        py,
        &a,
        kw,
        sr_column_rotation,
        roks_scf_config(functional, max_iter, density_conv),
    )
}

// ─────────────────────────────────────────────────────────── Gamma RKS ──

/// Result of `run_rks_gamma`. Energies per cell, Hartree.
#[pyclass(frozen)]
#[pyo3(name = "GammaRksResult")]
struct PyGammaRksResult {
    #[pyo3(get)]
    functional: String,
    #[pyo3(get)]
    energy: f64,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    e_nuc: f64,
    #[pyo3(get)]
    madelung: f64,
    #[pyo3(get)]
    exxdiv: String,
    #[pyo3(get)]
    e_xc: f64,
    #[pyo3(get)]
    exact_exchange_fraction: f64,
    #[pyo3(get)]
    n_grid_points: usize,
    /// Neighbour cutoff actually used (Å).
    #[pyo3(get)]
    neighbour_cutoff: f64,
    #[pyo3(get)]
    electrons_on_grid: f64,
    #[pyo3(get)]
    nao: usize,
    #[pyo3(get)]
    jk: String,
    #[pyo3(get)]
    auxbasis: Option<String>,
    scf_data: ScfResult,
    timings_data: PbcTimings,
    gradient_data: Option<Array2<f64>>,
    stress_data: Option<Array2<f64>>,
}

periodic_method_result!(PyGammaRksResult, |r| capability: "rks-gamma", mesh: None);

#[pymethods]
impl PyGammaRksResult {
    #[doc = alias_doc!(energy)]
    #[getter]
    fn total_energy(&self) -> f64 {
        crate::method_result::total_energy_getter(self)
    }
    /// Validation certificate (schema of `RhfResult.certificate`). Periodic
    /// capabilities have no validation-page row, so `grade` is `"ungraded"`;
    /// `approximations` record the J/K route, `exxdiv` and the k-point mesh.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Stage timings and counters (see `timings_dict`).
    #[getter]
    fn timings(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        crate::pbc::timings_dict(py, &self.timings_data)
    }
    /// Analytic nuclear gradient `dE/dR` (natoms x 3, Hartree/Bohr per
    /// cell); `None` unless `with_gradient=True`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.gradient_data)
    }
    /// Analytic stress `σ = (1/Ω) dE/dε` (3 x 3, Hartree/Bohr³, not
    /// symmetrised); `None` unless `with_stress=True`.
    fn stress<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.stress_data)
    }
    /// MO energies (Hartree), ascending.
    fn mo_energy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.scf_data.eps_alpha.clone())
    }
    /// Total AO density (nao x nao).
    fn density<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.scf_data.density_total)
    }
    fn __repr__(&self) -> String {
        format!(
            "GammaRksResult(functional={:?}, energy={:.10}, exxdiv={:?}, converged={})",
            self.functional, self.energy, self.exxdiv, self.converged
        )
    }
}

/// Gamma RKS on `sys` and its requested derivatives: a range-separated hybrid
/// takes the attenuated K of the k = 0 exchange (and, for a force or stress,
/// [`gamma_rsh_derivatives`] on that exchange), any other functional the
/// plain Gamma K.
fn gamma_rks_for(
    s: &PbcSetup,
    sys: &GammaSystem,
    cfg: &GammaRksConfig,
) -> Result<(ferric_pbc::GammaRksResult, Derivs), FerricError> {
    let (ints, aux, sizing) = (sys.ints.scf(), s.aux.as_ref(), s.rsh_sizing());
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_rks_any_keep(
        &s.cell, &s.prep, &sys.hc, ints, aux, sizing, cfg,
    )?;
    let derivs = match &rsh_k {
        Some(ex) => gamma_rsh_derivatives(s, sys, &r.scf, cfg, ex)?,
        None => system_derivatives(s, sys, &r.scf, DerivMethod::Rks(cfg))?,
    };
    Ok((r, derivs))
}

fn rks_driver(
    s: &PbcSetup,
    functional: &str,
    grid: PeriodicGridConfig,
    scf: RhfConfig,
) -> Result<(ferric_pbc::GammaRksResult, Derivs, f64, PbcTimings), FerricError> {
    let total = StageClock::start();
    let sys = gamma_system(s)?;
    let mut cfg = GammaRksConfig::new(functional);
    (cfg.grid, cfg.exxdiv, cfg.scf) = (grid, s.exx, scf);
    let (r, derivs) = gamma_rks_for(s, &sys, &cfg)?;
    let t = sys.timings(&[&r.timings], &total);
    Ok((r, derivs, sys.hc.enn, t))
}

/// Closed-shell Gamma RKS force / stress of a range-separated hybrid
/// (`ferric_pbc::gamma_rsh::gamma_rks_rsh_gradient` / `_stress`): the 1x1x1
/// k-point derivative on the exchange the SCF ran on (dense AFT or RS-GDF;
/// the library's routed Fock guard re-checks the Gamma J).
fn gamma_rsh_derivatives(
    s: &PbcSetup,
    sys: &GammaSystem,
    scf: &ScfResult,
    cfg: &GammaRksConfig,
    ex: &ferric_pbc::gamma_rsh::GammaRshExchange,
) -> Result<Derivs, FerricError> {
    use ferric_pbc::gamma_rsh::{gamma_rks_rsh_gradient, gamma_rks_rsh_stress};
    let mut out = Derivs::default();
    if s.derivs.gradient {
        let gcfg = routed_kgrad(s, sys, ex);
        let g = gamma_rks_rsh_gradient(&s.cell, &s.prep, &sys.hcfg, scf, cfg, ex, &gcfg)?;
        out.gradient = Some(g.grad);
    }
    if s.derivs.stress {
        let scfg = KStressConfig {
            budget_bytes: routed_budget(s, sys, ex),
            ..Default::default()
        };
        let st = gamma_rks_rsh_stress(&s.cell, &s.prep, &sys.hcfg, scf, cfg, ex, &scfg)?;
        out.stress = Some(Array2::from_shape_fn((3, 3), |(a, b)| st.sigma[a][b]));
    }
    Ok(out)
}

/// Closed-shell Gamma-point periodic **RKS**. Functional and grid contract
/// as `run_uks_gamma` (no ewald_start: RKS runs one SCF in the requested
/// exxdiv); cell/J-K/units/strictness as `run_rhf_gamma`. An open shell or
/// odd electron count is a ValueError (use `run_uks_gamma`).
///
/// `with_gradient` / `with_stress` (default False): after the SCF, compute
/// the analytic Gamma-point nuclear gradient (`result.gradient()`, natoms x 3,
/// dE/dR in Hartree/Bohr per cell, the molecular `gradient()` convention)
/// and/or stress (`result.stress()`, 3 x 3 σ = (1/Ω) dE/dε in Hartree/Bohr³)
/// of the energy the result reports, on the SAME J/K (dense AFT, or RS-GDF
/// built with its gradient pieces). Each is `None` when not requested. The
/// SCF must converge (a derivative at a non-stationary density is refused).
///
/// Meta-GGA: only the pure SCAN / r2SCAN / TPSS and the global hybrids
/// SCAN0 / TPSSh (energy, with_gradient and with_stress), the
/// range-separated LC-TMLYP (energy, with_gradient and with_stress, #731, through
/// `ferric_pbc::gamma_rsh`; open shell through `run_uks_gamma` /
/// `run_roks_gamma` on the dense-AFT J/K) and, as ENERGIES only, M06-2X and
/// r2SCAN0 (PySCF-pinned, #731). The derivatives route
/// the Gamma SCF through the 1x1x1 k-point force / stress
/// (`ferric_pbc::gamma_mgga`) on the J the SCF ran on: the dense-AFT J, or
/// (jk="rsgdf") the `k = 0` RS-GDF fit rebuilt from
/// the Gamma J's aux basis and config (the SCAN0 / TPSSh `a * K` is that fit's
/// K, closed and open shell, #731). On
/// jk="dense" the extra 1x1x1 kernels (32 nao^4 bytes) count against
/// `max_eri_gb`; the routed J/K and hcore stay resident and are charged to the
/// derivative memory budget.
///
/// Range-separated hybrids (HSE06, CAM-B3LYP, wB97X): J from the Gamma J/K,
/// the attenuated K from the k = 0 point of the k-point range-separated
/// exchange (dense AFT or an RS-GDF fit on `auxbasis`). `with_gradient` /
/// `with_stress` (HSE06, CAM-B3LYP) run on either J/K
/// (`ferric_pbc::gamma_rsh::gamma_rks_rsh_gradient` / `_stress`: the 1x1x1
/// k-point force and stress on the SCF's own exchange; another
/// range-separated hybrid is a ValueError). `range_split` with an RSH
/// functional partitions the full-Coulomb fit of the exchange as it does the
/// Gamma J (the attenuated erf fit has no short-range sum), and the
/// result's `exact_exchange_fraction` is the short-range `c_sr`, `madelung`
/// the mixed `c_sr v_M + (c_lr - c_sr) v_M^LR(omega)` constant. wB97X-V stays
/// refused (VV10).
///
/// Validated vs crates/ferric-pbc/tests/pbc_rks.rs: H2 / STO-3G (PySCF
/// digits), a = 4 Bohr, SSF 75x302 D = 10 Bohr, ewald: LDA -1.521871150768,
/// 36234 grid points.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, functional, exxdiv="ewald", omega=None,
    max_eri_gb=None, max_iter=200, density_conv=1e-10, jk="dense",
    auxbasis=None, memory_budget_gb=None, n_radial=75, n_angular=302,
    neighbour_cutoff=None, with_gradient=false, with_stress=false,
    range_split=None,
    gdf_omega=None, sr_column_rotation=None,
    neighbour_switch=0.0, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_rks_gamma(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    functional: &str,
    exxdiv: &str,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    density_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    sr_column_rotation: Option<bool>,
    neighbour_switch: f64,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyGammaRksResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_rks_gamma",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let fname = "run_rks_gamma";
    let a = pbc_args!(
        fname, kind = PbcKind::Rks(functional);
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start: None,
        with_gradient,
        with_stress,
        range_split,
        grid: Some(GridKw {
            n_radial,
            n_angular,
            neighbour_cutoff,
            neighbour_switch,
        }),
    };
    let ScfPrep { s, grid, .. } = gamma_scf_prep(&a, &kw, sr_column_rotation)?;
    gamma_rks_preflight(&s, functional)?;
    let scf = gamma_scf_config(max_iter, density_conv);
    let (r, derivs, e_nuc, timings_data) = py
        .detach(|| rks_driver(&s, functional, grid, scf))
        .map_err(pbc_err(fname))?;
    Ok(PyGammaRksResult {
        functional: functional.to_string(),
        energy: r.scf.energy,
        converged: r.scf.converged,
        iterations: r.scf.iterations,
        e_nuc,
        madelung: r.madelung,
        exxdiv: exx_name(s.exx),
        e_xc: r.e_xc,
        exact_exchange_fraction: r.exact_exchange_fraction,
        n_grid_points: r.n_grid_points,
        neighbour_cutoff: r.neighbour_cutoff / ANGSTROM_TO_BOHR,
        electrons_on_grid: r.electrons_on_grid,
        nao: s.prep.nbasis(),
        jk: s.jk_name(),
        auxbasis: s.aux_name.clone(),
        scf_data: r.scf,
        timings_data,
        gradient_data: derivs.gradient,
        stress_data: derivs.stress,
    })
}

// ─────────────────────────────────────────────── Gamma MP2 / dRPA ──

/// Result of `run_mp2_gamma` / `run_drpa_gamma` (SCF + correlation).
#[pyclass(frozen)]
#[pyo3(name = "GammaCorrelationResult")]
struct PyGammaCorrelationResult {
    /// `"mp2"` or `"drpa"`.
    #[pyo3(get)]
    method: String,
    /// `e_scf + correlation_energy` (the RHF energy is the reference's own:
    /// it carries `-v_M N_e / 2` under exxdiv="ewald").
    #[pyo3(get)]
    energy: f64,
    /// The RHF reference energy per cell.
    #[pyo3(get)]
    e_scf: f64,
    #[pyo3(get)]
    correlation_energy: f64,
    /// MP2 opposite-/same-spin split (`None` for dRPA).
    #[pyo3(get)]
    e_os: Option<f64>,
    #[pyo3(get)]
    e_ss: Option<f64>,
    /// Whether the RHF reference converged (always true: a non-converged
    /// reference is an error).
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    madelung: f64,
    /// Shift added to every active occupied energy (0, -v_M or +v_M).
    #[pyo3(get)]
    occ_shift: f64,
    #[pyo3(get)]
    nocc_active: usize,
    #[pyo3(get)]
    nvir: usize,
    /// Fitted aux rows (`None` for the dense oracle).
    #[pyo3(get)]
    naux: Option<usize>,
    /// dRPA frequency points (`None` for MP2 and the dense plasmon oracle).
    #[pyo3(get)]
    quad_points: Option<usize>,
    /// The reference's exxdiv ("ewald" | "none").
    #[pyo3(get)]
    exxdiv: String,
    /// "shifted" | "unshifted".
    #[pyo3(get)]
    denominators: String,
    #[pyo3(get)]
    jk: String,
    #[pyo3(get)]
    auxbasis: Option<String>,
    timings_data: PbcTimings,
}

periodic_method_result!(PyGammaCorrelationResult, |r| capability: format!("{}-gamma", r.method), mesh: None);

#[pymethods]
impl PyGammaCorrelationResult {
    /// Validation certificate (schema of `RhfResult.certificate`). Periodic
    /// capabilities have no validation-page row, so `grade` is `"ungraded"`;
    /// `approximations` record the J/K route, `exxdiv` and the k-point mesh.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Stage timings and counters (see `timings_dict`); the correlation
    /// step is the `"gamma MP2"` / `"gamma dRPA"` stage.
    #[getter]
    fn timings(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        crate::pbc::timings_dict(py, &self.timings_data)
    }
    fn __repr__(&self) -> String {
        format!(
            "GammaCorrelationResult(method={:?}, correlation_energy={:.10}, energy={:.10}, \
             exxdiv={:?}, denominators={:?})",
            self.method, self.correlation_energy, self.energy, self.exxdiv, self.denominators
        )
    }
}

/// The numbers both Gamma correlation drivers return.
struct CorrParts {
    corr: f64,
    total: f64,
    e_os: Option<f64>,
    e_ss: Option<f64>,
    madelung: f64,
    occ_shift: f64,
    nocc_active: usize,
    nvir: usize,
    naux: Option<usize>,
    quad_points: Option<usize>,
}

struct CorrOpts {
    /// `None` = MP2, `Some(q)` = dRPA with `q` frequency points.
    drpa_quad: Option<usize>,
    den: Mp2Denominators,
    frozen_core: usize,
    scf: RhfConfig,
}

fn gamma_corr_step(
    s: &PbcSetup,
    sys: &GammaSystem,
    rhf: &ScfResult,
    o: &CorrOpts,
) -> Result<CorrParts, FerricError> {
    match o.drpa_quad {
        None => {
            let cfg = GammaMp2Config {
                frozen_core: o.frozen_core,
                reference_exxdiv: s.exx,
                denominators: o.den,
                budget_bytes: s.budget_bytes,
            };
            let r = gamma_mp2(&s.cell, rhf, sys.ints.mp2(), &cfg)?;
            Ok(CorrParts {
                corr: r.mp2_corr,
                total: r.total_energy,
                e_os: Some(r.components.e_os),
                e_ss: Some(r.components.e_ss),
                madelung: r.madelung,
                occ_shift: r.occ_shift,
                nocc_active: r.nocc_active,
                nvir: r.nvir,
                naux: r.naux,
                quad_points: None,
            })
        }
        Some(q) => {
            let cfg = GammaDrpaConfig {
                frozen_core: o.frozen_core,
                reference_exxdiv: s.exx,
                denominators: o.den,
                quad_points: q,
                budget_bytes: s.budget_bytes,
            };
            let r = gamma_drpa(&s.cell, rhf, sys.ints.drpa(), &cfg)?;
            Ok(CorrParts {
                corr: r.drpa_corr,
                total: r.total_energy,
                e_os: None,
                e_ss: None,
                madelung: r.madelung,
                occ_shift: r.occ_shift,
                nocc_active: r.nocc_active,
                nvir: r.nvir,
                naux: r.naux,
                quad_points: r.quad_points,
            })
        }
    }
}

fn gamma_corr_driver(
    s: &PbcSetup,
    o: &CorrOpts,
) -> Result<(ScfResult, CorrParts, PbcTimings), FerricError> {
    let total = StageClock::start();
    let sys = gamma_system(s)?;
    let rhf = gamma_rhf_reference(s, &sys, &o.scf)?;
    let clock = StageClock::start();
    let c = gamma_corr_step(s, &sys, &rhf, o)?;
    let mut corr_t = PbcTimings::default();
    let stage = if o.drpa_quad.is_some() {
        "gamma dRPA"
    } else {
        "gamma MP2"
    };
    corr_t.stop(stage, &clock);
    let t = sys.timings(&[&corr_t], &total);
    Ok((rhf, c, t))
}

fn run_gamma_corr(
    py: Python<'_>,
    s: PbcSetup,
    o: CorrOpts,
    denominators: &str,
) -> PyResult<PyGammaCorrelationResult> {
    gamma_dense_preflight(&s, false)?;
    let (rhf, c, timings_data) = py
        .detach(|| gamma_corr_driver(&s, &o))
        .map_err(pbc_err(s.fname))?;
    Ok(PyGammaCorrelationResult {
        method: if o.drpa_quad.is_some() { "drpa" } else { "mp2" }.into(),
        energy: c.total,
        e_scf: rhf.energy,
        correlation_energy: c.corr,
        e_os: c.e_os,
        e_ss: c.e_ss,
        converged: rhf.converged,
        iterations: rhf.iterations,
        madelung: c.madelung,
        occ_shift: c.occ_shift,
        nocc_active: c.nocc_active,
        nvir: c.nvir,
        naux: c.naux,
        quad_points: c.quad_points,
        exxdiv: exx_name(s.exx),
        denominators: denominators.to_ascii_lowercase(),
        jk: s.jk_name(),
        auxbasis: s.aux_name.clone(),
        timings_data,
    })
}

/// Gamma-point closed-shell **MP2**: Gamma RHF (the `run_rhf_gamma`
/// assembly) + MP2 in one call.
///
/// `exxdiv` (the REFERENCE's exxdiv) and `denominators` are REQUIRED — there
/// is no default convention. `denominators`: "shifted" (occupied energies
/// Madelung-shifted, the physical convention; residual vs the molecule
/// O(a^-3)) or "unshifted" (exxdiv="none" occupied energies; O(1/a)).
/// Every exxdiv/denominators pair is valid; the shift is applied
/// consistently. jk="dense" uses exact dense (ia|jb); jk="rsgdf" the fitted
/// B of the SCF. `memory_budget_gb` (rsgdf only) also bounds the MP2 step.
///
/// Validated vs crates/ferric-pbc/tests/pbc_mp2.rs (PySCF 2.13 pbc.mp.RMP2,
/// AFTDF): H2 / STO-3G (PySCF digits), a = 4 Bohr: -5.891222456423e-3
/// (unshifted), -3.881428851328e-3 (shifted).
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, exxdiv, denominators, omega=None, max_eri_gb=None,
    max_iter=200, density_conv=1e-10, jk="dense", auxbasis=None,
    memory_budget_gb=None, frozen_core=None, range_split=None,
    gdf_omega=None, sr_column_rotation=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_mp2_gamma(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    exxdiv: &str,
    denominators: &str,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    density_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    sr_column_rotation: Option<bool>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyGammaCorrelationResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_mp2_gamma",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core =
        crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?.unwrap_or(0);
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let fname = "run_mp2_gamma";
    let mut s = pbc_setup(&pbc_args!(
        fname, correlation;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    ))?;
    s.set_sr_knobs(range_split, sr_column_rotation)?;
    let o = CorrOpts {
        drpa_quad: None,
        den: parse_denominators(fname, denominators)?,
        frozen_core,
        scf: gamma_scf_config(max_iter, density_conv),
    };
    run_gamma_corr(py, s, o, denominators)
}

/// Gamma-point closed-shell **dRPA**: Gamma RHF + dRPA in one call. The
/// `exxdiv`/`denominators` contract is `run_mp2_gamma`'s.
///
/// jk="rsgdf": frequency quadrature on the fitted B, `quad_points` points
/// (None = 40). jk="dense": the exact plasmon formula on the dense (ia|jb),
/// which has no quadrature — passing `quad_points` there is a ValueError.
///
/// Validated vs crates/ferric-pbc/tests/pbc_drpa.rs (PySCF 2.13 AFTDF pins):
/// H2 / STO-3G (PySCF digits), a = 4 Bohr: -1.000052013959e-2 (unshifted),
/// -6.938130614440e-3 (shifted).
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, exxdiv, denominators, omega=None, max_eri_gb=None,
    max_iter=200, density_conv=1e-10, jk="dense", auxbasis=None,
    memory_budget_gb=None, frozen_core=None, quad_points=None, range_split=None,
    gdf_omega=None, sr_column_rotation=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_drpa_gamma(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    exxdiv: &str,
    denominators: &str,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    density_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    quad_points: Option<usize>,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    sr_column_rotation: Option<bool>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyGammaCorrelationResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_drpa_gamma",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core =
        crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?.unwrap_or(0);
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let fname = "run_drpa_gamma";
    let mut s = pbc_setup(&pbc_args!(
        fname, correlation;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    ))?;
    if let (Some(q), None) = (quad_points, &s.aux) {
        return Err(val_err(format!(
            "{fname}: quad_points={q} is ignored by jk=\"dense\" (the exact plasmon \
             formula has no frequency quadrature); drop it or use jk=\"rsgdf\""
        )));
    }
    s.set_sr_knobs(range_split, sr_column_rotation)?;
    let o = CorrOpts {
        drpa_quad: Some(quad_points.unwrap_or(DEFAULT_GAMMA_DRPA_QUAD_POINTS)),
        den: parse_denominators(fname, denominators)?,
        frozen_core,
        scf: gamma_scf_config(max_iter, density_conv),
    };
    run_gamma_corr(py, s, o, denominators)
}

// ──────────────────────────────────────────────────────── k-point SCF ──

/// Lindep-report totals copied onto the k-point results.
struct LindepTotals {
    threshold: f64,
    min_kept: usize,
    max_kept: usize,
    total_kept: usize,
    near_noise_floor: bool,
}

impl From<&LindepReport> for LindepTotals {
    fn from(l: &LindepReport) -> Self {
        Self {
            threshold: l.threshold,
            min_kept: l.min_kept,
            max_kept: l.max_kept,
            total_kept: l.total_kept,
            near_noise_floor: l.near_noise_floor,
        }
    }
}

/// Result of `run_rhf_kpts` / `run_uhf_kpts`. Energies per cell, Hartree.
#[pyclass(frozen)]
#[pyo3(name = "KpointScfResult")]
struct PyKpointScfResult {
    /// `"rhf"`, `"uhf"`, `"uks"`, `"rohf"` or `"roks"`.
    #[pyo3(get)]
    method: String,
    #[pyo3(get)]
    energy: f64,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    e_nuc: f64,
    /// Mesh (supercell) Madelung constant (applied iff exxdiv="ewald").
    #[pyo3(get)]
    madelung: f64,
    #[pyo3(get)]
    exxdiv: String,
    /// UHF + exxdiv="ewald" only.
    #[pyo3(get)]
    ewald_start: Option<String>,
    #[pyo3(get)]
    none_stage_energy: Option<f64>,
    #[pyo3(get)]
    mesh: (usize, usize, usize),
    #[pyo3(get)]
    centring: String,
    #[pyo3(get)]
    nk: usize,
    /// Cartesian k-points in Å⁻¹.
    #[pyo3(get)]
    kpts: Vec<[f64; 3]>,
    /// Per-k MO energies (alpha for UHF).
    #[pyo3(get)]
    mo_energy: Vec<Vec<f64>>,
    /// Per-k beta MO energies (UHF only).
    #[pyo3(get)]
    mo_energy_beta: Option<Vec<Vec<f64>>>,
    /// RHF only: global HOMO / LUMO over the mesh.
    #[pyo3(get)]
    homo: Option<f64>,
    #[pyo3(get)]
    lumo: Option<f64>,
    /// UHF only: electrons per cell by spin, <S^2> of the GIANT (supercell)
    /// determinant (not per cell), per-spin gaps over all k.
    #[pyo3(get)]
    nalpha: Option<usize>,
    #[pyo3(get)]
    nbeta: Option<usize>,
    #[pyo3(get)]
    s2: Option<f64>,
    #[pyo3(get)]
    gap_alpha: Option<f64>,
    #[pyo3(get)]
    gap_beta: Option<f64>,
    /// Kohn-Sham methods (`run_uks_kpts`, `run_roks_kpts`) only: the
    /// functional, `E_xc`, its exact-exchange fraction, the grid points and
    /// `\int rho` on the grid. `None` for HF methods.
    #[pyo3(get)]
    functional: Option<String>,
    #[pyo3(get)]
    e_xc: Option<f64>,
    #[pyo3(get)]
    exact_exchange_fraction: Option<f64>,
    #[pyo3(get)]
    n_grid_points: Option<usize>,
    #[pyo3(get)]
    electrons_on_grid: Option<f64>,
    /// ROHF / ROKS only: the virtual-space level shift (Hartree) the SCF
    /// applied (ramped out at convergence). `None` for the other methods.
    #[pyo3(get)]
    level_shift: Option<f64>,
    /// Canonical-orthogonaliser report on S(k): threshold, min/max/total
    /// vectors kept over the mesh, and whether the threshold is near the
    /// overlap's rounding-noise floor.
    #[pyo3(get)]
    lindep_threshold: f64,
    #[pyo3(get)]
    lindep_min_kept: usize,
    #[pyo3(get)]
    lindep_max_kept: usize,
    #[pyo3(get)]
    lindep_total_kept: usize,
    #[pyo3(get)]
    lindep_near_noise_floor: bool,
    #[pyo3(get)]
    nao: usize,
    #[pyo3(get)]
    jk: String,
    #[pyo3(get)]
    auxbasis: Option<String>,
    timings_data: PbcTimings,
    gradient_data: Option<Array2<f64>>,
    stress_data: Option<Array2<f64>>,
}

periodic_method_result!(PyKpointScfResult, |r| capability: format!("{}-kpts", r.method), mesh: Some((r.mesh, r.centring.as_str())));

#[pymethods]
impl PyKpointScfResult {
    #[doc = alias_doc!(energy)]
    #[getter]
    fn total_energy(&self) -> f64 {
        crate::method_result::total_energy_getter(self)
    }
    /// Validation certificate (schema of `RhfResult.certificate`). Periodic
    /// capabilities have no validation-page row, so `grade` is `"ungraded"`;
    /// `approximations` record the J/K route, `exxdiv` and the k-point mesh.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Coarse stage timings (`"k hcore"`, `"k J/K build"`, `"k SCF"`) and
    /// the RS-GDF counters (see `timings_dict`).
    #[getter]
    fn timings(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        crate::pbc::timings_dict(py, &self.timings_data)
    }
    /// Analytic nuclear gradient `dE/dR` (natoms x 3, Hartree/Bohr per cell,
    /// rows in the Molecule's atom order; the force on ONE copy of each atom
    /// in the supercell of the mesh) of the converged SCF (UHF: the final
    /// stage); `None` unless `with_gradient=True`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.gradient_data)
    }
    /// Analytic stress `σ_ab = (1/Ω) dE/dε_ab` (3 x 3, Hartree/Bohr³; strain
    /// of the lattice rows AND the atoms, fixed fractional coordinates;
    /// pressure = -tr(σ)/3), as the Gamma bindings. Not symmetrised. `None`
    /// unless `with_stress=True`.
    fn stress<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.stress_data)
    }
    fn __repr__(&self) -> String {
        format!(
            "KpointScfResult(method={:?}, energy={:.10}, mesh={:?}, exxdiv={:?}, \
             converged={})",
            self.method, self.energy, self.mesh, self.exxdiv, self.converged
        )
    }
}

/// Validated mesh on the setup's cell.
fn k_mesh(s: &PbcSetup, mesh: (usize, usize, usize), centring: &str) -> PyResult<KPointMesh> {
    let c = parse_centring(s.fname, centring)?;
    KPointMesh::new(&s.cell, [mesh.0, mesh.1, mesh.2], c).map_err(pbc_err(s.fname))
}

fn centring_name(c: MeshCentring) -> String {
    match c {
        MeshCentring::Gamma => "gamma".into(),
        MeshCentring::MonkhorstPack => "mp".into(),
    }
}

fn kdense_config(s: &PbcSetup) -> KDenseAftConfig {
    KDenseAftConfig {
        max_bytes: s.max_eri_bytes,
        ..Default::default()
    }
}

/// The k-point hcore settings: with an RS-GDF aux basis the library default
/// (`Auto`: the SR attraction runs column-rotated, like the fit), with the
/// dense J/K unrotated (as the Gamma bindings).
fn khcore_config(s: &PbcSetup) -> PeriodicHcoreConfig {
    let rot = if s.aux.is_some() {
        SrColumnRotation::Auto
    } else {
        SrColumnRotation::Off
    };
    PeriodicHcoreConfig::with_omega(s.omega_bohr).with_sr_column_rotation(rot)
}

fn krsgdf_config(s: &PbcSetup) -> KRsGdfConfig {
    KRsGdfConfig {
        gdf: RsGdfConfig {
            omega: s.rsgdf_omega(),
            budget_bytes: s.budget_bytes,
            range_split: s.range_split,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kjk_kind(s: &PbcSetup) -> KJkKind {
    if s.aux.is_some() {
        KJkKind::RsGdf
    } else {
        KJkKind::Dense
    }
}

/// Cartesian k-points Bohr⁻¹ -> Å⁻¹.
fn kpts_per_angstrom(kpts: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let c = ANGSTROM_TO_BOHR;
    kpts.iter()
        .map(|k| [k[0] * c, k[1] * c, k[2] * c])
        .collect()
}

/// The k-point result skeleton every k binding fills in.
fn kpoint_result_base(
    s: &PbcSetup,
    mesh: &KPointMesh,
    method: &str,
    scf: &KScfLike,
) -> PyKpointScfResult {
    let n = mesh.n();
    PyKpointScfResult {
        method: method.into(),
        energy: scf.energy,
        converged: scf.converged,
        iterations: scf.iterations,
        e_nuc: scf.e_nuc,
        madelung: scf.madelung,
        exxdiv: exx_name(s.exx),
        ewald_start: None,
        none_stage_energy: None,
        mesh: (n[0], n[1], n[2]),
        centring: centring_name(mesh.centring()),
        nk: mesh.nk(),
        kpts: kpts_per_angstrom(&scf.kpts),
        mo_energy: Vec::new(),
        mo_energy_beta: None,
        homo: None,
        lumo: None,
        nalpha: None,
        nbeta: None,
        s2: None,
        gap_alpha: None,
        gap_beta: None,
        functional: None,
        e_xc: None,
        exact_exchange_fraction: None,
        n_grid_points: None,
        electrons_on_grid: None,
        level_shift: None,
        lindep_threshold: scf.lindep.threshold,
        lindep_min_kept: scf.lindep.min_kept,
        lindep_max_kept: scf.lindep.max_kept,
        lindep_total_kept: scf.lindep.total_kept,
        lindep_near_noise_floor: scf.lindep.near_noise_floor,
        nao: s.prep.nbasis(),
        jk: s.jk_name(),
        auxbasis: s.aux_name.clone(),
        timings_data: PbcTimings::default(),
        gradient_data: None,
        stress_data: None,
    }
}

/// The energy's own functional, grid and AO truncation: the XC force and
/// stress rebuild exactly that grid.
#[derive(Clone, Copy)]
struct KXcRef<'a> {
    functional: &'a str,
    grid: &'a PeriodicGridConfig,
    ao_threshold: f64,
}

/// The converged k-point SCF a derivative differentiates.
enum KScfRef<'a> {
    Rhf(&'a KScfResult),
    Uhf(&'a KUScfResult),
    /// Closed-shell KS.
    Rks {
        scf: &'a KScfResult,
        xc: KXcRef<'a>,
    },
    /// Unrestricted KS.
    Uks {
        scf: &'a KUScfResult,
        xc: KXcRef<'a>,
    },
    /// Restricted open shell: ROKS (`xc = Some`) or ROHF (`None`).
    Ro {
        scf: &'a KRoScfResult,
        xc: Option<KXcRef<'a>>,
    },
}

/// Analytic k-point forces / stress (`ferric_pbc::kgrad`, `::kstress`, the
/// `k*xc*` modules) of a converged SCF through the hcore output and J/K object
/// the SCF ran on ([`KRetained`]), with the SCF's own hcore and RS-GDF configs.
/// The Rust side refuses a non-converged SCF and a config that disagrees with
/// the build. `kept` is `None` only for an energy-only run ([`k_solve`]).
/// Run a k-point KS SCF through the `_keep` driver only when a force or
/// stress was asked: an energy-only run takes the non-retaining driver, which
/// for a functional with no exact exchange builds J only and the q = 0 fit
/// class only (bit-identical energy, `tests/pbc_kpure_jonly.rs`).
fn k_solve<R>(
    s: &PbcSetup,
    keep: impl FnOnce() -> Result<(R, KRetained), FerricError>,
    plain: impl FnOnce() -> Result<R, FerricError>,
) -> Result<(R, Option<KRetained>), FerricError> {
    if s.derivs.any() {
        let (r, kept) = keep()?;
        Ok((r, Some(kept)))
    } else {
        Ok((plain()?, None))
    }
}

fn k_derivatives(
    s: &PbcSetup,
    mesh: &KPointMesh,
    kept: Option<&KRetained>,
    hcfg: &PeriodicHcoreConfig,
    rcfg: &KRsGdfConfig,
    scf: KScfRef<'_>,
) -> Result<Derivs, FerricError> {
    let mut out = Derivs::default();
    if !s.derivs.any() {
        return Ok(out);
    }
    let kept = kept.ok_or_else(|| {
        FerricError::General("internal: a k-point derivative without the retained J/K".into())
    })?;
    // The retained hcore and J/K are charged against the same budget.
    let budget = Some(kept.derivative_budget(s.budget_bytes));
    if s.derivs.gradient {
        out.gradient = Some(k_gradient(s, mesh, kept, hcfg, rcfg, &scf, budget)?);
    }
    if s.derivs.stress {
        out.stress = Some(k_stress(s, mesh, kept, hcfg, rcfg, &scf, budget)?);
    }
    Ok(out)
}

fn k_gradient(
    s: &PbcSetup,
    mesh: &KPointMesh,
    kept: &KRetained,
    hcfg: &PeriodicHcoreConfig,
    rcfg: &KRsGdfConfig,
    scf: &KScfRef<'_>,
    budget: Option<usize>,
) -> Result<Array2<f64>, FerricError> {
    let jk = kept.grad_jk(s.aux.as_ref(), rcfg)?;
    let gcfg = KGradConfig {
        budget_bytes: budget,
        ..Default::default()
    };
    // The XC settings: the energy's own grid and AO truncation, and the SCF's
    // exxdiv (a hybrid's exact exchange feels it).
    let xc_cfg = |x: &KXcRef<'_>| KRksGradConfig {
        grad: gcfg,
        grid: KXcGrid::Atom(x.grid.clone()),
        ao_threshold: x.ao_threshold,
        exxdiv: Some(s.exx),
        ..Default::default()
    };
    let open_cfg = |x: &KXcRef<'_>| KUksGradConfig {
        base: xc_cfg(x),
        ..Default::default()
    };
    let (cell, prep, hk) = (&s.cell, &s.prep, &kept.hk);
    Ok(match scf {
        KScfRef::Rhf(r) => {
            kpoint_rhf_gradient(cell, prep, mesh, hcfg, hk, jk, r, s.exx, &gcfg)?.grad
        }
        KScfRef::Uhf(r) => {
            kpoint_uhf_gradient(cell, prep, mesh, hcfg, hk, jk, r, s.exx, &gcfg)?.grad
        }
        KScfRef::Rks { scf, xc } => {
            let c = xc_cfg(xc);
            kpoint_rks_gradient(cell, prep, mesh, hcfg, hk, jk, scf, xc.functional, &c)?.grad
        }
        KScfRef::Uks { scf, xc } => {
            let c = open_cfg(xc);
            kpoint_uks_gradient(cell, prep, mesh, hcfg, hk, jk, scf, xc.functional, &c)?.grad
        }
        KScfRef::Ro { scf, xc: Some(xc) } => {
            let c = open_cfg(xc);
            kpoint_roks_gradient(cell, prep, mesh, hcfg, hk, jk, scf, xc.functional, &c)?.grad
        }
        KScfRef::Ro { scf, xc: None } => {
            let c = KUksGradConfig {
                base: KRksGradConfig {
                    grad: gcfg,
                    ..Default::default()
                },
                ..Default::default()
            };
            kpoint_rohf_gradient(cell, prep, mesh, hcfg, hk, jk, scf, s.exx, &c)?.grad
        }
    })
}

fn k_stress(
    s: &PbcSetup,
    mesh: &KPointMesh,
    kept: &KRetained,
    hcfg: &PeriodicHcoreConfig,
    rcfg: &KRsGdfConfig,
    scf: &KScfRef<'_>,
    budget: Option<usize>,
) -> Result<Array2<f64>, FerricError> {
    let jk = kept.stress_jk(s.aux.as_ref(), rcfg)?;
    let scfg = KStressConfig {
        budget_bytes: budget,
        ..Default::default()
    };
    let xc_cfg = |x: &KXcRef<'_>| KRksStressConfig {
        stress: scfg,
        grid: KXcGrid::Atom(x.grid.clone()),
        ao_threshold: x.ao_threshold,
        exxdiv: Some(s.exx),
        ..Default::default()
    };
    let open_cfg = |x: &KXcRef<'_>| KUksStressConfig {
        base: xc_cfg(x),
        ..Default::default()
    };
    let (cell, prep, hk) = (&s.cell, &s.prep, &kept.hk);
    let sigma = match scf {
        KScfRef::Rhf(r) => {
            kpoint_rhf_stress(cell, prep, mesh, hcfg, hk, jk, r, s.exx, &scfg)?.sigma
        }
        KScfRef::Uhf(r) => {
            kpoint_uhf_stress(cell, prep, mesh, hcfg, hk, jk, r, s.exx, &scfg)?.sigma
        }
        KScfRef::Rks { scf, xc } => {
            let c = xc_cfg(xc);
            kpoint_rks_stress(cell, prep, mesh, hcfg, hk, jk, scf, xc.functional, &c)?.sigma
        }
        KScfRef::Uks { scf, xc } => {
            let c = open_cfg(xc);
            kpoint_uks_stress(cell, prep, mesh, hcfg, hk, jk, scf, xc.functional, &c)?.sigma
        }
        KScfRef::Ro { scf, xc: Some(xc) } => {
            let c = open_cfg(xc);
            kpoint_roks_stress(cell, prep, mesh, hcfg, hk, jk, scf, xc.functional, &c)?.sigma
        }
        KScfRef::Ro { scf, xc: None } => {
            let c = KUksStressConfig {
                base: KRksStressConfig {
                    stress: scfg,
                    ..Default::default()
                },
                ..Default::default()
            };
            kpoint_rohf_stress(cell, prep, mesh, hcfg, hk, jk, scf, s.exx, &c)?.sigma
        }
    };
    Ok(Array2::from_shape_fn((3, 3), |(a, b)| sigma[a][b]))
}

/// The fields KRHF and KUHF results share (KScfResult / KUScfResult have
/// no common trait).
struct KScfLike {
    energy: f64,
    converged: bool,
    iterations: usize,
    e_nuc: f64,
    madelung: f64,
    kpts: Vec<[f64; 3]>,
    lindep: LindepTotals,
}

fn krhf_driver(
    s: &PbcSetup,
    mesh: &KPointMesh,
    scf: KScfConfig,
) -> Result<(KScfResult, f64, Derivs), FerricError> {
    let mut cfg = KRhfConfig::for_cell(&s.cell, s.exx);
    cfg.scf = scf;
    cfg.hcore = khcore_config(s);
    (cfg.jk, cfg.dense, cfg.rsgdf) = (kjk_kind(s), kdense_config(s), krsgdf_config(s));
    let (r, kept) = solve_krhf_keep(&s.cell, &s.prep, s.aux.as_ref(), mesh, &cfg)?;
    let madelung = mesh.madelung(&s.cell)?;
    let derivs = k_derivatives(
        s,
        mesh,
        Some(&kept),
        &cfg.hcore,
        &cfg.rsgdf,
        KScfRef::Rhf(&r),
    )?;
    Ok((r, madelung, derivs))
}

/// Closed-shell **k-point RHF** on a `mesh = (n1, n2, n3)` k-mesh.
///
/// `centring`: "gamma" (contains Gamma; PySCF `make_kpts(n)`) or "mp"
/// (Monkhorst-Pack, PySCF `with_gamma_point=False`). Strict. jk="dense":
/// the toy-scale dense k-point AFT kernels (`2 N_k^2 nao^4 x 16` bytes,
/// capped by `max_eri_gb`, default 0.5 GiB). jk="rsgdf": per-q RS-GDF,
/// REQUIRES `auxbasis`, bounded by `memory_budget_gb`. The same
/// cell/units/strictness contract as `run_rhf_gamma`; SCF convergence by
/// `energy_conv` (|dE| per cell) AND `grad_conv` (max orbital gradient).
///
/// `range_split` (jk="rsgdf" only): the opt-in RS-GDF range split, the
/// Gamma bindings' contract (None/False off, True lambda 1, a number > 0 =
/// lambda; ValueError with jk="dense"). With `with_gradient` / `with_stress`
/// it is differentiated at any lambda (every k-point route, any
/// non-meta-GGA functional).
///
/// Validated vs crates/ferric-pbc/tests/pbc_krhf.rs (PySCF 2.13 KRHF,
/// AFTDF): H2 / STO-3G (PySCF digits), a = 4 Bohr, Gamma-centred 1x1x2:
/// -0.902683427348 (none) / -1.354143879961 (ewald).
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, mesh, exxdiv="ewald", centring="gamma", omega=None,
    max_eri_gb=None, max_iter=200, energy_conv=1e-12, grad_conv=1e-9,
    jk="dense", auxbasis=None, memory_budget_gb=None, range_split=None,
    gdf_omega=None, with_gradient=false, with_stress=false, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_rhf_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    centring: &str,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointScfResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_rhf_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let fname = "run_rhf_kpts";
    let a = pbc_args!(
        fname, kind = PbcKind::Rhf;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start: None,
        with_gradient,
        with_stress,
        range_split,
        grid: None,
    };
    let k = KpointKw::new(mesh, centring, max_iter, energy_conv, grad_conv);
    let KScfPrep { p, mesh: m, scf } = kpoint_scf_prep(&a, &kw, &k)?;
    let s = p.s;
    let (r, madelung, derivs) = py
        .detach(|| krhf_driver(&s, &m, scf))
        .map_err(pbc_err(fname))?;
    let like = KScfLike {
        energy: r.energy,
        converged: r.converged,
        iterations: r.iterations,
        e_nuc: r.e_nuc,
        madelung,
        kpts: r.kpts.clone(),
        lindep: (&r.lindep).into(),
    };
    let mut out = kpoint_result_base(&s, &m, "rhf", &like);
    out.timings_data = r.timings;
    out.mo_energy = r.eps;
    (out.homo, out.lumo) = (Some(r.homo), Some(r.lumo));
    (out.gradient_data, out.stress_data) = (derivs.gradient, derivs.stress);
    Ok(out)
}

fn kuhf_driver(
    s: &PbcSetup,
    mesh: &KPointMesh,
    scf: KScfConfig,
    start: EwaldStart,
) -> Result<(ferric_pbc::KUhfResult, Derivs), FerricError> {
    let mut cfg = KUhfConfig::for_cell(&s.cell, s.exx);
    (cfg.scf, cfg.ewald_start) = (scf, start);
    cfg.hcore = khcore_config(s);
    (cfg.jk, cfg.dense, cfg.rsgdf) = (kjk_kind(s), kdense_config(s), krsgdf_config(s));
    cfg.budget_bytes = s.budget_bytes;
    let (r, kept) = solve_kuhf_keep(&s.cell, &s.prep, s.aux.as_ref(), mesh, &cfg)?;
    let derivs = k_derivatives(
        s,
        mesh,
        Some(&kept),
        &cfg.hcore,
        &cfg.rsgdf,
        KScfRef::Uhf(&r.scf),
    )?;
    Ok((r, derivs))
}

/// **k-point UHF** (spin state from the Molecule's multiplicity; electrons
/// per cell). Mesh/centring/jk contract as `run_rhf_kpts`; `ewald_start` as
/// `run_uhf_gamma` (exxdiv="ewald" only; default "staged"). `s2` is
/// `<S^2>` of the giant (supercell) determinant, NOT per cell.
///
/// `range_split` as `run_rhf_kpts`.
///
/// Validated vs crates/ferric-pbc/tests/pbc_kuhf.rs (PySCF 2.13 KUHF,
/// AFTDF): H atom / STO-3G (PySCF digits), a = 4 Bohr, Gamma-centred 1x1x2:
/// -0.399399818915 (none) / -0.625130045222 (ewald), giant <S^2> = 2.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, mesh, exxdiv="ewald", centring="gamma",
    ewald_start=None, omega=None, max_eri_gb=None, max_iter=200,
    energy_conv=1e-12, grad_conv=1e-9, jk="dense", auxbasis=None,
    memory_budget_gb=None, range_split=None,
    gdf_omega=None, with_gradient=false, with_stress=false, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_uhf_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    centring: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointScfResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_uhf_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_uhf_kpts", kind = PbcKind::Uhf;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: None,
    };
    let k = KpointKw::new(mesh, centring, max_iter, energy_conv, grad_conv);
    kpoint_open_entry(py, &a, kw, k, None)
}

// ─────────────────────────────────────────────────── k-point RKS ──

/// Which k-point Kohn-Sham driver a binding runs: the functional families
/// each supports differ (RKS, UKS and ROKS take the pure meta-GGAs SCAN /
/// r2SCAN / TPSS and range-separated hybrids).
#[derive(Clone, Copy, PartialEq, Eq)]
enum KKsKind {
    Closed,
    Unrestricted,
    RestrictedOpen,
}

impl KKsKind {
    fn deriv_spin(self) -> ferric_pbc::kxcgrad::DerivSpin {
        use ferric_pbc::kxcgrad::DerivSpin;
        match self {
            KKsKind::Closed => DerivSpin::Restricted,
            KKsKind::Unrestricted => DerivSpin::Unrestricted,
            KKsKind::RestrictedOpen => DerivSpin::RestrictedOpen,
        }
    }
    fn label(self) -> &'static str {
        match self {
            KKsKind::Closed => "RKS",
            KKsKind::Unrestricted => "UKS",
            KKsKind::RestrictedOpen => "ROKS",
        }
    }
}

/// Capability check for the k-point Kohn-Sham bindings: the one place that
/// names what k-point KS-DFT does not support yet. Widen it together with the
/// driver. Called after `pbc_setup` (which builds no integral) so the
/// derivative gate sees the J/K (`s.aux`) and the request (`s.derivs`).
///
/// Energy gate: LDA, GGA, global hybrids and range-separated hybrids
/// everywhere; the pure meta-GGAs SCAN / r2SCAN / TPSS on RKS, UKS and ROKS,
/// the SCAN0 / TPSSh hybrids and the range-separated LC-TMLYP on RKS, UKS and
/// ROKS (energy; the open-shell ones through the library `resolve_kuks_functional` /
/// `resolve_kroks_functional`, either J/K). The force and stress
/// gate is the library allowlist `ferric_pbc::kxcgrad::check_deriv_functional`,
/// independent of the energy gate, so widening the energy path cannot
/// silently enable a derivative.
fn check_kpoint_ks_support(
    fname: &str,
    functional: &str,
    kind: KKsKind,
    s: &PbcSetup,
) -> PyResult<()> {
    let energy = match kind {
        KKsKind::Closed if ferric_pbc::rsh::is_range_separated(functional) => Ok(()),
        KKsKind::Closed => ferric_pbc::dft::resolve_periodic_functional_mgga(
            functional,
            ferric_pbc::kxcgrad::is_validated_mgga_energy(functional),
        )
        .map(|_| ()),
        KKsKind::Unrestricted => ferric_pbc::kuks::resolve_kuks_functional(functional),
        KKsKind::RestrictedOpen => ferric_pbc::kroks::resolve_kroks_functional(functional),
    };
    energy.map_err(|e| {
        let what = match kind {
            KKsKind::Closed => {
                "LDA, GGA, global-hybrid and SCAN / r2SCAN / TPSS meta-GGA functionals (plus \
                 the SCAN0 / TPSSh hybrids, LC-TMLYP, range-separated hybrids and the \
                 M06-2X / r2SCAN0 energies) only"
            }
            KKsKind::Unrestricted | KKsKind::RestrictedOpen => {
                "LDA, GGA, global-hybrid and SCAN / r2SCAN / TPSS meta-GGA functionals (plus \
                 the SCAN0 / TPSSh hybrids, LC-TMLYP and range-separated hybrids) only"
            }
        };
        val_err(format!(
            "{fname}: functional {functional:?}: {e}. k-point {} supports {what}",
            kind.label()
        ))
    })?;
    for (_, what) in s.derivs.named() {
        ferric_pbc::kxcgrad::check_kpoint_deriv_functional(
            kind.deriv_spin(),
            s.aux.is_some(),
            functional,
            what,
        )
        .map_err(|e| val_err(format!("{fname}: {e}")))?;
    }
    Ok(())
}

/// Result of `run_rks_kpts`. Energies per cell, Hartree.
#[pyclass(frozen)]
#[pyo3(name = "KpointRksResult")]
struct PyKpointRksResult {
    #[pyo3(get)]
    functional: String,
    #[pyo3(get)]
    energy: f64,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    e_nuc: f64,
    /// Mesh (supercell) Madelung constant (applied iff exxdiv="ewald"); for a
    /// range-separated hybrid the mixed constant c_sr v_M + (c_lr - c_sr)
    /// v_M^LR(omega) that is actually applied.
    #[pyo3(get)]
    madelung: f64,
    #[pyo3(get)]
    exxdiv: String,
    #[pyo3(get)]
    e_xc: f64,
    #[pyo3(get)]
    exact_exchange_fraction: f64,
    #[pyo3(get)]
    n_grid_points: usize,
    #[pyo3(get)]
    electrons_on_grid: f64,
    #[pyo3(get)]
    mesh: (usize, usize, usize),
    #[pyo3(get)]
    centring: String,
    #[pyo3(get)]
    nk: usize,
    /// Cartesian k-points in Å⁻¹.
    #[pyo3(get)]
    kpts: Vec<[f64; 3]>,
    /// Per-k MO energies.
    #[pyo3(get)]
    mo_energy: Vec<Vec<f64>>,
    /// Global HOMO / LUMO over the mesh.
    #[pyo3(get)]
    homo: f64,
    #[pyo3(get)]
    lumo: f64,
    #[pyo3(get)]
    nao: usize,
    #[pyo3(get)]
    jk: String,
    #[pyo3(get)]
    auxbasis: Option<String>,
    timings_data: PbcTimings,
    gradient_data: Option<Array2<f64>>,
    stress_data: Option<Array2<f64>>,
}

periodic_method_result!(PyKpointRksResult, |r| capability: "rks-kpts", mesh: Some((r.mesh, r.centring.as_str())));

#[pymethods]
impl PyKpointRksResult {
    #[doc = alias_doc!(energy)]
    #[getter]
    fn total_energy(&self) -> f64 {
        crate::method_result::total_energy_getter(self)
    }
    /// Validation certificate (schema of `RhfResult.certificate`). Periodic
    /// capabilities have no validation-page row, so `grade` is `"ungraded"`;
    /// `approximations` record the J/K route, `exxdiv` and the k-point mesh.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Stage timings and counters (see `timings_dict`).
    #[getter]
    fn timings(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        crate::pbc::timings_dict(py, &self.timings_data)
    }
    /// Analytic stress `σ_ab = (1/Ω) dE/dε_ab` (3 x 3, Hartree/Bohr³; strain
    /// of the lattice rows AND the atoms, fixed fractional coordinates;
    /// pressure = -tr(σ)/3), the XC term on the energy's own grid. Not
    /// symmetrised. `None` unless `with_stress=True`.
    fn stress<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.stress_data)
    }
    /// Analytic nuclear gradient `dE/dR` (natoms x 3, Hartree/Bohr per cell,
    /// rows in the Molecule's atom order; the force on ONE copy of each atom
    /// in the supercell of the mesh) of the converged SCF, including the XC
    /// term on the energy's own grid; `None` unless `with_gradient=True`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        opt_array(py, &self.gradient_data)
    }
    fn __repr__(&self) -> String {
        format!(
            "KpointRksResult(functional={:?}, energy={:.10}, mesh={:?}, exxdiv={:?}, \
             converged={})",
            self.functional, self.energy, self.mesh, self.exxdiv, self.converged
        )
    }
}

fn krks_driver(
    s: &PbcSetup,
    mesh: &KPointMesh,
    functional: &str,
    grid: PeriodicGridConfig,
    scf: KScfConfig,
) -> Result<(ferric_pbc::KRksResult, f64, Derivs), FerricError> {
    let mut cfg = ferric_pbc::KRksConfig::new(&s.cell, s.exx, functional);
    cfg.krhf.scf = scf;
    cfg.krhf.hcore = khcore_config(s);
    (cfg.krhf.jk, cfg.krhf.dense, cfg.krhf.rsgdf) =
        (kjk_kind(s), kdense_config(s), krsgdf_config(s));
    cfg.grid = grid;
    let aux = s.aux.as_ref();
    let (r, kept) = k_solve(
        s,
        || ferric_pbc::solve_krks_keep(&s.cell, &s.prep, aux, mesh, &cfg),
        || ferric_pbc::solve_krks(&s.cell, &s.prep, aux, mesh, &cfg),
    )?;
    let madelung = ferric_pbc::rsh::kpoint_madelung(functional, &s.cell, mesh)?;
    let derivs = k_derivatives(
        s,
        mesh,
        kept.as_ref(),
        &cfg.krhf.hcore,
        &cfg.krhf.rsgdf,
        KScfRef::Rks {
            scf: &r.scf,
            xc: KXcRef {
                functional,
                grid: &cfg.grid,
                ao_threshold: cfg.xc.ao_threshold,
            },
        },
    )?;
    Ok((r, madelung, derivs))
}

/// Closed-shell **k-point RKS** (LDA / GGA / global hybrids, the pure
/// meta-GGAs SCAN / r2SCAN / TPSS, the hybrid meta-GGAs SCAN0 / TPSSh (energy,
/// force and stress on either J/K, #731), M06-2X and r2SCAN0 (ENERGIES only,
/// PySCF-pinned, #731) and range-separated hybrids, the range-separated
/// meta-GGA LC-TMLYP included) on a `mesh = (n1, n2, n3)` k-mesh.
/// Mesh/centring/jk/SCF-threshold
/// contract as `run_rhf_kpts`; functional and grid (`n_radial`, `n_angular`,
/// `neighbour_cutoff` in Å) as `run_rks_gamma`. Refused with a ValueError
/// naming the gap: an open shell (use `run_uks_kpts` / `run_roks_kpts`),
/// other meta-GGAs, VV10, the M06-2X / r2SCAN0 derivatives. Range-separated hybrids (HSE06,
/// CAM-B3LYP, wB97X; `ferric_pbc::rsh`) run on either J/K; their
/// `with_gradient` / `with_stress` (every libxc range-separated GGA hybrid:
/// HSE06, CAM-B3LYP, wB97X, LRC-wPBE and wB97 are finite-difference tested)
/// run on either J/K (on `jk="rsgdf"` through the
/// attenuated fit of the SCF's own RS-GDF build). SCAN / r2SCAN / TPSS
/// `with_gradient` / `with_stress` run on either J/K. `with_stress=True` computes the analytic
/// stress (`result.stress()`, Hartree/Bohr³), `with_gradient=True` the analytic
/// nuclear gradient (`result.gradient()`, natoms x 3, dE/dR in Hartree/Bohr
/// per cell, the force on ONE copy of each atom of the mesh's supercell; XC on
/// the energy's own grid; a hybrid uses the SCF's exxdiv) on the J/K the SCF
/// ran on; `range_split` (jk="rsgdf") also partitions the full-Coulomb fit of
/// a range-separated hybrid's exchange, and with a derivative it is accepted
/// for any non-meta-GGA functional and SCAN / r2SCAN / TPSS / SCAN0 / TPSSh at
/// any lambda (another hybrid or range-separated meta-GGA with a split is a
/// ValueError, the library gate). The default grid (no `neighbour_cutoff`) is
/// the one to use with derivatives and finite differences: a cutoff makes the
/// energy jump, and the force does not see the jumps. ECP cells are supported, derivatives included. A 1x1x1 Gamma mesh equals
/// `run_rks_gamma` and an N-point mesh equals the N-fold supercell / N.
///
/// Validated vs crates/ferric-pbc/tests/pbc_krks.rs (PySCF 2.13 KRKS).
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, functional, mesh, exxdiv="ewald", centring="gamma",
    omega=None, max_eri_gb=None, max_iter=200, energy_conv=1e-12, grad_conv=1e-9,
    jk="dense", auxbasis=None, memory_budget_gb=None, n_radial=75, n_angular=302,
    neighbour_cutoff=None, with_gradient=false, with_stress=false,
    range_split=None, gdf_omega=None,
    neighbour_switch=0.0, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_rks_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    functional: &str,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    centring: &str,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    neighbour_switch: f64,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointRksResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_rks_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let fname = "run_rks_kpts";
    let a = pbc_args!(
        fname, kind = PbcKind::Rks(functional);
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start: None,
        with_gradient,
        with_stress,
        range_split,
        grid: Some(GridKw {
            n_radial,
            n_angular,
            neighbour_cutoff,
            neighbour_switch,
        }),
    };
    let k = KpointKw::new(mesh, centring, max_iter, energy_conv, grad_conv);
    let KScfPrep {
        p: ScfPrep { s, grid, .. },
        mesh: m,
        scf,
    } = kpoint_scf_prep(&a, &kw, &k)?;
    let (r, madelung, derivs) = py
        .detach(|| krks_driver(&s, &m, functional, grid, scf))
        .map_err(pbc_err(fname))?;
    let n = m.n();
    Ok(PyKpointRksResult {
        functional: functional.to_string(),
        energy: r.scf.energy,
        converged: r.scf.converged,
        iterations: r.scf.iterations,
        e_nuc: r.scf.e_nuc,
        madelung,
        exxdiv: exx_name(s.exx),
        e_xc: r.e_xc,
        exact_exchange_fraction: r.exact_exchange_fraction,
        n_grid_points: r.n_grid_points,
        electrons_on_grid: r.electrons_on_grid,
        mesh: (n[0], n[1], n[2]),
        centring: centring_name(m.centring()),
        nk: m.nk(),
        kpts: kpts_per_angstrom(&r.scf.kpts),
        mo_energy: r.scf.eps.clone(),
        homo: r.scf.homo,
        lumo: r.scf.lumo,
        nao: s.prep.nbasis(),
        jk: s.jk_name(),
        auxbasis: s.aux_name.clone(),
        timings_data: r.scf.timings,
        gradient_data: derivs.gradient,
        stress_data: derivs.stress,
    })
}

// ─────────────────────────────────────── k-point open-shell KS / ROHF ──

/// What a k-point open-shell result adds to the shared skeleton.
struct KOpenParts<'a> {
    method: &'static str,
    like: KScfLike,
    eps_alpha: Vec<Vec<f64>>,
    eps_beta: Vec<Vec<f64>>,
    nocc: (usize, usize),
    s2: f64,
    gaps: &'a SpinGapReport,
    timings: PbcTimings,
    none_stage_energy: Option<f64>,
    ewald_start: Option<String>,
    /// `(functional, E_xc, a_x, grid points, electrons on the grid)`; `None`
    /// for ROHF.
    ks: Option<(String, f64, f64, usize, f64)>,
    /// The applied level shift (ROHF / ROKS); `None` for UKS.
    level_shift: Option<f64>,
    derivs: Derivs,
}

fn open_kpoint_result(s: &PbcSetup, m: &KPointMesh, p: KOpenParts<'_>) -> PyKpointScfResult {
    let mut out = kpoint_result_base(s, m, p.method, &p.like);
    out.timings_data = p.timings;
    out.ewald_start = p.ewald_start;
    out.none_stage_energy = p.none_stage_energy;
    (out.mo_energy, out.mo_energy_beta) = (p.eps_alpha, Some(p.eps_beta));
    (out.nalpha, out.nbeta, out.s2) = (Some(p.nocc.0), Some(p.nocc.1), Some(p.s2));
    (out.gap_alpha, out.gap_beta) = (p.gaps.gap_alpha, p.gaps.gap_beta);
    (out.gradient_data, out.stress_data) = (p.derivs.gradient, p.derivs.stress);
    out.level_shift = p.level_shift;
    if let Some((f, e_xc, a, n, ne)) = p.ks {
        out.functional = Some(f);
        (out.e_xc, out.exact_exchange_fraction) = (Some(e_xc), Some(a));
        (out.n_grid_points, out.electrons_on_grid) = (Some(n), Some(ne));
    }
    out
}

fn kuks_driver(
    s: &PbcSetup,
    mesh: &KPointMesh,
    functional: &str,
    grid: PeriodicGridConfig,
    scf: KScfConfig,
    start: EwaldStart,
) -> Result<(ferric_pbc::KUksResult, Derivs), FerricError> {
    let mut cfg = ferric_pbc::KUksConfig::new(&s.cell, s.exx, functional);
    (cfg.kuhf.scf, cfg.kuhf.ewald_start) = (scf, start);
    cfg.kuhf.hcore = khcore_config(s);
    (cfg.kuhf.jk, cfg.kuhf.dense, cfg.kuhf.rsgdf) =
        (kjk_kind(s), kdense_config(s), krsgdf_config(s));
    cfg.kuhf.budget_bytes = s.budget_bytes;
    cfg.grid = grid;
    let aux = s.aux.as_ref();
    let (r, kept) = k_solve(
        s,
        || solve_kuks_keep(&s.cell, &s.prep, aux, mesh, &cfg),
        || ferric_pbc::solve_kuks(&s.cell, &s.prep, aux, mesh, &cfg),
    )?;
    let derivs = k_derivatives(
        s,
        mesh,
        kept.as_ref(),
        &cfg.kuhf.hcore,
        &cfg.kuhf.rsgdf,
        KScfRef::Uks {
            scf: &r.scf,
            xc: KXcRef {
                functional,
                grid: &cfg.grid,
                ao_threshold: cfg.xc.ao_threshold,
            },
        },
    )?;
    Ok((r, derivs))
}

fn kroks_driver(
    s: &PbcSetup,
    mesh: &KPointMesh,
    functional: Option<&str>,
    grid: PeriodicGridConfig,
    scf: KScfConfig,
    start: EwaldStart,
    level_shift: Option<f64>,
) -> Result<(ferric_pbc::KRoksResult, Derivs), FerricError> {
    let mut base = ferric_pbc::kroks::KRohfConfig::for_cell(&s.cell, s.exx);
    (base.scf, base.ewald_start) = (scf, start);
    base.level_shift = level_shift;
    base.hcore = khcore_config(s);
    (base.jk, base.dense, base.rsgdf) = (kjk_kind(s), kdense_config(s), krsgdf_config(s));
    base.budget_bytes = s.budget_bytes;
    let (r, kept, xc_cfg) = match functional {
        None => {
            let (r, kept) = solve_krohf_keep(&s.cell, &s.prep, s.aux.as_ref(), mesh, &base)?;
            (r, Some(kept), None)
        }
        Some(f) => {
            let mut cfg = ferric_pbc::kroks::KRoksConfig::new(&s.cell, s.exx, f);
            (cfg.rohf, cfg.grid) = (base, grid);
            let aux = s.aux.as_ref();
            let (r, kept) = k_solve(
                s,
                || solve_kroks_keep(&s.cell, &s.prep, aux, mesh, &cfg),
                || ferric_pbc::kroks::solve_kroks(&s.cell, &s.prep, aux, mesh, &cfg),
            )?;
            (r, kept, Some((cfg.grid, cfg.xc.ao_threshold)))
        }
    };
    let xc = match (&xc_cfg, functional) {
        (Some((g, ao)), Some(f)) => Some(KXcRef {
            functional: f,
            grid: g,
            ao_threshold: *ao,
        }),
        _ => None,
    };
    let derivs = k_derivatives(
        s,
        mesh,
        kept.as_ref(),
        &base.hcore,
        &base.rsgdf,
        KScfRef::Ro { scf: &r.scf, xc },
    )?;
    Ok((r, derivs))
}

/// **k-point UKS** (LDA / GGA / global hybrids, plus SCAN / r2SCAN / TPSS (energy,
/// force and stress on either J/K), the SCAN0 / TPSSh hybrid meta-GGAs and
/// the range-separated LC-TMLYP (energy, force and stress on either J/K,
/// #731) and range-separated (CAM) GGA
/// hybrids as an energy on either J/K (any libxc one is accepted; "HSE06" and
/// "HYB_GGA_XC_CAM_B3LYP" are pinned, open-shell "HYB_GGA_XC_WB97X" is
/// accepted, not pinned) with `with_gradient` / `with_stress` for HSE06 /
/// CAM-B3LYP on either J/K (`ferric_pbc::kuxcgrad::kpoint_uks_gradient`,
/// `ferric_pbc::kuxcstress::kpoint_uks_stress`)); spin state from the
/// Molecule's multiplicity, electrons per cell) on a `mesh = (n1, n2, n3)`
/// k-mesh. Mesh/centring/jk/SCF-threshold contract as `run_uhf_kpts`
/// (`ewald_start` too); functional and grid (`n_radial`, `n_angular`,
/// `neighbour_cutoff` in Å) as `run_rks_kpts`. `result.functional`,
/// `e_xc`, `exact_exchange_fraction`, `n_grid_points` and `electrons_on_grid`
/// are set. `with_gradient` / `with_stress` give the analytic nuclear gradient
/// (`result.gradient()`, natoms x 3, Hartree/Bohr per cell) and stress
/// (`result.stress()`, 3 x 3, Hartree/Bohr³) of the converged SCF on the J/K
/// it ran on, XC on the energy's own grid; set `neighbour_cutoff` explicitly
/// for finite-difference checks. Refused with a ValueError naming the gap:
/// other meta-GGAs, VV10 / double hybrids, and
/// `range_split` with a meta-GGA derivative (no split anchor). The pure
/// meta-GGAs SCAN / r2SCAN / TPSS run with force and stress on either J/K
/// (#492), as does every libxc
/// range-separated GGA hybrid (wB97X included). ECP cells are
/// supported, derivatives included. For a range-separated hybrid
/// `exact_exchange_fraction` is the short-range `c_sr` and `madelung` the
/// mixed constant.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, functional, mesh, exxdiv="ewald", centring="gamma",
    ewald_start=None, omega=None, max_eri_gb=None, max_iter=200,
    energy_conv=1e-12, grad_conv=1e-9, jk="dense", auxbasis=None,
    memory_budget_gb=None, n_radial=75, n_angular=302, neighbour_cutoff=None,
    with_gradient=false, with_stress=false, range_split=None, gdf_omega=None,
    neighbour_switch=0.0, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_uks_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    functional: &str,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    centring: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    neighbour_switch: f64,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointScfResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_uks_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_uks_kpts", kind = PbcKind::Uks(functional);
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: Some(GridKw {
            n_radial,
            n_angular,
            neighbour_cutoff,
            neighbour_switch,
        }),
    };
    let k = KpointKw::new(mesh, centring, max_iter, energy_conv, grad_conv);
    kpoint_open_entry(py, &a, kw, k, None)
}

/// The [`KOpenParts`] of a k-point UHF / UKS / ROHF / ROKS driver result
/// (the three result types share these field names).
macro_rules! k_open_parts {
    ($r:expr, $method:expr, $start_name:expr, $derivs:expr, $ks:expr, $level_shift:expr) => {{
        let r = $r;
        let u = &r.scf;
        KOpenParts {
            method: $method,
            like: KScfLike {
                energy: u.energy,
                converged: u.converged,
                iterations: u.iterations,
                e_nuc: u.e_nuc,
                madelung: r.madelung,
                kpts: u.kpts.clone(),
                lindep: (&u.lindep).into(),
            },
            eps_alpha: u.eps_alpha.clone(),
            eps_beta: u.eps_beta.clone(),
            nocc: r.nocc,
            s2: u.s2,
            gaps: &r.gaps,
            timings: r.timings.clone(),
            none_stage_energy: r.none_stage.as_ref().map(|n| n.energy),
            ewald_start: $start_name,
            ks: $ks,
            level_shift: $level_shift,
            derivs: $derivs,
        }
    }};
}

/// Shared body of the k-point open-shell bindings (`run_uhf_kpts`,
/// `run_uks_kpts`, `run_rohf_kpts`, `run_roks_kpts`): the `level_shift`
/// check (ROHF / ROKS), [`kpoint_scf_prep`], the driver, the result.
fn kpoint_open_entry(
    py: Python<'_>,
    a: &PbcArgs<'_, '_>,
    kw: ScfKw<'_, '_>,
    k: KpointKw<'_>,
    level_shift: Option<f64>,
) -> PyResult<PyKpointScfResult> {
    let fname = a.fname;
    if let Some(x) = level_shift {
        if !(x.is_finite() && x >= 0.0) {
            return Err(crate::errors::input_err(format!(
                "{fname}: level_shift must be a finite number >= 0 (Hartree), got {x}"
            )));
        }
    }
    let method = a.open_method()?;
    let KScfPrep { p, mesh: m, scf } = kpoint_scf_prep(a, &kw, &k)?;
    let ScfPrep {
        s,
        start,
        start_name,
        grid,
    } = p;
    let out = match &method {
        OpenMethod::Uhf => {
            let (r, derivs) = py
                .detach(|| kuhf_driver(&s, &m, scf, start))
                .map_err(pbc_err(fname))?;
            let parts = k_open_parts!(&r, "uhf", start_name, derivs, None, None);
            open_kpoint_result(&s, &m, parts)
        }
        OpenMethod::Uks(f) => {
            let (r, derivs) = py
                .detach(|| kuks_driver(&s, &m, f, grid, scf, start))
                .map_err(pbc_err(fname))?;
            let ks = Some((
                f.to_string(),
                r.e_xc,
                r.exact_exchange_fraction,
                r.n_grid_points,
                r.electrons_on_grid,
            ));
            let parts = k_open_parts!(&r, "uks", start_name, derivs, ks, None);
            open_kpoint_result(&s, &m, parts)
        }
        OpenMethod::Rohf | OpenMethod::Roks(_) => {
            let functional = method.kind().functional();
            let (r, derivs) = py
                .detach(|| kroks_driver(&s, &m, functional, grid, scf, start, level_shift))
                .map_err(pbc_err(fname))?;
            let ks = functional.map(|f| {
                (
                    f.to_string(),
                    r.e_xc,
                    r.exact_exchange_fraction,
                    r.n_grid_points,
                    r.electrons_on_grid,
                )
            });
            let name = if functional.is_some() { "roks" } else { "rohf" };
            let parts = k_open_parts!(&r, name, start_name, derivs, ks, Some(r.level_shift));
            open_kpoint_result(&s, &m, parts)
        }
    };
    Ok(out)
}

/// **k-point ROKS** (restricted open-shell Kohn-Sham; LDA / GGA / global
/// hybrids, and range-separated (CAM) GGA hybrids on either J/K
/// (`ferric_pbc::kroks::solve_kroks`), and the pure meta-GGAs SCAN / r2SCAN /
/// TPSS on either J/K with their force and stress (#492), and the SCAN0 / TPSSh
/// hybrids and LC-TMLYP with energy, force and stress on either J/K (#731;
/// not with a `range_split`); Roothaan effective
/// Fock) on a k-mesh. Arguments and result as
/// `run_uks_kpts`; `mo_energy` / `mo_energy_beta` are `c† F_σ c` per k in the
/// Roothaan orbital order. The derivatives run on the dense-AFT and the
/// unsplit RS-GDF J/K, range-separated hybrids included (every libxc
/// range-separated GGA hybrid), and for SCAN / r2SCAN / TPSS
/// (`ferric_pbc::kuxcgrad::kpoint_roks_gradient`,
/// `ferric_pbc::kuxcstress::kpoint_roks_stress`). The
/// stress gate is the ROHF orbital gradient (converge `grad_conv` well below
/// 1e-5). `level_shift=None` (default) is the solver's automatic virtual
/// shift: 0.05 Ha (ramped out at convergence) for a hybrid, 0 otherwise; a
/// float >= 0 overrides it (0.0 disables it). The applied value is
/// `result.level_shift`.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, functional, mesh, exxdiv="ewald", centring="gamma",
    ewald_start=None, omega=None, max_eri_gb=None, max_iter=200,
    energy_conv=1e-12, grad_conv=1e-9, jk="dense", auxbasis=None,
    memory_budget_gb=None, n_radial=75, n_angular=302, neighbour_cutoff=None,
    with_gradient=false, with_stress=false, range_split=None, gdf_omega=None,
    level_shift=None,
    neighbour_switch=0.0, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_roks_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    functional: &str,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    centring: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    n_radial: usize,
    n_angular: usize,
    neighbour_cutoff: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    level_shift: Option<f64>,
    neighbour_switch: f64,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointScfResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_roks_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_roks_kpts", kind = PbcKind::Roks(functional);
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: Some(GridKw {
            n_radial,
            n_angular,
            neighbour_cutoff,
            neighbour_switch,
        }),
    };
    let k = KpointKw::new(mesh, centring, max_iter, energy_conv, grad_conv);
    kpoint_open_entry(py, &a, kw, k, level_shift)
}

/// **k-point ROHF** (restricted open-shell Hartree-Fock, Roothaan effective
/// Fock) on a k-mesh: `run_roks_kpts` without a functional (no XC fields on
/// the result). Dense-AFT J/K derivatives only (see `run_roks_kpts`).
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, mesh, exxdiv="ewald", centring="gamma",
    ewald_start=None, omega=None, max_eri_gb=None, max_iter=200,
    energy_conv=1e-12, grad_conv=1e-9, jk="dense", auxbasis=None,
    memory_budget_gb=None, with_gradient=false, with_stress=false,
    range_split=None, gdf_omega=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_rohf_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    centring: &str,
    ewald_start: Option<&str>,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    with_gradient: bool,
    with_stress: bool,
    range_split: Option<&Bound<'_, PyAny>>,
    gdf_omega: Option<f64>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointScfResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_rohf_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let a = pbc_args!(
        "run_rohf_kpts", kind = PbcKind::Rohf;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    );
    let kw = ScfKw {
        ewald_start,
        with_gradient,
        with_stress,
        range_split,
        grid: None,
    };
    let k = KpointKw::new(mesh, centring, max_iter, energy_conv, grad_conv);
    kpoint_open_entry(py, &a, kw, k, None)
}

// ─────────────────────────────────────────────── k-point MP2 / dRPA ──

/// Result of `run_mp2_kpts` / `run_drpa_kpts` (k-point RHF + correlation).
#[pyclass(frozen)]
#[pyo3(name = "KpointCorrelationResult")]
struct PyKpointCorrelationResult {
    /// `"mp2"` or `"drpa"`.
    #[pyo3(get)]
    method: String,
    /// `e_scf + correlation_energy` per cell.
    #[pyo3(get)]
    energy: f64,
    #[pyo3(get)]
    e_scf: f64,
    #[pyo3(get)]
    correlation_energy: f64,
    /// MP2 only: opposite-/same-spin parts and the direct (Coulomb-only)
    /// MP2, i.e. the O(Pi^2) term of dRPA.
    #[pyo3(get)]
    e_os: Option<f64>,
    #[pyo3(get)]
    e_ss: Option<f64>,
    #[pyo3(get)]
    e_direct: Option<f64>,
    /// dRPA only: per-q-class contributions and the energy construction
    /// ("quadrature" | "plasmon" | "second-order").
    #[pyo3(get)]
    per_q: Option<Vec<f64>>,
    #[pyo3(get)]
    drpa_energy: Option<String>,
    #[pyo3(get)]
    quad_points: Option<usize>,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    madelung: f64,
    #[pyo3(get)]
    occ_shift: f64,
    #[pyo3(get)]
    nocc_active: usize,
    /// Virtuals per k.
    #[pyo3(get)]
    nvir: Vec<usize>,
    /// dRPA only: pair-tensor rows per q class.
    #[pyo3(get)]
    naux: Option<Vec<usize>>,
    #[pyo3(get)]
    mesh: (usize, usize, usize),
    #[pyo3(get)]
    centring: String,
    #[pyo3(get)]
    nk: usize,
    #[pyo3(get)]
    exxdiv: String,
    #[pyo3(get)]
    denominators: String,
    #[pyo3(get)]
    lindep_total_kept: usize,
    #[pyo3(get)]
    lindep_min_kept: usize,
    #[pyo3(get)]
    lindep_near_noise_floor: bool,
    #[pyo3(get)]
    jk: String,
    #[pyo3(get)]
    auxbasis: Option<String>,
    timings_data: PbcTimings,
}

periodic_method_result!(PyKpointCorrelationResult, |r| capability: format!("{}-kpts", r.method), mesh: Some((r.mesh, r.centring.as_str())));

#[pymethods]
impl PyKpointCorrelationResult {
    /// Validation certificate (schema of `RhfResult.certificate`). Periodic
    /// capabilities have no validation-page row, so `grade` is `"ungraded"`;
    /// `approximations` record the J/K route, `exxdiv` and the k-point mesh.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Coarse stage timings (`"k hcore"`, `"k J/K build"`, `"k SCF"`,
    /// dense: `"k correlation pair tensors"`, then `"k MP2"` / `"k dRPA"`)
    /// and the RS-GDF counters (see `timings_dict`).
    #[getter]
    fn timings(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        crate::pbc::timings_dict(py, &self.timings_data)
    }
    fn __repr__(&self) -> String {
        format!(
            "KpointCorrelationResult(method={:?}, correlation_energy={:.10}, mesh={:?}, \
             exxdiv={:?}, denominators={:?})",
            self.method, self.correlation_energy, self.mesh, self.exxdiv, self.denominators
        )
    }
}

/// k-point integrals kept alive past the SCF for the correlation step.
enum KInts {
    Dense(Box<KDenseAftPairs>),
    RsGdf(Box<KRsGdf>),
}

impl KInts {
    fn corr(&self) -> KCorrIntegrals<'_> {
        match self {
            KInts::Dense(p) => KCorrIntegrals::DenseAft(p),
            KInts::RsGdf(g) => KCorrIntegrals::RsGdf(g),
        }
    }
}

fn require_kscf_converged(r: &KScfResult) -> Result<(), FerricError> {
    if r.converged {
        return Ok(());
    }
    Err(FerricError::Convergence(format!(
        "the k-point RHF reference did not converge in {} iterations (last E = {})",
        r.iterations, r.energy
    )))
}

/// k-point RHF whose integrals outlive the SCF (dense: the SCF kernels are
/// dropped and the correlation pair tensors built; rsgdf: one object).
/// `t` receives the coarse stages (`"k hcore"`, `"k J/K build"`, `"k SCF"`,
/// dense: `"k correlation pair tensors"`) and the RS-GDF counters.
fn krhf_with_ints(
    s: &PbcSetup,
    mesh: &KPointMesh,
    scf: &KScfConfig,
    t: &mut PbcTimings,
) -> Result<(KScfResult, KInts), FerricError> {
    let clock = StageClock::start();
    let hk = periodic_hcore_kpts(&s.cell, &s.prep, mesh, &khcore_config(s))?;
    t.stop("k hcore", &clock);
    hk.record_stats(t);
    let clock = StageClock::start();
    match &s.aux {
        None => {
            let kc = kdense_config(s);
            let eri = KDenseAftEri::build(&s.cell, &s.prep, mesh, &hk.s, s.exx, &kc)?;
            t.stop("k J/K build", &clock);
            let inj = KPointInjection {
                s: hk.s,
                h: hk.h,
                vnn: hk.enn,
                jk: Box::new(eri.jk_builder()),
            };
            let clock = StageClock::start();
            let r = solve_krhf_injected(&s.cell, mesh, scf, inj)?;
            t.stop("k SCF", &clock);
            drop(eri);
            require_kscf_converged(&r)?;
            let clock = StageClock::start();
            let pairs = KDenseAftPairs::build(&s.cell, &s.prep, mesh, &kc)?;
            t.stop("k correlation pair tensors", &clock);
            Ok((r, KInts::Dense(Box::new(pairs))))
        }
        Some(aux) => {
            let gdf = KRsGdf::build(&s.cell, &s.prep, aux, mesh, &hk.s, &krsgdf_config(s))?
                .with_exxdiv(s.exx);
            t.stop("k J/K build", &clock);
            ferric_pbc::rsgdf::kpoint::record_stats(t, gdf.stats());
            let inj = KPointInjection {
                s: hk.s,
                h: hk.h,
                vnn: hk.enn,
                jk: Box::new(gdf.jk_builder()),
            };
            let clock = StageClock::start();
            let r = solve_krhf_injected(&s.cell, mesh, scf, inj)?;
            t.stop("k SCF", &clock);
            require_kscf_converged(&r)?;
            Ok((r, KInts::RsGdf(Box::new(gdf))))
        }
    }
}

struct KCorrOpts {
    /// `None` = MP2; `Some((energy, quad_points))` = dRPA.
    drpa: Option<(KDrpaEnergy, usize)>,
    den: Mp2Denominators,
    frozen_core: usize,
    scf: KScfConfig,
}

fn kcorr_driver(
    s: &PbcSetup,
    mesh: &KPointMesh,
    o: &KCorrOpts,
) -> Result<(KScfResult, PyKpointCorrelationResult), FerricError> {
    let total = StageClock::start();
    let mut t = PbcTimings::default();
    let (r, ints) = krhf_with_ints(s, mesh, &o.scf, &mut t)?;
    let mut out = kcorr_result_base(s, mesh, &r, o);
    let clock = StageClock::start();
    match o.drpa {
        None => {
            let cfg = KMp2Config {
                frozen_core: o.frozen_core,
                reference_exxdiv: s.exx,
                denominators: o.den,
                budget_bytes: s.budget_bytes,
                mutation: None,
            };
            let m = kpoint_mp2(&s.cell, mesh, &r, ints.corr(), &cfg)?;
            (out.energy, out.correlation_energy) = (m.total_energy, m.mp2_corr);
            (out.e_os, out.e_ss, out.e_direct) = (Some(m.e_os), Some(m.e_ss), Some(m.e_direct));
            (out.madelung, out.occ_shift) = (m.madelung, m.occ_shift);
            (out.nocc_active, out.nvir) = (m.nocc_active, m.nvir);
        }
        Some((energy, q)) => {
            let cfg = KDrpaConfig {
                frozen_core: o.frozen_core,
                reference_exxdiv: s.exx,
                denominators: o.den,
                quad_points: q,
                energy,
                budget_bytes: s.budget_bytes,
                mutation: None,
            };
            let d = kpoint_drpa(&s.cell, mesh, &r, ints.corr(), &cfg)?;
            (out.energy, out.correlation_energy) = (d.total_energy, d.drpa_corr);
            (out.per_q, out.naux) = (Some(d.per_q), Some(d.naux));
            (out.madelung, out.occ_shift) = (d.madelung, d.occ_shift);
            (out.nocc_active, out.nvir) = (d.nocc_active, d.nvir);
        }
    }
    t.stop(if o.drpa.is_some() { "k dRPA" } else { "k MP2" }, &clock);
    t.finish(&total);
    out.timings_data = t;
    Ok((r, out))
}

fn kcorr_result_base(
    s: &PbcSetup,
    mesh: &KPointMesh,
    r: &KScfResult,
    o: &KCorrOpts,
) -> PyKpointCorrelationResult {
    let n = mesh.n();
    PyKpointCorrelationResult {
        method: if o.drpa.is_some() { "drpa" } else { "mp2" }.into(),
        energy: f64::NAN,
        e_scf: r.energy,
        correlation_energy: f64::NAN,
        e_os: None,
        e_ss: None,
        e_direct: None,
        per_q: None,
        drpa_energy: o.drpa.map(|(e, _)| kdrpa_energy_name(e)),
        quad_points: match o.drpa {
            Some((KDrpaEnergy::Quadrature, q)) => Some(q),
            _ => None,
        },
        converged: r.converged,
        iterations: r.iterations,
        madelung: f64::NAN,
        occ_shift: f64::NAN,
        nocc_active: 0,
        nvir: Vec::new(),
        naux: None,
        mesh: (n[0], n[1], n[2]),
        centring: centring_name(mesh.centring()),
        nk: mesh.nk(),
        exxdiv: exx_name(s.exx),
        denominators: match o.den {
            Mp2Denominators::MadelungShifted => "shifted".into(),
            Mp2Denominators::Unshifted => "unshifted".into(),
        },
        lindep_total_kept: r.lindep.total_kept,
        lindep_min_kept: r.lindep.min_kept,
        lindep_near_noise_floor: r.lindep.near_noise_floor,
        jk: s.jk_name(),
        auxbasis: s.aux_name.clone(),
        timings_data: PbcTimings::default(),
    }
}

fn run_kcorr(
    py: Python<'_>,
    s: PbcSetup,
    mesh: KPointMesh,
    o: KCorrOpts,
) -> PyResult<PyKpointCorrelationResult> {
    let (_, out) = py
        .detach(|| kcorr_driver(&s, &mesh, &o))
        .map_err(pbc_err(s.fname))?;
    Ok(out)
}

/// **k-point MP2**: k-point RHF + closed-shell KMP2 in one call. Mesh /
/// centring / jk contract as `run_rhf_kpts`; `exxdiv` (the reference's) and
/// `denominators` ("shifted" | "unshifted") are REQUIRED, as in
/// `run_mp2_gamma`. jk="dense" uses exact dense pair tensors (toy scale);
/// jk="rsgdf" the SCF's own per-q RS-GDF blocks.
///
/// Validated vs crates/ferric-pbc/tests/pbc_kcorr.rs (PySCF 2.13 KMP2 on
/// KRHF, AFTDF): H2 / STO-3G (PySCF digits), a = 4 Bohr, Gamma-centred
/// 1x1x2: -2.8883196728367e-2 (none/unshifted), -1.8228154905146e-2
/// (ewald/shifted).
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, mesh, exxdiv, denominators, centring="gamma",
    omega=None, max_eri_gb=None, max_iter=200, energy_conv=1e-12,
    grad_conv=1e-9, jk="dense", auxbasis=None, memory_budget_gb=None,
    frozen_core=None,
    gdf_omega=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_mp2_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    denominators: &str,
    centring: &str,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    gdf_omega: Option<f64>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointCorrelationResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_mp2_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core =
        crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?.unwrap_or(0);
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let fname = "run_mp2_kpts";
    let s = pbc_setup(&pbc_args!(
        fname, correlation;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    ))?;
    let m = k_mesh(&s, mesh, centring)?;
    let o = KCorrOpts {
        drpa: None,
        den: parse_denominators(fname, denominators)?,
        frozen_core,
        scf: kscf_config(fname, max_iter, energy_conv, grad_conv)?,
    };
    run_kcorr(py, s, m, o)
}

/// **k-point dRPA**: k-point RHF + closed-shell k-dRPA in one call. Contract
/// as `run_mp2_kpts`, plus `energy` ("quadrature" (default): frequency
/// quadrature with `quad_points` points, None = 40; "plasmon": the exact
/// plasmon formula; "second-order": the O(Pi^2) term, == direct KMP2).
/// `quad_points` with "plasmon"/"second-order" is a ValueError (ignored).
///
/// Validated: a 1x1x1 mesh reproduces the Gamma dRPA pins of
/// crates/ferric-pbc/tests/pbc_drpa.rs (H2 / STO-3G, a = 4 Bohr:
/// -1.000052013959e-2 unshifted, -6.938130614440e-3 shifted), the identity
/// pinned in pbc_kcorr.rs::one_point_mesh_is_the_gamma_mp2_and_drpa.
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, mesh, exxdiv, denominators, centring="gamma",
    omega=None, max_eri_gb=None, max_iter=200, energy_conv=1e-12,
    grad_conv=1e-9, jk="dense", auxbasis=None, memory_budget_gb=None,
    frozen_core=None, energy="quadrature", quad_points=None,
    gdf_omega=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
fn run_drpa_kpts(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    mesh: (usize, usize, usize),
    exxdiv: &str,
    denominators: &str,
    centring: &str,
    omega: Option<f64>,
    max_eri_gb: Option<f64>,
    max_iter: usize,
    energy_conv: f64,
    grad_conv: f64,
    jk: &str,
    auxbasis: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    energy: &str,
    quad_points: Option<usize>,
    gdf_omega: Option<f64>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyKpointCorrelationResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_drpa_kpts",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core =
        crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?.unwrap_or(0);
    let _pool = crate::memory_scope::enter_periodic(py, memory_budget_gb);
    let fname = "run_drpa_kpts";
    let s = pbc_setup(&pbc_args!(
        fname, correlation;
        mol, lattice, basis_set, exxdiv, omega, gdf_omega,
        jk, auxbasis, max_eri_gb, memory_budget_gb
    ))?;
    let m = k_mesh(&s, mesh, centring)?;
    let e = parse_kdrpa_energy(fname, energy)?;
    if let (Some(q), false) = (quad_points, e == KDrpaEnergy::Quadrature) {
        return Err(val_err(format!(
            "{fname}: quad_points={q} is only used by energy=\"quadrature\"; \
             energy={energy:?} would ignore it"
        )));
    }
    let o = KCorrOpts {
        drpa: Some((e, quad_points.unwrap_or(DEFAULT_KDRPA_QUAD_POINTS))),
        den: parse_denominators(fname, denominators)?,
        frozen_core,
        scf: kscf_config(fname, max_iter, energy_conv, grad_conv)?,
    };
    run_kcorr(py, s, m, o)
}

// ───────────────────────────────────────────────────── auto gdf_omega ──

/// Choose the RS-GDF Ewald split for a Gamma-point RS-GDF energy build of
/// this cell from a cost model (`ferric_pbc::rsgdf::auto_omega`), without
/// running it. Pass the returned `omega` (Å⁻¹) as `gdf_omega=` to the
/// `run_*_gamma` energy bindings; nothing is applied implicitly, and an
/// explicit `gdf_omega` is never overridden.
///
/// The model prices the SR 3-centre walk (the build's own triplet count at
/// each candidate omega, integral-free) against the LR G sum, and leaves the
/// default 1 Bohr⁻¹ unless a candidate is predicted at least 10% cheaper.
/// `range_split` / `sr_column_rotation` / `memory_budget_gb` mean what they
/// do on the run bindings and should match the run. Calibrated for Gamma
/// energy runs (cc-pVDZ-class bases, 6 threads); not for k-point builds or
/// forces.
///
/// Returns a dict: `omega` (Å⁻¹, the value to pass), `omega_bohr`,
/// `candidates` (list of dicts: `omega` Å⁻¹, `omega_bohr`, `n_sr3`, `n_g`,
/// `predicted_s`).
#[pyfunction]
#[pyo3(signature = (
    mol, lattice, basis_set, auxbasis, range_split=None, sr_column_rotation=None,
    memory_budget_gb=None,
))]
#[allow(clippy::too_many_arguments)]
fn auto_gdf_omega(
    py: Python<'_>,
    mol: &PyMolecule,
    lattice: Vec<Vec<f64>>,
    basis_set: &PyBasisSet,
    auxbasis: &Bound<'_, PyAny>,
    range_split: Option<&Bound<'_, PyAny>>,
    sr_column_rotation: Option<bool>,
    memory_budget_gb: Option<f64>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let fname = "auto_gdf_omega";
    let mut s = pbc_setup(&PbcArgs {
        fname,
        mol,
        lattice: &lattice,
        basis: basis_set,
        exxdiv: "ewald",
        omega: None,
        gdf_omega: None,
        jk: "rsgdf",
        auxbasis: Some(auxbasis),
        max_eri_gb: None,
        memory_budget_gb,
        role: PbcRole::CellOnly,
    })?;
    s.set_sr_knobs(range_split, sr_column_rotation)?;
    let Some(aux) = s.aux.as_ref() else {
        return Err(val_err(format!("{fname}: an RS-GDF auxbasis is required")));
    };
    let base = RsGdfConfig {
        exxdiv: s.exx,
        budget_bytes: s.budget_bytes,
        range_split: s.range_split,
        sr_column_rotation: s.sr_column_rotation,
        ..Default::default()
    };
    let r = auto_rsgdf_omega(&s.cell, &s.prep, aux, &base).map_err(pbc_err(fname))?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("omega", r.omega * ANGSTROM_TO_BOHR)?;
    d.set_item("omega_bohr", r.omega)?;
    let cands = pyo3::types::PyList::empty(py);
    for c in &r.candidates {
        let e = pyo3::types::PyDict::new(py);
        e.set_item("omega", c.omega * ANGSTROM_TO_BOHR)?;
        e.set_item("omega_bohr", c.omega)?;
        e.set_item("n_sr3", c.n_sr3)?;
        e.set_item("n_g", c.n_g)?;
        e.set_item("predicted_s", c.predicted_s)?;
        cands.append(e)?;
    }
    d.set_item("candidates", cands)?;
    Ok(d.unbind())
}

// ─────────────────────────────────────────────────────────── register ──

/// Register the RS-GDF omega chooser (kept out of [`register`] so that
/// function's branch count stays where the complexity baseline has it).
pub(crate) fn register_omega_chooser(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_gdf_omega, m)?)
}

/// Register the k-point bindings.
fn register_kpoints(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_rhf_kpts, m)?)?;
    m.add_function(wrap_pyfunction!(run_uhf_kpts, m)?)?;
    m.add_function(wrap_pyfunction!(run_rks_kpts, m)?)?;
    m.add_function(wrap_pyfunction!(run_uks_kpts, m)?)?;
    m.add_function(wrap_pyfunction!(run_roks_kpts, m)?)?;
    m.add_function(wrap_pyfunction!(run_rohf_kpts, m)?)?;
    m.add_function(wrap_pyfunction!(run_mp2_kpts, m)?)?;
    m.add_function(wrap_pyfunction!(run_drpa_kpts, m)?)?;
    Ok(())
}

/// Register the periodic bindings on the `ferric` module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_uhf_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(run_rohf_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(run_uks_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(run_roks_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(run_rks_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(run_mp2_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(run_drpa_gamma, m)?)?;
    register_kpoints(m)?;
    m.add_class::<PyGammaOpenShellResult>()?;
    m.add_class::<PyGammaRksResult>()?;
    m.add_class::<PyGammaCorrelationResult>()?;
    m.add_class::<PyKpointScfResult>()?;
    m.add_class::<PyKpointRksResult>()?;
    m.add_class::<PyKpointCorrelationResult>()?;
    Ok(())
}

/// The periodic certificate (`ferric_pbc::certificate::pbc_certificate`)
/// stamped with this build.
pub(crate) fn pbc_certificate_stamped(
    capability: &str,
    jk: &str,
    auxbasis: Option<&str>,
    exxdiv: &str,
    mesh: Option<((usize, usize, usize), &str)>,
    converged: bool,
    iterations: usize,
) -> ferric_core::certificate::Certificate {
    ferric_pbc::certificate::pbc_certificate(
        capability, jk, auxbasis, exxdiv, mesh, converged, iterations,
    )
    .with_build(ferric_core::certificate::BuildStamp::new(
        ferric_build_info::VERSION,
        ferric_build_info::COMMIT,
        ferric_build_info::DIRTY,
    ))
}
