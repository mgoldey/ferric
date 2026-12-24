//! `[cell]`: periodic runs through the `ferric-pbc` drivers.
//!
//! `run()` hands the whole run here when the config carries a validated
//! [`PeriodicPlan`] (resolved and checked by `config::periodic_plan` at load
//! time, so every refusal -- a method with no periodic driver, a k-mesh on a
//! Gamma-only route, a knob the route would ignore -- has already happened).
//! This module only assembles and calls the drivers, exactly as the Python
//! periodic bindings do (`crates/ferric-python/src/pbc.rs` and
//! `run_rhf_gamma`): the same hcore -> dense-AFT / RS-GDF J/K -> injected SCF
//! assembly, the same configs, the same defaults. No new physics.
//!
//! Units: the XYZ is Ångström (as always), the lattice was converted to Bohr
//! by the plan; energies are Hartree PER CELL.

use crate::config::{Config, PeriodicJk, PeriodicPlan, PeriodicRoute, ANGSTROM_TO_BOHR};
use crate::error::CliError;
use ferric_core::basis::{self, BasisSet};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_PRECISION;
use ferric_pbc::drpa::DEFAULT_GAMMA_DRPA_QUAD_POINTS;
use ferric_pbc::kcorr::DEFAULT_KDRPA_QUAD_POINTS;
use ferric_pbc::kroks::{KRohfConfig, KRoksConfig};
use ferric_pbc::kstress::{kpoint_rhf_stress, kpoint_uhf_stress, KStressConfig};
use ferric_pbc::kxcgrad::{kpoint_rks_gradient, DerivSpin, KRksGradConfig, KXcGrid};
use ferric_pbc::kxcstress::{kpoint_rks_stress, KRksStressConfig};
use ferric_pbc::rsgdf::auto_omega::auto_rsgdf_omega;
use ferric_pbc::rsgdf::DEFAULT_RSGDF_OMEGA;
use ferric_pbc::SrColumnRotation;
use ferric_pbc::{
    gamma_drpa, gamma_mp2, gamma_rohf, gamma_uhf, kpoint_drpa, kpoint_mp2, periodic_hcore,
    periodic_hcore_kpts, solve_krhf, solve_krhf_injected, solve_krks, solve_kuhf, Cell,
    DenseAftEri, ExxDiv, GammaDrpaConfig, GammaDrpaIntegrals, GammaMp2Config, GammaMp2Integrals,
    GammaRksConfig, GammaRohfConfig, GammaRoksConfig, GammaUhfConfig, GammaUhfIntegrals,
    GammaUksConfig, KCorrIntegrals, KDenseAftConfig, KDenseAftEri, KDenseAftPairs, KDrpaConfig,
    KDrpaEnergy, KJkKind, KMp2Config, KPointInjection, KPointMesh, KRhfConfig, KRksConfig,
    KRksResult, KRsGdf, KRsGdfConfig, KScfConfig, KScfResult, KUhfConfig, MeshCentring,
    Mp2Denominators, PbcTimings, PeriodicGridConfig, PeriodicHcore, PeriodicHcoreConfig,
    RangeSplit, RsGdf, RsGdfConfig, StageClock,
};
use ferric_pbc::{
    gamma_rhf_gradient_rsgdf, gamma_rhf_gradient_with, gamma_rks_gradient_rsgdf,
    gamma_rks_gradient_with, gamma_rohf_gradient_rsgdf, gamma_rohf_gradient_with,
    gamma_roks_gradient_rsgdf, gamma_roks_gradient_with, gamma_uhf_gradient_rsgdf,
    gamma_uhf_gradient_with, gamma_uks_gradient_rsgdf, gamma_uks_gradient_with, GammaGradConfig,
    RsGdfGradSource,
};
use ferric_pbc::{
    gamma_rhf_stress, gamma_rhf_stress_rsgdf, gamma_rks_stress, gamma_rks_stress_rsgdf,
    gamma_rohf_stress, gamma_roks_stress, gamma_uhf_stress, gamma_uhf_stress_rsgdf,
    gamma_uks_stress, gamma_uks_stress_rsgdf, GammaStressConfig,
};
use ferric_pbc::{
    kpoint_rhf_gradient, kpoint_rohf_gradient, kpoint_rohf_stress, kpoint_roks_gradient,
    kpoint_roks_stress, kpoint_uhf_gradient, kpoint_uks_gradient, kpoint_uks_stress, solve_krohf,
    solve_krohf_keep, solve_kroks, solve_kroks_keep, solve_kuhf_keep, solve_kuks, solve_kuks_keep,
    KGradConfig, KRetained, KUksConfig, KUksGradConfig, KUksStressConfig,
};
use ferric_scf::result::ScfResult;
use std::cell::RefCell;

/// One `D(k)` of a k-point SCF.
type KDensity = ndarray::Array2<num_complex::Complex64>;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;

/// What every periodic handler reports back for the run log.
struct Outcome {
    energy: f64,
    converged: bool,
    /// `"total"` for SCF routes, `"correlated_total"` for MP2/dRPA.
    energy_is: &'static str,
    /// SCF iterations of the route; `None` where the handler does not
    /// report one (optimization, stress).
    iterations: Option<usize>,
}

/// Entry point from `run()`: `cfg.periodic` must be `Some`.
/// The SCF iteration cap a route actually runs with: `[scf] max_iter` when
/// written; otherwise the ROKS route takes `GammaRoksConfig::new`'s default
/// (600 for hybrids) and every other route the plan's.
fn effective_max_iter(plan: &PeriodicPlan) -> usize {
    match (plan.route, plan.max_iter_explicit) {
        // The k-point ROKS keeps the k-point SCF cap (`kscf_config`).
        (PeriodicRoute::Roks, false) if plan.kmesh.is_none() => {
            GammaRoksConfig::new(plan.functional.as_deref().unwrap_or(""))
                .scf
                .max_iter
        }
        _ => plan.max_iter,
    }
}

pub fn run_periodic(cfg: &Config) -> Result<(), CliError> {
    let Some(plan0) = cfg.periodic.as_ref() else {
        return Err(CliError::msg(
            "internal: run_periodic called without a periodic plan",
        ));
    };
    // `gdf_omega = "auto"`: price the cell, then run as if the chosen value
    // had been written (an explicit `gdf_omega` never reaches this).
    let mut s = setup(cfg, plan0)?;
    let resolved = resolve_auto_gdf_omega(plan0, &mut s)?;
    let plan = resolved.as_ref().unwrap_or(plan0);
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.run_start(
            serde_json::json!({
                "method": cfg.method.kind,
                "task": cfg.method.task,
                "basis": s.bs.name,
                "periodic_route": plan.route.label(),
                "functional": plan.functional,
                "lattice_bohr": plan.lattice_bohr,
                "kmesh": plan.kmesh.map(|(n, _)| n),
                "exxdiv": exx_name(plan.exxdiv),
                "jk": jk_name(plan),
                "range_split": range_split_lambda(plan).is_some(),
                "range_split_lambda": range_split_lambda(plan),
                "gdf_omega_bohr": s.aux.as_ref().map(|_| rsgdf_omega(plan)),
                "sr_column_rotation": plan.sr_column_rotation,
                "sr_column_rotation_note": plan.sr_column_rotation_note,
                "max_iter": effective_max_iter(plan),
                "stress": plan.stress,
            }),
            serde_json::json!({
                "path": cfg.molecule.xyz,
                "n_atoms": s.cell.mol().atoms.len(),
                "charge": cfg.molecule.charge,
                "multiplicity": cfg.molecule.multiplicity,
                "n_electrons": s.cell.mol().nelec(),
                "n_basis": s.prep.nbasis(),
            }),
        );
    }
    let mut stress: Option<StressInfo> = None;
    let mut opt: Option<OptimizeInfo> = None;
    let out = if plan.optimize {
        let (o, info) = run_periodic_optimize(cfg, plan, &s)?;
        opt = info;
        o
    } else if plan.stress {
        let (o, info) = run_kstress(cfg, plan, &s)?;
        stress = Some(info);
        o
    } else if plan.kmesh.is_some() {
        match plan.route {
            PeriodicRoute::Rhf => run_krhf(cfg, plan, &s),
            PeriodicRoute::Rks => run_krks(cfg, plan, &s),
            PeriodicRoute::Uhf => run_kuhf(cfg, plan, &s),
            PeriodicRoute::Uks => run_kuks(cfg, plan, &s),
            PeriodicRoute::Roks | PeriodicRoute::Rohf => run_kro(cfg, plan, &s),
            PeriodicRoute::Mp2 | PeriodicRoute::Drpa => run_kcorr(cfg, plan, &s),
        }?
    } else {
        match plan.route {
            PeriodicRoute::Rhf => run_gamma_rhf(cfg, plan, &s),
            PeriodicRoute::Rks => run_gamma_rks(cfg, plan, &s),
            PeriodicRoute::Uhf | PeriodicRoute::Uks | PeriodicRoute::Rohf | PeriodicRoute::Roks => {
                run_gamma_open(cfg, plan, &s)
            }
            PeriodicRoute::Mp2 | PeriodicRoute::Drpa => run_gamma_corr(cfg, plan, &s),
        }?
    };
    crate::print_and_note_certificate(&periodic_certificate(plan, &out));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.run_end(
            out.energy,
            out.converged,
            if out.converged {
                "converged"
            } else {
                "not_converged"
            },
            run_end_extra(cfg, &out, stress.as_ref(), opt.as_ref()),
        );
    }
    Ok(())
}

/// The periodic certificate of a finished run: capability `<route>-gamma` /
/// `<route>-kpts` (`ferric_pbc::certificate`, ungraded), the J/K route, the
/// exchange-divergence treatment and the k-point mesh.
fn periodic_certificate(
    plan: &PeriodicPlan,
    out: &Outcome,
) -> ferric_core::certificate::Certificate {
    let capability = format!(
        "{}-{}",
        plan.route.label().to_lowercase(),
        if plan.kmesh.is_some() {
            "kpts"
        } else {
            "gamma"
        }
    );
    let (jk, aux) = match &plan.jk {
        PeriodicJk::Dense { .. } => ("dense", None),
        PeriodicJk::RsGdf { auxbasis, .. } => ("rsgdf", Some(auxbasis.as_str())),
    };
    let mesh = plan.kmesh.map(|([a, b, c], centring)| {
        let name = match centring {
            MeshCentring::Gamma => "gamma",
            MeshCentring::MonkhorstPack => "mp",
        };
        ((a, b, c), name)
    });
    // Handlers that do not report an iteration count (optimization, stress)
    // build the certificate converged and add the warning here.
    let mut c = ferric_pbc::certificate::pbc_certificate(
        &capability,
        jk,
        aux,
        exx_name(plan.exxdiv),
        mesh,
        out.converged || out.iterations.is_none(),
        out.iterations.unwrap_or(0),
    )
    .with_build(ferric_core::certificate::BuildStamp::new(
        ferric_build_info::VERSION,
        ferric_build_info::COMMIT,
        ferric_build_info::DIRTY,
    ));
    if !out.converged && out.iterations.is_none() {
        c.push_warning("did not converge (iteration count not reported on this route)");
    }
    c
}

/// The `run_end` record's `extra`; a `[cell] stress = true` run adds the
/// tensor (rows/columns Cartesian x, y, z of the lattice frame) in
/// Hartree/Bohr^3 and GPa; a `task = "optimize"` run adds the returned
/// geometry (Bohr) and the analytic gradient evaluated there (Hartree/Bohr
/// per cell), full precision; with `[optimize] cell` also the final lattice
/// (Bohr), volume, stress (Hartree/Bohr^3 and GPa), pressure and enthalpy, and
/// one record per evaluated cell.
fn run_end_extra(
    cfg: &Config,
    out: &Outcome,
    stress: Option<&StressInfo>,
    opt: Option<&OptimizeInfo>,
) -> serde_json::Value {
    let mut extra = serde_json::json!({
        "method": cfg.method.kind,
        "task": cfg.method.task,
        "periodic": true,
        "energy_is": out.energy_is,
        "energy_unit": "hartree_per_cell",
    });
    if let Some(info) = stress {
        extra["stress_requested"] = serde_json::json!(true);
        extra["scf_iterations"] = serde_json::json!(info.iterations);
    }
    if let Some(sigma) = stress.and_then(|i| i.sigma.as_ref()) {
        extra["stress_hartree_per_bohr3"] = serde_json::json!(sigma);
        extra["stress_gpa"] = serde_json::json!(stress_gpa(sigma));
        extra["stress_unit"] = serde_json::json!("hartree_per_bohr3");
    }
    if let Some(o) = opt {
        extra["final_geometry_bohr"] = serde_json::json!(o.geometry_bohr);
        extra["final_gradient_hartree_per_bohr"] = serde_json::json!(o.gradient);
        if let Some(c) = &o.cell {
            extra["optimize_cell"] = serde_json::json!(c.mode);
            extra["external_pressure_gpa"] = serde_json::json!(c.pressure_gpa);
            extra["final_lattice_bohr"] = serde_json::json!(c.lattice_bohr);
            extra["final_volume_bohr3"] = serde_json::json!(c.volume_bohr3);
            extra["final_stress_hartree_per_bohr3"] = serde_json::json!(c.sigma);
            extra["final_stress_gpa"] = serde_json::json!(stress_gpa(&c.sigma));
            extra["final_pressure_gpa"] = serde_json::json!(pressure_gpa(&c.sigma));
            extra["final_stress_asymmetry_gpa"] = serde_json::json!(
                ferric_pbc::cellopt::antisymmetric_max(&c.sigma)
                    * ferric_core::units::HARTREE_PER_BOHR3_TO_GPA
            );
            extra["final_enthalpy_hartree"] = serde_json::json!(c.enthalpy);
            extra["final_stress_residual_gpa"] = serde_json::json!(c.stress_residual_gpa);
            extra["final_optimizer_vector"] = serde_json::json!(c.optimizer_vector);
            extra["final_enthalpy_gradient"] = serde_json::json!(c.enthalpy_gradient);
            extra["cell_evaluations"] = serde_json::json!(c.evaluations);
        }
    }
    extra
}

/// What a `task = "optimize"` run adds to the run log: the returned geometry
/// (Bohr, flat `[x0, y0, z0, x1, ...]`) and the analytic gradient evaluated at
/// exactly that geometry (same layout, Hartree/Bohr per cell).
struct OptimizeInfo {
    geometry_bohr: Vec<f64>,
    gradient: Vec<f64>,
    /// A variable-cell run's final cell (`[optimize] cell`); `None` at a
    /// fixed lattice.
    cell: Option<CellInfo>,
}

/// What a variable-cell optimization adds to the run log: the final lattice,
/// its stress and enthalpy, and every evaluated cell.
struct CellInfo {
    mode: &'static str,
    pressure_gpa: f64,
    lattice_bohr: Mat3,
    volume_bohr3: f64,
    sigma: Mat3,
    enthalpy: f64,
    stress_residual_gpa: f64,
    /// The optimizer vector `[r~, cell DOFs]` and the gradient of the enthalpy
    /// with respect to it at the returned cell (`ferric_pbc::cellopt`).
    optimizer_vector: Vec<f64>,
    enthalpy_gradient: Vec<f64>,
    evaluations: Vec<serde_json::Value>,
}

// ───────────────────────────────────────────────────────────────── setup ──

/// A validated cell, orbital basis and (RS-GDF) aux basis.
struct Setup {
    bs: BasisSet,
    cell: Cell,
    prep: PreparedBasis,
    /// RS-GDF aux basis on the cell's atoms; `None` = dense AFT.
    aux: Option<PreparedBasis>,
    /// The aux basis set `aux` was prepared from (re-placed on the atoms at
    /// every optimization step).
    aux_bs: Option<BasisSet>,
    /// Nuclear-attraction Ewald split (Bohr⁻¹), resolved.
    omega_bohr: f64,
}

fn load_basis(cfg: &Config) -> Result<BasisSet, CliError> {
    if let Some(name) = &cfg.basis.name {
        basis::bundled(name)
    } else if let Some(path) = &cfg.basis.path {
        basis::load_g94(path)
    } else {
        Err(FerricError::Basis("no basis specified".into()))
    }
    .map_err(CliError::msg)
}

fn setup(cfg: &Config, plan: &PeriodicPlan) -> Result<Setup, CliError> {
    let mut mol = Molecule::load_xyz_with_charge(
        &cfg.molecule.xyz,
        cfg.molecule.charge,
        cfg.molecule.multiplicity,
    )
    .map_err(CliError::msg)?;
    let bs = load_basis(cfg)?;
    // The ECP (if the basis carries one) is applied before the Cell is built;
    // periodic_hcore(_kpts) adds the lattice-summed V_ECP and re-checks it.
    mol.apply_ecp(&bs);
    if plan.route.closed_shell() {
        let nelec = mol.nelec();
        if nelec <= 0 || nelec % 2 != 0 {
            return Err(CliError::msg(format!(
                "[cell]: {nelec} electrons per cell; the periodic {} driver is closed-shell \
                 and needs a positive even count (use method.kind = \"uhf\"/\"rohf\")",
                plan.route.label()
            )));
        }
    }
    let cell =
        Cell::new(mol, plan.lattice_bohr).map_err(|e| CliError::msg(format!("[cell]: {e}")))?;
    let prep = PreparedBasis::new(cell.mol(), &bs).map_err(CliError::msg)?;
    let (aux, aux_bs) = match &plan.jk {
        PeriodicJk::Dense { max_eri_bytes } => {
            // The Gamma dense tensor is refused before any lattice sum (the
            // Rust builder re-checks the same bound). The k-point builders
            // size and check their own kernels.
            if plan.kmesh.is_none() {
                let nao = prep.nbasis();
                let f = plan.functional.as_deref();
                let rsh = matches!(
                    plan.route,
                    PeriodicRoute::Rks | PeriodicRoute::Uks | PeriodicRoute::Roks
                ) && f.is_some_and(ferric_pbc::rsh::is_range_separated);
                // A Gamma meta-GGA force (optimize) or stress builds the 1x1x1
                // complex kernels of the routed derivative (`gamma_mgga`), the
                // same 32 nao^4 bytes as the attenuated exchange (as the Python
                // preflight counts).
                let mgga_deriv = (plan.optimize || plan.stress)
                    && matches!(
                        plan.route,
                        PeriodicRoute::Rks | PeriodicRoute::Uks | PeriodicRoute::Roks
                    )
                    && f.is_some_and(ferric_pbc::dft::is_meta_gga_name);
                let need = ferric_pbc::gamma_rsh::gamma_dense_bytes(nao, rsh || mgga_deriv);
                if need > *max_eri_bytes as u128 {
                    return Err(CliError::msg(format!(
                        "[cell]: the dense AFT ERI tensors need {need} bytes (nao = {nao}) > \
                         max_eri_gb cap {max_eri_bytes} bytes. This path is a toy-scale \
                         oracle; use jk = \"rsgdf\" with an auxbasis for larger cells."
                    )));
                }
            }
            (None, None)
        }
        PeriodicJk::RsGdf { auxbasis, .. } => {
            let a = basis::bundled(auxbasis).map_err(|e| {
                CliError::msg(format!(
                    "[cell] auxbasis {auxbasis:?} is not a bundled basis: {e}"
                ))
            })?;
            let p = PreparedBasis::new(cell.mol(), &a).map_err(|e| {
                CliError::msg(format!(
                    "[cell] auxbasis {auxbasis:?} cannot be placed on this cell: {e}"
                ))
            })?;
            (Some(p), Some(a))
        }
    };
    let omega_bohr = default_hcore_omega(plan, &cell);
    Ok(Setup {
        bs,
        cell,
        prep,
        aux,
        aux_bs,
        omega_bohr,
    })
}

/// The nuclear-attraction split: an explicit `[cell] omega`, else the
/// default, whose cap follows an explicit RS-GDF ω (absent: `for_cell`, bit
/// for bit).
fn default_hcore_omega(plan: &PeriodicPlan, cell: &Cell) -> f64 {
    match plan.omega_bohr {
        Some(w) => w,
        None => PeriodicHcoreConfig::for_cell_and_gdf_omega(cell, gdf_omega_bohr(plan)).omega,
    }
}

fn exx_name(exx: ExxDiv) -> &'static str {
    match exx {
        ExxDiv::Ewald => "ewald",
        ExxDiv::None => "none",
    }
}

fn jk_name(plan: &PeriodicPlan) -> String {
    match &plan.jk {
        PeriodicJk::Dense { .. } => "dense".into(),
        PeriodicJk::RsGdf { auxbasis, .. } => format!("rsgdf (aux: {auxbasis})"),
    }
}

/// The opt-in RS-GDF range split's λ (`None` = off, or dense J/K).
fn range_split_lambda(plan: &PeriodicPlan) -> Option<f64> {
    match &plan.jk {
        PeriodicJk::Dense { .. } => None,
        PeriodicJk::RsGdf { range_split, .. } => *range_split,
    }
}

/// The explicit RS-GDF Ewald split (Bohr⁻¹; `None` = the library default,
/// or dense J/K).
fn gdf_omega_bohr(plan: &PeriodicPlan) -> Option<f64> {
    match &plan.jk {
        PeriodicJk::Dense { .. } => None,
        PeriodicJk::RsGdf { gdf_omega_bohr, .. } => *gdf_omega_bohr,
    }
}

/// The RS-GDF Ewald split every build of this run uses (Bohr⁻¹).
fn rsgdf_omega(plan: &PeriodicPlan) -> f64 {
    gdf_omega_bohr(plan).unwrap_or(DEFAULT_RSGDF_OMEGA)
}

/// `[cell] gdf_omega = "auto"` was written (kept `true` after resolution so
/// the header can say where the value came from).
fn gdf_omega_is_auto(plan: &PeriodicPlan) -> bool {
    match &plan.jk {
        PeriodicJk::Dense { .. } => false,
        PeriodicJk::RsGdf { gdf_omega_auto, .. } => *gdf_omega_auto,
    }
}

/// Resolve `gdf_omega = "auto"` to a number with the cost model of
/// `ferric_pbc::rsgdf::auto_omega` (Gamma-point energy runs only; the plan
/// refuses it elsewhere). `None` = nothing to resolve. The returned plan is
/// the input with `gdf_omega_bohr` filled in, and `s.omega_bohr` (the hcore
/// default, which follows the RS-GDF ω through its cap) is recomputed
/// exactly as for an explicit value; the cell and bases do not depend on ω.
fn resolve_auto_gdf_omega(
    plan: &PeriodicPlan,
    s: &mut Setup,
) -> Result<Option<PeriodicPlan>, CliError> {
    if !gdf_omega_is_auto(plan) || gdf_omega_bohr(plan).is_some() {
        return Ok(None);
    }
    let Some(aux) = s.aux.as_ref() else {
        return Err(CliError::msg(
            "internal: gdf_omega = \"auto\" without an RS-GDF aux basis",
        ));
    };
    // `rsgdf_config` would refuse (the value is not resolved yet); the
    // chooser ignores `omega` anyway.
    let base = RsGdfConfig {
        exxdiv: plan.exxdiv,
        sr_column_rotation: sr_column_rotation(plan),
        budget_bytes: budget_bytes(plan),
        range_split: range_split_lambda(plan).map(RangeSplit::new),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let chosen = auto_rsgdf_omega(&s.cell, &s.prep, aux, &base)
        .map_err(|e| CliError::msg(format!("[cell] gdf_omega = \"auto\": {e}")))?;
    let table: Vec<String> = chosen
        .candidates
        .iter()
        .map(|c| format!("{}:{:.1}s", c.omega, c.predicted_s))
        .collect();
    eprintln!(
        "[ferric] gdf_omega = \"auto\" -> {} Bohr^-1 in {:.2} s (predicted SR3+LR: {})",
        chosen.omega,
        t0.elapsed().as_secs_f64(),
        table.join(" ")
    );
    let mut out = plan.clone();
    if let PeriodicJk::RsGdf { gdf_omega_bohr, .. } = &mut out.jk {
        *gdf_omega_bohr = Some(chosen.omega);
    }
    s.omega_bohr = default_hcore_omega(&out, &s.cell);
    Ok(Some(out))
}

fn budget_bytes(plan: &PeriodicPlan) -> Option<usize> {
    match &plan.jk {
        PeriodicJk::Dense { .. } => None,
        PeriodicJk::RsGdf { budget_bytes, .. } => *budget_bytes,
    }
}

fn max_eri_bytes(plan: &PeriodicPlan) -> usize {
    match &plan.jk {
        PeriodicJk::Dense { max_eri_bytes } => *max_eri_bytes,
        PeriodicJk::RsGdf { .. } => ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_MAX_BYTES,
    }
}

/// The header every periodic printout starts with: method, cell, mesh.
fn print_header(cfg: &Config, plan: &PeriodicPlan, s: &Setup) {
    let method = match &plan.functional {
        Some(f) => format!("{}[{f}]", plan.route.label()),
        None => plan.route.label().to_string(),
    };
    let point = if plan.kmesh.is_some() {
        "k-point"
    } else {
        "Gamma point"
    };
    println!(
        "Periodic {method}/{} on {} ({point})",
        s.bs.name, cfg.molecule.xyz
    );
    println!(
        "  lattice    (Bohr, rows{})",
        if plan.unit_bohr {
            ""
        } else {
            "; converted from Angstrom"
        }
    );
    for r in &plan.lattice_bohr {
        println!("               [{:14.8} {:14.8} {:14.8}]", r[0], r[1], r[2]);
    }
    println!("  volume     = {:.6} Bohr^3", s.cell.volume());
    match plan.kmesh {
        Some((n, c)) => println!(
            "  kmesh      = {}x{}x{} ({}, nk = {})",
            n[0],
            n[1],
            n[2],
            match c {
                MeshCentring::Gamma => "Gamma-centred",
                MeshCentring::MonkhorstPack => "Monkhorst-Pack",
            },
            n[0] * n[1] * n[2]
        ),
        None => println!("  kmesh      = Gamma point only"),
    }
    println!("  exxdiv     = {}", exx_name(plan.exxdiv));
    println!("  jk         = {}", jk_name(plan));
    if matches!(plan.jk, PeriodicJk::RsGdf { .. }) {
        print_rsgdf_knobs(plan);
    }
    // Resolved in `resolve_sr_column_rotation`; the rotated-column counts
    // are in the stage table's counters.
    println!("  sr_column_rotation = {}", plan.sr_column_rotation_note);
    println!("  nbasis     = {}", s.prep.nbasis());
}

/// The RS-GDF knobs of the header (range split, Ewald split).
fn print_rsgdf_knobs(plan: &PeriodicPlan) {
    match range_split_lambda(plan) {
        Some(l) => println!("  range_split= on (lambda = {l})"),
        None => println!("  range_split= off"),
    }
    let note = match (gdf_omega_bohr(plan), gdf_omega_is_auto(plan)) {
        (Some(_), true) => " (auto: chosen from the cell's cost model)",
        (Some(_), false) => "",
        (None, _) => " (default)",
    };
    println!("  gdf_omega  = {} Bohr^-1{note}", rsgdf_omega(plan));
}

/// The resolved SR column rotation of the hcore and RS-GDF builds (Gamma and
/// k-point), passed EXPLICITLY (`On` / `Off`, never the library's `Auto`):
/// the plan only turns it on for a `jk = "rsgdf"` run
/// (`resolve_sr_column_rotation`); an optimize run's hcore, fit and gradient
/// all walk the same rotated shells.
fn sr_column_rotation(plan: &PeriodicPlan) -> SrColumnRotation {
    if plan.sr_column_rotation {
        SrColumnRotation::on()
    } else {
        SrColumnRotation::Off
    }
}

fn print_madelung(plan: &PeriodicPlan, v_m: f64) {
    println!(
        "  madelung   = {:.10} ({})",
        v_m,
        match plan.exxdiv {
            ExxDiv::Ewald => "applied",
            ExxDiv::None => "not applied, exxdiv = none",
        }
    );
}

fn warn_unconverged(what: &str, iterations: usize) {
    eprintln!(
        "warning: the periodic {what} SCF did not converge in {iterations} iterations — the \
         energy above must not be quoted"
    );
}

// ─────────────────────────────────────────────────────── stage timings ──

/// The RS-GDF aux-metric line (Gamma or k-point), when the run built one:
/// the drop count decides whether two codes' energies are comparable
/// (FINDINGS "Real-size benchmark plan").
fn print_aux_counts(t: &PbcTimings) {
    if let (Some(naux), Some(kept), Some(dropped)) = (
        t.counter("rsgdf naux"),
        t.counter("rsgdf naux kept"),
        t.counter("rsgdf aux dropped"),
    ) {
        println!(
            "  aux metric = naux {naux}, kept {kept}, dropped {dropped} (eigenvalue <= lindep)"
        );
    } else if let (Some(naux), Some(dropped)) = (
        t.counter("k rsgdf naux"),
        t.counter("k rsgdf aux dropped (max over q)"),
    ) {
        println!("  aux metric = naux {naux}, dropped {dropped} (max over q classes)");
    }
}

fn fmt_cpu(c: Option<f64>) -> String {
    c.map_or_else(|| "     n/a".to_string(), |v| format!("{v:8.3}"))
}

/// One table row per stage: name, wall s, cpu s, calls.
fn print_stage_rows(list: &[ferric_pbc::timing::StageTiming]) {
    for st in list {
        println!(
            "    {:<44} {:10.3} {} {:>7}",
            st.name,
            st.wall_s,
            fmt_cpu(st.cpu_s),
            st.calls
        );
    }
}

/// The run-log form of a stage list.
fn stages_json(list: &[ferric_pbc::timing::StageTiming]) -> Vec<serde_json::Value> {
    list.iter()
        .map(|st| {
            serde_json::json!({
                "name": st.name,
                "wall_s": st.wall_s,
                "cpu_s": st.cpu_s,
                "calls": st.calls,
            })
        })
        .collect()
}

/// The stage table (leaf stages, the unattributed remainder, the total), the
/// sub-stage breakdown and the counters, on stdout and as a
/// `periodic_timings` run-log record. Timings are observation only
/// (`ferric_pbc::timing`).
fn report_timings(t: &PbcTimings) {
    println!("  stage timings (wall s, cpu s, calls):");
    print_stage_rows(&t.stages);
    let other = (t.wall_s - t.stage_wall_sum()).max(0.0);
    println!(
        "    {:<44} {:10.3}",
        "other (SCF linear algebra, bookkeeping)", other
    );
    println!("    {:<44} {:10.3} {}", "total", t.wall_s, fmt_cpu(t.cpu_s));
    if !t.substages.is_empty() {
        println!("  sub-stages (breakdown inside the stages above; not in the total):");
        print_stage_rows(&t.substages);
    }
    if !t.counters.is_empty() {
        println!("  counters:");
        for (name, v) in &t.counters {
            println!("    {name:<44} {v:>14}");
        }
    }
    if let Some(rl) = ferric_scf::runlog::log() {
        let stages = stages_json(&t.stages);
        let substages = stages_json(&t.substages);
        let counters: serde_json::Map<String, serde_json::Value> = t
            .counters
            .iter()
            .map(|(n, v)| (n.to_string(), serde_json::Value::from(*v)))
            .collect();
        rl.note(
            "periodic_timings",
            serde_json::json!({
                "wall_s": t.wall_s,
                "cpu_s": t.cpu_s,
                "unattributed_wall_s": other,
                "stages": stages,
                "substages": substages,
                "counters": counters,
            }),
        );
    }
}

// ─────────────────────────────────────────────────────── Gamma integrals ──

fn gamma_scf_config(plan: &PeriodicPlan) -> RhfConfig {
    RhfConfig::periodic(plan.density_conv, plan.max_iter)
}

/// The Gamma J/K (and ov-integral) source, built with the run's `exxdiv`.
enum GammaInts {
    Dense(Box<DenseAftEri>),
    RsGdf(Box<RsGdf>),
}

impl GammaInts {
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
    /// The hcore config `hc` was built with (a gradient rebuilds the SR/LR
    /// truncation from it).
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

/// hcore + the Gamma J/K. `for_gradient`: build RS-GDF with
/// `RsGdf::build_for_gradient` (bitwise the energy's B plus the metric pieces
/// the RS-GDF forces need); no effect on the dense path.
fn gamma_system(
    plan: &PeriodicPlan,
    s: &Setup,
    for_gradient: bool,
) -> Result<GammaSystem, FerricError> {
    let hcfg = PeriodicHcoreConfig {
        sr_column_rotation: sr_column_rotation(plan),
        ..PeriodicHcoreConfig::with_omega(s.omega_bohr)
    };
    let hc = periodic_hcore(&s.cell, &s.prep, &hcfg)?;
    let ints = match &s.aux {
        None => GammaInts::Dense(Box::new(DenseAftEri::build(
            &s.cell,
            &s.prep,
            &hc.s,
            plan.exxdiv,
            DEFAULT_DENSE_AFT_PRECISION,
            max_eri_bytes(plan),
        )?)),
        Some(aux) => {
            // The plan carries a range split into a force run only for the
            // routes `ferric_pbc::rsgdf::split_gate` anchors (`periodic_plan`
            // gates it); the library Gamma forces follow the split. The
            // k-point build takes it through `krsgdf_config`.
            let cfg = RsGdfConfig {
                exxdiv: plan.exxdiv,
                sr_column_rotation: sr_column_rotation(plan),
                ..rsgdf_config(plan)
            };
            let gdf = if for_gradient {
                RsGdf::build_for_gradient(&s.cell, &s.prep, aux, &hc.s, &cfg)?
            } else {
                RsGdf::build(&s.cell, &s.prep, aux, &hc.s, &cfg)?
            };
            GammaInts::RsGdf(Box::new(gdf))
        }
    };
    Ok(GammaSystem { hcfg, hc, ints })
}

/// Closed-shell Gamma RHF on injected J/K (the `run_rhf_gamma` assembly).
fn inject_rhf<'a>(
    cell: &Cell,
    prep: &PreparedBasis,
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
    let bounds = SchwarzBounds::compute(op, prep)?;
    let ctx = ParallelContext::default();
    ferric_scf::rhf::solve_rhf_injected(&ctx, cell.mol(), prep, op, &bounds, cfg, inj)
}

/// Gamma RHF on `sys` (not required to converge; the caller decides).
fn gamma_rhf_scf(s: &Setup, sys: &GammaSystem, cfg: &RhfConfig) -> Result<ScfResult, FerricError> {
    match &sys.ints {
        GammaInts::Dense(e) => inject_rhf(
            &s.cell,
            &s.prep,
            &sys.hc,
            cfg,
            Box::new(e.j_builder()),
            Box::new(e.k_builder()),
        ),
        GammaInts::RsGdf(g) => inject_rhf(
            &s.cell,
            &s.prep,
            &sys.hc,
            cfg,
            Box::new(g.j_builder()),
            Box::new(g.k_builder()),
        ),
    }
}

// ───────────────────────────────────────────────────────── Gamma SCF ──

/// Gamma RHF: `(scf, E_nn, v_M, stage timings)`.
fn gamma_rhf_driver(
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(ScfResult, f64, f64, PbcTimings), FerricError> {
    let total = StageClock::start();
    let sys = gamma_system(plan, s, false)?;
    let r = gamma_rhf_scf(s, &sys, &gamma_scf_config(plan))?;
    // Reported for both exxdiv settings (the builders only store it for
    // Ewald), as `run_rhf_gamma` does.
    let v_m = ferric_pbc::ewald::madelung_constant(&s.cell)?;
    let t = sys.timings(&[], &total);
    Ok((r, sys.hc.enn, v_m, t))
}

fn run_gamma_rhf(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let (r, enn, v_m, t) = gamma_rhf_driver(plan, s).map_err(CliError::msg)?;
    print_header(cfg, plan, s);
    print_aux_counts(&t);
    crate::report_lindep(&r);
    println!("  iterations = {}", r.iterations);
    println!("  converged  = {}", r.converged);
    println!("  e_nuc      = {:.10} Hartree/cell (Ewald)", enn);
    print_madelung(plan, v_m);
    println!("  energy     = {:.10} Hartree/cell", r.energy);
    report_timings(&t);
    if !r.converged {
        warn_unconverged("RHF", r.iterations);
    }
    Ok(Outcome {
        energy: r.energy,
        converged: r.converged,
        energy_is: "total",
        iterations: Some(r.iterations),
    })
}

fn periodic_grid(plan: &PeriodicPlan) -> PeriodicGridConfig {
    PeriodicGridConfig {
        neighbour_cutoff: plan.neighbour_cutoff_bohr,
        neighbour_switch: plan.neighbour_switch_bohr,
        ..PeriodicGridConfig::with_size(plan.n_radial, plan.n_angular)
    }
}

// Driver configs, shared by the energy and optimize paths (a gradient must
// differentiate the SAME energy).

fn rks_config(plan: &PeriodicPlan) -> GammaRksConfig {
    let mut c = GammaRksConfig::new(plan.functional.as_deref().unwrap_or_default());
    (c.grid, c.exxdiv, c.scf) = (periodic_grid(plan), plan.exxdiv, gamma_scf_config(plan));
    c
}

fn uhf_config(plan: &PeriodicPlan) -> GammaUhfConfig {
    GammaUhfConfig {
        exxdiv: plan.exxdiv,
        ewald_start: plan.ewald_start,
        scf: gamma_scf_config(plan),
        initial_mos: None,
    }
}

fn rohf_config(plan: &PeriodicPlan) -> GammaRohfConfig {
    GammaRohfConfig {
        exxdiv: plan.exxdiv,
        ewald_start: plan.ewald_start,
        scf: gamma_scf_config(plan),
        initial_mos: None,
        solver: Default::default(),
    }
}

fn uks_config(plan: &PeriodicPlan) -> GammaUksConfig {
    let mut c = GammaUksConfig::new(plan.functional.as_deref().unwrap_or_default());
    (c.grid, c.exxdiv, c.ewald_start) = (periodic_grid(plan), plan.exxdiv, plan.ewald_start);
    c.scf = gamma_scf_config(plan);
    c
}

fn roks_config(plan: &PeriodicPlan) -> GammaRoksConfig {
    let mut c = GammaRoksConfig::new(plan.functional.as_deref().unwrap_or_default());
    (c.grid, c.exxdiv, c.ewald_start) = (periodic_grid(plan), plan.exxdiv, plan.ewald_start);
    // Keep GammaRoksConfig::new's hybrid level shift (and its 600 cap unless
    // [scf] max_iter was written): a DIIS robustness default that vanishes
    // at convergence (see its doc).
    c.scf = gamma_scf_config(plan)
        .with_level_shift(c.scf.level_shift)
        .with_max_iter(effective_max_iter(plan));
    c
}

/// Sizing of the Gamma range-separated exchange: the plan's own knobs.
fn rsh_sizing(plan: &PeriodicPlan) -> ferric_pbc::gamma_rsh::GammaRshSizing {
    ferric_pbc::gamma_rsh::GammaRshSizing {
        rsgdf_omega: rsgdf_config(plan).omega,
        budget_bytes: budget_bytes(plan),
        max_eri_bytes: max_eri_bytes(plan),
        range_split: range_split_lambda(plan).map(ferric_pbc::rsgdf::RangeSplit::new),
    }
}

/// Gamma RKS on `sys`: a range-separated hybrid takes the attenuated K of the
/// k = 0 exchange, any other functional the plain Gamma K (the energy path;
/// `task = "optimize"` is [`gamma_energy_and_gradient`]).
fn gamma_rks_for(
    plan: &PeriodicPlan,
    s: &Setup,
    sys: &GammaSystem,
    c: &GammaRksConfig,
) -> Result<ferric_pbc::GammaRksResult, FerricError> {
    ferric_pbc::gamma_rsh::gamma_rks_any(
        &s.cell,
        &s.prep,
        &sys.hc,
        sys.ints.scf(),
        s.aux.as_ref(),
        rsh_sizing(plan),
        c,
    )
}

/// Gamma RKS: `(result, E_nn, stage timings)`.
fn gamma_rks_driver(
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(ferric_pbc::GammaRksResult, f64, PbcTimings), FerricError> {
    let total = StageClock::start();
    let sys = gamma_system(plan, s, false)?;
    let c = rks_config(plan);
    let r = gamma_rks_for(plan, s, &sys, &c)?;
    let t = sys.timings(&[&r.timings], &total);
    Ok((r, sys.hc.enn, t))
}

fn run_gamma_rks(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let (r, enn, t) = gamma_rks_driver(plan, s).map_err(CliError::msg)?;
    print_header(cfg, plan, s);
    print_aux_counts(&t);
    crate::report_lindep(&r.scf);
    println!(
        "  grid       = {} points ({}x{}, {} {:.4} Bohr), {:.8} electrons",
        r.n_grid_points,
        plan.n_radial,
        plan.n_angular,
        if periodic_grid(plan).exact_support() {
            "exact partition, images to"
        } else {
            "neighbour cutoff"
        },
        r.neighbour_cutoff,
        r.electrons_on_grid
    );
    println!("  iterations = {}", r.scf.iterations);
    println!("  converged  = {}", r.scf.converged);
    println!("  e_nuc      = {:.10} Hartree/cell (Ewald)", enn);
    print_madelung(plan, r.madelung);
    println!(
        "  E_xc       = {:.10} Hartree/cell (exact exchange a_x = {})",
        r.e_xc, r.exact_exchange_fraction
    );
    println!("  energy     = {:.10} Hartree/cell", r.scf.energy);
    report_timings(&t);
    if !r.scf.converged {
        warn_unconverged("RKS", r.scf.iterations);
    }
    Ok(Outcome {
        energy: r.scf.energy,
        converged: r.scf.converged,
        energy_is: "total",
        iterations: Some(r.scf.iterations),
    })
}

/// The common part of every Gamma open-shell driver's result.
struct OpenParts {
    scf: ScfResult,
    none_stage: Option<ScfResult>,
    madelung: f64,
    nocc: (usize, usize),
    s2: f64,
    gap_alpha: Option<f64>,
    gap_beta: Option<f64>,
    gaps_satisfied: bool,
    /// KS only: (E_xc, a_x, grid points, electrons on grid).
    ks: Option<(f64, f64, Option<(usize, f64)>)>,
    /// KS only: the driver's grid / AO-cache / XC stages (else empty).
    ks_timings: PbcTimings,
}

fn gamma_open_driver(
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(OpenParts, f64, PbcTimings), FerricError> {
    let total = StageClock::start();
    let sys = gamma_system(plan, s, false)?;
    let ints = sys.ints.scf();
    let parts = match plan.route {
        PeriodicRoute::Uhf => {
            let c = uhf_config(plan);
            let r = gamma_uhf(&s.cell, &s.prep, &sys.hc, ints, &c)?;
            OpenParts {
                gap_alpha: r.gaps.gap_alpha,
                gap_beta: r.gaps.gap_beta,
                gaps_satisfied: r.gaps.satisfied(),
                scf: r.scf,
                none_stage: r.none_stage,
                madelung: r.madelung,
                nocc: r.nocc,
                s2: r.s2,
                ks: None,
                ks_timings: PbcTimings::default(),
            }
        }
        PeriodicRoute::Rohf => {
            let c = rohf_config(plan);
            let r = gamma_rohf(&s.cell, &s.prep, &sys.hc, ints, &c)?;
            OpenParts {
                gap_alpha: r.gaps.gap_alpha,
                gap_beta: r.gaps.gap_beta,
                gaps_satisfied: r.gaps.satisfied(),
                scf: r.scf,
                none_stage: r.none_stage,
                madelung: r.madelung,
                nocc: r.nocc,
                s2: r.s2,
                ks: None,
                ks_timings: PbcTimings::default(),
            }
        }
        PeriodicRoute::Uks => {
            // A range-separated hybrid takes the attenuated K of the k = 0
            // exchange (energy only; `task = "optimize"` was refused at plan
            // time), any other functional the plain Gamma K.
            let c = uks_config(plan);
            let r = ferric_pbc::gamma_rsh::gamma_uks_any(
                &s.cell,
                &s.prep,
                &sys.hc,
                ints,
                s.aux.as_ref(),
                rsh_sizing(plan),
                &c,
            )?;
            OpenParts {
                ks_timings: r.timings,
                gap_alpha: r.gaps.gap_alpha,
                gap_beta: r.gaps.gap_beta,
                gaps_satisfied: r.gaps.satisfied(),
                ks: Some((
                    r.e_xc,
                    r.exact_exchange_fraction,
                    r.grid
                        .as_ref()
                        .map(|g| (g.n_grid_points, g.electrons_on_grid)),
                )),
                scf: r.scf,
                none_stage: r.none_stage,
                madelung: r.madelung,
                nocc: r.nocc,
                s2: r.s2,
            }
        }
        PeriodicRoute::Roks => {
            // A range-separated hybrid takes the attenuated K of the k = 0
            // exchange, any other functional the plain Gamma K.
            let c = roks_config(plan);
            let r = ferric_pbc::gamma_rsh::gamma_roks_any(
                &s.cell,
                &s.prep,
                &sys.hc,
                ints,
                s.aux.as_ref(),
                rsh_sizing(plan),
                &c,
            )?;
            OpenParts {
                ks_timings: r.timings,
                gap_alpha: r.gaps.gap_alpha,
                gap_beta: r.gaps.gap_beta,
                gaps_satisfied: r.gaps.satisfied(),
                ks: Some((
                    r.e_xc,
                    r.exact_exchange_fraction,
                    r.grid
                        .as_ref()
                        .map(|g| (g.n_grid_points, g.electrons_on_grid)),
                )),
                scf: r.scf,
                none_stage: r.none_stage,
                madelung: r.madelung,
                nocc: r.nocc,
                s2: r.s2,
            }
        }
        other => {
            return Err(FerricError::General(format!(
                "internal: {} is not an open-shell periodic route",
                other.label()
            )))
        }
    };
    let t = sys.timings(&[&parts.ks_timings], &total);
    Ok((parts, sys.hc.enn, t))
}

fn fmt_gap(g: Option<f64>) -> String {
    g.map_or_else(|| "n/a".into(), |v| format!("{v:.6}"))
}

fn ewald_start_name(plan: &PeriodicPlan) -> &'static str {
    match (plan.exxdiv, plan.ewald_start) {
        (ExxDiv::None, _) => "n/a (exxdiv = none)",
        (ExxDiv::Ewald, ferric_pbc::EwaldStart::Staged) => "staged",
        (ExxDiv::Ewald, ferric_pbc::EwaldStart::Direct) => "direct",
    }
}

fn run_gamma_open(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let (p, enn, t) = gamma_open_driver(plan, s).map_err(CliError::msg)?;
    print_header(cfg, plan, s);
    print_aux_counts(&t);
    crate::report_lindep(&p.scf);
    println!(
        "  mult       = {} (nalpha={}, nbeta={} per cell)",
        cfg.molecule.multiplicity, p.nocc.0, p.nocc.1
    );
    println!("  ewald_start= {}", ewald_start_name(plan));
    if let Some((_, _, Some((npts, nel)))) = p.ks {
        println!(
            "  grid       = {npts} points ({}x{}), {nel:.8} electrons",
            plan.n_radial, plan.n_angular
        );
    }
    if let Some(ns) = &p.none_stage {
        println!(
            "  none stage = {:.10} Hartree/cell ({} iterations, exxdiv = none)",
            ns.energy, ns.iterations
        );
    }
    println!("  iterations = {}", p.scf.iterations);
    println!("  converged  = {}", p.scf.converged);
    println!("  e_nuc      = {:.10} Hartree/cell (Ewald)", enn);
    print_madelung(plan, p.madelung);
    if let Some((e_xc, a_x, _)) = p.ks {
        println!("  E_xc       = {e_xc:.10} Hartree/cell (exact exchange a_x = {a_x})");
    }
    println!("  energy     = {:.10} Hartree/cell", p.scf.energy);
    println!("  <S^2>      = {:.6}", p.s2);
    println!(
        "  gaps       = alpha {} / beta {} Hartree ({})",
        fmt_gap(p.gap_alpha),
        fmt_gap(p.gap_beta),
        if p.gaps_satisfied {
            "every gap >= the applied Madelung shift"
        } else {
            "a gap is BELOW the applied Madelung shift: possible Ewald-trap state"
        }
    );
    report_timings(&t);
    if !p.gaps_satisfied {
        eprintln!(
            "warning: a per-spin HOMO-LUMO gap is below the applied Madelung shift (the Gamma \
             Ewald-trap diagnostic); inspect the state before quoting this energy"
        );
    }
    if !p.scf.converged {
        warn_unconverged(plan.route.label(), p.scf.iterations);
    }
    Ok(Outcome {
        energy: p.scf.energy,
        converged: p.scf.converged,
        energy_is: "total",
        iterations: Some(p.scf.iterations),
    })
}

// ─────────────────────────────────────────────── Gamma MP2 / dRPA ──

fn den_name(d: Mp2Denominators) -> &'static str {
    match d {
        Mp2Denominators::MadelungShifted => "shifted",
        Mp2Denominators::Unshifted => "unshifted",
    }
}

fn denominators(plan: &PeriodicPlan) -> Result<Mp2Denominators, CliError> {
    plan.denominators
        .ok_or_else(|| CliError::msg("internal: periodic correlation without [cell] denominators"))
}

/// The numbers both Gamma correlation drivers return.
struct CorrParts {
    corr: f64,
    total: f64,
    os_ss: Option<(f64, f64)>,
    madelung: f64,
    occ_shift: f64,
    nocc_active: usize,
    nvir: usize,
    naux: Option<usize>,
    quad_points: Option<usize>,
}

fn gamma_corr_driver(
    plan: &PeriodicPlan,
    s: &Setup,
    den: Mp2Denominators,
) -> Result<(ScfResult, CorrParts, PbcTimings), FerricError> {
    let total = StageClock::start();
    let sys = gamma_system(plan, s, false)?;
    let rhf = gamma_rhf_scf(s, &sys, &gamma_scf_config(plan))?;
    if !rhf.converged {
        return Err(FerricError::Convergence(format!(
            "the Gamma RHF reference did not converge in {} iterations (last E = {})",
            rhf.iterations, rhf.energy
        )));
    }
    let corr_clock = StageClock::start();
    let c = if plan.route == PeriodicRoute::Mp2 {
        let c = GammaMp2Config {
            frozen_core: plan.frozen_core,
            reference_exxdiv: plan.exxdiv,
            denominators: den,
            budget_bytes: budget_bytes(plan),
        };
        let r = gamma_mp2(&s.cell, &rhf, sys.ints.mp2(), &c)?;
        CorrParts {
            corr: r.mp2_corr,
            total: r.total_energy,
            os_ss: Some((r.components.e_os, r.components.e_ss)),
            madelung: r.madelung,
            occ_shift: r.occ_shift,
            nocc_active: r.nocc_active,
            nvir: r.nvir,
            naux: r.naux,
            quad_points: None,
        }
    } else {
        let c = GammaDrpaConfig {
            frozen_core: plan.frozen_core,
            reference_exxdiv: plan.exxdiv,
            denominators: den,
            quad_points: plan.quad_points.unwrap_or(DEFAULT_GAMMA_DRPA_QUAD_POINTS),
            budget_bytes: budget_bytes(plan),
        };
        let r = gamma_drpa(&s.cell, &rhf, sys.ints.drpa(), &c)?;
        CorrParts {
            corr: r.drpa_corr,
            total: r.total_energy,
            os_ss: None,
            madelung: r.madelung,
            occ_shift: r.occ_shift,
            nocc_active: r.nocc_active,
            nvir: r.nvir,
            naux: r.naux,
            quad_points: r.quad_points,
        }
    };
    let mut corr_t = PbcTimings::default();
    let corr_stage = if plan.route == PeriodicRoute::Mp2 {
        "gamma MP2"
    } else {
        "gamma dRPA"
    };
    corr_t.stop(corr_stage, &corr_clock);
    let t = sys.timings(&[&corr_t], &total);
    Ok((rhf, c, t))
}

fn run_gamma_corr(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    // `[cell]` denominators are resolved for every correlated route, so this
    // never fails; resolved before the driver, which reports `FerricError`.
    let den = denominators(plan)?;
    let (rhf, c, t) = gamma_corr_driver(plan, s, den).map_err(CliError::msg)?;
    let label = plan.route.label();
    print_header(cfg, plan, s);
    print_aux_counts(&t);
    crate::report_lindep(&rhf);
    println!(
        "  denominators = {} (occupied shift {:.10})",
        den_name(den),
        c.occ_shift
    );
    println!(
        "  nocc_active = {}, nvir = {}{}{}",
        c.nocc_active,
        c.nvir,
        c.naux.map_or(String::new(), |n| format!(", naux = {n}")),
        c.quad_points
            .map_or(String::new(), |q| format!(", quad_points = {q}"))
    );
    print_madelung(plan, c.madelung);
    println!("  RHF energy = {:.10} Hartree/cell", rhf.energy);
    println!("  SCF iters  = {}", rhf.iterations);
    if let Some((os, ss)) = c.os_ss {
        println!("  E_os       = {os:.10} Hartree/cell");
        println!("  E_ss       = {ss:.10} Hartree/cell");
    }
    println!("  {label} corr   = {:.10} Hartree/cell", c.corr);
    println!("  Total      = {:.10} Hartree/cell", c.total);
    report_timings(&t);
    Ok(Outcome {
        energy: c.total,
        converged: rhf.converged,
        energy_is: "correlated_total",
        iterations: Some(rhf.iterations),
    })
}

// ─────────────────────────────────────────────────────── k-point SCF ──

fn k_mesh(plan: &PeriodicPlan, s: &Setup) -> Result<KPointMesh, CliError> {
    let Some((n, c)) = plan.kmesh else {
        return Err(CliError::msg("internal: k-point route without kmesh"));
    };
    KPointMesh::new(&s.cell, n, c).map_err(|e| CliError::msg(format!("[cell] kmesh: {e}")))
}

fn kscf_config(plan: &PeriodicPlan) -> KScfConfig {
    KScfConfig {
        max_iter: plan.max_iter,
        energy_conv: plan.energy_conv,
        grad_conv: plan.grad_conv,
        ..Default::default()
    }
}

fn kdense_config(plan: &PeriodicPlan) -> KDenseAftConfig {
    KDenseAftConfig {
        max_bytes: max_eri_bytes(plan),
        ..Default::default()
    }
}

/// The RS-GDF build settings shared by the Gamma and k-point builds: the
/// Ewald split, the budget and the range split (exxdiv: the library default;
/// the Gamma build sets its own).
fn rsgdf_config(plan: &PeriodicPlan) -> RsGdfConfig {
    RsGdfConfig {
        omega: rsgdf_omega(plan),
        budget_bytes: budget_bytes(plan),
        range_split: range_split_lambda(plan).map(RangeSplit::new),
        sr_column_rotation: sr_column_rotation(plan),
        ..Default::default()
    }
}

/// The k-point hcore settings of a run: the Ewald split of the setup and the
/// plan's resolved column rotation (on only with `jk = "rsgdf"`), so the
/// hcore and the RS-GDF fit of one run always agree.
fn khcore_config(plan: &PeriodicPlan, s: &Setup) -> PeriodicHcoreConfig {
    PeriodicHcoreConfig::with_omega(s.omega_bohr).with_sr_column_rotation(sr_column_rotation(plan))
}

fn krsgdf_config(plan: &PeriodicPlan) -> KRsGdfConfig {
    KRsGdfConfig {
        gdf: rsgdf_config(plan),
        ..Default::default()
    }
}

fn kjk_kind(s: &Setup) -> KJkKind {
    if s.aux.is_some() {
        KJkKind::RsGdf
    } else {
        KJkKind::Dense
    }
}

fn print_lindep(l: &ferric_pbc::LindepReport) {
    let mut kept = format!(
        "kept {}..{} per k ({} total)",
        l.min_kept, l.max_kept, l.total_kept
    );
    if l.near_noise_floor {
        kept.push_str(", NEAR the overlap noise floor");
    }
    println!("{}", ferric_scf::lindep::lindep_line(l.threshold, &kept));
}

/// k-point RHF: `(result, mesh Madelung constant)`.
fn krhf_config(plan: &PeriodicPlan, s: &Setup) -> KRhfConfig {
    let mut c = KRhfConfig::for_cell(&s.cell, plan.exxdiv);
    c.scf = kscf_config(plan);
    c.hcore = khcore_config(plan, s);
    (c.jk, c.dense, c.rsgdf) = (kjk_kind(s), kdense_config(plan), krsgdf_config(plan));
    c
}

fn krhf_driver(
    plan: &PeriodicPlan,
    s: &Setup,
    mesh: &KPointMesh,
) -> Result<(KScfResult, f64), FerricError> {
    let c = krhf_config(plan, s);
    let r = solve_krhf(&s.cell, &s.prep, s.aux.as_ref(), mesh, &c)?;
    let v_m = mesh.madelung(&s.cell)?;
    Ok((r, v_m))
}

fn run_krhf(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let mesh = k_mesh(plan, s)?;
    let (r, v_m) = krhf_driver(plan, s, &mesh).map_err(CliError::msg)?;
    print_header(cfg, plan, s);
    print_aux_counts(&r.timings);
    print_lindep(&r.lindep);
    println!("  iterations = {}", r.iterations);
    println!("  converged  = {}", r.converged);
    println!("  e_nuc      = {:.10} Hartree/cell (Ewald)", r.e_nuc);
    print_madelung(plan, v_m);
    println!(
        "  HOMO/LUMO  = {:.6} / {:.6} Hartree (over the mesh)",
        r.homo, r.lumo
    );
    println!("  energy     = {:.10} Hartree/cell", r.energy);
    report_timings(&r.timings);
    if !r.converged {
        warn_unconverged("k-point RHF", r.iterations);
    }
    Ok(Outcome {
        energy: r.energy,
        converged: r.converged,
        energy_is: "total",
        iterations: Some(r.iterations),
    })
}

/// The k-point closed-shell KS config of the energy AND the optimize path (a
/// force must differentiate the same energy).
fn krks_config(plan: &PeriodicPlan, s: &Setup) -> KRksConfig {
    let mut c = KRksConfig::new(
        &s.cell,
        plan.exxdiv,
        plan.functional.as_deref().unwrap_or_default(),
    );
    c.krhf.scf = kscf_config(plan);
    c.krhf.hcore = khcore_config(plan, s);
    (c.krhf.jk, c.krhf.dense, c.krhf.rsgdf) =
        (kjk_kind(s), kdense_config(plan), krsgdf_config(plan));
    c.grid = periodic_grid(plan);
    c
}

/// k-point closed-shell KS-DFT: `(result, mesh Madelung constant)`.
fn krks_driver(
    plan: &PeriodicPlan,
    s: &Setup,
    mesh: &KPointMesh,
) -> Result<(KRksResult, f64), FerricError> {
    let c = krks_config(plan, s);
    let r = solve_krks(&s.cell, &s.prep, s.aux.as_ref(), mesh, &c)?;
    let v_m = ferric_pbc::rsh::kpoint_madelung(&c.functional, &s.cell, mesh)?;
    Ok((r, v_m))
}

fn run_krks(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let mesh = k_mesh(plan, s)?;
    let (r, v_m) = krks_driver(plan, s, &mesh).map_err(CliError::msg)?;
    print_header(cfg, plan, s);
    print_aux_counts(&r.scf.timings);
    print_lindep(&r.scf.lindep);
    println!(
        "  grid       = {} points ({}x{}), {:.8} electrons",
        r.n_grid_points, plan.n_radial, plan.n_angular, r.electrons_on_grid
    );
    println!("  iterations = {}", r.scf.iterations);
    println!("  converged  = {}", r.scf.converged);
    println!("  e_nuc      = {:.10} Hartree/cell (Ewald)", r.scf.e_nuc);
    print_madelung(plan, v_m);
    println!(
        "  E_xc       = {:.10} Hartree/cell (exact exchange a_x = {})",
        r.e_xc, r.exact_exchange_fraction
    );
    println!(
        "  HOMO/LUMO  = {:.6} / {:.6} Hartree (over the mesh)",
        r.scf.homo, r.scf.lumo
    );
    println!("  energy     = {:.10} Hartree/cell", r.scf.energy);
    report_timings(&r.scf.timings);
    Ok(Outcome {
        energy: r.scf.energy,
        converged: r.scf.converged,
        energy_is: "total",
        iterations: Some(r.scf.iterations),
    })
}

fn kuhf_config(plan: &PeriodicPlan, s: &Setup) -> KUhfConfig {
    let mut c = KUhfConfig::for_cell(&s.cell, plan.exxdiv);
    (c.scf, c.ewald_start) = (kscf_config(plan), plan.ewald_start);
    c.hcore = khcore_config(plan, s);
    (c.jk, c.dense, c.rsgdf) = (kjk_kind(s), kdense_config(plan), krsgdf_config(plan));
    c.budget_bytes = budget_bytes(plan);
    c
}

fn kuhf_driver(
    plan: &PeriodicPlan,
    s: &Setup,
    mesh: &KPointMesh,
) -> Result<ferric_pbc::KUhfResult, FerricError> {
    solve_kuhf(
        &s.cell,
        &s.prep,
        s.aux.as_ref(),
        mesh,
        &kuhf_config(plan, s),
    )
}

// ─────────────────────────────────────────────────── k-point stress ──

type Mat3 = [[f64; 3]; 3];

/// What a `[cell] stress = true` run adds to the run log: the tensor (absent
/// when the SCF did not converge) and the SCF iteration count.
struct StressInfo {
    sigma: Option<Mat3>,
    iterations: Option<usize>,
}

/// A stress in GPa (the Hartree/Bohr^3 -> GPa factor of `ferric_core::units`).
fn stress_gpa(sigma: &Mat3) -> Mat3 {
    sigma.map(|row| row.map(|v| v * ferric_core::units::HARTREE_PER_BOHR3_TO_GPA))
}

/// The pressure `-tr(sigma)/3` of a stress, in GPa.
fn pressure_gpa(sigma: &Mat3) -> f64 {
    -(sigma[0][0] + sigma[1][1] + sigma[2][2]) / 3.0 * ferric_core::units::HARTREE_PER_BOHR3_TO_GPA
}

/// Which derivatives a caller asks of ONE converged SCF. A force wants a
/// converged SCF (a non-converged one is an error naming the optimization); a
/// stress-only call reports the non-convergence as a `not_converged` run.
#[derive(Clone, Copy)]
struct Want {
    force: bool,
    stress: bool,
}

impl Want {
    const FORCE: Want = Want {
        force: true,
        stress: false,
    };
    const STRESS: Want = Want {
        force: false,
        stress: true,
    };
    /// A variable-cell optimization step: the force AND the stress of the same
    /// retained SCF (one SCF per step).
    const BOTH: Want = Want {
        force: true,
        stress: true,
    };
}

/// What a derivative run reports: the SCF it differentiated, and the nuclear
/// gradient and/or the stress asked of it ([`Want`]).
struct KStressRun {
    label: &'static str,
    energy: f64,
    /// `None` when the library reported the non-convergence as an error
    /// (the Kohn-Sham and open-shell retained solvers), which carries no count.
    iterations: Option<usize>,
    converged: bool,
    /// `dE/dR` (natoms x 3, Hartree/Bohr per cell) when a force was asked of a
    /// converged SCF.
    grad: Option<ndarray::Array2<f64>>,
    /// `None` when the SCF did not converge (no stress at a non-stationary
    /// density; the run still reports iterations and `not_converged`) or no
    /// stress was asked.
    sigma: Option<Mat3>,
}

impl KStressRun {
    fn unconverged(label: &'static str, energy: f64, iterations: usize) -> Self {
        KStressRun {
            label,
            energy,
            iterations: Some(iterations),
            converged: false,
            grad: None,
            sigma: None,
        }
    }

    fn converged(
        label: &'static str,
        energy: f64,
        iterations: usize,
        grad: Option<ndarray::Array2<f64>>,
        sigma: Option<Mat3>,
    ) -> Self {
        KStressRun {
            label,
            energy,
            iterations: Some(iterations),
            converged: true,
            grad,
            sigma,
        }
    }
}

/// The k-point mesh, plan and derivative budgets of one force and/or stress
/// evaluation.
struct KDerivCtx<'a> {
    plan: &'a PeriodicPlan,
    s: &'a Setup,
    mesh: KPointMesh,
    /// The optimizer's warm start (k-point RHF / RKS), `None` = core guess.
    warm: Option<&'a RefCell<KWarmStart>>,
}

/// What a k-point starting density must match to be reused: the route, the
/// mesh (size and centring), the basis (function count and the atoms it sits
/// on, in order) and the electron count and spin. The atom positions (and in
/// a cell relaxation the lattice) are what the optimizer moves, so they are
/// not part of it.
#[derive(Clone, PartialEq)]
struct KWarmKey {
    route: PeriodicRoute,
    kmesh: Option<([usize; 3], MeshCentring)>,
    nao: usize,
    symbols: Vec<String>,
    nelec: i32,
    multiplicity: usize,
}

impl KWarmKey {
    fn of(plan: &PeriodicPlan, s: &Setup) -> Self {
        let mol = s.cell.mol();
        KWarmKey {
            route: plan.route,
            kmesh: plan.kmesh,
            nao: s.prep.nbasis(),
            symbols: mol.atoms.iter().map(|a| a.symbol.clone()).collect(),
            nelec: mol.nelec(),
            multiplicity: mol.multiplicity,
        }
    }
}

/// The converged `D(k)` of the previous step of a k-point optimization,
/// handed to the next step's SCF as its starting density (k-point RHF and
/// RKS: `solve_krhf_keep_with_guess` / `solve_krks_keep_with_guess`). The
/// converged answer does not depend on the start (the SCF thresholds are
/// unchanged); only the iteration count does. A density stored under another
/// [`KWarmKey`] is ignored, and a warm-started SCF that fails to converge is
/// re-run from the core guess before anything is reported.
#[derive(Default)]
struct KWarmStart {
    last: Option<(KWarmKey, Vec<KDensity>)>,
}

impl KWarmStart {
    fn guess(&self, key: &KWarmKey) -> Option<&[KDensity]> {
        match &self.last {
            Some((k, dm)) if k == key => Some(dm),
            _ => None,
        }
    }

    fn store(&mut self, key: KWarmKey, dm: Vec<KDensity>) {
        self.last = Some((key, dm));
    }
}

impl KDerivCtx<'_> {
    /// The retained hcore and J/K are charged against the same budget.
    fn gcfg(&self, kept: &KRetained) -> KGradConfig {
        KGradConfig {
            budget_bytes: Some(kept.derivative_budget(budget_bytes(self.plan))),
            ..Default::default()
        }
    }

    /// The stress budget (the retained hcore and J/K charged, as [`Self::gcfg`]).
    fn scfg(&self, kept: &KRetained) -> KStressConfig {
        KStressConfig {
            budget_bytes: Some(kept.derivative_budget(budget_bytes(self.plan))),
            ..Default::default()
        }
    }

    /// The XC force settings: the energy's own grid and AO truncation, and
    /// the SCF's exxdiv (a hybrid's exact exchange feels the Madelung shift).
    fn xc_cfg(&self, kept: &KRetained, grid: &PeriodicGridConfig, ao: f64) -> KRksGradConfig {
        KRksGradConfig {
            grad: self.gcfg(kept),
            grid: KXcGrid::Atom(grid.clone()),
            ao_threshold: ao,
            exxdiv: Some(self.plan.exxdiv),
            ..Default::default()
        }
    }

    /// The XC stress settings (the same grid, AO truncation and exxdiv).
    fn stress_xc_cfg(
        &self,
        kept: &KRetained,
        grid: &PeriodicGridConfig,
        ao: f64,
    ) -> KRksStressConfig {
        KRksStressConfig {
            stress: self.scfg(kept),
            grid: KXcGrid::Atom(grid.clone()),
            ao_threshold: ao,
            exxdiv: Some(self.plan.exxdiv),
            ..Default::default()
        }
    }

    fn open_cfg(&self, kept: &KRetained, grid: &PeriodicGridConfig, ao: f64) -> KUksStressConfig {
        KUksStressConfig {
            base: self.stress_xc_cfg(kept, grid, ao),
            ..Default::default()
        }
    }

    /// The binding force allowlist of this route on its J/K.
    fn check_functional(&self, spin: DerivSpin) -> Result<(), FerricError> {
        ferric_pbc::kxcgrad::check_deriv_functional(spin, self.s.aux.is_some(), self.functional())
    }

    fn not_converged(&self, it: usize, e: f64) -> FerricError {
        FerricError::Convergence(format!(
            "the k-point {} SCF did not converge in {it} iterations during the optimization \
             (last E = {e}); a gradient at a non-stationary density is meaningless",
            self.plan.route.label()
        ))
    }

    fn functional(&self) -> &str {
        self.plan.functional.as_deref().unwrap_or_default()
    }

    /// Run `solve(dm0)` from the warm start's density for this problem (if
    /// any), falling back to the core guess (`solve(None)`) when the warm run
    /// does not converge (`converged` false or a `Convergence` error); a
    /// converged result's densities (`densities`) are stored for the next step.
    fn warm_solve<R>(
        &self,
        solve: impl Fn(Option<&[KDensity]>) -> Result<R, FerricError>,
        converged: impl Fn(&R) -> bool,
        densities: impl Fn(&R) -> &[KDensity],
    ) -> Result<R, FerricError> {
        let Some(warm) = self.warm else {
            return solve(None);
        };
        let key = KWarmKey::of(self.plan, self.s);
        let warm_run = {
            let w = warm.borrow();
            w.guess(&key).map(|dm0| solve(Some(dm0)))
        };
        let r = match warm_run {
            Some(Ok(r)) if converged(&r) => r,
            Some(Ok(_)) | Some(Err(FerricError::Convergence(_))) | None => solve(None)?,
            Some(Err(e)) => return Err(e),
        };
        if converged(&r) {
            warm.borrow_mut().store(key, densities(&r).to_vec());
        }
        Ok(r)
    }

    /// A non-converged SCF: an error when a force was asked (a gradient at a
    /// non-stationary density is meaningless), else the `not_converged` report.
    fn unconverged(
        &self,
        want: Want,
        label: &'static str,
        energy: f64,
        iterations: usize,
    ) -> Result<KStressRun, FerricError> {
        if want.force {
            return Err(self.not_converged(iterations, energy));
        }
        Ok(KStressRun::unconverged(label, energy, iterations))
    }
}

fn k_derivs_rhf(x: &KDerivCtx<'_>, want: Want) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = krhf_config(plan, s);
    let (r, kept) = x.warm_solve(
        |dm0| {
            ferric_pbc::kscf::solve_krhf_keep_with_guess(
                &s.cell,
                &s.prep,
                s.aux.as_ref(),
                &x.mesh,
                &c,
                dm0,
            )
        },
        |(r, _)| r.converged,
        |(r, _)| &r.densities,
    )?;
    if !r.converged {
        return x.unconverged(want, "k-point RHF", r.energy, r.iterations);
    }
    let grad = if want.force {
        Some(
            kpoint_rhf_gradient(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.hcore,
                &kept.hk,
                kept.grad_jk(s.aux.as_ref(), &c.rsgdf)?,
                &r,
                plan.exxdiv,
                &x.gcfg(&kept),
            )?
            .grad,
        )
    } else {
        None
    };
    let sigma = if want.stress {
        let jk = kept.stress_jk(s.aux.as_ref(), &c.rsgdf)?;
        Some(
            kpoint_rhf_stress(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.hcore,
                &kept.hk,
                jk,
                &r,
                plan.exxdiv,
                &x.scfg(&kept),
            )?
            .sigma,
        )
    } else {
        None
    };
    Ok(KStressRun::converged(
        "k-point RHF",
        r.energy,
        r.iterations,
        grad,
        sigma,
    ))
}

fn k_derivs_uhf(x: &KDerivCtx<'_>, want: Want) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = kuhf_config(plan, s);
    let (r, kept) = solve_kuhf_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.scf.converged {
        return x.unconverged(want, "k-point UHF", r.scf.energy, r.scf.iterations);
    }
    let grad = if want.force {
        Some(
            kpoint_uhf_gradient(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.hcore,
                &kept.hk,
                kept.grad_jk(s.aux.as_ref(), &c.rsgdf)?,
                &r.scf,
                plan.exxdiv,
                &x.gcfg(&kept),
            )?
            .grad,
        )
    } else {
        None
    };
    let sigma = if want.stress {
        let jk = kept.stress_jk(s.aux.as_ref(), &c.rsgdf)?;
        Some(
            kpoint_uhf_stress(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.hcore,
                &kept.hk,
                jk,
                &r.scf,
                plan.exxdiv,
                &x.scfg(&kept),
            )?
            .sigma,
        )
    } else {
        None
    };
    Ok(KStressRun::converged(
        "k-point UHF",
        r.scf.energy,
        r.scf.iterations,
        grad,
        sigma,
    ))
}

fn k_derivs_rks(x: &KDerivCtx<'_>, want: Want) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = krks_config(plan, s);
    if want.force {
        // The force's own allowlist (LDA / GGA / global hybrid / SCAN, r2SCAN,
        // TPSS / range-separated hybrid on dense J/K), independent of the
        // energy gate in `check_kpoint_support`.
        x.check_functional(DerivSpin::Restricted)?;
    }
    // `solve_krks_keep` itself errors on a non-converged SCF.
    let (r, kept) = x.warm_solve(
        |dm0| {
            ferric_pbc::kdft::solve_krks_keep_with_guess(
                &s.cell,
                &s.prep,
                s.aux.as_ref(),
                &x.mesh,
                &c,
                dm0,
            )
        },
        |(r, _)| r.scf.converged,
        |(r, _)| &r.scf.densities,
    )?;
    if !r.scf.converged {
        return x.unconverged(want, "k-point RKS", r.scf.energy, r.scf.iterations);
    }
    let grad = if want.force {
        let rcfg = x.xc_cfg(&kept, &c.grid, c.xc.ao_threshold);
        Some(
            kpoint_rks_gradient(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.krhf.hcore,
                &kept.hk,
                kept.grad_jk(s.aux.as_ref(), &c.krhf.rsgdf)?,
                &r.scf,
                x.functional(),
                &rcfg,
            )?
            .grad,
        )
    } else {
        None
    };
    let sigma = if want.stress {
        let jk = kept.stress_jk(s.aux.as_ref(), &c.krhf.rsgdf)?;
        Some(
            kpoint_rks_stress(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.krhf.hcore,
                &kept.hk,
                jk,
                &r.scf,
                x.functional(),
                &x.stress_xc_cfg(&kept, &c.grid, c.xc.ao_threshold),
            )?
            .sigma,
        )
    } else {
        None
    };
    Ok(KStressRun::converged(
        "k-point RKS",
        r.scf.energy,
        r.scf.iterations,
        grad,
        sigma,
    ))
}

fn k_derivs_uks(x: &KDerivCtx<'_>, want: Want) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = kuks_config(plan, s);
    if want.force {
        x.check_functional(DerivSpin::Unrestricted)?;
    }
    // `solve_kuks_keep` itself errors on a non-converged SCF.
    let (r, kept) = solve_kuks_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.scf.converged {
        return x.unconverged(want, "k-point UKS", r.scf.energy, r.scf.iterations);
    }
    let grad = if want.force {
        let gc = KUksGradConfig {
            base: x.xc_cfg(&kept, &c.grid, c.xc.ao_threshold),
            ..Default::default()
        };
        Some(
            kpoint_uks_gradient(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.kuhf.hcore,
                &kept.hk,
                kept.grad_jk(s.aux.as_ref(), &c.kuhf.rsgdf)?,
                &r.scf,
                x.functional(),
                &gc,
            )?
            .grad,
        )
    } else {
        None
    };
    let sigma = if want.stress {
        let jk = kept.stress_jk(s.aux.as_ref(), &c.kuhf.rsgdf)?;
        Some(
            kpoint_uks_stress(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.kuhf.hcore,
                &kept.hk,
                jk,
                &r.scf,
                x.functional(),
                &x.open_cfg(&kept, &c.grid, c.xc.ao_threshold),
            )?
            .sigma,
        )
    } else {
        None
    };
    Ok(KStressRun::converged(
        "k-point UKS",
        r.scf.energy,
        r.scf.iterations,
        grad,
        sigma,
    ))
}

/// ROKS (`plan.route == Roks`) and ROHF forces and stress (dense-AFT and
/// RS-GDF J/K).
fn k_derivs_ro(x: &KDerivCtx<'_>, want: Want) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let aux = s.aux.as_ref();
    if plan.route == PeriodicRoute::Roks {
        if want.force {
            x.check_functional(DerivSpin::RestrictedOpen)?;
        }
        let c = kroks_config(plan, s);
        let (r, kept) = solve_kroks_keep(&s.cell, &s.prep, aux, &x.mesh, &c)?;
        if !r.scf.converged {
            return x.unconverged(want, "k-point ROKS", r.scf.energy, r.scf.iterations);
        }
        let grad = if want.force {
            let gc = KUksGradConfig {
                base: x.xc_cfg(&kept, &c.grid, c.xc.ao_threshold),
                ..Default::default()
            };
            let jk = kept.grad_jk(aux, &c.rohf.rsgdf)?;
            Some(
                kpoint_roks_gradient(
                    &s.cell,
                    &s.prep,
                    &x.mesh,
                    &c.rohf.hcore,
                    &kept.hk,
                    jk,
                    &r.scf,
                    x.functional(),
                    &gc,
                )?
                .grad,
            )
        } else {
            None
        };
        let sigma = if want.stress {
            let jk = kept.stress_jk(aux, &c.rohf.rsgdf)?;
            Some(
                kpoint_roks_stress(
                    &s.cell,
                    &s.prep,
                    &x.mesh,
                    &c.rohf.hcore,
                    &kept.hk,
                    jk,
                    &r.scf,
                    x.functional(),
                    &x.open_cfg(&kept, &c.grid, c.xc.ao_threshold),
                )?
                .sigma,
            )
        } else {
            None
        };
        return Ok(KStressRun::converged(
            "k-point ROKS",
            r.scf.energy,
            r.scf.iterations,
            grad,
            sigma,
        ));
    }
    let c = krohf_config(plan, s);
    let (r, kept) = solve_krohf_keep(&s.cell, &s.prep, aux, &x.mesh, &c)?;
    if !r.scf.converged {
        return x.unconverged(want, "k-point ROHF", r.scf.energy, r.scf.iterations);
    }
    let grad = if want.force {
        let gc = KUksGradConfig {
            base: KRksGradConfig {
                grad: x.gcfg(&kept),
                ..Default::default()
            },
            ..Default::default()
        };
        let jk = kept.grad_jk(aux, &c.rsgdf)?;
        Some(
            kpoint_rohf_gradient(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.hcore,
                &kept.hk,
                jk,
                &r.scf,
                plan.exxdiv,
                &gc,
            )?
            .grad,
        )
    } else {
        None
    };
    let sigma = if want.stress {
        let jk = kept.stress_jk(aux, &c.rsgdf)?;
        let gc = KUksStressConfig {
            base: KRksStressConfig {
                stress: x.scfg(&kept),
                ..Default::default()
            },
            ..Default::default()
        };
        Some(
            kpoint_rohf_stress(
                &s.cell,
                &s.prep,
                &x.mesh,
                &c.hcore,
                &kept.hk,
                jk,
                &r.scf,
                plan.exxdiv,
                &gc,
            )?
            .sigma,
        )
    } else {
        None
    };
    Ok(KStressRun::converged(
        "k-point ROHF",
        r.scf.energy,
        r.scf.iterations,
        grad,
        sigma,
    ))
}

/// The k-point SCF of the route (through the retained hcore and J/K) and the
/// force and/or stress `want` asks of it: ONE SCF however many are asked.
fn k_derivs(plan: &PeriodicPlan, s: &Setup, want: Want) -> Result<KStressRun, FerricError> {
    k_derivs_warm(plan, s, want, None)
}

/// [`k_derivs`] with an optimizer's warm start ([`KWarmStart`]; read and
/// refreshed by the k-point RHF and RKS routes, ignored by the others).
fn k_derivs_warm(
    plan: &PeriodicPlan,
    s: &Setup,
    want: Want,
    warm: Option<&RefCell<KWarmStart>>,
) -> Result<KStressRun, FerricError> {
    let Some((n, c)) = plan.kmesh else {
        return Err(FerricError::General(
            "internal: k-point derivatives without kmesh".into(),
        ));
    };
    let x = KDerivCtx {
        plan,
        s,
        mesh: KPointMesh::new(&s.cell, n, c)?,
        warm,
    };
    let run = match plan.route {
        PeriodicRoute::Rhf => k_derivs_rhf(&x, want),
        PeriodicRoute::Uhf => k_derivs_uhf(&x, want),
        PeriodicRoute::Rks => k_derivs_rks(&x, want),
        PeriodicRoute::Uks => k_derivs_uks(&x, want),
        PeriodicRoute::Roks | PeriodicRoute::Rohf => k_derivs_ro(&x, want),
        other => Err(FerricError::General(format!(
            "internal: k-point {} has no analytic {}",
            other.label(),
            if want.force { "force" } else { "stress" }
        ))),
    };
    if let (Ok(r), true) = (&run, ferric_core::timing::enabled()) {
        // Opt-in (FERRIC_TIMING) record of each derivative run's SCF.
        eprintln!(
            "[timing] k-point derivative run: {} SCF iterations = {:?} (warm start {})",
            r.label,
            r.iterations,
            if warm.is_some() { "on" } else { "off" }
        );
    }
    run
}

fn k_stress(plan: &PeriodicPlan, s: &Setup) -> Result<KStressRun, FerricError> {
    soft_convergence(plan, k_derivs(plan, s, Want::STRESS))
}

/// The Kohn-Sham and open-shell solvers report a non-converged SCF as
/// `FerricError::Convergence` (the only way that variant reaches here); it is
/// a not_converged run, not a failure. Every other error propagates.
fn soft_convergence(
    plan: &PeriodicPlan,
    run: Result<KStressRun, FerricError>,
) -> Result<KStressRun, FerricError> {
    match run {
        Err(FerricError::Convergence(msg)) => {
            eprintln!("warning: {msg}");
            Ok(KStressRun {
                label: plan.route.label(),
                energy: f64::NAN,
                iterations: None,
                converged: false,
                grad: None,
                sigma: None,
            })
        }
        other => other,
    }
}

/// `[cell] stress = true` at the Gamma point or a mesh.
fn stress_run(plan: &PeriodicPlan, s: &Setup) -> Result<KStressRun, FerricError> {
    if plan.kmesh.is_some() {
        k_stress(plan, s)
    } else {
        soft_convergence(plan, gamma_derivs(plan, s, Want::STRESS))
    }
}

/// `[cell] stress = true`: the SCF (k-point: through the retained hcore /
/// J/K; Gamma point: [`gamma_derivs`]) and its analytic stress tensor,
/// printed in Hartree/Bohr^3 and GPa. The SCF must converge (the library
/// refuses a non-converged state).
fn run_kstress(
    cfg: &Config,
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(Outcome, StressInfo), CliError> {
    print_header(cfg, plan, s);
    let r = match stress_run(plan, s) {
        Ok(r) => r,
        Err(e) => {
            // A refusal or library error still closes the run log.
            if let Some(rl) = ferric_scf::runlog::log() {
                rl.run_end(
                    f64::NAN,
                    false,
                    "error",
                    serde_json::json!({
                        "method": cfg.method.kind,
                        "task": cfg.method.task,
                        "periodic": true,
                        "stress_requested": true,
                        "error": e.to_string(),
                    }),
                );
            }
            return Err(CliError::msg(e));
        }
    };
    println!("  task       = energy + analytic {} stress", r.label);
    if let Some(it) = r.iterations {
        println!("  iterations = {it}");
    }
    println!("  converged  = {}", r.converged);
    println!("  energy     = {:.10} Hartree/cell", r.energy);
    match &r.sigma {
        Some(sigma) => {
            println!("  stress sigma = (1/Omega) dE/d(strain), Hartree/Bohr^3 (rows x, y, z):");
            for row in sigma {
                println!("    {:+.12e} {:+.12e} {:+.12e}", row[0], row[1], row[2]);
            }
            println!("  stress (GPa):");
            for row in &stress_gpa(sigma) {
                println!("    {:+.8e} {:+.8e} {:+.8e}", row[0], row[1], row[2]);
            }
        }
        None => {
            if let Some(it) = r.iterations {
                warn_unconverged(r.label, it);
            }
        }
    }
    let out = Outcome {
        energy: r.energy,
        converged: r.converged,
        energy_is: "total",
        iterations: r.iterations,
    };
    Ok((
        out,
        StressInfo {
            sigma: r.sigma,
            iterations: r.iterations,
        },
    ))
}

/// k-point energy and analytic force of one geometry, through the hcore
/// output and J/K object the SCF ran on (`solve_k*_keep`). The SCF must
/// converge: a force at a non-stationary density is meaningless.
/// The k-point optimizer's warm start: on unless `[optimize] scf_warm_start
/// = false` (the molecular default). Only the k-point RHF and RKS routes read
/// it (`config::periodic_warm_start`); `periodic_plan` refuses an explicit
/// `true` on every other route.
fn k_warm_start(cfg: &Config) -> Option<RefCell<KWarmStart>> {
    (cfg.optimize.scf_warm_start != Some(false)).then(RefCell::default)
}

// ───────────────────────────────────── k-point open-shell KS / ROHF ──

fn kuks_config(plan: &PeriodicPlan, s: &Setup) -> KUksConfig {
    let mut c = KUksConfig::new(
        &s.cell,
        plan.exxdiv,
        plan.functional.as_deref().unwrap_or_default(),
    );
    (c.kuhf, c.grid) = (kuhf_config(plan, s), periodic_grid(plan));
    c
}

fn krohf_config(plan: &PeriodicPlan, s: &Setup) -> KRohfConfig {
    let mut c = KRohfConfig::for_cell(&s.cell, plan.exxdiv);
    (c.scf, c.ewald_start) = (kscf_config(plan), plan.ewald_start);
    c.hcore = khcore_config(plan, s);
    (c.jk, c.dense, c.rsgdf) = (kjk_kind(s), kdense_config(plan), krsgdf_config(plan));
    c.budget_bytes = budget_bytes(plan);
    c.level_shift = plan.level_shift;
    c
}

fn kroks_config(plan: &PeriodicPlan, s: &Setup) -> KRoksConfig {
    let mut c = KRoksConfig::new(
        &s.cell,
        plan.exxdiv,
        plan.functional.as_deref().unwrap_or_default(),
    );
    (c.rohf, c.grid) = (krohf_config(plan, s), periodic_grid(plan));
    c
}

/// What the open-shell k-point printouts share.
struct KOpenReport<'a> {
    label: &'static str,
    nocc: (usize, usize),
    lindep: &'a ferric_pbc::LindepReport,
    timings: &'a PbcTimings,
    none_stage: Option<(f64, usize)>,
    iterations: usize,
    converged: bool,
    e_nuc: f64,
    madelung: f64,
    energy: f64,
    s2: f64,
    gaps: &'a ferric_pbc::SpinGapReport,
    /// `(E_xc, a_x, grid points, electrons on the grid)`; `None` for ROHF.
    xc: Option<(f64, f64, usize, f64)>,
}

fn print_kopen(cfg: &Config, plan: &PeriodicPlan, s: &Setup, r: &KOpenReport<'_>) -> Outcome {
    print_header(cfg, plan, s);
    println!(
        "  mult       = {} (nalpha={}, nbeta={} per cell)",
        cfg.molecule.multiplicity, r.nocc.0, r.nocc.1
    );
    println!("  ewald_start= {}", ewald_start_name(plan));
    print_aux_counts(r.timings);
    print_lindep(r.lindep);
    if let Some((e, it)) = r.none_stage {
        println!("  none stage = {e:.10} Hartree/cell ({it} iterations, exxdiv = none)");
    }
    if let Some((_, _, n, ne)) = r.xc {
        println!(
            "  grid       = {n} points ({}x{}), {ne:.8} electrons",
            plan.n_radial, plan.n_angular
        );
    }
    println!("  iterations = {}", r.iterations);
    println!("  converged  = {}", r.converged);
    println!("  e_nuc      = {:.10} Hartree/cell (Ewald)", r.e_nuc);
    print_madelung(plan, r.madelung);
    if let Some((e_xc, a, _, _)) = r.xc {
        println!("  E_xc       = {e_xc:.10} Hartree/cell (exact exchange a_x = {a})");
    }
    println!("  energy     = {:.10} Hartree/cell", r.energy);
    println!(
        "  <S^2>      = {:.6} (of the giant supercell determinant, not per cell)",
        r.s2
    );
    println!(
        "  gaps       = alpha {} / beta {} Hartree",
        fmt_gap(r.gaps.gap_alpha),
        fmt_gap(r.gaps.gap_beta)
    );
    report_timings(r.timings);
    if !r.converged {
        warn_unconverged(r.label, r.iterations);
    }
    Outcome {
        energy: r.energy,
        converged: r.converged,
        energy_is: "total",
        iterations: Some(r.iterations),
    }
}

fn run_kuks(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let mesh = k_mesh(plan, s)?;
    let c = kuks_config(plan, s);
    let r = solve_kuks(&s.cell, &s.prep, s.aux.as_ref(), &mesh, &c).map_err(CliError::msg)?;
    let u = &r.scf;
    Ok(print_kopen(
        cfg,
        plan,
        s,
        &KOpenReport {
            label: "k-point UKS",
            nocc: r.nocc,
            lindep: &u.lindep,
            timings: &r.timings,
            none_stage: r.none_stage.as_ref().map(|n| (n.energy, n.iterations)),
            iterations: u.iterations,
            converged: u.converged,
            e_nuc: u.e_nuc,
            madelung: r.madelung,
            energy: u.energy,
            s2: u.s2,
            gaps: &r.gaps,
            xc: Some((
                r.e_xc,
                r.exact_exchange_fraction,
                r.n_grid_points,
                r.electrons_on_grid,
            )),
        },
    ))
}

/// k-point ROKS (`plan.route == Roks`) and ROHF.
fn run_kro(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let mesh = k_mesh(plan, s)?;
    let aux = s.aux.as_ref();
    let (r, label) = if plan.route == PeriodicRoute::Roks {
        let c = kroks_config(plan, s);
        (
            solve_kroks(&s.cell, &s.prep, aux, &mesh, &c),
            "k-point ROKS",
        )
    } else {
        let c = krohf_config(plan, s);
        (
            solve_krohf(&s.cell, &s.prep, aux, &mesh, &c),
            "k-point ROHF",
        )
    };
    let r = r.map_err(CliError::msg)?;
    let u = &r.scf;
    let ks = plan.route == PeriodicRoute::Roks;
    Ok(print_kopen(
        cfg,
        plan,
        s,
        &KOpenReport {
            label,
            nocc: r.nocc,
            lindep: &u.lindep,
            timings: &r.timings,
            none_stage: r.none_stage.as_ref().map(|n| (n.energy, n.iterations)),
            iterations: u.iterations,
            converged: u.converged,
            e_nuc: u.e_nuc,
            madelung: r.madelung,
            energy: u.energy,
            s2: u.s2,
            gaps: &r.gaps,
            xc: ks.then_some((
                r.e_xc,
                r.exact_exchange_fraction,
                r.n_grid_points,
                r.electrons_on_grid,
            )),
        },
    ))
}

fn run_kuhf(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let mesh = k_mesh(plan, s)?;
    let r = kuhf_driver(plan, s, &mesh).map_err(CliError::msg)?;
    let u = &r.scf;
    print_header(cfg, plan, s);
    println!(
        "  mult       = {} (nalpha={}, nbeta={} per cell)",
        cfg.molecule.multiplicity, r.nocc.0, r.nocc.1
    );
    println!("  ewald_start= {}", ewald_start_name(plan));
    print_aux_counts(&r.timings);
    print_lindep(&u.lindep);
    if let Some(ns) = &r.none_stage {
        println!(
            "  none stage = {:.10} Hartree/cell ({} iterations, exxdiv = none)",
            ns.energy, ns.iterations
        );
    }
    println!("  iterations = {}", u.iterations);
    println!("  converged  = {}", u.converged);
    println!("  e_nuc      = {:.10} Hartree/cell (Ewald)", u.e_nuc);
    print_madelung(plan, r.madelung);
    println!("  energy     = {:.10} Hartree/cell", u.energy);
    println!(
        "  <S^2>      = {:.6} (of the giant supercell determinant, not per cell)",
        u.s2
    );
    println!(
        "  gaps       = alpha {} / beta {} Hartree",
        fmt_gap(r.gaps.gap_alpha),
        fmt_gap(r.gaps.gap_beta)
    );
    report_timings(&r.timings);
    if !u.converged {
        warn_unconverged("k-point UHF", u.iterations);
    }
    Ok(Outcome {
        energy: u.energy,
        converged: u.converged,
        energy_is: "total",
        iterations: Some(u.iterations),
    })
}

// ─────────────────────────────────────────────── k-point MP2 / dRPA ──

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
    plan: &PeriodicPlan,
    s: &Setup,
    mesh: &KPointMesh,
    t: &mut PbcTimings,
) -> Result<(KScfResult, KInts), FerricError> {
    let scf = kscf_config(plan);
    let clock = StageClock::start();
    let hk = periodic_hcore_kpts(&s.cell, &s.prep, mesh, &khcore_config(plan, s))?;
    t.stop("k hcore", &clock);
    hk.record_stats(t);
    let clock = StageClock::start();
    match &s.aux {
        None => {
            let kc = kdense_config(plan);
            let eri = KDenseAftEri::build(&s.cell, &s.prep, mesh, &hk.s, plan.exxdiv, &kc)?;
            t.stop("k J/K build", &clock);
            let inj = KPointInjection {
                s: hk.s,
                h: hk.h,
                vnn: hk.enn,
                jk: Box::new(eri.jk_builder()),
            };
            let clock = StageClock::start();
            let r = solve_krhf_injected(&s.cell, mesh, &scf, inj)?;
            t.stop("k SCF", &clock);
            drop(eri);
            require_kscf_converged(&r)?;
            let clock = StageClock::start();
            let pairs = KDenseAftPairs::build(&s.cell, &s.prep, mesh, &kc)?;
            t.stop("k correlation pair tensors", &clock);
            Ok((r, KInts::Dense(Box::new(pairs))))
        }
        Some(aux) => {
            let gdf = KRsGdf::build(&s.cell, &s.prep, aux, mesh, &hk.s, &krsgdf_config(plan))?
                .with_exxdiv(plan.exxdiv);
            t.stop("k J/K build", &clock);
            ferric_pbc::rsgdf::kpoint::record_stats(t, gdf.stats());
            let inj = KPointInjection {
                s: hk.s,
                h: hk.h,
                vnn: hk.enn,
                jk: Box::new(gdf.jk_builder()),
            };
            let clock = StageClock::start();
            let r = solve_krhf_injected(&s.cell, mesh, &scf, inj)?;
            t.stop("k SCF", &clock);
            require_kscf_converged(&r)?;
            Ok((r, KInts::RsGdf(Box::new(gdf))))
        }
    }
}

/// What the k-point MP2 / dRPA drivers report.
struct KCorrOut {
    corr: f64,
    total: f64,
    madelung: f64,
    occ_shift: f64,
    nocc_active: usize,
    /// Virtuals per k.
    nvir: Vec<usize>,
    /// Method-specific printout lines.
    extra: Vec<String>,
}

fn kcorr_driver(
    plan: &PeriodicPlan,
    s: &Setup,
    mesh: &KPointMesh,
    den: Mp2Denominators,
) -> Result<(KScfResult, KCorrOut, PbcTimings), FerricError> {
    let total = StageClock::start();
    let mut t = PbcTimings::default();
    let (r, ints) = krhf_with_ints(plan, s, mesh, &mut t)?;
    let corr_clock = StageClock::start();
    let out = if plan.route == PeriodicRoute::Mp2 {
        let c = KMp2Config {
            frozen_core: plan.frozen_core,
            reference_exxdiv: plan.exxdiv,
            denominators: den,
            budget_bytes: budget_bytes(plan),
            mutation: None,
        };
        let m = kpoint_mp2(&s.cell, mesh, &r, ints.corr(), &c)?;
        KCorrOut {
            extra: vec![
                format!("  E_os       = {:.10} Hartree/cell", m.e_os),
                format!("  E_ss       = {:.10} Hartree/cell", m.e_ss),
                format!("  E_direct   = {:.10} Hartree/cell", m.e_direct),
            ],
            corr: m.mp2_corr,
            total: m.total_energy,
            madelung: m.madelung,
            occ_shift: m.occ_shift,
            nocc_active: m.nocc_active,
            nvir: m.nvir,
        }
    } else {
        let q = plan.quad_points.unwrap_or(DEFAULT_KDRPA_QUAD_POINTS);
        let c = KDrpaConfig {
            frozen_core: plan.frozen_core,
            reference_exxdiv: plan.exxdiv,
            denominators: den,
            quad_points: q,
            energy: plan.drpa_energy,
            budget_bytes: budget_bytes(plan),
            mutation: None,
        };
        let d = kpoint_drpa(&s.cell, mesh, &r, ints.corr(), &c)?;
        let energy = match plan.drpa_energy {
            KDrpaEnergy::Quadrature => format!("quadrature, {q} points"),
            KDrpaEnergy::Plasmon => "plasmon".into(),
            KDrpaEnergy::SecondOrder => "second-order".into(),
        };
        KCorrOut {
            extra: vec![
                format!("  dRPA energy = {energy}"),
                format!("  per-q      = {:?}", d.per_q),
            ],
            corr: d.drpa_corr,
            total: d.total_energy,
            madelung: d.madelung,
            occ_shift: d.occ_shift,
            nocc_active: d.nocc_active,
            nvir: d.nvir,
        }
    };
    let corr_stage = if plan.route == PeriodicRoute::Mp2 {
        "k MP2"
    } else {
        "k dRPA"
    };
    t.stop(corr_stage, &corr_clock);
    t.finish(&total);
    Ok((r, out, t))
}

fn run_kcorr(cfg: &Config, plan: &PeriodicPlan, s: &Setup) -> Result<Outcome, CliError> {
    let mesh = k_mesh(plan, s)?;
    let den = denominators(plan)?;
    let label = plan.route.label();
    let (r, k, t) = kcorr_driver(plan, s, &mesh, den).map_err(CliError::msg)?;
    print_header(cfg, plan, s);
    print_aux_counts(&t);
    print_lindep(&r.lindep);
    println!(
        "  denominators = {} (occupied shift {:.10})",
        den_name(den),
        k.occ_shift
    );
    println!(
        "  nocc_active = {}, nvir per k = {:?}",
        k.nocc_active, k.nvir
    );
    print_madelung(plan, k.madelung);
    println!("  RHF energy = {:.10} Hartree/cell", r.energy);
    println!("  SCF iters  = {}", r.iterations);
    for line in &k.extra {
        println!("{line}");
    }
    println!("  {label} corr   = {:.10} Hartree/cell", k.corr);
    println!("  Total      = {:.10} Hartree/cell", k.total);
    report_timings(&t);
    Ok(Outcome {
        energy: k.total,
        converged: r.converged,
        energy_is: "correlated_total",
        iterations: Some(r.iterations),
    })
}

// ───────────────────────────────────────────── Gamma optimization ──

/// The J/K a Gamma gradient differentiates: the SCF's own.
enum GradJk<'a> {
    Dense(&'a DenseAftEri),
    Fit(RsGdfGradSource<'a>),
}

impl GradJk<'_> {
    /// The budget a Gamma force or stress may spend: the plan's budget minus
    /// the J/K object that stays resident during it
    /// (`ferric_pbc::budget::derivative_budget`, as the k-point
    /// `KRetained::derivative_budget`).
    fn derivative_budget(&self, plan: &PeriodicPlan) -> Option<usize> {
        Some(ferric_pbc::budget::derivative_budget(
            budget_bytes(plan),
            self.resident_bytes(),
        ))
    }

    /// The J a routed meta-GGA derivative (closed or open shell) differentiates
    /// (`ferric_pbc::gamma_mgga::GammaMggaJk`): the dense kernels, or the
    /// `k = 0` RS-GDF fit rebuilt from the Gamma J's aux basis and config
    /// (the same [`rsgdf_config`] plus `exxdiv` the Gamma build used; its
    /// budget is what the SCF's own J leaves).
    fn mgga_jk(&self, plan: &PeriodicPlan) -> ferric_pbc::gamma_mgga::GammaMggaJk<'_> {
        match self {
            GradJk::Dense(_) => ferric_pbc::gamma_mgga::GammaMggaJk::Dense,
            GradJk::Fit(f) => ferric_pbc::gamma_mgga::GammaMggaJk::RsGdf {
                aux: f.aux,
                cfg: KRsGdfConfig {
                    gdf: RsGdfConfig {
                        exxdiv: plan.exxdiv,
                        budget_bytes: self.derivative_budget(plan),
                        ..rsgdf_config(plan)
                    },
                    ..Default::default()
                },
            },
        }
    }

    /// Bytes of the SCF's own J/K object.
    fn resident_bytes(&self) -> usize {
        match self {
            GradJk::Dense(e) => e.resident_bytes(),
            GradJk::Fit(f) => f.gdf.resident_bytes(),
        }
    }

    /// The budget a ROUTED range-separated-hybrid force or stress may spend:
    /// the plan's budget minus the kept exchange `ex` AND this SCF J/K, both
    /// alive beside the k-point derivative's workspace.
    fn rsh_derivative_budget(
        &self,
        plan: &PeriodicPlan,
        ex: &ferric_pbc::gamma_rsh::GammaRshExchange,
    ) -> Option<usize> {
        Some(ferric_pbc::gamma_rsh::derivative_budget(
            budget_bytes(plan),
            ex,
            self.resident_bytes(),
        ))
    }
}

/// `s` rebuilt at `mol`'s positions: same lattice, basis, aux basis and Ewald
/// split (the split is a numerical knob of the FIXED lattice; holding it
/// keeps every step's energy and gradient on one hcore convention).
fn setup_at(plan: &PeriodicPlan, s: &Setup, mol: Molecule) -> Result<Setup, FerricError> {
    let cell = Cell::new(mol, plan.lattice_bohr)?;
    let prep = PreparedBasis::new(cell.mol(), &s.bs)?;
    let aux = match &s.aux_bs {
        Some(a) => Some(PreparedBasis::new(cell.mol(), a)?),
        None => None,
    };
    Ok(Setup {
        bs: s.bs.clone(),
        cell,
        prep,
        aux,
        aux_bs: s.aux_bs.clone(),
        omega_bohr: s.omega_bohr,
    })
}

/// A converged SCF is required: a gradient is only meaningful at a stationary
/// density (the Rust gradient re-checks it; this names the optimization).
fn require_converged(plan: &PeriodicPlan, scf: &ScfResult) -> Result<(), FerricError> {
    if scf.converged {
        return Ok(());
    }
    Err(FerricError::Convergence(format!(
        "the Gamma {} SCF did not converge in {} iterations during the optimization (last E = \
         {}); a gradient at a non-stationary density is meaningless",
        plan.route.label(),
        scf.iterations,
        scf.energy
    )))
}

/// The Gamma RKS gradients routed through the 1x1x1 k-point force: a
/// range-separated hybrid on the SCF's own exchange (dense AFT or RS-GDF) and
/// a meta-GGA (`ferric_pbc::gamma_mgga`, on the SCF's own dense-AFT or
/// RS-GDF J). `None` = the native Gamma force applies.
fn routed_rks_gradient(
    plan: &PeriodicPlan,
    s: &Setup,
    sys: &GammaSystem,
    jk: &GradJk<'_>,
    scf: &ScfResult,
    c: &GammaRksConfig,
    rsh_k: Option<&ferric_pbc::gamma_rsh::GammaRshExchange>,
) -> Result<Option<ndarray::Array2<f64>>, FerricError> {
    let (cell, prep, hcfg) = (&s.cell, &s.prep, &sys.hcfg);
    if let Some(ex) = rsh_k {
        let kg = KGradConfig {
            budget_bytes: jk.rsh_derivative_budget(plan, ex),
            ..Default::default()
        };
        let g = ferric_pbc::gamma_rsh::gamma_rks_rsh_gradient(cell, prep, hcfg, scf, c, ex, &kg)?;
        return Ok(Some(g.grad));
    }
    if ferric_pbc::dft::is_meta_gga_name(&c.functional) {
        let mcfg = ferric_pbc::gamma_mgga::GammaMggaDerivConfig::for_binding(
            max_eri_bytes(plan),
            jk.derivative_budget(plan),
        );
        let mjk = jk.mgga_jk(plan);
        let g = ferric_pbc::gamma_mgga::gamma_rks_mgga_gradient_jk(
            cell, prep, hcfg, scf, c, mjk, &mcfg,
        )?;
        return Ok(Some(g.grad));
    }
    Ok(None)
}

/// The derivative config of a routed open-shell Gamma SCAN / r2SCAN / TPSS
/// force or stress (`ferric_pbc::gamma_mgga`, on the SCF's own dense-AFT or
/// RS-GDF J: [`GradJk::mgga_jk`]).
fn open_mgga_config(
    plan: &PeriodicPlan,
    jk: &GradJk<'_>,
) -> ferric_pbc::gamma_mgga::GammaMggaDerivConfig {
    ferric_pbc::gamma_mgga::GammaMggaDerivConfig::for_binding(
        max_eri_bytes(plan),
        jk.derivative_budget(plan),
    )
}

/// The J/K a Gamma derivative differentiates (the SCF's own).
fn grad_jk<'a>(s: &'a Setup, sys: &'a GammaSystem) -> Result<GradJk<'a>, FerricError> {
    Ok(match &sys.ints {
        GammaInts::Dense(e) => GradJk::Dense(e),
        GammaInts::RsGdf(g) => GradJk::Fit(RsGdfGradSource {
            gdf: g,
            aux: s.aux.as_ref().ok_or_else(|| {
                FerricError::General("internal: RS-GDF J/K without an aux basis".into())
            })?,
            aux_jac: None,
        }),
    })
}

/// What one Gamma derivative evaluation needs besides the SCF itself: the
/// plan, the setup, the J/K the SCF ran on and the two derivative budgets.
struct GammaDerivCtx<'a> {
    plan: &'a PeriodicPlan,
    s: &'a Setup,
    sys: &'a GammaSystem,
    jk: &'a GradJk<'a>,
    gcfg: GammaGradConfig,
    scfg: GammaStressConfig,
    want: Want,
}

impl GammaDerivCtx<'_> {
    /// The report of a converged SCF with the force and/or stress asked of it;
    /// a non-converged one is an error when a force was asked (a gradient at a
    /// non-stationary density is meaningless: [`require_converged`]), else the
    /// `not_converged` report (no stress at a non-stationary density).
    fn finish(
        &self,
        scf: &ScfResult,
        grad: impl FnOnce() -> Result<ndarray::Array2<f64>, FerricError>,
        sigma: impl FnOnce() -> Result<Mat3, FerricError>,
    ) -> Result<KStressRun, FerricError> {
        if !scf.converged {
            if self.want.force {
                require_converged(self.plan, scf)?;
            }
            return Ok(KStressRun::unconverged(
                self.plan.route.label(),
                scf.energy,
                scf.iterations,
            ));
        }
        let g = if self.want.force { Some(grad()?) } else { None };
        let sg = if self.want.stress {
            Some(sigma()?)
        } else {
            None
        };
        Ok(KStressRun::converged(
            self.plan.route.label(),
            scf.energy,
            scf.iterations,
            g,
            sg,
        ))
    }
}

/// The route's Gamma SCF (`gamma_system(.., for_gradient = true)`, the energy
/// path's own driver configs: [`rks_config`] etc.) and the analytic force
/// (`ferric_pbc::grad`, dense AFT or RS-GDF J/K) and/or stress
/// (`ferric_pbc::stress`) `want` asks of it: ONE SCF however many are asked,
/// routed as the Python `run_*_gamma(with_stress=True)` does
/// (`gamma_derivatives`, `gamma_rsh_derivatives`): the native Gamma entries on
/// dense-AFT or RS-GDF J/K, a range-separated hybrid and a meta-GGA through
/// the 1x1x1 k-point entries. The request gates (`config::check_optimize_gate`,
/// `config::check_gamma_stress_request`) run at plan time.
fn gamma_derivs(plan: &PeriodicPlan, s: &Setup, want: Want) -> Result<KStressRun, FerricError> {
    let sys = gamma_system(plan, s, true)?;
    let jk = grad_jk(s, &sys)?;
    let budget = jk.derivative_budget(plan);
    let x = GammaDerivCtx {
        plan,
        s,
        sys: &sys,
        jk: &jk,
        gcfg: GammaGradConfig {
            budget_bytes: budget,
            ..Default::default()
        },
        scfg: GammaStressConfig {
            budget_bytes: budget,
            ..Default::default()
        },
        want,
    };
    match plan.route {
        PeriodicRoute::Rhf => gamma_rhf_derivs(&x),
        PeriodicRoute::Uhf => gamma_uhf_derivs(&x),
        PeriodicRoute::Rohf => gamma_rohf_derivs(&x),
        PeriodicRoute::Rks => gamma_rks_derivs(&x),
        PeriodicRoute::Uks => gamma_uks_derivs(&x),
        PeriodicRoute::Roks => gamma_roks_derivs(&x),
        // Refused by `periodic_plan`.
        PeriodicRoute::Mp2 | PeriodicRoute::Drpa => Err(FerricError::General(format!(
            "internal: Gamma {} has no analytic {}",
            plan.route.label(),
            if want.force { "gradient" } else { "stress" }
        ))),
    }
}

fn gamma_rhf_derivs(x: &GammaDerivCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &x.sys.hcfg, &x.sys.hc);
    let (xd, gcfg, scfg) = (plan.exxdiv, &x.gcfg, &x.scfg);
    let scf = gamma_rhf_scf(s, x.sys, &gamma_scf_config(plan))?;
    x.finish(
        &scf,
        || {
            Ok(match x.jk {
                GradJk::Dense(e) => {
                    gamma_rhf_gradient_with(cell, prep, hcfg, hc, e, &scf, xd, gcfg)?
                }
                GradJk::Fit(f) => {
                    gamma_rhf_gradient_rsgdf(cell, prep, hcfg, hc, f, &scf, xd, gcfg)?
                }
            }
            .grad)
        },
        || {
            Ok(match x.jk {
                GradJk::Dense(e) => gamma_rhf_stress(cell, prep, hcfg, hc, e, &scf, xd, scfg)?,
                GradJk::Fit(f) => gamma_rhf_stress_rsgdf(cell, prep, hcfg, hc, f, &scf, xd, scfg)?,
            }
            .sigma)
        },
    )
}

fn gamma_uhf_derivs(x: &GammaDerivCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &x.sys.hcfg, &x.sys.hc);
    let (xd, gcfg, scfg) = (plan.exxdiv, &x.gcfg, &x.scfg);
    let r = gamma_uhf(cell, prep, hc, x.sys.ints.scf(), &uhf_config(plan))?;
    x.finish(
        &r.scf,
        || {
            Ok(match x.jk {
                GradJk::Dense(e) => {
                    gamma_uhf_gradient_with(cell, prep, hcfg, hc, e, &r.scf, xd, gcfg)?
                }
                GradJk::Fit(f) => {
                    gamma_uhf_gradient_rsgdf(cell, prep, hcfg, hc, f, &r.scf, xd, gcfg)?
                }
            }
            .grad)
        },
        || {
            Ok(match x.jk {
                GradJk::Dense(e) => gamma_uhf_stress(cell, prep, hcfg, hc, e, &r.scf, xd, scfg)?,
                GradJk::Fit(f) => {
                    gamma_uhf_stress_rsgdf(cell, prep, hcfg, hc, f, &r.scf, xd, scfg)?
                }
            }
            .sigma)
        },
    )
}

fn gamma_rohf_derivs(x: &GammaDerivCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &x.sys.hcfg, &x.sys.hc);
    let (xd, gcfg, scfg) = (plan.exxdiv, &x.gcfg, &x.scfg);
    let r = gamma_rohf(cell, prep, hc, x.sys.ints.scf(), &rohf_config(plan))?;
    x.finish(
        &r.scf,
        || {
            Ok(match x.jk {
                GradJk::Dense(e) => {
                    gamma_rohf_gradient_with(cell, prep, hcfg, hc, e, &r.scf, xd, gcfg)?
                }
                GradJk::Fit(f) => {
                    gamma_rohf_gradient_rsgdf(cell, prep, hcfg, hc, f, &r.scf, xd, gcfg)?
                }
            }
            .grad)
        },
        || match x.jk {
            GradJk::Dense(e) => {
                Ok(gamma_rohf_stress(cell, prep, hcfg, hc, e, &r.scf, xd, scfg)?.sigma)
            }
            // No native RS-GDF ROHF stress entry: the 1x1x1 k-point stress on
            // the SCF's own fit.
            GradJk::Fit(_) => Ok(ferric_pbc::gamma_mgga::gamma_rohf_stress_jk(
                cell,
                prep,
                hcfg,
                &r.scf,
                xd,
                x.jk.mgga_jk(plan),
                &open_mgga_config(plan, x.jk),
            )?
            .sigma),
        },
    )
}

fn gamma_rks_derivs(x: &GammaDerivCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &x.sys.hcfg, &x.sys.hc);
    let (gcfg, scfg) = (&x.gcfg, &x.scfg);
    let c = rks_config(plan);
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_rks_any_keep(
        cell,
        prep,
        hc,
        x.sys.ints.scf(),
        s.aux.as_ref(),
        rsh_sizing(plan),
        &c,
    )?;
    x.finish(
        &r.scf,
        || {
            if let Some(g) = routed_rks_gradient(plan, s, x.sys, x.jk, &r.scf, &c, rsh_k.as_ref())?
            {
                return Ok(g);
            }
            Ok(match x.jk {
                GradJk::Dense(e) => {
                    gamma_rks_gradient_with(cell, prep, hcfg, hc, e, &r.scf, &c, gcfg)?
                }
                GradJk::Fit(f) => {
                    gamma_rks_gradient_rsgdf(cell, prep, hcfg, hc, f, &r.scf, &c, gcfg)?
                }
            }
            .grad)
        },
        || {
            if let Some(sigma) =
                routed_rks_stress(plan, s, x.sys, x.jk, &r.scf, &c, rsh_k.as_ref())?
            {
                return Ok(sigma);
            }
            Ok(match x.jk {
                GradJk::Dense(e) => gamma_rks_stress(cell, prep, hcfg, hc, e, &r.scf, &c, scfg)?,
                GradJk::Fit(f) => {
                    gamma_rks_stress_rsgdf(cell, prep, hcfg, hc, f, &r.scf, &c, scfg)?
                }
            }
            .sigma)
        },
    )
}

fn gamma_uks_derivs(x: &GammaDerivCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &x.sys.hcfg, &x.sys.hc);
    let (gcfg, scfg) = (&x.gcfg, &x.scfg);
    let c = uks_config(plan);
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_uks_any_keep(
        cell,
        prep,
        hc,
        x.sys.ints.scf(),
        s.aux.as_ref(),
        rsh_sizing(plan),
        &c,
    )?;
    // A range-separated meta-GGA (LC-TMLYP) keeps its attenuated exchange: it
    // takes the range-separated route, not the global-hybrid meta-GGA one (#731).
    let meta = rsh_k.is_none() && ferric_pbc::dft::is_meta_gga_name(&c.functional);
    x.finish(
        &r.scf,
        || {
            if meta {
                let mcfg = open_mgga_config(plan, x.jk);
                let mjk = x.jk.mgga_jk(plan);
                return Ok(ferric_pbc::gamma_mgga::gamma_uks_mgga_gradient_jk(
                    cell, prep, hcfg, &r.scf, &c, mjk, &mcfg,
                )?
                .grad);
            }
            Ok(match (rsh_k.as_ref(), x.jk) {
                (Some(ex), _) => {
                    let kg = KGradConfig {
                        budget_bytes: x.jk.rsh_derivative_budget(plan, ex),
                        ..Default::default()
                    };
                    ferric_pbc::gamma_rsh::gamma_uks_rsh_gradient(
                        cell, prep, hcfg, &r.scf, &c, ex, &kg,
                    )?
                    .grad
                }
                (None, GradJk::Dense(e)) => {
                    gamma_uks_gradient_with(cell, prep, hcfg, hc, e, &r.scf, &c, gcfg)?.grad
                }
                (None, GradJk::Fit(f)) => {
                    gamma_uks_gradient_rsgdf(cell, prep, hcfg, hc, f, &r.scf, &c, gcfg)?.grad
                }
            })
        },
        || {
            if meta {
                let mcfg = open_mgga_config(plan, x.jk);
                let mjk = x.jk.mgga_jk(plan);
                return Ok(ferric_pbc::gamma_mgga::gamma_uks_mgga_stress_jk(
                    cell, prep, hcfg, &r.scf, &c, mjk, &mcfg,
                )?
                .sigma);
            }
            if let Some(ex) = rsh_k.as_ref() {
                let kc = KStressConfig {
                    budget_bytes: x.jk.rsh_derivative_budget(plan, ex),
                    ..Default::default()
                };
                return Ok(ferric_pbc::gamma_rsh::gamma_uks_rsh_stress(
                    cell, prep, hcfg, &r.scf, &c, ex, &kc,
                )?
                .sigma);
            }
            Ok(match x.jk {
                GradJk::Dense(e) => gamma_uks_stress(cell, prep, hcfg, hc, e, &r.scf, &c, scfg)?,
                GradJk::Fit(f) => {
                    gamma_uks_stress_rsgdf(cell, prep, hcfg, hc, f, &r.scf, &c, scfg)?
                }
            }
            .sigma)
        },
    )
}

fn gamma_roks_derivs(x: &GammaDerivCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &x.sys.hcfg, &x.sys.hc);
    let (gcfg, scfg) = (&x.gcfg, &x.scfg);
    if x.want.stress {
        // The library gate: validated range-separated hybrids and the pure
        // SCAN / r2SCAN run; everything else is refused by name before any
        // integral work.
        ferric_pbc::dft::check_gamma_roks_request(
            plan.functional.as_deref().unwrap_or_default(),
            &[ferric_pbc::kxcgrad::Deriv::Stress],
        )?;
    }
    let c = roks_config(plan);
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_roks_any_keep(
        cell,
        prep,
        hc,
        x.sys.ints.scf(),
        s.aux.as_ref(),
        rsh_sizing(plan),
        &c,
    )?;
    // A range-separated meta-GGA (LC-TMLYP) keeps its attenuated exchange: it
    // takes the range-separated route, not the global-hybrid meta-GGA one (#731).
    let meta = rsh_k.is_none() && ferric_pbc::dft::is_meta_gga_name(&c.functional);
    x.finish(
        &r.scf,
        || {
            if meta {
                let mcfg = open_mgga_config(plan, x.jk);
                let mjk = x.jk.mgga_jk(plan);
                return Ok(ferric_pbc::gamma_mgga::gamma_roks_mgga_gradient_jk(
                    cell, prep, hcfg, &r.scf, &c, mjk, &mcfg,
                )?
                .grad);
            }
            Ok(match (rsh_k.as_ref(), x.jk) {
                (Some(ex), _) => {
                    let kg = KGradConfig {
                        budget_bytes: x.jk.rsh_derivative_budget(plan, ex),
                        ..Default::default()
                    };
                    ferric_pbc::gamma_rsh::gamma_roks_rsh_gradient(
                        cell, prep, hcfg, &r.scf, &c, ex, &kg,
                    )?
                    .grad
                }
                (None, GradJk::Dense(e)) => {
                    gamma_roks_gradient_with(cell, prep, hcfg, hc, e, &r.scf, &c, gcfg)?.grad
                }
                (None, GradJk::Fit(f)) => {
                    gamma_roks_gradient_rsgdf(cell, prep, hcfg, hc, f, &r.scf, &c, gcfg)?.grad
                }
            })
        },
        || {
            if meta {
                let mcfg = open_mgga_config(plan, x.jk);
                let mjk = x.jk.mgga_jk(plan);
                return Ok(ferric_pbc::gamma_mgga::gamma_roks_mgga_stress_jk(
                    cell, prep, hcfg, &r.scf, &c, mjk, &mcfg,
                )?
                .sigma);
            }
            // A range-separated ROKS stress is the 1x1x1 k-point ROKS stress
            // on the SCF's own exchange, dense AFT or RS-GDF.
            if let Some(ex) = rsh_k.as_ref() {
                let kc = KStressConfig {
                    budget_bytes: x.jk.rsh_derivative_budget(plan, ex),
                    ..Default::default()
                };
                return Ok(ferric_pbc::gamma_rsh::gamma_roks_rsh_stress(
                    cell, prep, hcfg, &r.scf, &c, ex, &kc,
                )?
                .sigma);
            }
            match x.jk {
                GradJk::Dense(e) => {
                    Ok(gamma_roks_stress(cell, prep, hcfg, hc, e, &r.scf, &c, scfg)?.sigma)
                }
                // No native RS-GDF ROKS stress entry: the 1x1x1 k-point stress
                // on the SCF's own fit.
                GradJk::Fit(_) => Ok(ferric_pbc::gamma_mgga::gamma_roks_stress_jk(
                    cell,
                    prep,
                    hcfg,
                    &r.scf,
                    &c,
                    x.jk.mgga_jk(plan),
                    &open_mgga_config(plan, x.jk),
                )?
                .sigma),
            }
        },
    )
}

/// `(E per cell, dE/dR natoms x 3 in Hartree/Bohr)` of one Gamma geometry.
fn gamma_energy_and_gradient(
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    force_of(gamma_derivs(plan, s, Want::FORCE)?)
}

/// `(E, dE/dR)` of a converged derivative run asked for its force.
fn force_of(run: KStressRun) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let g = run.grad.ok_or_else(|| {
        FerricError::General("internal: a converged derivative run carries no gradient".into())
    })?;
    Ok((run.energy, g))
}

/// The Gamma RKS stress routed through the 1x1x1 k-point stress: a
/// range-separated hybrid on the SCF's own exchange (dense AFT or RS-GDF) and
/// a meta-GGA (`ferric_pbc::gamma_mgga`, dense-AFT or RS-GDF J). `None` = the
/// native Gamma stress applies. The twin of [`routed_rks_gradient`].
fn routed_rks_stress(
    plan: &PeriodicPlan,
    s: &Setup,
    sys: &GammaSystem,
    jk: &GradJk<'_>,
    scf: &ScfResult,
    c: &GammaRksConfig,
    rsh_k: Option<&ferric_pbc::gamma_rsh::GammaRshExchange>,
) -> Result<Option<Mat3>, FerricError> {
    let (cell, prep, hcfg) = (&s.cell, &s.prep, &sys.hcfg);
    if let Some(ex) = rsh_k {
        let kc = KStressConfig {
            budget_bytes: jk.rsh_derivative_budget(plan, ex),
            ..Default::default()
        };
        let st = ferric_pbc::gamma_rsh::gamma_rks_rsh_stress(cell, prep, hcfg, scf, c, ex, &kc)?;
        return Ok(Some(st.sigma));
    }
    if ferric_pbc::dft::is_meta_gga_name(&c.functional) {
        let mcfg = ferric_pbc::gamma_mgga::GammaMggaDerivConfig::for_binding(
            max_eri_bytes(plan),
            jk.derivative_budget(plan),
        );
        let mjk = jk.mgga_jk(plan);
        let st =
            ferric_pbc::gamma_mgga::gamma_rks_mgga_stress_jk(cell, prep, hcfg, scf, c, mjk, &mcfg)?;
        return Ok(Some(st.sigma));
    }
    Ok(None)
}

/// `task = "optimize"`: at the Gamma point the analytic periodic force of the
/// route (`ferric_pbc::grad`: RHF/UHF/ROHF/RKS/UKS/ROKS on dense-AFT or
/// RS-GDF J/K); with `kmesh` the k-point RHF/UHF/RKS/UKS/ROKS/ROHF force
/// (`k_energy_and_gradient`: `ferric_pbc::kgrad`, `::kxcgrad`) fed to ferric's
/// Cartesian BFGS (`optimize_coordinates`) at a FIXED lattice (atoms only; the
/// lattice relaxes only with `[optimize] cell`: [`run_periodic_cell_relax`]). Each step
/// rebuilds the cell, basis, hcore and J/K at the new positions and runs a
/// fresh SCF, which must converge. `periodic_plan` refuses every route without
/// an analytic force at the requested point (correlation, and any functional outside the library force gates).
fn run_periodic_optimize(
    cfg: &Config,
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(Outcome, Option<OptimizeInfo>), CliError> {
    use ferric_scf::optimize::{optimize_coordinates, CoordSystem, OptimizeConfig};
    if let Some(cr) = plan.cell_relax.as_ref() {
        return run_periodic_cell_relax(cfg, plan, s, cr);
    }
    // An explicit initial_hessian = "lindh" is refused by optimize_coordinates
    // (a periodic cell has no molecular model Hessian here).
    let (initial_hessian, trust_update) = cfg.optimize.search_options()?;
    let opt_config = OptimizeConfig {
        initial_hessian,
        trust_update,
        max_steps: cfg.optimize.max_steps.unwrap_or(100),
        g_max_thresh: cfg.optimize.g_max_thresh.unwrap_or(4.5e-4),
        g_rms_thresh: cfg.optimize.g_rms_thresh.unwrap_or(3.0e-4),
        e_conv: cfg.optimize.e_conv.unwrap_or(1e-6),
        trust_radius: cfg.optimize.trust_radius.unwrap_or(0.1),
        // Cartesian only; `periodic_plan` refused anything else.
        coord_system: CoordSystem::Cartesian,
        // Read only by the molecular SCF drivers; the closure below solves
        // each periodic SCF itself (`periodic_plan` refuses `true`).
        scf_warm_start: false,
        // `[optimize] resume` is refused with `[cell]`; the periodic search
        // writes per-step records only.
        restart: Default::default(),
    };
    let base = s.cell.mol().clone();
    let x0: Vec<f64> = base.atoms.iter().flat_map(|a| [a.x, a.y, a.zpos]).collect();
    let at = |x: &[f64]| -> Molecule {
        let mut m = base.clone();
        for (i, a) in m.atoms.iter_mut().enumerate() {
            (a.x, a.y, a.zpos) = (x[3 * i], x[3 * i + 1], x[3 * i + 2]);
        }
        m
    };
    // Every evaluated (x, dE/dR), to print the gradient at the returned x.
    let mut evaluated: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let warm = k_warm_start(cfg);
    let energy_and_gradient = |x: &[f64]| -> Result<(f64, Vec<f64>), FerricError> {
        let st = setup_at(plan, s, at(x))?;
        let (e, g) = if plan.kmesh.is_some() {
            force_of(k_derivs_warm(plan, &st, Want::FORCE, warm.as_ref())?)?
        } else {
            gamma_energy_and_gradient(plan, &st)?
        };
        let g: Vec<f64> = g.iter().copied().collect();
        evaluated.push((x.to_vec(), g.clone()));
        Ok((e, g))
    };
    print_header(cfg, plan, s);
    println!(
        "  task       = optimize (Cartesian BFGS, fixed lattice, analytic {} {} gradient)",
        if plan.kmesh.is_some() {
            "k-point"
        } else {
            "Gamma"
        },
        plan.route.label()
    );
    let (x, energy, steps, converged) =
        optimize_coordinates(&x0, &opt_config, energy_and_gradient).map_err(CliError::msg)?;
    let fin = at(&x);
    println!("  steps      = {steps}");
    println!("  converged  = {converged}");
    println!("  energy     = {energy:.10} Hartree/cell");
    println!("  final geometry (Angstrom, Cartesian; atoms may sit outside the reference cell):");
    for a in &fin.atoms {
        println!(
            "    {:<3} {:14.8} {:14.8} {:14.8}",
            a.symbol,
            a.x / ANGSTROM_TO_BOHR,
            a.y / ANGSTROM_TO_BOHR,
            a.zpos / ANGSTROM_TO_BOHR
        );
    }
    let at_x = evaluated.iter().rev().find(|(xe, _)| *xe == x);
    if let Some((_, g)) = at_x {
        let gmax = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        println!("  final gradient dE/dR (Hartree/Bohr per cell), max |g| = {gmax:.3e}:");
        for (a, row) in fin.atoms.iter().zip(g.chunks(3)) {
            println!(
                "    {:<3} {:14.8} {:14.8} {:14.8}",
                a.symbol, row[0], row[1], row[2]
            );
        }
    }
    if !converged {
        eprintln!("warning: the periodic geometry optimization did not converge in {steps} steps");
    }
    let info = at_x.map(|(xe, g)| OptimizeInfo {
        geometry_bohr: xe.clone(),
        gradient: g.clone(),
        cell: None,
    });
    Ok((
        Outcome {
            energy,
            converged,
            energy_is: "total",
            iterations: None,
        },
        info,
    ))
}

// ───────────────────────────────────────────── variable-cell optimization ──

/// `a, b, c` (Angstrom) and `alpha, beta, gamma` (degrees) of lattice rows in Bohr.
fn cell_parameters(l: &Mat3) -> [f64; 6] {
    let len = |v: &[f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let ang = |u: &[f64; 3], v: &[f64; 3]| {
        let c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (len(u) * len(v));
        c.clamp(-1.0, 1.0).acos().to_degrees()
    };
    [
        len(&l[0]) / ANGSTROM_TO_BOHR,
        len(&l[1]) / ANGSTROM_TO_BOHR,
        len(&l[2]) / ANGSTROM_TO_BOHR,
        ang(&l[1], &l[2]),
        ang(&l[0], &l[2]),
        ang(&l[0], &l[1]),
    ]
}

fn print_lattice_angstrom(l: &Mat3) {
    for r in l {
        println!(
            "               [{:14.8} {:14.8} {:14.8}]",
            r[0] / ANGSTROM_TO_BOHR,
            r[1] / ANGSTROM_TO_BOHR,
            r[2] / ANGSTROM_TO_BOHR
        );
    }
}

/// The automatic XC image cutoff of a variable-cell run covers cell lengths up
/// to this factor of the initial cell's (the covering-radius bound scales with
/// them).
const CELL_CUTOFF_MARGIN: f64 = 1.5;

/// The stiffness (GPa) the initial Hessian of the cell coordinates assumes: the
/// order of the bulk modulus of an ionic or covalent solid. Too stiff an
/// assumption only shortens the first steps (the trust radius and the BFGS update
/// repair it); too soft overshoots, which the ratio trust rule rejects.
const CELL_STIFFNESS_GPA: f64 = 100.0;

/// One evaluated cell of a variable-cell optimization.
struct CellEval {
    x: Vec<f64>,
    energy: f64,
    enthalpy: f64,
    cell: ferric_pbc::cellopt::DeformedCell,
    /// `dE/dr` in the deformed frame, flat (Hartree/Bohr per cell).
    grad: Vec<f64>,
    sigma: Mat3,
    /// The stress residual the cell mode can relax, in GPa
    /// (`CellMode::stress_residual`: `max |sym(sigma) + P I|`, or `|p - P|` for
    /// the isotropic mode).
    residual_gpa: f64,
    /// `dH/dx` at `x` (the gradient the optimizer followed).
    h_grad: Vec<f64>,
}

/// The TEST-ONLY gradient defect named by `FERRIC_TEST_CELL_GRAD_MUTATION`
/// (the mutation anchors of `tests/periodic_cell_relax.rs`; the library twin
/// is `ferric_pbc::cellopt::CellGradMutation`). Unset = no defect; an unknown
/// name is an error, never a silent no-op.
fn cell_grad_mutation() -> Result<Option<ferric_pbc::cellopt::CellGradMutation>, CliError> {
    use ferric_pbc::cellopt::CellGradMutation as M;
    match std::env::var("FERRIC_TEST_CELL_GRAD_MUTATION") {
        Err(_) => Ok(None),
        Ok(v) => match v.as_str() {
            "" => Ok(None),
            "sigma-sign" => Ok(Some(M::SigmaSign)),
            "no-finvt" => Ok(Some(M::NoFInvT)),
            "no-pressure" => Ok(Some(M::NoPressure)),
            "atoms-unmapped" => Ok(Some(M::AtomsUnmapped)),
            other => Err(CliError::msg(format!(
                "FERRIC_TEST_CELL_GRAD_MUTATION = {other:?} is not a known test defect"
            ))),
        },
    }
}

/// `[optimize] cell = "full" | "isotropic"`: the lattice relaxes together with
/// the atoms, driven by the analytic stress (`ferric_pbc::cellopt`: symmetric
/// strain of the INITIAL cell, reference-frame atoms, enthalpy
/// `H = E + P Omega`). Each evaluation is ONE SCF at the deformed cell
/// ([`setup_at`] with the new lattice), whose retained J/K gives both the
/// force and the stress ([`Want::BOTH`]).
///
/// Smoothness: everything the setup sizes from the cell is held at the
/// initial cell (the nuclear-attraction split `omega_bohr`, the RS-GDF
/// `gdf_omega`, the k mesh in fractional coordinates, the basis and aux
/// basis, the plan's grids); the truncation sets the library selects by
/// distance (image lists, G spheres, the Ewald split of `E_nn`) are re-selected
/// per cell at precision targets far below the optimizer's thresholds
/// (measured: `tests/periodic_cell_relax.rs`, the strain-path continuity test).
fn run_periodic_cell_relax(
    cfg: &Config,
    plan: &PeriodicPlan,
    s: &Setup,
    cr: &crate::config::CellRelaxPlan,
) -> Result<(Outcome, Option<OptimizeInfo>), CliError> {
    use ferric_pbc::cellopt::{antisymmetric_max, CellCoords};
    use ferric_scf::optimize::{optimize_coordinates_until, CoordSystem, OptimizeConfig};
    let (initial_hessian, trust_update) = cfg.optimize.search_options()?;
    let opt_config = OptimizeConfig {
        initial_hessian,
        trust_update,
        max_steps: cfg.optimize.max_steps.unwrap_or(100),
        g_max_thresh: cfg.optimize.g_max_thresh.unwrap_or(4.5e-4),
        g_rms_thresh: cfg.optimize.g_rms_thresh.unwrap_or(3.0e-4),
        e_conv: cfg.optimize.e_conv.unwrap_or(1e-6),
        trust_radius: cfg.optimize.trust_radius.unwrap_or(0.1),
        coord_system: CoordSystem::Cartesian,
        scf_warm_start: false,
        restart: Default::default(),
    };
    let gpa = ferric_core::units::HARTREE_PER_BOHR3_TO_GPA;
    let p_au = cr.pressure_gpa / gpa;
    let mutation = cell_grad_mutation()?;
    let base = s.cell.mol().clone();
    let n_atoms = base.atoms.len();
    let cc = CellCoords::new(cr.mode, plan.lattice_bohr, n_atoms).map_err(CliError::msg)?;
    let pos0: Vec<f64> = base.atoms.iter().flat_map(|a| [a.x, a.y, a.zpos]).collect();
    let x0 = cc.initial(&pos0).map_err(CliError::msg)?;
    // By default the XC grid has no image cutoff: its weights are those of the
    // infinite crystal at every trial cell. A cutoff D that is named, or that a
    // `neighbour_switch` needs, is resolved ONCE and held (its automatic
    // value is a function of the cell; a step in D is a step in the energy).
    // The grid needs D >= (covering-radius bound of the cell) + switch width,
    // and the bound grows with the cell, so an automatic D is chosen to cover
    // the cell lengths growing by `CELL_CUTOFF_MARGIN` (it is the fixed-lattice
    // automatic D whenever that already covers them); an explicit `[cell]
    // neighbour_cutoff` is taken as given. Each trial cell is checked against
    // the held D below.
    let grid_cutoff = if plan.route.kohn_sham() && !periodic_grid(plan).exact_support() {
        let width = plan.neighbour_switch_bohr;
        let (d_auto, bound0) = ferric_pbc::dft::resolve_neighbour_cutoff_switched(
            &s.cell,
            plan.neighbour_cutoff_bohr,
            width,
        )
        .map_err(|e| CliError::msg(format!("[cell]: {e}")))?;
        Some(match plan.neighbour_cutoff_bohr {
            Some(_) => d_auto,
            None => d_auto.max(CELL_CUTOFF_MARGIN * bound0 + width),
        })
    } else {
        None
    };
    let evaluated: RefCell<Vec<CellEval>> = RefCell::new(Vec::new());
    let warm = k_warm_start(cfg);
    let energy_and_gradient = |x: &[f64]| -> Result<(f64, Vec<f64>), FerricError> {
        let at = cc.physical(x)?;
        let mut mol = base.clone();
        for (i, a) in mol.atoms.iter_mut().enumerate() {
            (a.x, a.y, a.zpos) = (
                at.positions[3 * i],
                at.positions[3 * i + 1],
                at.positions[3 * i + 2],
            );
        }
        let mut plan_x = plan.clone();
        plan_x.lattice_bohr = at.lattice;
        if grid_cutoff.is_some() {
            plan_x.neighbour_cutoff_bohr = grid_cutoff;
        }
        let st = setup_at(&plan_x, s, mol)?;
        if let Some(d) = grid_cutoff {
            // A trial cell outside the held cutoff's coverage is named here,
            // with the remedy, rather than failing inside the grid build.
            ferric_pbc::dft::resolve_neighbour_cutoff_switched(
                &st.cell,
                Some(d),
                plan.neighbour_switch_bohr,
            )
            .map_err(|e| {
                FerricError::General(format!(
                    "variable-cell step: the trial cell (volume {:.4} Bohr^3) is outside the XC \
                     grid's held image cutoff ({e}); set [cell] neighbour_cutoff to at least the \
                     required value for the cells the relaxation reaches, or lower [optimize] \
                     trust_radius",
                    at.volume
                ))
            })?;
        }
        let run = if plan.kmesh.is_some() {
            k_derivs_warm(&plan_x, &st, Want::BOTH, warm.as_ref())?
        } else {
            gamma_derivs(&plan_x, &st, Want::BOTH)?
        };
        let (Some(grad), Some(sigma)) = (run.grad, run.sigma) else {
            return Err(FerricError::General(
                "internal: a converged variable-cell step carries no force or stress".into(),
            ));
        };
        let grad: Vec<f64> = grad.iter().copied().collect();
        let h = CellCoords::enthalpy(run.energy, p_au, at.volume);
        let g = cc.gradient_with(&at, &grad, &sigma, p_au, mutation)?;
        let residual_gpa = cr.mode.stress_residual(&sigma, p_au) * gpa;
        let [a, b, c, al, be, ga] = cell_parameters(&at.lattice);
        println!(
            "  eval {:3}: E = {:.10}  H = {:.10}  V = {:.5} Bohr^3  a,b,c = {a:.5} {b:.5} {c:.5} A  \
             alpha,beta,gamma = {al:.3} {be:.3} {ga:.3}  residual = {residual_gpa:.4e} GPa",
            evaluated.borrow().len(),
            run.energy,
            h,
            at.volume,
        );
        evaluated.borrow_mut().push(CellEval {
            x: x.to_vec(),
            energy: run.energy,
            enthalpy: h,
            cell: at,
            grad,
            sigma,
            residual_gpa,
            h_grad: g.clone(),
        });
        Ok((h, g))
    };
    let stress_thresh = cr.stress_thresh_gpa;
    let mut stress_ok = |x: &[f64]| -> bool {
        evaluated
            .borrow()
            .iter()
            .rev()
            .find(|e| e.x == x)
            .is_some_and(|e| e.residual_gpa < stress_thresh)
    };
    // Initial inverse Hessian: 1 for an atom (as the fixed-lattice optimizer),
    // and for a cell coordinate the Newton value for an assumed stiffness
    // `CELL_STIFFNESS_GPA`: `H'' = Omega0 C / L^2 = C L` for a strain times L, so
    // `1 / (C L)` (the identity would take a solid to be 1 Hartree/Bohr^2 stiff
    // in strain, two orders too hard, and creep).
    let cell_h = 1.0 / (CELL_STIFFNESS_GPA / gpa * cc.length());
    let mut inv_h = vec![1.0; 3 * n_atoms];
    inv_h.extend(std::iter::repeat_n(cell_h, cr.mode.n_dof()));
    print_header(cfg, plan, s);
    let mode_name = match cr.mode {
        ferric_pbc::cellopt::CellMode::Full => "full",
        ferric_pbc::cellopt::CellMode::Isotropic => "isotropic",
    };
    println!(
        "  task       = optimize (Cartesian BFGS, variable cell \"{mode_name}\" at P = {} GPa, \
         analytic {} {} gradient and stress, one SCF per step)",
        cr.pressure_gpa,
        if plan.kmesh.is_some() {
            "k-point"
        } else {
            "Gamma"
        },
        plan.route.label()
    );
    println!(
        "  cell coordinates = strain of the initial cell times L = Omega0^(1/3) = {:.6} Bohr \
         (initial inverse Hessian {:.3e} Bohr^2/Hartree, a {} GPa stiffness); converged on E, \
         g_max, g_rms of the enthalpy gradient AND the stress residual (max|sigma + P| for \
         \"full\", |pressure - P| for \"isotropic\") < {} GPa",
        cc.length(),
        cell_h,
        CELL_STIFFNESS_GPA,
        stress_thresh
    );
    if let Some(d) = grid_cutoff {
        println!(
            "  XC grid    = image cutoff D = {d:.4} Bohr held at the initial cell{}",
            if plan.neighbour_switch_bohr > 0.0 {
                format!(
                    " (smooth taper of width {} Bohr)",
                    plan.neighbour_switch_bohr
                )
            } else {
                String::new()
            }
        );
        if plan.neighbour_switch_bohr == 0.0 {
            println!(
                "  note       = [cell] neighbour_switch = 0 is a HARD grid cutoff: the energy \
                 jumps wherever an image crosses D (measured up to 4e-5 Hartree) and the analytic \
                 force and stress do not see the jumps; set neighbour_switch (e.g. 2 Bohr in a \
                 unit of the cell) for a smooth surface"
            );
        }
    }
    if let Some(m) = mutation {
        println!("  TEST HOOK  = FERRIC_TEST_CELL_GRAD_MUTATION active ({m:?}); the gradient is deliberately wrong");
    }
    let (x, _h, steps, converged) = optimize_coordinates_until(
        &x0,
        &opt_config,
        Some(&inv_h),
        &mut stress_ok,
        energy_and_gradient,
    )
    .map_err(CliError::msg)?;
    let evals = evaluated.into_inner();
    let Some(fin) = evals.iter().rev().find(|e| e.x == x) else {
        return Err(CliError::msg(
            "internal: the returned cell was never evaluated",
        ));
    };
    println!("  steps      = {steps}");
    println!("  converged  = {converged}");
    println!("  energy     = {:.10} Hartree/cell", fin.energy);
    println!(
        "  enthalpy   = {:.10} Hartree/cell (E + P Omega, P = {} GPa)",
        fin.enthalpy, cr.pressure_gpa
    );
    println!("  final lattice (Angstrom, rows):");
    print_lattice_angstrom(&fin.cell.lattice);
    let [a, b, c, al, be, ga] = cell_parameters(&fin.cell.lattice);
    println!("  final cell  a, b, c = {a:.6} {b:.6} {c:.6} Angstrom; alpha, beta, gamma = {al:.4} {be:.4} {ga:.4} deg");
    println!(
        "  final volume = {:.6} Bohr^3 = {:.6} Angstrom^3 (initial {:.6} Bohr^3)",
        fin.cell.volume,
        fin.cell.volume / ANGSTROM_TO_BOHR.powi(3),
        cc.reference_volume()
    );
    println!("  final stress sigma = (1/Omega) dE/d(strain), Hartree/Bohr^3 (rows x, y, z):");
    for row in &fin.sigma {
        println!("    {:+.12e} {:+.12e} {:+.12e}", row[0], row[1], row[2]);
    }
    println!("  final stress (GPa):");
    for row in &stress_gpa(&fin.sigma) {
        println!("    {:+.8e} {:+.8e} {:+.8e}", row[0], row[1], row[2]);
    }
    println!(
        "  stress asymmetry = max|sigma - sigma^T|/2 = {:.3e} GPa (a rotation torque, zero for a \
         rotation-invariant energy; the XC grid's orientation noise otherwise; only the symmetric \
         part drives the optimizer)",
        antisymmetric_max(&fin.sigma) * gpa
    );
    println!(
        "  final pressure = {:.6} GPa (external {} GPa); stress residual = {:.4e} GPa",
        pressure_gpa(&fin.sigma),
        cr.pressure_gpa,
        fin.residual_gpa
    );
    let mut mol_fin = base.clone();
    for (i, a) in mol_fin.atoms.iter_mut().enumerate() {
        (a.x, a.y, a.zpos) = (
            fin.cell.positions[3 * i],
            fin.cell.positions[3 * i + 1],
            fin.cell.positions[3 * i + 2],
        );
    }
    println!("  final geometry (Angstrom, Cartesian; atoms may sit outside the reference cell):");
    for a in &mol_fin.atoms {
        println!(
            "    {:<3} {:14.8} {:14.8} {:14.8}",
            a.symbol,
            a.x / ANGSTROM_TO_BOHR,
            a.y / ANGSTROM_TO_BOHR,
            a.zpos / ANGSTROM_TO_BOHR
        );
    }
    let gmax = fin.grad.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    println!("  final gradient dE/dR (Hartree/Bohr per cell), max |g| = {gmax:.3e}:");
    for (a, row) in mol_fin.atoms.iter().zip(fin.grad.chunks(3)) {
        println!(
            "    {:<3} {:14.8} {:14.8} {:14.8}",
            a.symbol, row[0], row[1], row[2]
        );
    }
    if !converged {
        eprintln!(
            "warning: the periodic variable-cell optimization did not converge in {steps} steps \
             (stress residual = {:.3e} GPa against {} GPa; the cell and geometry above are the \
             last accepted point)",
            fin.residual_gpa, cr.stress_thresh_gpa
        );
    }
    let evaluations = evals
        .iter()
        .map(|e| {
            serde_json::json!({
                "energy": e.energy,
                "enthalpy": e.enthalpy,
                "volume_bohr3": e.cell.volume,
                "lattice_bohr": e.cell.lattice,
                "stress_residual_gpa": e.residual_gpa,
            })
        })
        .collect();
    let info = OptimizeInfo {
        geometry_bohr: fin.cell.positions.clone(),
        gradient: fin.grad.clone(),
        cell: Some(CellInfo {
            mode: mode_name,
            pressure_gpa: cr.pressure_gpa,
            lattice_bohr: fin.cell.lattice,
            volume_bohr3: fin.cell.volume,
            sigma: fin.sigma,
            enthalpy: fin.enthalpy,
            stress_residual_gpa: fin.residual_gpa,
            optimizer_vector: fin.x.clone(),
            enthalpy_gradient: fin.h_grad.clone(),
            evaluations,
        }),
    };
    Ok((
        Outcome {
            energy: fin.energy,
            converged,
            energy_is: "total",
            iterations: None,
        },
        Some(info),
    ))
}

#[cfg(test)]
mod warm_start_tests {
    use super::*;

    fn key() -> KWarmKey {
        KWarmKey {
            route: PeriodicRoute::Rhf,
            kmesh: Some(([1, 1, 3], MeshCentring::Gamma)),
            nao: 2,
            symbols: vec!["H".into(), "H".into()],
            nelec: 2,
            multiplicity: 1,
        }
    }

    /// The stored density is handed back only for the same problem identity
    /// (route, mesh, basis size and atoms, electrons, spin); any difference
    /// starts from the core guess.
    #[test]
    fn a_warm_start_is_ignored_when_the_problem_identity_differs() {
        let mut w = KWarmStart::default();
        assert!(w.guess(&key()).is_none());
        w.store(key(), vec![KDensity::zeros((2, 2)); 3]);
        assert_eq!(w.guess(&key()).map(<[KDensity]>::len), Some(3));
        let variants: [fn(&mut KWarmKey); 6] = [
            |k| k.route = PeriodicRoute::Rks,
            |k| k.kmesh = Some(([1, 1, 2], MeshCentring::Gamma)),
            |k| k.kmesh = Some(([1, 1, 3], MeshCentring::MonkhorstPack)),
            |k| k.nao = 4,
            |k| k.symbols[1] = "He".into(),
            |k| k.nelec = 4,
        ];
        for f in variants {
            let mut k = key();
            f(&mut k);
            assert!(w.guess(&k).is_none());
        }
        let mut k = key();
        k.multiplicity = 3;
        assert!(w.guess(&k).is_none());
    }
}
