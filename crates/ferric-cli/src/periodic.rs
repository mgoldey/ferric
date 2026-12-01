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
    kpoint_roks_stress, kpoint_uhf_gradient, kpoint_uks_gradient, kpoint_uks_stress,
    solve_krhf_keep, solve_krks_keep, solve_krohf, solve_krohf_keep, solve_kroks, solve_kroks_keep,
    solve_kuhf_keep, solve_kuks, solve_kuks_keep, KGradConfig, KRetained, KUksConfig,
    KUksGradConfig, KUksStressConfig,
};
use ferric_scf::result::ScfResult;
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
/// per cell), full precision.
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
    }
    extra
}

/// What a `task = "optimize"` run adds to the run log: the returned geometry
/// (Bohr, flat `[x0, y0, z0, x1, ...]`) and the analytic gradient evaluated at
/// exactly that geometry (same layout, Hartree/Bohr per cell).
struct OptimizeInfo {
    geometry_bohr: Vec<f64>,
    gradient: Vec<f64>,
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
    let mut c = GammaRksConfig::new(plan.functional.as_deref().unwrap_or("LDA"));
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
    println!(
        "  grid       = {} points ({}x{}, neighbour cutoff {:.4} Bohr), {:.8} electrons",
        r.n_grid_points, plan.n_radial, plan.n_angular, r.neighbour_cutoff, r.electrons_on_grid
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
    println!(
        "  lindep     = threshold {:.1e}, kept {}..{} per k ({} total){}",
        l.threshold,
        l.min_kept,
        l.max_kept,
        l.total_kept,
        if l.near_noise_floor {
            ", NEAR the overlap noise floor"
        } else {
            ""
        }
    );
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
        plan.functional.as_deref().unwrap_or("LDA"),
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

/// What a k-point stress run reports: the SCF it differentiated and sigma.
struct KStressRun {
    label: &'static str,
    energy: f64,
    /// `None` when the library reported the non-convergence as an error
    /// (the Kohn-Sham and open-shell retained solvers), which carries no count.
    iterations: Option<usize>,
    converged: bool,
    /// `None` when the SCF did not converge (no stress at a non-stationary
    /// density; the run still reports iterations and `not_converged`).
    sigma: Option<Mat3>,
}

impl KStressRun {
    fn unconverged(label: &'static str, energy: f64, iterations: usize) -> Self {
        KStressRun {
            label,
            energy,
            iterations: Some(iterations),
            converged: false,
            sigma: None,
        }
    }
}

/// The k-point mesh, plan and stress budget of one stress evaluation.
struct KStressCtx<'a> {
    plan: &'a PeriodicPlan,
    s: &'a Setup,
    mesh: KPointMesh,
}

impl KStressCtx<'_> {
    /// The retained hcore and J/K are charged against the same budget.
    fn scfg(&self, kept: &KRetained) -> KStressConfig {
        KStressConfig {
            budget_bytes: Some(kept.derivative_budget(budget_bytes(self.plan))),
            ..Default::default()
        }
    }

    fn xc_cfg(&self, kept: &KRetained, grid: &PeriodicGridConfig, ao: f64) -> KRksStressConfig {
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
            base: self.xc_cfg(kept, grid, ao),
            ..Default::default()
        }
    }

    fn functional(&self) -> &str {
        self.plan.functional.as_deref().unwrap_or("LDA")
    }
}

fn k_stress_rhf(x: &KStressCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = krhf_config(plan, s);
    let (r, kept) = solve_krhf_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.converged {
        return Ok(KStressRun::unconverged(
            "k-point RHF",
            r.energy,
            r.iterations,
        ));
    }
    let jk = kept.stress_jk(s.aux.as_ref(), &c.rsgdf)?;
    let sigma = kpoint_rhf_stress(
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
    .sigma;
    Ok(KStressRun {
        label: "k-point RHF",
        energy: r.energy,
        iterations: Some(r.iterations),
        converged: r.converged,
        sigma: Some(sigma),
    })
}

fn k_stress_uhf(x: &KStressCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = kuhf_config(plan, s);
    let (r, kept) = solve_kuhf_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.scf.converged {
        return Ok(KStressRun::unconverged(
            "k-point UHF",
            r.scf.energy,
            r.scf.iterations,
        ));
    }
    let jk = kept.stress_jk(s.aux.as_ref(), &c.rsgdf)?;
    let sigma = kpoint_uhf_stress(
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
    .sigma;
    Ok(KStressRun {
        label: "k-point UHF",
        energy: r.scf.energy,
        iterations: Some(r.scf.iterations),
        converged: r.scf.converged,
        sigma: Some(sigma),
    })
}

fn k_stress_rks(x: &KStressCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = krks_config(plan, s);
    let (r, kept) = solve_krks_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.scf.converged {
        return Ok(KStressRun::unconverged(
            "k-point RKS",
            r.scf.energy,
            r.scf.iterations,
        ));
    }
    let jk = kept.stress_jk(s.aux.as_ref(), &c.krhf.rsgdf)?;
    let sigma = kpoint_rks_stress(
        &s.cell,
        &s.prep,
        &x.mesh,
        &c.krhf.hcore,
        &kept.hk,
        jk,
        &r.scf,
        x.functional(),
        &x.xc_cfg(&kept, &c.grid, c.xc.ao_threshold),
    )?
    .sigma;
    Ok(KStressRun {
        label: "k-point RKS",
        energy: r.scf.energy,
        iterations: Some(r.scf.iterations),
        converged: r.scf.converged,
        sigma: Some(sigma),
    })
}

fn k_stress_uks(x: &KStressCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = kuks_config(plan, s);
    let (r, kept) = solve_kuks_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.scf.converged {
        return Ok(KStressRun::unconverged(
            "k-point UKS",
            r.scf.energy,
            r.scf.iterations,
        ));
    }
    let jk = kept.stress_jk(s.aux.as_ref(), &c.kuhf.rsgdf)?;
    let sigma = kpoint_uks_stress(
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
    .sigma;
    Ok(KStressRun {
        label: "k-point UKS",
        energy: r.scf.energy,
        iterations: Some(r.scf.iterations),
        converged: r.scf.converged,
        sigma: Some(sigma),
    })
}

/// ROKS (`plan.route == Roks`) and ROHF stress.
fn k_stress_ro(x: &KStressCtx<'_>) -> Result<KStressRun, FerricError> {
    let (plan, s) = (x.plan, x.s);
    let aux = s.aux.as_ref();
    if plan.route == PeriodicRoute::Roks {
        let c = kroks_config(plan, s);
        let (r, kept) = solve_kroks_keep(&s.cell, &s.prep, aux, &x.mesh, &c)?;
        if !r.scf.converged {
            return Ok(KStressRun::unconverged(
                "k-point ROKS",
                r.scf.energy,
                r.scf.iterations,
            ));
        }
        let jk = kept.stress_jk(aux, &c.rohf.rsgdf)?;
        let sigma = kpoint_roks_stress(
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
        .sigma;
        return Ok(KStressRun {
            label: "k-point ROKS",
            energy: r.scf.energy,
            iterations: Some(r.scf.iterations),
            converged: r.scf.converged,
            sigma: Some(sigma),
        });
    }
    let c = krohf_config(plan, s);
    let (r, kept) = solve_krohf_keep(&s.cell, &s.prep, aux, &x.mesh, &c)?;
    if !r.scf.converged {
        return Ok(KStressRun::unconverged(
            "k-point ROHF",
            r.scf.energy,
            r.scf.iterations,
        ));
    }
    let jk = kept.stress_jk(aux, &c.rsgdf)?;
    let gc = KUksStressConfig {
        base: KRksStressConfig {
            stress: x.scfg(&kept),
            ..Default::default()
        },
        ..Default::default()
    };
    let sigma = kpoint_rohf_stress(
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
    .sigma;
    Ok(KStressRun {
        label: "k-point ROHF",
        energy: r.scf.energy,
        iterations: Some(r.scf.iterations),
        converged: r.scf.converged,
        sigma: Some(sigma),
    })
}

fn k_stress(plan: &PeriodicPlan, s: &Setup) -> Result<KStressRun, FerricError> {
    let Some((n, c)) = plan.kmesh else {
        return Err(FerricError::General(
            "internal: k-point stress without kmesh".into(),
        ));
    };
    let x = KStressCtx {
        plan,
        s,
        mesh: KPointMesh::new(&s.cell, n, c)?,
    };
    let run = match plan.route {
        PeriodicRoute::Rhf => k_stress_rhf(&x),
        PeriodicRoute::Uhf => k_stress_uhf(&x),
        PeriodicRoute::Rks => k_stress_rks(&x),
        PeriodicRoute::Uks => k_stress_uks(&x),
        PeriodicRoute::Roks | PeriodicRoute::Rohf => k_stress_ro(&x),
        other => Err(FerricError::General(format!(
            "internal: k-point {} has no analytic stress",
            other.label()
        ))),
    };
    soft_convergence(plan, run)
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
        soft_convergence(plan, gamma_stress(plan, s))
    }
}

/// `[cell] stress = true`: the SCF (k-point: through the retained hcore /
/// J/K; Gamma point: [`gamma_stress`]) and its analytic stress tensor,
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

/// The k-point mesh and derivative budget of one force evaluation.
struct KForceCtx<'a> {
    plan: &'a PeriodicPlan,
    s: &'a Setup,
    mesh: KPointMesh,
}

impl KForceCtx<'_> {
    /// The retained hcore and J/K are charged against the same budget.
    fn gcfg(&self, kept: &KRetained) -> KGradConfig {
        KGradConfig {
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
        self.plan.functional.as_deref().unwrap_or("LDA")
    }
}

fn k_force_rhf(x: &KForceCtx<'_>) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = krhf_config(plan, s);
    let (r, kept) = solve_krhf_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.converged {
        return Err(x.not_converged(r.iterations, r.energy));
    }
    let g = kpoint_rhf_gradient(
        &s.cell,
        &s.prep,
        &x.mesh,
        &c.hcore,
        &kept.hk,
        kept.grad_jk(s.aux.as_ref(), &c.rsgdf)?,
        &r,
        plan.exxdiv,
        &x.gcfg(&kept),
    )?;
    Ok((r.energy, g.grad))
}

fn k_force_uhf(x: &KForceCtx<'_>) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = kuhf_config(plan, s);
    let (r, kept) = solve_kuhf_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    if !r.scf.converged {
        return Err(x.not_converged(r.scf.iterations, r.scf.energy));
    }
    let g = kpoint_uhf_gradient(
        &s.cell,
        &s.prep,
        &x.mesh,
        &c.hcore,
        &kept.hk,
        kept.grad_jk(s.aux.as_ref(), &c.rsgdf)?,
        &r.scf,
        plan.exxdiv,
        &x.gcfg(&kept),
    )?;
    Ok((r.scf.energy, g.grad))
}

fn k_force_rks(x: &KForceCtx<'_>) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = krks_config(plan, s);
    // The force's own allowlist (LDA / GGA / global hybrid / SCAN, r2SCAN,
    // TPSS / range-separated hybrid on dense J/K), independent of the energy gate in
    // `check_kpoint_support`.
    x.check_functional(DerivSpin::Restricted)?;
    let (r, kept) = solve_krks_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    // `solve_krks_keep` itself errors on a non-converged SCF.
    let rcfg = x.xc_cfg(&kept, &c.grid, c.xc.ao_threshold);
    let g = kpoint_rks_gradient(
        &s.cell,
        &s.prep,
        &x.mesh,
        &c.krhf.hcore,
        &kept.hk,
        kept.grad_jk(s.aux.as_ref(), &c.krhf.rsgdf)?,
        &r.scf,
        x.functional(),
        &rcfg,
    )?;
    Ok((r.scf.energy, g.grad))
}

fn k_force_uks(x: &KForceCtx<'_>) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let (plan, s) = (x.plan, x.s);
    let c = kuks_config(plan, s);
    x.check_functional(DerivSpin::Unrestricted)?;
    let (r, kept) = solve_kuks_keep(&s.cell, &s.prep, s.aux.as_ref(), &x.mesh, &c)?;
    // `solve_kuks_keep` itself errors on a non-converged SCF.
    let gc = KUksGradConfig {
        base: x.xc_cfg(&kept, &c.grid, c.xc.ao_threshold),
        ..Default::default()
    };
    let g = kpoint_uks_gradient(
        &s.cell,
        &s.prep,
        &x.mesh,
        &c.kuhf.hcore,
        &kept.hk,
        kept.grad_jk(s.aux.as_ref(), &c.kuhf.rsgdf)?,
        &r.scf,
        x.functional(),
        &gc,
    )?;
    Ok((r.scf.energy, g.grad))
}

/// ROKS (`plan.functional` set) and ROHF forces (dense-AFT and RS-GDF J/K).
fn k_force_ro(x: &KForceCtx<'_>) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let (plan, s) = (x.plan, x.s);
    let aux = s.aux.as_ref();
    let (energy, grad) = if plan.route == PeriodicRoute::Roks {
        x.check_functional(DerivSpin::RestrictedOpen)?;
        let c = kroks_config(plan, s);
        let (r, kept) = solve_kroks_keep(&s.cell, &s.prep, aux, &x.mesh, &c)?;
        let gc = KUksGradConfig {
            base: x.xc_cfg(&kept, &c.grid, c.xc.ao_threshold),
            ..Default::default()
        };
        let jk = kept.grad_jk(aux, &c.rohf.rsgdf)?;
        let g = kpoint_roks_gradient(
            &s.cell,
            &s.prep,
            &x.mesh,
            &c.rohf.hcore,
            &kept.hk,
            jk,
            &r.scf,
            x.functional(),
            &gc,
        )?;
        (r.scf.energy, g.grad)
    } else {
        let c = krohf_config(plan, s);
        let (r, kept) = solve_krohf_keep(&s.cell, &s.prep, aux, &x.mesh, &c)?;
        let gc = KUksGradConfig {
            base: KRksGradConfig {
                grad: x.gcfg(&kept),
                ..Default::default()
            },
            ..Default::default()
        };
        let jk = kept.grad_jk(aux, &c.rsgdf)?;
        let g = kpoint_rohf_gradient(
            &s.cell,
            &s.prep,
            &x.mesh,
            &c.hcore,
            &kept.hk,
            jk,
            &r.scf,
            plan.exxdiv,
            &gc,
        )?;
        (r.scf.energy, g.grad)
    };
    Ok((energy, grad))
}

/// k-point energy and analytic force of one geometry, through the hcore
/// output and J/K object the SCF ran on (`solve_k*_keep`). The SCF must
/// converge: a force at a non-stationary density is meaningless.
fn k_energy_and_gradient(
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let Some((n, c)) = plan.kmesh else {
        return Err(FerricError::General(
            "internal: k-point gradient without kmesh".into(),
        ));
    };
    let x = KForceCtx {
        plan,
        s,
        mesh: KPointMesh::new(&s.cell, n, c)?,
    };
    match plan.route {
        PeriodicRoute::Rhf => k_force_rhf(&x),
        PeriodicRoute::Uhf => k_force_uhf(&x),
        PeriodicRoute::Rks => k_force_rks(&x),
        PeriodicRoute::Uks => k_force_uks(&x),
        PeriodicRoute::Roks | PeriodicRoute::Rohf => k_force_ro(&x),
        other => Err(FerricError::General(format!(
            "internal: k-point {} has no analytic force",
            other.label()
        ))),
    }
}

// ───────────────────────────────────── k-point open-shell KS / ROHF ──

fn kuks_config(plan: &PeriodicPlan, s: &Setup) -> KUksConfig {
    let mut c = KUksConfig::new(
        &s.cell,
        plan.exxdiv,
        plan.functional.as_deref().unwrap_or("LDA"),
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
        plan.functional.as_deref().unwrap_or("LDA"),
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

/// The route's Gamma SCF on `sys` (built with `for_gradient = true`) and its
/// analytic nuclear gradient (`ferric_pbc::grad`, dense AFT or RS-GDF J/K):
/// `(E per cell, dE/dR natoms x 3 in Hartree/Bohr)`. The driver configs are
/// the energy path's own ([`rks_config`] etc.), so the gradient is the
/// derivative of the energy `task = "energy"` reports.
fn gamma_energy_and_gradient(
    plan: &PeriodicPlan,
    s: &Setup,
    sys: &GammaSystem,
) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let jk = grad_jk(s, sys)?;
    let gcfg = GammaGradConfig {
        budget_bytes: jk.derivative_budget(plan),
        ..Default::default()
    };
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &sys.hcfg, &sys.hc);
    let ints = sys.ints.scf();
    let x = plan.exxdiv;
    let (energy, g) = match plan.route {
        PeriodicRoute::Rhf => {
            let scf = gamma_rhf_scf(s, sys, &gamma_scf_config(plan))?;
            require_converged(plan, &scf)?;
            let g = match &jk {
                GradJk::Dense(e) => {
                    gamma_rhf_gradient_with(cell, prep, hcfg, hc, e, &scf, x, &gcfg)?
                }
                GradJk::Fit(f) => {
                    gamma_rhf_gradient_rsgdf(cell, prep, hcfg, hc, f, &scf, x, &gcfg)?
                }
            };
            (scf.energy, g)
        }
        PeriodicRoute::Uhf => {
            let r = gamma_uhf(cell, prep, hc, ints, &uhf_config(plan))?;
            require_converged(plan, &r.scf)?;
            let scf = &r.scf;
            let g = match &jk {
                GradJk::Dense(e) => {
                    gamma_uhf_gradient_with(cell, prep, hcfg, hc, e, scf, x, &gcfg)?
                }
                GradJk::Fit(f) => gamma_uhf_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, x, &gcfg)?,
            };
            (scf.energy, g)
        }
        PeriodicRoute::Rohf => {
            let r = gamma_rohf(cell, prep, hc, ints, &rohf_config(plan))?;
            require_converged(plan, &r.scf)?;
            let scf = &r.scf;
            let g = match &jk {
                GradJk::Dense(e) => {
                    gamma_rohf_gradient_with(cell, prep, hcfg, hc, e, scf, x, &gcfg)?
                }
                GradJk::Fit(f) => {
                    gamma_rohf_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, x, &gcfg)?
                }
            };
            (scf.energy, g)
        }
        PeriodicRoute::Rks => {
            let c = rks_config(plan);
            let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_rks_any_keep(
                cell,
                prep,
                hc,
                ints,
                s.aux.as_ref(),
                rsh_sizing(plan),
                &c,
            )?;
            require_converged(plan, &r.scf)?;
            let scf = &r.scf;
            if let Some(g) = routed_rks_gradient(plan, s, sys, &jk, scf, &c, rsh_k.as_ref())? {
                return Ok((scf.energy, g));
            }
            let g = match &jk {
                GradJk::Dense(e) => {
                    gamma_rks_gradient_with(cell, prep, hcfg, hc, e, scf, &c, &gcfg)?
                }
                GradJk::Fit(f) => {
                    gamma_rks_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, &c, &gcfg)?
                }
            };
            (scf.energy, g)
        }
        PeriodicRoute::Uks => return gamma_uks_energy_and_gradient(plan, s, sys, &jk, &gcfg),
        PeriodicRoute::Roks => return gamma_roks_energy_and_gradient(plan, s, sys, &jk, &gcfg),
        // Refused by `periodic_plan`.
        PeriodicRoute::Mp2 | PeriodicRoute::Drpa => {
            return Err(FerricError::General(format!(
                "internal: periodic {} has no analytic gradient",
                plan.route.label()
            )))
        }
    };
    Ok((energy, g.grad))
}

/// The Gamma UKS SCF of [`gamma_energy_and_gradient`] through the bindings'
/// shared entry (`gamma_uks_any_keep`) and its force: a range-separated
/// hybrid routed through the 1x1x1 k-point UKS force on the SCF's own
/// exchange (`gamma_uks_rsh_gradient`, dense AFT or RS-GDF), anything else
/// the native Gamma UKS force on `jk`.
fn gamma_uks_energy_and_gradient(
    plan: &PeriodicPlan,
    s: &Setup,
    sys: &GammaSystem,
    jk: &GradJk<'_>,
    gcfg: &GammaGradConfig,
) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &sys.hcfg, &sys.hc);
    let c = uks_config(plan);
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_uks_any_keep(
        cell,
        prep,
        hc,
        sys.ints.scf(),
        s.aux.as_ref(),
        rsh_sizing(plan),
        &c,
    )?;
    require_converged(plan, &r.scf)?;
    let scf = &r.scf;
    // A range-separated meta-GGA (LC-TMLYP) keeps its attenuated exchange: it
    // takes the range-separated route below, not the global-hybrid one.
    if rsh_k.is_none() && ferric_pbc::dft::is_meta_gga_name(&c.functional) {
        let mcfg = open_mgga_config(plan, jk);
        let mjk = jk.mgga_jk(plan);
        let g = ferric_pbc::gamma_mgga::gamma_uks_mgga_gradient_jk(
            cell, prep, hcfg, scf, &c, mjk, &mcfg,
        )?;
        return Ok((scf.energy, g.grad));
    }
    let g = match (rsh_k.as_ref(), jk) {
        (Some(ex), _) => {
            let kg = KGradConfig {
                budget_bytes: jk.rsh_derivative_budget(plan, ex),
                ..Default::default()
            };
            ferric_pbc::gamma_rsh::gamma_uks_rsh_gradient(cell, prep, hcfg, scf, &c, ex, &kg)?.grad
        }
        (None, GradJk::Dense(e)) => {
            gamma_uks_gradient_with(cell, prep, hcfg, hc, e, scf, &c, gcfg)?.grad
        }
        (None, GradJk::Fit(f)) => {
            gamma_uks_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, &c, gcfg)?.grad
        }
    };
    Ok((scf.energy, g))
}

/// The Gamma ROKS SCF of [`gamma_energy_and_gradient`] through the bindings'
/// shared entry (`gamma_roks_any_keep`) and its force: a range-separated
/// hybrid routed through the 1x1x1 k-point ROKS force on the SCF's own
/// exchange (`gamma_roks_rsh_gradient`, dense AFT or RS-GDF), anything else
/// the native Gamma ROKS force on `jk`.
fn gamma_roks_energy_and_gradient(
    plan: &PeriodicPlan,
    s: &Setup,
    sys: &GammaSystem,
    jk: &GradJk<'_>,
    gcfg: &GammaGradConfig,
) -> Result<(f64, ndarray::Array2<f64>), FerricError> {
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &sys.hcfg, &sys.hc);
    let c = roks_config(plan);
    let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_roks_any_keep(
        cell,
        prep,
        hc,
        sys.ints.scf(),
        s.aux.as_ref(),
        rsh_sizing(plan),
        &c,
    )?;
    require_converged(plan, &r.scf)?;
    let scf = &r.scf;
    // A range-separated meta-GGA (LC-TMLYP) keeps its attenuated exchange: it
    // takes the range-separated route below, not the global-hybrid one.
    if rsh_k.is_none() && ferric_pbc::dft::is_meta_gga_name(&c.functional) {
        let mcfg = open_mgga_config(plan, jk);
        let mjk = jk.mgga_jk(plan);
        let g = ferric_pbc::gamma_mgga::gamma_roks_mgga_gradient_jk(
            cell, prep, hcfg, scf, &c, mjk, &mcfg,
        )?;
        return Ok((scf.energy, g.grad));
    }
    let g = match (rsh_k.as_ref(), jk) {
        (Some(ex), _) => {
            let kg = KGradConfig {
                budget_bytes: jk.rsh_derivative_budget(plan, ex),
                ..Default::default()
            };
            ferric_pbc::gamma_rsh::gamma_roks_rsh_gradient(cell, prep, hcfg, scf, &c, ex, &kg)?.grad
        }
        (None, GradJk::Dense(e)) => {
            gamma_roks_gradient_with(cell, prep, hcfg, hc, e, scf, &c, gcfg)?.grad
        }
        (None, GradJk::Fit(f)) => {
            gamma_roks_gradient_rsgdf(cell, prep, hcfg, hc, f, scf, &c, gcfg)?.grad
        }
    };
    Ok((scf.energy, g))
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

/// A stress report of a converged Gamma SCF, or the not-converged report (no
/// stress at a non-stationary density).
fn gamma_stress_report(
    plan: &PeriodicPlan,
    scf: &ScfResult,
    sigma: impl FnOnce() -> Result<Mat3, FerricError>,
) -> Result<KStressRun, FerricError> {
    if !scf.converged {
        return Ok(KStressRun::unconverged(
            plan.route.label(),
            scf.energy,
            scf.iterations,
        ));
    }
    Ok(KStressRun {
        label: plan.route.label(),
        energy: scf.energy,
        iterations: Some(scf.iterations),
        converged: true,
        sigma: Some(sigma()?),
    })
}

/// `[cell] stress = true` at the Gamma point: the route's Gamma SCF (the
/// energy path's own configs) and its analytic stress, routed as the Python
/// `run_*_gamma(with_stress=True)` does (`gamma_derivatives`,
/// `gamma_rsh_derivatives`): the native Gamma stress on dense-AFT or RS-GDF
/// J/K, a range-separated hybrid and a meta-GGA (closed shell on either J;
/// open-shell SCAN / r2SCAN on the dense-AFT J) through the 1x1x1 k-point
/// stress. The request gates (`config::check_gamma_stress_request`)
/// run at plan time.
fn gamma_stress(plan: &PeriodicPlan, s: &Setup) -> Result<KStressRun, FerricError> {
    let sys = gamma_system(plan, s, true)?;
    let jk = grad_jk(s, &sys)?;
    let scfg = GammaStressConfig {
        budget_bytes: jk.derivative_budget(plan),
        ..Default::default()
    };
    let (cell, prep, hcfg, hc) = (&s.cell, &s.prep, &sys.hcfg, &sys.hc);
    let ints = sys.ints.scf();
    let x = plan.exxdiv;
    let sizing = rsh_sizing(plan);
    let sig = |st: ferric_pbc::GammaStress| st.sigma;
    match plan.route {
        PeriodicRoute::Rhf => {
            let scf = gamma_rhf_scf(s, &sys, &gamma_scf_config(plan))?;
            gamma_stress_report(plan, &scf, || {
                Ok(sig(match &jk {
                    GradJk::Dense(e) => gamma_rhf_stress(cell, prep, hcfg, hc, e, &scf, x, &scfg)?,
                    GradJk::Fit(f) => {
                        gamma_rhf_stress_rsgdf(cell, prep, hcfg, hc, f, &scf, x, &scfg)?
                    }
                }))
            })
        }
        PeriodicRoute::Uhf => {
            let r = gamma_uhf(cell, prep, hc, ints, &uhf_config(plan))?;
            gamma_stress_report(plan, &r.scf, || {
                Ok(sig(match &jk {
                    GradJk::Dense(e) => {
                        gamma_uhf_stress(cell, prep, hcfg, hc, e, &r.scf, x, &scfg)?
                    }
                    GradJk::Fit(f) => {
                        gamma_uhf_stress_rsgdf(cell, prep, hcfg, hc, f, &r.scf, x, &scfg)?
                    }
                }))
            })
        }
        PeriodicRoute::Rohf => {
            let r = gamma_rohf(cell, prep, hc, ints, &rohf_config(plan))?;
            gamma_stress_report(plan, &r.scf, || match &jk {
                GradJk::Dense(e) => Ok(sig(gamma_rohf_stress(
                    cell, prep, hcfg, hc, e, &r.scf, x, &scfg,
                )?)),
                // No native RS-GDF ROHF stress entry: the 1x1x1 k-point
                // stress on the SCF's own fit.
                GradJk::Fit(_) => Ok(ferric_pbc::gamma_mgga::gamma_rohf_stress_jk(
                    cell,
                    prep,
                    hcfg,
                    &r.scf,
                    x,
                    jk.mgga_jk(plan),
                    &open_mgga_config(plan, &jk),
                )?
                .sigma),
            })
        }
        PeriodicRoute::Rks => {
            let c = rks_config(plan);
            let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_rks_any_keep(
                cell,
                prep,
                hc,
                ints,
                s.aux.as_ref(),
                sizing,
                &c,
            )?;
            gamma_stress_report(plan, &r.scf, || {
                if let Some(sigma) =
                    routed_rks_stress(plan, s, &sys, &jk, &r.scf, &c, rsh_k.as_ref())?
                {
                    return Ok(sigma);
                }
                Ok(sig(match &jk {
                    GradJk::Dense(e) => {
                        gamma_rks_stress(cell, prep, hcfg, hc, e, &r.scf, &c, &scfg)?
                    }
                    GradJk::Fit(f) => {
                        gamma_rks_stress_rsgdf(cell, prep, hcfg, hc, f, &r.scf, &c, &scfg)?
                    }
                }))
            })
        }
        PeriodicRoute::Uks => {
            let c = uks_config(plan);
            let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_uks_any_keep(
                cell,
                prep,
                hc,
                ints,
                s.aux.as_ref(),
                sizing,
                &c,
            )?;
            gamma_stress_report(plan, &r.scf, || {
                if rsh_k.is_none() && ferric_pbc::dft::is_meta_gga_name(&c.functional) {
                    let mcfg = open_mgga_config(plan, &jk);
                    let mjk = jk.mgga_jk(plan);
                    let st = ferric_pbc::gamma_mgga::gamma_uks_mgga_stress_jk(
                        cell, prep, hcfg, &r.scf, &c, mjk, &mcfg,
                    )?;
                    return Ok(st.sigma);
                }
                if let Some(ex) = rsh_k.as_ref() {
                    let kc = KStressConfig {
                        budget_bytes: jk.rsh_derivative_budget(plan, ex),
                        ..Default::default()
                    };
                    let st = ferric_pbc::gamma_rsh::gamma_uks_rsh_stress(
                        cell, prep, hcfg, &r.scf, &c, ex, &kc,
                    )?;
                    return Ok(st.sigma);
                }
                Ok(sig(match &jk {
                    GradJk::Dense(e) => {
                        gamma_uks_stress(cell, prep, hcfg, hc, e, &r.scf, &c, &scfg)?
                    }
                    GradJk::Fit(f) => {
                        gamma_uks_stress_rsgdf(cell, prep, hcfg, hc, f, &r.scf, &c, &scfg)?
                    }
                }))
            })
        }
        PeriodicRoute::Roks => {
            // The library gate: validated range-separated hybrids and the
            // pure SCAN / r2SCAN run; everything else is refused by name
            // before any integral work.
            ferric_pbc::dft::check_gamma_roks_request(
                plan.functional.as_deref().unwrap_or("LDA"),
                &[ferric_pbc::kxcgrad::Deriv::Stress],
            )?;
            let c = roks_config(plan);
            let (r, rsh_k) = ferric_pbc::gamma_rsh::gamma_roks_any_keep(
                cell,
                prep,
                hc,
                ints,
                s.aux.as_ref(),
                sizing,
                &c,
            )?;
            gamma_stress_report(plan, &r.scf, || {
                if rsh_k.is_none() && ferric_pbc::dft::is_meta_gga_name(&c.functional) {
                    let mcfg = open_mgga_config(plan, &jk);
                    let mjk = jk.mgga_jk(plan);
                    let st = ferric_pbc::gamma_mgga::gamma_roks_mgga_stress_jk(
                        cell, prep, hcfg, &r.scf, &c, mjk, &mcfg,
                    )?;
                    return Ok(st.sigma);
                }
                // A range-separated ROKS stress is the 1x1x1 k-point ROKS
                // stress on the SCF's own exchange, dense AFT or RS-GDF.
                if let Some(ex) = rsh_k.as_ref() {
                    let kc = KStressConfig {
                        budget_bytes: jk.rsh_derivative_budget(plan, ex),
                        ..Default::default()
                    };
                    let st = ferric_pbc::gamma_rsh::gamma_roks_rsh_stress(
                        cell, prep, hcfg, &r.scf, &c, ex, &kc,
                    )?;
                    return Ok(st.sigma);
                }
                match &jk {
                    GradJk::Dense(e) => Ok(sig(gamma_roks_stress(
                        cell, prep, hcfg, hc, e, &r.scf, &c, &scfg,
                    )?)),
                    // No native RS-GDF ROKS stress entry: the 1x1x1 k-point
                    // stress on the SCF's own fit.
                    GradJk::Fit(_) => Ok(ferric_pbc::gamma_mgga::gamma_roks_stress_jk(
                        cell,
                        prep,
                        hcfg,
                        &r.scf,
                        &c,
                        jk.mgga_jk(plan),
                        &open_mgga_config(plan, &jk),
                    )?
                    .sigma),
                }
            })
        }
        PeriodicRoute::Mp2 | PeriodicRoute::Drpa => Err(FerricError::General(format!(
            "internal: Gamma {} has no analytic stress",
            plan.route.label()
        ))),
    }
}

/// `task = "optimize"`: at the Gamma point the analytic periodic force of the
/// route (`ferric_pbc::grad`: RHF/UHF/ROHF/RKS/UKS/ROKS on dense-AFT or
/// RS-GDF J/K); with `kmesh` the k-point RHF/UHF/RKS/UKS/ROKS/ROHF force
/// (`k_energy_and_gradient`: `ferric_pbc::kgrad`, `::kxcgrad`) fed to ferric's
/// Cartesian BFGS (`optimize_coordinates`) at a FIXED lattice (atoms only; no stress / lattice relaxation). Each step
/// rebuilds the cell, basis, hcore and J/K at the new positions and runs a
/// fresh SCF, which must converge. `periodic_plan` refuses every route without
/// an analytic force at the requested point (correlation, and any functional outside the library force gates).
fn run_periodic_optimize(
    cfg: &Config,
    plan: &PeriodicPlan,
    s: &Setup,
) -> Result<(Outcome, Option<OptimizeInfo>), CliError> {
    use ferric_scf::optimize::{optimize_coordinates, CoordSystem, OptimizeConfig};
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
    let energy_and_gradient = |x: &[f64]| -> Result<(f64, Vec<f64>), FerricError> {
        let st = setup_at(plan, s, at(x))?;
        let (e, g) = if plan.kmesh.is_some() {
            k_energy_and_gradient(plan, &st)?
        } else {
            let sys = gamma_system(plan, &st, true)?;
            gamma_energy_and_gradient(plan, &st, &sys)?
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
