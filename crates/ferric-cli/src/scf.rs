//! SCF runs and the reference a correlated run starts from: RHF, UHF, ROHF and
//! Kohn-Sham, with their printout and certificate.

use crate::config::Config;
use crate::dispersion::{
    dispersion_correction, log_scf_dispersion, print_scf_energy, DispersionCorrection,
};
use crate::error::CliError;
use crate::gw::gw_open_shell_reference_label;
use crate::methods::{Functional, OpenShellSolve};
use crate::scf_setup::log_jk_path;
use crate::{cdft, config, methods, polarization, reference_io};
use ferric_core::basis::BasisSet;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::rohf::solve_rohf;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::PreparedSystem;

/// The whole-run precision provenance record: every [`MixedKernel`] call
/// since `try_run()` started `probe`, whoever made it.
///
/// [`MixedKernel`]: ferric_core::gpu::MixedKernel
pub(crate) fn run_precision_json(
    probe: &ferric_core::gpu::provenance::PrecisionProbe,
) -> serde_json::Value {
    probe.finish(&ferric_core::gpu::MixedKernel::ALL).to_json()
}

/// Runs that return before `try_run()`'s terminal `run_end` (open-shell
/// UHF/UKS/ROHF/ROKS energies, `optimize`, `frequencies`, the double
/// hybrids) write the whole-run precision record as a `precision` note.
pub(crate) fn note_run_precision(probe: &ferric_core::gpu::provenance::PrecisionProbe) {
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note("precision", run_precision_json(probe));
    }
}

/// The record of a range-separated hybrid's long-range exchange route
/// (`ScfResult::rsh_lr`): the builder and the exact and cheap build counts.
pub(crate) fn rsh_lr_json(r: &ferric_scf::RshLrRecord) -> serde_json::Value {
    let mut v = rsh_lr_route_json(r);
    v["sr_ace"] = r.sr_ace.into();
    v["sr_exact_builds"] = r.sr_exact_builds.into();
    v["sr_frozen_builds"] = r.sr_frozen_builds.into();
    v
}

/// The long-range half of [`rsh_lr_json`].
fn rsh_lr_route_json(r: &ferric_scf::RshLrRecord) -> serde_json::Value {
    serde_json::json!({
        "exchange": r.exchange.as_str(),
        "anchored": r.anchored,
        "exact_builds": r.exact_builds,
        "cheap_builds": r.cheap_builds,
        "anchors": r.anchors,
        "failed_verifications": r.failed_verifications,
    })
}

/// Print the long-range exchange route of a range-separated hybrid (no-op on
/// the default route).
pub(crate) fn print_rsh_lr(result: &ferric_scf::result::ScfResult) {
    let Some(r) = result.rsh_lr else { return };
    print_lr_route(&r);
    print_sr_ace(&r);
}

/// The long-range line of [`print_rsh_lr`].
fn print_lr_route(r: &ferric_scf::RshLrRecord) {
    let anchor = if r.anchored { " + exact anchor" } else { "" };
    let name = r.exchange.as_str();
    println!(
        "  long-range exchange: {name}{anchor}, {} exact (erf LinK) and {} {name} builds, {} anchor(s)",
        r.exact_builds, r.cheap_builds, r.anchors
    );
}

/// The compressed short-range line of [`print_rsh_lr`] (none without
/// `rsh_sr_ace`).
fn print_sr_ace(r: &ferric_scf::RshLrRecord) {
    if let Some(k) = r.sr_ace {
        println!(
            "  short-range exchange: compressed, refresh every {k} builds, {} exact \
             (erfc LinK) and {} frozen builds",
            r.sr_exact_builds, r.sr_frozen_builds
        );
    }
}

/// Print the two COSX energies of a final-grid pass (no-op without one).
pub(crate) fn print_cosx_final(result: &ferric_scf::result::ScfResult) {
    if let Some(f) = result.cosx_final {
        println!(
            "  COSX final grid: E(SCF grid, {} pts) = {:.10}, E(final grid, {} pts) = {:.10} \
             Hartree (reported; gradients use the SCF grid)",
            f.npts_scf, f.e_scf_grid, f.npts_final, f.e_final
        );
        print_cosx_exact_j(f.delta_j);
    }
}

/// The RIJCOSX exact-J line of a final pass (no-op without the term).
fn print_cosx_exact_j(delta_j: Option<f64>) {
    if let Some(dj) = delta_j {
        println!(
            "  RIJCOSX exact J: {dj:+.3e} Hartree (fitted J replaced by four-centre J on the \
             converged density; included above)"
        );
    }
}

/// The run-log record of a COSX final-grid pass: both energies, both point
/// counts, and which of the two an analytic gradient of this run
/// differentiates (the SCF-grid one; see `ferric_scf::cosx_k::CosxFinalPass`).
pub(crate) fn cosx_final_json(f: &ferric_scf::cosx_k::CosxFinalPass) -> serde_json::Value {
    serde_json::json!({
        "e_scf_grid": f.e_scf_grid,
        "e_final": f.e_final,
        "delta": f.e_final - f.e_scf_grid,
        "delta_k": f.delta_k,
        "delta_j": f.delta_j,
        "npts_scf_grid": f.npts_scf,
        "npts_final_grid": f.npts_final,
        "energy_reported": "e_final",
        "gradient_differentiates": "e_scf_grid",
    })
}

/// `method.kind = "rhf"`. Extracted verbatim from the former `main()`
/// `"rhf" => { ... }` match arm.
/// The functional the SCF of `method` converges: a double hybrid converges
/// its own reference functional whatever `[dft] functional` says (see
/// `run_wb97x_l_v_arm` and `run_mp2_double_hybrid_arm`); every other kind uses
/// `rhf_config.xc`.
pub(crate) fn scf_functional<'a>(method: &str, rhf_config: &'a RhfConfig) -> Option<&'a str> {
    match methods::entry(method).functional {
        Functional::DoubleHybrid { name, .. } => Some(name()),
        _ => rhf_config.xc.as_deref(),
    }
}

/// The `energy_conv` noise-floor advisory for the SCF this run will perform, or
/// `None`. Only a tolerance the user WROTE can be advised on (the 1e-3 default
/// can also fall below a floor once `integral_thresh` is loosened, but it is not
/// the user's choice). The double-hybrid kinds are skipped: their arms force a
/// functional plus RI-JK, which `rhf_config` (built before the arm) does not
/// describe, and functionals are outside the measured scope anyway.
pub(crate) fn energy_conv_advisory(
    cfg: &Config,
    method: &str,
    mol: &Molecule,
    nbf: usize,
    rhf_config: &RhfConfig,
) -> Option<String> {
    if !cfg.scf.energy_conv_set
        || cfg.ks_functional().is_some()
        || methods::entry(method).is_double_hybrid()
    {
        return None;
    }
    let family = if mol.multiplicity != 1 || methods::entry(method).solver.is_some() {
        ferric_scf::noise_floor::SolverFamily::OpenShell
    } else {
        ferric_scf::noise_floor::SolverFamily::ClosedShell
    };
    ferric_scf::noise_floor::energy_conv_warning(mol, nbf, rhf_config, family)
}

pub(crate) fn run_rhf(
    cfg: &Config,
    bs: &BasisSet,
    prep: &PreparedBasis,
    result: &ferric_scf::result::ScfResult,
    cert: &Certificate,
) {
    println!("RHF/{} on {}", bs.name, cfg.molecule.xyz);
    println!("  nbasis     = {}", prep.nbasis());
    println!("  iterations = {}", result.iterations);
    println!("  converged  = {}", result.converged);
    println!("  energy     = {:.10} Hartree", result.energy);
    print_rsh_lr(result);
    print_cosx_final(result);
    print!("{cert}");
}

/// The SCF certificate (`ferric_scf::certificate::scf_certificate`) stamped
/// with this build, plus the `[dft] dispersion` correction when one was added
/// to the energy. Every molecular SCF of the CLI is certified here, so this is
/// also where its dropped functions are reported ([`report_lindep`]).
pub(crate) fn scf_certificate_stamped(
    mol: &Molecule,
    result: &ferric_scf::result::ScfResult,
    config: &RhfConfig,
    dispersion: Option<&DispersionCorrection>,
) -> Certificate {
    report_lindep(result);
    let c = ferric_scf::certificate::scf_certificate(mol, result, config).with_build(
        ferric_core::certificate::BuildStamp::new(
            ferric_build_info::VERSION,
            ferric_build_info::COMMIT,
            ferric_build_info::DIRTY,
        ),
    );
    match dispersion {
        Some(d) => c.with_approximation(
            "dispersion",
            format!("{} with {} parameters", d.model, d.params),
        ),
        None => c,
    }
}

/// Print the functions the SCF dropped from a nearly linearly dependent basis
/// and write them as a `lindep` run-log record; nothing when it kept them all.
pub(crate) fn report_lindep(result: &ferric_scf::result::ScfResult) {
    // An error here is a warning on the certificate (`with_lindep`).
    if let Ok(Some(l)) = result.linear_dependence() {
        println!("{}", l.line());
        if let Some(rl) = ferric_scf::runlog::log() {
            rl.note("lindep", l.to_json());
        }
    }
}

/// Add `"certificate"` to the `run_end` record of an SCF kind (`rhf`,
/// `ksdft`); a post-SCF kind's record is left unchanged.
pub(crate) fn add_scf_certificate(extra: &mut serde_json::Value, method: &str, cert: &Certificate) {
    if methods::entry(method).is_laddered() {
        extra["certificate"] = cert.to_json();
    }
}

/// `[scf] symmetry = true`: closed-shell RHF or RKS blocked by point-group irrep
/// (`ferric_scf::symmetric::solve_rhf_symmetric`). Prints the group, the
/// symmetrization shift and the per-irrep occupations, then writes the
/// terminal `run_end` record with the same fields. The energy is that of the
/// SYMMETRIZED geometry; no vector quantity is produced, because the result
/// lives in the reoriented frame.
pub(crate) fn run_symmetric_rhf(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    rhf_config: &RhfConfig,
    run_probe: &ferric_core::gpu::provenance::PrecisionProbe,
) -> Result<(), CliError> {
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let sym = ferric_scf::symmetric::solve_rhf_symmetric(ctx, mol, prep, op, bounds, rhf_config)?;
    let scf = sym.scf_in_frame();
    let occ = sym.irrep_occupations();
    let occ_text = occ
        .iter()
        .map(|(l, n)| format!("{l}={n}"))
        .collect::<Vec<_>>()
        .join(" ");
    let label = match rhf_config.xc.as_deref() {
        Some(xc) => format!("RKS({xc})"),
        None => "RHF".to_string(),
    };
    println!(
        "{label}/{} on {} (point-group blocked)",
        bs.name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  point group = {}", sym.group());
    println!("  irrep electrons = {occ_text}");
    println!(
        "  symmetrization shift = {:.3e} Bohr (energy is for the symmetrized geometry)",
        sym.max_symmetrization_shift()
    );
    println!("  iterations = {}", scf.iterations);
    println!("  converged  = {}", scf.converged);
    println!("  energy     = {:.10} Hartree", sym.energy());
    if !scf.converged {
        eprintln!("warning: SCF did not fully converge (exit {:?})", scf.exit);
    }
    let cert = ferric_scf::certificate::with_scf_envelope(
        scf_certificate_stamped(mol, scf, rhf_config, None),
        mol,
        scf,
        rhf_config,
        bs,
    )
    .with_approximation(
        "symmetry",
        format!(
            "point group {}, geometry symmetrized by up to {:.3e} Bohr",
            sym.group(),
            sym.max_symmetrization_shift()
        ),
    );
    print!("{cert}");
    if let Some(rl) = ferric_scf::runlog::log() {
        let extra = serde_json::json!({
            "method": cfg.method.kind,
            "task": cfg.method.task,
            "scf_iterations": scf.iterations,
            "energy_is": "total",
            "precision": run_precision_json(run_probe),
            "scf_precision": scf.precision.to_json(),
            "symmetry": {
                "point_group": sym.group(),
                "max_symmetrization_shift_bohr": sym.max_symmetrization_shift(),
                "irrep_nelec": occ
                    .iter()
                    .map(|(l, n)| (l.clone(), serde_json::json!(n)))
                    .collect::<serde_json::Map<_, _>>(),
                "geometry": "symmetrized",
            },
            "certificate": cert.to_json(),
        });
        rl.run_end(
            sym.energy(),
            scf.converged,
            &format!("{:?}", scf.exit),
            extra,
        );
    }
    Ok(())
}

/// `method.kind = "ksdft"`. Extracted verbatim from the former `main()`
/// `"ksdft" => { ... }` match arm.
pub(crate) fn run_ksdft(
    cfg: &Config,
    bs: &BasisSet,
    prep: &PreparedBasis,
    result: &ferric_scf::result::ScfResult,
    dispersion: Option<&DispersionCorrection>,
    cert: &Certificate,
) {
    let functional = cfg.dft.functional.as_deref().unwrap_or_default();
    println!("KS-DFT[{functional}]/{} on {}", bs.name, cfg.molecule.xyz);
    println!("  nbasis     = {}", prep.nbasis());
    println!("  iterations = {}", result.iterations);
    println!("  converged  = {}", result.converged);
    print_scf_energy(result.energy, dispersion);
    print_rsh_lr(result);
    print_cosx_final(result);
    print!("{cert}");
}

/// How the shared reference SCF of `try_run` is converged: one place decides,
/// so the solve and the `[scf] save_reference`/`read_reference` identity
/// cannot disagree about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReferenceRoute {
    /// `rhf`/`ksdft`: the convergence ladder.
    Ladder,
    /// Open-shell `gw`: UHF or ROHF per `[gw] reference`.
    GwOpenShell,
    /// Open-shell `rimp2` with `[mp2] reference = "rohf"`: `solve_rohf`.
    Rohf,
    /// Any other open-shell kind: `solve_uhf`.
    OpenShell,
    /// Closed shell, the DF-guess pre-stage runs ([`decide_df_guess`](crate::scf_setup::decide_df_guess)).
    DfGuess,
    /// Closed shell, `[scf] df_increments`.
    DfIncrements,
    /// Closed shell: plain `solve_rhf`.
    Plain,
}

impl ReferenceRoute {
    /// `df_guess` decides the closed-shell pre-stage ([`decide_df_guess`](crate::scf_setup::decide_df_guess) on
    /// the reference config); it is called only on that route, whose
    /// explicit `df_guess = true` that cannot apply is its error.
    pub(crate) fn of(
        method: &str,
        multiplicity: usize,
        cfg: &Config,
        df_guess: impl FnOnce() -> Result<ferric_scf::ladder::DfGuessPlan, CliError>,
    ) -> Result<Self, CliError> {
        let m = methods::entry(method);
        Ok(if m.is_laddered() {
            Self::Ladder
        } else if multiplicity > 1 {
            match m.open_shell {
                OpenShellSolve::GwReference => Self::GwOpenShell,
                OpenShellSolve::Mp2Reference
                    if cfg.mp2.parse_reference().map_err(CliError::msg)?
                        == config::OpenShellReference::Rohf =>
                {
                    Self::Rohf
                }
                _ => Self::OpenShell,
            }
        } else if df_guess()?.run() {
            Self::DfGuess
        } else if cfg.scf.df_increments {
            Self::DfIncrements
        } else {
            Self::Plain
        })
    }

    /// What decides the reference on this route besides the molecule and
    /// basis.
    pub(crate) fn plan<'a>(
        self,
        cfg: &Config,
        rhf_config: &'a RhfConfig,
        df_guess_aux: Option<&str>,
        df_increments_aux: Option<&str>,
    ) -> Result<reference_io::ReferencePlan<'a>, String> {
        use ferric_scf::result::Spin;
        let aux = |a: Option<&str>| {
            a.unwrap_or(ferric_scf::ladder::DF_GUESS_DEFAULT_AUX)
                .to_string()
        };
        let plan = |spin, config, route: String| reference_io::ReferencePlan {
            spin,
            config,
            route,
            surface: reference_io::Surface::Cli,
        };
        Ok(match self {
            // `Config::validate_reference_io` refuses the SCF kinds first.
            Self::Ladder => {
                return Err(
                    "[scf] save_reference / read_reference / reference_file: the rhf/ksdft \
                            convergence ladder is not checkpointed"
                        .to_string(),
                )
            }
            Self::GwOpenShell => {
                let label = gw_open_shell_reference_label(cfg)?;
                let spin = match cfg.gw.parse_reference()? {
                    config::OpenShellReference::Uhf => Spin::Unrestricted,
                    config::OpenShellReference::Rohf => Spin::RestrictedOpen,
                };
                plan(spin, rhf_config, format!("gw {label}"))
            }
            Self::Rohf => plan(Spin::RestrictedOpen, rhf_config, "solve_rohf".to_string()),
            Self::OpenShell => plan(Spin::Unrestricted, rhf_config, "solve_uhf".to_string()),
            Self::DfGuess => plan(
                Spin::Restricted,
                rhf_config,
                format!("df_guess aux={}", aux(df_guess_aux)),
            ),
            Self::DfIncrements => plan(
                Spin::Restricted,
                rhf_config,
                format!("df_increments aux={}", aux(df_increments_aux)),
            ),
            Self::Plain => plan(Spin::Restricted, rhf_config, "solve_rhf".to_string()),
        })
    }
}

/// `[gpu] backend = "cuest"`: refuse everything the cuEST route does not run,
/// before any integral work. It runs `task = "energy"` for the closed-shell
/// `rhf`/`ksdft` and the open-shell `uhf` dispatch kinds, with cuEST's exact
/// direct J/K, so the J/K selection keys would be silently replaced.
pub(crate) fn check_cuest_route(cfg: &Config, task: &str, kind: &str) -> Result<(), CliError> {
    if !cfg.gpu.cuest_backend() {
        return Ok(());
    }
    let refuse = |why: String| Err(CliError::msg(format!("[gpu] backend = \"cuest\": {why}")));
    if !ferric_scf::cuest_route::cuest_available() {
        return refuse(
            "this ferric was built without cuEST; rebuild with `cargo build --release -p \
             ferric-cli --features cuest` (CUEST_ROOT set; see crates/ferric-cuest/README.md)"
                .into(),
        );
    }
    if task != "energy" {
        return refuse(format!("only task = \"energy\" is wired, got {task:?}"));
    }
    if !methods::entry(kind).is_rhf_or_uhf_solver() {
        return refuse(format!(
            "only method.kind = \"rhf\", \"uhf\" and \"ksdft\" are wired, got {kind:?}"
        ));
    }
    if cfg.cdft.is_some() {
        return refuse("[cdft] is not wired".into());
    }
    let scf = &cfg.scf;
    for (key, set) in [
        ("jk", scf.jk.is_some()),
        ("jk_aux", scf.jk_aux.is_some()),
        ("df_j_aux", scf.df_j_aux.is_some()),
        ("df_k_aux", scf.df_k_aux.is_some()),
        ("k_builder", scf.k_builder.is_some()),
    ] {
        if set {
            return refuse(format!(
                "cuEST builds exact direct J/K, so [scf] {key} would do nothing; remove it"
            ));
        }
    }
    Ok(())
}

/// Print what the cuEST route did and hand back its SCF result.
pub(crate) fn report_cuest_run(
    run: ferric_scf::cuest_route::BackendRun,
) -> ferric_scf::result::ScfResult {
    eprintln!(
        "[ferric] SCF: cuEST on the GPU (S, T, V and exact direct J/K; XC, if any, on the CPU grid)"
    );
    eprintln!("[ferric] cuEST calibration: {}", run.calibration.summary());
    eprintln!("[ferric] {}", run.timings);
    if !run.result.converged {
        eprintln!(
            "warning: cuEST SCF did not converge (exit {:?})",
            run.result.exit
        );
    }
    run.result
}

/// The UHF reference for an open-shell correlated kind: one that
/// `Config::validate_multiplicity` admitted (rimp2, oo-rimp2, pdep-rpa, gw,
/// mp2-v, all task = "energy").
///
/// Every kind gets the UHF that `kind = "uhf"` runs with the same `[scf]`
/// keys (`mom_after_iter` among them), so the reference energy it prints is
/// the `uhf` energy. gw does not come here: its UHF/ROHF is
/// `gw_open_shell_reference`, which `run_gw` reuses.
/// `route` = [`ReferenceRoute::Rohf`] runs `solve_rohf` in its place.
pub(crate) fn solve_open_shell_reference(
    method: &str,
    cfg: &Config,
    sys: &PreparedSystem,
    rhf_config: &RhfConfig,
    route: ReferenceRoute,
) -> Result<ferric_scf::result::ScfResult, CliError> {
    let (ctx, mol, prep, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.bounds());
    let rohf = route == ReferenceRoute::Rohf;
    let label = if rohf { "ROHF" } else { "UHF" };
    // Same config-honesty rule as the ladder path: df_increments is
    // closed-shell only, so say it was not used rather than ignore it
    // silently. (An explicit df_guess = true was refused in `try_run`.)
    if cfg.scf.df_increments {
        eprintln!(
            "warning: [scf] df_increments is closed-shell only; ignored for the open-shell \
             ({label}) reference of method.kind = \"{method}\""
        );
    }
    log_jk_path(rhf_config);
    if rohf {
        solve_rohf(ctx, mol, prep, sys.op(), bounds, rhf_config)
    } else {
        solve_uhf(ctx, mol, prep, bounds, rhf_config)
    }
    .map_err(|e| {
        CliError::msg(format!(
            "{label} reference for method.kind = \"{method}\" failed: {e}"
        ))
    })
}

/// The reference SCF of a post-SCF `method`, or an error naming it when the
/// SCF did not converge ([`ferric_scf::result::ScfResult::into_converged`]).
pub(crate) fn converged_reference(
    result: ferric_scf::result::ScfResult,
    method: &str,
) -> Result<ferric_scf::result::ScfResult, CliError> {
    result.into_converged().map_err(|e| {
        CliError::msg(format!(
            "the SCF reference for method.kind = \"{method}\" did not converge, so no \
             correlated result is computed on it: {e}. Raise [scf] max_iter, or help the SCF \
             with level_shift or diis"
        ))
    })
}

/// The printed name of an open-shell SCF: `hf` ("UHF"/"ROHF") for plain
/// Hartree-Fock, or `ks[functional]` ("UKS[PBE]"/"ROKS[PBE]") when
/// `RhfConfig::xc` promoted it to Kohn-Sham.
pub(crate) fn open_shell_scf_label(hf: &str, ks: &str, rhf_config: &RhfConfig) -> String {
    match rhf_config.xc.as_deref() {
        None => hf.to_string(),
        Some(f) => format!("{ks}[{f}]"),
    }
}

/// The UHF/UKS energy route, or the constrained solve of `[cdft]`.
pub(crate) fn run_uhf_or_cdft(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    rhf_config: &RhfConfig,
) -> Result<(), CliError> {
    if cfg.cdft.is_some() {
        cdft::run(cfg, sys, bs, rhf_config)
    } else {
        run_uhf(cfg, sys, bs, rhf_config)
    }
}

/// `method.task = "energy"` for the UHF/UKS route: `kind = "uhf"` (UKS when
/// `[dft] functional` is set) and `kind = "ksdft"` on an open-shell molecule
/// (see `Config::dispatch_kind`).
fn run_uhf(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    rhf_config: &RhfConfig,
) -> Result<(), CliError> {
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let result = if cfg.gpu.cuest_backend() {
        report_cuest_run(ferric_scf::cuest_route::solve_uhf_cuest(
            ctx, mol, prep, bounds, rhf_config,
        )?)
    } else {
        log_jk_path(rhf_config);
        solve_uhf(ctx, mol, prep, bounds, rhf_config)?
    };
    let s_ov = ferric_integrals::oneelectron::overlap(prep);
    let nelec = mol.nelec() as i64;
    let two_s = mol.multiplicity as i64 - 1;
    let nocc_a = ((nelec + two_s) / 2) as usize;
    let nocc_b = ((nelec - two_s) / 2) as usize;
    let s_true = 0.5 * (nocc_a as f64 - nocc_b as f64);
    let s_ideal = s_true * (s_true + 1.0);
    let c_a = result.mos_a();
    let c_b = result.mos_b();
    let overlap_ab = c_a
        .slice(ndarray::s![.., ..nocc_a])
        .t()
        .dot(&s_ov)
        .dot(&c_b.slice(ndarray::s![.., ..nocc_b]));
    let sum_sq: f64 = overlap_ab.iter().map(|v| v * v).sum();
    let s2 = s_ideal + (nocc_b as f64) - sum_sq;
    println!(
        "{}/{} on {}",
        open_shell_scf_label("UHF", "UKS", rhf_config),
        bs.name,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  mult       = {} (nocc_a={}, nocc_b={})",
        mol.multiplicity, nocc_a, nocc_b
    );
    println!("  iterations = {}", result.iterations);
    println!("  converged  = {}", result.converged);
    let dispersion =
        dispersion_correction(cfg, ctx, mol, bs, op, rhf_config, result.density_total())?;
    print_scf_energy(result.energy, dispersion.as_ref());
    print_rsh_lr(&result);
    print_cosx_final(&result);
    log_scf_dispersion(result.energy, dispersion.as_ref());
    // Open-shell energy runs return before `try_run()`'s `run_end`, so the final
    // pass gets its own record (as the dispersion correction does).
    if let (Some(f), Some(rl)) = (result.cosx_final, ferric_scf::runlog::log()) {
        rl.note("cosx_final_pass", cosx_final_json(&f));
    }
    println!("  <S^2>      = {:.6} (ideal {:.6})", s2, s_ideal);
    polarization::report(polarization::evaluate(mol, prep, rhf_config, &result));
    print_and_note_certificate(&ferric_scf::certificate::with_scf_envelope(
        scf_certificate_stamped(mol, &result, rhf_config, dispersion.as_ref()),
        mol,
        &result,
        rhf_config,
        bs,
    ));
    // task == "optimize" is handled by the top-level dispatch above
    // (optimize_geometry_uhf), which returns before reaching here.
    Ok(())
}

/// Print a post-SCF method's certificate after its results and return its
/// JSON for that method's `result` record (`components.certificate`).
pub(crate) fn print_certificate(cert: &Certificate) -> serde_json::Value {
    print!("{cert}");
    cert.to_json()
}

/// Print an open-shell SCF certificate and write it as a `certificate` run-log
/// note (these runs return before `try_run()`'s `run_end`).
pub(crate) fn print_and_note_certificate(cert: &Certificate) {
    print!("{cert}");
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note("certificate", cert.to_json());
    }
}

/// `method.kind = "rohf"`, `task = "energy"`: ROHF, or ROKS when `[dft]
/// functional` is set.
pub(crate) fn run_rohf(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    rhf_config: &RhfConfig,
) -> Result<(), CliError> {
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    log_jk_path(rhf_config);
    let result = solve_rohf(ctx, mol, prep, op, bounds, rhf_config)?;
    let nelec = mol.nelec() as i64;
    let two_s = mol.multiplicity as i64 - 1;
    let nocc_open = two_s as usize;
    let nocc_double = ((nelec - two_s) / 2) as usize;
    let s_true = 0.5 * two_s as f64;
    let s_ideal = s_true * (s_true + 1.0);
    println!(
        "{}/{} on {}",
        open_shell_scf_label("ROHF", "ROKS", rhf_config),
        bs.name,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  mult       = {} (nocc_double={}, nocc_open={})",
        mol.multiplicity, nocc_double, nocc_open
    );
    println!("  iterations = {}", result.iterations);
    println!("  converged  = {}", result.converged);
    let dispersion =
        dispersion_correction(cfg, ctx, mol, bs, op, rhf_config, result.density_total())?;
    print_scf_energy(result.energy, dispersion.as_ref());
    log_scf_dispersion(result.energy, dispersion.as_ref());
    println!("  <S^2>      = {:.6} (exact by construction)", s_ideal);
    print_and_note_certificate(&ferric_scf::certificate::with_scf_envelope(
        scf_certificate_stamped(mol, &result, rhf_config, dispersion.as_ref()),
        mol,
        &result,
        rhf_config,
        bs,
    ));
    // task == "optimize" is handled by the top-level dispatch above
    // (optimize_geometry_rohf), which returns before reaching here.
    Ok(())
}
