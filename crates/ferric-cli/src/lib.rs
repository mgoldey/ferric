//! The `ferric` command-line driver as a library.
//!
//! [`try_run`] parses the command line, loads the TOML input, sets up
//! integral precision and the memory budget, and dispatches on
//! `[method] kind` to the matching solver crate, printing results and the
//! JSON Lines run log; it returns its errors as [`CliError`]. [`run`] adds
//! process init (threading) and turns an error into stderr text and an exit
//! status. The `ferric` and `ferric-cli` binaries call [`main`];
//! `ferric-python`'s console-script entry point calls [`try_run`] with
//! Python's `sys.argv`.

mod acd_aux;
#[doc(hidden)]
pub use acd_aux::GENERATED_AUX_KEYS;
mod cas;
mod cdft;
mod config;
pub mod error;
mod f12;
pub mod geom_resume;
mod gpu_flag;
mod info_text;
mod key_table;
mod md;
mod methods;
mod mpi_launch;
pub use mpi_launch::run_launched;
mod opmp3;
mod periodic;
mod polarization;
pub mod reference_io;
mod rt;
mod thermo_ir;

use crate::error::CliError;
use crate::methods::{
    Energy, Frequencies, Functional, GeometryRun, GradientSurface, OpenShellSolve, PostScf, PreScf,
    SurfaceOf,
};
/// The `[local]` model types, re-exported for the Python bindings, which
/// apply the SAME rules to their `local=`/`eps=` kwargs.
pub use config::{
    check_scratch_dir, parse_storage_policy, CgEnergyTargetSpec, GateCalSpec, LocalCfg,
    LocalDirectKnobs, LocalModel, LocalScheme, Mp2Cfg,
};
use config::{load_config, Config};
use ferric_cc::ccd::ccd_on;
use ferric_cc::ccsd_closed_shell::ccsd_closed_shell_on;
use ferric_cc::ccsd_t_closed_shell::ccsd_t_closed_shell_on;
use ferric_cc::double_hybrid::{run_wb97x_l_v_on, DoubleHybridConfig};
use ferric_cc::linlccd::{linlccd_on, LinLccdIntegrals};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::capability::GRADIENT_KINDS;
/// Every `method.kind` the CLI dispatches. The Python bindings read this
/// list; the method table (`methods`) fails to compile when it differs.
pub use ferric_core::capability::SUPPORTED_METHOD_KINDS;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::att_vv10::{
    att_mp2_vv10_on, u_att_mp2_vv10_on, AttVv10Attenuator, AttVv10SpinComponents,
};
use ferric_mp2::attenuated::{attenuated_ri_mp2_on, AttenuatedMp2Config};
use ferric_mp2::double_hybrid::{mp2_double_hybrid_on, u_mp2_double_hybrid_on, DoubleHybridKind};
use ferric_mp2::laplace::{
    laplace_ri_mp2_on, laplace_sos_mp2_on, SosFormulation, SosMp2Config, DEFAULT_SOS_C_OS,
};
use ferric_mp2::mp3::mp3_energy_on;
use ferric_mp2::oo_rimp2::{oo_ri_mp2_on, OoRiMp2Config};
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::scs::{scs_mp2_2terfc_on, scs_mp2_on, ScsMp2Config, ScsMp2TerfcConfig};
use ferric_rpa::rpa_route::RpaRoute;
use ferric_rpa::PdepRpaConfig;
use ferric_scf::optimize::{
    optimize_geometry_rohf_with_scf_correction, optimize_geometry_uhf_with_scf_correction,
    optimize_geometry_with_scf_correction, OptimizeConfig,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::{EcpMolecule, PrepareOptions, PreparedAux, PreparedSystem};

/// The `--help` text (also printed, with exit status 2, for a bad command
/// line), without its final newline: the synopsis, a one-line description and
/// one entry per flag.
fn usage_text() -> String {
    [
        USAGE_SYNOPSIS,
        "       ferric --version|-V",
        "",
        "Run a ferric quantum-chemistry calculation from a TOML input file.",
        "See examples/*.toml for sample inputs and site/src/using/quickstart.md for a walkthrough.",
        "",
        "  --verbose, -v   Print one line per SCF iteration to stdout (energy, dE,",
        "                  density/DIIS error) as the job runs. Same effect as setting",
        "                  `verbose = true` in the [scf] TOML section.",
        "  --json <path>   Write the machine-readable JSON Lines run log here.",
        "                  Overrides `[output] json`. A run log is written BY",
        "                  DEFAULT to <input-stem>.ferric.jsonl beside the input.",
        "  --no-json       Do not write a run log. Same as `[output] json = false`.",
        gpu_flag::HELP,
        "  --version, -V   Print which build this is (version, git commit, dirty",
        "                  flag, build profile, libint version and limits) and exit.",
    ]
    .join("\n")
}

/// The first line of [`usage_text`], printed alone when no input file is
/// given.
const USAGE_SYNOPSIS: &str =
    "usage: ferric [--verbose|-v] [--json <path>|--no-json] [--gpu <preset>] <input.toml>";

/// The `ferric --version` text: one `key: value` line per field, the same
/// fields `ferric.build_info()` returns in Python. Every value is fixed at
/// compile time (see the `ferric-build-info` crate).
pub fn version_text() -> String {
    format!(
        "ferric {}\ncommit: {}\ndirty: {}\nprofile: {}\nlibint: {}\n",
        ferric_build_info::VERSION,
        ferric_build_info::COMMIT,
        ferric_build_info::dirty_str(),
        ferric_build_info::PROFILE,
        libint_summary(),
    )
}

/// The `libint:` value of `ferric --version`: the libint2 version followed by
/// the build's max angular momentum per integral class (one entry per
/// derivative order) and its G12 limit, e.g.
/// `2.13.1 (eri 7,6,3; eri3 7,7,4; eri2 7,7,4; onebody 7,6,3; g12 4)`, and
/// `spherical auxiliary only: eri3,eri2` when the build takes no Cartesian
/// auxiliary shells there.
/// Two wheels with the same version and commit can differ only here.
pub fn libint_summary() -> String {
    let max_am = ferric_integrals::libint_max_am();
    let mut parts: Vec<String> = ferric_integrals::LIBINT_AM_CLASSES
        .iter()
        .map(|class| {
            let ams: Vec<String> = max_am[class].iter().map(i32::to_string).collect();
            let ams = if ams.is_empty() {
                "none".to_string()
            } else {
                ams.join(",")
            };
            format!("{class} {ams}")
        })
        .collect();
    let g12 = ferric_integrals::libint_g12_max_am().map_or("none".to_string(), |l| l.to_string());
    parts.push(format!("g12 {g12}"));
    let spherical: Vec<&str> = ["eri3", "eri2"]
        .into_iter()
        .filter(|class| ferric_integrals::libint_spherical_aux_only()[class])
        .collect();
    if !spherical.is_empty() {
        parts.push(format!("spherical auxiliary only: {}", spherical.join(",")));
    }
    format!(
        "{} ({})",
        ferric_integrals::libint_version(),
        parts.join("; ")
    )
}

/// The warning printed before a run of `kind`, for one graded Smoke or Spike
/// (NOT Proven / Proven (narrow)).
///
/// The grades come from one table,
/// [`ferric_core::certificate::METHOD_KIND_GRADES`] (a copy of the Grade
/// column of the `method.kind` matrix on `site/src/reference/validation.md`,
/// checked against it by a ferric-core test). The method table holds only the
/// warning TEXT: `tests/grades_match_cli_warnings.rs` fails unless the kinds
/// that have one are exactly the Smoke / Spike kinds of that table.
pub fn epistemic_warning(kind: &str) -> Option<&'static str> {
    methods::entry(kind).warning
}

/// Whether the shared energy path writes a `result` record for `kind`
/// (`tests/result_logged_matches_call_sites.rs` compares it with the calls).
pub fn logs_result(kind: &str) -> bool {
    methods::entry(kind).logs_result
}

/// The error text for an unrecognised `method.kind`, listing every row of
/// the method table quoted, so it cannot fall out of step with what
/// is accepted.
pub fn unsupported_method_message(method: &str) -> String {
    format!(
        "unsupported method.kind = \"{method}\"; expected one of {}",
        methods::quoted(|_| true)
    )
}

/// Every `method.task` the CLI dispatches, in the order the unknown-task
/// error lists them. SINGLE SOURCE for the accept check in [`try_run`], the
/// error text ([`unsupported_task_message`]) and the README-row test in
/// `config_doc_tests.rs`.
pub const SUPPORTED_TASKS: &[&str] = &["energy", "optimize", "frequencies", "md"];

/// The task class the run log and the checkpoint record for a `method.task`:
/// `optimize`, `frequencies` and `md` are
/// [`RiJTask::Geometry`](ferric_scf::df_j::RiJTask), everything else `Energy`.
/// It changes no setting.
pub fn ri_j_task_for(task: &str) -> ferric_scf::df_j::RiJTask {
    match task {
        "optimize" | "frequencies" | "md" => ferric_scf::df_j::RiJTask::Geometry,
        _ => ferric_scf::df_j::RiJTask::Energy,
    }
}

/// The error text for an unrecognised `method.task`, listing every entry of
/// [`SUPPORTED_TASKS`] (`expected energy, optimize, frequencies, or md`).
pub fn unsupported_task_message(task: &str) -> String {
    let (last, rest) = SUPPORTED_TASKS
        .split_last()
        .expect("SUPPORTED_TASKS is non-empty");
    format!(
        "unsupported method.task = \"{task}\"; expected {}, or {last}",
        rest.join(", ")
    )
}

/// Print a one-line epistemic-status warning to stderr if `method` is a
/// Smoke/Stub-grade `method.kind` in the method table (`methods.rs`). No-op (and no
/// output) for Proven / Proven (narrow) methods.
fn warn_if_epistemically_unproven(method: &str) {
    if let Some(text) = epistemic_warning(method) {
        eprintln!("[warning] {text}");
    }
}

/// Warn (stderr and the run log's `warning` note) about the keys the input
/// writes at their default that the run does not read.
fn warn_unused_default_keys(cfg: &Config) {
    let Some(text) = key_table::unused_defaults_warning(cfg) else {
        return;
    };
    if ParallelContext::default().is_root() {
        eprintln!("warning: {text}");
    }
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note(
            "warning",
            serde_json::json!({ "kind": "unused_default_keys", "text": text }),
        );
    }
}

/// Warn (stderr and the run log's `warning` note) about an explicit
/// `[scf] density_conv` that loosens a correlated gradient's reference.
fn warn_loose_gradient_density_conv(cfg: &Config) {
    let Some(text) = cfg.loose_gradient_density_conv_warning() else {
        return;
    };
    eprintln!("warning: {text}");
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note(
            "warning",
            serde_json::json!({ "kind": "loose_gradient_density_conv", "text": text }),
        );
    }
}

/// The warning for `[scf] df_guess = false` or `[scf] df_guess_aux` on a
/// geometry task whose per-geometry SCFs the key does not reach, `None` when
/// there is nothing to say.
///
/// The geometry drivers (`ferric_scf::warm_start::solve_rhf_warm`: the
/// optimizers, a finite-difference Hessian's displaced SCFs, AIMD) run the
/// density-fitted pre-stage at every closed-shell geometry that
/// `ladder::df_guess_blocker` admits, always on its default aux. The CLI can
/// switch it off only where it builds the warm-start carrier itself (the
/// correlated kinds' finite-difference frequencies,
/// `run_frequencies_correlated`); the library offers no off switch on the
/// other drivers and no aux on any. Nothing to say on an open shell or a
/// fitted J/K route, where the pre-stage never runs.
fn geometry_df_guess_warning(
    cfg: &Config,
    (method, task): (&str, &str),
    mol: &Molecule,
    rhf_config: &RhfConfig,
) -> Option<String> {
    if !matches!(task, "optimize" | "frequencies" | "md") {
        return None;
    }
    let off_carried = task == "frequencies"
        && matches!(
            methods::entry(method).frequencies,
            Some(Frequencies::Gradient(_))
        );
    let key = if cfg.scf.df_guess == Some(false) && !off_carried {
        "[scf] df_guess = false"
    } else if cfg.scf.df_guess_aux.is_some() {
        "[scf] df_guess_aux"
    } else {
        return None;
    };
    if mol.multiplicity > 1
        || methods::entry(method).solver.is_some()
        || ferric_scf::ladder::df_guess_blocker(rhf_config, mol, None).is_some()
    {
        return None;
    }
    Some(format!(
        "{key} does not reach the per-geometry SCFs of method.kind = \"{method}\" with task = \
         \"{task}\": the geometry driver runs the density-fitted pre-stage on {} at every \
         closed-shell geometry and has no switch for it yet. The converged SCF is the exact one \
         at unchanged thresholds; only the iteration count differs",
        ferric_scf::ladder::DF_GUESS_DEFAULT_AUX
    ))
}

/// The warning for an explicit `[scf] gc_rotation` or `[scf] gc_kernel`
/// (`keys`: those set; `None` when empty) on a run whose reference
/// SCF has no four-centre direct build for it to rotate: J fitted (RI-J),
/// and exchange fitted, COSX or not consumed (RI-JK, RIJCOSX, a pure
/// functional on RI-J; LinK runs only next to four-centre J). `None` when
/// the key is unset, when either half is a four-centre direct build (e.g.
/// `DirectJ` next to RI-K), when the route cannot be resolved (the SCF
/// reports that), and for `gw` on a hybrid or range-separated reference
/// (`[rpa] xc`), whose exact-exchange diagonal is built four-centre under
/// the run's `gc_rotation` (`vxc_mo::JkRoute`). The text is scoped to the
/// reference SCF: a later step that builds its own four-centre J/K still
/// follows the key. The advice is the opt-out `kind` / `task` accepts:
/// `[scf] jk = "exact"` where `jk` is read (`config::scf_jk_governs`),
/// else `df_j_aux = ""` / `df_k_aux = ""` (and no COSX `k_builder`).
/// On RIJCOSX with the md3c1e backend `gc_rotation` is dropped from `keys`:
/// the COSX kernel runs on the rotated shells (`gc_kernel` still warns).
fn gc_rotation_route_warning(
    keys: &[&str],
    rhf_config: &RhfConfig,
    (kind, task): (&str, &str),
) -> Option<String> {
    if keys.is_empty() {
        return None;
    }
    let exchange = ferric_scf::JkExchange::from_config(rhf_config);
    if kind == "gw" && exchange.functional && exchange.k_consumed() {
        return None;
    }
    let route = ferric_scf::resolve_jk_route(rhf_config, exchange).ok()?;
    let direct_j = route.j_aux.is_none();
    let direct_k = route.k_consumed
        && route.omega <= 0.0
        && route.k_aux.is_none()
        && !route.cosx_k
        && route.pluggable_k(rhf_config.k_builder).is_none();
    if direct_j || direct_k {
        return None;
    }
    // The md3c1e COSX kernel runs on the rotated shells: `gc_rotation`
    // reaches RIJCOSX (`cosx_k`, "Contraction rotation"); `gc_kernel` does not.
    let rotates_cosx =
        route.cosx_k && rhf_config.cosx.backend == ferric_scf::cosx_k::CosxBackend::Md3c1e;
    let keys: Vec<&str> = keys
        .iter()
        .copied()
        .filter(|k| !(rotates_cosx && *k == "gc_rotation"))
        .collect();
    if keys.is_empty() {
        return None;
    }
    let advice = if config::scf_jk_governs(kind, task) {
        "set [scf] jk = \"exact\"".to_string()
    } else {
        let cosx = if route.cosx_k {
            " and drop k_builder = \"cosx\""
        } else {
            ""
        };
        format!("set [scf] df_j_aux = \"\" and df_k_aux = \"\"{cosx}")
    };
    let list = keys
        .iter()
        .map(|k| format!("[scf] {k}"))
        .collect::<Vec<_>>()
        .join(" and ");
    Some(format!(
        "{list} {} not affect this run's reference SCF: it builds no four-centre J or K (J is \
         density-fitted and exchange is density-fitted, COSX or not used), and {}. If a \
         four-centre reference was intended, {advice}",
        if keys.len() == 1 { "does" } else { "do" },
        if rotates_cosx {
            "the shared-primitive kernel acts only on direct four-centre builds (the contraction \
             rotation also reaches the COSX kernel)"
        } else {
            "the contraction rotation acts only on direct four-centre builds and the md3c1e COSX \
             kernel, its shared-primitive kernel only on direct four-centre builds"
        }
    ))
}

/// Print [`gc_rotation_route_warning`] and write it to the run log as a
/// `warning` note.
fn warn_gc_rotation_without_four_centre(cfg: &Config, rhf_config: &RhfConfig) {
    let keys: Vec<&str> = [
        ("gc_rotation", cfg.scf.gc_rotation.is_some()),
        ("gc_kernel", cfg.scf.gc_kernel.is_some()),
    ]
    .into_iter()
    .filter_map(|(k, set)| set.then_some(k))
    .collect();
    let Some(text) =
        gc_rotation_route_warning(&keys, rhf_config, (&cfg.method.kind, &cfg.method.task))
    else {
        return;
    };
    eprintln!("warning: {text}");
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note(
            "warning",
            serde_json::json!({
                "kind": "gc_rotation_without_four_centre",
                "keys": keys,
                "text": text,
            }),
        );
    }
}

/// Real entry point for the standalone `ferric`/`ferric-cli` binaries. Reads
/// the live process argv, which for a native binary is exactly
/// `[program_name, ...user_args]` -- `run()` below expects that same shape,
/// so this is a one-line adapter, not where the actual logic lives.
pub fn main() {
    run(std::env::args().collect())
}

/// Install the GPU backend from `[gpu]`, or return the error when an explicit
/// `on` cannot be honoured. Extracted from `try_run` to keep its
/// cyclomatic complexity at the baseline.
fn install_gpu(
    cfg: &Config,
    cli_preset: Option<ferric_core::gpu::GpuPreset>,
) -> Result<(), CliError> {
    let explicit = ferric_core::gpu::GpuSettingsExplicit {
        cli_preset,
        ..cfg.gpu_explicit()
    };
    if let Err(e) = ferric_core::gpu::install(explicit) {
        return Err(CliError::msg(e));
    }
    Ok(())
}

/// Install the process-wide integral settings from `[scf]`. One CLI run is one
/// job, so these are globals; validated here so a bad value fails before any
/// work.
///
/// * `eri_precision`: libint primitive-screening precision for every
///   four-centre energy engine.
/// * `jk_storage`: where the raw RI-J/K three-index tensor lives.
fn install_integral_settings(scf: &config::ScfCfg) -> Result<(), String> {
    ferric_integrals::engine_pool::set_eri_precision(scf.eri_precision)
        .map_err(|e| format!("[scf] {e}"))?;
    ferric_integrals::three_index_source::set_jk_storage(scf.jk_storage_policy()?);
    // Refuse a malformed FERRIC_JK_STORAGE here, as a malformed TOML value is,
    // instead of warning and running as `auto` at the first RI-J build.
    ferric_integrals::three_index_source::validate_jk_storage()?;
    Ok(())
}

/// `[scf] jk` / `jk_aux` (MP2-family kinds): the shared `ferric_scf::scf_jk`
/// rule writes `df_j_aux` / `df_k_aux` /
/// `k_builder` (a run the rule does not govern is untouched). Already
/// validated at load, so an error here is not expected.
fn apply_scf_jk(cfg: &Config, task: &str, rhf_config: &mut RhfConfig) -> Result<(), CliError> {
    let choice = cfg.scf_jk_choice(task).map_err(CliError::msg)?;
    let Some(jk) = choice else {
        if let Some(line) = fitted_default_line(cfg, task, rhf_config) {
            println!("{line}");
        }
        return Ok(());
    };
    if let Some(w) = jk.aux_warning(ferric_scf::scf_jk::ScfJkKeys::CLI) {
        eprintln!("warning: {w}");
    }
    println!("{}", scf_jk_route_line(cfg, &jk, rhf_config.k_builder));
    jk.apply(rhf_config);
    Ok(())
}

/// The run-log line of a Kohn-Sham geometry task whose omitted `df_j_aux`
/// took the fitted default, which an energy does not.
fn fitted_default_line(cfg: &Config, task: &str, rhf_config: &RhfConfig) -> Option<String> {
    if cfg.scf.df_j_aux.is_some() {
        return None;
    }
    cfg.omitted_scf_jk(task)
        .fitted_line("[scf] df_j_aux", rhf_config)
}

/// The run-log line naming the reference SCF's J/K route: what `[scf] jk`
/// resolved to and, when the key was omitted, the rule that chose it
/// (`k_builder` is the reference config's, named on the four-centre path).
fn scf_jk_route_line(
    cfg: &Config,
    jk: &ferric_scf::scf_jk::ScfJk,
    k_builder: Option<ferric_scf::options::KBuilderKind>,
) -> String {
    let source = match &cfg.scf.jk {
        Some(_) => "[scf] jk".to_string(),
        None => format!(
            "[scf] jk omitted: {}",
            cfg.omitted_scf_jk(&cfg.method.task).why
        ),
    };
    format!("Reference SCF J/K: {} ({source})", jk.label(k_builder))
}

/// Whether the closed-shell SCF `config` runs the DF-guess pre-stage, by
/// `DfGuessPlan::decide`'s rule (the Python run_rhf / run_dft's): unset
/// follows the default where the SCF has a four-centre build to save and no
/// starting point of its own; an explicit `df_guess = true` that cannot apply
/// is an error naming why. `df_increments` turns the DEFAULTED pre-stage off
/// (`ScfCfg::df_guess_request`).
fn decide_df_guess(
    cfg: &Config,
    config: &RhfConfig,
    mol: &Molecule,
    df_guess_aux: Option<&str>,
) -> Result<ferric_scf::ladder::DfGuessPlan, CliError> {
    decide_df_guess_with(cfg, config, mol, df_guess_aux, None)
}

/// [`decide_df_guess`] with a condition only the dispatch knows (the run goes
/// to an open-shell solver whatever the multiplicity).
fn decide_df_guess_with(
    cfg: &Config,
    config: &RhfConfig,
    mol: &Molecule,
    df_guess_aux: Option<&str>,
    caller_blocker: Option<&str>,
) -> Result<ferric_scf::ladder::DfGuessPlan, CliError> {
    ferric_scf::ladder::DfGuessPlan::decide(
        cfg.scf.df_guess_request(),
        config,
        mol,
        df_guess_aux,
        caller_blocker,
    )
    .map_err(|e| CliError::msg(format!("[scf] {e}")))
}

/// One stderr line saying what the DF-guess stage actually did.
fn print_df_guess_outcome<T>(
    dfg: &ferric_scf::ladder::DfGuessed<T>,
    aux: Option<&str>,
    jk_mode: impl std::fmt::Display,
) {
    let aux = aux.unwrap_or(ferric_scf::ladder::DF_GUESS_DEFAULT_AUX);
    let converged = if dfg.df_converged {
        "converged"
    } else {
        "did not fully converge"
    };
    if dfg.fallback.is_some() {
        eprintln!(
            "[ferric] SCF: DF-guess pre-stage abandoned (out of memory), {jk_mode} J/K stage from \
             its own guess"
        );
    } else if let Some(why) = &dfg.skip_reason {
        eprintln!("[ferric] SCF: DF-guess pre-stage skipped ({aux}): {why}");
    } else {
        eprintln!(
            "[ferric] SCF: DF-guess pre-stage via {aux} ({} iters, {converged}), {jk_mode} J/K \
             stage from that density",
            dfg.df_iterations
        );
    }
}

/// `[dft] dispersion` needs a Kohn-Sham SCF (see the comment at the call
/// site in `try_run`); an error otherwise.
fn refuse_dispersion_without_ks(cfg: &Config, method: &str) -> Result<(), CliError> {
    if matches!(
        methods::entry(method).functional,
        Functional::DoubleHybrid {
            mp2_based: true,
            ..
        }
    ) {
        // The double hybrids add D3(BJ) themselves (`run_mp2_double_hybrid_arm`).
        if let Err(e) = cfg.double_hybrid_d3bj() {
            return Err(CliError::msg(e));
        }
        return Ok(());
    }
    if cfg.dft.dispersion.is_some() && cfg.ks_functional().is_none() {
        return Err(CliError::msg(format!(
            "[dft] dispersion is only supported on a Kohn-Sham SCF (method.kind = \
             \"ksdft\", or rhf/uhf/rohf with [dft] functional); got kind = \"{method}\" \
             without one. Dispersion is evaluated on the KS-DFT path only, so this run would \
             silently report an UNCORRECTED energy. Its parameters (D3(BJ) damping, MBD@rsSCS \
             beta) are fitted per functional, so there is no default fit to apply here -- \
             remove the dispersion key, or use kind = \"ksdft\"."
        )));
    }
    Ok(())
}

/// `[dft] grid_prune`, strictly parsed; `"sgx"` (the COSX grid's scheme)
/// and unknown values are errors.
fn resolve_grid_prune(cfg: &Config) -> Result<Option<ferric_dft::prune::PruneScheme>, CliError> {
    let grid_prune = match cfg.dft.grid_prune.as_deref() {
        None => None,
        Some(s) => match ferric_dft::prune::PruneScheme::parse_config_str(s) {
            Ok(p) => p,
            Err(e) => {
                return Err(CliError::msg(format!("[dft] grid_prune: {e}")));
            }
        },
    };
    if grid_prune == Some(ferric_dft::prune::PruneScheme::Sgx) {
        return Err(CliError::msg("[dft] grid_prune = \"sgx\" is the COSX exchange grid's scheme \
             ([scf] cosx_grid); the XC grid takes \"none\", \"nwchem\", \"nwchem-radial\" or \"defgrid1/2/3\".".to_string()));
    }
    Ok(grid_prune)
}

/// What [`try_scf_config`] needs from outside the `[scf]` section: the
/// task-dependent policy inputs and the other sections `try_run` has already
/// resolved. Passed in, never read from globals, so the lowering is a function
/// of its arguments.
struct ScfConfigInputs<'a> {
    /// The input file, named in a refused `[scf] k_builder` as load-time
    /// errors name it.
    input_path: &'a str,
    /// `method.task`: the recorded task class ([`ri_j_task_for`]).
    task: &'a str,
    /// The `[gpu]` side of the COSX fp64 router: `precision = "mixed"` with
    /// `cosx-kern` allowed (`GpuSettings::mixed_allows(MixedKernel::CosxKern)`).
    cosx_router_allowed: bool,
    /// `[dft] grid_prune`, already parsed.
    grid_prune: Option<ferric_dft::prune::PruneScheme>,
    /// The resolved `[memory]` budget (`None` = auto-detect).
    budget_bytes: Option<usize>,
    /// `[scf] screening`, parsed once in `try_run` (it also selects the bounds).
    screening: ferric_scf::screening::ScreeningKind,
    /// The QM/MM system when `[qmmm]` is set.
    qmmm_system: Option<&'a ferric_scf::qmmm::QmmmSystem>,
}

/// The run's base `RhfConfig`: the `[scf]` section lowered through
/// `ferric_scf::options` (`ScfOptions::into_rhf_config`), plus the fields
/// other sections own (`[dft]` grid and functional, `[cosmo]`, `[qmmm]`
/// polarizable sites).
///
/// The CLI policy is in which options fields are set: every `[scf]` key the
/// CLI always resolves (convergence, DIIS, guess, MOM, ...) is set, so the
/// TOML defaults stand; omitted `df_j_aux` / `df_k_aux` follow
/// `ferric_scf::scf_jk::defaults`; `check_stability` and
/// `stability_descent` become one [`ferric_scf::options::Stability`].
///
/// The fallible resolutions run in the order the former struct literal
/// evaluated them, so a config with several bad keys reports the same first
/// error. Most were already validated by `load_config`; an error here still
/// fails the run rather than dropping the key.
fn try_scf_config(cfg: &Config, inputs: ScfConfigInputs<'_>) -> Result<RhfConfig, CliError> {
    use ferric_scf::options::{Guess, ScfOptions, TrahTrigger};
    use ferric_scf::scf_jk::defaults::{omitted_jk, ReferenceClass};
    let ScfConfigInputs {
        input_path,
        task,
        cosx_router_allowed,
        grid_prune,
        budget_bytes,
        screening,
        qmmm_system,
    } = inputs;
    let s = &cfg.scf;
    let xc = cfg.scf_functional();
    let guess_basis = s.guess_basis_config().map_err(CliError::msg)?;
    let diis_flavor = s.diis_flavor().map_err(CliError::msg)?;
    let cosx = s.cosx_config(cosx_router_allowed).map_err(CliError::msg)?;
    // Validated in `load_config`; `None` = the f64 default.
    let ri_j_precision = s.ri_j_precision_resolved().map_err(CliError::msg)?;
    // Validated in `load_config`; `None` = the library default.
    let ri_k_precision = s.ri_k_precision_resolved().map_err(CliError::msg)?;
    // `None` is the functional's default grid
    // (`AtomicGridConfig::for_functional`), which every KS path resolves
    // `None` to. A `[dft]` grid key materialises an explicit config,
    // and it touches the MAIN grid only: `nlc_grid` stays `None` so the
    // VV10/NLC grid keeps its flat 50x50 default, where pruning has no valid
    // table. `[dft] grid_radial`/`grid_angular` size the same main grid (unset
    // sizes keep that default's).
    let dft_grid = cfg.main_dft_grid(grid_prune).map_err(CliError::msg)?;
    // `"initial"` holds the configured guess's occupied block (the CLI has no
    // dm0 input).
    let mom_reference = s.mom_reference_resolved().map_err(CliError::msg)?;
    // Already validated (same rule, same message) by
    // `ScfCfg::validate_accelerators`.
    let trah_trigger = s
        .trah_trigger
        .map(TrahTrigger::new)
        .transpose()
        .map_err(|e| format!("[scf] {e}"))
        .map_err(CliError::msg)?;
    let guess = if s.use_density_guess().map_err(CliError::msg)? {
        Guess::Sad
    } else {
        Guess::Core
    };
    // A `[qmmm]` MM region and an explicit `[external_potential]` are two
    // sources for the same field. Combining them silently would double a
    // contribution nobody asked for, so the QM/MM one wins and the clash is
    // refused in `resolve_geometry`.
    let external_potential = match qmmm_system {
        Some(sys) => sys.to_external_potential(),
        None => cfg.external_potential.to_external_potential(),
    };
    // `[pcm]`: IEF-PCM. Values were validated at load time and the kind/task
    // scope by `Config::validate_cli_wired_keys`.
    let pcm = cfg
        .pcm
        .as_ref()
        .map(config::PcmCfg::to_pcm_config)
        .transpose()
        .map_err(CliError::msg)?;
    // Thole polarizable embedding: `[qmmm] polarizabilities_angstrom3` /
    // `thole_a`; `None` (the plain embedding, bit for bit) without them.
    let polarizable = match cfg.qmmm.as_ref().zip(qmmm_system) {
        Some((q, sys)) => q.polarizable_embedding(sys).map_err(CliError::msg)?,
        None => None,
    };
    let eri = s
        .eri
        .as_deref()
        .map(ferric_scf::incore_jk::EriMode::parse_config_str)
        .transpose()
        .map_err(|e| format!("[scf] eri: {e}"))
        .map_err(CliError::msg)?
        .unwrap_or(ferric_scf::incore_jk::EriMode::Auto);
    // Parsed at load time and its kind/task scope checked by
    // `Config::validate_cli_wired_keys`.
    let relativistic = s.relativistic_resolved().map_err(CliError::msg)?;

    // A written key goes through the shared spelling parser
    // ("exact"/"none"/"off"/... mean no density fitting, as in the Python
    // bindings).
    let (df_j_aux, df_k_aux) = s
        .df_aux_resolved()
        .map_err(|e| format!("{input_path}: [scf] {e}"))
        .map_err(CliError::msg)?;
    // `[scf] k_builder` (`ScfCfg::k_builder_kind`), the last fallible step
    // here: an unknown spelling was the solver's refusal, after everything
    // else. Named with the file, in the form of the load-time errors.
    let k_builder = s
        .k_builder_kind()
        .map_err(|e| format!("{input_path}: {e}"))
        .map_err(CliError::msg)?;
    // An omitted J or K is the shared rule's: exact for an energy, fitted for
    // a Kohn-Sham geometry task. (An MP2-family gradient task's fitted default
    // is `[scf] jk`'s, `apply_scf_jk`.)
    let omitted_jk = omitted_jk(
        ReferenceClass::of_functional(xc.as_deref()),
        ri_j_task_for(task),
        "",
        None,
    );
    let mut options = ScfOptions {
        max_iter: Some(s.max_iter),
        energy_conv: Some(s.energy_conv),
        density_conv: cfg.written_density_conv(),
        density_conv_fallback: None,
        density_max_conv: s.density_max_conv,
        diis_size: Some(s.diis_size),
        diis_flavor: Some(diis_flavor),
        integral_thresh: cfg.written_integral_thresh(),
        k_builder,
        cosx: Some(cosx),
        df_j_aux,
        df_k_aux,
        ri_j_precision,
        ri_k_precision,
        // A written `level_shift`, 0 included, turns off the automatic
        // meta-GGA shift (the lowering's rule).
        level_shift: s.level_shift,
        mom_after_iter: Some(s.mom_after_iter),
        mom_reference: Some(mom_reference),
        smearing_sigma: s.smearing_sigma,
        soscf: Some(s.soscf),
        guess: Some(guess),
        guess_basis,
        init_guess_density: None,
        external_potential,
        pcm,
        // `None` = "unset" -> the SCF resolver auto-detects (0.8 x RAM).
        // An explicit [memory] budget is passed through and honored.
        three_index_budget_bytes: budget_bytes,
        // `[scf] check_stability` / `stability_descent` (the descent acts
        // on the verdict, so it implies the check).
        stability: Some(s.stability()),
        symmetry: Some(s.symmetry),
        irrep_nelec: s.irrep_nelec.as_ref().map(|m| {
            m.iter()
                .map(|(label, n)| (label.clone(), *n))
                .collect::<Vec<_>>()
        }),
        eri: Some(eri),
        relativistic,
        // SCF accelerators, both opt-in and OFF unless `[scf]` asks.
        //
        // AURORA is measured to win on closed-shell RHF (-24.2% J/K
        // builds, growing with size) but is NOT defaulted on: its evidence
        // is closed-shell RHF only, pure functionals are known-weak, open
        // shell is unimplemented, and the paper's D_k^xc term -- the
        // reason pure functionals fail -- is named but never defined.
        //
        // TRAH wins ITERATIONS everywhere measured but loses WALL TIME
        // everywhere (45x DIIS on benzene/cc-pVDZ), because each step pays
        // a Davidson of Fock builds. Its value is convergence RESCUE, not
        // throughput.
        aurora: Some(s.aurora),
        trah_trigger,
        // The SCF functional (`Config::scf_functional`) and the
        // `[dft]` main grid.
        xc,
        dft_grid,
        diis_switch_thresh: s.diis_switch_thresh,
        // Same resolved kind that selected `bounds` in `try_run`.
        screening: Some(screening),
        // Python-only for now (`run_dft(rsh_sr_exchange=)`).
        rsh_sr_exchange: None,
        // `[scf] rsh_lr_exchange` / `rsh_lr_anchor`: validated at load time.
        rsh_lr_exchange: s.rsh_lr_exchange_resolved().map_err(CliError::msg)?,
        rsh_lr_anchor: s.rsh_lr_anchor_resolved().map_err(CliError::msg)?,
        rsh_sr_ace: s.rsh_sr_ace,
        verbose: Some(s.verbose),
    };
    options
        .fill_omitted_jk(&omitted_jk)
        .map_err(|e| CliError::msg(format!("{input_path}: [scf] {e}")))?;
    // The energy, the certificate's reference SCF and the correlated
    // gradients' per-geometry reference SCFs all run on this config; only the
    // default `density_conv` is tighter for a correlated energy, and tighter
    // still for a correlated gradient.
    let options = if config::re_solves_reference(&cfg.method.kind, task) {
        options.for_gradient_reference()
    } else if !methods::entry(&cfg.method.kind).is_scf() {
        options.for_correlated_reference()
    } else {
        options
    };
    let mut config = options.into_rhf_config(ri_j_task_for(task))?;
    // Fields `ScfOptions` does not carry, owned by other sections. `[cdft]`
    // fills the constraint fields in `cdft::run` (it starts from this config),
    // and the geometry drivers install their own `raw_handoff`; both keep the
    // defaults here.
    config.cosmo = cfg.cosmo.clone();
    config.polarizable = polarizable;
    config.gc_rotation = s.gc_rotation_resolved().map_err(CliError::msg)?;
    config.jk_digest = s.jk_digest_resolved().map_err(CliError::msg)?;
    config.gc_kernel = s.gc_kernel_resolved().map_err(CliError::msg)?;
    config.stability_limits = s.stability_limits().map_err(CliError::msg)?;
    config.ri_k_local = s.ri_k_local_resolved().map_err(CliError::msg)?;
    config.ri_k_local_aux = s.ri_k_local_aux;
    Ok(config)
}

/// Run one CLI invocation. `args` has the shape of a process argv
/// (`[program, user_args...]`; element 0 is never read): `<input.toml>` plus
/// the optional flags
/// `--verbose`/`-v`, `--json <path>`, `--no-json`, `--gpu <preset>`,
/// `--version`/`-V` and `--help`/`-h`.
///
/// The process entry point over [`try_run`]: it does process init
/// (`init_threading`, MPI), then an error is written to stderr
/// ([`CliError::eprint`]) and terminates the process through
/// `std::process::exit` with [`CliError::exit_code`] (status 2 for usage
/// errors, 1 for input or run errors). `--help`/`--version` and a completed
/// run return normally (status 0). This is the only place the CLI exits.
///
/// Under `mpirun -np N` (N > 1) a completed run finalizes MPI on every rank
/// and an error or an uncaught panic aborts the whole job (`MPI_Abort`);
/// only rank 0 prints to stdout and writes the run log and other files. See
/// [`run_launched`], which the `ferric` console script calls too.
///
/// This is the actual CLI, taking argv explicitly instead of reading
/// `std::env::args()` itself. Split out so a caller whose real OS-process
/// argv does NOT match `[program_name, ...user_args]` can reconstruct that
/// shape and pass it in directly, rather than being stuck with whatever
/// `std::env::args()` happens to return in their process.
///
/// This exists because of a real, measured mismatch: `ferric-python`'s
/// `_cli_main` `#[pyfunction]` (the `ferric` console-script entry point pip
/// installs) is called from INSIDE an already-running Python interpreter,
/// and `std::env::args()` there returns THREE elements for a two-argument
/// invocation -- `[python_interpreter_path, script_path, "--help"]`, not
/// `[script_path, "--help"]` -- confirmed by an inline debug print, not
/// assumed: a real `strace -f -e trace=execve` on the shebang-launched
/// wrapper script showed a completely ORDINARY two-element argv at the
/// process's initial exec, so the extra element is something Python's own
/// runtime does to the argv `std::env::args()`/`/proc/self/cmdline` report
/// AFTER that point, not a shebang or wrapper-script artifact. The old
/// `args[1] == "--help"` check therefore silently checked the WRONG
/// element under the console script (the script's own path, never "--help"
/// or a real TOML path), while working correctly for the native binaries
/// this crate also builds -- caught because `ferric --help`'s exit code
/// (2, not the documented 0) and truncated one-line output differed from
/// the native binary's, not from a logic read of the diff.
///
/// `_cli_main` reconstructs argv from Python's own `sys.argv` (which the
/// pip-generated wrapper script sets correctly -- confirmed against
/// maturin's own docs) instead of trying to normalize `std::env::args()`'s
/// extra element away, since `sys.argv` is the shape Python itself commits
/// to being stable, not an implementation detail of how CPython's runtime
/// happens to report process argv on this platform/version.
pub fn run(args: Vec<String>) {
    // Under a multi-rank MPI launch without RAYON_NUM_THREADS: this rank's
    // share of the node, set in the environment for the pool below to read
    // (`mpi_launch::plan_threads`). Before any thread exists.
    mpi_launch::plan_threads();
    // Threading model (see ferric_core::blas_threads): thread stacks large
    // enough for threaded LAPACK on any thread, OpenBLAS at 1 thread in
    // parallel regions unless the user set OPENBLAS_NUM_THREADS, and serial
    // sections at `[parallel] blas_threads` (set after the TOML is read).
    // Must run before anything spawns a thread, so it is process init, done
    // here and not in `try_run`.
    ferric_integrals::blas_threads::init_threading();
    // MPI up, and with N > 1 ranks: stdout on rank 0 only, rank-tagged
    // stderr. Then MPI_Finalize on success, MPI_Abort on an error or a panic
    // that reaches the top (`mpi_launch::run_launched`).
    if let Err(e) = run_launched(args) {
        e.eprint();
        std::process::exit(e.exit_code());
    }
}

/// The command line of a run: the input path and the flags.
struct CliArgs {
    toml_path: String,
    /// `--verbose`/`-v`.
    verbose: bool,
    /// `--json <path>` (`Some(Some)`), `--no-json` (`Some(None)`), or neither
    /// (`None`: `[output] json` decides).
    json: Option<Option<String>>,
    /// `--gpu <preset>`.
    gpu: Option<ferric_core::gpu::GpuPreset>,
}

/// Parse argv (`[program, user_args...]`). `Ok(None)` when `--version` or
/// `--help` was given and its text printed; a bad command line is a
/// [`CliError::Usage`]. The text is written by [`info_text::write_info`]: a
/// broken pipe is not an error, any other write error is a
/// [`CliError::Msg`] (status 1), never a panic.
fn parse_args(args: Vec<String>) -> Result<Option<CliArgs>, CliError> {
    if args.len() == 2 && (args[1] == "--version" || args[1] == "-V") {
        info_text::write_info(
            std::io::stdout().lock(),
            info_text::InfoText::Version,
            &version_text(),
        )?;
        return Ok(None);
    }
    if args.len() < 2 {
        return Err(CliError::usage(usage_text()));
    }
    if args[1] == "--help" || args[1] == "-h" {
        info_text::write_info(
            std::io::stderr().lock(),
            info_text::InfoText::Help,
            &format!("{}\n", usage_text()),
        )?;
        return Ok(None);
    }
    // `--gpu <preset>` is taken out first so it can sit anywhere on the line;
    // a bad one is a usage error (`error: --gpu ...`, status 2).
    let (args, cli_gpu) =
        gpu_flag::extract(&args).map_err(|e| CliError::usage(format!("error: {e}")))?;
    // Accept the positional TOML path plus an optional `--verbose`/`-v` flag,
    // in either order (`ferric -v input.toml` or `ferric input.toml -v`).
    // `-v`/`--verbose` sets RhfConfig.verbose (live per-iteration SCF
    // progress on stdout) in addition to (not instead of) `[scf] verbose`
    // in the TOML — either one turns it on.
    let mut toml_path: Option<String> = None;
    let mut cli_verbose = false;
    // JSON run-log overrides from the command line. `None` = defer to
    // `[output] json` in the TOML (which itself defaults to ON).
    let mut cli_json: Option<Option<String>> = None;
    let mut expect_json_path = false;
    for arg in &args[1..] {
        if expect_json_path {
            expect_json_path = false;
            cli_json = Some(Some(arg.clone()));
            continue;
        }
        match arg.as_str() {
            "--verbose" | "-v" => cli_verbose = true,
            "--json" => expect_json_path = true,
            "--no-json" => cli_json = Some(None),
            other if toml_path.is_none() => toml_path = Some(other.to_string()),
            _ => return Err(CliError::usage(usage_text())),
        }
    }
    if expect_json_path {
        return Err(CliError::usage(
            "error: --json requires a path (use --no-json to disable the run log)",
        ));
    }
    let Some(toml_path) = toml_path else {
        return Err(CliError::usage(USAGE_SYNOPSIS));
    };
    Ok(Some(CliArgs {
        toml_path,
        verbose: cli_verbose,
        json: cli_json,
        gpu: cli_gpu,
    }))
}

/// Load the input TOML with the command-line overrides applied, then install
/// what the run needs before any molecular setup: the serial BLAS thread
/// count, the integral settings and the JSON run log (each with its banner).
fn load_and_install(cli: &CliArgs) -> Result<Config, CliError> {
    let toml_path = cli.toml_path.as_str();
    let mut cfg = match load_config(toml_path) {
        Ok(c) => c,
        Err(e) => {
            return Err(CliError::msg(e));
        }
    };
    for line in &cfg.generated_aux {
        eprintln!("[ferric] {line}");
    }
    cfg.scf.verbose = cfg.scf.verbose || cli.verbose;
    // Only a written key overrides: an absent `[parallel]` keeps whatever the
    // host process set (`ferric.set_blas_threads` before the `ferric` console script, `_cli_main`).
    if let Some(n) = cfg.parallel.blas_threads {
        ferric_integrals::blas_threads::set_serial_blas_threads(Some(n));
    }
    eprintln!(
        "[ferric] threads: rayon {}, OpenBLAS {} in parallel regions, {} in serial sections",
        rayon::current_num_threads(),
        ferric_integrals::blas_threads::current_blas_threads(),
        ferric_integrals::blas_threads::opt_in_blas_threads(),
    );
    // Tensor-store policy and scratch directory ([memory] storage /
    // scratch_dir; explicit config beats FERRIC_STORAGE / FERRIC_SCRATCH_DIR),
    // before any method runs.
    cfg.memory.install_storage().map_err(CliError::msg)?;
    if let Err(e) = install_integral_settings(&cfg.scf) {
        return Err(CliError::msg(e));
    }
    eprintln!(
        "ERI precision: {:e}",
        ferric_integrals::engine_pool::eri_precision()
    );

    // Machine-readable JSON run log. ON BY DEFAULT (see `config::OutputCfg`):
    // a result whose run left no artifact cannot be checked afterwards, and
    // this repo has already lost a load-bearing SCF measurement exactly that
    // way. `--json`/`--no-json` override `[output] json`; a path that cannot
    // be opened warns and the run continues without a log, never failing the
    // calculation.
    //
    // Installed HERE -- after the config parses, before anything expensive --
    // so the `run_start` record can carry the resolved config and so every
    // downstream SCF iteration is covered.
    //
    // Under MPI only rank 0 writes it (`writes_artifacts`): every rank runs
    // the same calculation, and N writers on one path interleave and
    // truncate each other's records.
    let json_path = match &cli.json {
        _ if !ferric_core::parallel::writes_artifacts() => None,
        Some(explicit) => explicit.as_ref().map(std::path::PathBuf::from),
        None => cfg
            .output
            .resolve_json_path(std::path::Path::new(toml_path)),
    };
    match json_path {
        Some(p) => {
            if ferric_scf::runlog::init(&p) {
                eprintln!("[ferric] JSON run log: {}", p.display());
                if let Some(rl) = ferric_scf::runlog::log() {
                    for text in &cfg.generated_aux {
                        rl.note("generated_aux", serde_json::json!({ "text": text }));
                    }
                }
            }
        }
        // Explicitly poison the sink so a later library call cannot install
        // one the user asked not to have.
        None => ferric_scf::runlog::disable(),
    }
    Ok(cfg)
}

/// One CLI invocation, in-process: everything [`run`] does except process
/// initialisation and exiting. `args` has the same argv shape as for [`run`].
///
/// Returns `Ok(())` for a completed run and for `--help`/`--version` (whose
/// text it has already printed). Every failure is returned as a
/// [`CliError`] that has NOT been printed yet: [`CliError::eprint`] writes
/// the exact stderr text the `ferric` binary shows and
/// [`CliError::exit_code`] is its status. Everything the run printed before
/// failing (progress lines, warnings) has been printed by then, in order.
///
/// The caller owns process initialisation: call
/// `ferric_integrals::blas_threads::init_threading()` once, before any thread
/// is spawned, as [`run`] and the Python module init do. A run that gets
/// past config loading installs process-wide state (the JSON run-log sink,
/// the memory pool, the GPU settings, the integral settings), most of it
/// first-call-wins, so one process should make one such call.
pub fn try_run(args: Vec<String>) -> Result<(), CliError> {
    let ctx = ParallelContext::new();
    let Some(cli) = parse_args(args)? else {
        return Ok(());
    };
    let mut cfg = load_and_install(&cli)?;
    let toml_path = cli.toml_path.as_str();
    let cli_gpu = cli.gpu;

    // Whole-run precision provenance: every mixed-precision kernel call from
    // here to the end of the run, whichever method (or helper that bypasses a
    // method's own record) made it. Written at `run_end` (`extra.precision`)
    // or, for a run that returns before it, as a `precision` note
    // (`note_run_precision`), so the log can never say f64 when a mixed
    // kernel ran.
    let run_probe = ferric_core::gpu::provenance::PrecisionProbe::start();

    // `[cell]`: a periodic system. `load_config` already resolved and
    // validated the whole run into `cfg.periodic` (unsupported kinds, meshes
    // and tasks, and every key the periodic path would ignore, are refused
    // there), so it is handed over before any molecular setup.
    if cfg.periodic.is_some() {
        periodic::run_periodic(&cfg)?;
        return Ok(());
    }

    let method = cfg.method.kind.as_str();
    let task = cfg.method.task.as_str();
    if methods::find(method).is_none() {
        return Err(CliError::msg(unsupported_method_message(method)));
    }
    warn_if_epistemically_unproven(method);
    if !SUPPORTED_TASKS.contains(&task) {
        return Err(CliError::msg(unsupported_task_message(task)));
    }
    // The kinds with their own plan (CASSCF and SC-NEVPT2 through
    // `ferric_ci::driver`, OP-MP3 through `ferric_mp2::opmp3_driver`, the
    // Python bindings' code paths) run their own reference SCF; `load_config`
    // already resolved the plan and refused every key it would not read.
    if let Some(Energy::OwnPlan(run)) = methods::entry(method).energy {
        return run(&cfg, cli_gpu.is_some());
    }
    // [dft] dispersion on `optimize` / `frequencies`: the correction is
    // applied inside `run_ksdft`, which only the "energy" task reaches, so each
    // of those tasks applies it itself. Both thread the analytic D3(BJ) or
    // MBD@rsSCS gradient through a closure that sees the converged SCF at every
    // geometry (`optimize_geometry_with_scf_correction`,
    // `harmonic_frequencies_with_scf_correction`), so the energy, the gradient
    // and the finite-difference Hessian all describe one surface. UKS
    // `optimize` takes the same correction through
    // `optimize_geometry_uhf_with_scf_correction` (MBD@rsSCS with the
    // unrestricted Z-vector) and ROKS `optimize` through
    // `optimize_geometry_rohf_with_scf_correction` (the ROKS Z-vector);
    // `frequencies` passes the reference to
    // `harmonic_frequencies_with_scf_correction`, which solves the matching
    // UKS/ROKS SCF at every displaced geometry; for D3(BJ) it goes through
    // `harmonic_frequencies_with_geometric_correction`, which adds the analytic
    // D3(BJ) Hessian to an analytic KS Hessian where one applies.
    // ...and the same for the METHOD, which the task guard above does not
    // cover. The correction is evaluated only where a Kohn-Sham SCF result is
    // printed (`print_scf_energy`), so a plain `rhf` energy run passes the
    // task check, dispatches to `run_rhf`, and never sees the dispersion key
    // at all -- reporting a plain HF energy from a config that asks for a
    // corrected one. There is no correct answer to substitute either: D3(BJ)'s
    // damping parameters and MBD@rsSCS's beta are fitted PER FUNCTIONAL, so
    // there is no such thing as "D3(BJ) for Hartree-Fock" without naming a
    // fit. Any KS SCF qualifies: `ksdft`, or `rhf`/`uhf`/`rohf` with `[dft] functional`.
    refuse_dispersion_without_ks(&cfg, method)?;
    // [dft] grid_prune — main-DFT-grid angular pruning. Strict parse (unknown
    // values are a hard error, never a silent default). The XC gradient
    // differentiates the same pruned grid the SCF converged on (it is built
    // from `rhf_config.dft_grid`), so no task guard is needed.
    let grid_prune = resolve_grid_prune(&cfg)?;
    // Any other `[dft]` key the selected kind never reads (a functional on
    // uhf/rhf/rimp2..., lambda/omega off wb97x-l-v, a grid_prune with no KS
    // grid) is refused rather than silently dropped. See
    // `Config::validate_dft_section`.
    if let Err(e) = cfg.validate_dft_section() {
        return Err(CliError::msg(e));
    }
    // ...and the same for keys a TASK path never reads (see
    // `Config::validate_task_compat`).
    if let Err(e) = cfg.validate_task_compat() {
        return Err(CliError::msg(e));
    }
    // QM/MM: the QM region becomes the molecule that is solved, and the MM
    // region becomes the external potential it is solved in. Built BEFORE the
    // molecule so the two cannot disagree about which atoms are quantum --
    // when `[qmmm]` is present, `[molecule].xyz` is not read at all.
    let (qmmm_system, mol) = resolve_geometry(&cfg)?;
    // Every `on {}` header and the run log's molecule `path` read
    // `cfg.molecule.xyz`. With `[qmmm]` that file was NOT read -- the geometry
    // came from the PQR -- so they were naming a file that did not produce the
    // atoms being solved. Point the field at the real source rather than
    // threading a second one through ~20 print sites: with `[qmmm]` present
    // the PQR IS `molecule.xyz`'s job.
    //
    // This is not cosmetic. The stale header is what makes the vacuum
    // reference easy to get wrong: the run says `on water.xyz` while solving
    // the PQR geometry, so re-running without `[qmmm]` looks like the same
    // molecule and is not (see examples/water-qmmm.toml).
    if let Some(q) = cfg.qmmm.as_ref() {
        cfg.molecule.xyz = q.pqr.clone();
    }
    // Closed-shell-only kinds refuse an open-shell molecule HERE, before any
    // integral: otherwise an odd electron count dies inside the SCF as
    // "ScfConvergence { iterations: 0 }" and an even one (triplet water)
    // used to come back as the singlet. See `Config::validate_multiplicity`.
    if let Err(e) = cfg.validate_multiplicity(mol.multiplicity) {
        return Err(CliError::msg(e));
    }
    // The open-shell SCF drivers read neither `[scf] diis` (energy-based
    // flavours) nor `smearing_sigma`: refuse them rather than ignore them.
    // Then what is left of the route capability table after the tailored
    // checks above (`Config::validate_route`), still before the basis loads.
    if let Err(e) = cfg
        .validate_open_shell_scf_keys(mol.multiplicity)
        .and_then(|()| cfg.validate_route(mol.multiplicity))
    {
        return Err(CliError::msg(e));
    }
    let bs = if let Some(name) = &cfg.basis.name {
        basis::bundled(name)
    } else if let Some(path) = &cfg.basis.path {
        basis::load_g94(path)
    } else {
        Err(ferric_core::FerricError::Basis("no basis specified".into()))
    }?;

    // The basis set's ECP core counts go on the molecule here (no-op without
    // an ECP), so nelec()/nuclear_repulsion() use the effective valence
    // electron count and charge. PreparedBasis::new derives the effective
    // nuclear charge directly from bs.ecps, so this must happen before any
    // nelec()-derived occupation.
    let ecp = EcpMolecule::new(mol, &bs);

    // `frozen_core = "auto"` becomes a number HERE and nowhere earlier: the
    // count depends on the molecule AND on the basis, because an ECP has
    // already removed some core orbitals from the MO space (EcpMolecule::new,
    // just above, is what puts those counts on the atoms). Validate every
    // correlation section's key up front so an over-large frozen core is an
    // error before the SCF runs, not a bare message from inside the
    // correlation kernel 40 seconds later, and print what "auto" resolved to
    // so the run's correlation space is auditable from its log alone.
    if let Err(e) = cfg.validate_frozen_core(ecp.mol()) {
        return Err(CliError::msg(e));
    }
    for line in cfg.frozen_core_audit_lines(ecp.mol()) {
        eprintln!("[ferric] {line}");
    }
    warn_parameters_outside_fit(&cfg, ecp.mol());

    // `[scf] screening` is resolved ONCE, in `prepare_system`, so the SAME
    // kind governs BOTH mechanisms:
    //   * the system's `bounds`, whose `csb_m` table (attached by
    //     `compute_for_screening`) is what carries CSB into the default
    //     `DirectJ`/`DirectK`/`DirectJK`/`build_jk` path for RHF, UHF and
    //     ROHF — none of whose signatures change;
    //   * `RhfConfig::screening` below (`sys.screening()`), which governs the
    //     separate LinK path.
    // Parsing it twice would risk the two silently disagreeing after a future
    // edit touched only one site.
    let sys = prepare_system(&cfg, ecp, ctx)?;
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let screening_kind = sys.screening();
    // Unified memory budget from [memory] (bytes), threaded into EVERY method
    // config below. `None` → each method's resolver auto-detects (0.8 × RAM).
    // Log the resolved value + source once, up front, so runs are auditable.
    let budget_bytes: Option<usize> = cfg.memory.budget_bytes();
    {
        // Install ONE process-global pool from the SAME resolution that the
        // audit line reports, so the printed ceiling and the enforced ledger
        // can never disagree.
        //
        // Why a pool and not just this number: before this, every gate
        // compared its own plane against 100% of this figure and they all
        // passed, so the process held the SUM. The measured case was a
        // 27-atom def2-SVP B3LYP RI-JK single point that printed
        // `memory budget: 4.72 GiB` and then died at MAXRSS 6.04 GiB to a
        // global OOM kill without one gate failing: the DF 3-index tensor
        // asked "do I fit in 4.72 GiB?" (yes), the grid AO cache asked the
        // same question against the same full number (yes). A pool is
        // DEBITED, so whichever asks second sees only what the first left.
        //
        // Installed unconditionally (auto-detected budgets included) because
        // the composition defect is not specific to an explicit budget — the
        // OOM above happened on an auto-detected one. Every gate's no-pool
        // behaviour is still the trivial limit for library callers that never
        // install one (pinned by
        // ferric-core/tests/mwe_pool_no_budget_is_a_noop.rs and
        // ferric-scf/tests/mwe_ksdft_pool_is_inert_without_a_pool.rs).
        // The pool also carries `budget_gb` itself, so code that takes no
        // budget argument still sees it.
        let (resolution, _) = ferric_core::memory::pool::install_resolved_global(budget_bytes);
        eprintln!("[ferric] {}", resolution.audit_line());
    }
    // Refusals that need the prepared system or the budget, before the SCF.
    if let Some(refuse) = methods::entry(method).before_scf {
        refuse(&cfg, &sys, &bs, budget_bytes)?;
    }
    // GPU backend: resolve + probe + install the device pool, or refuse an
    // explicit `on` that cannot be honoured (no device, bad ordinal, or a build
    // without the gpu feature). Runs before anything calls `gpu::status()` so
    // the installed settings are the TOML-aware ones. Printed next to the
    // memory audit so every run states where its GEMMs go.
    install_gpu(&cfg, cli_gpu)?;
    // `[scf]` lowered through `ferric_scf::options`; the one exit for its
    // errors (`error: {e}`, status 1).
    let mut rhf_config = try_scf_config(
        &cfg,
        ScfConfigInputs {
            input_path: toml_path,
            task,
            cosx_router_allowed: ferric_core::gpu::settings()
                .mixed_allows(ferric_core::gpu::MixedKernel::CosxKern),
            grid_prune,
            budget_bytes,
            screening: screening_kind,
            qmmm_system: qmmm_system.as_ref(),
        },
    )?;
    // A fitted reference (`[scf] jk`, or a gradient task's default) has no
    // four-centre build for the DF-guess pre-stage to save, so
    // `decide_df_guess` keeps it off below.
    apply_scf_jk(&cfg, task, &mut rhf_config)?;

    // Advisory only (issue #410): a USER-SET `[scf] energy_conv` below the
    // estimated noise floor of dE is met only by chance, so the run just
    // iterates longer. Printed once, before the SCF, to stderr like the other
    // `warning:` lines; the threshold is not changed.
    if let Some(text) = energy_conv_advisory(&cfg, method, mol, prep.nbasis(), &rhf_config) {
        eprintln!("warning: [scf] {text}");
    }

    // Header record for the JSON run log: everything needed to reproduce this
    // run, written before any expensive work so it survives even a job killed
    // in the first SCF iteration. No-op when no log is installed.
    let jk_route = ferric_scf::scf_jk::effective_jk(&rhf_config);
    // The header's request-side estimate; the run's `ri_j_tensor` note records
    // the precision the tensor was stored at. The functional class comes
    // from the exact exchange of the functional the SCF converges.
    // The functional that SCF converges (a double hybrid's own reference).
    let ri_j_resolved =
        rhf_config.resolved_ri_j_precision(ferric_scf::df_j::ri_j_site_for_functional(
            prep.nbasis(),
            scf_functional(method, &rhf_config),
        ));
    if let Some(rl) = ferric_scf::runlog::log() {
        ferric_scf::runlog::set_build_identity(
            ferric_build_info::VERSION,
            ferric_build_info::short_commit().as_deref(),
        );
        rl.run_start(
            serde_json::json!({
                "method": method,
                "task": task,
                "basis": bs.name,
                "functional": cfg.dft.functional,
                "xc": rhf_config.xc,
                "max_iter": rhf_config.max_iter,
                "energy_conv": rhf_config.energy_conv,
                "density_conv": rhf_config.density_conv,
                "df_j_aux": rhf_config.df_j_aux.as_ref().map(ferric_scf::options::AuxBasis::label),
                "df_k_aux": rhf_config.df_k_aux.as_ref().map(ferric_scf::options::AuxBasis::label),
                // As requested (`null` = default), the precision that
                // resolves to and why (`explicit`, `mixed_kernels`,
                // `default`); the run's `ri_j_tensor` note records the precision
                // the tensor was stored at.
                "ri_j_precision": rhf_config.ri_j_precision.map(|p| p.as_str()),
                "ri_j_precision_resolved": ri_j_resolved.precision.as_str(),
                "ri_j_precision_source": ri_j_resolved.source.as_str(),
                "ri_j_task": rhf_config.ri_j_task.as_str(),
                // As requested (`null` = default).
                "ri_k_precision": rhf_config.ri_k_precision.map(|p| p.as_str()),
                // As requested (`null` = FERRIC_RI_K_LOCAL, then off).
                "ri_k_local": rhf_config.ri_k_local,
                // As requested (`null` = FERRIC_RI_K_LOCAL_AUX, then off).
                "ri_k_local_aux": rhf_config.ri_k_local_aux,
                // The EFFECTIVE J/K route (what the SCF builds), not the
                // raw `[scf] jk` key: rs-mp2-rpa with no `jk` is "rijk", and
                // a `k_builder` that density fitting overrides is null.
                "k_builder": jk_route.k_builder.map(ferric_scf::options::KBuilderKind::as_str),
                "scf_jk": jk_route.mode,
                "jk_aux": jk_route.j_aux,
                // `[scf] jk_digest` as requested (`null` = unset) and the
                // digest the direct four-centre builds run (the key, else
                // `FERRIC_JK_DIGEST`, else `pair`; read only on a
                // four-centre J or K route).
                "jk_digest": rhf_config.jk_digest.map(|d| d.as_str()),
                "jk_digest_resolved": ferric_scf::quartet_scatter::JkDigest::resolved_label(rhf_config.jk_digest),
                // `[scf] gc_kernel` likewise (the rotated direct walk's
                // shared-primitive kernel: the key, else `FERRIC_GC_KERNEL`,
                // else `auto`).
                "gc_kernel": rhf_config.gc_kernel.map(|d| d.as_str()),
                "gc_kernel_resolved": ferric_scf::direct_jk::GcKernel::resolved_label(rhf_config.gc_kernel),
                "level_shift": rhf_config.level_shift,
                // The RESOLVED budget in bytes, not the raw `[memory]` key:
                // an omitted budget auto-detects, and the number actually used
                // is the one a post-mortem reader needs.
                "memory_budget_bytes": ferric_core::memory::resolve_budget_bytes(budget_bytes),
                "openblas_num_threads": std::env::var("OPENBLAS_NUM_THREADS").ok(),
                "rayon_num_threads": rayon::current_num_threads(),
                "mpi_ranks": ctx.size,
            }),
            serde_json::json!({
                "path": cfg.molecule.xyz,
                "n_atoms": mol.atoms.len(),
                "formula": mol
                    .formula(ferric_core::mol::FormulaStyle::RunLog)
                    .unwrap_or_default(),
                "charge": cfg.molecule.charge,
                "multiplicity": cfg.molecule.multiplicity,
                "n_electrons": mol.nelec(),
                "n_basis": prep.nbasis(),
            }),
        );
    }
    warn_unused_default_keys(&cfg);
    warn_loose_gradient_density_conv(&cfg);
    warn_gc_rotation_without_four_centre(&cfg, &rhf_config);

    // Resolve/validate [scf] df_guess_aux up front (config-honesty: a knob
    // that would silently do nothing under df_guess = false is a hard error)
    // so a typo'd TOML fails fast instead of after an expensive SCF.
    let df_guess_aux = cfg.scf.df_guess_aux_resolved().map_err(CliError::msg)?;
    let df_increments_aux = cfg
        .scf
        .df_increments_aux_resolved()
        .map_err(CliError::msg)?;

    // From here on `method` is the kind to DISPATCH on (the run-log header
    // above recorded the kind as written): `ksdft` on an open-shell molecule
    // runs the UKS route under "uhf", and `rhf` with `[dft] functional` runs
    // RKS under "ksdft". `rhf_config.xc` already carries the functional, which
    // is what makes the uhf/rohf solvers and gradients UKS/ROKS. See
    // `Config::dispatch_kind`.
    let method = cfg.dispatch_kind(mol.multiplicity);

    check_cuest_route(&cfg, task, cfg.dispatch_kind(mol.multiplicity))?;
    if let Some(text) = geometry_df_guess_warning(&cfg, (method, task), mol, &rhf_config) {
        eprintln!("warning: {text}");
    }

    // The DF-guess pre-stage is closed-shell only: on an open shell every
    // route (uhf/rohf, the correlated kinds' UHF reference, optimize, ...)
    // runs without it, and an explicit `df_guess = true` is refused with
    // `DfGuessPlan::decide`'s open-shell reason, as Python refuses it. A
    // singlet sent to the uhf/rohf solver by `method.kind` is refused the
    // same way: those solvers have no pre-stage at any multiplicity.
    let open_shell_solver = methods::entry(method).solver.is_some();
    if mol.multiplicity > 1 || open_shell_solver {
        decide_df_guess_with(
            &cfg,
            &rhf_config,
            mol,
            df_guess_aux.as_deref(),
            open_shell_solver.then_some(ferric_scf::ladder::DF_GUESS_CLOSED_SHELL),
        )?;
    }

    // The runs below return before this function's `run_end`; each writes
    // the whole-run `precision` note instead.
    if task == "optimize" {
        let tp = std::path::Path::new(toml_path);
        run_optimize(
            method,
            &cfg,
            tp,
            ctx,
            mol,
            &bs,
            op,
            &rhf_config,
            budget_bytes,
        )?;
        note_run_precision(&run_probe);
        return Ok(());
    }

    if task == "frequencies" {
        let tp = std::path::Path::new(toml_path);
        run_frequencies(
            method,
            &cfg,
            tp,
            ctx,
            mol,
            &bs,
            op,
            &rhf_config,
            budget_bytes,
        )?;
        note_run_precision(&run_probe);
        return Ok(());
    }

    if task == "md" {
        let toml_path = std::path::Path::new(toml_path);
        md::run_md(method, &cfg, ctx, mol, &bs, op, &rhf_config, toml_path)?;
        note_run_precision(&run_probe);
        return Ok(());
    }

    // Open-shell requests for closed-shell-only kinds (linlccd, the double
    // hybrids, tda/tddft, ...) were refused up front by
    // `Config::validate_multiplicity`, right after the geometry was resolved;
    // the open-shell correlated kinds it admits get a UHF reference from the
    // shared SCF below (`solve_open_shell_reference`).

    // UHF / ROHF are their own reference (`[cdft]` makes `uhf` the constrained
    // solve of `cdft::run`), and each double hybrid converges the Kohn-Sham
    // reference of its definition. They end here: the shared SCF below would
    // be thrown away, or worse, be the wrong reference.
    if let Some(Energy::OwnReference(run)) = methods::entry(method).energy {
        run(PreScf {
            cfg: &cfg,
            sys: &sys,
            bs: &bs,
            rhf_config: &rhf_config,
            budget_bytes,
        })?;
        note_run_precision(&run_probe);
        return Ok(());
    }

    preflight_correlation(&cfg, &sys, method, budget_bytes)?;

    // RHF and closed-shell KS-DFT both run through `solve_rhf` (KS-DFT is
    // `solve_rhf` with `cfg.xc` set), so both take the level-shift ladder. This
    // gives KS-DFT the same DIIS-oscillation fallback RHF already had: a hybrid
    // like B3LYP on a π-system that limit-cycles at level_shift=0 escalates the
    // virtual-block shift instead of silently running to max_iter. `build_ladder`
    // (config/scf.rs) dispatches on `base.xc` -- KS-DFT runs get `ksdft_ladder`
    // (starts from the caller's own max_iter, carries the DFT grid), plain RHF
    // gets `default_ladder_from` (hard-codes DF-JK, HF-tuned rung budgets). The
    // HF-tuned ladder starves rung 0 of a KS-DFT run of iterations and walks
    // the whole ladder to MaxIter; see the ksdft_ladder tests in
    // ferric-scf/src/ladder.rs.
    if rhf_config.symmetry {
        // `Config::validate_symmetry_keys` admitted only kind "rhf"/"ksdft" + energy
        // on a closed-shell singlet (RHF, or RKS when `rhf_config.xc` is set).
        run_symmetric_rhf(&cfg, &sys, &bs, &rhf_config, &run_probe)?;
        return Ok(());
    }
    // The config of the ladder rung that produced `result` (its smearing,
    // level shift and J/K route are what the certificate must report);
    // `None` off the ladder, where `rhf_config` is the config that ran.
    let mut rung_config: Option<RhfConfig> = None;
    let route = ReferenceRoute::of(method, mol.multiplicity, &cfg, || {
        decide_df_guess(&cfg, &rhf_config, mol, df_guess_aux.as_deref())
    })?;
    // `[scf] save_reference` / `read_reference` / `reference_file`: what this
    // run does with its reference file (decided now: `reference_file` reads a
    // file that exists, else solves and saves), and the identity of the
    // reference it would solve, built only when a key is set.
    let reference_action = cfg.scf.reference_keys().action();
    let reference_keys = reference_action.is_some();
    let reference_plan = if reference_keys {
        let plan = route
            .plan(
                &cfg,
                &rhf_config,
                df_guess_aux.as_deref(),
                df_increments_aux.as_deref(),
            )
            .map_err(CliError::msg)?;
        let identity = reference_io::identity(&sys, &plan)?;
        Some((plan, identity))
    } else {
        None
    };
    if let Some(reference_io::ReferenceAction::Save { path, key }) = &reference_action {
        reference_io::check_save_path(reference_io::Surface::Cli, key, path)?;
    }
    if let (Some((plan, _)), Some(action)) = (reference_plan.as_ref(), &reference_action) {
        reference_io::refuse_unstorable(
            reference_io::Surface::Cli,
            action.key(),
            plan.config,
            jk_route.k_builder,
        )?;
    }
    let mut reference_read: Option<(serde_json::Value, String)> = None;
    let result = if let (
        Some(reference_io::ReferenceAction::Read { path, key }),
        Some((plan, identity)),
    ) = (&reference_action, reference_plan.as_ref())
    {
        let read = reference_io::read(
            path,
            key,
            &sys,
            identity,
            plan,
            cfg.scf.read_reference_other_build,
        )?;
        reference_read = Some((read.record, read.provenance));
        read.result
    } else if cfg.gpu.cuest_backend() {
        // `check_cuest_route` admitted only a closed-shell rhf/ksdft energy here.
        report_cuest_run(ferric_scf::cuest_route::solve_rhf_cuest(
            ctx,
            mol,
            prep,
            op,
            bounds,
            &rhf_config,
        )?)
    } else if route == ReferenceRoute::Ladder {
        // `[scf] df_guess` runs ONE DF pre-stage before the ladder, on rung
        // 0's config, and rung 0 starts from its density; the ladder's own
        // escalation is unchanged (`ladder::solve_rhf_ladder_with_df_guess`).
        // Whether it runs is `DfGuessPlan::decide`'s rule, shared with the
        // Python run_rhf / run_dft: unset follows the default where the SCF
        // has a four-centre build to save; an explicit `true` that cannot
        // apply is an error naming why.
        if cfg.scf.df_increments {
            eprintln!(
                "warning: [scf] df_increments is not yet composed with the {method} convergence ladder; ignored here (use kind = \"rimp2\" or another non-laddered method to use it)"
            );
        }
        let ladder = cfg.scf.build_ladder(&rhf_config).map_err(CliError::msg)?;
        // Report the J/K path actually in use. RI-JK is now opt-in (the ladder
        // no longer substitutes it — see `ladder::default_ladder_from`), but
        // KS-DFT still auto-selects an aux above, so state which one ran rather
        // than leaving a CLI-vs-library energy comparison to guesswork.
        if let Some(rung0) = ladder.first() {
            log_jk_path(&rung0.config);
        }
        let plan = match ladder.first() {
            // `df_increments = true` (ignored on this route, warned above)
            // still turns the DEFAULTED pre-stage off (`df_guess_request`).
            Some(rung0) => decide_df_guess(&cfg, &rung0.config, mol, df_guess_aux.as_deref())?,
            None => ferric_scf::ladder::DfGuessPlan {
                reason: Some("empty ladder".into()),
                aux: String::new(),
            },
        };
        // Every rung is `rhf_config` (screening `sys.screening()`) with
        // convergence knobs changed (`build_ladder`), so the system's
        // screening check always passes here.
        let (lr, pre) = sys
            .solve_rhf_ladder_planned(&ladder, &plan)
            .map_err(|e| CliError::msg(format!("SCF ladder failed: {e:?}")))?;
        if let Some(pre) = &pre {
            print_df_guess_outcome(pre, Some(&plan.aux), jk_route.mode);
        }
        if !lr.converged {
            eprintln!(
                "warning: SCF did not fully converge (best rung {}, exit {:?})",
                lr.rung_reached,
                lr.rung_outcomes.last().map(|o| o.exit)
            );
        }
        rung_config = ladder.get(lr.rung_reached).map(|r| r.config.clone());
        lr.result
    } else if matches!(
        route,
        ReferenceRoute::OpenShell | ReferenceRoute::Rohf | ReferenceRoute::GwOpenShell
    ) {
        // An open-shell molecule reaching here passed
        // `Config::validate_multiplicity`, so its kind has an open-shell
        // route (rimp2/oo-rimp2/pdep-rpa/gw/mp2-v/tda/tddft on task = "energy"); each
        // consumes a UHF reference (or, for rimp2, the ROHF one `[mp2]
        // reference` asks for). `solve_rhf` would refuse the molecule.
        // GW picks its own reference (`[gw] reference = "uhf" | "rohf"`); it
        // is solved once here and `run_gw` reuses it, so a UHF failure can
        // never end a run that asked for ROHF.
        if route == ReferenceRoute::GwOpenShell {
            gw_open_shell_reference(&cfg, &sys, &rhf_config)
                .map(|(r, _)| r)
                .map_err(CliError::msg)?
        } else {
            solve_open_shell_reference(method, &cfg, &sys, &rhf_config, route)?
        }
    } else if route == ReferenceRoute::DfGuess {
        // DF-guess two-stage SCF (see
        // `ferric_scf::ladder::solve_rhf_with_df_guess`), taken where
        // `decide_df_guess`, the ladder route's rule, runs it
        // (`ReferenceRoute::of`). Closed-shell only: open-shell (UHF/ROHF) df_guess is not
        // implemented, and open-shell molecules took the branch above (which
        // warns that the key is ignored there).
        let dfg = ferric_scf::ladder::solve_rhf_with_df_guess(
            ctx,
            mol,
            prep,
            op,
            bounds,
            &rhf_config,
            df_guess_aux.as_deref(),
        )
        .map_err(|e| {
            CliError::msg(format!(
                "SCF failed (DF-guess pre-stage or the exact stage after it): {e:?}"
            ))
        })?;
        print_df_guess_outcome(&dfg, df_guess_aux.as_deref(), jk_route.mode);
        let _ = dfg.df_energy; // diagnostic only; the exact-stage result is authoritative
        dfg.result
    } else if route == ReferenceRoute::DfIncrements {
        // Opt-in DF-corrected incremental Fock SCF (see
        // `ferric_scf::df_increments::solve_rhf_with_df_increments`).
        // Closed-shell only, for the same reason `df_guess` is above.
        let dfi = ferric_scf::df_increments::solve_rhf_with_df_increments(
            ctx,
            mol,
            prep,
            op,
            bounds,
            &rhf_config,
            df_increments_aux.as_deref(),
        )
        .map_err(|e| CliError::msg(format!("DF-increments SCF failed: {e:?}")))?;
        eprintln!(
            "[ferric] SCF: DF-increments via {} (DF-guess {} iters {}; DF-corrected inner loop {} iters {}; \
             {} exact cleanup iters; {} total exact Fock builds)",
            df_increments_aux.as_deref().unwrap_or(ferric_scf::ladder::DF_GUESS_DEFAULT_AUX),
            dfi.df_guess_iterations,
            if dfi.df_guess_converged { "converged" } else { "did not fully converge" },
            dfi.inner_iterations,
            if dfi.inner_converged { "converged" } else { "did not fully converge" },
            dfi.exact_cleanup_iterations,
            dfi.exact_builds,
        );
        if !dfi.result.converged {
            eprintln!(
                "warning: DF-increments SCF did not fully converge (exit {:?})",
                dfi.result.exit
            );
        }
        let _ = dfi.df_guess_energy; // diagnostic only; the final exact result is authoritative
        dfi.result
    } else {
        solve_rhf(ctx, mol, prep, op, bounds, &rhf_config)?
    };
    // Off the ladder the SCF is the reference of a post-SCF method, whose
    // number would look normal on orbitals that never settled: an error, as
    // the UHF/ROHF solvers and the Python drivers already make it. `rhf` and
    // `ksdft` report their own unconverged SCF (warning and certificate).
    let result = if route == ReferenceRoute::Ladder {
        result
    } else {
        converged_reference(result, method)?
    };
    // Written before the correlated stage, so a failure there keeps it.
    if let (Some(reference_io::ReferenceAction::Save { path, key }), Some((plan, identity))) =
        (&reference_action, reference_plan)
    {
        reference_io::save(path, key, &sys, identity, &plan, &result)?;
    }
    // The converged reference is the expensive state; make its log durable.
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.sync();
    }

    // Same-basis Hirshfeld proatom: neutral free-atom SCF densities in the
    // molecule's OWN basis and SCF settings, built lazily per call. Shared by
    // the Hirshfeld charges, the per-atom polarizability and the Python
    // `ferric.hirshfeld_charges` default. The TS and MBD volume ratios use
    // their own spherical free atoms (`MbdFreeAtomCache`).
    let proatom = ferric_scf::properties::scf_proatom_provider(ctx, &bs, op, &rhf_config);

    // `[dft] dispersion` is admitted only on a Kohn-Sham SCF (guarded above),
    // and the closed-shell KS route dispatches as "ksdft". Evaluated ONCE here
    // and shared by the printout and the terminal `run_end` record.
    let dispersion = if cfg.ks_functional().is_some() {
        dispersion_correction(&cfg, ctx, mol, &bs, op, &rhf_config, result.density_total())?
    } else {
        None
    };

    // The SCF certificate. Printed and logged only for the SCF kinds; a
    // post-SCF method's result is not the SCF's.
    let scf_cert_config = rung_config.as_ref().unwrap_or(&rhf_config);
    let scf_cert = scf_certificate_stamped(mol, &result, scf_cert_config, dispersion.as_ref());
    // The envelope warnings ride on the reference too, so a post-SCF
    // certificate carries them as `scf reference: ...` (`with_reference`).
    let scf_cert =
        ferric_scf::certificate::with_scf_envelope(scf_cert, mol, &result, scf_cert_config, &bs);
    // A read reference names its file, so a post-SCF certificate says where
    // its reference came from (`scf reference: read from ...`).
    let scf_cert = match reference_read.as_ref() {
        Some((_, provenance)) => scf_cert.with_route("reference", provenance.clone()),
        None => scf_cert,
    };

    // Evaluated before the dispatch, printed after the method's own output.
    let pol_report = polarization::evaluate(mol, prep, scf_cert_config, &result);

    let Some(Energy::OnReference(run)) = methods::entry(method).energy else {
        unreachable!("every other kind of energy returned above");
    };
    ferric_scf::incore_jk::lend_store(bounds);
    run(PostScf {
        cfg: &cfg,
        sys: &sys,
        bs: &bs,
        rhf_config: &rhf_config,
        budget_bytes,
        result: &result,
        cert: &scf_cert,
        dispersion: dispersion.as_ref(),
        proatom: &proatom,
    })?;
    polarization::report(pol_report);

    // Terminal record: the SCF result plus wall/cpu time and peak RSS.
    //
    // The energy reported here is the SCF energy, which for a post-SCF method
    // (MP2/RPA/CC/GW) is the REFERENCE, not the method's total -- and the
    // record says so via `energy_is`, rather than labelling a reference energy
    // as the run's answer. The method's OWN total goes in a separate `result`
    // record emitted by that method's branch.
    //
    // Methods not yet wired emit `result_unlogged` instead of nothing, so a
    // consumer can distinguish "this method does not log its result yet" from
    // "this run died before producing one". Keep `logs_result` of the method
    // table in step with the `rl.result(...)` call sites; a row that claims
    // one it does not have would claim coverage that does not exist.
    let entry = methods::entry(method);
    if !entry.is_scf() && !entry.logs_result {
        if let Some(rl) = ferric_scf::runlog::log() {
            rl.result_unlogged(method);
        }
    }
    if let Some(rl) = ferric_scf::runlog::log() {
        let mut extra = serde_json::json!({
            // The kind as written, like the `run_start` header (`method`
            // is the dispatch kind by now: `rhf` + functional reads
            // "ksdft" there).
            "method": cfg.method.kind,
            "task": task,
            // Iterations THIS run took: none when the reference was read.
            "scf_iterations": match &reference_read {
                // A read reference took none, unless the SCF continued from it.
                Some((record, _)) => record["continued_iterations"].as_u64().unwrap_or(0) as usize,
                None => result.iterations,
            },
            "energy_is": if entry.is_scf() { "total" } else { "scf_reference_only" },
        });
        // With a dispersion correction, `energy` is the corrected TOTAL (what
        // `energy_is: "total"` promises) and the SCF energy and the correction
        // are recorded alongside it. Without one, no key is added.
        let energy = match (&dispersion, extra.as_object_mut()) {
            (Some(d), Some(obj)) => {
                obj.insert("scf_energy".to_string(), serde_json::json!(result.energy));
                obj.insert("dispersion".to_string(), d.to_json());
                result.energy + d.energy
            }
            _ => result.energy,
        };
        if let (Some(f), Some(obj)) = (result.cosx_final, extra.as_object_mut()) {
            obj.insert("cosx_final_pass".to_string(), cosx_final_json(&f));
        }
        if let (Some(r), Some(obj)) = (result.rsh_lr, extra.as_object_mut()) {
            obj.insert("rsh_lr".to_string(), rsh_lr_json(&r));
        }
        // Precision provenance of the WHOLE run (every kernel, every caller:
        // the SCF, the method, and helpers such as SCS-MP2 or terfc RI-MP2
        // that carry no record of their own), and of the SCF alone
        // (`ScfResult::precision`). Both read
        // `{"precision": "f64", "counter_scope": "process", "kernels": []}`
        // for an all-f64 run.
        extra["precision"] = run_precision_json(&run_probe);
        extra["scf_precision"] = result.precision.to_json();
        add_scf_certificate(&mut extra, method, &scf_cert);
        if let Some((record, _)) = reference_read {
            extra["scf_reference"] = record;
        }
        rl.run_end(
            energy,
            result.converged,
            &format!("{:?}", result.exit),
            extra,
        );
    }
    Ok(())
}

/// The prepared system of a molecular run: `ecp` with its basis prepared
/// and its Coulomb Schwarz bounds built for `[scf] screening`, in `ctx`.
/// Exits (`error: ...`, status 1) on a basis error, then on a bad
/// `screening` value (`error: [scf] screening: ...`), then on a bounds
/// error: the order in which the run reported them before the system existed.
fn prepare_system(
    cfg: &Config,
    ecp: EcpMolecule<'_>,
    ctx: ParallelContext,
) -> Result<PreparedSystem, CliError> {
    use ferric_scf::screening::ScreeningKind;
    let screening = cfg.scf.screening.as_deref().map_or(
        Ok(ScreeningKind::default()),
        ScreeningKind::parse_config_str,
    );
    match screening {
        Ok(screening) => Ok(ecp.prepare(PrepareOptions { screening, ctx })?),
        Err(e) => {
            // Prepared (and dropped) only so a basis error is reported first.
            let _prepared = PreparedBasis::new(ecp.mol(), ecp.basis_set())?;
            Err(CliError::msg(format!("[scf] screening: {e}")))
        }
    }
}

/// The whole-run precision provenance record: every [`MixedKernel`] call
/// since `try_run()` started `probe`, whoever made it.
///
/// [`MixedKernel`]: ferric_core::gpu::MixedKernel
fn run_precision_json(probe: &ferric_core::gpu::provenance::PrecisionProbe) -> serde_json::Value {
    probe.finish(&ferric_core::gpu::MixedKernel::ALL).to_json()
}

/// Runs that return before `try_run()`'s terminal `run_end` (open-shell
/// UHF/UKS/ROHF/ROKS energies, `optimize`, `frequencies`, the double
/// hybrids) write the whole-run precision record as a `precision` note.
fn note_run_precision(probe: &ferric_core::gpu::provenance::PrecisionProbe) {
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note("precision", run_precision_json(probe));
    }
}

/// The record of a range-separated hybrid's long-range exchange route
/// (`ScfResult::rsh_lr`): the builder and the exact and cheap build counts.
fn rsh_lr_json(r: &ferric_scf::RshLrRecord) -> serde_json::Value {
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
fn print_rsh_lr(result: &ferric_scf::result::ScfResult) {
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
fn print_cosx_final(result: &ferric_scf::result::ScfResult) {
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
fn cosx_final_json(f: &ferric_scf::cosx_k::CosxFinalPass) -> serde_json::Value {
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

/// Resolve the molecule to solve, and the QM/MM system behind it if `[qmmm]`
/// is set.
///
/// Split out of `try_run` rather than inlined: `try_run`'s cyclomatic complexity is
/// already at the project ceiling, and the QM/MM branch added +8. The logic is
/// one decision -- QM region or plain molecule -- so it reads better alone.
fn resolve_geometry(
    cfg: &Config,
) -> Result<(Option<ferric_scf::qmmm::QmmmSystem>, Molecule), CliError> {
    // A `[qmmm]` MM region and an explicit `[external_potential]` are two
    // sources for the same field; combining them would double a contribution
    // silently.
    if cfg.qmmm.is_some() && cfg.external_potential.to_external_potential().is_some() {
        return Err(CliError::msg(
            "[qmmm] and [external_potential] both define an external field. \
             The QM/MM MM region IS an external potential, so combining them would \
             double a contribution silently. Remove one."
                .to_string(),
        ));
    }
    let Some(q) = cfg.qmmm.as_ref() else {
        let mol = Molecule::load_xyz_with_charge(
            &cfg.molecule.xyz,
            cfg.molecule.charge,
            cfg.molecule.multiplicity,
        )?;
        return Ok((None, mol));
    };
    let sys = q.to_system(cfg.molecule.charge, cfg.molecule.multiplicity)?;
    let mol = sys.to_qm_molecule();
    eprintln!(
        "[ferric] QM/MM: {} QM atoms, {} MM charges from {}",
        mol.atoms.len(),
        sys.mm_charge_positions().len(),
        q.pqr
    );
    Ok((Some(sys), mol))
}

/// `method.kind = "rhf"`. Extracted verbatim from the former `main()`
/// `"rhf" => { ... }` match arm.
/// The functional the SCF of `method` converges: a double hybrid converges
/// its own reference functional whatever `[dft] functional` says (see
/// `run_wb97x_l_v_arm` and `run_mp2_double_hybrid_arm`); every other kind uses
/// `rhf_config.xc`.
fn scf_functional<'a>(method: &str, rhf_config: &'a RhfConfig) -> Option<&'a str> {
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
fn energy_conv_advisory(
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

fn run_rhf(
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
fn scf_certificate_stamped(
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
fn report_lindep(result: &ferric_scf::result::ScfResult) {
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
fn add_scf_certificate(extra: &mut serde_json::Value, method: &str, cert: &Certificate) {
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
fn run_symmetric_rhf(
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
fn run_ksdft(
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

/// A `[dft] dispersion` correction evaluated at one geometry.
///
/// Computed ONCE per single point and shared by the printout and the JSON run
/// log, so the two can never disagree and MBD's free-atom SCFs never run twice.
struct DispersionCorrection {
    /// Model label as printed and logged: `"D3(BJ)"` or `"MBD@rsSCS"`.
    model: &'static str,
    /// The functional whose published parameters were used.
    params: String,
    /// Dispersion energy (Hartree), ADDED to the SCF energy.
    energy: f64,
    /// MBD@rsSCS only.
    mbd: Option<MbdDetails>,
}

/// What an MBD@rsSCS correction was evaluated with.
struct MbdDetails {
    /// The range-separation β.
    beta: f64,
    /// The Hirshfeld volume ratios v_A / v_A^free the TS inputs were scaled by.
    volume_ratios: Vec<f64>,
    /// The functional of the free atoms behind the ratios.
    free_atoms: String,
}

impl DispersionCorrection {
    /// The MBD@rsSCS result `r` at `beta` for the damping of `functional`, on
    /// the free atoms of `cache`.
    fn mbd(
        functional: String,
        beta: f64,
        r: ferric_rpa::dispersion::mbd_scf::MbdScfResult,
        cache: &ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache,
    ) -> Self {
        Self {
            model: "MBD@rsSCS",
            params: functional,
            energy: r.energy,
            mbd: Some(MbdDetails {
                beta,
                volume_ratios: r.volume_ratios,
                free_atoms: cache.functional().to_string(),
            }),
        }
    }

    /// The dispersion lines of an SCF printout: the uncorrected KS energy, the
    /// correction, and the corrected total on the `energy` line.
    fn print(&self, scf_energy: f64) {
        println!("  E(KS-DFT)  = {scf_energy:.10} Hartree");
        match &self.mbd {
            None => {
                println!(
                    "  E(D3BJ)    = {:+.10} Hartree [params: {}]",
                    self.energy, self.params
                );
                println!(
                    "  energy     = {:.10} Hartree (KS-DFT + D3(BJ), two-body)",
                    scf_energy + self.energy
                );
            }
            Some(m) => {
                println!(
                    "  E(MBD@rsSCS) = {:+.10} Hartree [beta: {}, functional: {}, free atoms: {}]",
                    self.energy, m.beta, self.params, m.free_atoms
                );
                println!(
                    "  energy     = {:.10} Hartree (KS-DFT + MBD@rsSCS)",
                    scf_energy + self.energy
                );
            }
        }
    }

    /// The `"dispersion"` object of the JSON run log.
    fn to_json(&self) -> serde_json::Value {
        let mut v = serde_json::json!({
            "model": self.model,
            "params": self.params,
            "energy": self.energy,
        });
        if let Some(m) = &self.mbd {
            v["beta"] = m.beta.into();
            v["volume_ratios"] = m.volume_ratios.clone().into();
            v["free_atoms"] = m.free_atoms.clone().into();
        }
        v
    }
}

/// The parsed `[dft] dispersion` request, if the key is set. A parse error
/// (unknown spelling, or a functional with no published parameters) is an
/// error.
fn dispersion_request(cfg: &Config) -> Result<Option<crate::config::DispersionRequest>, CliError> {
    let Some(spec) = cfg.dft.dispersion.as_deref() else {
        return Ok(None);
    };
    Ok(Some(crate::config::DispersionRequest::parse_config_str(
        spec,
        cfg.dft.functional.as_deref(),
    )?))
}

/// The `[dft] dispersion` correction at `mol`, if one was asked for, given the
/// converged SCF's spin-summed AO density (MBD@rsSCS takes its per-atom
/// polarizabilities from Hirshfeld volumes of it; D3(BJ) ignores it).
///
/// A failure is an error rather than letting the caller print an uncorrected
/// energy under a heading that claims a correction was applied.
fn dispersion_correction(
    cfg: &Config,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    density_total: &ndarray::Array2<f64>,
) -> Result<Option<DispersionCorrection>, CliError> {
    let Some(req) = dispersion_request(cfg)? else {
        return Ok(None);
    };
    let evaluated = match req {
        crate::config::DispersionRequest::D3Bj { functional } => {
            ferric_d3::d3bj_params_for_functional(&functional)
                .and_then(|params| ferric_d3::d3bj_energy_for_molecule(mol, &params))
                .map(|e| DispersionCorrection {
                    model: "D3(BJ)",
                    params: functional,
                    energy: e,
                    mbd: None,
                })
        }
        crate::config::DispersionRequest::Mbd { functional } => {
            match ferric_rpa::dispersion::mbd_rsscs::MbdRsscsConfig::for_functional(&functional) {
                Err(e) => Err(e),
                // A free-atom reference failure is its own error
                // (`mbd_free_atom_cache`), not a `[dft] dispersion:` one.
                Ok(mcfg) => {
                    let cache = mbd_free_atom_cache(ctx, mol, bs, op, rhf_config)?;
                    ferric_rpa::dispersion::mbd_scf::mbd_rsscs_for_density(
                        &cache,
                        mol,
                        bs,
                        density_total,
                        &mcfg,
                        false,
                    )
                    .map(|r| DispersionCorrection::mbd(functional, mcfg.beta, r, &cache))
                }
            }
        }
    };
    evaluated
        .map(Some)
        .map_err(|e| CliError::msg(format!("[dft] dispersion: {e}")))
}

/// A `[dft] dispersion` model resolved ONCE for a task that needs its energy
/// AND gradient at many geometries (`optimize`, `frequencies`).
///
/// The energy and the gradient come from the SAME resolved parameters, which
/// is the property that makes optimizing on (or differentiating) this surface
/// meaningful -- a mismatched pair describes no surface at all.
enum DispersionGradientModel {
    /// D3(BJ) with `functional`'s damping parameters (geometry only).
    D3Bj {
        functional: String,
        params: ferric_d3::D3Params,
    },
    /// MBD@rsSCS: the free-atom references are per element, so they are built
    /// once here, not at every geometry.
    Mbd {
        functional: String,
        cache: ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache,
        mcfg: ferric_rpa::dispersion::mbd_rsscs::MbdRsscsConfig,
    },
}

impl DispersionGradientModel {
    /// The correction and its exact analytic nuclear gradient (natoms, 3) at
    /// `mol`, given the SCF converged there. For MBD@rsSCS the gradient
    /// includes the orbital relaxation of the Hirshfeld volumes (Z-vector).
    fn evaluate(
        &self,
        ctx: &ParallelContext,
        mol: &Molecule,
        bs: &BasisSet,
        op: Operator,
        rhf_config: &RhfConfig,
        scf: &ferric_scf::result::ScfResult,
    ) -> Result<(DispersionCorrection, ndarray::Array2<f64>), ferric_core::FerricError> {
        match self {
            DispersionGradientModel::D3Bj { functional, params } => {
                let e = ferric_d3::d3bj_energy_for_molecule(mol, params)?;
                let g = ferric_d3::d3bj_gradient_for_molecule(mol, params)?;
                let mut arr = ndarray::Array2::<f64>::zeros((g.len(), 3));
                for (k, row) in g.iter().enumerate() {
                    for a in 0..3 {
                        arr[[k, a]] = row[a];
                    }
                }
                let c = DispersionCorrection {
                    model: "D3(BJ)",
                    params: functional.clone(),
                    energy: e,
                    mbd: None,
                };
                Ok((c, arr))
            }
            DispersionGradientModel::Mbd {
                functional,
                cache,
                mcfg,
            } => {
                let mut r = ferric_rpa::dispersion::mbd_scf::mbd_rsscs_for_scf(
                    ctx, cache, mol, bs, op, rhf_config, scf, mcfg,
                )?;
                let g = r.gradient.take().ok_or_else(|| {
                    ferric_core::FerricError::General(
                        "MBD@rsSCS returned no gradient although one was requested".to_string(),
                    )
                })?;
                let c = DispersionCorrection::mbd(functional.clone(), mcfg.beta, r, cache);
                Ok((c, g))
            }
        }
    }
}

/// The `[dft] dispersion` model for a gradient-consuming `task`, if the key is
/// set. Every failure is an error before any molecular SCF: an unknown functional,
/// or (MBD@rsSCS) a configuration whose exact gradient is unavailable, which
/// would otherwise fail after the first SCF.
#[allow(clippy::too_many_arguments)]
fn dispersion_gradient_model(
    cfg: &Config,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    task: &str,
    spin: ferric_scf::Spin,
) -> Result<Option<DispersionGradientModel>, CliError> {
    let Some(req) = dispersion_request(cfg)? else {
        return Ok(None);
    };
    match req {
        crate::config::DispersionRequest::D3Bj { functional } => {
            let params = ferric_d3::d3bj_params_for_functional(&functional)?;
            Ok(Some(DispersionGradientModel::D3Bj { functional, params }))
        }
        crate::config::DispersionRequest::Mbd { functional } => {
            let mcfg =
                ferric_rpa::dispersion::mbd_rsscs::MbdRsscsConfig::for_functional(&functional)?;
            // The gradient's orbital-relaxation (Z-vector) term must be
            // available, or the run would fail after the first SCF.
            let unsupported = match spin {
                ferric_scf::Spin::Restricted => {
                    ferric_scf::zvector_ks::unsupported_reason(rhf_config)
                }
                ferric_scf::Spin::Unrestricted => {
                    ferric_scf::zvector_ks::unsupported_reason_unrestricted(rhf_config)
                }
                ferric_scf::Spin::RestrictedOpen => {
                    ferric_scf::zvector_ks::unsupported_reason_roks(rhf_config)
                }
            };
            if let Some(r) = unsupported {
                return Err(CliError::msg(format!(
                    "[dft] dispersion = \"mbd\" with method.task = \"{task}\": \
                     the exact MBD@rsSCS gradient is not available: {r}"
                )));
            }
            let cache = mbd_free_atom_cache(ctx, mol, bs, op, rhf_config)?;
            Ok(Some(DispersionGradientModel::Mbd {
                functional,
                cache,
                mcfg,
            }))
        }
    }
}

/// The per-element free-atom data (Hirshfeld proatoms and live-SCF free-atom
/// volumes) MBD@rsSCS needs, built once per run. Its free-atom SCFs are
/// internal sub-solves, logged as such rather than as the run's SCF.
fn mbd_free_atom_cache(
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
) -> Result<ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache, CliError> {
    let _sub = ferric_scf::runlog::SubSolveScope::enter();
    ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache::build(ctx, mol, bs, op, rhf_config)
        .map_err(|e| CliError::msg(format!("MBD@rsSCS free-atom reference failed: {e}")))
}

/// The energy line(s) of an SCF printout (RKS, UKS, ROKS, or plain HF).
///
/// Dispersion is added only if `[dft] dispersion` asked for it, which `try_run()`
/// admits only on a Kohn-Sham SCF. With the key absent the output is
/// byte-identical to before the key existed: one "energy" line and no
/// dispersion line at all.
fn print_scf_energy(energy: f64, dispersion: Option<&DispersionCorrection>) {
    match dispersion {
        None => println!("  energy     = {energy:.10} Hartree"),
        Some(d) => d.print(energy),
    }
}

/// Runs that return before `try_run()`'s terminal `run_end` record (open-shell
/// UKS/ROKS energies, `task = "frequencies"`) log a dispersion correction as
/// its own `dispersion` record: the SCF energy, the corrected total, and the
/// model, at the run's input geometry.
fn log_scf_dispersion(scf_energy: f64, dispersion: Option<&DispersionCorrection>) {
    if let (Some(d), Some(rl)) = (dispersion, ferric_scf::runlog::log()) {
        rl.note(
            "dispersion",
            serde_json::json!({
                "scf_energy": scf_energy,
                "energy": scf_energy + d.energy,
                "dispersion": d.to_json(),
            }),
        );
    }
}

/// Print the `[ferric] SCF J/K:` line for an SCF about to run with `scf`.
///
/// The line states the route the solver resolves
/// (`ferric_scf::resolve_jk_route`, the decision every SCF solver builds
/// from), so it cannot drift from what runs. An unparseable
/// functional name is reported by the SCF itself and counts as HF exchange
/// here.
fn log_jk_path(scf: &RhfConfig) {
    let exchange = ferric_scf::JkExchange::from_config(scf);
    // A cosx + named df_k_aux conflict is refused by the SCF right after this
    // line; describe the request as written until then.
    let Ok(route) = ferric_scf::resolve_jk_route(scf, exchange) else {
        eprintln!(
            "[ferric] SCF J/K: {}",
            config::describe_jk_path(
                scf.df_j_aux
                    .as_ref()
                    .map(ferric_scf::options::AuxBasis::label),
                scf.df_k_aux
                    .as_ref()
                    .map(ferric_scf::options::AuxBasis::label),
                exchange.k_consumed()
            )
        );
        return;
    };
    let (exchange_used, rsh) = (route.k_consumed, route.omega > 0.0);
    let df_j = route.j_aux.as_ref().map(ferric_scf::FitBasis::label);
    if scf.k_builder == Some(ferric_scf::options::KBuilderKind::Cosx) && exchange_used && !rsh {
        let j = df_j.filter(|s| !s.is_empty()).map_or_else(
            || "exact J (four-centre)".to_string(),
            |a| format!("RI-J via {a}"),
        );
        let g = &scf.cosx.grid;
        let prune = g
            .prune
            .map_or("flat".to_string(), |p| format!("{p:?}").to_lowercase());
        let fin = scf
            .cosx
            .final_grid
            .as_ref()
            .map_or("no final pass".to_string(), |f| {
                let fp = f
                    .prune
                    .map_or("flat".to_string(), |p| format!("{p:?}").to_lowercase());
                format!("final pass on ({}, {}, {fp})", f.n_radial, f.n_angular)
            });
        let tag = if j.starts_with("RI-J") {
            " (RIJCOSX)"
        } else {
            ""
        };
        eprintln!(
            "[ferric] SCF J/K: {j}, COSX K{tag}; COSX grid ({}, {}, {prune}), {fin}",
            g.n_radial, g.n_angular
        );
        return;
    }
    let df_k = route
        .k_aux
        .as_ref()
        .map(ferric_scf::FitBasis::label)
        .or(route.rsh_pair.as_ref().map(|(a, _)| a.label()));
    eprintln!(
        "[ferric] SCF J/K: {}",
        config::describe_jk_path(df_j, df_k, exchange_used)
    );
}

/// How the shared reference SCF of `try_run` is converged: one place decides,
/// so the solve and the `[scf] save_reference`/`read_reference` identity
/// cannot disagree about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReferenceRoute {
    /// `rhf`/`ksdft`: the convergence ladder.
    Ladder,
    /// Open-shell `gw`: UHF or ROHF per `[gw] reference`.
    GwOpenShell,
    /// Open-shell `rimp2` with `[mp2] reference = "rohf"`: `solve_rohf`.
    Rohf,
    /// Any other open-shell kind: `solve_uhf`.
    OpenShell,
    /// Closed shell, the DF-guess pre-stage runs ([`decide_df_guess`]).
    DfGuess,
    /// Closed shell, `[scf] df_increments`.
    DfIncrements,
    /// Closed shell: plain `solve_rhf`.
    Plain,
}

impl ReferenceRoute {
    /// `df_guess` decides the closed-shell pre-stage ([`decide_df_guess`] on
    /// the reference config); it is called only on that route, whose
    /// explicit `df_guess = true` that cannot apply is its error.
    fn of(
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
    fn plan<'a>(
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
fn check_cuest_route(cfg: &Config, task: &str, kind: &str) -> Result<(), CliError> {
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
fn report_cuest_run(run: ferric_scf::cuest_route::BackendRun) -> ferric_scf::result::ScfResult {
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
fn solve_open_shell_reference(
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
fn converged_reference(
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

/// A local (amplitude-threshold) run's model, as every printout and run-log
/// record of `rimp2`/`drpa`/`linlccd` states it.
struct LocalPrint {
    eps: f64,
    maps: ferric_mp2::certificate::LocalMaps,
    keep_fraction: f64,
    integral_direct: bool,
}

/// The first line of a `rimp2`/`drpa`/`linlccd` result block: the method
/// and its model, `"<method> (exact)"` or `"<method> (local: amplitude
/// threshold, eps = <eps>; kept <x>% of amplitudes)"`. The threshold is part
/// of the model, so a local number never prints without it. A `switch_ratio`
/// other than the default follows it.
fn model_label(method: &str, local: Option<&LocalPrint>) -> String {
    match local {
        None => format!("{method} (exact)"),
        Some(l) => format!(
            "{method} (local: amplitude threshold{}, eps = {:.1e}{}; kept {:.2}% of amplitudes)",
            if l.integral_direct {
                ", integral-direct"
            } else {
                ""
            },
            l.eps,
            if l.maps.switch_ratio == ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT {
                String::new()
            } else {
                format!(", switch_ratio = {}", l.maps.switch_ratio)
            },
            100.0 * l.keep_fraction
        ),
    }
}

/// The run-log `local` component of a `rimp2`/`drpa`/`linlccd` result:
/// `null` for the exact method, else the scheme, threshold, the maps beside it
/// (`LocalMaps::fields`), kept fraction and whether the integral-direct path ran.
fn local_json(local: Option<&LocalPrint>) -> serde_json::Value {
    match local {
        None => serde_json::Value::Null,
        Some(l) => {
            let mut j = local_maps_json(l.eps, &l.maps);
            j["keep_fraction"] = serde_json::json!(l.keep_fraction);
            j["integral_direct"] = serde_json::json!(l.integral_direct);
            j
        }
    }
}

/// The scheme, `eps` and the maps of a local run.
fn local_maps_json(eps: f64, maps: &ferric_mp2::certificate::LocalMaps) -> serde_json::Value {
    let mut j = serde_json::json!({
        "scheme": config::LocalScheme::AmplitudeThreshold.as_str(),
        "eps": eps,
    });
    for (k, v) in maps.fields() {
        j[k] = serde_json::json!(v);
    }
    j
}

/// A certificate value as JSON (non-finite floats become `null`, as
/// serde_json does for any NaN).
fn cert_value_json(v: &ferric_mp2::lmp2_certificate::CertValue) -> serde_json::Value {
    use ferric_mp2::lmp2_certificate::CertValue as V;
    match v {
        V::Null => serde_json::Value::Null,
        V::Bool(b) => serde_json::json!(b),
        V::Usize(n) => serde_json::json!(n),
        V::F64(x) => serde_json::json!(x),
        V::Str(s) => serde_json::json!(s),
        V::StrList(l) => serde_json::json!(l),
        V::Map(m) => serde_json::Value::Object(
            m.iter()
                .map(|(k, x)| (k.to_string(), cert_value_json(x)))
                .collect(),
        ),
    }
}

/// The run-log `local` component of an amplitude-threshold LMP2 result:
/// [`local_json`] plus every certificate field
/// ([`ferric_mp2::lmp2_certificate::Lmp2Certificate::fields`]) and the
/// build that produced the number (`build_commit`, `build_dirty`: `null`
/// when unknown).
fn lmp2_local_json(
    local: &LocalPrint,
    cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate,
) -> serde_json::Value {
    let mut j = local_json(Some(local));
    if let Some(obj) = j.as_object_mut() {
        for (k, v) in cert.fields() {
            obj.insert(k.to_string(), cert_value_json(&v));
        }
        obj.insert(
            "build_commit".to_string(),
            serde_json::json!(ferric_build_info::COMMIT),
        );
        obj.insert(
            "build_dirty".to_string(),
            serde_json::json!(ferric_build_info::DIRTY),
        );
    }
    j
}

/// [`lmp2_local_json`] plus the virtual-space build report
/// (`ferric_mp2::vvhv_local::VirtualSpaceReport::fields`).
fn lmp2_local_json_with_vs(
    local: &LocalPrint,
    cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate,
    r: &ferric_mp2::lmp2_amplitude::AmplitudeLmp2Result,
) -> serde_json::Value {
    let mut j = lmp2_local_json(local, cert);
    if let Some(obj) = j.as_object_mut() {
        for (k, v) in r.virtual_space.fields(&r.timings) {
            obj.insert(k.to_string(), cert_value_json(&v));
        }
        let lb = &r.lambda_boys;
        for (k, v) in [
            ("localization", serde_json::json!(lb.localization.name())),
            ("lambda_boys", serde_json::json!(lb.lambda)),
            ("lambda_boys_sweeps", serde_json::json!(lb.sweeps)),
            (
                "lambda_boys_newton_iters",
                serde_json::json!(lb.newton_iters),
            ),
            ("lambda_boys_max_grad", serde_json::json!(lb.max_grad)),
            ("lambda_boys_newton_step", serde_json::json!(lb.newton_step)),
            ("lambda_boys_t_s", serde_json::json!(lb.t_s)),
            (
                "boys_maximum_unconfirmed",
                serde_json::json!(lb.maximum_unconfirmed),
            ),
        ] {
            obj.insert(k.to_string(), v);
        }
    }
    j
}

/// The log's name for occupieds localized without the λ-Boys weight.
fn unweighted_localization(scheme: ferric_mo::localize::OccupiedScheme) -> String {
    if scheme == Default::default() {
        "Boys (lambda_boys = 0)".to_string()
    } else {
        format!("{} (localization)", scheme.name())
    }
}

/// The printout's occupied-localization line: plain Boys at λ = 0, else λ,
/// Jacobi sweeps, Newton iterations, final gradient, last Newton step and
/// wall time of the λ-Boys stage.
fn lambda_boys_line(lb: &ferric_mo::boys::LambdaBoysReport) -> String {
    if lb.lambda == 0.0 {
        unweighted_localization(lb.localization)
    } else {
        format!(
            "lambda-Boys, lambda_boys = {} ({} sweeps + {} Newton, max |grad| {:.1e}, \
             step {:.1e}, {:.2} s)",
            lb.lambda, lb.sweeps, lb.newton_iters, lb.max_grad, lb.newton_step, lb.t_s
        )
    }
}

/// The model certificate of an LMP2 run, with the integral-direct stage-5
/// counters when `maps` carries the direct stats.
fn lmp2_certificate<T>(
    lcfg: &ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config,
    dcfg: Option<&ferric_mp2::lmp2_direct::DirectConfig>,
    r: &ferric_mp2::lmp2_amplitude::AmplitudeLmp2Result,
    maps: &Option<(T, ferric_mp2::lmp2_direct::DirectStats)>,
    mol: &Molecule,
    bs: &BasisSet,
    op: &Operator,
) -> ferric_mp2::lmp2_certificate::Lmp2Certificate {
    let shape = ferric_mp2::lmp2_certificate::SystemShape::new(mol, bs);
    ferric_mp2::lmp2_certificate::Lmp2Certificate::new(lcfg, dcfg, r, &shape, op)
        .with_direct_stats(maps.as_ref().map(|m| &m.1))
}

/// The run-log `timings` component of an amplitude-threshold LMP2 result:
/// every [`ferric_mp2::lmp2_amplitude::StageTimings`] field (seconds), plus
/// `"direct"`: every [`ferric_mp2::lmp2_direct::DirectStats`] field (seconds
/// and counts) on the integral-direct path, `null` on the in-core one. Keys
/// are the Rust field names. Wall-clock: NOT reproducible, so no test may
/// compare it bitwise. A NaN (the eval/scatter split when
/// `split_eri3_timers` is off) is logged as `null`. Exact runs log
/// `"timings": null`, as they log `"local": null`.
///
/// Both structs are destructured exhaustively, so a new field is a compile
/// error here rather than a silently unlogged timer.
fn lmp2_timings_json(
    t: &ferric_mp2::lmp2_amplitude::StageTimings,
    direct: Option<&ferric_mp2::lmp2_direct::DirectStats>,
) -> serde_json::Value {
    let ferric_mp2::lmp2_amplitude::StageTimings {
        t_spaces_s,
        t_loc_s: stage_t_loc_s,
        t_assembly_s,
        t_solve_s,
        t_reference_s,
    } = t;
    let direct = direct.map_or(serde_json::Value::Null, |d| {
        let ferric_mp2::lmp2_direct::DirectStats {
            strip_rows_mean,
            strip_rows_max,
            strip_cols_mean,
            strip_cols_max,
            strip_bytes_total,
            n_strips_built,
            strip_exchange_bytes,
            strip_exchange_rounds,
            t_strip_exchange_s,
            n_eri3_shell_triples,
            n_eri3_skipped,
            n_metric_shell_pairs,
            virt_cand_mean,
            virt_cand_max,
            t_maps_s,
            t_eri3_s,
            t_eri3_fill_thread_s,
            t_eri3_eval_thread_s,
            t_eri3_scatter_thread_s,
            t_eri3_transform_thread_s,
            t_eri3_setup_s,
            n_eri3_slabs,
            transform_flops,
            transform_flops_own_support,
            n_eri3_integrals,
            n_eri3_null_blocks,
            aux_major_task_bytes_max,
            aux_major_concurrency,
            aux_major_in_flight_peak,
            aux_major_coeff_bytes,
            n_batches,
            batch_work_max_s,
            batch_work_mean_s,
            t_metric_s,
            t_pairs_s,
            n_pairs_here,
            n_fit_solves,
            fit_bytes,
            fits_kept,
            t_loc_s,
            memory,
            pair_scratch_bytes_max,
            n_pair_waves,
            pair_products_at_once,
            n_strip_passes,
            strips_on_disk,
            eri3_slab_bytes_max,
            pair_fit_s,
            pair_skip,
            n_pair_skip_bounded,
            n_pairs_proved_empty,
            n_pairs_empty,
            t_pair_skip_s,
            pair_skip_audit_n,
            pair_skip_audit_max_ratio,
            pair_skip_audit_gate_max_ratio,
            pair_skip_audit_violations,
        } = d;
        let mut out = serde_json::json!({
            "strip_rows_mean": strip_rows_mean,
            "strip_rows_max": strip_rows_max,
            "strip_cols_mean": strip_cols_mean,
            "strip_cols_max": strip_cols_max,
            "strip_bytes_total": strip_bytes_total,
            "n_strips_built": n_strips_built,
            "n_eri3_shell_triples": n_eri3_shell_triples,
            "n_eri3_skipped": n_eri3_skipped,
            "n_metric_shell_pairs": n_metric_shell_pairs,
            "virt_cand_mean": virt_cand_mean,
            "virt_cand_max": virt_cand_max,
            "t_maps_s": t_maps_s,
            "t_eri3_s": t_eri3_s,
            "t_eri3_fill_thread_s": t_eri3_fill_thread_s,
            "t_eri3_eval_thread_s": t_eri3_eval_thread_s,
            "t_eri3_scatter_thread_s": t_eri3_scatter_thread_s,
            "t_eri3_transform_thread_s": t_eri3_transform_thread_s,
            "t_eri3_setup_s": t_eri3_setup_s,
            "n_eri3_slabs": n_eri3_slabs,
            "transform_flops": transform_flops,
            "transform_flops_own_support": transform_flops_own_support,
            "n_eri3_integrals": n_eri3_integrals,
            "n_eri3_null_blocks": n_eri3_null_blocks,
            "aux_major_task_bytes_max": aux_major_task_bytes_max,
            "aux_major_concurrency": aux_major_concurrency,
            "aux_major_in_flight_peak": aux_major_in_flight_peak,
            "aux_major_coeff_bytes": aux_major_coeff_bytes,
            "n_batches": n_batches,
            "batch_work_max_s": batch_work_max_s,
            "batch_work_mean_s": batch_work_mean_s,
            "t_metric_s": t_metric_s,
            "t_pairs_s": t_pairs_s,
            "n_pairs_here": n_pairs_here,
            "n_fit_solves": n_fit_solves,
            "fit_bytes": fit_bytes,
            "fits_kept": fits_kept,
            "t_loc_s": t_loc_s,
        });
        // A second object: one json! literal this long hits the macro
        // recursion limit.
        let gate = serde_json::json!({
            "strip_exchange_bytes": strip_exchange_bytes,
            "strip_exchange_rounds": strip_exchange_rounds,
            "t_strip_exchange_s": t_strip_exchange_s,
            "pair_scratch_bytes_max": pair_scratch_bytes_max,
            "n_pair_waves": n_pair_waves,
            "pair_products_at_once": pair_products_at_once,
            "n_strip_passes": n_strip_passes,
            "strips_on_disk": strips_on_disk,
            "eri3_slab_bytes_max": eri3_slab_bytes_max,
            "pair_fit_s": pair_fit_s,
            "memory_strips_bytes": memory.strips_bytes,
            "memory_metric_bytes": memory.metric_bytes,
            "memory_stage3_scratch_bytes": memory.stage3_scratch_bytes,
            "memory_pair_block_bytes": memory.pair_block_bytes,
            "memory_pcg_vector_bytes": memory.pcg_vector_bytes,
            "memory_exact": memory.exact,
            "memory_resident_peak_bytes": memory.resident_peak(),
        });
        let skip = serde_json::json!({
            "pair_skip": pair_skip.as_config_str(),
            "n_pair_skip_bounded": n_pair_skip_bounded,
            "n_pairs_proved_empty": n_pairs_proved_empty,
            "n_pairs_empty": n_pairs_empty,
            "t_pair_skip_s": t_pair_skip_s,
            "pair_skip_audit_n": pair_skip_audit_n,
            "pair_skip_audit_max_ratio": pair_skip_audit_max_ratio,
            "pair_skip_audit_gate_max_ratio": pair_skip_audit_gate_max_ratio,
            "pair_skip_audit_violations": pair_skip_audit_violations,
        });
        for extra in [gate, skip] {
            if let (Some(o), serde_json::Value::Object(g)) = (out.as_object_mut(), extra) {
                o.extend(g);
            }
        }
        out
    });
    serde_json::json!({
        "t_spaces_s": t_spaces_s,
        "t_loc_s": stage_t_loc_s,
        "t_assembly_s": t_assembly_s,
        "t_solve_s": t_solve_s,
        "t_reference_s": t_reference_s,
        "direct": direct,
    })
}

/// The exact-reference lines of a local run's printout.
///
/// `e_ref` is `None` when the (opt-in, `[local] reference = true`) reference
/// was not computed: the output then SAYS so, instead of printing the
/// library's NaN sentinel and a NaN difference. `ref_label` names the
/// reference line, `err_label` the difference line; `err_note` is its
/// parenthetical.
fn local_reference_lines(
    e_corr: f64,
    e_ref: Option<f64>,
    ref_label: &str,
    err_label: &str,
    err_note: &str,
) -> Vec<String> {
    match e_ref {
        Some(e_ref) => vec![
            format!("  {ref_label:<22}= {e_ref:.10} Ha"),
            format!("  {err_label:<22}= {:+.3e} Ha ({err_note})", e_corr - e_ref),
        ],
        None => vec![format!(
            "  {ref_label:<22}= not computed (opt-in: set [local] reference = true)"
        )],
    }
}

/// The local-MP2 certificate lines of the CLI printout: validation grade,
/// ε trust, the memory of the PCG, and every out-of-range warning.
fn print_lmp2_certificate(cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate) {
    println!("  validation            = {}", cert.validation_grade);
    println!("  eps trust             = {}", cert.eps_trust);
    println!(
        "  PCG matvec plan       = {:.3} GB ({} matvec; {:.3} GB resident beside it)",
        cert.solve_plan_bytes as f64 / 1e9,
        cert.matvec_path,
        cert.solve_resident_bytes as f64 / 1e9
    );
    println!(
        "  PCG tolerance         = {:.0e} ({}{}), true relres {:.2e}, solver-error bound {:.2e} Ha",
        cert.cg_rtol,
        cert.cg_rtol_source,
        if cert.cg_tightened { ", tightened" } else { "" },
        cert.cg_true_relres,
        cert.cg_energy_error_bound
    );
    for w in &cert.warnings {
        println!("  out of validated range: {w}");
    }
    for w in &cert.solver_warnings {
        println!("  PCG solver warning: {w}");
    }
    for line in mask_certificate_report(cert) {
        println!("{line}");
    }
}

/// The printout of a requested mask certificate: its lines, or why it was not
/// computed; empty when it was not requested.
fn mask_certificate_report(cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate) -> Vec<String> {
    let missing = &cert.mask_certificate_not_computed;
    let missing = missing
        .iter()
        .map(|why| format!("  mask certificate      = {why}"));
    let computed = cert
        .mask_certificate
        .iter()
        .flat_map(mask_certificate_lines);
    computed.chain(missing).collect()
}

/// `x` printed by `fmt` (nearest) and moved one `unit` of the last printed
/// digit outward when that rounded inward: the printed number is `>= x` for
/// `up`, `<= x` otherwise. `unit` reads the printed text, whose exponent sets
/// the last digit in `e` notation.
fn round_outward(
    x: f64,
    up: bool,
    fmt: impl Fn(f64) -> String,
    unit: impl Fn(&str) -> f64,
) -> String {
    let text = fmt(x);
    let shown: f64 = text.parse().unwrap_or(f64::NAN);
    if up && shown < x {
        fmt(shown + unit(&text))
    } else if !up && shown > x {
        fmt(shown - unit(&text))
    } else {
        text
    }
}

/// [`round_outward`] in `e` notation with `digits` decimals.
fn sci_outward(x: f64, digits: usize, up: bool) -> String {
    round_outward(
        x,
        up,
        |v| format!("{v:.digits$e}"),
        |text| {
            let exp = text.split_once('e').map_or("0", |(_, e)| e);
            format!("1e{}", exp.parse::<i32>().unwrap_or(0) - digits as i32)
                .parse()
                .unwrap_or(0.0)
        },
    )
}

/// [`round_outward`] with ten decimals (energies, Ha).
fn energy_outward(x: f64, up: bool) -> String {
    round_outward(x, up, |v| format!("{v:.10}"), |_| 1e-10)
}

/// The printout lines of a Hylleraas mask certificate: the bounds and the
/// interval on the unmasked energy (rounded outward), the corrected energy,
/// the near set and the cost, and what the interval does and does not cover.
fn mask_certificate_lines(m: &ferric_mp2::lmp2_mask_certificate::MaskCertificate) -> Vec<String> {
    vec![
        format!(
            "  mask certificate      = error in [{}, {}] Ha, estimate {:.3e} Ha",
            sci_outward(m.lower_bound, 3, false),
            sci_outward(m.upper_bound, 3, true),
            m.error_estimate
        ),
        format!(
            "  unmasked E_corr*      = [{}, {}] Ha; E_corr - estimate = {:.10} Ha",
            energy_outward(m.e_corr_interval[0], false),
            energy_outward(m.e_corr_interval[1], true),
            m.e_corr_corrected
        ),
        format!(
            "  certificate cost      = {:.3} s; near set {} of {} dropped ({} kept); \
             near/far bound {}/{} Ha",
            m.t_s,
            m.n_near,
            m.n_near + m.n_far,
            m.n_kept,
            sci_outward(m.near_upper, 2, true),
            sci_outward(m.far_upper, 2, true)
        ),
        format!(
            "  certificate bounds    = {}",
            ferric_mp2::lmp2_mask_certificate::SCOPE
        ),
    ]
}

/// `method.kind = "rimp2"` with `[local] scheme = "amplitude-threshold"`:
/// amplitude-threshold local MP2 (`ferric_mp2::lmp2_amplitude`, WSHG23
/// single-threshold; closed-shell), or with `integral_direct = true` the
/// integral-direct local MP2 (`ferric_mp2::lmp2_direct`), which never forms
/// the global 3-index tensor and prints every locality map it used.
///
/// ε = 0 reproduces the exact RI-MP2 (library anchor <= 1e-9); a finite ε
/// carries a one-sided, ~linear-in-ε truncation error. The canonical RI-MP2
/// reference and the error against it are printed only with `[local]
/// reference = true` (OPT-IN: it is a full N^5 canonical RI-MP2 over the
/// global 3-index tensor -- the object the integral-direct path exists to
/// avoid). The direct path is described in
/// `book/src/13-local-mp2/02-integral-direct.md`.
///
/// `op` is the correlation operator: the system's Coulomb operator for
/// `rimp2`, the attenuated one for `att-rimp2` (`run_att_rimp2_local`).
#[allow(clippy::too_many_arguments)]
fn run_rimp2_local(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    model: &config::LocalModel,
    op: Operator,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let mol = sys.mol();
    use ferric_mp2::lmp2_amplitude::amplitude_lmp2_on;
    use ferric_mp2::lmp2_direct::amplitude_lmp2_direct_on;
    require_restricted(result, "rimp2")?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let eps = model.eps[0];
    let want_ref = model.reference;
    let (lcfg, dcfg) = model.rimp2_configs(cfg.mp2.frozen_core.resolve(mol), budget_bytes);
    let (r, maps) = match (&model.direct, &dcfg) {
        (Some(d), Some(dc)) => {
            let (r, st) = amplitude_lmp2_direct_on(&dfbs, op, result, &lcfg, dc)?;
            (r, Some((d, st)))
        }
        _ => (amplitude_lmp2_on(&dfbs, op, result, &lcfg)?, None),
    };
    let cert = lmp2_certificate(&lcfg, dcfg.as_ref(), &r, &maps, mol, bs, &op);
    let local = LocalPrint {
        eps,
        maps: model.maps(),
        keep_fraction: r.keep_fraction,
        integral_direct: model.direct.is_some(),
    };
    println!("{}", model_label("MP2", Some(&local)));
    print_lmp2_certificate(&cert);
    println!(
        "  occupied localization = {}",
        lambda_boys_line(&r.lambda_boys)
    );
    println!("  basis / aux           = {} / {aux_name}", bs.name);
    if cfg.method.kind == "att-rimp2" {
        // Name the correlation operator: a local number from the attenuated
        // MP2 must not read like the Coulomb one. Bohr units, as the operator
        // carries them (r0 in `distance`, omega in Bohr^-1).
        println!(
            "  correlation operator  = {:?} (r0 = {:.4} Bohr, omega = {:.5} Bohr^-1, \
             r0*omega = {:.4}); SCF reference is full Coulomb",
            op.kind,
            op.distance,
            op.omega,
            op.distance * op.omega
        );
    }
    if let Some((d, _)) = &maps {
        println!(
            "  locality maps         = r_aux {} Bohr, r_virt {} Bohr, ao_tail {:.0e}, \
             schwarz_skip {:.0e}, eri3_pass {}, batch_merge {}, gate_cal {}, virt_schwarz_kappa {}, \
             pair_skip {}, exact_gate {}",
            d.aux_radius,
            d.virt_radius,
            d.ao_tail,
            d.schwarz_skip,
            d.eri3_pass.as_config_str(),
            d.batch_merge,
            d.gate_cal.map_or("off".to_string(), |c| format!("{c}")),
            d.virt_schwarz_kappa
                .map_or("off".to_string(), |k| format!("{k}")),
            d.pair_skip.as_config_str(),
            d.exact_gate,
        );
    }
    println!(
        "  Fock screen           = {}",
        model
            .fock_screen
            .map_or("off (plain amplitude mask)".to_string(), |k| format!(
                "kappa {k} (in-core and integral-direct default)"
            ))
    );
    println!("  RHF energy            = {:.10} Ha", result.energy);
    println!("  E_corr(local MP2)     = {:.10} Ha", r.e_corr);
    let e_ref = want_ref.then_some(r.e_corr_canonical_ri);
    let (err_label, err_note) = if maps.is_some() {
        ("total error", "eps truncation + locality maps")
    } else {
        ("threshold error", "one-sided; ~linear in eps")
    };
    for line in local_reference_lines(r.e_corr, e_ref, "E_corr(canonical RI)", err_label, err_note)
    {
        println!("{line}");
    }
    println!("  total energy          = {:.10} Ha", r.e_total);
    let mut unified = ferric_mp2::certificate::local_rimp2_certificate(&cert, scf_cert);
    if op.kind != ferric_integrals::operator::OperatorKind::Coulomb {
        unified =
            unified.with_approximation("operator", ferric_scf::certificate::operator_label(&op));
    }
    match &maps {
        None => println!(
            "  keep {:.4}  pairs {:.3}  dom(mean/max) {:.1}/{}  cg {}",
            r.keep_fraction, r.pair_fraction, r.dom_mean, r.dom_max, r.cg_iterations
        ),
        Some((_, st)) => {
            println!(
                "  keep {:.4}  pairs {:.3}  gated {}  dom(mean/max) {:.1}/{}  \
                 cand(mean/max) {:.1}/{}  cg {}",
                r.keep_fraction,
                r.pair_fraction,
                r.n_pairs_gated,
                r.dom_mean,
                r.dom_max,
                st.virt_cand_mean,
                st.virt_cand_max,
                r.cg_iterations
            );
            println!(
                "  strips rows {:.0}/{} cols {:.0}/{}  eri3 {:.1}M evald / {:.1}M skipped  \
                 t spaces/loc/maps/eri3/metric/pairs/solve \
                 {:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{:.2} s",
                st.strip_rows_mean,
                st.strip_rows_max,
                st.strip_cols_mean,
                st.strip_cols_max,
                st.n_eri3_shell_triples as f64 / 1e6,
                st.n_eri3_skipped as f64 / 1e6,
                r.timings.t_spaces_s,
                st.t_loc_s,
                st.t_maps_s,
                st.t_eri3_s,
                st.t_metric_s,
                st.t_pairs_s,
                r.timings.t_solve_s,
            );
        }
    }
    let unified = print_certificate(&unified);
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            cfg.method.kind.as_str(),
            r.e_total,
            serde_json::json!({
                "e_corr": r.e_corr,
                // null when the opt-in reference was not computed
                "e_corr_canonical_ri": e_ref,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": lmp2_local_json_with_vs(&local, &cert, &r),
                "timings": lmp2_timings_json(&r.timings, maps.as_ref().map(|(_, st)| st)),
                "certificate": unified,
            }),
        );
    }
    Ok(())
}

/// `"rimp2" => { ... }` match arm.
fn run_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let model = cfg.local_model().map_err(CliError::msg)?;
    if let Some(model) = model {
        run_rimp2_local(cfg, sys, bs, &model, op, result, budget_bytes, scf_cert)?;
        return Ok(());
    }
    // An open-shell molecule arrives with a UHF or ROHF reference (see
    // `solve_open_shell_reference`) and takes the unrestricted RI-MP2.
    let fit = cfg.ri_fit().map_err(CliError::msg)?;
    if result.spin != ferric_scf::result::Spin::Restricted {
        if !fit.is_coulomb() {
            return Err(CliError::msg(
                "[ri] on rimp2 is closed-shell (RHF reference) only".to_string(),
            ));
        }
        run_u_rimp2(cfg, sys, bs, result, budget_bytes, scf_cert)?;
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let mp2_config = rimp2_config(cfg, mol, budget_bytes);
    let (mp2_result, mpi_share) = rimp2_energy_stage(&dfbs, result, &fit, &mp2_config)?;
    println!("{}", model_label("RI-MP2", None));
    if !fit.is_coulomb() {
        println!("  RI fit     = {}", fit.label());
    }
    println!(
        "RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    // A wall time is uninterpretable unless the iteration count is printed
    // beside it. The reference is converged (`converged_reference`).
    println!("  SCF iters  = {}", result.iterations);
    println!("  MP2 corr   = {:.10} Hartree", mp2_result.mp2_corr);
    println!("  Total      = {:.10} Hartree", mp2_result.total_energy);
    let f12_out = f12::run_if_requested(cfg, mol, bs, result, mp2_config.frozen_core)?;
    if let Some(o) = &f12_out {
        o.print(mp2_result.mp2_corr, mp2_result.total_energy);
    }
    let cert = ferric_mp2::certificate::with_rimp2_envelope(
        {
            let c = ferric_mp2::certificate::rimp2_certificate(
                scf_cert,
                aux_name,
                &mp2_config,
                &op,
                &mp2_result.precision,
            );
            if fit.is_coulomb() {
                c
            } else {
                c.with_approximation("omega-ri-fit", fit.label())
            }
        },
        scf_cert,
        mol,
        bs,
        &aux_bs,
    );
    let cert = f12::certify(cert, f12_out.as_ref());
    let cert = print_certificate(&cert);
    if let Some(rl) = ferric_scf::runlog::log() {
        // The ANSWER, not the SCF reference `run_end` carries.
        let f12_e = f12_out.as_ref().map_or(0.0, |o| o.result.total());
        rl.result(
            "rimp2",
            mp2_result.total_energy + f12_e,
            serde_json::json!({
                "e_corr": mp2_result.mp2_corr + f12_e,
                "e_mp2_corr": mp2_result.mp2_corr,
                "f12": f12_out.as_ref().map(f12::F12Outcome::to_json),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": local_json(None),
                "precision": mp2_result.precision.to_json(),
                "timings": serde_json::Value::Null,
                "certificate": cert,
                "mpi": mpi_share,
            }),
        );
    }
    Ok(())
}

/// The closed-shell RI-MP2 energy of `kind = "rimp2"`, distributed over the
/// MPI ranks when there are several (`ferric_mp2::mpi_rimp2::run_mpi_ri_mp2`:
/// each rank fills and transforms its own aux shells and owns a share of the
/// pair energies; every rank returns the same energy). The Coulomb fit
/// with a config the distributed path implements; anything else (omega-RI,
/// kappa) runs the serial stage on every rank, which is replicated but
/// correct. Also returns the run-log `mpi` record: `null` for the serial
/// stage, else the rank count and this rank's share.
fn rimp2_energy_stage(
    dfbs: &ferric_scf::PreparedAux<'_>,
    result: &ferric_scf::result::ScfResult,
    fit: &ferric_mo::omega_ri::RiFit,
    mp2_config: &RiMp2Config,
) -> Result<(ferric_mp2::rimp2::RiMp2Result, serde_json::Value), CliError> {
    let ctx = ParallelContext::new();
    if !rimp2_runs_distributed(&ctx, fit, mp2_config) {
        let r = ferric_mp2::rimp2::ri_mp2_fitted_on(dfbs, result, fit, mp2_config)?;
        return Ok((r, serde_json::Value::Null));
    }
    dfbs.check_restricted_reference(result)?;
    let sys = dfbs.system();
    let r = ferric_mp2::mpi_rimp2::run_mpi_ri_mp2(
        &ctx,
        sys.mol(),
        sys.basis(),
        dfbs.basis(),
        sys.op(),
        result,
        mp2_config,
    )?;
    let share = serde_json::json!({
        "ranks": ctx.size,
        "distributed": r.distributed,
        "aux_shells": [r.aux_shells.0, r.aux_shells.1],
        "occupied": [r.occ_rows.0, r.occ_rows.1],
    });
    Ok((
        ferric_mp2::rimp2::RiMp2Result {
            mp2_corr: r.mp2_corr,
            total_energy: r.total_energy,
            precision: r.precision,
        },
        share,
    ))
}

/// The closed-shell `kind = "rimp2"` energy stage's [`RiMp2Config`].
fn rimp2_config(cfg: &Config, mol: &Molecule, budget_bytes: Option<usize>) -> RiMp2Config {
    RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        kappa: cfg.mp2.kappa,
        ..Default::default()
    }
}

/// Whether [`rimp2_energy_stage`] takes the distributed RI-MP2 (several MPI
/// ranks, the Coulomb fit, a config it implements) rather than the serial
/// stage. The two admit the MO side differently: the distributed stage
/// charges each rank's panels and falls back to the serial need only when
/// they do not fit.
fn rimp2_runs_distributed(
    ctx: &ParallelContext,
    fit: &ferric_mo::omega_ri::RiFit,
    mp2_config: &RiMp2Config,
) -> bool {
    ctx.reduces() && fit.is_coulomb() && ferric_mp2::mpi_rimp2::mpi_ri_mp2_supports(mp2_config)
}

/// `method.kind = "rimp2"` on an open-shell molecule: unrestricted RI-MP2
/// (`ferric_mp2::u_rimp2::u_ri_mp2`, the UMP2 of PySCF's `mp.MP2(uhf)`) on
/// the UHF reference. Validated against PySCF UMP2 on OH/cc-pVDZ
/// (`u_rimp2_oh_cc_pvdz_matches_pyscf`) and against closed-shell RI-MP2 in
/// the closed-shell limit. `[mp2] reference = "rohf"` supplies a ROHF
/// reference, which `u_ri_mp2` semi-canonicalizes per spin; its singles energy
/// is printed apart from the doubles and is part of the total.
///
/// `[mp2] kappa` is refused with the input (`key_table`): the regularizer is
/// implemented for the closed-shell kernel only.
fn run_u_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let mp2_config = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let r = ferric_mp2::u_rimp2::u_ri_mp2_on(&dfbs, result, &mp2_config)?;
    // Same layout as the closed-shell printout (the "MP2 corr" / "Total"
    // labels are what downstream parsers read), with the reference named and
    // the three spin blocks shown.
    println!("{}", model_label("U-RI-MP2", None));
    println!(
        "U-RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  mult       = {}", mol.multiplicity);
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  SCF iters  = {}", result.iterations);
    println!("  E(aa)      = {:.10} Hartree", r.components.e_aa);
    println!("  E(bb)      = {:.10} Hartree", r.components.e_bb);
    println!("  E(ab)      = {:.10} Hartree", r.components.e_ab);
    println!("  MP2 corr   = {:.10} Hartree", r.mp2_corr);
    if let Some(s) = r.e_singles {
        println!("  E(singles) = {:.10} Hartree", s.total());
    }
    println!("  Total      = {:.10} Hartree", r.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::with_rimp2_envelope(
        ferric_mp2::certificate::rimp2_certificate(
            scf_cert,
            aux_name,
            &mp2_config,
            &op,
            &r.precision,
        ),
        scf_cert,
        mol,
        bs,
        &aux_bs,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "rimp2",
            r.total_energy,
            serde_json::json!({
                "reference": reference_name(result),
                "e_corr": r.mp2_corr,
                "e_singles": r.e_singles.map(|s| s.total()),
                "e_aa": r.components.e_aa,
                "e_bb": r.components.e_bb,
                "e_ab": r.components.e_ab,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": local_json(None),
                "precision": r.precision.to_json(),
                "timings": serde_json::Value::Null,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "mp3"`. Extracted verbatim from the former `main()`
/// `"mp3" => { ... }` match arm.
fn run_mp3(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    // An open-shell molecule arrives with a UHF reference (see
    // `solve_open_shell_reference`) and takes the spin-blocked U-MP3.
    if result.spin != ferric_scf::result::Spin::Restricted {
        return run_u_mp3(cfg, sys, bs, result, budget_bytes, scf_cert);
    }
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let mp3_result = mp3_energy_on(
        &dfbs,
        result,
        cfg.mp2.frozen_core.resolve(mol),
        budget_bytes,
    )?;
    println!(
        "MP3/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", mp3_result.e_hf);
    println!("  MP2 corr   = {:.10} Hartree", mp3_result.e_mp2);
    println!("  MP3 corr   = {:.10} Hartree", mp3_result.e_mp3);
    println!("  Total corr = {:.10} Hartree", mp3_result.e_corr);
    println!("  Total      = {:.10} Hartree", mp3_result.e_total);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::mp3_certificate(
            scf_cert,
            aux_name,
            cfg.mp2.frozen_core.resolve(mol),
            &op,
        ),
        "MP3",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        // MP3 carries BOTH orders separately, not just their sum: the MP2->MP3
        // step is the thing a reader checks for convergence of the series, and
        // a combined `e_corr` hides whether MP3 corrected or overcorrected.
        rl.result(
            "mp3",
            mp3_result.e_total,
            serde_json::json!({
                "e_corr": mp3_result.e_corr,
                "e_mp2": mp3_result.e_mp2,
                "e_mp3": mp3_result.e_mp3,
                "e_scf_reference": mp3_result.e_hf,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "mp3"` on an open-shell molecule: the RI spin-blocked U-MP3
/// ([`ferric_mp2::u_mp3::u_mp3_on`]) on the UHF reference, the same library
/// call as Python `run_mp3` at multiplicity > 1. The reference guard
/// (converged UHF, not ROHF or Kohn-Sham orbitals) is the entry's.
fn run_u_mp3(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let fc = cfg.mp2.frozen_core.resolve(mol);
    let r = ferric_mp2::u_mp3::u_mp3_on(
        &dfbs,
        result,
        &ferric_mp2::u_mp3::UMp3Config {
            frozen_core: fc,
            memory_budget_bytes: budget_bytes,
        },
    )?;
    println!(
        "U-MP3/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  mult       = {}", mol.multiplicity);
    println!("  UHF energy = {:.10} Hartree", r.e_ref);
    println!("  MP2 corr   = {:.10} Hartree", r.e2.total());
    println!("  MP3 corr   = {:.10} Hartree", r.e3.total());
    println!("  Total corr = {:.10} Hartree", r.e_corr());
    println!("  Total      = {:.10} Hartree", r.e_total);
    let cert = print_certificate(&ferric_mp2::certificate::mp3_certificate(
        scf_cert, &aux_name, fc, &op,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        let channels = |c: &ferric_mp2::u_mp3::UMp3Channels| serde_json::json!({ "aa": c.aa, "bb": c.bb, "ab": c.ab });
        rl.result(
            "mp3",
            r.e_total,
            serde_json::json!({
                "reference": "UHF",
                "e_corr": r.e_corr(),
                "e_mp2": r.e2.total(),
                "e_mp3": r.e3.total(),
                "e2_channels": channels(&r.e2),
                "e3_channels": channels(&r.e3),
                "e_scf_reference": r.e_ref,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "oo-rimp2"`. Extracted verbatim from the former `main()`
/// `"oo-rimp2" => { ... }` match arm.
fn run_oo_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    // An open-shell molecule arrives with a UHF reference (see
    // `solve_open_shell_reference`) and takes the unrestricted OO-RI-MP2.
    if result.spin != ferric_scf::result::Spin::Restricted {
        run_u_oo_rimp2(cfg, sys, bs, result, budget_bytes, ext, scf_cert)?;
        return Ok(());
    }
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    // `[mp2] oo_*` override the orbital-rotation loop; unset keys keep the
    // library default (the same values the Python `run_oo_rimp2` defaults to).
    let d = OoRiMp2Config::default();
    let oo_config = OoRiMp2Config {
        max_iter: cfg.mp2.oo_max_iter.unwrap_or(d.max_iter),
        grad_conv: cfg.mp2.oo_grad_conv.unwrap_or(d.grad_conv),
        level_shift: cfg.mp2.oo_level_shift.unwrap_or(d.level_shift),
        diis_size: cfg.mp2.oo_diis_size.unwrap_or(d.diis_size),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        verbose: cfg.scf.verbose,
        ..d
    };
    let oo_result = oo_ri_mp2_on(&dfbs, result, &oo_config, ext)?;
    println!(
        "OO-RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  converged  = {}", oo_result.converged);
    println!("  iterations = {}", oo_result.iterations);
    println!("  grad_norm  = {:.2e}", oo_result.grad_norm);
    println!("  HF energy  = {:.10} Hartree", oo_result.hf_energy);
    println!("  MP2 corr   = {:.10} Hartree", oo_result.mp2_corr);
    println!("  Total      = {:.10} Hartree", oo_result.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::oo_rimp2_certificate(
        scf_cert,
        &aux_name,
        oo_config.frozen_core,
        &op,
        oo_result.converged,
        oo_result.iterations,
        oo_result.grad_norm,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "oo-rimp2",
            oo_result.total_energy,
            serde_json::json!({
                "e_corr": oo_result.mp2_corr,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "oo_converged": oo_result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "oo-rimp2"` on an open-shell molecule: unrestricted
/// orbital-optimized RI-MP2 (`ferric_mp2::u_oo_rimp2::u_oo_ri_mp2`,
/// Bozkaya 2013) starting from the UHF reference. Its analytic orbital
/// gradient is validated against a PySCF finite-difference reference
/// (testdata/reference/oh_cc-pvdz_u-oomp2-fd.json), and it reduces to the
/// closed-shell OO-RI-MP2 on H2.
fn run_u_oo_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    // Same `[mp2] oo_*` overrides as the closed-shell path.
    let d = ferric_mp2::u_oo_rimp2::UOoRiMp2Config::default();
    let oo_config = ferric_mp2::u_oo_rimp2::UOoRiMp2Config {
        max_iter: cfg.mp2.oo_max_iter.unwrap_or(d.max_iter),
        grad_conv: cfg.mp2.oo_grad_conv.unwrap_or(d.grad_conv),
        level_shift: cfg.mp2.oo_level_shift.unwrap_or(d.level_shift),
        diis_size: cfg.mp2.oo_diis_size.unwrap_or(d.diis_size),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        verbose: cfg.scf.verbose,
        ..d
    };
    let oo_result = ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_on(&dfbs, result, &oo_config, ext)?;
    // Same layout as the closed-shell printout; "HF energy" is the UHF
    // reference.
    println!(
        "U-OO-RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  mult       = {}", mol.multiplicity);
    println!("  converged  = {}", oo_result.converged);
    println!("  iterations = {}", oo_result.iterations);
    println!("  grad_norm  = {:.2e}", oo_result.grad_norm);
    println!("  HF energy  = {:.10} Hartree", oo_result.hf_energy);
    println!("  MP2 corr   = {:.10} Hartree", oo_result.mp2_corr);
    println!("  Total      = {:.10} Hartree", oo_result.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::oo_rimp2_certificate(
        scf_cert,
        &aux_name,
        oo_config.frozen_core,
        &op,
        oo_result.converged,
        oo_result.iterations,
        oo_result.grad_norm,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "oo-rimp2",
            oo_result.total_energy,
            serde_json::json!({
                "reference": "UHF",
                "e_corr": oo_result.mp2_corr,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "oo_converged": oo_result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `[local]` on att-rimp2: the amplitude-threshold local MP2 of the
/// ATTENUATED correlation. The SCF (already solved, full Coulomb) is the
/// reference; only the correlation operator is `[mp2] att_operator`. Returns
/// true when it ran (a `[local]` model was configured).
fn run_att_rimp2_local(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<bool, CliError> {
    let local_model = cfg.local_model().map_err(CliError::msg)?;
    let Some(model) = local_model else {
        return Ok(false);
    };
    let att_operator = cfg
        .mp2
        .att_rimp2_operator(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    print_terfc_r0_note(cfg, bs);
    run_rimp2_local(
        cfg,
        sys,
        bs,
        &model,
        att_operator,
        result,
        budget_bytes,
        scf_cert,
    )?;
    Ok(true)
}

/// The reference a post-SCF arm ran on, as its printout and run-log name it:
/// "RHF" for a closed-shell result, "UHF" or "ROHF" otherwise. The
/// closed-shell printout is unchanged ("RHF energy = ...").
fn reference_name(result: &ferric_scf::result::ScfResult) -> &'static str {
    match result.spin {
        ferric_scf::result::Spin::Restricted => "RHF",
        ferric_scf::result::Spin::Unrestricted => "UHF",
        ferric_scf::result::Spin::RestrictedOpen => "ROHF",
    }
}

/// The one line a terfc run prints when `r0` came from the basis table.
fn print_terfc_r0_note(cfg: &Config, bs: &BasisSet) {
    if cfg.mp2.att_r0.is_some() || cfg.mp2.att_rimp2_op() != Ok(config::AttRimp2Op::Terfc) {
        return;
    }
    if let Some(note) = cfg.mp2.att_terfc_r0(&bs.name).ok().and_then(|r| r.note) {
        println!("{note}");
    }
}

/// `method.kind = "att-rimp2"`. Extracted verbatim from the former `main()`
/// `"att-rimp2" => { ... }` match arm.
fn run_att_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    if run_att_rimp2_local(cfg, sys, bs, result, budget_bytes, scf_cert)? {
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    // `[mp2] att_operator = "terfc"` selects the exact tempered erfc (Python
    // `run_terfc_rimp2`); the default erfc path below is unchanged.
    let att_op = cfg
        .mp2
        .att_rimp2_op()
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    if att_op == config::AttRimp2Op::Terfc {
        run_att_rimp2_terfc(cfg, bs, &dfbs, aux_name, result, budget_bytes, scf_cert)?;
        return Ok(());
    }
    let omega_ang_inv = cfg.mp2.omega_per_angstrom();
    let att_config = AttenuatedMp2Config {
        omega: omega_ang_inv * ferric_core::units::BOHR_INV_PER_ANG_INV,
        scaling: 1.0,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        screen_thresh: None,
        memory_budget_bytes: budget_bytes,
    };
    let att_result = attenuated_ri_mp2_on(&dfbs, result, &att_config)?;
    // Name the operator explicitly. `attenuated_ri_mp2` is erfc-only
    // (attenuated.rs: `Operator::erfc(config.omega)`), while `scs-mp2-2terfc`
    // and `mp2-v` use terfc. An output that says only "Attenuated RI-MP2"
    // cannot be told apart from a terfc run downstream -- and a hardcoded
    // operator label in the rs-mp2-rpa arm caused exactly that confusion
    // (fixed 2026-07-26).
    println!(
        "Attenuated RI-MP2 (erfc)/{} (aux: {}, ω={:.3} Å⁻¹) on {}",
        bs.name, aux_name, omega_ang_inv, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  MP2 corr   = {:.10} Hartree", att_result.mp2_corr);
    println!(
        "  E_OS       = {:.10} Hartree",
        att_result.spin_components.e_os
    );
    println!(
        "  E_SS       = {:.10} Hartree",
        att_result.spin_components.e_ss
    );
    println!("  Total      = {:.10} Hartree", att_result.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::att_rimp2_certificate(scf_cert, aux_name, &att_config),
        "Attenuated RI-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "att-rimp2",
            att_result.total_energy,
            serde_json::json!({
                "e_corr": att_result.mp2_corr,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "att-rimp2"` with `[mp2] att_operator = "terfc"`: RI-MP2 with
/// the EXACT tempered-erfc operator `terfc(r, r0)/r` (Dutoi/Goldey
/// interpolation tables, `FERRIC_TERF_TABLE_DIR`) at `r0 = [mp2] att_r0` Å
/// (default: the basis-aware table of `ferric_mp2::terfc_r0`). The SCF stays full Coulomb; only the correlation is
/// attenuated. The same call as the Python `run_terfc_rimp2`:
/// `ri_mp2(.., Operator::terfc(r0_bohr), ..)` with the CLI's frozen core and
/// memory budget.
fn run_att_rimp2_terfc(
    cfg: &Config,
    bs: &BasisSet,
    dfbs: &PreparedAux<'_>,
    aux_name: &str,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (dfbs.system().mol(), dfbs.system().basis());
    let resolved = cfg
        .mp2
        .att_terfc_r0(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    if let Some(note) = &resolved.note {
        println!("{note}");
    }
    let r0_ang = resolved.r0_angstrom;
    let terfc_op = cfg
        .mp2
        .att_rimp2_operator(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    let mp2_config = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let sc =
        ferric_mp2::u_rimp2::ri_mp2_spin_components_any_on(dfbs, terfc_op, result, &mp2_config)?;
    let total = result.energy + sc.e_total;
    println!(
        "Attenuated RI-MP2 (terfc)/{} (aux: {}, r0={:.3} Å{}) on {}",
        bs.name,
        aux_name,
        r0_ang,
        cfg.mp2
            .att_omega
            .map_or(String::new(), |w| format!(", omega={w:.4} Å⁻¹ (decoupled)")),
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  MP2 corr   = {:.10} Hartree", sc.e_total);
    println!("  E_OS       = {:.10} Hartree", sc.e_os);
    println!("  E_SS       = {:.10} Hartree", sc.e_ss);
    println!("  Total      = {:.10} Hartree", total);
    let cert = print_certificate(&ferric_scf::certificate::ri_correlation_certificate(
        "att-rimp2",
        scf_cert,
        aux_name,
        mp2_config.frozen_core,
        &terfc_op,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "att-rimp2",
            total,
            serde_json::json!({
                "operator": "terfc",
                "r0_angstrom": r0_ang,
                "omega_inv_angstrom": cfg.mp2.att_omega,
                "e_corr": sc.e_total,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "rs-mp2-rpa"`. Extracted verbatim from the former `main()`
/// `"rs-mp2-rpa" => { ... }` match arm.
fn run_rs_mp2_rpa(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let local = cfg.local_model().map_err(CliError::msg)?;
    if cfg.mp2.omega_scan.is_some() || cfg.mp2.formulations.is_some() || cfg.mp2.r0_sweep.is_some()
    {
        let ctx = RsScanCtx {
            cfg,
            mol,
            bs,
            prep,
            dfbs: &dfbs,
            aux_name: &aux_name,
            result,
            budget_bytes,
            scf_cert,
        };
        return run_rs_mp2_rpa_scan(&ctx);
    }
    let omega_ang_inv = cfg.mp2.omega_per_angstrom();
    let formulation = cfg.mp2.rs_formulations().map_err(CliError::msg)?[0];
    let attenuator = match cfg.mp2.attenuator_name() {
        "erf" => ferric_rpa::rs_mp2_rpa::Attenuator::Erf,
        "terf" => ferric_rpa::rs_mp2_rpa::Attenuator::Terf,
        other => {
            return Err(CliError::msg(format!(
                "unknown [mp2] attenuator = \"{other}\"; expected \"erf\" or \"terf\""
            )));
        }
    };
    // [mp2] r0 is Å at the CLI boundary (2026-07-21: fixed from Bohr, matching
    // r0_bonded/r0_nonbonded's existing Å convention below); only meaningful
    // for terf. Default matches the erf operating point (r0=1.6828 Å = 3.18
    // Bohr ⇒ ω≈0.42 Å⁻¹). Converted to Bohr immediately for RsMp2RpaConfig,
    // which stays Bohr-native (Operator::terf/terfc, the FFI shim, and the
    // terf-tables interpolation grids are all hard-Bohr all the way down).
    const ANG2BOHR_R0: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
    let r0_ang = cfg
        .mp2
        .r0
        .unwrap_or(ferric_rpa::rs_mp2_rpa::DEFAULT_R0_BOHR / ANG2BOHR_R0);
    let r0 = r0_ang * ANG2BOHR_R0;
    if matches!(attenuator, ferric_rpa::rs_mp2_rpa::Attenuator::Terf) && cfg.mp2.omega.is_some() {
        eprintln!("warning: [mp2] omega is ignored when attenuator = \"terf\" (ω is derived from r0 = {r0_ang} Å = {r0:.4} Bohr as ω = 1/(r0·√2))");
    }

    let lr_local = cfg.mp2.lr_local("rs-mp2-rpa").map_err(CliError::Msg)?;
    let rs_cfg = ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig {
        omega: omega_ang_inv * ferric_core::units::BOHR_INV_PER_ANG_INV,
        attenuator,
        r0,
        // `[mp2] terf_omega` (Å⁻¹, terf only -- validated by
        // `Config::validate_cli_wired_keys`); None keeps the curvature link.
        terf_omega: cfg
            .mp2
            .terf_omega
            .map(|w| w * ferric_core::units::BOHR_INV_PER_ANG_INV),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        formulation,
        rings: cfg.mp2.rs_rings(),
        lr_aux_threshold: cfg.mp2.lr_aux_threshold,
        lr_local_fit: lr_local,
        // [rpa] n_quad, quadrature, u0 and trunc_thresh.
        drpa: cfg
            .rpa
            .rs_mp2_rpa_drpa(budget_bytes)
            .map_err(CliError::msg)?,
    };
    for line in rs_mp2_rpa_notices(matches!(
        attenuator,
        ferric_rpa::rs_mp2_rpa::Attenuator::Terf
    )) {
        eprintln!("[warning] {line}");
    }

    let r = match &local {
        None => {
            print_rs_frequency_grid(&rs_cfg, mol, result)?;
            ferric_rpa::rs_mp2_rpa::rs_mp2_lr_rpa_on(&dfbs, result, &rs_cfg)
                .map_err(CliError::msg)?
        }
        Some(m) => run_local_rs_mp2_rpa(mol, &dfbs, result, &rs_cfg, m)?,
    };
    print_rs_mp2_rpa_block(
        cfg,
        bs,
        prep,
        &aux_name,
        result,
        &rs_cfg,
        omega_ang_inv,
        r0_ang,
        scf_cert,
        &r,
        false,
    );
    Ok(())
}

/// `rs-mp2-rpa` under `[local]`: the matched second order beside an exact
/// long-range dRPA, or the rings of each range on a mask.
fn run_local_rs_mp2_rpa(
    mol: &ferric_core::mol::Molecule,
    dfbs: &ferric_scf::PreparedAux<'_>,
    result: &ferric_scf::result::ScfResult,
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    model: &LocalModel,
) -> Result<ferric_rpa::RsMp2RpaResult, CliError> {
    if let Some(m) = &model.matched {
        print_rs_frequency_grid(rs_cfg, mol, result)?;
        return ferric_rpa::rs_mp2_rpa_matched::rs_mp2_lr_rpa_matched_on(dfbs, result, rs_cfg, m)
            .map_err(CliError::msg);
    }
    // eps and the PCG stop come from the shared `[local]` model; the
    // library route refuses what it cannot mask (terf, open shell).
    let l = ferric_mp2::local_operators::LocalEps {
        eps: model.eps[0],
        switch_ratio: model.switch_ratio,
        fock_screen: model.fock_screen,
        lambda_boys: model.lambda_boys,
        localization: model.localization,
        cg_energy_target: model.cg_energy_target,
        ..ferric_mp2::local_operators::LocalEps::new(model.eps[0])
    };
    let mut rs = ferric_rpa::rs_mp2_rpa_local::rs_mp2_lr_rpa_local_on(
        dfbs,
        result,
        rs_cfg,
        &l,
        &[ferric_rpa::ScanPoint::erf(rs_cfg.omega)],
        &[rs_cfg.formulation],
    )
    .map_err(CliError::msg)?;
    Ok(rs.remove(0))
}

/// The certificate of the result `r`, with its fits and local approximations.
fn rs_mp2_rpa_result_certificate(
    scf_cert: &Certificate,
    aux_name: &str,
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    r: &ferric_rpa::RsMp2RpaResult,
) -> Certificate {
    let cert = ferric_rpa::certificate::rs_mp2_rpa_certificate(scf_cert, aux_name, rs_cfg);
    let cert = ferric_rpa::certificate::with_rs_mp2_rpa_result(cert, r);
    match (&r.local_maps, &r.lambda_boys) {
        (Some(maps), Some(lb)) => ferric_mp2::certificate::with_localization(cert, maps, lb),
        _ => cert,
    }
}

/// The long-range ring of `lr-rings`, and the energy without the cross term where
/// the run computed its parts.
fn print_lr_rings(r: &ferric_rpa::RsMp2RpaResult, lr_name: &str) {
    println!(
        "  {:<20} = {:>16.10} Hartree",
        format!("E(dRPA, {lr_name})"),
        r.e_drpa_lr.unwrap()
    );
    if let Some(e) = r.e_corr_split {
        println!(
            "  E_corr (split)       = {e:>16.10} Hartree   [diagnostic: misses SR×LR cross terms]"
        );
    }
}

/// What a matched local run kept, or the terms of each range.
fn print_second_order_detail(r: &ferric_rpa::RsMp2RpaResult, names: [&str; 2]) {
    match &r.matched {
        Some(m) => println!("  Local second order   : {m}"),
        None => print_range_terms(r, names),
    }
}

/// The frequency-grid line of an `rs-mp2-rpa` run, shared by all its dRPA terms.
fn print_rs_frequency_grid(
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    mol: &ferric_core::mol::Molecule,
    result: &ferric_scf::result::ScfResult,
) -> Result<(), CliError> {
    let drpa = PdepRpaConfig {
        frozen_core: rs_cfg.frozen_core,
        ..rs_cfg.drpa.clone()
    };
    print_frequency_grid(&drpa, mol, result)?;
    Ok(())
}

/// Print and log ONE `rs-mp2-rpa` result block (`scan` adds the ω and
/// formulation to the JSON run-log entry; the single-point entry is unchanged).
#[allow(clippy::too_many_arguments)]
fn print_rs_mp2_rpa_block(
    cfg: &Config,
    bs: &BasisSet,
    prep: &PreparedBasis,
    aux_name: &str,
    result: &ferric_scf::result::ScfResult,
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    omega_ang_inv: f64,
    r0_ang: f64,
    scf_cert: &Certificate,
    r: &ferric_rpa::RsMp2RpaResult,
    scan: bool,
) {
    println!(
        "RS-MP2-RPA/{} (aux: {}, ω={:.3} Å⁻¹) on {}",
        bs.name, aux_name, omega_ang_inv, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    if result.spin != ferric_scf::result::Spin::Restricted {
        println!(
            "  reference  = {} (spin-summed U-MP2 and U-dRPA; dMP2 = E_ab + (D_aa + D_bb)/2)",
            reference_name(result)
        );
    }
    match rs_cfg.attenuator {
        ferric_rpa::rs_mp2_rpa::Attenuator::Erf => {
            println!(
                "RS-MP2-RPA [erf split] (ω = {omega_ang_inv:.3} Å⁻¹ = {:.4} Bohr⁻¹)",
                rs_cfg.omega
            );
        }
        ferric_rpa::rs_mp2_rpa::Attenuator::Terf => match rs_cfg.terf_omega {
            None => {
                let w_derived = 1.0 / (rs_cfg.r0 * std::f64::consts::SQRT_2);
                println!("RS-MP2-RPA [terf split] (r0 = {r0_ang:.4} Å = {:.4} Bohr, ω = 1/(r0·√2) = {:.4} Bohr⁻¹)", rs_cfg.r0, w_derived);
            }
            // Print the ω actually used: with `[mp2] terf_omega` the
            // curvature link is broken, so the derived value would be wrong.
            Some(w) => {
                println!("RS-MP2-RPA [terf split] (r0 = {r0_ang:.4} Å = {:.4} Bohr, ω = {:.4} Bohr⁻¹ from [mp2] terf_omega, decoupled from r0)", rs_cfg.r0, w);
            }
        },
    }
    // Common lines printed for all formulations.
    //
    // The SR/LR operator names MUST follow the attenuator actually in use.
    // These were hardcoded "erfc"/"erf" and so were WRONG for every terf-split
    // run: with `attenuator = "terf"` the operators are terf/terfc (see
    // rs_mp2_rpa.rs, `Attenuator::Terf => (Operator::terf, Operator::terfc)`).
    // A mislabelled component is worse than an unlabelled one -- it was read
    // downstream as erfc-attenuated MP2 when it is terfc-attenuated.
    let (sr_name, lr_name) = match rs_cfg.attenuator {
        ferric_rpa::rs_mp2_rpa::Attenuator::Erf => ("erfc", "erf"),
        ferric_rpa::rs_mp2_rpa::Attenuator::Terf => ("terfc", "terf"),
    };
    print_long_range_ri(r);
    print_local_long_range(rs_cfg, r);
    println!("  E(MP2, Coulomb)      = {:>16.10} Hartree", r.e_mp2_full);
    print_range_mp2(r, [lr_name, sr_name]);
    println!(
        "  {:<20} = {:>16.10} Hartree",
        format!("E(dMP2, {lr_name})"),
        r.e_dmp2_lr
    );
    // Formulation-specific lines.
    match rs_cfg.formulation {
        ferric_rpa::RsMp2RpaFormulation::LrRings => print_lr_rings(r, lr_name),
        ferric_rpa::RsMp2RpaFormulation::MixedRings => {
            println!(
                "  E(ΔdRPA, Coulomb)    = {:>16.10} Hartree",
                r.e_delta_drpa_full.unwrap()
            );
            println!(
                "  {:<20} = {:>16.10} Hartree",
                format!("E(ΔdRPA, {sr_name})"),
                r.e_delta_drpa_sr.unwrap()
            );
        }
    }
    println!(
        "  {:<20} = {:>16.10} Hartree",
        format!("E_corr ({})", rs_cfg.formulation.name()),
        r.e_corr
    );
    if let Some(e) = r.e_singles {
        println!("  E(singles, ROHF)     = {e:>16.10} Hartree");
        println!(
            "  E_corr + singles     = {:>16.10} Hartree",
            r.e_corr_total()
        );
    }
    println!("  Total energy         = {:>16.10} Hartree", r.total_energy);
    let cert = print_certificate(&rs_mp2_rpa_result_certificate(
        scf_cert, aux_name, rs_cfg, r,
    ));
    print_second_order_detail(r, [lr_name, sr_name]);
    if let Some(rl) = ferric_scf::runlog::log() {
        let mut detail = serde_json::json!({
            "e_mp2_full": r.e_mp2_full,
            "e_sr_mp2": r.e_sr_mp2,
            "e_lr_mp2": r.e_lr_mp2,
            "e_singles": r.e_singles,
            "ranges": {
                "full": range_terms_json(&r.full),
                "lr": range_terms_json(&r.lr),
                "sr": range_terms_json(&r.sr),
            },
            "reference": reference_name(result),
            "e_scf_reference": result.energy,
            "scf_converged": result.converged,
            "certificate": cert,
        });
        if let (Some(eps), Some(maps)) = (r.local_eps, &r.local_maps) {
            detail["local"] = local_maps_json(eps, maps);
        }
        add_long_range_ri_json(&mut detail, r);
        add_local_long_range_json(&mut detail, rs_cfg, r);
        add_matched_json(&mut detail, r);
        if scan {
            detail["omega_ang_inv"] = serde_json::json!(omega_ang_inv);
            if rs_cfg.attenuator == ferric_rpa::rs_mp2_rpa::Attenuator::Terf {
                detail["r0_ang"] = serde_json::json!(r0_ang);
            }
            detail["formulation"] = serde_json::json!(rs_cfg.formulation.name());
            detail["e_corr"] = serde_json::json!(r.e_corr);
        }
        rl.result("rs-mp2-rpa", r.total_energy, detail);
    }
}

/// The MP2 energy of each range; the matched local form solves neither.
fn print_range_mp2(r: &ferric_rpa::RsMp2RpaResult, [lr_name, sr_name]: [&str; 2]) {
    if r.matched.is_some() {
        return;
    }
    for (name, e) in [
        (format!("E(SR-MP2, {sr_name})"), r.e_sr_mp2),
        (format!("E(LR-MP2, {lr_name})"), r.e_lr_mp2),
    ] {
        println!("  {name:<20} = {}", hartree_or_absent(e));
    }
}

/// Add what a matched local run kept to the run-log entry of `r`.
fn add_matched_json(detail: &mut serde_json::Value, r: &ferric_rpa::RsMp2RpaResult) {
    let Some(m) = &r.matched else { return };
    detail["e_dmp2_lr"] = serde_json::json!(r.e_dmp2_lr);
    let mut local = local_maps_json(m.local.eps, &m.local.maps());
    for (key, value) in [
        ("subtraction", serde_json::json!("matched")),
        ("pairs", serde_json::json!(m.pairs)),
        ("pairs_total", serde_json::json!(m.pairs_total)),
        ("mean_domain", serde_json::json!(m.mean_domain)),
        ("n_vir", serde_json::json!(m.n_vir)),
        ("kept_fraction", serde_json::json!(m.kept_fraction)),
        ("iterations", serde_json::json!(m.iterations)),
    ] {
        local[key] = value;
    }
    detail["local"] = local;
}

/// The smaller fitting set of the long-range numbers, if the run had one.
fn print_long_range_ri(r: &ferric_rpa::RsMp2RpaResult) {
    if let Some(aux) = &r.lr_aux {
        println!("  long-range fitting set: {aux}");
    }
}

/// The windows of the local fit and response, and the times of the imaginary-time grid with
/// its error, if the run had them.
fn print_local_long_range(
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    r: &ferric_rpa::RsMp2RpaResult,
) {
    let Some(local) = &rs_cfg.lr_local_fit else {
        return;
    };
    println!("  local long range: {}", local.describe());
    if let Some(counts) = &r.lr.local_response {
        println!("  imaginary-time grid: {}", counts.describe_grid());
    }
}

/// [`print_long_range_ri`] for the run-log entry of `r`.
fn add_long_range_ri_json(detail: &mut serde_json::Value, r: &ferric_rpa::RsMp2RpaResult) {
    let Some(aux) = &r.lr_aux else { return };
    detail["long_range_ri"] = serde_json::json!({
        "lr_aux_threshold": aux.threshold,
        "functions": aux.functions,
        "functions_full": aux.functions_full,
    });
}

/// [`print_local_long_range`] for the run-log entry of `r`: both windows (Å, `null` for the
/// dense response), the times and their kernel error.
fn add_local_long_range_json(
    detail: &mut serde_json::Value,
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    r: &ferric_rpa::RsMp2RpaResult,
) {
    let Some(local) = &rs_cfg.lr_local_fit else {
        return;
    };
    let counts = r.lr.local_response.as_ref();
    detail["local_long_range"] = serde_json::json!({
        "lr_local_fit": [local.inner, local.outer],
        "lr_propagator": local.response.map(|p| [p.propagator.0, p.propagator.1]),
        "times": counts.map(|c| c.times),
        "kernel_error": counts.map(|c| c.kernel_error),
        "kernel_error_scaled_by": counts.map(|_| "the weight of each frequency in the energy"),
    });
}

/// One range's terms as run-log JSON (`null` for a ring that was not run).
fn range_terms_json(t: &ferric_rpa::RangeTerms) -> serde_json::Value {
    serde_json::json!({
        "e_mp2": t.e_mp2,
        "e_os": t.e_os,
        "e_ss": t.e_ss,
        "e_ss_split": t.e_ss_split,
        "dmp2": t.dmp2,
        "e_drpa": t.ring,
    })
}

/// The per-range block of an `rs-mp2-rpa` result, printed after every line
/// the result block always had: for Coulomb, the long range and the short
/// range, the MP2 total with its opposite- and same-spin parts, dMP2, and the
/// dRPA ring energy when it was computed (`[mp2] rings = "all"` computes all
/// three).
fn print_range_terms(r: &ferric_rpa::RsMp2RpaResult, [lr_name, sr_name]: [&str; 2]) {
    println!("  Per-range terms (Hartree; OS/SS = opposite/same-spin parts of MP2):");
    for (name, t) in [("Coulomb", &r.full), (lr_name, &r.lr), (sr_name, &r.sr)] {
        let ring = t
            .ring
            .map_or("not computed".to_string(), |e| format!("{e:.10}"));
        let [mp2, os, ss] = [t.e_mp2, t.e_os, t.e_ss].map(absent_or_number);
        println!(
            "    {name:<8} MP2 = {mp2:>16}  OS = {os:>16}  SS = {ss:>16}  dMP2 = {:>16.10}  dRPA = {ring}",
            t.dmp2
        );
    }
}

/// An energy to ten decimals, or `not computed` for the NaN of a term the run did not make
/// (the second-order terms of the long range under `lr_propagator`).
fn absent_or_number(e: f64) -> String {
    if e.is_nan() {
        "not computed".to_string()
    } else {
        format!("{e:.10}")
    }
}

/// [`absent_or_number`] as the value of a result line.
fn hartree_or_absent(e: f64) -> String {
    if e.is_nan() {
        absent_or_number(e)
    } else {
        format!("{e:>16.10} Hartree")
    }
}

/// Everything a multi-point `rs-mp2-rpa` run reads, bundled to keep the
/// helper signatures short.
struct RsScanCtx<'a> {
    cfg: &'a Config,
    mol: &'a Molecule,
    bs: &'a BasisSet,
    prep: &'a PreparedBasis,
    dfbs: &'a PreparedAux<'a>,
    aux_name: &'a str,
    result: &'a ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &'a Certificate,
}

/// `[mp2] r0_sweep`, sorted and de-duplicated, or `None` when unset. Empty,
/// non-finite and non-positive values and a non-terf attenuator are errors
/// (TOML accepts `nan`, so the sort is NaN-tolerant and the finiteness check
/// below reports it instead of a panic).
fn parse_r0_sweep(
    cfg: &Config,
    attenuator: ferric_rpa::rs_mp2_rpa::Attenuator,
) -> Result<Option<Vec<f64>>, CliError> {
    let Some(v) = cfg.mp2.r0_sweep.as_ref() else {
        return Ok(None);
    };
    let mut s = v.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s.dedup();
    if s.is_empty() {
        return Err(CliError::msg("[mp2] r0_sweep is empty".to_string()));
    }
    if s.iter().any(|&x| !(x > 0.0) || !x.is_finite()) {
        return Err(CliError::msg(format!(
            "[mp2] r0_sweep values must be finite and > 0 (got {s:?})"
        )));
    }
    if attenuator != ferric_rpa::rs_mp2_rpa::Attenuator::Terf {
        return Err(CliError::msg(
            "[mp2] r0_sweep requires attenuator = \"terf\" (r0 is meaningless for erf)".to_string(),
        ));
    }
    if cfg.mp2.r0.is_some() {
        eprintln!("warning: [mp2] r0 is ignored when r0_sweep is set");
    }
    Ok(Some(s))
}

/// `[mp2] r0_sweep`: one `rs_mp2_lr_rpa_r0_scan` call. The reference SCF,
/// the Coulomb RI intermediates and MP2, and (for `mixed-rings`) the Coulomb dRPA are
/// built once; each r0 adds its terfc set and attenuated dRPA. One printed
/// block per (r0, formulation), r0-major. `[mp2] terf_omega` holds ω fixed
/// across the sweep; unset keeps ω = 1/(r0·√2) at every r0.
fn run_rs_mp2_rpa_r0_sweep(
    ctx: &RsScanCtx<'_>,
    mut rs_cfg: ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    r0s_ang: &[f64],
    forms: &[ferric_rpa::RsMp2RpaFormulation],
) -> Result<(), CliError> {
    let cfg = ctx.cfg;
    let ang2bohr = ferric_core::units::ANGSTROM_TO_BOHR;
    rs_cfg.terf_omega = cfg
        .mp2
        .terf_omega
        .map(|w| w * ferric_core::units::BOHR_INV_PER_ANG_INV);
    let r0s: Vec<f64> = r0s_ang.iter().map(|r| r * ang2bohr).collect();
    let results = ferric_rpa::rs_mp2_rpa::rs_mp2_lr_rpa_r0_scan_on(
        ctx.dfbs, ctx.result, &rs_cfg, &r0s, forms,
    )
    .map_err(CliError::msg)?;
    print_r0_points(ctx, &rs_cfg, r0s_ang, forms, &results);
    Ok(())
}

/// One printed block per (r0, formulation) of a terf r0 scan, r0-major.
fn print_r0_points(
    ctx: &RsScanCtx<'_>,
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    r0s_ang: &[f64],
    forms: &[ferric_rpa::RsMp2RpaFormulation],
    results: &[ferric_rpa::RsMp2RpaResult],
) {
    let cfg = ctx.cfg;
    let n = results.len();
    for (k, r) in results.iter().enumerate() {
        let (i, j) = (k / forms.len(), k % forms.len());
        let mut point = rs_cfg.clone();
        point.attenuator = ferric_rpa::rs_mp2_rpa::Attenuator::Terf;
        point.formulation = forms[j];
        point.r0 = r0s_ang[i] * ferric_core::units::ANGSTROM_TO_BOHR;
        // The ω this point used: [mp2] terf_omega, else 1/(r0·√2) from r0.
        let omega_bohr = point
            .terf_omega
            .unwrap_or(1.0 / (point.r0 * std::f64::consts::SQRT_2));
        let omega_ang_inv = omega_bohr / ferric_core::units::BOHR_INV_PER_ANG_INV;
        println!(
            "\n===== r0 sweep point {}/{}: r0 = {:.4} Å, {:?} =====",
            k + 1,
            n,
            r0s_ang[i],
            forms[j]
        );
        print_rs_mp2_rpa_block(
            cfg,
            ctx.bs,
            ctx.prep,
            ctx.aux_name,
            ctx.result,
            &point,
            omega_ang_inv,
            r0s_ang[i],
            ctx.scf_cert,
            r,
            true,
        );
    }
}

/// The ω axis of a printed ω scan: the ω values (Å⁻¹) and what they mean.
/// With `attenuator` Erf each ω is the erf/erfc split; with Terf each ω is
/// the decoupled seam sharpness at `r0_ang`.
#[derive(Clone, Copy)]
struct OmegaAxis<'a> {
    attenuator: ferric_rpa::rs_mp2_rpa::Attenuator,
    omegas_ang: &'a [f64],
    r0_ang: f64,
}

/// One printed block per (ω, formulation) of an ω scan, ω-major.
fn print_omega_points(
    ctx: &RsScanCtx<'_>,
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    axis: OmegaAxis<'_>,
    forms: &[ferric_rpa::RsMp2RpaFormulation],
    results: &[ferric_rpa::RsMp2RpaResult],
) {
    use ferric_rpa::rs_mp2_rpa::Attenuator;
    let OmegaAxis {
        attenuator,
        omegas_ang,
        r0_ang,
    } = axis;
    let to_bohr = ferric_core::units::BOHR_INV_PER_ANG_INV;
    let n = results.len();
    for (k, r) in results.iter().enumerate() {
        let (i, j) = (k / forms.len(), k % forms.len());
        let mut point = rs_cfg.clone();
        point.attenuator = attenuator;
        point.formulation = forms[j];
        match attenuator {
            Attenuator::Erf => point.omega = omegas_ang[i] * to_bohr,
            Attenuator::Terf => point.terf_omega = Some(omegas_ang[i] * to_bohr),
        }
        println!(
            "\n===== scan point {}/{}: ω = {:.4} Å⁻¹, {:?} =====",
            k + 1,
            n,
            omegas_ang[i],
            forms[j]
        );
        print_rs_mp2_rpa_block(
            ctx.cfg,
            ctx.bs,
            ctx.prep,
            ctx.aux_name,
            ctx.result,
            &point,
            omegas_ang[i],
            r0_ang,
            ctx.scf_cert,
            r,
            true,
        );
    }
}

/// `[mp2] attenuator` of an rs-mp2-rpa scan, and whether it is `"both"`
/// (erf omega_scan + terf r0_sweep on one SCF and one Coulomb stage; the run
/// is charged and configured as terf).
fn rs_scan_attenuator(
    cfg: &Config,
) -> Result<(ferric_rpa::rs_mp2_rpa::Attenuator, bool), CliError> {
    use ferric_rpa::rs_mp2_rpa::Attenuator;
    match cfg.mp2.attenuator_name() {
        "erf" => Ok((Attenuator::Erf, false)),
        "terf" => Ok((Attenuator::Terf, false)),
        "both" => Ok((Attenuator::Terf, true)),
        other => Err(CliError::msg(format!(
            "unknown [mp2] attenuator = \"{other}\"; expected \"erf\", \"terf\" or \"both\""
        ))),
    }
}

/// `[mp2] attenuator = "both"`: the erf `omega_scan` and the terf `r0_sweep`
/// in one `rs_mp2_lr_rpa_erf_terf_scan_on` call, printed erf blocks first.
fn run_rs_mp2_rpa_both(
    ctx: &RsScanCtx<'_>,
    rs_cfg: &ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig,
    erf_axis: OmegaAxis<'_>,
    forms: &[ferric_rpa::RsMp2RpaFormulation],
) -> Result<(), CliError> {
    let need =
        || CliError::msg("[mp2] attenuator = \"both\" needs omega_scan (erf) and r0_sweep (terf)");
    let r0s_ang = parse_r0_sweep(ctx.cfg, rs_cfg.attenuator)?.ok_or_else(need)?;
    if ctx.cfg.mp2.omega_scan.is_none() {
        return Err(need());
    }
    let to_bohr = ferric_core::units::BOHR_INV_PER_ANG_INV;
    let omegas: Vec<f64> = erf_axis.omegas_ang.iter().map(|w| w * to_bohr).collect();
    let r0s: Vec<f64> = r0s_ang
        .iter()
        .map(|r| r * ferric_core::units::ANGSTROM_TO_BOHR)
        .collect();
    let grid = ferric_rpa::ErfTerfGrid {
        omegas: &omegas,
        r0s: &r0s,
    };
    let (erf, terf) = ferric_rpa::rs_mp2_rpa::rs_mp2_lr_rpa_erf_terf_scan_on(
        ctx.dfbs, ctx.result, rs_cfg, grid, forms,
    )
    .map_err(CliError::msg)?;
    print_omega_points(ctx, rs_cfg, erf_axis, forms, &erf);
    print_r0_points(ctx, rs_cfg, &r0s_ang, forms, &terf);
    Ok(())
}

/// `[mp2] omega_scan` / `formulations`: one `rs_mp2_lr_rpa_scan` call (one
/// reference SCF, one Coulomb stage), then one printed block per (ω,
/// formulation), ω-major. Keys were validated by
/// `Mp2Cfg::validate_rs_scan_keys`; the names are re-parsed strictly here.
fn run_rs_mp2_rpa_scan(ctx: &RsScanCtx<'_>) -> Result<(), CliError> {
    use ferric_rpa::rs_mp2_rpa::Attenuator;
    let RsScanCtx { cfg, mol, .. } = *ctx;
    let forms = cfg.mp2.rs_formulations().map_err(CliError::msg)?;
    let (attenuator, both) = rs_scan_attenuator(cfg)?;
    let omegas_ang: Vec<f64> = cfg
        .mp2
        .omega_scan
        .clone()
        .unwrap_or_else(|| vec![cfg.mp2.omega_per_angstrom()]);
    let r0_ang = cfg
        .mp2
        .r0
        .unwrap_or(ferric_rpa::rs_mp2_rpa::DEFAULT_R0_BOHR / ferric_core::units::ANGSTROM_TO_BOHR);
    let rs_cfg = ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig {
        attenuator,
        r0: r0_ang * ferric_core::units::ANGSTROM_TO_BOHR,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        rings: cfg.mp2.rs_rings(),
        lr_aux_threshold: cfg.mp2.lr_aux_threshold,
        lr_local_fit: cfg.mp2.lr_local("rs-mp2-rpa").map_err(CliError::Msg)?,
        drpa: cfg
            .rpa
            .rs_mp2_rpa_drpa(ctx.budget_bytes)
            .map_err(CliError::msg)?,
        ..Default::default()
    };
    for line in rs_mp2_rpa_notices(matches!(attenuator, Attenuator::Terf)) {
        eprintln!("[warning] {line}");
    }
    print_rs_frequency_grid(&rs_cfg, mol, ctx.result)?;
    let mut axis = OmegaAxis {
        attenuator,
        omegas_ang: &omegas_ang,
        r0_ang,
    };
    if both {
        axis.attenuator = Attenuator::Erf;
        return run_rs_mp2_rpa_both(ctx, &rs_cfg, axis, &forms);
    }
    // terf without omega_scan is an r0 run (a sweep, or the one configured
    // r0): ω follows r0 unless terf_omega is set. Sending it through the ω
    // scan instead would read [mp2] omega (default 0.42) as a decoupled
    // terf_omega and drop the curvature link without saying so.
    let r0s_ang = match parse_r0_sweep(cfg, attenuator)? {
        Some(s) => Some(s),
        None if attenuator == Attenuator::Terf && cfg.mp2.omega_scan.is_none() => {
            Some(vec![r0_ang])
        }
        None => None,
    };
    if let Some(r0s_ang) = r0s_ang {
        return run_rs_mp2_rpa_r0_sweep(ctx, rs_cfg, &r0s_ang, &forms);
    }
    let to_bohr = ferric_core::units::BOHR_INV_PER_ANG_INV;
    let omegas: Vec<f64> = omegas_ang.iter().map(|w| w * to_bohr).collect();
    let results = ferric_rpa::rs_mp2_rpa::rs_mp2_lr_rpa_scan_on(
        ctx.dfbs, ctx.result, &rs_cfg, &omegas, &forms,
    )
    .map_err(CliError::msg)?;
    print_omega_points(ctx, &rs_cfg, axis, &forms, &results);
    Ok(())
}

/// `method.kind = "scs-mp2"`. Extracted verbatim from the former `main()`
/// `"scs-mp2" => { ... }` match arm.
fn run_scs_mp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let scs_config = scs_mp2_config(cfg, mol, budget_bytes);
    let scs_result = scs_mp2_on(&dfbs, result, &scs_config)?;
    println!(
        "SCS-MP2/{} (aux: {}, c_OS={:.3}, c_SS={:.3}) on {}",
        bs.name, aux_name, scs_config.c_os, scs_config.c_ss, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  SCS corr   = {:.10} Hartree", scs_result.scs_corr);
    println!("  E_OS       = {:.10} Hartree", scs_result.e_os);
    println!("  E_SS       = {:.10} Hartree", scs_result.e_ss);
    println!("  Total      = {:.10} Hartree", scs_result.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::scs_mp2_certificate(scf_cert, aux_name, &scs_config),
        "SCS-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "scs-mp2",
            scs_result.total_energy,
            serde_json::json!({
                "e_corr": scs_result.scs_corr,
                "e_os": scs_result.e_os,
                "e_ss": scs_result.e_ss,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "scs-mp2-2terfc"`. Extracted verbatim from the former
/// `main()` `"scs-mp2-2terfc" => { ... }` match arm.
fn run_scs_mp2_2terfc(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let scs_config = scs_2terfc_config(cfg, mol, bs, budget_bytes)?;
    let r0_bonded_ang = scs_config.r0_bonded * ferric_core::units::BOHR_TO_ANGSTROM;
    let r0_nonbonded_ang = scs_config.r0_nonbonded * ferric_core::units::BOHR_TO_ANGSTROM;
    let scs_result = scs_mp2_2terfc_on(&dfbs, result, &scs_config)?;
    println!(
        "SCS-MP2(2terfc)/{} (aux: {}, r0(1)={:.3} Å, r0(2)={:.3} Å, c_OS={:.3}, c_SS={:.3}) on {}",
        bs.name,
        aux_name,
        r0_bonded_ang,
        r0_nonbonded_ang,
        scs_config.c_os,
        scs_config.c_ss,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  SCS corr   = {:.10} Hartree", scs_result.scs_corr);
    println!("  E_OS       = {:.10} Hartree", scs_result.e_os);
    println!("  E_SS       = {:.10} Hartree", scs_result.e_ss);
    println!("  Total      = {:.10} Hartree", scs_result.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::scs_mp2_2terfc_certificate(
        scf_cert,
        &aux_name,
        &scs_config,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "scs-mp2-2terfc",
            scs_result.total_energy,
            serde_json::json!({
                "e_corr": scs_result.scs_corr,
                "e_os": scs_result.e_os,
                "e_ss": scs_result.e_ss,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// Run-time notices for `rs-mp2-rpa`. The implementation is Proven at the
/// default omega against PySCF (see `site/src/reference/validation.md`); the
/// omega parameterization is not benchmarked, and the terf/terfc split has no
/// reference-code comparison. Not a `warning` of the method table, which is
/// reserved for kinds that are not Proven.
fn rs_mp2_rpa_notices(terf: bool) -> Vec<String> {
    let mut out = vec![
        "rs-mp2-rpa: the energy at a given omega is validated against PySCF (see \
         site/src/reference/validation.md); the choice of omega is not. The default 0.420 1/A \
         is the erfc-optimal value of attenuated MP2 in aug-cc-pVDZ; on benchmarks ACONF ties \
         RI-MP2 at omega <= 0.3 1/A and the aug-cc-pVTZ criterion was met only marginally on \
         one small subset, so interaction energies on new systems are unbenchmarked."
            .to_string(),
    ];
    if terf {
        out.push(
            "rs-mp2-rpa with attenuator = \"terf\": the terf/terfc split is checked only by its \
             exact limits and the split identity, not against another code."
                .to_string(),
        );
    }
    out
}

/// Print the notices of a run that uses an attenuated MP2 method's fitted
/// parameters outside the setting they were fitted in
/// ([`ferric_mp2::parameter_fit`]), for every task. The implementations are
/// Proven (narrow); their parameterizations are not benchmarked here, so this
/// is not a `warning` of the method table. A run that names every parameter
/// itself is told nothing, except for MP2-V, whose notice also covers named ones.
fn warn_parameters_outside_fit(cfg: &Config, mol: &Molecule) {
    for line in parameter_fit_notices(cfg, mol) {
        eprintln!("[warning] {line}");
    }
}

/// The lines of [`warn_parameters_outside_fit`].
fn parameter_fit_notices(cfg: &Config, mol: &Molecule) -> Vec<String> {
    use ferric_mp2::parameter_fit as fit;
    let mp2 = &cfg.mp2;
    let set = match cfg.method.kind.as_str() {
        "mp2-v" => Some(fit::MP2_V),
        "scs-mp2-2terfc" => {
            let named = [mp2.r0_bonded, mp2.r0_nonbonded, mp2.c_os, mp2.c_ss];
            named
                .iter()
                .any(Option::is_none)
                .then_some(fit::SCS_MP2_2TERFC)
        }
        "att-rimp2" => match mp2.att_rimp2_op() {
            Ok(config::AttRimp2Op::Erfc) => mp2.omega.is_none().then_some(fit::ATT_MP2_ERFC),
            Ok(config::AttRimp2Op::Terfc) => mp2.att_r0.is_none().then_some(fit::ATT_MP2_TERFC),
            Err(_) => None,
        },
        _ => None,
    };
    let Some(set) = set else {
        return Vec::new();
    };
    let mut out = set.notices(
        cfg.basis.name.as_deref(),
        mp2.frozen_core.resolve(mol),
        mol.auto_frozen_core(),
    );
    let erfc = mp2
        .mp2v_attenuator
        .as_deref()
        .is_some_and(|a| a.trim().eq_ignore_ascii_case("erfc"));
    if set == fit::MP2_V && erfc {
        out.push(
            "MP2-V with the erfc attenuator: the fitted (r0, b, C) belong to terfc and do \
             not transfer to erfc."
                .to_string(),
        );
    }
    out
}

/// `method.kind = "mp2-v"`: attenuated MP2 + long-range VV10 dispersion
/// ("MP2-V", Goldey/Belzunces/Head-Gordon, JCTC 11, 4159 (2015)).
///
/// Structured after `run_att_rimp2`/`run_scs_mp2_2terfc` (same aux-basis
/// resolution, same Å→Bohr boundary, same print block) with two additions the
/// library API forces:
///
///  * MP2-V's VV10 half needs the **unprepared** `BasisSet` (`obs_bs`) on top
///    of the `PreparedBasis`, because it evaluates AOs and their gradients on a
///    real-space grid (`ferric_dft::ao_grid::eval_basis_and_grad_on_points`),
///    which the shell-list form carries and `PreparedBasis` does not. `bs` was
///    already threaded to every arm, so this costs nothing.
///  * Spin dispatch, following the `run_ccsd` precedent exactly: branch on
///    `result.spin` and call the matching library entry point. The open-shell
///    reference itself comes from `main()`'s pre-arm SCF, whose UHF
///    route every open-shell kind takes (the shared
///    `solve_rhf` ignores multiplicity and fails outright on an odd-electron
///    molecule). So `result` is already UHF here for `multiplicity > 1`; this
///    function never re-solves.
fn run_mp2_v(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let att_cfg = cfg
        .mp2
        .build_att_vv10_config(mol, budget_bytes)
        .map_err(CliError::msg)?;

    // Dispatch on the reference's spin, exactly as `run_ccsd` does. The two
    // library entry points reject the wrong spin (a restricted result routed
    // through the unrestricted path would silently take the alpha orbitals as
    // an independent spin channel), so this branch is a correctness gate, not
    // an optimization.
    let is_closed_shell = matches!(result.spin, ferric_scf::result::Spin::Restricted);
    // Padded to the same width as the other row labels below ("attMP2corr").
    let ref_label = if is_closed_shell {
        "RHF energy "
    } else {
        "SCF energy "
    };
    let mp2v = if is_closed_shell {
        att_mp2_vv10_on(&dfbs, result, &att_cfg)
    } else {
        u_att_mp2_vv10_on(&dfbs, result, &att_cfg)
    }?;

    // The library flags this itself; surface it rather than let a user read an
    // open-shell number as if the parameters had been fitted for it.
    if mp2v.is_open_shell_extrapolation() {
        eprintln!("[warning] {}", ferric_mp2::parameter_fit::MP2_V_OPEN_SHELL);
    }

    let attenuator = match att_cfg.attenuator {
        AttVv10Attenuator::Terfc => "terfc",
        AttVv10Attenuator::Erfc => "erfc",
    };
    let damping = match att_cfg.vv10_damping {
        ferric_dft::vv10::Vv10Damping::Terfc { .. } => "terfc",
        ferric_dft::vv10::Vv10Damping::None => "none",
    };
    // Decoupled seam sharpness (2026-08): echo it in the boundary unit (Å⁻¹)
    // so a sweep's output is self-describing; the linked default prints
    // nothing extra (byte-identical behavior, no new label to misread).
    let omega_note = match att_cfg.omega {
        Some(w_bohr_inv) => format!(
            ", omega={:.4} Å⁻¹ (decoupled; UNPARAMETERIZED — b was fitted at the linked width)",
            w_bohr_inv / ferric_core::units::BOHR_INV_PER_ANG_INV
        ),
        None => String::new(),
    };
    println!(
        "MP2-V({attenuator})/{} (aux: {}, r0={:.3} Å{omega_note}, b={:.3}, C={:.4}, VV10 damping: {damping}) on {}",
        bs.name,
        aux_name,
        att_cfg.r0_angstrom(),
        att_cfg.vv10.b,
        att_cfg.vv10.c,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  {ref_label}= {:.10} Hartree", mp2v.e_hf);
    println!("  attMP2corr = {:.10} Hartree", mp2v.e_c_att_mp2);
    match &mp2v.spin_components {
        AttVv10SpinComponents::Restricted(s) => {
            println!("  E_OS       = {:.10} Hartree", s.e_os);
            println!("  E_SS       = {:.10} Hartree", s.e_ss);
        }
        AttVv10SpinComponents::Unrestricted(u) => {
            println!("  E_aa       = {:.10} Hartree", u.e_aa);
            println!("  E_bb       = {:.10} Hartree", u.e_bb);
            println!("  E_ab       = {:.10} Hartree", u.e_ab);
        }
    }
    println!("  VV10 E_nl  = {:.10} Hartree", mp2v.e_nl_vv10);
    println!("  NLC grid   = {} points", mp2v.n_nlc_points);
    println!("  Total      = {:.10} Hartree", mp2v.total);
    let cert = print_certificate(&ferric_mp2::certificate::mp2_v_certificate(
        scf_cert, &aux_name, &att_cfg,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "mp2-v",
            mp2v.total,
            serde_json::json!({
                "e_corr": mp2v.total - result.energy,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// The `CcConfig` for the closed-shell CCSD kinds (`ccsd`, `ccsd(t)`):
/// `[mp2] frozen_core`, the memory budget, and `[cc] ladder`.
fn closed_shell_cc_config(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> Result<CcConfig, CliError> {
    Ok(CcConfig {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ladder: cfg.cc_ladder().map_err(CliError::msg)?,
        ..Default::default()
    })
}

/// The particle-particle ladder route closed-shell CCSD took, as printed:
/// `"dense (auto)"`, `"ri, block 19 (ri)"`, ... — the configured setting in
/// parentheses, so an `auto` run says which way it went. Read from the result
/// itself, not re-planned. `None` for solvers without a ladder choice.
fn ladder_label(cc_result: &ferric_cc::CcResult, cc_config: &CcConfig) -> Option<String> {
    use ferric_cc::ccsd_closed_shell::LadderRoute;
    let setting = cc_config.ladder.as_str();
    cc_result.ladder_route.map(|r| match r {
        LadderRoute::Dense => format!("dense ({setting})"),
        LadderRoute::Ri { block } => format!("ri, block {block} ({setting})"),
    })
}

/// `method.kind = "ccsd"`. Extracted verbatim from the former `main()`
/// `"ccsd" => { ... }` match arm. A UHF reference goes to [`run_u_ccsd`].
fn run_ccsd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    if matches!(result.spin, ferric_scf::result::Spin::Unrestricted) {
        run_u_ccsd(cfg, sys, bs, result, budget_bytes, scf_cert, false)?;
        return Ok(());
    }
    require_restricted(result, "ccsd")?;
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let cc_config = closed_shell_cc_config(cfg, mol, budget_bytes)?;
    // Dispatch on the reference's spin. Both solvers compute the SAME CCSD
    // energy, but the spin-adapted one works in spatial orbitals (no/nv) rather
    // than spin orbitals (2no/2nv), so its O(N^6) VVVV block is 16x smaller —
    // measured ~8-10x faster at cc-pVDZ, and it is the algorithm PySCF's
    // `cc.CCSD` uses. Routing every closed-shell job through the spin-orbital
    // path was leaving that on the floor: water/aug-cc-pVDZ was 24.7 s here vs
    // 1.1 s for PySCF RCCSD, and only ~2.5x of that was implementation.
    // A UHF reference went to `run_u_ccsd` above and any other open-shell
    // reference was refused, so this is always the spin-adapted solver.
    let solver = "spin-adapted";
    let fno = fno_truncate(cfg, &dfbs, result, &cc_config)?;
    let cc_ref = fno.as_ref().map_or(result, |f| &f.reference);
    let delta_mp2 = fno.as_ref().map_or(0.0, |f| f.delta_mp2);
    let cc_result = ccsd_closed_shell_on(&dfbs, cc_ref, &cc_config)?;
    let ladder = ladder_label(&cc_result, &cc_config);
    println!(
        "CCSD/{} (aux: {}, {solver}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    if let Some(l) = &ladder {
        println!("  ladder     = {l}");
    }
    println!("  RHF energy = {:.10} Hartree", result.energy);
    if let Some(f) = &fno {
        println!("  {}", f.summary());
        println!(
            "  CCSD corr (FNO space) = {:.10} Hartree",
            cc_result.correlation_energy
        );
    }
    let e_ccsd = cc_result.correlation_energy + delta_mp2;
    println!("  CCSD corr  = {e_ccsd:.10} Hartree");
    println!("  Total      = {:.10} Hartree", result.energy + e_ccsd);
    let cert = if fno.is_some() {
        // The CCSD energy anchor does not cover a truncated virtual space.
        print_certificate(&ferric_cc::certificate::cc_certificate_fno(
            "ccsd",
            scf_cert,
            aux_name,
            &cc_config,
            &cc_result,
            fno.as_ref(),
        ))
    } else {
        print_certificate(&ferric_core::certificate::with_anchor_envelope(
            ferric_cc::certificate::cc_certificate(
                "ccsd", scf_cert, aux_name, &cc_config, &cc_result,
            ),
            "CCSD",
            mol,
            bs,
            Some(&aux_bs),
        ))
    };
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "ccsd",
            result.energy + e_ccsd,
            serde_json::json!({
                "e_corr": e_ccsd,
                "fno": fno_log(fno.as_ref()),
                "ladder": ladder,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "linlccd"`. Linearized ladder CCD on the converged
/// closed-shell reference, in the ladder variant `[mp2] linlccd_variant`
/// (`hh` default = LinLCCD(hh); `drivers-only` reproduces RI-MP2; `full`
/// adds the pp ladder with CCD-like VVVV memory).
///
/// Canonical by default: the closed-shell spin-adapted RI
/// `ferric_cc::linlccd::linlccd` (`[mp2] linlccd_integrals = "ri"`), or the
/// exact-integral spin-orbital `ferric_cc::linlccd_exact::linlccd_exact`
/// (`"exact"`, no aux basis); both support all three variants and are
/// preflighted before the SCF (`preflight_linlccd`). With `[local] scheme = "amplitude-threshold"`
/// it is the amplitude-threshold LinLCCD in the localized basis
/// (`ferric_cc::linlccd_amplitude`); `eps = 0` reproduces the exact method of
/// the same variant. Aux basis as `run_ccsd` (`[mp2] auxbasis`, default
/// `cc-pvdz-ri`).
fn run_linlccd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    // The closed-shell route below calls `eps_r()`/`mos_r()`, which assert on
    // `Spin::Restricted`: an open-shell molecule (a UHF reference, see
    // `solve_open_shell_reference`) takes the spin-blocked solver instead.
    if !matches!(result.spin, ferric_scf::result::Spin::Restricted) {
        return run_u_linlccd(cfg, sys, bs, result, budget_bytes, scf_cert);
    }
    let variant = cfg.mp2.linlccd_variant().map_err(CliError::msg)?;
    let integrals = cfg.mp2.linlccd_integrals().map_err(CliError::msg)?;
    let model = cfg.local_model().map_err(CliError::msg)?;
    let method = format!("LinLCCD({})", variant.as_str());
    let aux = linlccd_aux(cfg, sys, integrals)?;
    let dfbs = aux.as_ref().map(|(_, dfbs)| dfbs);
    let cc_config = CcConfig {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let canonical = || linlccd_canonical(sys, result, dfbs, &cc_config, variant);
    let (e_corr, local, cg_converged, lambda_boys) = match &model {
        None => {
            let e = canonical()?;
            println!("{}", model_label(&method, None));
            (e, None, true, Default::default())
        }
        Some(m) => local_linlccd(m, dfbs, result, &cc_config, variant, &method)?,
    };
    // `[local] reference = true`: the exact LinLCCD of the same variant (the
    // canonical solve), and the local error against it.
    let e_ref = match &model {
        Some(m) if m.reference => {
            Some(canonical().map_err(|e| CliError::msg(format!("exact LinLCCD reference: {e}")))?)
        }
        _ => None,
    };
    if model.is_some() {
        for line in local_reference_lines(
            e_corr,
            e_ref,
            "E_corr(exact)",
            "threshold error",
            "~linear in eps",
        ) {
            println!("{line}");
        }
    }
    let aux_name = aux.as_ref().map(|(name, _)| name.as_str());
    println!(
        "{method}/{} ({}) on {}",
        bs.name,
        aux_name.map_or("exact integrals".to_string(), |name| format!("aux: {name}")),
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  LinLCCD corr = {e_corr:.10} Hartree");
    println!("  Total      = {:.10} Hartree", result.energy + e_corr);
    let cert = ferric_cc::certificate::linlccd_certificate(
        scf_cert,
        aux_name,
        cc_config.frozen_core,
        variant,
        local.as_ref().map(|l| (l.eps, l.keep_fraction)),
        None,
        cg_converged,
    );
    let cert = match &local {
        Some(l) => ferric_mp2::certificate::with_localization(cert, &l.maps, &lambda_boys),
        None => cert,
    };
    let cert = print_certificate(&cert);
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "linlccd",
            result.energy + e_corr,
            serde_json::json!({
                "variant": variant.as_str(),
                "integrals": integrals.as_str(),
                "e_corr": e_corr,
                // null unless a local run opted in to the exact reference
                "e_corr_exact": e_ref,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": local_json(local.as_ref()),
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "linlccd"` on an open-shell molecule: the spin-blocked RI
/// solver ([`ferric_cc::linlccd_u::u_linlccd_on`]) on the UHF reference, the
/// same library call as Python `run_linlccd` at multiplicity > 1. `hh` and
/// `drivers-only` only, RI integrals only, and no `[local]`
/// (`Config::validate_local` refuses those before the SCF; the entry refuses
/// `full` and a reference that is not a converged UHF one).
fn run_u_linlccd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let variant = cfg.mp2.linlccd_variant().map_err(CliError::msg)?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let cc_config = CcConfig {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let r = ferric_cc::linlccd_u::u_linlccd_on(&dfbs, result, &cc_config, variant)?;
    let e_corr = r.correlation_energy;
    println!(
        "U-LinLCCD({})/{} (aux: {aux_name}) on {}",
        variant.as_str(),
        bs.name,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  mult       = {}", mol.multiplicity);
    println!("  UHF energy = {:.10} Hartree", result.energy);
    println!("  LinLCCD corr = {e_corr:.10} Hartree");
    println!("  Total      = {:.10} Hartree", result.energy + e_corr);
    let cert = print_certificate(&ferric_cc::certificate::linlccd_certificate(
        scf_cert,
        Some(&aux_name),
        cc_config.frozen_core,
        variant,
        None,
        None,
        true,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "linlccd",
            result.energy + e_corr,
            serde_json::json!({
                "reference": "UHF",
                "variant": variant.as_str(),
                "integrals": "ri",
                "e_corr": e_corr,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// The RI aux basis of a `linlccd` run: [`correlation_aux`] under
/// `linlccd_integrals = "ri"`, `None` under `"exact"` (which fits nothing).
fn linlccd_aux<'s>(
    cfg: &Config,
    sys: &'s PreparedSystem,
    integrals: LinLccdIntegrals,
) -> Result<Option<(String, PreparedAux<'s>)>, CliError> {
    match integrals {
        LinLccdIntegrals::Ri => Ok(Some(correlation_aux(cfg, sys)?)),
        LinLccdIntegrals::Exact => Ok(None),
    }
}

/// The canonical LinLCCD correlation energy: the closed-shell RI solver on
/// `dfbs`, or with no aux basis the exact-integral spin-orbital route.
fn linlccd_canonical(
    sys: &PreparedSystem,
    result: &ferric_scf::result::ScfResult,
    dfbs: Option<&PreparedAux<'_>>,
    cc: &CcConfig,
    variant: ferric_cc::linlccd::LadderVariant,
) -> Result<f64, CliError> {
    let r = match dfbs {
        Some(dfbs) => linlccd_on(dfbs, result, cc, variant)?,
        None => ferric_cc::linlccd_exact::linlccd_exact(
            sys.mol(),
            sys.basis(),
            sys.op(),
            result,
            cc,
            variant,
        )?,
    };
    Ok(r.correlation_energy)
}

/// The `[local]` amplitude-threshold LinLCCD of `run_linlccd`: energy, the
/// printed local record and whether the PCG converged. It needs the RI aux
/// basis (`Config::validate_local` refuses `[local]` with the exact route
/// first; this is the library-level guard).
fn local_linlccd(
    m: &config::LocalModel,
    dfbs: Option<&PreparedAux<'_>>,
    result: &ferric_scf::result::ScfResult,
    cc: &CcConfig,
    variant: ferric_cc::linlccd::LadderVariant,
    method: &str,
) -> Result<
    (
        f64,
        Option<LocalPrint>,
        bool,
        ferric_mo::boys::LambdaBoysReport,
    ),
    CliError,
> {
    use ferric_cc::linlccd_amplitude::{amplitude_linlccd_on, AmplitudeLinLccdConfig};
    let dfbs = dfbs.ok_or_else(|| {
        CliError::msg(
            "[local] LinLCCD runs on RI integrals; [mp2] linlccd_integrals = \"exact\" has \
             no local form"
                .to_string(),
        )
    })?;
    let eps = m.eps[0];
    let r = amplitude_linlccd_on(
        dfbs,
        result,
        &AmplitudeLinLccdConfig {
            eps,
            switch_ratio: m.switch_ratio,
            fock_screen: m.fock_screen,
            lambda_boys: m.lambda_boys,
            localization: m.localization,
            frozen_core: cc.frozen_core,
            eri3_budget_bytes: cc.memory_budget_bytes,
            ..Default::default()
        },
        variant,
    )?;
    let local = LocalPrint {
        eps,
        maps: m.maps(),
        keep_fraction: r.keep_fraction,
        integral_direct: false,
    };
    println!("{}", model_label(method, Some(&local)));
    println!(
        "  keep {:.4}  cg {}  relres {:.2e}  converged {}",
        r.keep_fraction, r.cg_iterations, r.cg_relres, r.cg_converged
    );
    if !r.cg_converged {
        eprintln!(
            "warning: local LinLCCD PCG did not converge (relres {:.2e} after {} iterations)",
            r.cg_relres, r.cg_iterations
        );
    }
    Ok((r.e_corr, Some(local), r.cg_converged, r.lambda_boys))
}

/// The `[mp2] auxbasis` (default [`correlation_aux_name`]) name and
/// its basis prepared on `sys`, or the error on failure. Shared by
/// the arms below, which resolve their RI aux exactly as `run_ccsd` does.
fn correlation_aux<'s>(
    cfg: &Config,
    sys: &'s PreparedSystem,
) -> Result<(String, PreparedAux<'s>), CliError> {
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    Ok((aux_name.to_string(), dfbs))
}

/// Refuse a non-restricted reference for a closed-shell-only arm with a clear
/// message instead of letting an `eps_r()`/`mos_r()` assert fire as a panic.
/// `Config::validate_multiplicity` already refuses multiplicity > 1 up front;
/// this is the backstop.
fn require_restricted(result: &ferric_scf::result::ScfResult, kind: &str) -> Result<(), CliError> {
    if !matches!(result.spin, ferric_scf::result::Spin::Restricted) {
        return Err(CliError::msg(format!(
            "method.kind = \"{kind}\" requires a closed-shell (RHF) reference"
        )));
    }
    Ok(())
}

/// `method.kind = "ccd"`. RI-CCD (`ferric_cc::ccd::ccd`, spin-adapted) on
/// the converged closed-shell reference; aux and frozen core from `[mp2]`
/// like `ccsd`. Same library call as Python `run_ccd`.
fn run_ccd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    require_restricted(result, "ccd")?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let cc_config = CcConfig {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let cc_result = ccd_on(&dfbs, result, &cc_config)?;
    let total = result.energy + cc_result.correlation_energy;
    println!(
        "CCD/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!(
        "  CCD corr   = {:.10} Hartree",
        cc_result.correlation_energy
    );
    println!("  Total      = {total:.10} Hartree");
    let cert = print_certificate(&ferric_cc::certificate::cc_certificate(
        "ccd", scf_cert, &aux_name, &cc_config, &cc_result,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "ccd",
            total,
            serde_json::json!({
                "e_corr": cc_result.correlation_energy,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "ccsd(t)"`. Spin-adapted closed-shell CCSD
/// (`ccsd_closed_shell`) whose SPATIAL amplitudes feed the spin-adapted (T)
/// (`ccsd_t_closed_shell`) directly -- the same pair of calls as Python
/// `run_ccsd_t`. Prints E_CCSD (correlation), E_(T) and the total
/// `E_RHF + E_CCSD + E_(T)`.
///
/// The TOML spelling is `kind = "ccsd(t)"`: parentheses are ordinary
/// characters inside a TOML string, and it is the name the method goes by.
fn run_ccsd_t(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    if matches!(result.spin, ferric_scf::result::Spin::Unrestricted) {
        run_u_ccsd(cfg, sys, bs, result, budget_bytes, scf_cert, true)?;
        return Ok(());
    }
    require_restricted(result, "ccsd(t)")?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let cc_config = closed_shell_cc_config(cfg, mol, budget_bytes)?;
    let fno = fno_truncate(cfg, &dfbs, result, &cc_config)?;
    let cc_ref = fno.as_ref().map_or(result, |f| &f.reference);
    let delta_mp2 = fno.as_ref().map_or(0.0, |f| f.delta_mp2);
    let cc_result = ccsd_closed_shell_on(&dfbs, cc_ref, &cc_config)?;
    let e_t = ccsd_t_closed_shell_on(&dfbs, cc_ref, &cc_result, &cc_config)?;
    let e_ccsd = cc_result.correlation_energy + delta_mp2;
    let ladder = ladder_label(&cc_result, &cc_config).unwrap_or_default();
    let total = result.energy + e_ccsd + e_t;
    println!(
        "CCSD(T)/{} (aux: {}, spin-adapted) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  ladder     = {ladder}");
    println!("  RHF energy = {:.10} Hartree", result.energy);
    if let Some(f) = &fno {
        println!("  {}", f.summary());
        println!(
            "  CCSD corr (FNO space) = {:.10} Hartree",
            cc_result.correlation_energy
        );
    }
    println!("  CCSD corr  = {e_ccsd:.10} Hartree");
    println!("  (T) corr   = {e_t:.10} Hartree");
    println!("  Total      = {total:.10} Hartree");
    let cert = print_certificate(&ferric_cc::certificate::cc_certificate_fno(
        "ccsd(t)",
        scf_cert,
        &aux_name,
        &cc_config,
        &cc_result,
        fno.as_ref(),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "ccsd(t)",
            total,
            serde_json::json!({
                "e_corr": e_ccsd + e_t,
                "e_ccsd_corr": e_ccsd,
                "e_t": e_t,
                "fno": fno_log(fno.as_ref()),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// The `[cc] fno_threshold` truncation for a closed-shell `ccsd`/`ccsd(t)`
/// run, or `None` when the key is absent (the canonical method, untouched).
fn fno_truncate(
    cfg: &Config,
    dfbs: &ferric_scf::PreparedAux<'_>,
    result: &ferric_scf::result::ScfResult,
    cc_config: &CcConfig,
) -> Result<Option<ferric_cc::fno::FnoResult>, CliError> {
    let Some(criterion) = cfg.cc_fno().map_err(CliError::msg)? else {
        return Ok(None);
    };
    let f = ferric_cc::fno::fno_reference(
        dfbs,
        result,
        cc_config,
        &ferric_cc::fno::FnoConfig { criterion },
    )?;
    eprintln!("{}", f.summary());
    Ok(Some(f))
}

/// What the run log records about an FNO truncation (`null` without one).
fn fno_log(f: Option<&ferric_cc::fno::FnoResult>) -> serde_json::Value {
    f.map_or(serde_json::Value::Null, |f| {
        serde_json::json!({
            "nv_full": f.nv_full,
            "nv_kept": f.nv_kept,
            "e_mp2_full": f.e_mp2_full,
            "e_mp2_kept": f.e_mp2_kept,
            "delta_mp2": f.delta_mp2,
            "max_dropped_occupation": f.max_dropped_occupation,
            "retained_fraction": f.retained_fraction,
            "sum_dropped_occupation": f.sum_dropped_occupation,
        })
    })
}

/// `method.kind = "ccsd"` / `"ccsd(t)"` on a UHF reference (multiplicity
/// > 1): spin-blocked UCCSD (`ferric_cc::u_ccsd`) and, with `triples`, the
/// spin-blocked (T) (`ferric_cc::u_ccsd_t`). Aux and frozen core come from
/// `[mp2]` as on the closed-shell route; frozen core drops the lowest
/// orbitals of each spin.
fn run_u_ccsd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
    triples: bool,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let kind = if triples { "ccsd(t)" } else { "ccsd" };
    ferric_cc::u_ccsd::check_ladder_setting(cfg.cc_ladder().map_err(CliError::msg)?)
        .map_err(|e| CliError::msg(format!("[cc] {e}")))?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let cc_config = closed_shell_cc_config(cfg, mol, budget_bytes)?;
    let cc = ferric_cc::u_ccsd::u_ccsd_on(&dfbs, result, &cc_config).map_err(CliError::msg)?;
    let tri = if triples {
        Some(
            ferric_cc::u_ccsd_t::u_ccsd_t_on(&dfbs, result, &cc, &cc_config)
                .map_err(CliError::msg)?,
        )
    } else {
        None
    };
    let e_ccsd = cc.correlation_energy;
    let e_t = tri.as_ref().map_or(0.0, |t| t.e_t);
    let total = result.energy + e_ccsd + e_t;
    let label = if triples { "UCCSD(T)" } else { "UCCSD" };
    println!(
        "{label}/{} (aux: {}, spin-blocked) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  reference  = UHF, multiplicity {}", mol.multiplicity);
    println!(
        "  frozen     = {} core orbitals per spin",
        cc_config.frozen_core
    );
    println!("  UHF energy = {:.10} Hartree", result.energy);
    println!("  CCSD corr  = {e_ccsd:.10} Hartree");
    println!("    aa       = {:.10} Hartree", cc.e_aa);
    println!("    ab       = {:.10} Hartree", cc.e_ab);
    println!("    bb       = {:.10} Hartree", cc.e_bb);
    if let Some(t) = &tri {
        println!("  (T) corr   = {:.10} Hartree", t.e_t);
        println!("    aaa      = {:.10} Hartree", t.aaa);
        println!("    aab      = {:.10} Hartree", t.aab);
        println!("    abb      = {:.10} Hartree", t.abb);
        println!("    bbb      = {:.10} Hartree", t.bbb);
    }
    println!("  Total      = {total:.10} Hartree");
    let cert = print_certificate(&ferric_cc::certificate::u_cc_certificate(
        kind, scf_cert, &aux_name, &cc_config,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        let mut extra = serde_json::json!({
            "e_corr": e_ccsd + e_t,
            "e_ccsd_corr": e_ccsd,
            "e_ccsd_aa": cc.e_aa,
            "e_ccsd_ab": cc.e_ab,
            "e_ccsd_bb": cc.e_bb,
            "reference": "uhf",
            "e_scf_reference": result.energy,
            "scf_converged": result.converged,
            "certificate": cert,
        });
        if let Some(t) = &tri {
            extra["e_t"] = t.e_t.into();
            extra["e_t_classes"] = serde_json::json!({
                "aaa": t.aaa, "aab": t.aab, "abb": t.abb, "bbb": t.bbb,
            });
        }
        rl.result(kind, total, extra);
    }
    Ok(())
}

/// `method.kind = "eom-ccsd"`. Spin-adapted closed-shell CCSD, then
/// EE-EOM-CCSD singlets (`ferric_cc::eom_ccsd`) from its amplitudes: the
/// same pair of calls as Python `run_eom_ccsd`. `[cc]`/`[mp2]` configure the
/// CCSD stage, `[eom]` the Davidson solve. Prints each root's ω (Hartree and
/// eV), its residual and its singles weight.
fn run_eom_ccsd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    require_restricted(result, "eom-ccsd")?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let cc_config = CcConfig {
        energy_conv: ferric_cc::eom_ccsd::EOM_CCSD_ENERGY_CONV,
        ..closed_shell_cc_config(cfg, mol, budget_bytes)?
    };
    let eom_config = cfg.eom_config(budget_bytes).map_err(CliError::msg)?;
    let cc_result = ccsd_closed_shell_on(&dfbs, result, &cc_config)?;
    let eom = ferric_cc::eom_ccsd::eom_ccsd_singlets_on(
        &dfbs,
        result,
        &cc_result,
        cc_config.frozen_core,
        &eom_config,
    )?;
    let e_ccsd = cc_result.correlation_energy;
    println!(
        "EOM-CCSD singlets/{} (aux: {}, spin-adapted) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  CCSD corr  = {e_ccsd:.10} Hartree");
    println!(
        "  Davidson   = {} iterations, {} products",
        eom.iterations, eom.products
    );
    print_singlet_roots(
        &eom.excitation_energies,
        &eom.residuals,
        &eom.singles_weight,
    );
    if let Some(p) = &eom.properties {
        print_eom_properties(p);
    }
    let cert = print_certificate(&ferric_cc::eom_ccsd::eom_ccsd_certificate(
        scf_cert,
        &aux_name,
        cc_config.frozen_core,
        &eom,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "eom-ccsd",
            result.energy + e_ccsd,
            serde_json::json!({
                "e_ccsd_corr": e_ccsd,
                "excitation_energies": eom.excitation_energies,
                "residuals": eom.residuals,
                "singles_weight": eom.singles_weight,
                "oscillator_strengths": eom.properties.as_ref().map(|p| &p.oscillator_strengths),
                "transition_dipoles": eom.properties.as_ref().map(|p| &p.transition_dipoles),
                "transition_dipoles_left":
                    eom.properties.as_ref().map(|p| &p.transition_dipoles_left),
                "ground_state_dipole": eom.properties.as_ref().map(|p| p.ground_state_dipole),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// The transition properties under the root table.
fn print_eom_properties(p: &ferric_cc::eom_ccsd_props::EomCcsdProperties) {
    let [x, y, z] = p.ground_state_dipole;
    println!("  CCSD dipole (unrelaxed, a.u.) = [{x:.6}, {y:.6}, {z:.6}]");
    println!("  transitions (length gauge, a.u.):");
    for (k, f) in p.oscillator_strengths.iter().enumerate() {
        let [a, b, c] = p.transition_dipoles[k];
        let [d, e, g] = p.transition_dipoles_left[k];
        println!(
            "  root {:>2}: f = {f:.6}  <0|r|n> = [{a:.6}, {b:.6}, {c:.6}]  <n|r|0> = [{d:.6}, \
             {e:.6}, {g:.6}]",
            k + 1
        );
    }
}

/// `method.kind = "cc2"`: the closed-shell RI-CC2 ground-state energy
/// (`ferric_cc::cc2`), aux and frozen core from `[mp2]`. Same library call as
/// Python `run_cc2`.
fn run_cc2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    require_restricted(result, "cc2")?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let cc_config = cc2_config(cfg, sys, budget_bytes);
    let r = ferric_cc::cc2::cc2_on(&dfbs, result, &cc_config)?;
    let total = result.energy + r.correlation_energy;
    println!(
        "CC2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", sys.basis().nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  MP2 corr   = {:.10} Hartree", r.mp2_correlation_energy);
    println!(
        "  CC2 corr   = {:.10} Hartree ({} iterations)",
        r.correlation_energy, r.iterations
    );
    println!("  Total      = {total:.10} Hartree");
    let cert = print_certificate(&ferric_cc::cc2::cc2_certificate(
        scf_cert,
        &aux_name,
        cc_config.frozen_core,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "cc2",
            total,
            serde_json::json!({
                "e_corr": r.correlation_energy,
                "e_mp2_corr": r.mp2_correlation_energy,
                "iterations": r.iterations,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

fn cc2_config(cfg: &Config, sys: &PreparedSystem, budget: Option<usize>) -> CcConfig {
    CcConfig {
        frozen_core: cfg.mp2.frozen_core.resolve(sys.mol()),
        memory_budget_bytes: budget,
        ..Default::default()
    }
}

/// Refuse a `cc2` run that cannot fit the memory budget at its smallest block, before the SCF.
fn preflight_cc2(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let nmo = ferric_scf::lindep::retained_orbitals(sys.basis())?;
    ferric_cc::cc2::cc2_preflight(&dfbs, nmo, &cc2_config(cfg, sys, budget)).map_err(|e| {
        CliError::verbatim(format!(
            "error: {e}; refused before the SCF.\nhint: more frozen core ([mp2] frozen_core), \
             a smaller [mp2] auxbasis or a larger [memory] budget_gb"
        ))
    })
}

/// `method.kind = "adc2"`: strict ADC(2) singlet excitation energies
/// (`ferric_cc::adc2`). `[mp2]` gives the aux basis and the frozen core,
/// `[adc2]` the roots and the solver. Same library call as Python `run_adc2`.
fn run_adc2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    require_restricted(result, "adc2")?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let frozen = cfg.mp2.frozen_core.resolve(sys.mol());
    let adc_config = cfg.adc2_config(budget_bytes).map_err(CliError::msg)?;
    let adc = ferric_cc::adc2::adc2_singlets_on(&dfbs, result, frozen, &adc_config)?;
    let e_mp2 = adc.mp2_correlation_energy;
    println!(
        "ADC(2) singlets/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", sys.basis().nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  MP2 corr   = {e_mp2:.10} Hartree");
    println!("  Davidson   = {} products", adc.products);
    print_singlet_roots(
        &adc.excitation_energies,
        &adc.residuals,
        &adc.singles_weight,
    );
    let cert = print_certificate(&ferric_cc::adc2::adc2_certificate(
        scf_cert, &aux_name, frozen, &adc,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "adc2",
            result.energy + e_mp2,
            serde_json::json!({
                "e_mp2_corr": e_mp2,
                "excitation_energies": adc.excitation_energies,
                "residuals": adc.residuals,
                "singles_weight": adc.singles_weight,
                "newton_iterations": adc.newton_iterations,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// One line per singlet root: ω in Hartree and eV, its residual norm and its
/// singles weight.
fn print_singlet_roots(omega: &[f64], residuals: &[f64], singles_weight: &[f64]) {
    for (k, w) in omega.iter().enumerate() {
        println!(
            "  root {:>2}: omega = {w:.10} Ha = {:.6} eV  (residual {:.1e}, singles {:.3})",
            k + 1,
            w * 27.211_386_245_988,
            residuals[k],
            singles_weight[k]
        );
    }
}

/// `method.kind = "drpa"`: direct RPA correlation (dRPA@HF), closed shell.
///
/// EXACT by default ([`run_exact_drpa`]): the frequency-integrated
/// `ln det(1 + Pi) - tr Pi` in the aux basis with nothing truncated
/// (`ferric_rpa::exact_drpa_config`), which equals the canonical plasmon
/// formula and the drCCD Riccati solve to the quadrature and Riccati residual
/// bars (`ferric-rpa/tests/validation_drpa_frequency.rs`).
///
/// With `[local] scheme = "amplitude-threshold"`: the drCCD Riccati solve on
/// localized orbitals (`ferric_mp2::drpa_amplitude`) at `eps` (one-sided,
/// ~linear-in-ε error; not variational), `reference` (opt-in canonical
/// plasmon reference) and `eps_sweep` (several ε on ONE SCF and ONE
/// ε-independent localized assembly via `amplitude_drpa_scan_timed`, the
/// `r0_sweep` pattern). The fixed-point accelerators match the Python
/// binding's defaults (DIIS subspace 8, ε-linked stopping tolerance factor
/// 0.1).
fn run_drpa(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, op) = (sys.mol(), sys.op());
    use ferric_mp2::drpa_amplitude::{
        amplitude_drpa_on, amplitude_drpa_scan_timed_on, AmplitudeDrpaConfig,
    };
    require_restricted(result, "drpa")?;
    let Some(model) = cfg.local_model().map_err(CliError::msg)? else {
        run_exact_drpa(cfg, sys, bs, result, budget_bytes, scf_cert)?;
        return Ok(());
    };
    let points = model.eps.clone();
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let base = AmplitudeDrpaConfig {
        eps: points[0],
        switch_ratio: model.switch_ratio,
        fock_screen: model.fock_screen,
        lambda_boys: model.lambda_boys,
        localization: model.localization,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        eri3_budget_bytes: budget_bytes,
        compute_reference: model.reference,
        ..AmplitudeDrpaConfig::accelerated()
    };
    let results = if model.is_sweep {
        let (rs, prefix_wall_s, _) = amplitude_drpa_scan_timed_on(&dfbs, result, &base, &points)?;
        eprintln!(
            "[ferric] [local] eps_sweep: {} points on one SCF + one localized assembly \
             ({prefix_wall_s:.2} s shared)",
            points.len()
        );
        rs
    } else {
        vec![amplitude_drpa_on(&dfbs, result, &base)?]
    };
    let n_points = points.len();
    for (k, (r, eps)) in results.iter().zip(&points).enumerate() {
        if n_points > 1 {
            println!(
                "\n===== drpa eps sweep point {}/{}: eps = {eps:.1e} =====",
                k + 1,
                n_points
            );
        }
        let local = LocalPrint {
            eps: *eps,
            maps: model.maps(),
            keep_fraction: r.keep_fraction,
            integral_direct: model.direct.is_some(),
        };
        println!("{}", model_label("dRPA", Some(&local)));
        println!("  basis / aux           = {} / {aux_name}", bs.name);
        println!("  RHF energy            = {:.10} Ha", result.energy);
        println!("  E_corr(dRPA)          = {:.10} Ha", r.e_corr);
        let e_ref = model.reference.then_some(r.e_corr_plasmon_canonical);
        for line in local_reference_lines(
            r.e_corr,
            e_ref,
            "E_corr(canonical)",
            "threshold error",
            "superlinear in eps; not variational",
        ) {
            println!("{line}");
        }
        println!("  total energy          = {:.10} Ha", r.e_total);
        println!(
            "  keep {:.4}  pairs {:.3}  iterations {}  relres {:.2e}  converged {}",
            r.keep_fraction, r.pair_fraction, r.iterations, r.relres, r.converged
        );
        if !r.converged {
            eprintln!(
                "warning: drpa fixed point did not converge at eps = {eps:.1e} \
                 (relres {:.2e} after {} iterations)",
                r.relres, r.iterations
            );
        }
        let cert = ferric_mp2::certificate::drpa_certificate(
            scf_cert,
            &aux_name,
            base.frozen_core,
            &op,
            Some((local.eps, local.keep_fraction)),
            None,
            r.converged,
            r.iterations,
            r.relres,
        );
        let cert = print_certificate(&ferric_mp2::certificate::with_localization(
            cert,
            &local.maps,
            &r.lambda_boys,
        ));
        if let Some(rl) = ferric_scf::runlog::log() {
            rl.result(
                "drpa",
                r.e_total,
                serde_json::json!({
                    "eps": eps,
                    "e_corr": r.e_corr,
                    // null when the opt-in reference was not computed
                    "e_corr_plasmon_canonical": e_ref,
                    "converged": r.converged,
                    // null without DIIS
                    "diis_storage": r.diis_tier.map(|t| t.as_str()),
                    "e_scf_reference": result.energy,
                    "scf_converged": result.converged,
                    "local": local_json(Some(&local)),
                    "certificate": cert,
                }),
            );
        }
    }
    Ok(())
}

/// The frequency grid an RPA run of `rpa_cfg` on `result` integrates with: its
/// size and, for the default rule, the bound on its error.
fn frequency_grid(
    rpa_cfg: &PdepRpaConfig,
    mol: &ferric_core::mol::Molecule,
    result: &ferric_scf::result::ScfResult,
) -> Result<ferric_rpa::quadrature::FrequencyGrid, CliError> {
    Ok(ferric_rpa::quadrature::grid_of_reference(
        &rpa_cfg.quadrature,
        mol,
        result,
        rpa_cfg.frozen_core,
    )?)
}

/// [`frequency_grid`], printed as one line.
fn print_frequency_grid(
    rpa_cfg: &PdepRpaConfig,
    mol: &ferric_core::mol::Molecule,
    result: &ferric_scf::result::ScfResult,
) -> Result<ferric_rpa::quadrature::FrequencyGrid, CliError> {
    let grid = frequency_grid(rpa_cfg, mol, result)?;
    println!("Frequency grid: {}", grid.describe(&rpa_cfg.quadrature));
    Ok(grid)
}

/// One full-rank dRPA energy and what the printout and the log say of it.
struct FullRankDrpa {
    e_corr: f64,
    route: String,
    /// `None` for the plasmon formula, which integrates nothing.
    grid: Option<ferric_rpa::quadrature::FrequencyGrid>,
    grid_line: Option<String>,
    /// The local windows of the imaginary-time route.
    windows: Option<String>,
    /// The Laplace denominator, when the route has one.
    denominator: Option<String>,
    certificate: Certificate,
}

impl FullRankDrpa {
    /// The heading: the exact model, or what the run approximates.
    fn model(&self) -> String {
        match (&self.windows, &self.denominator) {
            (Some(w), _) => format!("dRPA (local: imaginary time, {w})"),
            (None, Some(d)) => format!("dRPA (approximate: {d} denominator)"),
            (None, None) => model_label("dRPA", None),
        }
    }

    fn grid_text(&self) -> String {
        self.grid_line
            .as_ref()
            .map_or(String::new(), |g| format!("{g}; "))
    }
}

/// The energy of `result` by `[mp2] rpa_route`.
fn full_rank_drpa(
    cfg: &Config,
    dfbs: &ferric_scf::PreparedAux<'_>,
    result: &ferric_scf::result::ScfResult,
    (aux_name, scf_cert): (&str, &Certificate),
    budget: Option<usize>,
) -> Result<FullRankDrpa, CliError> {
    use ferric_rpa::certificate as certs;
    let (route, windows) = cfg.mp2.full_rank_rpa().map_err(CliError::Msg)?;
    let sys = dfbs.system();
    let core = cfg.mp2.frozen_core.resolve(sys.mol());
    let rpa_cfg = PdepRpaConfig {
        chi0_backend: route.chi0_backend(),
        ..ferric_rpa::exact_drpa_config(core, budget)
    };
    let hint = |e| CliError::verbatim(format!("error: {e}\n{EXACT_DRPA_MEMORY_HINT}"));
    if route == RpaRoute::Plasmon {
        let r = ferric_rpa::plasmon::plasmon_rpa_on(dfbs, result, core, budget).map_err(hint)?;
        return Ok(FullRankDrpa {
            e_corr: r.e_rpa,
            route: format!("plasmon formula over {} excitations", r.n_excitations),
            grid: None,
            grid_line: None,
            windows: None,
            denominator: None,
            certificate: certs::plasmon_certificate(scf_cert, aux_name, core),
        });
    }
    let grid = frequency_grid(&rpa_cfg, sys.mol(), result)?;
    let grid_line = Some(grid.describe(&rpa_cfg.quadrature));
    let denominator = matches!(route, RpaRoute::Laplace(_)).then(|| route.label());
    let (e_corr, text, certificate) = if route == RpaRoute::ImaginaryTime {
        let r = ferric_rpa::imaginary_time::imaginary_time_rpa_on(dfbs, result, &rpa_cfg, &windows)
            .map_err(hint)?;
        let left_out = windows.describe().unwrap_or("nothing local".into());
        let text = format!("imaginary time ({}; {left_out})", r.counts.describe_grid());
        let c = certs::imaginary_time_certificate(scf_cert, aux_name, &rpa_cfg, &windows, &r);
        (r.e_rpa, text, c)
    } else {
        let r = ferric_rpa::run_pdep_rpa_energy_on(dfbs, result, &rpa_cfg).map_err(hint)?;
        let mut text = r.route.describe();
        if let Some(d) = &denominator {
            text = format!("{text}, {d} denominator");
        }
        let c = certs::exact_drpa_certificate(scf_cert, aux_name, &sys.op(), &rpa_cfg, &r);
        (r.e_rpa, text, c)
    };
    Ok(FullRankDrpa {
        e_corr,
        route: text,
        grid: Some(grid),
        grid_line,
        windows: windows.describe(),
        denominator,
        certificate,
    })
}

/// Full-rank `drpa` (no `[local]`) by the route of `[mp2] rpa_route`. The log, the printout and
/// the certificate name the route.
fn run_exact_drpa(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let run = full_rank_drpa(cfg, &dfbs, result, (&aux_name, scf_cert), budget_bytes)?;
    let (route, e_corr) = (&run.route, run.e_corr);
    eprintln!("[ferric] RPA energy route: {route}");
    let e_total = result.energy + e_corr;
    println!("{}", run.model());
    println!("  basis / aux           = {} / {aux_name}", bs.name);
    println!("  RHF energy            = {:.10} Ha", result.energy);
    println!("  E_corr(dRPA)          = {:.10} Ha", e_corr);
    println!("  total energy          = {e_total:.10} Ha");
    println!("  route: {}{route}", run.grid_text());
    let cert = print_certificate(&run.certificate);
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "drpa",
            e_total,
            serde_json::json!({
                "eps": 0.0,
                "e_corr": e_corr,
                "e_corr_plasmon_canonical": serde_json::Value::Null,
                "converged": true,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": run.windows.as_ref().map(|w| serde_json::json!({ "windows": w })),
                "route": route,
                "quadrature_points": run.grid.as_ref().map(|g| g.freqs.len()),
                "quadrature_error_estimate": run
                    .grid
                    .as_ref()
                    .and_then(|g| g.estimate.map(|b| b.relative_error)),
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "rpax"`: the RPAx (TDHF-kernel) correlation energy, RI route
/// (`[mp2] auxbasis`, the only CLI route; exact integrals are library and
/// Python only), on a
/// closed-shell RHF reference, `½[E_pl(S) + 3 E_pl(T)]` by the dense
/// plasmon formula (`ferric_rpa::run_rpax`), Coulomb operator. Prints both
/// channels, their smallest Ω² and the second-order term (MP2). An unstable
/// channel has no energy: its Ω² is printed and the run is an error.
fn run_rpax(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, op) = (sys.mol(), sys.op());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let fc = cfg.mp2.frozen_core.resolve(mol);
    // An open-shell molecule arrives with a UHF reference (see
    // `solve_open_shell_reference`): the spin-conserving and spin-flip
    // channels of `rpax_on_uhf`, which refuses anything but a converged UHF
    // result. A closed shell takes the singlet and triplet channels.
    let open = result.spin != ferric_scf::result::Spin::Restricted;
    let r = if open {
        ferric_rpa::rpax_on_uhf(&dfbs, op, result, fc, budget_bytes)?
    } else {
        dfbs.check_restricted_reference(result)?;
        ferric_rpa::run_rpax(
            mol,
            sys.basis(),
            ferric_rpa::RingIntegrals::Ri(dfbs.basis()),
            op,
            result,
            fc,
            budget_bytes,
        )?
    };
    let reference = if open { "UHF" } else { "RHF" };
    println!("RPAx (TDHF kernel, RI integrals, dense plasmon formula)");
    println!("  basis / aux           = {} / {aux_name}", bs.name);
    println!("  {reference} energy            = {:.10} Ha", result.energy);
    for c in &r.channels {
        let e = c
            .plasmon
            .map_or("unstable".to_string(), |e| format!("{e:.10} Ha"));
        let w2 = c
            .stability
            .min_omega_sq
            .map_or("undefined".to_string(), |w| format!("{w:.6e}"));
        println!(
            "  {:<21} = {e} (weight {}; E2 {:.10}; min Omega^2 {w2})",
            c.channel, c.weight, c.second_order
        );
        if let Some(note) = c.stability.zero_mode_note() {
            println!("  note: {note}");
        }
    }
    println!("  second order (= MP2)  = {:.10} Ha", r.second_order);
    let e_corr = r.energy()?;
    let e_total = result.energy + e_corr;
    println!("  E_corr(RPAx)          = {e_corr:.10} Ha");
    println!("  total energy          = {e_total:.10} Ha");
    let cert = print_certificate(&ferric_rpa::certificate::rpax_certificate(
        scf_cert, &aux_name, fc, &op, &r,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        let channels: Vec<serde_json::Value> = r
            .channels
            .iter()
            .map(|c| {
                serde_json::json!({
                    "channel": c.channel,
                    "weight": c.weight,
                    "plasmon": c.plasmon,
                    "second_order": c.second_order,
                    "min_omega_sq": c.stability.min_omega_sq,
                    "zero_modes_a_plus_b": c.stability.zero_modes_a_plus_b,
                    "zero_modes_a_minus_b": c.stability.zero_modes_a_minus_b,
                    "max_abs_zero_mode": c.stability.max_abs_zero_mode,
                    "zero_mode_overlap": c.stability.zero_mode_overlap,
                })
            })
            .collect();
        rl.result(
            "rpax",
            e_total,
            serde_json::json!({
                "reference": reference,
                "e_corr": e_corr,
                "second_order": r.second_order,
                "channels": channels,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// Refuse an `rpax` run whose dense channels cannot fit the memory budget,
/// BEFORE the SCF: `ferric_rpa::rpax_peak_bytes`, the charge `run_rpax`
/// makes after it. In a closed shell every basis function counts as an
/// orbital, so a linearly dependent basis can be refused here and admitted
/// after the SCF, never the reverse; an open shell counts the orbitals kept.
fn preflight_rpax(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let have = ferric_core::memory::resolve_budget(budget);
    if mol.multiplicity > 1 {
        // The open-shell RPAx on a UHF reference (`ferric_rpa::rpax_on_uhf`).
        return ferric_rpa::rpax_preflight_uhf(
            mol,
            ferric_scf::lindep::retained_orbitals(sys.basis())?,
            dfbs.basis().nbasis(),
            cfg.mp2.frozen_core.resolve(mol),
            sys.op(),
            have.bytes,
        )
        .map_err(|e| {
            CliError::verbatim(format!(
                "error: method.kind = \"rpax\" (open shell) does not fit the memory budget \
                 [source: {}]; refused before the SCF.\n{e}\nhint: a smaller basis, more \
                 frozen core ([mp2] frozen_core) or a larger [memory] budget_gb reduce it; \
                 there is no lower-memory RPAx route.",
                have.source.label()
            ))
        });
    }
    let spaces = ferric_core::orbitals::OrbitalSpaces::restricted(
        mol,
        sys.basis().nbasis(),
        cfg.mp2.frozen_core.resolve(mol),
    )
    .map_err(CliError::msg)?;
    let space = spaces.closed_shell().map_err(CliError::msg)?;
    let (no, nv) = (space.nocc, space.nvir);
    let need = ferric_rpa::rpax_peak_bytes(no, nv, dfbs.basis().nbasis(), sys.op());
    if need > have.bytes {
        let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
        return Err(CliError::verbatim(format!(
            "error: rpax needs ~{:.2} GiB for its dense (no*nv)^2 channels (no = {no}, \
             nv = {nv}), over the {:.2} GiB memory budget [source: {}]; refused before the \
             SCF. A smaller basis, more frozen core ([mp2] frozen_core) or a larger [memory] \
             budget_gb reduce it; there is no lower-memory RPAx route.",
            gib(need),
            gib(have.bytes),
            have.source.label()
        )));
    }
    Ok(())
}

/// Refuse a canonical `linlccd` run whose minimum cannot fit the memory
/// budget, BEFORE the SCF: the plan the solver commits after it, from shapes
/// alone (`ferric_cc::linlccd_closed_shell::cs_linlccd_plan` for the RI
/// route, which already shrinks the DIIS history and the pp-ladder route to
/// what fits, so only a budget that cannot hold the solve with no history is
/// refused; `ferric_cc::linlccd_exact::exact_linlccd_memory_plan` for
/// `"exact"`). Every basis function counts as an orbital, so a linearly
/// dependent basis can be refused here and admitted after the SCF, never
/// the reverse. A `[local]` run has its own budget and is not checked.
fn preflight_linlccd(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    if !matches!(cfg.local_model(), Ok(None)) {
        return Ok(());
    }
    let mol = sys.mol();
    let variant = cfg.mp2.linlccd_variant().map_err(CliError::msg)?;
    let integrals = cfg.mp2.linlccd_integrals().map_err(CliError::msg)?;
    let nbas = sys.basis().nbasis();
    if mol.multiplicity > 1 {
        // The open-shell RI solver on a UHF reference (`u_linlccd_on`).
        let (_, dfbs) = correlation_aux(cfg, sys)?;
        let cc = CcConfig {
            frozen_core: cfg.mp2.frozen_core.resolve(mol),
            memory_budget_bytes: budget,
            ..Default::default()
        };
        let bytes = ferric_core::memory::resolve_budget_bytes(budget);
        return ferric_cc::linlccd_u::u_linlccd_preflight(
            mol,
            nbas,
            dfbs.basis().nbasis(),
            &cc,
            variant,
            bytes,
        )
        .map(drop)
        .map_err(|e| {
            CliError::verbatim(format!(
                "error: method.kind = \"linlccd\" (open shell, variant {}) does not fit the \
                 memory budget; refused before the SCF.\n{e}\nhint: more frozen core ([mp2] \
                 frozen_core), a smaller basis, or a larger [memory] budget_gb reduce it.",
                variant.as_str()
            ))
        });
    }
    let frozen_core = cfg.mp2.frozen_core.resolve(mol);
    let spaces = ferric_core::orbitals::OrbitalSpaces::restricted(mol, nbas, frozen_core)
        .map_err(CliError::msg)?;
    let space = spaces.closed_shell().map_err(CliError::msg)?;
    let cc = CcConfig {
        memory_budget_bytes: budget,
        ..Default::default()
    };
    let shape = ferric_cc::linlccd::LinLccdShape {
        no: space.nocc,
        nv: space.nvir,
        nbas,
        naux: 0,
        diis_subspace: cc.diis_subspace,
    };
    let bytes = ferric_core::memory::resolve_budget_bytes(budget);
    let plan = match integrals {
        LinLccdIntegrals::Ri => {
            let (_, dfbs) = correlation_aux(cfg, sys)?;
            let shape = ferric_cc::linlccd::LinLccdShape {
                naux: dfbs.basis().nbasis(),
                ..shape
            };
            ferric_cc::linlccd_closed_shell::cs_linlccd_plan(shape, variant, &cc, bytes)?.plan
        }
        LinLccdIntegrals::Exact => {
            ferric_cc::linlccd_exact::exact_linlccd_memory_plan(shape, variant, bytes)
        }
    };
    plan.check().map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"linlccd\" ({} integrals, variant {}) does not fit the \
             memory budget; refused before the SCF.\n{e}\nhint: more frozen core ([mp2] \
             frozen_core), a smaller basis, variant \"hh\" instead of \"full\", or a larger \
             [memory] budget_gb reduce it.",
            integrals.as_str(),
            variant.as_str()
        ))
    })
}

/// The local MP2 of `rimp2` / `att-rimp2` under `model`: the in-core or the
/// integral-direct route, at its smallest ε.
fn local_mp2_memory(
    _cfg: &Config,
    model: &config::LocalModel,
    frozen_core: usize,
    budget: Option<usize>,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    use ferric_mp2::lmp2_amplitude::LocalMp2Memory;
    Ok(Box::new(match model.rimp2_configs(frozen_core, budget) {
        (_, Some(_)) if model.direct.is_some() => LocalMp2Memory::direct(model.smallest_eps()),
        (lcfg, _) => LocalMp2Memory::in_core(&lcfg),
    }))
}

/// The local dRPA of `drpa` / `rs-mp2-rpa` under `model`, at its smallest ε,
/// with `diis` stored amplitude sets.
fn local_drpa_memory(
    model: &config::LocalModel,
    diis: usize,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    Ok(Box::new(ferric_mp2::drpa_amplitude::LocalDrpaMemory {
        eps: model.smallest_eps(),
        diis: Some(diis),
        direct: None,
    }))
}

/// The local `rs-mp2-rpa` under `model`: the pair solves of the matched
/// subtraction, or the masked rings, whose dRPA is the largest part.
fn local_rs_mp2_rpa_memory(
    model: &config::LocalModel,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    match model.matched {
        Some(m) => Ok(Box::new(m.memory())),
        None => local_drpa_memory(model, ferric_mp2::local_operators::DRPA_DIIS_SUBSPACE),
    }
}

/// The local LinLCCD under `model`, at its smallest ε.
fn local_linlccd_memory(
    cfg: &Config,
    model: &config::LocalModel,
    _frozen_core: usize,
    _budget: Option<usize>,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    Ok(Box::new(ferric_cc::linlccd_amplitude::LocalLinLccdMemory {
        eps: model.smallest_eps(),
        variant: cfg.mp2.linlccd_variant().map_err(CliError::msg)?,
    }))
}

/// The refusal of a `[local]` run whose smallest tier cannot fit, before the
/// SCF.
fn local_refusal(method: &str, e: ferric_core::FerricError) -> CliError {
    CliError::verbatim(format!(
        "error: method.kind = \"{method}\" with [local]: the local run does not fit the \
         memory budget at its smallest tier; refused before the SCF.\n{e}"
    ))
}

/// Refuse, BEFORE the SCF, a `[local]` run whose smallest tier cannot fit
/// the memory budget: the shared early check every local method takes after
/// the SCF (`ferric_mp2::local_memory::local_memory_check`), on the shapes
/// known now. Every basis function counts as an orbital, so a linearly
/// dependent basis can be refused here and admitted after the SCF, never the
/// reverse. The kind's row gives its route and solver settings, at the
/// smallest ε of the run; `opmp3` is checked by [`preflight_opmp3`].
fn preflight_local(
    cfg: &Config,
    sys: &PreparedSystem,
    method: &str,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let (Ok(Some(model)), Some(memory)) = (cfg.local_model(), methods::entry(method).local_memory)
    else {
        return Ok(());
    };
    let mol = sys.mol();
    let frozen_core = cfg.mp2.frozen_core.resolve(mol);
    let mem = memory(cfg, &model, frozen_core, budget)?;
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let shapes = ferric_mp2::local_memory::LocalShapes::pre_scf(
        mol,
        sys.basis().nbasis(),
        dfbs.basis().nbasis(),
        frozen_core,
    )?;
    ferric_mp2::local_memory::local_memory_check(method, mem.as_ref(), &shapes, budget)
        .map(drop)
        .map_err(|e| local_refusal(method, e))
}

/// Every pre-SCF memory refusal of a correlation method, in one place: an
/// exact `drpa`, an `rpax`, a `linlccd`, an `opmp3`, a `[local]` run of any
/// kind, an `[f12]` run, or an RI-MP2-family energy whose MO side cannot fit is refused
/// here, before the SCF, by the check its row of the method table names.
pub(crate) fn preflight_correlation(
    cfg: &Config,
    sys: &PreparedSystem,
    method: &str,
    budget: Option<usize>,
) -> Result<(), CliError> {
    if let Some(preflight) = methods::entry(method).preflight {
        preflight(cfg, sys, budget)?;
    }
    preflight_local(cfg, sys, method, budget)
}

/// Refuse, BEFORE the SCF, an open-shell `kind = "mp3"` run whose spin-blocked
/// U-MP3 peak ([`ferric_mp2::u_mp3::u_mp3_preflight`], the check `u_mp3` makes
/// after it) does not fit the memory budget. A no-op for a closed-shell
/// molecule.
fn preflight_u_mp3(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    if mol.multiplicity <= 1 {
        return Ok(());
    }
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    ferric_mp2::u_mp3::u_mp3_preflight(
        mol,
        sys.basis().nbasis(),
        dfbs.basis().nbasis(),
        cfg.mp2.frozen_core.resolve(mol),
        false,
        ferric_core::memory::resolve_budget_bytes(budget),
    )
    .map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"mp3\" (open shell) does not fit the memory budget; \
             refused before the SCF.\n{e}\nhint: more frozen core ([mp2] frozen_core), a \
             smaller [mp2] auxbasis or basis, or a larger [memory] budget_gb reduce it."
        ))
    })
}

/// Refuse, BEFORE the SCF, a `kind = "opmp3"` run whose canonical amplitude
/// stage cannot fit the memory budget: the check the run makes after the
/// SCF ([`ferric_mp2::opmp3_driver::opmp3_preflight`]), on the route it will
/// take (closed-shell RI for a singlet with `integrals = "ri"`, at the
/// narrowest pp-ladder panel; the spin-blocked U-MP3 otherwise). A `[local]`
/// run takes the shared early local check
/// (`ferric_mp2::local_opmp3::local_opmp3_memory_check`) first, and the
/// canonical one only with `[local] reference` (without it no canonical
/// stage runs).
fn preflight_opmp3(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let Some(plan) = cfg.opmp3_plan.as_ref() else {
        return Ok(());
    };
    let naux = plan
        .auxbasis
        .as_deref()
        .map(|name| -> Result<usize, CliError> {
            let a = basis::bundled(name).map_err(CliError::msg)?;
            Ok(sys.prepare_aux(&a).map_err(CliError::msg)?.basis().nbasis())
        })
        .transpose()?;
    if let (Some((lcfg, reference)), Some(naux)) = (&plan.local, naux) {
        let shapes = ferric_mp2::local_memory::LocalShapes::pre_scf(
            sys.mol(),
            sys.basis().nbasis(),
            naux,
            plan.config.frozen_core,
        )?;
        ferric_mp2::local_opmp3::local_opmp3_memory_check(&shapes, &plan.config, lcfg)
            .map_err(|e| local_refusal("opmp3", e))?;
        if !reference {
            return Ok(());
        }
    }
    let bytes = ferric_core::memory::resolve_budget_bytes(budget);
    ferric_mp2::opmp3_driver::opmp3_preflight(
        sys.mol(),
        sys.basis().nbasis(),
        naux,
        plan.config.frozen_core,
        bytes,
    )
    .map(drop)
    .map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"opmp3\": the amplitude stage does not fit the memory \
             budget; refused before the SCF.\n{e}\nhint: integrals = \"ri\" (closed shell: \
             the spin-adapted route), more frozen core ([opmp3] frozen_core), a smaller \
             basis, or a larger [memory] budget_gb reduce it."
        ))
    })
}

/// Where an exact dRPA that does not fit should go instead.
const EXACT_DRPA_MEMORY_HINT: &str =
    "hint: exact dRPA holds the dressed (P|ia) tensor and the aux metric for the whole run, and \
     one naux x naux dielectric per worker. While the tensor is built the (P|mn) AO tensor \
     is held at the tier the budget admits (in core, packed, or spilled to disk), so a smaller \
     budget already takes the cheaper tier before it refuses; the figure below is the \
     cheapest tier's. A smaller [mp2] auxbasis, more frozen core ([mp2] frozen_core), a larger \
     [memory] budget_gb, or [local] scheme = \"amplitude-threshold\" with a stated eps (the \
     local approximation) reduce it.";

/// Refuse an EXACT `drpa` run whose frequency route cannot fit the memory
/// budget, BEFORE the SCF: the same charge `run_pdep_rpa_energy`'s preflight
/// makes after it (`ferric_rpa::aux_route_charge_bytes`). A `[local]` run has
/// its own check ([`preflight_local`]).
fn preflight_exact_drpa(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    if !matches!(cfg.local_model(), Ok(None)) {
        return Ok(());
    }
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let core = cfg.mp2.frozen_core.resolve(mol);
    let (route, windows) = cfg.mp2.full_rank_rpa().map_err(CliError::Msg)?;
    if matches!(route, RpaRoute::Plasmon | RpaRoute::ImaginaryTime) {
        return preflight_rpa_route((route, &windows), &dfbs, core, budget);
    }
    preflight_log_det(&dfbs, core, budget)
}

/// The check of [`preflight_exact_drpa`] for the log-determinant, with either denominator.
fn preflight_log_det(
    dfbs: &ferric_scf::PreparedAux<'_>,
    core: usize,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let rpa_cfg = ferric_rpa::exact_drpa_config(core, budget);
    let charge = ferric_rpa::aux_route_charge_on(dfbs, &rpa_cfg)?;
    let have = ferric_core::memory::resolve_budget(budget);
    if charge.total > have.bytes {
        return Err(CliError::verbatim(exact_drpa_refusal(&charge, &have)));
    }
    Ok(())
}

/// The check of [`preflight_exact_drpa`] for the routes that hold more than the log-determinant.
fn preflight_rpa_route(
    (route, windows): (RpaRoute, &ferric_rpa::imaginary_time::ImaginaryTime),
    dfbs: &ferric_scf::PreparedAux<'_>,
    core: usize,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let sys = dfbs.system();
    let nmo = ferric_scf::lindep::retained_orbitals(sys.basis())?;
    let (mol, sizes) = (sys.mol(), (nmo, dfbs.basis().nbasis()));
    let fits = if route == RpaRoute::Plasmon {
        ferric_rpa::plasmon::plasmon_preflight(mol, false, sizes, core, budget)
    } else {
        ferric_rpa::imaginary_time::imaginary_time_preflight(mol, sizes, core, windows, budget)
    };
    fits.map_err(|e| {
        CliError::verbatim(format!(
            "error: {e}; refused before the SCF.\n[mp2] rpa_route = \"log-det\" gives the \
             same energy in less memory"
        ))
    })
}

/// The refusal text of [`preflight_exact_drpa`]: the figure, the AO tier it
/// was planned at, the planes held for the whole run, and the budget.
fn exact_drpa_refusal(
    charge: &ferric_rpa::budget::ScanCharge,
    have: &ferric_core::memory::BudgetResolution,
) -> String {
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    format!(
        "error: exact dRPA (kind = \"drpa\", no [local]) needs ~{:.2} GiB at the {} AO tier \
         ({:.2} GiB of planes held for the whole run, then the larger of the AO-tensor \
         phase and the dRPA phase), over the {:.2} GiB memory budget [source: {}]; refused \
         before the SCF.\n{EXACT_DRPA_MEMORY_HINT}",
        gib(charge.total),
        charge.ao_tier.name(),
        gib(charge.persistent),
        gib(have.bytes),
        have.source.label()
    )
}

/// Refuse, BEFORE the SCF, an energy run of a kind whose correlated stage is
/// the canonical RI-MP2 energy lane when that lane's MO side cannot fit the
/// memory budget: the same admission the lane makes after the SCF
/// (`ferric_mp2::rimp2::ri_mp2_preflight` for a closed-shell reference,
/// `ferric_mp2::u_rimp2::u_ri_mp2_preflight` for the UHF/ROHF one), from
/// shapes alone, so the job that cannot fit does not pay for the SCF first.
///
/// The kinds that take it are those whose stage IS that lane
/// (`ri_mp2_spin_components` or `u_ri_mp2`, through `ri_mp2_spin_components_any` for the scaled and
/// attenuated ones): `rimp2`, `scs-mp2`, `scs-mp2-2terfc` (two sequential
/// passes of the same shapes) and `att-rimp2` (erfc, or terfc). Not
/// preflighted here: a `[local]` model (its own maps and budget), a run that
/// several MPI ranks distribute (`has_mpi_route`, `rimp2` only: it charges
/// per-rank panels and can run a job the serial need refuses), and every kind
/// with another memory model (`mp3`, `mp2-v`, `rs-mp2-rpa`, the double hybrids, the CC kinds).
/// The closed-shell check counts every basis function as a molecular
/// orbital; a linearly dependent basis drops some, so it can refuse a job the
/// post-SCF check would have admitted, never the reverse.
fn preflight_ri_mp2_mo_side(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
    has_mpi_route: bool,
) -> Result<(), CliError> {
    if !matches!(cfg.local_model(), Ok(None)) {
        return Ok(());
    }
    let method = cfg.method.kind.as_str();
    let mol = sys.mol();
    let frozen_core = cfg.mp2.frozen_core.resolve(mol);
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let (nbas, naux) = (sys.basis().nbasis(), dfbs.basis().nbasis());
    let bytes = ferric_core::memory::resolve_budget_bytes(budget);
    let admitted = if mol.multiplicity > 1 {
        ferric_mp2::u_rimp2::u_ri_mp2_preflight(mol, nbas, naux, frozen_core, bytes)
    } else {
        if has_mpi_route {
            let fit = cfg.ri_fit().map_err(CliError::msg)?;
            let mp2_config = rimp2_config(cfg, mol, budget);
            if rimp2_runs_distributed(&ParallelContext::new(), &fit, &mp2_config) {
                return Ok(());
            }
        }
        ferric_mp2::rimp2::ri_mp2_preflight(mol, nbas, None, naux, frozen_core, bytes)
    };
    admitted.map(drop).map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"{method}\": the RI-MP2 MO side does not fit the memory \
             budget; refused before the SCF.\n{e}\nhint: a smaller [mp2] auxbasis, more frozen \
             core ([mp2] frozen_core), a larger [memory] budget_gb, or [local] scheme = \
             \"amplitude-threshold\" (rimp2, att-rimp2) reduce it."
        ))
    })
}

/// Refuse, before the SCF, an `oo-rimp2` run whose orbital gradient cannot fit
/// the memory budget.
fn preflight_oo_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let check = if mol.multiplicity > 1 {
        ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_preflight
    } else {
        ferric_mp2::oo_rimp2::oo_ri_mp2_preflight
    };
    check(
        mol,
        ferric_scf::lindep::retained_orbitals(sys.basis())?,
        dfbs.basis().nbasis(),
        cfg.mp2.frozen_core.resolve(mol),
        ferric_core::memory::resolve_budget_bytes(budget),
    )
    .map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"oo-rimp2\": the orbital gradient does not fit the memory \
             budget; refused before the SCF.\n{e}\nhint: a smaller [mp2] auxbasis, more frozen \
             core ([mp2] frozen_core) or a larger [memory] budget_gb."
        ))
    })
}

/// `method.kind = "wb97x-l-v"`. The ωB97X-L-V double hybrid.
///
/// Unlike every other correlated arm, this one converges its own Kohn-Sham
/// reference: [`run_wb97x_l_v`] forces `xc = "wB97X-L-V"` and drives
/// `ksdft_ladder` itself, then computes the SR-LinLCCD(hh) correction on those
/// frozen orbitals. It hard-errors on an unconverged reference — that guard is
/// deliberate (an unconverged KS density yields a plausible-looking but
/// meaningless correlation energy), so it is surfaced as a fatal error here
/// rather than downgraded to a warning.
///
/// λ and ω default to the published values (0.6 and 0.1 Bohr⁻¹) carried by
/// `DoubleHybridConfig::default()`; `[dft] lambda` / `[dft] omega` override
/// them individually, so an omitted key always yields the published parameter.
fn run_wb97x_l_v_arm(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    rhf_config: &RhfConfig,
    budget_bytes: Option<usize>,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    // Start from the published defaults and OVERRIDE only what the user set, so
    // an omitted `[dft] lambda`/`omega` gives the paper's parameter rather than
    // a zero from a `..Default::default()`-less struct literal.
    let mut dh_cfg = DoubleHybridConfig {
        cc: CcConfig {
            frozen_core: cfg.mp2.frozen_core.resolve(mol),
            memory_budget_bytes: budget_bytes,
            ..DoubleHybridConfig::default().cc
        },
        ..Default::default()
    };
    if let Some(lambda) = cfg.dft.lambda {
        dh_cfg.lambda = lambda;
    }
    if let Some(omega) = cfg.dft.omega {
        dh_cfg.omega = omega;
    }
    if let Some(f) = cfg.dft.functional.as_deref() {
        // `run_wb97x_l_v` overwrites `xc` unconditionally. Say so rather than
        // letting a user believe `[dft] functional = "PBE"` did anything.
        if !f.eq_ignore_ascii_case("wB97X-L-V") {
            eprintln!(
                "warning: [dft] functional = \"{f}\" is ignored for method.kind = \"wb97x-l-v\"; \
                 the double hybrid always converges its own wB97X-L-V reference"
            );
        }
    }
    // `ref_cfg` is the reference config of the ladder rung that converged:
    // the functional itself, the default for an omitted aux key, and that rung's
    // level shift or smearing, which the certificate must record.
    let (dh, ks, ref_cfg) = run_wb97x_l_v_on(&dfbs, rhf_config, &dh_cfg)?;
    println!(
        "wB97X-L-V/{} (aux: {}, lambda={:.4}, omega={:.4} Bohr^-1) on {}",
        bs.name, aux_name, dh.lambda, dh.omega, cfg.molecule.xyz
    );
    println!("  nbasis       = {}", prep.nbasis());
    println!("  SCF iters    = {}", ks.iterations);
    // The reference reads `[scf] rsh_lr_*` (it is a range-separated RKS).
    print_rsh_lr(&ks);
    // Components are printed separately on purpose: the DFT and WFT halves have
    // very different reliability characteristics, and one collapsed number makes
    // a bad SCF indistinguishable from a bad amplitude solve.
    println!("  E_KS         = {:.10} Hartree", dh.e_ks);
    println!("  E_c LinLCCD  = {:.10} Hartree", dh.e_c_wft);
    println!("  lambda*E_c   = {:.10} Hartree", dh.e_c_scaled);
    println!("  Total        = {:.10} Hartree", dh.total_energy);
    let reference = ferric_scf::certificate::with_scf_envelope(
        scf_certificate_stamped(mol, &ks, &ref_cfg, None),
        mol,
        &ks,
        &ref_cfg,
        bs,
    );
    print_and_note_certificate(&ferric_cc::certificate::wb97x_l_v_certificate(
        &reference, &aux_name, &dh_cfg,
    ));
    Ok(())
}

/// `method.kind = "b2plyp"` or `"dsd-pbep86"`. MP2-based double hybrids.
///
/// Like wB97X-L-V, these converge their own KS reference (the SCF functional
/// is baked into the double-hybrid definition), then add scaled RI-MP2
/// correlation. Returns early — must not fall through to the generic SCF path.
fn run_mp2_double_hybrid_arm(run: PreScf<'_>, base_kind: DoubleHybridKind) -> Result<(), CliError> {
    let PreScf {
        cfg,
        sys,
        bs,
        rhf_config,
        budget_bytes,
    } = run;
    let method = cfg.method.kind.as_str();
    let (mol, prep) = (sys.mol(), sys.basis());
    // `[dft] dispersion = "d3bj"` selects the published D3(BJ) set of this
    // double hybrid: B2PLYP keeps its coefficients, DSD-PBEP86 switches to the
    // refit set (0.69 HF, 0.31 PBE, 0.44 P86, c_os 0.52, c_ss 0.22). Already
    // validated by `refuse_dispersion_without_ks`.
    let d3bj = cfg.double_hybrid_d3bj().map_err(CliError::msg)?;
    let dh_kind = if d3bj {
        base_kind.with_d3bj()
    } else {
        base_kind
    };
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;

    warn_ignored_dh_functional(cfg, method, base_kind, dh_kind);
    // `rhf_config.df_*_aux` already carry `[scf] df_j_aux`/`df_k_aux` through
    // the shared spelling parser (`""`/"exact"/"none"/"off" -> the `""`
    // no-fit sentinel, a name -> that aux); an omitted key is exact.
    let mut ks_cfg = rhf_config.clone();
    ks_cfg.xc = Some(dh_kind.xc_name().to_string());
    log_jk_path(&ks_cfg);

    let open_shell = mol.multiplicity > 1;
    // From here `ks_cfg` is the config of the ladder rung that converged.
    let (ks, ks_cfg) = solve_double_hybrid_reference(sys, &ks_cfg, method)?;

    let mut mp2_cfg = dh_kind.mp2_config();
    mp2_cfg.frozen_core = cfg.mp2.frozen_core.resolve(mol);
    mp2_cfg.memory_budget_bytes = budget_bytes;

    let dh = if open_shell {
        u_mp2_double_hybrid_on(&dfbs, &ks, &mp2_cfg)
    } else {
        mp2_double_hybrid_on(&dfbs, &ks, &mp2_cfg)
    };
    let r = dh?;
    let dispersion = double_hybrid_d3bj_correction(dh_kind, mol)?;
    let e_total = r.total_energy + dispersion.as_ref().map_or(0.0, |d| d.energy);
    print_double_hybrid_result(
        cfg,
        mol,
        bs,
        prep,
        &DhPrint {
            method,
            d3bj,
            aux_name,
            open_shell,
            iterations: ks.iterations,
            r: &r,
            dispersion: dispersion.as_ref(),
            e_total,
        },
    );
    // The RKS anchor's envelope (elements, basis, functional) describes the
    // plain Kohn-Sham solver, not this functional: each double hybrid's own
    // anchor covers its Kohn-Sham half and carries its own envelope below.
    let scf_cert = scf_certificate_stamped(mol, &ks, &ks_cfg, dispersion.as_ref());
    let cert = ferric_mp2::certificate::mp2_double_hybrid_certificate(
        method, &scf_cert, aux_name, &mp2_cfg,
    );
    for line in double_hybrid_notices(method, d3bj, open_shell) {
        eprintln!("[warning] {line}");
    }
    print_and_note_certificate(&ferric_core::certificate::with_anchor_envelope(
        cert,
        dh_kind.anchor_name(),
        mol,
        bs,
        Some(&aux_bs),
    ));
    Ok(())
}

/// Warn when `[dft] functional` names something other than the double hybrid's
/// own functional: the double hybrid always converges its own reference, so a
/// different one is overridden -- say so rather than let the user believe it
/// did anything (the same courtesy as the wb97x-l-v arm).
fn warn_ignored_dh_functional(
    cfg: &Config,
    method: &str,
    base_kind: DoubleHybridKind,
    dh_kind: DoubleHybridKind,
) {
    if let Some(f) = cfg.dft.functional.as_deref() {
        if !f.eq_ignore_ascii_case(dh_kind.xc_name())
            && !f.eq_ignore_ascii_case(base_kind.xc_name())
        {
            eprintln!(
                "warning: [dft] functional = \"{f}\" is ignored for method.kind = \"{method}\"; \
                 the double hybrid always converges its own {} reference",
                dh_kind.xc_name()
            );
        }
    }
}

/// The double hybrid's own Kohn-Sham reference. An open-shell molecule runs a
/// UKS (`solve_uhf` with the functional set, as `kind = "uhf"` + `[dft]
/// functional` does); a closed shell takes the RKS ladder. An unconverged SCF
/// is an error.
fn solve_double_hybrid_reference(
    sys: &PreparedSystem,
    ks_cfg: &RhfConfig,
    method: &str,
) -> Result<(ferric_scf::result::ScfResult, RhfConfig), CliError> {
    let (ctx, mol, prep, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.bounds());
    let (ks, reached) = if mol.multiplicity > 1 {
        log_jk_path(ks_cfg);
        let ks = solve_uhf(ctx, mol, prep, bounds, ks_cfg).map_err(|e| {
            CliError::msg(format!(
                "UKS reference for method.kind = \"{method}\" failed: {e}"
            ))
        })?;
        (ks, ks_cfg.clone())
    } else {
        let (lr, reached) = ferric_scf::ladder::solve_ksdft_ladder(ctx, mol, prep, bounds, ks_cfg)?;
        (lr.result, reached)
    };
    if !ks.converged {
        return Err(CliError::msg(format!(
            "{} SCF did not converge after {} iterations",
            method, ks.iterations
        )));
    }
    Ok((ks, reached))
}

/// The D3(BJ) term of a D3 double-hybrid set: a geometry sum with the set's
/// published damping row; `None` for a set without one.
fn double_hybrid_d3bj_correction(
    kind: DoubleHybridKind,
    mol: &Molecule,
) -> Result<Option<DispersionCorrection>, CliError> {
    kind.d3bj_functional()
        .map(|functional| {
            ferric_d3::d3bj_params_for_functional(functional)
                .and_then(|params| ferric_d3::d3bj_energy_for_molecule(mol, &params))
                .map(|energy| DispersionCorrection {
                    model: "D3(BJ)",
                    params: functional.to_string(),
                    energy,
                    mbd: None,
                })
                .map_err(|e| CliError::msg(format!("[dft] dispersion: {e}")))
        })
        .transpose()
}

/// What `print_double_hybrid_result` prints.
struct DhPrint<'a> {
    method: &'a str,
    d3bj: bool,
    aux_name: &'a str,
    open_shell: bool,
    iterations: usize,
    r: &'a ferric_mp2::double_hybrid::Mp2DoubleHybridResult,
    dispersion: Option<&'a DispersionCorrection>,
    e_total: f64,
}

fn print_double_hybrid_result(
    cfg: &Config,
    mol: &Molecule,
    bs: &BasisSet,
    prep: &PreparedBasis,
    p: &DhPrint<'_>,
) {
    let r = p.r;
    println!(
        "{}{}/{} (aux: {}) on {}",
        p.method.to_uppercase(),
        if p.d3bj { "-D3(BJ)" } else { "" },
        bs.name,
        p.aux_name,
        cfg.molecule.xyz
    );
    if p.open_shell {
        println!(
            "  reference    = UKS (mult = {}, spin components: E_OS = alpha-beta, E_SS = \
             alpha-alpha + beta-beta)",
            mol.multiplicity
        );
    }
    println!("  nbasis       = {}", prep.nbasis());
    println!("  SCF iters    = {}", p.iterations);
    println!("  E_KS         = {:.10} Hartree", r.e_ks);
    println!("  E_OS (raw)   = {:.10} Hartree", r.spin_components.e_os);
    println!("  E_SS (raw)   = {:.10} Hartree", r.spin_components.e_ss);
    println!(
        "  scaled corr  = {:.10} Hartree (c_os={}, c_ss={})",
        r.e_corr_scaled, r.c_os, r.c_ss
    );
    if let Some(d) = p.dispersion {
        println!(
            "  E_disp       = {:.10} Hartree ({} with {} parameters)",
            d.energy, d.model, d.params
        );
    }
    println!("  Total        = {:.10} Hartree", p.e_total);
}

/// Run-time notices for `b2plyp` and `dsd-pbep86`. Each closed-shell energy
/// is Proven against PySCF at the settings of its `validation_*_pyscf.rs`
/// (see `site/src/reference/validation.md`); the default KS grid is not one of
/// those settings. The quoted shifts are the last recorded output of
/// `default_grid_and_ri_j_storage_shift_the_total` in those tests; run it again
/// after a change of the default grid or fit and update them here. `d3bj` names the D3(BJ) set, and
/// `open_shell` a UKS reference, whose evidence is the small-molecule
/// comparison of `validation_udh_pyscf.rs`. Not a
/// `warning` of the method table, which is reserved for kinds that are not Proven.
fn double_hybrid_notices(method: &str, d3bj: bool, open_shell: bool) -> Vec<String> {
    let (parameters, shift) = match (method, d3bj) {
        ("b2plyp", false) => (
            "Grimme's 2006 set (0.53 HF, 0.47 B88, 0.73 LYP, 0.27 PT2)".to_string(),
            "5.9e-5",
        ),
        ("b2plyp", true) => (
            "Grimme's 2006 set (0.53 HF, 0.47 B88, 0.73 LYP, 0.27 PT2) plus D3(BJ) with the \
             B2PLYP row of Goerigk and Grimme 2011"
                .to_string(),
            "5.9e-5",
        ),
        (_, false) => (
            "the no-dispersion set of Kozuch and Martin 2013 (0.72 HF, 0.28 PBE, 0.44 P86, \
             c_os = 0.51, c_ss = 0.36); the 2011 DSD-PBEP86-D2 set is not available"
                .to_string(),
            "4.6e-5",
        ),
        (_, true) => (
            "the D3(BJ) refit set of Kozuch and Martin 2013 (0.69 HF, 0.31 PBE, 0.44 P86, \
             c_os = 0.52, c_ss = 0.22, D3(BJ) s6 = 0.48, a1 = 0, s8 = 0, a2 = 5.6); the 2011 \
             DSD-PBEP86-D2 set is not available"
                .to_string(),
            "4.6e-5",
        ),
    };
    let scope = if open_shell {
        "The UKS reference is validated against PySCF on small radicals (see \
         validation_udh_pyscf.rs); the closed-shell grid and storage shifts are not measured \
         for it."
    } else {
        "The energy is validated against PySCF on the flat (75, 110) Becke grid; the finer \
         default grid (75, 302 pruned, SSF partition) shifts the total by up to {shift} Ha on \
         the validation systems, a figure taken with the former f32 RI-J storage, which \
         accounts for about 1e-6 Ha of it."
    };
    let scope = scope.replace("{shift}", shift);
    vec![format!(
        "{method}: {scope} The parameters are {parameters}; no benchmark of {method} against \
         experiment or a larger basis is claimed."
    )]
}

/// The omega-RI-CDD route of `laplace-mp2` (`sos = false`) and
/// `laplace-sos-mp2` (`sos = true`): selected by an `[ri]` section or any
/// `[mp2] cdd_*` key (`Config::uses_cdd_route`), validated by
/// `Config::validate_ri`.
fn run_omega_ri_cdd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    sos: bool,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    use ferric_mp2::omega_ri_cdd::{
        omega_ri_cdd_mp2_on, CddEnergy, OmegaRiCddConfig, PseudoOrbitals,
    };
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let d = OmegaRiCddConfig::default();
    let cdd_cfg = OmegaRiCddConfig {
        fit: cfg.ri_fit().map_err(CliError::msg)?,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        n_quad: cfg.mp2.laplace_points(),
        orbitals: PseudoOrbitals::cholesky(cfg.mp2.cdd_tol),
        energy: if sos {
            CddEnergy::sos(cfg.mp2.c_os)
        } else {
            CddEnergy::Mp2
        },
        schwarz_thresh: cfg.mp2.cdd_schwarz_thresh.unwrap_or(d.schwarz_thresh),
        pair_thresh: cfg.mp2.cdd_pair_thresh.unwrap_or(d.pair_thresh),
        memory_budget_bytes: budget_bytes,
    };
    let r = omega_ri_cdd_mp2_on(&dfbs, result, &cdd_cfg)?;
    println!(
        "omega-RI-CDD-{}/{} (aux: {}) on {}",
        if sos { "SOS-MP2" } else { "MP2" },
        bs.name,
        aux_name,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  {r}");
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            if sos {
                "laplace-sos-mp2"
            } else {
                "laplace-mp2"
            },
            r.total_energy,
            serde_json::json!({
                "e_corr": r.e_corr,
                "e_os": r.e_os,
                "e_ss": r.e_ss,
                "fit": r.fit,
                "n_quad": r.n_quad,
                "cdd_tol": cfg.mp2.cdd_tol.unwrap_or(0.0),
                "mean_rank_occ": r.mean_rank_occ,
                "mean_rank_vir": r.mean_rank_vir,
                "pair_fraction": r.pair_fraction,
                "virtual_fraction": r.virtual_fraction,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "laplace-mp2"`. Extracted verbatim from the former
/// `main()` `"laplace-mp2" => { ... }` match arm.
fn run_laplace_mp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    if cfg.uses_cdd_route() {
        run_omega_ri_cdd(cfg, sys, bs, result, budget_bytes, false)?;
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let n_quad = cfg.mp2.laplace_points();
    let lap_result = laplace_ri_mp2_on(
        &dfbs,
        result,
        n_quad,
        cfg.mp2.frozen_core.resolve(mol),
        budget_bytes,
    )?;
    println!(
        "Laplace RI-MP2/{} (aux: {}, n_quad={}) on {}",
        bs.name, aux_name, n_quad, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  MP2 corr   = {:.10} Hartree", lap_result.mp2_corr);
    println!("  E_OS       = {:.10} Hartree", lap_result.e_os);
    println!("  E_SS       = {:.10} Hartree", lap_result.e_ss);
    println!("  Total      = {:.10} Hartree", lap_result.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::laplace_mp2_certificate(
            scf_cert,
            aux_name,
            cfg.mp2.frozen_core.resolve(mol),
            &op,
            n_quad,
        ),
        "Laplace RI-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "laplace-mp2",
            lap_result.total_energy,
            serde_json::json!({
                "e_corr": lap_result.mp2_corr,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "laplace-sos-mp2"`.
///
/// Scaled-opposite-spin MP2 via the Laplace transform. `[mp2] c_os` selects the
/// scaling (default 1.3, Jung/Head-Gordon); `c_os = 1.0` recovers the bare
/// opposite-spin energy, which is the hard internal reference the tests use.
/// `[mp2] sos_formulation` picks the MO or AO algebra — same quantity either
/// way, so it is an implementation choice, not a physics one. An open-shell
/// molecule runs the MO algebra on its UHF reference.
fn run_laplace_sos_mp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    if cfg.uses_cdd_route() {
        run_omega_ri_cdd(cfg, sys, bs, result, budget_bytes, true)?;
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    // Strict parse: an unrecognized value errors rather than silently running
    // the default formulation.
    let formulation = SosFormulation::parse_config_str(
        cfg.mp2.sos_formulation.as_deref(),
        cfg.mp2.domain_cutoff_bohr,
    )?;
    // NOTE: `c_ss` is deliberately NOT read here. SOS-MP2 *is* the c_ss = 0
    // limit — that is what makes the Laplace denominator factorize — so a
    // `c_ss` in the TOML would be silently ignored. Warn instead of lying.
    if cfg.mp2.c_ss.is_some() {
        eprintln!(
            "warning: [mp2] c_ss is ignored for laplace-sos-mp2 — SOS-MP2 is the \
             c_ss = 0 limit by construction (that is what makes the Laplace form \
             factorize). Use method.kind = \"scs-mp2\" if you want a same-spin term."
        );
    }
    let sos_cfg = SosMp2Config {
        c_os: cfg.mp2.c_os.unwrap_or(DEFAULT_SOS_C_OS),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        n_quad: cfg.mp2.laplace_points(),
        memory_budget_bytes: budget_bytes,
        domain_cutoff_bohr: cfg.mp2.domain_cutoff_bohr,
    };
    let sos = laplace_sos_mp2_on(&dfbs, result, &sos_cfg, formulation)?;
    let formulation_label = match formulation {
        SosFormulation::Mo => "MO".to_string(),
        SosFormulation::Ao => "AO (pseudo-density)".to_string(),
        SosFormulation::AoSparse(r) => {
            format!("AO sparse, domain cutoff {r} Bohr — APPROXIMATE")
        }
        SosFormulation::Local(r) => {
            format!("local (Boys LMO x VV-HV LVO), domain cutoff {r} Bohr — APPROXIMATE")
        }
    };
    println!(
        "Laplace SOS-MP2/{} (aux: {}, n_quad={}, {}) on {}",
        bs.name, aux_name, sos.n_quad, formulation_label, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    if let SosFormulation::AoSparse(r) | SosFormulation::Local(r) = formulation {
        println!(
            "  NOTE: domain-restricted AO path (cutoff {r} Bohr) — this is an \
             APPROXIMATION to the exact AO/MO result, converging to it as the \
             cutoff grows. Cross-check against sos_formulation = \"ao\"."
        );
    }
    println!("  E_OS       = {:.10} Hartree  (unscaled)", sos.e_os);
    println!("  c_os       = {:.4}", sos.c_os);
    println!("  SOS corr   = {:.10} Hartree", sos.sos_corr);
    println!("  Total      = {:.10} Hartree", sos.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::sos_mp2_certificate(
            scf_cert,
            aux_name,
            &sos_cfg,
            formulation,
            &op,
        ),
        "Laplace SOS-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "laplace-sos-mp2",
            sos.total_energy,
            serde_json::json!({
                "e_corr": sos.sos_corr,
                "e_os": sos.e_os,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "rpa"` and `"pdep-rpa"`, `task = "energy"`; `pdep-rpa` also
/// writes the NPZ property bundle and the eigenpotential cubes.
fn run_pdep_rpa(run: PostScf<'_>) -> Result<(), CliError> {
    let PostScf {
        cfg,
        sys,
        bs,
        rhf_config,
        budget_bytes,
        result,
        cert: scf_cert,
        proatom,
        ..
    } = run;
    let (mol, prep) = (sys.mol(), sys.basis());
    let aux_name = correlation_aux_name(&cfg.rpa.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let rpa_cfg = PdepRpaConfig {
        // CLI RPA energy + NPZ property export; the property paths that
        // consume the inverse-dielectric stack rebuild their own
        // dielectric, so energy-only here is correct (M9 gate).
        need_inv_dielectric_freq: false,
        // Verified: this arm reads only `e_rpa`, `e_rpa_dft_diag`, and
        // `eigenpotentials` off the RPA result — never `eigenvalues_freq`.
        // The NPZ export calls properties::pdep_polarizability_*, which run
        // their own PDEP-RPA with their own configs and so are unaffected.
        // Opting out skips the per-frequency diagonalization and takes the
        // LU log-det path for the correlation energy.
        need_eigenvalues_freq: false,
        ..cfg
            .rpa
            .rpa_quadrature()
            .and_then(|q| {
                cfg.rpa
                    .pdep_config(q, cfg.rpa.frozen_core.resolve(mol), budget_bytes)
            })
            .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
    };
    // The cube and NPZ exports read the static eigenpotentials; an energy-only
    // run lets the library skip the eigensolve when `trunc_thresh = 0`
    // (`ferric_rpa::energy_route`).
    let exports = cfg.rpa.export_eigpot_prefix.is_some() || cfg.rpa.export_npz.is_some();
    let fit = cfg.ri_fit().map_err(CliError::msg)?;
    // For open-shell molecules (multiplicity > 1) `result` is the shared
    // UHF reference (`solve_open_shell_reference`, or the
    // `read_reference` file): dispatch to the unrestricted RPA on it.
    let (rpa_result, ref_label) = if mol.multiplicity > 1 {
        let rr = if exports {
            ferric_rpa::run_u_pdep_rpa_fitted_on(&dfbs, result, &rpa_cfg, &fit)
        } else {
            ferric_rpa::run_u_pdep_rpa_energy_on(&dfbs, result, &rpa_cfg, &fit)
        }
        .map_err(|e| CliError::verbatim(format!("error (open-shell RPA): {e}")))?;
        (rr, reference_name(result))
    } else {
        let rr = if !fit.is_coulomb() {
            ferric_rpa::run_pdep_rpa_energy_fitted_on(&dfbs, result, &rpa_cfg, &fit)
        } else if exports {
            ferric_rpa::run_pdep_rpa_on(&dfbs, result, &rpa_cfg)
        } else {
            ferric_rpa::run_pdep_rpa_energy_on(&dfbs, result, &rpa_cfg)
        }?;
        (rr, "RHF")
    };
    // Named PDEP only when the run solved for dielectric eigenmodes.
    let kind = if cfg.method.kind == "rpa" {
        "rpa"
    } else {
        ferric_rpa::certificate::rpa_kind_of(&rpa_result)
    };
    let label = ferric_rpa::certificate::rpa_anchor_name(kind);
    if !rpa_result.eigensolver_converged {
        eprintln!(
            "warning: the RPA eigensolver was confined to part of the auxiliary space \
                 (eigenvalues_static/eigenpotentials below are Ritz pairs of unknown error)"
        );
    }
    if let Ok(f) = cfg.ri_fit() {
        if !f.is_coulomb() {
            println!("RI fit: {} (omega-RI RPA, energy only)", f.label());
        }
    }
    println!(
        "{label}/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "{ref_label} energy:            {:>20.10} Hartree",
        result.energy
    );
    println!("RPA correlation:       {:>20.10} Hartree", rpa_result.e_rpa);
    if let Some(e) = rpa_result.e_singles {
        println!("Singles (ROHF):        {e:>20.10} Hartree");
        println!(
            "RPA + singles:         {:>20.10} Hartree",
            rpa_result.e_corr_total()
        );
    }
    let total = result.energy + rpa_result.e_corr_total();
    println!("Total ({ref_label}+RPA):       {total:>20.10} Hartree");
    print_rpa_route_and_modes(kind, &rpa_result);
    let grid = print_frequency_grid(&rpa_cfg, mol, result)?;
    if let Some(e_diag) = rpa_result.e_rpa_dft_diag {
        println!("RI-dRPA check:         {:>20.10} Hartree", e_diag);
    }
    let rpa_cert = ferric_core::certificate::with_anchor_envelope(
        ferric_rpa::certificate::rpa_certificate(kind, scf_cert, aux_name, &rpa_cfg, &rpa_result),
        ferric_rpa::certificate::rpa_anchor_name(ferric_rpa::certificate::rpa_kind_of(&rpa_result)),
        mol,
        bs,
        Some(&aux_bs),
    );
    print_and_note_certificate(&rpa_cert);
    if let Some(rl) = ferric_scf::runlog::log() {
        let record = serde_json::json!({
            "e_corr": rpa_result.e_rpa,
            "e_singles": rpa_result.e_singles,
            "e_corr_total": rpa_result.e_corr_total(),
            "reference": ref_label,
            "e_scf_reference": result.energy,
            "scf_converged": result.converged,
            "eigensolver_converged": rpa_result.eigensolver_converged,
            "quadrature_points": rpa_cfg.quadrature.n_points,
            "quadrature_error_estimate": grid.estimate.map(|b| b.relative_error),
        });
        if cfg.method.kind == "rpa" {
            rl.result("rpa", total, record);
        } else {
            rl.result("pdep-rpa", total, record);
        }
    }
    if let Some(prefix) = cfg.rpa.export_eigpot_prefix.as_deref() {
        let spec = eigpot_cube_spec(&cfg.rpa);
        ferric_export::pdep_bundle::export_eigenpotential_cubes(
            prefix,
            &spec,
            mol,
            aux_name,
            &aux_bs,
            eigenpotentials(&rpa_result),
            &mut ferric_rpa::property_bundle::StdReporter,
        );
    }
    // NPZ feature bundle for diffusion-model export.
    if let Some(npz_path) = cfg.rpa.export_npz.as_deref() {
        let inputs = ferric_rpa::property_bundle::PropertyInputs {
            aux: &dfbs,
            result,
            rpa_cfg: &rpa_cfg,
            rhf_config,
            proatom,
        };
        export_pdep_npz_bundle(cfg, &inputs, &rpa_result, &rpa_cert, npz_path)?;
    }
    Ok(())
}

/// The RPA energy route (stderr) and, for a run in dielectric eigenmodes
/// (`kind` is `pdep-rpa`), how many of them it kept.
fn print_rpa_route_and_modes(kind: &str, r: &ferric_rpa::PdepRpaResult) {
    eprintln!("[ferric] RPA energy route: {}", r.route.describe());
    if kind == "pdep-rpa" {
        println!(
            "Eigenpotentials kept:  {} / {}",
            r.n_eigenpotentials,
            r.n_aux_modes()
        );
    }
}

/// The kept modes of an RPA result, as the file writers take them.
fn eigenpotentials(
    r: &ferric_rpa::PdepRpaResult,
) -> ferric_export::pdep_bundle::Eigenpotentials<'_> {
    ferric_export::pdep_bundle::Eigenpotentials {
        coefficients: &r.eigenpotentials,
        eigenvalues: &r.eigenvalues_static,
    }
}

/// The `[rpa]` cube keys, unset ones at the exporter's defaults.
pub(crate) fn eigpot_cube_spec(r: &config::RpaCfg) -> ferric_export::pdep_bundle::EigpotCubeSpec {
    let d = ferric_export::pdep_bundle::EigpotCubeSpec::default();
    ferric_export::pdep_bundle::EigpotCubeSpec {
        spacing: r.cube_spacing.unwrap_or(d.spacing),
        margin: r.cube_margin.unwrap_or(d.margin),
        count: r.export_eigpot_count.unwrap_or(d.count),
    }
}

/// The `[rpa]` property switches as a [`ferric_rpa::property_bundle::PdepPropertyRequest`]
/// (every `compute_*` defaults on except the ESP surface shell).
pub(crate) fn pdep_property_request(
    r: &config::RpaCfg,
) -> ferric_rpa::property_bundle::PdepPropertyRequest {
    let d = ferric_rpa::property_bundle::PdepPropertyRequest::default();
    ferric_rpa::property_bundle::PdepPropertyRequest {
        esp: r.compute_esp.unwrap_or(d.esp),
        esp_surface: r.compute_esp_surface.unwrap_or(d.esp_surface),
        esp_surface_vdw_scale: r.esp_surface_vdw_scale.unwrap_or(d.esp_surface_vdw_scale),
        esp_surface_n_angular: r.esp_surface_n_angular.unwrap_or(d.esp_surface_n_angular),
        polarizability: r.compute_polarizability.unwrap_or(d.polarizability),
        electric_field: r.compute_electric_field.unwrap_or(d.electric_field),
        alpha_atomic: r.compute_alpha_atomic.unwrap_or(d.alpha_atomic),
        density_matrix: r.compute_density_matrix.unwrap_or(d.density_matrix),
        dipole: r.compute_dipole.unwrap_or(d.dipole),
        lowdin: r.compute_lowdin_charges.unwrap_or(d.lowdin),
        hirshfeld: r.compute_hirshfeld_charges.unwrap_or(d.hirshfeld),
        mulliken: r.compute_mulliken_charges.unwrap_or(d.mulliken),
        chelpg: r.compute_chelpg_charges.unwrap_or(d.chelpg),
        resp: r.compute_resp_charges.unwrap_or(d.resp),
        c6: r.compute_c6.unwrap_or(d.c6),
        c6_source: r.c6_source.clone(),
        c6_partition: r.c6_partition.clone(),
    }
}

/// Compute the PDEP property bundle, write the NPZ and refuse (an error, exit 1) to
/// report success on a bundle missing something the caller asked for.
fn export_pdep_npz_bundle(
    cfg: &Config,
    inputs: &ferric_rpa::property_bundle::PropertyInputs,
    rpa_result: &ferric_rpa::PdepRpaResult,
    rpa_cert: &Certificate,
    npz_path: &str,
) -> Result<(), CliError> {
    use ferric_export::pdep_bundle::{write_pdep_npz, NpzWrite};
    use ferric_rpa::property_bundle::{compute_pdep_properties, PropertyBundleError, StdReporter};
    // Properties that were REQUESTED and did not make it into the bundle are
    // `props.gaps`; the bundle is written regardless with the gaps as absent
    // arrays, which used to leave the process exiting 0 on an incomplete file.
    // See `RpaCfg::allow_partial_npz` for the incident. Recording the
    // REQUESTED-and-failed set, rather than counting absent fields in the
    // finished bundle, keeps a deliberately disabled property
    // (`compute_c6 = false`) from reading as a failure.
    let props = compute_pdep_properties(inputs, &pdep_property_request(&cfg.rpa), &mut StdReporter)
        .map_err(|e| match e {
            PropertyBundleError::Config(e) => {
                CliError::verbatim(format!("config error: [rpa] {e}"))
            }
            PropertyBundleError::Reference(e) => CliError::msg(e),
        })?;
    let rpa_cert_json = rpa_cert.to_json().to_string();
    // A file the caller asked for and did not get is not a warning.
    let written = write_pdep_npz(
        npz_path,
        inputs.result,
        &props,
        eigenpotentials(rpa_result),
        &rpa_cert_json,
    );
    let write_error = written
        .as_ref()
        .err()
        .map(|e| format!("error: failed to write {}: {}", npz_path, e));
    let write_failed = write_error.is_some();
    // Only the rank that wrote the file says so.
    if written.ok() == Some(NpzWrite::Written) {
        println!("Wrote NPZ feature bundle: {}", npz_path);
        if props.c6.is_some() {
            println!(
                "note: NPZ c6_iso/c6_aniso are per-atom PAIR tensors, not the \
                         molecular C6 total — do not sum them to approximate it (can be \
                         20-58% off). Read the NPZ key \"c6_molecular_iso\" for the \
                         value to compare with experiment (site/src/using/export.md). \
                         The per-atom arrays are a PARTITION CONVENTION, not an \
                         observable; the NPZ keys \"c6_partition\"/\"c6_source\" record \
                         which one produced them (decode with .tobytes().decode())."
            );
        }
    }
    // Each property arm warns and continues, which is often the right trade --
    // the SCF is expensive and the properties that DID work are worth keeping.
    // What was wrong is that the PROCESS then exited 0, making an incomplete
    // NPZ indistinguishable from a complete one to any caller that does not
    // re-read stderr (a 500-molecule QM9 feature regeneration lost
    // `alpha_atomic` on 476 of 500 molecules that way). The file is still
    // written before this check: a partial bundle is salvageable. Only the
    // exit status changes.
    let allow_partial = cfg.rpa.allows_partial_npz();
    let n_failed = props.gaps.len() + usize::from(write_failed);
    // `allow_partial_npz` accepts gaps in a bundle that was written; a bundle
    // that was not written at all is always an error.
    if write_failed || (!props.gaps.is_empty() && !allow_partial) {
        let mut lines: Vec<String> = write_error.into_iter().collect();
        lines.push(format!(
            "error: the NPZ bundle is incomplete — {} requested propert{} failed:",
            n_failed,
            if n_failed == 1 { "y" } else { "ies" },
        ));
        lines.extend(props.gaps.iter().map(|g| format!("  - {g}")));
        if write_failed {
            lines.push("  - the bundle could not be written at all".to_string());
        }
        lines.push(
            "Exiting nonzero so a caller does not mistake this for a complete \
                     bundle. Raise [memory] budget_gb if a gate refused, or set \
                     [rpa] allow_partial_npz = true to accept the gaps."
                .to_string(),
        );
        return Err(CliError::verbatim(lines.join("\n")));
    }
    Ok(())
}

/// `method.kind = "gw"`. Extracted verbatim from the former `main()`
/// `"gw" => { ... }` match arm.
/// The open-shell reference for `method.kind = "gw"` and its label.
///
/// `[gw] reference` = `"uhf"` (default) runs `solve_uhf`, `"rohf"` runs
/// `solve_rohf` -- UKS/ROKS when `[rpa] xc` put a functional in
/// `rhf_config.xc` -- with the run's `[scf]` keys. `ferric_gw::run_u_gw` accepts either reference.
fn gw_open_shell_reference(
    cfg: &Config,
    sys: &PreparedSystem,
    rhf_config: &RhfConfig,
) -> Result<(ferric_scf::result::ScfResult, &'static str), String> {
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let label = gw_open_shell_reference_label(cfg)?;
    let result = match cfg.gw.parse_reference()? {
        config::OpenShellReference::Uhf => solve_uhf(ctx, mol, prep, bounds, rhf_config),
        config::OpenShellReference::Rohf => solve_rohf(ctx, mol, prep, op, bounds, rhf_config),
    };
    result
        .map(|r| (r, label))
        .map_err(|e| format!("({label} reference): {e}"))
}

/// The name of the open-shell GW reference `gw_open_shell_reference` solves:
/// UHF/ROHF, or UKS/ROKS when `[rpa] xc` is set.
fn gw_open_shell_reference_label(cfg: &Config) -> Result<&'static str, String> {
    let ks = cfg.rpa.xc.is_some();
    Ok(match cfg.gw.parse_reference()? {
        config::OpenShellReference::Uhf => {
            if ks {
                "UKS"
            } else {
                "UHF"
            }
        }
        config::OpenShellReference::Rohf => {
            if ks {
                "ROKS"
            } else {
                "ROHF"
            }
        }
    })
}

/// The MO diagonal of the KS reference's `V_xc` for GW (on the SCF's grids), its
/// exact exchange built under the run's `[scf] gc_rotation` and `jk_digest`
/// (the reference SCF's direct J/K settings).
fn gw_vxc_diagonal(
    cfg: &Config,
    mol: &ferric_core::mol::Molecule,
    bs: &BasisSet,
    xc_name: &str,
    scf: &ferric_scf::result::ScfResult,
) -> Result<(ndarray::Array1<f64>, ndarray::Array1<f64>), CliError> {
    let grids = ferric_scf::ks_gradient::KsGradGrids::from_result(scf, xc_name);
    ferric_gw::vxc_mo::vxc_diagonal_mo_on_grids(
        mol,
        bs,
        xc_name,
        scf,
        &grids.main,
        &grids.nlc,
        ferric_gw::vxc_mo::JkRoute {
            gc_rotation: cfg.scf.gc_rotation_resolved().map_err(CliError::msg)?,
            jk_digest: cfg.scf.jk_digest_resolved().map_err(CliError::msg)?,
            gc_kernel: cfg.scf.gc_kernel_resolved().map_err(CliError::msg)?,
        },
    )
    .map_err(|e| CliError::msg(format!("vxc_diagonal_mo failed: {e}")))
}

/// The PDEP (`W`) and GW configs of the `"gw"` arm, from the config alone,
/// so [`preflight_gw`] sizes the run with the very configs the arm uses.
fn gw_configs(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> Result<(PdepRpaConfig, ferric_gw::GwConfig), CliError> {
    // frozen_core must match between the PDEP (W) build and the GW self-
    // energy (Σ) build for self-consistency (see GwConfig::frozen_core
    // doc). [gw].frozen_core is the source of truth when set; otherwise
    // fall back to [rpa].frozen_core so a plain [rpa] block still works.
    let gw_frozen_core = cfg
        .gw
        .frozen_core
        .unwrap_or(cfg.rpa.frozen_core)
        .resolve(mol);
    let rpa_cfg = PdepRpaConfig {
        // run_gw forces this on internally regardless of what's set
        // here (GW's Σ_c needs the inverse-dielectric stack), but set
        // it explicitly for clarity at the call site too.
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..cfg
            .rpa
            .gw_quadrature()
            .and_then(|q| cfg.rpa.pdep_config(q, gw_frozen_core, budget_bytes))
            .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
    };
    let gw_cfg = ferric_gw::GwConfig {
        frozen_core: gw_frozen_core,
        memory_budget_bytes: budget_bytes,
        // Reuse the single CLI-wide `--verbose`/`-v` flag / `[scf]
        // verbose` TOML key rather than adding a parallel `[gw] verbose`.
        verbose: cfg.scf.verbose,
        ..cfg
            .gw
            .solver_config()
            .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
    };
    Ok((rpa_cfg, gw_cfg))
}

/// The PDEP config and frozen-core count of the `"bse-tda"` arm, from the
/// config alone (see [`gw_configs`]).
fn bse_tda_pdep_config(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> Result<(PdepRpaConfig, usize), CliError> {
    // frozen_core must match between the PDEP (W) build and the BSE/GW
    // self-energy build for self-consistency, same as the "gw" arm.
    // [gw].frozen_core is the source of truth when set; otherwise fall
    // back to [rpa].frozen_core.
    let bse_frozen_core = cfg
        .gw
        .frozen_core
        .unwrap_or(cfg.rpa.frozen_core)
        .resolve(mol);
    let rpa_cfg = PdepRpaConfig {
        // run_bse_tda runs GW internally, which forces this on regardless
        // of what's set here; set it explicitly for clarity at the call
        // site too (matches the "gw" arm).
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..cfg
            .rpa
            .gw_quadrature()
            .and_then(|q| cfg.rpa.pdep_config(q, bse_frozen_core, budget_bytes))
            .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
    };
    Ok((rpa_cfg, bse_frozen_core))
}

/// SCS-MP2(2terfc) on a basis with no fitted parameters and no `r0`: the run
/// resolves them, but only after the SCF.
fn refuse_2terfc_without_parameters(
    cfg: &Config,
    _sys: &PreparedSystem,
    bs: &BasisSet,
    _budget: Option<usize>,
) -> Result<(), CliError> {
    ferric_mp2::terfc_r0::resolve_scs_2terfc(
        &bs.name,
        cfg.mp2.r0_bonded,
        cfg.mp2.r0_nonbonded,
        cfg.mp2.c_os,
        cfg.mp2.c_ss,
    )
    .map(drop)
    .map_err(|e| CliError::verbatim(format!("config error: [mp2] {e}")))
}

/// The closed-shell `gw` memory pre-flight (`ferric_gw::preflight::gw`),
/// before the reference SCF: the planes `run_gw`'s own guards check only after
/// the SCF and the screening. Open-shell GW keeps its late guards.
fn preflight_gw(
    cfg: &Config,
    sys: &PreparedSystem,
    _bs: &BasisSet,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    if mol.multiplicity > 1 {
        return Ok(());
    }
    let aux_bs = correlation_aux_set(&cfg.rpa.auxbasis, sys.basis_set(), mol)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let (rpa_cfg, gw_cfg) = gw_configs(cfg, mol, budget)?;
    ferric_gw::preflight::gw(&dfbs, &rpa_cfg, &gw_cfg)?;
    Ok(())
}

/// The closed-shell `bse-tda` memory pre-flight (`ferric_gw::preflight::bse`),
/// before the reference SCF and the all-MO G0W0. An open-shell molecule is
/// left to the refusal of the run.
fn preflight_bse_tda(
    cfg: &Config,
    sys: &PreparedSystem,
    _bs: &BasisSet,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    if mol.multiplicity > 1 {
        return Ok(());
    }
    let aux_bs = correlation_aux_set(&cfg.rpa.auxbasis, sys.basis_set(), mol)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let (rpa_cfg, frozen_core) = bse_tda_pdep_config(cfg, mol, budget)?;
    ferric_gw::preflight::bse(
        &dfbs,
        &rpa_cfg,
        frozen_core,
        ferric_gw::bse::BseMethod::Tda,
        &ferric_gw::bse::BseOptions::default(),
    )?;
    Ok(())
}

fn run_gw(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let aux_name = correlation_aux_name(&cfg.rpa.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let (rpa_cfg, gw_cfg) = gw_configs(cfg, mol, budget_bytes)?;
    print_frequency_grid(&rpa_cfg, mol, result)?;
    let ha_to_ev = 27.211_386_245_988_f64;
    if mol.multiplicity > 1 {
        // Open-shell path: `try_run()` already solved the reference through
        // `gw_open_shell_reference` (UHF, or ROHF for `[gw] reference =
        // "rohf"`; UKS/ROKS with `[rpa] xc`), so
        // `result` is that reference; dispatch to run_u_gw.
        let ref_label = gw_open_shell_reference_label(cfg).map_err(CliError::msg)?;
        // KS reference (RPA@PBE0-style): [rpa].xc set ⇒ `result` above is
        // already the UKS/ROKS solve; build per-spin vxc_diag so Σx−vxc enters
        // the per-spin QP equation inside run_u_gw. None (HF reference) ⇒ no
        // shift, matches run_u_gw's documented contract.
        // A ROHF/ROKS reference is semi-canonicalized (run_u_gw would do it
        // internally); doing it HERE lets the ROKS v_xc diagonal below be
        // evaluated on the same per-spin orbitals the QP equation uses. UHF/UKS
        // is borrowed unchanged.
        let result_u = ferric_scf::semicanonical::unrestricted_reference(mol, result)?;
        let vxc_diag = match cfg.rpa.xc.as_deref() {
            Some(xc_name) => {
                let (diag_a, diag_b) = gw_vxc_diagonal(cfg, mol, bs, xc_name, &result_u)?;
                Some((diag_a, diag_b))
            }
            None => None,
        };
        let gw_result = ferric_gw::run_u_gw_on(
            &dfbs,
            &result_u,
            vxc_diag.as_ref().map(|(a, b)| (a, b)),
            &rpa_cfg,
            &gw_cfg,
        )?;
        println!(
            "U-GW[{:?}]/{} (aux: {}, ref: {ref_label}) on {}",
            gw_cfg.method, bs.name, aux_name, cfg.molecule.xyz
        );
        println!("  nbasis     = {}", prep.nbasis());
        println!("  {ref_label} energy: {:.10} Hartree", result.energy);
        println!("  ev iterations = {}", gw_result.n_ev_iter);
        println!("  outer converged = {}", gw_result.outer_converged);
        let two_s = mol.multiplicity as i64 - 1;
        let nocc_a = ((mol.nelec() as i64 + two_s) / 2) as usize;
        let nocc_b = ((mol.nelec() as i64 - two_s) / 2) as usize;
        for (spin_label, nocc, eps_mf, eps_qp, sigma_x, sigma_c, z_factor, qp_converged) in [
            (
                "alpha",
                nocc_a,
                &gw_result.eps_mf_a,
                &gw_result.eps_qp_a,
                &gw_result.sigma_x_a,
                &gw_result.sigma_c_a,
                &gw_result.z_factor_a,
                &gw_result.qp_converged_a,
            ),
            (
                "beta",
                nocc_b,
                &gw_result.eps_mf_b,
                &gw_result.eps_qp_b,
                &gw_result.sigma_x_b,
                &gw_result.sigma_c_b,
                &gw_result.z_factor_b,
                &gw_result.qp_converged_b,
            ),
        ] {
            println!("  -- {spin_label} spin channel --");
            println!(
                "  {:>4} {:>14} {:>14} {:>10} {:>10} {:>10}  qp_converged",
                "MO", "eps_mf(eV)", "eps_qp(eV)", "Sigma_x", "Sigma_c", "Z"
            );
            for (idx, &mo) in gw_result.mo_indices.iter().enumerate() {
                let tag = if nocc >= 1 && mo == nocc - 1 {
                    " (HOMO)"
                } else if mo == nocc {
                    " (LUMO)"
                } else {
                    ""
                };
                println!(
                    "  {:>4} {:>14.4} {:>14.4} {:>10.4} {:>10.4} {:>10.4}  {}{}",
                    mo,
                    eps_mf[idx] * ha_to_ev,
                    eps_qp[idx] * ha_to_ev,
                    sigma_x[idx],
                    sigma_c[idx],
                    z_factor[idx],
                    qp_converged[idx],
                    tag,
                );
            }
            if nocc >= 1 {
                if let Some(loc) = gw_result.mo_indices.iter().position(|&m| m == nocc - 1) {
                    println!("  {spin_label}-HOMO IP = {:.4} eV", -eps_qp[loc] * ha_to_ev);
                }
            }
            if let Some(loc) = gw_result.mo_indices.iter().position(|&m| m == nocc) {
                println!("  {spin_label}-LUMO EA = {:.4} eV", -eps_qp[loc] * ha_to_ev);
            }
        }
        if !gw_result.outer_converged {
            eprintln!(
                "warning: U-{:?} eigenvalue self-consistency did NOT converge in {} \
                     iterations (thresh {:.1e}); QP energies above are the last sweep",
                gw_cfg.method, gw_result.n_ev_iter, gw_cfg.ev_conv_thresh
            );
        }
        for (spin_label, flags) in [
            ("alpha", &gw_result.qp_converged_a),
            ("beta", &gw_result.qp_converged_b),
        ] {
            let unconverged_mos: Vec<usize> = gw_result
                .mo_indices
                .iter()
                .zip(flags.iter())
                .filter(|&(_, &c)| !c)
                .map(|(&m, _)| m)
                .collect();
            if !unconverged_mos.is_empty() {
                eprintln!(
                    "warning: QP Newton solve did not converge for {spin_label} MO(s) \
                         {unconverged_mos:?}; those QP energies are best-effort"
                );
            }
        }
        print_and_note_certificate(&ferric_gw::certificate::u_gw_certificate(
            scf_cert,
            aux_name,
            &rpa_cfg,
            &gw_cfg,
            &gw_result,
            vxc_diag.is_some(),
        ));
        return Ok(());
    }
    // KS reference (RPA@PBE0-style): [rpa].xc set ⇒ `result` above is
    // already the KS-DFT solve (via the xc/df_j_default/df_k_default
    // block); build vxc_diag so Σx−vxc enters the QP self-consistency.
    // None (HF reference) ⇒ no shift, matches run_gw's documented
    // contract.
    let vxc_diag = match cfg.rpa.xc.as_deref() {
        Some(xc_name) => {
            let (diag, _beta) = gw_vxc_diagonal(cfg, mol, bs, xc_name, result)?;
            Some(diag)
        }
        None => None,
    };
    let gw_result = ferric_gw::run_gw_on(&dfbs, result, vxc_diag.as_ref(), &rpa_cfg, &gw_cfg)?;
    let ref_label = if cfg.rpa.xc.is_some() { "KS" } else { "HF" };
    println!(
        "GW[{:?}]/{} (aux: {}, ref: {ref_label}) on {}",
        gw_cfg.method, bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  {ref_label} energy: {:.10} Hartree", result.energy);
    println!("  ev iterations = {}", gw_result.n_ev_iter);
    println!("  outer converged = {}", gw_result.outer_converged);
    println!(
        "  {:>4} {:>14} {:>14} {:>10} {:>10} {:>10}  qp_converged",
        "MO", "eps_mf(eV)", "eps_qp(eV)", "Sigma_x", "Sigma_c", "Z"
    );
    let nocc = (mol.nelec() as usize) / 2;
    for (idx, &mo) in gw_result.mo_indices.iter().enumerate() {
        let tag = if mo == nocc - 1 {
            " (HOMO)"
        } else if mo == nocc {
            " (LUMO)"
        } else {
            ""
        };
        println!(
            "  {:>4} {:>14.4} {:>14.4} {:>10.4} {:>10.4} {:>10.4}  {}{}",
            mo,
            gw_result.eps_mf[idx] * ha_to_ev,
            gw_result.eps_qp[idx] * ha_to_ev,
            gw_result.sigma_x[idx],
            gw_result.sigma_c[idx],
            gw_result.z_factor[idx],
            gw_result.qp_converged[idx],
            tag,
        );
    }
    if nocc >= 1 {
        if let Some(loc) = gw_result.mo_indices.iter().position(|&m| m == nocc - 1) {
            println!("  HOMO IP = {:.4} eV", -gw_result.eps_qp[loc] * ha_to_ev);
        }
    }
    if let Some(loc) = gw_result.mo_indices.iter().position(|&m| m == nocc) {
        println!("  LUMO EA = {:.4} eV", -gw_result.eps_qp[loc] * ha_to_ev);
    }
    if !gw_result.outer_converged {
        eprintln!(
            "warning: {:?} eigenvalue self-consistency did NOT converge in {} \
                 iterations (thresh {:.1e}); QP energies above are the last sweep",
            gw_cfg.method, gw_result.n_ev_iter, gw_cfg.ev_conv_thresh
        );
    }
    let unconverged_mos: Vec<usize> = gw_result
        .mo_indices
        .iter()
        .zip(gw_result.qp_converged.iter())
        .filter(|&(_, &c)| !c)
        .map(|(&m, _)| m)
        .collect();
    if !unconverged_mos.is_empty() {
        eprintln!(
            "warning: QP Newton solve did not converge for MO(s) {unconverged_mos:?}; \
                 those QP energies are best-effort"
        );
    }
    print_and_note_certificate(&ferric_gw::certificate::gw_certificate(
        scf_cert, aux_name, &rpa_cfg, &gw_cfg, &gw_result,
    ));
    Ok(())
}

/// `method.kind = "bse-tda"`. Extracted verbatim from the former `main()`
/// `"bse-tda" => { ... }` match arm.
fn run_bse_tda(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    // Closed-shell (RHF) only — run_bse_tda itself hard-errors on a
    // non-restricted reference; the top-level `result` above is always
    // an RHF solve for method.kind = "bse-tda" (no UHF branch, unlike
    // "gw"), so surface a clearer CLI-level message before the library
    // guard would otherwise fire.
    if mol.multiplicity > 1 {
        return Err(CliError::msg(format!(
            "method.kind = \"bse-tda\" is closed-shell (RHF) only; \
                 mol.multiplicity = {} is unsupported (no open-shell BSE-TDA exists)",
            mol.multiplicity
        )));
    }
    let aux_name = correlation_aux_name(&cfg.rpa.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let (rpa_cfg, bse_frozen_core) = bse_tda_pdep_config(cfg, mol, budget_bytes)?;
    print_frequency_grid(&rpa_cfg, mol, result)?;
    let ha_to_ev = 27.211_386_245_988_f64;
    let bse = ferric_gw::bse::run_bse_tda_on(&dfbs, result, &rpa_cfg, bse_frozen_core)?;
    println!(
        "BSE-TDA[G0W0@HF]/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!(
        "  nocc = {}  nvir = {}  ({} singlet states)",
        bse.nocc,
        bse.nvir,
        bse.omega.len()
    );
    if bse_frozen_core > 0 {
        println!(
            "  frozen core = {bse_frozen_core} (absent from W, the self-energy sum and the (ia) space)"
        );
    }
    println!("  {:>4} {:>12} {:>10}", "n", "Omega (eV)", "f_osc");
    for (n, (&om, &f)) in bse
        .omega
        .iter()
        .zip(bse.oscillator_strength.iter())
        .enumerate()
    {
        println!("  {:>4} {:>12.4} {:>10.5}", n + 1, om * ha_to_ev, f);
    }
    println!(
        "  lowest singlet excitation = {:.4} eV  (f = {:.5})",
        bse.lowest_ev(),
        bse.lowest_oscillator_strength()
    );
    print_and_note_certificate(&ferric_gw::certificate::bse_tda_certificate(
        scf_cert, aux_name, &rpa_cfg, &bse,
    ));
    Ok(())
}

/// `method.kind = "tdhf-static-polarizability"`. Extracted verbatim from the
/// former `main()` `"tdhf-static-polarizability" => { ... }` match arm.
fn run_tdhf_static_polarizability(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    // RPAx@KS static (omega=0) polarizability only. SCOPE: this method
    // is deliberately narrow -- static alpha, nothing else. Do not
    // extend this arm to surface C6/dynamic alpha(iw):
    // site/src/reference/validation.md records a negative result for that extension of this
    // exact kernel (C6 stays ~63% low regardless of gap, worse than
    // ferric's production dRPA/PDEP C6 pipeline). See
    // ferric_gw::bse::run_rpax_static_polarizability's doc comment.
    if mol.multiplicity > 1 {
        return Err(CliError::msg(format!(
            "method.kind = \"tdhf-static-polarizability\" is closed-shell only; \
                 mol.multiplicity = {} is unsupported",
            mol.multiplicity
        )));
    }
    // The path is wired and checked for a KS reference only; require
    // [rpa].xc explicitly rather than silently falling back to an HF
    // reference (see the xc-routing block's comment above for why the old
    // "HF is much worse" justification was retracted).
    if cfg.rpa.xc.is_none() {
        return Err(CliError::msg(
            "method.kind = \"tdhf-static-polarizability\" requires [rpa] xc \
                 (e.g. xc = \"PBE\") -- this path is only wired and checked for a \
                 Kohn-Sham reference"
                .to_string(),
        ));
    }
    let aux_name = correlation_aux_name(&cfg.rpa.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let frozen_core = cfg
        .gw
        .frozen_core
        .unwrap_or(cfg.rpa.frozen_core)
        .resolve(mol);
    let scissor = cfg.gw.scissor_shift();
    let rpa_cfg = PdepRpaConfig {
        // No GW self-energy build in this path (static screening
        // modes from run_pdep_rpa only) -- unlike "gw"/"bse-tda",
        // this does NOT need the inverse-dielectric frequency stack.
        need_inv_dielectric_freq: false,
        need_eigenvalues_freq: true,
        ..cfg
            .rpa
            .rpa_quadrature()
            .and_then(|q| cfg.rpa.pdep_config(q, frozen_core, budget_bytes))
            .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
    };
    let res = ferric_gw::bse::run_rpax_static_polarizability_on(
        &dfbs,
        result,
        &rpa_cfg,
        frozen_core,
        scissor,
    )?;
    println!(
        "RPAx@KS[{}] static polarizability /{} (aux: {}) on {}",
        cfg.rpa.xc.as_deref().unwrap_or("?"),
        bs.name,
        aux_name,
        cfg.molecule.xyz
    );
    println!(
        "  NOTE: static polarizability only -- do not use for C6/dispersion \
             (known negative accuracy result, see site/src/reference/validation.md)"
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  KS energy  = {:.10} Hartree", result.energy);
    println!("  nocc = {}  nvir = {}", res.nocc, res.nvir);
    println!("  alpha tensor (a.u.):");
    for row in &res.tensor {
        println!("    {:>12.6} {:>12.6} {:>12.6}", row[0], row[1], row[2]);
    }
    println!("  alpha_iso (static) = {:.6} a.u.", res.iso);
    print_and_note_certificate(
        &ferric_gw::certificate::tdhf_static_polarizability_certificate(
            scf_cert, aux_name, &rpa_cfg, scissor,
        ),
    );
    Ok(())
}

/// The printed name of an open-shell SCF: `hf` ("UHF"/"ROHF") for plain
/// Hartree-Fock, or `ks[functional]` ("UKS[PBE]"/"ROKS[PBE]") when
/// `RhfConfig::xc` promoted it to Kohn-Sham.
fn open_shell_scf_label(hf: &str, ks: &str, rhf_config: &RhfConfig) -> String {
    match rhf_config.xc.as_deref() {
        None => hf.to_string(),
        Some(f) => format!("{ks}[{f}]"),
    }
}

/// The UHF/UKS energy route, or the constrained solve of `[cdft]`.
fn run_uhf_or_cdft(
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
fn print_certificate(cert: &Certificate) -> serde_json::Value {
    print!("{cert}");
    cert.to_json()
}

/// Print an open-shell SCF certificate and write it as a `certificate` run-log
/// note (these runs return before `try_run()`'s `run_end`).
fn print_and_note_certificate(cert: &Certificate) {
    print!("{cert}");
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note("certificate", cert.to_json());
    }
}

/// `method.kind = "rohf"`, `task = "energy"`: ROHF, or ROKS when `[dft]
/// functional` is set.
fn run_rohf(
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

/// The `auxbasis` a section names, or for an omitted one the RI set matched
/// to the orbital basis `bs` (`ferric_scf::scf_jk::defaults::omitted_ri_aux`,
/// the rule the Python bindings use). The warning of a basis with no matched
/// set goes to stderr and the run log.
fn correlation_aux_name<'c>(given: &'c Option<String>, bs: &BasisSet, mol: &Molecule) -> &'c str {
    if let Some(name) = given {
        return name;
    }
    let omitted = ferric_scf::scf_jk::defaults::omitted_ri_aux(&bs.name, &mol.atoms);
    if let Some(text) = omitted.warning {
        eprintln!("warning: {text}");
        if let Some(rl) = ferric_scf::runlog::log() {
            rl.note(
                "warning",
                serde_json::json!({
                    "kind": "auxbasis_not_matched",
                    "auxbasis": omitted.name,
                    "text": text,
                }),
            );
        }
    }
    omitted.name
}

/// The basis set of [`correlation_aux_name`].
fn correlation_aux_set(
    given: &Option<String>,
    bs: &BasisSet,
    mol: &Molecule,
) -> Result<BasisSet, CliError> {
    Ok(basis::bundled(correlation_aux_name(given, bs, mol))?)
}

/// The RHF + dRPA gradient surface, on the route of its optimization.
fn pdep_rpa_surface(run: GeometryRun<'_>) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        cfg,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let (aux_bs, rpa_cfg, gradient, fallback) =
        rpa_gradient_setup(cfg, mol, bs, op, rhf_config, budget_bytes)?;
    let label = gradient.method.certificate_label_with(fallback.as_deref());
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        ferric_rpa::gradient::total_rpa_gradient_by(
            m,
            bs,
            &aux_bs,
            op,
            &rpa_cfg,
            gradient.clone(),
            warm,
        )
    });
    Ok((surface, label))
}

/// The RI-MP2 gradient surface, on the reference and settings of its
/// optimization.
fn rimp2_surface(run: GeometryRun<'_>) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let mp2_config = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    // An open shell runs on a UHF reference with the
    // unrestricted gradient, as in `run_optimize_rimp2`.
    let gradient_on = if mol.multiplicity > 1 {
        ferric_mp2::u_rimp2_gradient::total_u_rimp2_gradient_on
    } else {
        ferric_mp2::gradient::total_rimp2_gradient_on
    };
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        gradient_on(
            m,
            bs,
            &aux_bs,
            op,
            &mp2_config,
            rhf_config.external_potential.as_ref(),
            &scf_jk,
            warm,
        )
    });
    Ok((surface, label))
}

/// The SCS-MP2 gradient surface, on the reference and settings of its
/// optimization.
fn scs_mp2_surface(run: GeometryRun<'_>) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let scs_config = scs_mp2_config(cfg, mol, budget_bytes);
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    // An open shell runs on a UHF reference with the unrestricted gradient,
    // as in `run_optimize_scs_mp2`.
    let gradient_on = if mol.multiplicity > 1 {
        ferric_mp2::u_rimp2_gradient::total_u_scs_mp2_gradient_on
    } else {
        ferric_mp2::gradient::total_scs_mp2_gradient_on
    };
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        gradient_on(
            m,
            bs,
            &aux_bs,
            &scs_config,
            rhf_config.external_potential.as_ref(),
            &scf_jk,
            warm,
        )
    });
    Ok((surface, label))
}

/// The attenuated RI-MP2 gradient surface, on the reference and settings of its
/// optimization.
fn att_rimp2_surface(run: GeometryRun<'_>) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let att_config = att_rimp2_gradient_config(cfg, mol, budget_bytes);
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    if let Some((terfc_op, ri)) = att_rimp2_terfc_gradient(cfg, mol, bs, budget_bytes)? {
        // terfc: an open shell runs on a UHF reference with the
        // unrestricted gradient, as in `run_optimize_att_rimp2`.
        let gradient_on = if mol.multiplicity > 1 {
            ferric_mp2::att_rimp2_gradient::total_u_terfc_rimp2_gradient_on
        } else {
            ferric_mp2::att_rimp2_gradient::total_terfc_rimp2_gradient_on
        };
        let surface: GradientSurface<'_> = Box::new(move |m, warm| {
            gradient_on(
                m,
                bs,
                &aux_bs,
                terfc_op,
                &ri,
                rhf_config.external_potential.as_ref(),
                &scf_jk,
                warm,
            )
        });
        Ok((surface, label))
    } else {
        // An open shell runs on a UHF reference with the unrestricted gradient,
        // as in `run_optimize_att_rimp2`.
        let gradient_on = if mol.multiplicity > 1 {
            ferric_mp2::att_rimp2_gradient::total_u_att_rimp2_gradient_on
        } else {
            ferric_mp2::att_rimp2_gradient::total_att_rimp2_gradient_on
        };
        let surface: GradientSurface<'_> = Box::new(move |m, warm| {
            gradient_on(
                m,
                bs,
                &aux_bs,
                &att_config,
                rhf_config.external_potential.as_ref(),
                &scf_jk,
                warm,
            )
        });
        Ok((surface, label))
    }
}

/// The SCS-MP2(2terfc) gradient surface, on the reference and settings of its
/// optimization.
fn scs_mp2_2terfc_surface(run: GeometryRun<'_>) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let scs_config = scs_2terfc_config(cfg, mol, bs, budget_bytes)?;
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    // An open shell runs on a UHF reference with the unrestricted gradient,
    // as in `run_optimize_scs_mp2_2terfc`.
    let gradient_on = if mol.multiplicity > 1 {
        ferric_mp2::scs_2terfc_gradient::total_u_scs_mp2_2terfc_gradient_on
    } else {
        ferric_mp2::scs_2terfc_gradient::total_scs_mp2_2terfc_gradient_on
    };
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        gradient_on(
            m,
            bs,
            &aux_bs,
            &scs_config,
            rhf_config.external_potential.as_ref(),
            &scf_jk,
            warm,
        )
    });
    Ok((surface, label))
}

/// The OO-RI-MP2 gradient surface, on the reference and settings of its
/// optimization.
fn oo_rimp2_surface(run: GeometryRun<'_>) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        cfg,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let oo_config = oo_rimp2_config(cfg, mol, budget_bytes);
    ferric_mp2::optimize::check_oo_rimp2_surface(rhf_config, &oo_config).map_err(CliError::msg)?;
    let geometry_rhf = rhf_config.for_geometry_task();
    let label = ferric_mp2::optimize::oo_rimp2_gradient_label(rhf_config);
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        ferric_mp2::optimize::oo_rimp2_energy_gradient(
            m,
            bs,
            &aux_bs,
            op,
            &geometry_rhf,
            &oo_config,
            warm,
        )
    });
    Ok((surface, label))
}

/// `task = "frequencies"` for a correlated `method.kind`
/// ([`Frequencies::Gradient`]): central differences (`[frequencies]
/// delta`, the SCF default otherwise) of the same analytic gradient
/// `task = "optimize"` follows, `6 N_atoms` gradients, through the shared
/// symmetrization, mass-weighting and translation/rotation projection of
/// `harmonic_frequencies_from_gradient`. The certificate names the gradient.
fn run_frequencies_correlated(
    run: GeometryRun<'_>,
    surface: SurfaceOf,
    fd_resume: Option<ferric_scf::geom_restart::ResumeSpec>,
) -> Result<(), CliError> {
    use ferric_scf::frequencies::{harmonic_frequencies_from_gradient_resumable, FrequencyConfig};
    use ferric_scf::warm_start::ScfWarmStart;

    let GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        ..
    } = run;

    if let Some(h) = cfg.frequencies.hessian.as_deref() {
        if !h.eq_ignore_ascii_case("auto") && !h.eq_ignore_ascii_case("finite-difference") {
            return Err(CliError::msg(format!(
                "[frequencies] hessian = \"{h}\" is an SCF Hessian; method.kind = \
                 \"{method}\" differentiates its gradient by finite differences"
            )));
        }
    }
    if dispersion_request(cfg)?.is_some() {
        return Err(CliError::msg(format!(
            "[dft] dispersion is not applied to method.kind = \"{method}\" frequencies"
        )));
    }
    let fcfg = FrequencyConfig {
        fd_resume,
        ..cfg.frequencies.stencil_config().map_err(CliError::msg)?
    };

    // (E, dE/dR) at a geometry, and the certificate's gradient label.
    let (mut surface, label) = surface(run)?;

    // Refuse a bad thermochemistry key or an IR request before any SCF.
    thermo_ir::thermo_config(&cfg.frequencies)?;
    thermo_ir::ir_requested(method, cfg, None)?;
    // `[scf] df_guess = false` turns the displaced SCFs' density-fitted
    // pre-stage off (`ScfWarmStart::with_df_guess`).
    let mut warm =
        ScfWarmStart::anchored(fcfg.scf_warm_start).with_df_guess(cfg.scf.df_guess_enabled());
    let mut res = surface(mol, &mut warm)
        .and_then(|(energy, _)| {
            harmonic_frequencies_from_gradient_resumable(
                mol,
                fcfg.delta,
                energy,
                fcfg.fd_resume.as_ref(),
                |m| surface(m, &mut warm).map(|(_, g)| g),
            )
        })
        .map_err(|e| CliError::verbatim(format!("error computing frequencies: {e}")))?;
    // As the SCF kinds' finite-difference Hessian does (`attach_warm_start`).
    if let Some(line) = warm.summary() {
        println!("{line}");
    }
    res.scf_warm_start = warm.records().to_vec();

    let cert = match task_reference_certificate(method, cfg, ctx, bs, op, rhf_config, mol)? {
        RefCert::Stamped(reference) => {
            ferric_scf::certificate::frequencies_certificate(method, &reference, &res, &fcfg)
                .with_approximation("gradient", label)
        }
        RefCert::Ungraded(why) => Certificate::ungraded(format!("frequencies:{method}")).warn(why),
    };
    let extras =
        thermo_ir::frequency_extras(method, cfg, ctx, mol, bs, op, rhf_config, None, &res)?;
    log_frequencies(&res, &cert, &extras.json);
    println!("Harmonic frequencies/{} on {}", bs.name, cfg.molecule.xyz);
    print_frequency_energy(&res, None);
    print_frequency_table(&res, extras.intensities());
    extras.print();
    print!("{cert}");
    Ok(())
}

/// `method.task = "frequencies"` — harmonic vibrational frequencies.
///
/// FD of the ANALYTIC gradient (6N gradient evaluations) or an analytic
/// Hessian (`[frequencies] hessian`), mass-weighted, with
/// translations/rotations projected out. The full-precision result goes to
/// the JSON run log as a `frequencies` record. The reference is chosen from
/// `method.kind` the same way `run_optimize` does; `[dft] xc` promotes RHF/UHF/
/// ROHF to the corresponding KS variant automatically.
///
/// With `[dft] dispersion = "d3bj"` the Hessian is the analytic KS Hessian
/// plus the analytic D3(BJ) Hessian wherever the run without dispersion would
/// use an analytic Hessian (`harmonic_frequencies_with_geometric_correction`),
/// and central differences of the corrected gradient otherwise. With MBD@rsSCS
/// (RKS, UKS or ROKS, as in `run_optimize`) the Hessian is always the central
/// difference of the CORRECTED gradient `g_KS + g_disp`, each evaluated from
/// the SCF converged at that displaced geometry
/// (`harmonic_frequencies_with_scf_correction`); its density dependence enters
/// through its exact (Z-vector-relaxed) gradient for the reference's own spin
/// densities.
#[allow(clippy::too_many_arguments)]
fn run_frequencies(
    method: &str,
    cfg: &Config,
    toml_path: &std::path::Path,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    budget_bytes: Option<usize>,
) -> Result<(), CliError> {
    use ferric_scf::frequencies::FrequencyConfig;

    let resume_scf = geom_resume::ResumeScf {
        method,
        mol,
        bs,
        op,
        rhf_config,
    };
    let fd_resume = geom_resume::frequencies_resume(cfg, toml_path, ctx, resume_scf)?;
    let reference = match methods::entry(method).frequencies {
        Some(Frequencies::Scf(reference)) => reference,
        Some(Frequencies::Gradient(surface)) => {
            let run = GeometryRun {
                method,
                cfg,
                ctx,
                mol,
                bs,
                op,
                rhf_config,
                budget_bytes,
            };
            return run_frequencies_correlated(run, surface, fd_resume);
        }
        None => {
            return Err(CliError::msg(format!(
                "method.task = \"frequencies\" needs a method.kind with a nuclear \
                 gradient ({}); got \"{method}\", which has none, and a frequency run needs \
                 6N gradients.",
                GRADIENT_KINDS.join(", ")
            )));
        }
    };

    let fcfg = FrequencyConfig {
        reference,
        hessian: cfg.frequencies.hessian_method().map_err(CliError::msg)?,
        fd_resume,
        ..cfg.frequencies.stencil_config().map_err(CliError::msg)?
    };

    // Refuse a bad thermochemistry key before any SCF.
    thermo_ir::thermo_config(&cfg.frequencies)?;
    let (res, at_reference) =
        frequencies_maybe_dispersion(cfg, ctx, mol, bs, op, rhf_config, &fcfg)?;

    let reference =
        frequency_reference_certificate(method, cfg, ctx, bs, op, rhf_config, mol, &res)?;
    let cert = match reference {
        RefCert::Stamped(reference) => {
            ferric_scf::certificate::frequencies_certificate(method, &reference, &res, &fcfg)
        }
        RefCert::Ungraded(why) => Certificate::ungraded(format!("frequencies:{method}")).warn(why),
    };
    let extras = thermo_ir::frequency_extras(
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        Some(fcfg.reference),
        &res,
    )?;
    log_frequencies(&res, &cert, &extras.json);
    println!("Harmonic frequencies/{} on {}", bs.name, cfg.molecule.xyz);
    print_frequency_energy(&res, at_reference.as_ref());
    print_frequency_table(&res, extras.intensities());
    extras.print();
    print!("{cert}");
    Ok(())
}

/// The Hessian/asymmetry/mode lines shared by every frequency printout, with
/// an IR intensity column (km/mol) when `ir` holds one per mode.
fn print_frequency_table(res: &ferric_scf::frequencies::FrequencyResult, ir: Option<&[f64]>) {
    println!("  Hessian           = {}", res.hessian_source.label());
    println!("  gradient evals    = {}", res.n_gradient_evaluations);
    println!("  linear molecule   = {}", res.is_linear);
    // The asymmetry is zero in exact arithmetic, so it is a direct read on
    // whether `delta` and the SCF thresholds are sane for this system. Print it
    // unconditionally rather than burying it -- a large value invalidates every
    // number above it.
    println!("  Hessian asymmetry = {:.3e} Hartree/Bohr^2", res.asymmetry);
    let ir_head = if ir.is_some() { "   IR (km/mol)" } else { "" };
    println!("\n  mode   frequency (cm^-1){ir_head}");
    for (k, w) in res.frequencies.iter().enumerate() {
        let tag = if *w < 0.0 { "  (imaginary)" } else { "" };
        let col = ir.map_or(String::new(), |a| format!("{:>14.4}", a[k]));
        println!("  {:>4}   {:>16.2}{col}{tag}", k + 1, w);
    }
    println!(
        "\n  projected trans/rot (should be ~0): {:?}",
        res.trans_rot_frequencies
            .iter()
            .map(|v| (v * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
}

/// The stamped SCF certificate at the reference geometry of a frequency run.
/// Built from the SCF the Hessian was computed on
/// ([`FrequencyResult::reference_scf`](ferric_scf::frequencies::FrequencyResult)),
/// so the run solves its reference SCF once; a result without one (no route
/// of `harmonic_frequencies*` produces that) re-solves it.
#[allow(clippy::too_many_arguments)]
fn frequency_reference_certificate(
    method: &str,
    cfg: &Config,
    ctx: &ParallelContext,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    mol: &Molecule,
    res: &ferric_scf::frequencies::FrequencyResult,
) -> Result<RefCert, CliError> {
    match res.reference_scf.as_deref() {
        Some(r) => {
            task_reference_certificate_from(method, cfg, ctx, bs, op, mol, &r.scf, r.config.clone())
                .map(|c| RefCert::Stamped(Box::new(c)))
        }
        None => task_reference_certificate(method, cfg, ctx, bs, op, rhf_config, mol),
    }
}

/// The `frequencies` record of the JSON run log: the full-precision numbers
/// the printout rounds (wavenumbers to 0.01 cm^-1), so a consumer or a test
/// can compare a run with the library. `energy` is the total the printout
/// reports (with `[dft] dispersion`, KS + dispersion; `correction_energy` is
/// the dispersion part, 0 without one). `certificate` is the result
/// certificate. `cartesian_hessian` is row-major,
/// Hartree/Bohr^2. `extras` adds the thermochemistry and IR fields
/// ([`thermo_ir::frequency_extras`]). Floats use the run log's non-finite convention
/// ([`ferric_scf::runlog::json_f64`]). No-op without a log.
fn log_frequencies(
    res: &ferric_scf::frequencies::FrequencyResult,
    cert: &Certificate,
    extras: &serde_json::Map<String, serde_json::Value>,
) {
    if let Some(rl) = ferric_scf::runlog::log() {
        let mut record = frequency_record(res, cert);
        if let Some(o) = record.as_object_mut() {
            o.extend(extras.clone());
        }
        rl.note("frequencies", record);
        // The task's terminal record: the Hessian is complete.
        rl.run_end(
            res.energy,
            true,
            "completed",
            serde_json::json!({"task": "frequencies"}),
        );
    }
}

/// The Hessian part of the `frequencies` run-log record.
fn frequency_record(
    res: &ferric_scf::frequencies::FrequencyResult,
    cert: &Certificate,
) -> serde_json::Value {
    use ferric_scf::runlog::json_f64;
    let floats = |v: &mut dyn Iterator<Item = f64>| v.map(json_f64).collect::<Vec<_>>();
    serde_json::json!({
            "hessian_source": res.hessian_source.label(),
            "energy": json_f64(res.energy),
            "correction_energy": json_f64(res.correction_energy),
            "frequencies_cm1": floats(&mut res.frequencies.iter().copied()),
            "trans_rot_frequencies_cm1": floats(&mut res.trans_rot_frequencies.iter().copied()),
            "asymmetry": json_f64(res.asymmetry),
            "n_gradient_evaluations": res.n_gradient_evaluations,
            // One entry per SCF the finite-difference Hessian solved
            // (reference first; empty for an analytic Hessian): its own
            // iterations and those of the density-fitted pre-stage before it.
            "scf_evaluations": res
                .scf_warm_start
                .iter()
                .map(|r| serde_json::json!({
                    "iterations": r.iterations,
                    "df_iterations": r.df_iterations,
                    "warm": r.cold.is_none(),
                    "retried_cold": r.retried_cold,
                }))
                .collect::<Vec<_>>(),
            "cartesian_hessian": floats(&mut res.cartesian_hessian.iter().copied()),
            "certificate": cert.to_json(),
    })
}

/// The frequency run itself: plain, or on the KS + `[dft] dispersion` surface
/// (`harmonic_frequencies_with_geometric_correction` for D3(BJ),
/// `harmonic_frequencies_with_scf_correction` for MBD@rsSCS), returning the correction at
/// the UNDISPLACED geometry for the printout and the run log (the driver
/// evaluates the closure there first). A driver error is reported as
/// `error computing frequencies: ...`.
#[allow(clippy::type_complexity)]
fn frequencies_maybe_dispersion(
    cfg: &Config,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    fcfg: &ferric_scf::frequencies::FrequencyConfig,
) -> Result<
    (
        ferric_scf::frequencies::FrequencyResult,
        Option<DispersionCorrection>,
    ),
    CliError,
> {
    use ferric_scf::frequencies::{
        harmonic_frequencies, harmonic_frequencies_with_scf_correction, FrequencyReference,
    };
    // The spin of the SCF the frequency driver solves for this reference; the
    // MBD@rsSCS model checks that reference's Z-vector is available before
    // any SCF.
    let freq_err = |e: ferric_core::FerricError| {
        CliError::verbatim(format!("error computing frequencies: {e}"))
    };
    let spin = match fcfg.reference {
        FrequencyReference::Rhf => ferric_scf::Spin::Restricted,
        FrequencyReference::Uhf => ferric_scf::Spin::Unrestricted,
        FrequencyReference::Rohf => ferric_scf::Spin::RestrictedOpen,
    };
    // MBD@rsSCS follows the density, so its Hessian is always finite
    // differences of the corrected gradient: refuse an analytic request before
    // the model is built (it solves free atoms), not after. D3(BJ) depends on
    // the geometry only and carries its own analytic Hessian, so every route
    // is open to it.
    if matches!(
        dispersion_request(cfg)?,
        Some(crate::config::DispersionRequest::Mbd { .. })
    ) {
        ferric_scf::frequencies::check_scf_correction_config(fcfg).map_err(freq_err)?;
    }
    let Some(model) =
        dispersion_gradient_model(cfg, ctx, mol, bs, op, rhf_config, "frequencies", spin)?
    else {
        return harmonic_frequencies(ctx, mol, &bs.name, op, rhf_config, fcfg)
            .map(|r| (r, None))
            .map_err(freq_err);
    };
    if let DispersionGradientModel::D3Bj { functional, params } = &model {
        return d3_frequencies(ctx, mol, bs, op, rhf_config, fcfg, functional, params)
            .map_err(freq_err);
    }
    let mut at_reference: Option<DispersionCorrection> = None;
    let res = harmonic_frequencies_with_scf_correction(
        ctx,
        mol,
        &bs.name,
        op,
        rhf_config,
        fcfg,
        |m, scf| {
            let (c, g) = model.evaluate(ctx, m, bs, op, rhf_config, scf)?;
            let e = c.energy;
            at_reference.get_or_insert(c);
            Ok((e, Some(g)))
        },
    )
    .map_err(freq_err)?;
    Ok((res, at_reference))
}

/// Frequencies on the KS + D3(BJ) surface: the analytic SCF Hessian plus the
/// analytic D3(BJ) Hessian wherever `harmonic_frequencies` would use an
/// analytic SCF Hessian, finite differences of the corrected gradient
/// otherwise (`harmonic_frequencies_with_geometric_correction`).
#[allow(clippy::too_many_arguments)]
fn d3_frequencies(
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    fcfg: &ferric_scf::frequencies::FrequencyConfig,
    functional: &str,
    params: &ferric_d3::D3Params,
) -> Result<
    (
        ferric_scf::frequencies::FrequencyResult,
        Option<DispersionCorrection>,
    ),
    ferric_core::FerricError,
> {
    let res = ferric_scf::frequencies::harmonic_frequencies_with_geometric_correction(
        ctx,
        mol,
        &bs.name,
        op,
        rhf_config,
        fcfg,
        |m| d3_geometric_correction(m, params),
    )?;
    let at_reference = DispersionCorrection {
        model: "D3(BJ)",
        params: functional.to_string(),
        energy: res.correction_energy,
        mbd: None,
    };
    Ok((res, Some(at_reference)))
}

/// D3(BJ) energy, gradient and Hessian at `mol`.
fn d3_geometric_correction(
    mol: &Molecule,
    params: &ferric_d3::D3Params,
) -> Result<ferric_scf::frequencies::GeometricCorrection, ferric_core::FerricError> {
    let energy = ferric_d3::d3bj_energy_for_molecule(mol, params)?;
    let rows = ferric_d3::d3bj_gradient_for_molecule(mol, params)?;
    let gradient = ndarray::Array2::from_shape_fn((rows.len(), 3), |(k, a)| rows[k][a]);
    let hessian = ferric_d3::d3bj_hessian_for_molecule(mol, params)?;
    Ok(ferric_scf::frequencies::GeometricCorrection {
        energy,
        gradient,
        hessian,
    })
}

/// The energy lines of a frequency printout. With `[dft] dispersion` they
/// carry the corrected total, the KS energy and the correction at the input
/// geometry, which also go to the JSON run log as a `dispersion` record.
fn print_frequency_energy(
    res: &ferric_scf::frequencies::FrequencyResult,
    at_reference: Option<&DispersionCorrection>,
) {
    match at_reference {
        None => println!("  energy            = {:.10} Hartree", res.energy),
        Some(d) => {
            let scf_energy = res.energy - res.correction_energy;
            println!(
                "  energy            = {:.10} Hartree (KS-DFT + {})",
                res.energy, d.model
            );
            println!("  E(KS-DFT)         = {scf_energy:.10} Hartree");
            match &d.mbd {
                None => println!(
                    "  E(D3BJ)           = {:+.10} Hartree [params: {}]",
                    d.energy, d.params
                ),
                Some(m) => println!(
                    "  E(MBD@rsSCS)      = {:+.10} Hartree [beta: {}, functional: {}, free atoms: {}]",
                    d.energy, m.beta, d.params, m.free_atoms
                ),
            }
            match res.hessian_source {
                ferric_scf::frequencies::HessianSource::FiniteDifference => println!(
                    "  dispersion        = in the Hessian (central differences of the KS + \
                     dispersion analytic gradient)"
                ),
                _ => println!(
                    "  dispersion        = in the Hessian (analytic KS Hessian + analytic {} \
                     Hessian)",
                    d.model
                ),
            }
            log_scf_dispersion(scf_energy, Some(d));
        }
    }
}

/// The last converged SCF an SCF optimizer evaluated, with the geometry it
/// was solved at.
///
/// Every SCF optimizer ends on a geometry it has ALREADY solved: the
/// Cartesian driver returns the `x` of its last evaluation and the internal
/// driver its `current` (see `ferric_scf::optimize`). Re-solving that SCF for
/// the certificate repeated one full SCF per run -- measured on
/// sulfamethoxazole/def2-SVP RHF, 63 s of a 490 s, 5-evaluation run (T017).
/// The per-step correction closure already receives each converged
/// `ScfResult`, so it records the latest one here and the certificate reuses
/// it when -- and only when -- the final geometry is bitwise the recorded one.
struct LastScf<T = ferric_scf::result::ScfResult>(Option<(Vec<f64>, T)>);

impl<T> Default for LastScf<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: Clone> LastScf<T> {
    /// Every coordinate and nuclear charge, compared bit for bit.
    fn key(mol: &Molecule) -> Vec<f64> {
        mol.atoms
            .iter()
            .flat_map(|a| [a.x, a.y, a.zpos, f64::from(a.z)])
            .collect()
    }

    fn record(&mut self, mol: &Molecule, scf: &T) {
        self.0 = Some((Self::key(mol), scf.clone()));
    }

    /// The recorded SCF if it was solved at exactly `mol`'s geometry.
    fn take_for(self, mol: &Molecule) -> Option<T> {
        let want = Self::key(mol);
        self.0.and_then(|(at, scf)| {
            let same = at.len() == want.len()
                && at
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            same.then_some(scf)
        })
    }
}

#[cfg(test)]
mod last_scf_tests {
    use super::LastScf;
    use ferric_core::mol::Molecule;

    fn water() -> Molecule {
        Molecule::parse_xyz(
            "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
            0,
            1,
        )
        .unwrap()
    }

    #[test]
    fn reused_only_at_the_bitwise_identical_geometry() {
        let mol = water();
        assert_eq!(LastScf::<u32>::default().take_for(&mol), None);

        let mut last = LastScf::<u32>::default();
        last.record(&mol, &7);
        assert_eq!(last.take_for(&mol), Some(7));

        // One ulp on one coordinate is a different geometry: re-solve.
        let mut moved = mol.clone();
        moved.atoms[1].y = f64::from_bits(moved.atoms[1].y.to_bits() + 1);
        let mut last = LastScf::<u32>::default();
        last.record(&mol, &7);
        assert_eq!(last.take_for(&moved), None);

        // The LATEST record wins (the optimizer's last evaluation).
        let mut last = LastScf::<u32>::default();
        last.record(&moved, &1);
        last.record(&mol, &2);
        assert_eq!(last.take_for(&mol), Some(2));
    }
}

/// The certificate of a finished geometry optimization: the SCF at the
/// returned geometry is the reference, printed after the result and written
/// as a `certificate` run-log record. `outcome` is `(converged, steps, final
/// energy)` and `search` the search that ran. `final_scf` is the optimizer's own last SCF at `final_mol`
/// ([`LastScf::take_for`]); `None` re-solves it (the correlated optimizers do
/// not expose theirs).
#[allow(clippy::too_many_arguments)]
fn certify_optimization(
    method: &str,
    cfg: &Config,
    ctx: &ParallelContext,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    opt_config: &OptimizeConfig,
    final_mol: &Molecule,
    final_scf: Option<ferric_scf::result::ScfResult>,
    outcome: (bool, usize, f64),
    search: ferric_scf::optimize::SearchSettings,
    gradient: &str,
) -> Result<(), CliError> {
    let (converged, steps, energy) = outcome;
    // The task's terminal record (as the periodic optimizer writes it), so a
    // reader -- `ferric-batch --resume` -- can tell a finished optimization
    // from one that died.
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.run_end(
            energy,
            converged,
            if converged {
                "converged"
            } else {
                "not_converged"
            },
            serde_json::json!({
                "method": method,
                "task": "optimize",
                "steps": steps,
                "final_coords_bohr": final_mol
                    .atoms
                    .iter()
                    .flat_map(|a| [a.x, a.y, a.zpos])
                    .map(ferric_scf::runlog::json_f64)
                    .collect::<Vec<_>>(),
            }),
        );
    }
    let capability = format!("optimize:{method}");
    let reference = match final_scf {
        Some(scf) => RefCert::Stamped(Box::new(task_reference_certificate_from(
            method,
            cfg,
            ctx,
            bs,
            op,
            final_mol,
            &scf,
            ferric_scf::gradient::gradient_task_config(rhf_config).into_owned(),
        )?)),
        None => task_reference_certificate(method, cfg, ctx, bs, op, rhf_config, final_mol)?,
    };
    let cert = match reference {
        RefCert::Stamped(reference) => ferric_scf::certificate::optimize_certificate(
            method, &reference, converged, steps, energy, opt_config, search, gradient,
        ),
        RefCert::Ungraded(why) => Certificate::ungraded(capability).warn(why),
    };
    print_and_note_certificate(&cert);
    Ok(())
}

/// The reference certificate of a geometry task's result certificate.
enum RefCert {
    /// The stamped SCF certificate at the task's final / reference geometry.
    Stamped(Box<Certificate>),
    /// No reference SCF could be solved: the warning the ungraded result
    /// certificate carries instead.
    Ungraded(String),
}

/// The stamped SCF certificate at `mol` for a `task = "optimize"` /
/// `"frequencies"` run of `method`, with the `[dft] dispersion` correction
/// when one is configured, or [`RefCert::Ungraded`] with the warning text when
/// the SCF fails. `Err` is a dispersion error, which ends the run.
fn task_reference_certificate(
    method: &str,
    cfg: &Config,
    ctx: &ParallelContext,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    mol: &Molecule,
) -> Result<RefCert, CliError> {
    // An open-shell correlated optimization (rimp2, att-rimp2) runs on a UHF.
    let spin = methods::entry(method).spin(mol.multiplicity);
    let (scf, used) =
        match ferric_scf::certificate::final_point_scf(ctx, mol, &bs.name, op, rhf_config, spin) {
            Ok(r) => r,
            Err(e) => {
                return Ok(RefCert::Ungraded(format!(
                    "the final-point SCF for this certificate failed: {e}"
                )))
            }
        };
    task_reference_certificate_from(method, cfg, ctx, bs, op, mol, &scf, used)
        .map(|c| RefCert::Stamped(Box::new(c)))
}

/// [`task_reference_certificate`] from an SCF already solved at `mol` with
/// `used` (the geometry drivers' config, `gradient_task_config`).
#[allow(clippy::too_many_arguments)]
fn task_reference_certificate_from(
    method: &str,
    cfg: &Config,
    ctx: &ParallelContext,
    bs: &BasisSet,
    op: Operator,
    mol: &Molecule,
    scf: &ferric_scf::result::ScfResult,
    used: RhfConfig,
) -> Result<Certificate, CliError> {
    let dispersion = if methods::entry(method).is_scf() {
        dispersion_correction(cfg, ctx, mol, bs, op, &used, scf.density_total())?
    } else {
        None
    };
    Ok(scf_certificate_stamped(
        mol,
        scf,
        &used,
        dispersion.as_ref(),
    ))
}

/// The reference route `[scf] jk` resolved to (`apply_scf_jk`) for the
/// RI-MP2 / SCS-MP2 optimize or frequency run of `kind`: four-centre or RI-JK, the SCF its
/// analytic gradient differentiates; any other route is an error.
///
/// The gradient solves its reference at each geometry from this choice
/// alone, so it carries the run's SCF settings (`ScfJk::with_reference`).
fn rimp2_gradient_scf_jk(
    kind: &str,
    rhf_config: &ferric_scf::rhf::RhfConfig,
) -> Result<ferric_scf::scf_jk::ScfJk, String> {
    let route = ferric_scf::scf_jk::effective_jk(rhf_config);
    let jk = match (route.mode, route.j_aux) {
        ("exact", _) => ferric_scf::scf_jk::ScfJk::exact(),
        ("rijk", Some(aux)) => ferric_scf::scf_jk::ScfJk::rijk(
            ferric_scf::FitBasis::bundled(&aux).map_err(|e| e.to_string())?,
        ),
        (other, _) => {
            return Err(format!(
                "method.kind = \"{kind}\", task = \"optimize\" or \"frequencies\" differentiates a \
                 four-centre or an RI-JK reference ([scf] jk = \"exact\" | \"rijk\"); the [scf] fields give the J/K \
                 route \"{other}\""
            ))
        }
    };
    jk.with_reference(rhf_config).map_err(|e| e.to_string())
}

/// The `[rpa]` pieces of an RI-dRPA gradient run (`task = "optimize"` or
/// `"frequencies"`): the RI basis, the RPA configuration, the gradient
/// route (the method, `[rpa] gradient`, else `resolve_default`, and the
/// SCF settings of the reference RHF, `rhf_config`) and the reason
/// for a
/// finite-difference fallback. Exits 1 on a bad `[rpa]` value.
fn rpa_gradient_setup(
    cfg: &Config,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    budget_bytes: Option<usize>,
) -> Result<
    (
        BasisSet,
        PdepRpaConfig,
        ferric_rpa::gradient::RpaGradientRoute,
        Option<String>,
    ),
    CliError,
> {
    let aux_name = correlation_aux_name(&cfg.rpa.auxbasis, bs, mol);
    let aux_bs = basis::bundled(aux_name)?;
    let requested = cfg
        .rpa
        .requested_gradient()
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    let rpa_cfg = PdepRpaConfig {
        run_diagnostics: false,
        // CLI RPA optimize is energy/gradient only (M9 gate).
        need_inv_dielectric_freq: false,
        // Energy/gradient only: no consumer reads `eigenvalues_freq`
        // here, so skip the per-frequency diagonalization and take the
        // LU log-det path for the correlation energy.
        need_eigenvalues_freq: false,
        ..cfg
            .rpa
            .rpa_quadrature()
            .and_then(|q| {
                cfg.rpa
                    .pdep_config(q, cfg.rpa.frozen_core.resolve(mol), budget_bytes)
            })
            .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
    };
    let (gradient, fallback) = match requested {
        Some(g) => (g, None),
        None => ferric_rpa::gradient::RpaGradientMethod::resolve_default(&rpa_cfg, op),
    };
    if let Some(why) = &fallback {
        eprintln!("note: [rpa] gradient unset; using finite differences ({why})");
    }
    // The gradient solves its reference RHF at each geometry from the route
    // alone: the run's SCF settings travel with it.
    let route =
        ferric_rpa::gradient::RpaGradientRoute::from(gradient).with_reference(rhf_config)?;
    Ok((aux_bs, rpa_cfg, route, fallback))
}

/// `task = "optimize"`: the `[optimize]` settings, then the optimizer of the
/// kind's row.
#[allow(clippy::too_many_arguments)]
fn run_optimize(
    method: &str,
    cfg: &Config,
    toml_path: &std::path::Path,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    budget_bytes: Option<usize>,
) -> Result<(), CliError> {
    let opt_config = OptimizeConfig {
        restart: geom_resume::optimize_restart(
            cfg,
            toml_path,
            ctx,
            geom_resume::ResumeScf {
                method,
                mol,
                bs,
                op,
                rhf_config,
            },
        )?,
        ..cfg.optimize.search_config()?
    };
    if let Err(e) = ferric_scf::optimize::refuse_internal_coordinates_in_fixed_frame(
        opt_config.coord_system,
        rhf_config,
    ) {
        return Err(CliError::verbatim(format!("error in [optimize]: {e}")));
    }
    let Some(optimize) = methods::entry(method).optimize else {
        return Err(CliError::msg(format!(
            "geometry optimization is currently only supported for method.kind = {}",
            GRADIENT_KINDS.join(", ")
        )));
    };
    let run = GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
    };
    optimize(run, &opt_config)
}

/// The end of an SCF optimization: the geometry, the energy and the
/// certificate. `label` precedes "Optimization Result" (`""` or `"UHF "`).
///
/// The optimizer walks on the SCF-grid energy of a COSX run, the one its
/// gradient differentiates. A single point adds a final-grid pass, so one is
/// run here at the returned geometry and its energy is the final one
/// ([`ferric_scf::optimize::cosx_single_point`]).
fn report_scf_optimization(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
    label: &str,
    opt_result: &ferric_scf::optimize::OptimizeResult,
    last_scf: LastScf,
) -> Result<(), CliError> {
    let GeometryRun {
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        ..
    } = run;
    println!("\nFinal Optimized Geometry (Bohr):");
    for (i, atom) in opt_result.mol.atoms.iter().enumerate() {
        println!(
            "  {:2} {:2} {:12.8} {:12.8} {:12.8}",
            i, atom.symbol, atom.x, atom.y, atom.zpos
        );
    }
    let mut final_scf = last_scf.take_for(&opt_result.mol);
    let mut energy = opt_result.energy;
    let single_point = final_scf.as_ref().map(|last| {
        ferric_scf::optimize::cosx_single_point(
            ctx,
            &opt_result.mol,
            &bs.name,
            op,
            rhf_config,
            last,
        )
    });
    match single_point {
        Some(Ok(Some(scf))) => {
            if let Some(f) = scf.cosx_final {
                energy += f.e_final - f.e_scf_grid;
                if let Some(rl) = ferric_scf::runlog::log() {
                    rl.note("cosx_final_pass", cosx_final_json(&f));
                }
            }
            final_scf = Some(scf);
        }
        // The optimization stands without it: report its own energy.
        Some(Err(e)) => eprintln!(
            "warning: the COSX final-grid pass at the optimized geometry failed ({e}); the final \
             energy is that of the SCF grid"
        ),
        Some(Ok(None)) | None => {}
    }
    println!("\n{label}Optimization Result:");
    println!("  converged  = {}", opt_result.converged);
    println!("  steps      = {}", opt_result.steps);
    println!("  final E    = {energy:.10} Hartree");
    if let Some(scf) = &final_scf {
        print_cosx_final(scf);
    }
    certify_optimization(
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        opt_config,
        &opt_result.mol,
        final_scf,
        (opt_result.converged, opt_result.steps, energy),
        opt_result.search,
        "analytic",
    )
}

/// `task = "optimize"` of `rhf` and `ksdft`: RHF, or RKS with a functional.
fn run_optimize_rhf(run: GeometryRun<'_>, opt_config: &OptimizeConfig) -> Result<(), CliError> {
    let GeometryRun {
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        ..
    } = run;
    // Dispersion (D3(BJ) or MBD@rsSCS) as an ADDITIVE correction on
    // both halves. It is threaded as a closure rather than as a flag
    // inside `ferric-scf` so that crate stays free of any dispersion
    // model; see `optimize_geometry_with_scf_correction`, which hands
    // the closure the converged SCF at each geometry (MBD@rsSCS needs
    // its density for the Hirshfeld volumes).
    //
    // The energy and the gradient come from the SAME resolved
    // parameters, which is the property that makes optimizing on this
    // surface meaningful -- a mismatched pair converges to a geometry
    // that is a stationary point of neither.
    let model = dispersion_gradient_model(
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        "optimize",
        ferric_scf::Spin::Restricted,
    )?;
    let mut last_scf = LastScf::default();
    let opt_result = optimize_geometry_with_scf_correction(
        ctx,
        mol,
        &bs.name,
        op,
        rhf_config,
        opt_config,
        |m, scf| {
            last_scf.record(m, scf);
            match &model {
                Some(d) => {
                    let (c, g) = d.evaluate(ctx, m, bs, op, rhf_config, scf)?;
                    Ok((c.energy, Some(g)))
                }
                None => Ok((0.0, None)),
            }
        },
    )
    .map_err(|e| CliError::verbatim(format!("error during optimization: {e}")))?;
    report_scf_optimization(run, opt_config, "", &opt_result, last_scf)
}

/// `task = "optimize"` of `uhf`: UHF, or UKS with a functional.
fn run_optimize_uhf(run: GeometryRun<'_>, opt_config: &OptimizeConfig) -> Result<(), CliError> {
    let GeometryRun {
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        ..
    } = run;
    // UKS when `rhf_config.xc` is set (`kind = "uhf"` + functional, or
    // `ksdft` on an open-shell molecule): `optimize_geometry_uhf_with_scf_correction` then
    // takes `ks_gradient_uks`.
    // `[dft] dispersion` is applied as on the closed-shell path: D3(BJ)
    // from the geometry, MBD@rsSCS from the UKS spin densities with the
    // unrestricted Z-vector relaxation term.
    let label = open_shell_scf_label("UHF", "UKS", rhf_config);
    let model = dispersion_gradient_model(
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        "optimize",
        ferric_scf::Spin::Unrestricted,
    )?;
    let mut last_scf = LastScf::default();
    let opt_result = optimize_geometry_uhf_with_scf_correction(
        ctx,
        mol,
        &bs.name,
        op,
        rhf_config,
        opt_config,
        |m, scf| {
            last_scf.record(m, scf);
            match &model {
                Some(d) => {
                    let (c, g) = d.evaluate(ctx, m, bs, op, rhf_config, scf)?;
                    Ok((c.energy, Some(g)))
                }
                None => Ok((0.0, None)),
            }
        },
    )
    .map_err(|e| CliError::verbatim(format!("error during {label} optimization: {e}")))?;
    report_scf_optimization(run, opt_config, &format!("{label} "), &opt_result, last_scf)
}

/// `task = "optimize"` of `rohf`: ROHF, or ROKS with a functional.
fn run_optimize_rohf(run: GeometryRun<'_>, opt_config: &OptimizeConfig) -> Result<(), CliError> {
    let GeometryRun {
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        ..
    } = run;
    // ROKS (`ks_gradient_roks`) when `[dft] functional` is set.
    // `[dft] dispersion` as on the UKS path: D3(BJ) from the geometry,
    // MBD@rsSCS from the ROKS spin densities with the ROKS Z-vector
    // relaxation term.
    let label = open_shell_scf_label("ROHF", "ROKS", rhf_config);
    let model = dispersion_gradient_model(
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        "optimize",
        ferric_scf::Spin::RestrictedOpen,
    )?;
    let mut last_scf = LastScf::default();
    let opt_result = optimize_geometry_rohf_with_scf_correction(
        ctx,
        mol,
        &bs.name,
        op,
        rhf_config,
        opt_config,
        |m, scf| {
            last_scf.record(m, scf);
            match &model {
                Some(d) => {
                    let (c, g) = d.evaluate(ctx, m, bs, op, rhf_config, scf)?;
                    Ok((c.energy, Some(g)))
                }
                None => Ok((0.0, None)),
            }
        },
    )
    .map_err(|e| CliError::verbatim(format!("error during {label} optimization: {e}")))?;
    report_scf_optimization(run, opt_config, &format!("{label} "), &opt_result, last_scf)
}

/// `task = "optimize"`, `kind = "pdep-rpa"`: the RHF + dRPA surface on the
/// analytic RPA gradient.
fn run_optimize_pdep_rpa(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
) -> Result<(), CliError> {
    let GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
    } = run;
    let (aux_bs, rpa_cfg, gradient, fallback) =
        rpa_gradient_setup(cfg, mol, bs, op, rhf_config, budget_bytes)?;
    let opt_result = ferric_rpa::optimize::optimize_geometry_rpa(
        mol,
        bs,
        &aux_bs,
        op,
        &rpa_cfg,
        opt_config,
        gradient.clone(),
    )
    .map_err(|e| CliError::verbatim(format!("error during RPA optimization: {e}")))?;
    println!("\nFinal Optimized Geometry (Bohr):");
    for (i, atom) in opt_result.mol.atoms.iter().enumerate() {
        println!(
            "  {:2} {:2} {:12.8} {:12.8} {:12.8}",
            i, atom.symbol, atom.x, atom.y, atom.zpos
        );
    }
    println!("\nRPA Optimization Result:");
    println!("  converged  = {}", opt_result.converged);
    println!("  steps      = {}", opt_result.steps);
    println!(
        "  final E    = {:.10} Hartree (RHF + RPA)",
        opt_result.energy
    );
    certify_optimization(
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        opt_config,
        &opt_result.mol,
        None,
        (opt_result.converged, opt_result.steps, opt_result.energy),
        opt_result.search,
        &gradient.method.certificate_label_with(fallback.as_deref()),
    )?;
    Ok(())
}

/// `task = "optimize"`, `kind = "rimp2"`: the RI-MP2 surface on an RHF
/// reference, or the unrestricted RI-MP2 surface on a UHF reference for an
/// open-shell molecule (`ferric_mp2::optimize::optimize_geometry_u_rimp2_on`),
/// with the reference on `[scf] jk` (`exact` or `rijk`).
fn run_optimize_rimp2(run: GeometryRun<'_>, opt_config: &OptimizeConfig) -> Result<(), CliError> {
    let GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
    } = run;
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, bs, mol);
    let aux_bs = basis::bundled(aux_name)?;
    let mp2_config = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    // An open shell (validated by `Config::validate_multiplicity`)
    // runs on a UHF reference with the unrestricted gradient.
    let open_shell = mol.multiplicity > 1;
    let driver = if open_shell {
        ferric_mp2::optimize::optimize_geometry_u_rimp2_on
    } else {
        ferric_mp2::optimize::optimize_geometry_rimp2_on
    };
    let opt_result = driver(
        mol,
        bs,
        &aux_bs,
        op,
        &mp2_config,
        opt_config,
        rhf_config.external_potential.as_ref(),
        &scf_jk,
    )
    .map_err(|e| CliError::verbatim(format!("error during RI-MP2 optimization: {e}")))?;
    println!("\nFinal Optimized Geometry (Bohr):");
    for (i, atom) in opt_result.mol.atoms.iter().enumerate() {
        println!(
            "  {:2} {:2} {:12.8} {:12.8} {:12.8}",
            i, atom.symbol, atom.x, atom.y, atom.zpos
        );
    }
    println!("\nRI-MP2 Optimization Result:");
    println!("  converged  = {}", opt_result.converged);
    println!("  steps      = {}", opt_result.steps);
    println!(
        "  final E    = {:.10} Hartree ({})",
        opt_result.energy,
        if open_shell {
            "UHF + UMP2"
        } else {
            "RHF + MP2"
        }
    );
    certify_optimization(
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        opt_config,
        &opt_result.mol,
        None,
        (opt_result.converged, opt_result.steps, opt_result.energy),
        opt_result.search,
        &ferric_mp2::optimize::rimp2_gradient_label(&scf_jk),
    )?;
    Ok(())
}

/// `method.kind = "scs-mp2"`, `task = "optimize"`: SCS-MP2 through
/// [`ferric_mp2::optimize::optimize_geometry_scs_mp2_on`] (the driver the
/// Python `run_optimize(method="scs-mp2")` calls), on an RHF reference or, for
/// an open-shell molecule, a UHF reference, with the
/// `[mp2] auxbasis` / `c_os` / `c_ss` / `frozen_core` of the energy run and the
/// reference on `[scf] jk` (`"exact"` or `"rijk"`).
fn run_optimize_scs_mp2(run: GeometryRun<'_>, opt_config: &OptimizeConfig) -> Result<(), CliError> {
    let GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
    } = run;
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, bs, mol);
    let aux_bs = basis::bundled(aux_name)?;
    let scs_config = scs_mp2_config(cfg, mol, budget_bytes);
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let opt_result = ferric_mp2::optimize::optimize_geometry_scs_mp2_on(
        mol,
        bs,
        &aux_bs,
        &scs_config,
        opt_config,
        rhf_config.external_potential.as_ref(),
        &scf_jk,
    )
    .map_err(|e| CliError::verbatim(format!("error during SCS-MP2 optimization: {e}")))?;
    println!("\nFinal Optimized Geometry (Bohr):");
    for (i, atom) in opt_result.mol.atoms.iter().enumerate() {
        println!(
            "  {:2} {:2} {:12.8} {:12.8} {:12.8}",
            i, atom.symbol, atom.x, atom.y, atom.zpos
        );
    }
    println!(
        "\nSCS-MP2 Optimization Result (c_OS={:.3}, c_SS={:.3}):",
        scs_config.c_os, scs_config.c_ss
    );
    println!("  converged  = {}", opt_result.converged);
    println!("  steps      = {}", opt_result.steps);
    println!(
        "  final E    = {:.10} Hartree ({})",
        opt_result.energy,
        if mol.multiplicity > 1 {
            "UHF + SCS-UMP2"
        } else {
            "RHF + SCS-MP2"
        }
    );
    certify_optimization(
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        opt_config,
        &opt_result.mol,
        None,
        (opt_result.converged, opt_result.steps, opt_result.energy),
        opt_result.search,
        &ferric_mp2::optimize::rimp2_gradient_label(&scf_jk),
    )?;
    Ok(())
}

/// `method.kind = "att-rimp2"`, `task = "optimize"`: attenuated (erfc)
/// RI-MP2 through [`ferric_mp2::optimize::optimize_geometry_att_rimp2_on`]
/// on an RHF reference, or
/// [`ferric_mp2::optimize::optimize_geometry_u_att_rimp2_on`] on a UHF
/// reference for an open-shell molecule (the drivers the Python
/// `run_optimize(method="att-rimp2")` calls), with the `[mp2] auxbasis` /
/// `omega` / `frozen_core` of the energy run and the Coulomb reference on
/// `[scf] jk` (`"exact"` or `"rijk"`).
fn run_optimize_att_rimp2(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
) -> Result<(), CliError> {
    let GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
    } = run;
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, bs, mol);
    let aux_bs = basis::bundled(aux_name)?;
    let att_config = att_rimp2_gradient_config(cfg, mol, budget_bytes);
    let terfc = att_rimp2_terfc_gradient(cfg, mol, bs, budget_bytes)?;
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let open_shell = mol.multiplicity > 1;
    let ext = rhf_config.external_potential.as_ref();
    let opt_result = match terfc {
        Some((terfc_op, ref ri)) if open_shell => {
            ferric_mp2::optimize::optimize_geometry_u_terfc_rimp2_on(
                mol, bs, &aux_bs, terfc_op, ri, opt_config, ext, &scf_jk,
            )
        }
        Some((terfc_op, ref ri)) => ferric_mp2::optimize::optimize_geometry_terfc_rimp2_on(
            mol, bs, &aux_bs, terfc_op, ri, opt_config, ext, &scf_jk,
        ),
        None if open_shell => ferric_mp2::optimize::optimize_geometry_u_att_rimp2_on(
            mol,
            bs,
            &aux_bs,
            &att_config,
            opt_config,
            ext,
            &scf_jk,
        ),
        None => ferric_mp2::optimize::optimize_geometry_att_rimp2_on(
            mol,
            bs,
            &aux_bs,
            &att_config,
            opt_config,
            ext,
            &scf_jk,
        ),
    }
    .map_err(|e| CliError::verbatim(format!("error during attenuated RI-MP2 optimization: {e}")))?;
    println!("\nFinal Optimized Geometry (Bohr):");
    for (i, atom) in opt_result.mol.atoms.iter().enumerate() {
        println!(
            "  {:2} {:2} {:12.8} {:12.8} {:12.8}",
            i, atom.symbol, atom.x, atom.y, atom.zpos
        );
    }
    match terfc {
        Some((terfc_op, _)) => println!(
            "\nAttenuated RI-MP2 (terfc, r0={:.3} Å, ω={:.4} Å⁻¹) Optimization Result:",
            terfc_op.distance * ferric_core::units::BOHR_TO_ANGSTROM,
            terfc_op.omega / ferric_core::units::BOHR_TO_ANGSTROM
        ),
        None => println!(
            "\nAttenuated RI-MP2 (erfc, ω={:.3} Å⁻¹) Optimization Result:",
            att_config.omega / ferric_core::units::BOHR_INV_PER_ANG_INV
        ),
    }
    println!("  converged  = {}", opt_result.converged);
    println!("  steps      = {}", opt_result.steps);
    println!(
        "  final E    = {:.10} Hartree ({})",
        opt_result.energy,
        if open_shell {
            "UHF + att-UMP2"
        } else {
            "RHF + att-MP2"
        }
    );
    certify_optimization(
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        opt_config,
        &opt_result.mol,
        None,
        (opt_result.converged, opt_result.steps, opt_result.energy),
        opt_result.search,
        &ferric_mp2::optimize::rimp2_gradient_label(&scf_jk),
    )?;
    Ok(())
}

/// `method.kind = "scs-mp2-2terfc"`, `task = "optimize"`: SCS-MP2(2terfc)
/// through [`ferric_mp2::optimize::optimize_geometry_scs_mp2_2terfc_on`] (the
/// driver the Python `run_optimize(method="scs-mp2-2terfc")` calls), on an
/// RHF reference or, for an open-shell molecule, a UHF reference, with the
/// `[mp2]` r0/c_os/c_ss/frozen core of the energy run and the Coulomb
/// reference on `[scf] jk` (`"exact"` or `"rijk"`).
fn run_optimize_scs_mp2_2terfc(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
) -> Result<(), CliError> {
    let GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
    } = run;
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, bs, mol);
    let aux_bs = basis::bundled(aux_name)?;
    let scs_config = scs_2terfc_config(cfg, mol, bs, budget_bytes)?;
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let opt_result = ferric_mp2::optimize::optimize_geometry_scs_mp2_2terfc_on(
        mol,
        bs,
        &aux_bs,
        &scs_config,
        opt_config,
        rhf_config.external_potential.as_ref(),
        &scf_jk,
    )
    .map_err(|e| CliError::verbatim(format!("error during SCS-MP2(2terfc) optimization: {e}")))?;
    println!("\nFinal Optimized Geometry (Bohr):");
    for (i, atom) in opt_result.mol.atoms.iter().enumerate() {
        println!(
            "  {:2} {:2} {:12.8} {:12.8} {:12.8}",
            i, atom.symbol, atom.x, atom.y, atom.zpos
        );
    }
    println!(
        "\nSCS-MP2(2terfc) Optimization Result (r0(1)={:.3} Å, r0(2)={:.3} Å, c_OS={:.3}, c_SS={:.3}):",
        scs_config.r0_bonded * ferric_core::units::BOHR_TO_ANGSTROM,
        scs_config.r0_nonbonded * ferric_core::units::BOHR_TO_ANGSTROM,
        scs_config.c_os,
        scs_config.c_ss
    );
    println!("  converged  = {}", opt_result.converged);
    println!("  steps      = {}", opt_result.steps);
    println!(
        "  final E    = {:.10} Hartree ({})",
        opt_result.energy,
        if mol.multiplicity > 1 {
            "UHF + SCS-UMP2(2terfc)"
        } else {
            "RHF + SCS-MP2(2terfc)"
        }
    );
    certify_optimization(
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        opt_config,
        &opt_result.mol,
        None,
        (opt_result.converged, opt_result.steps, opt_result.energy),
        opt_result.search,
        &ferric_mp2::optimize::rimp2_gradient_label(&scf_jk),
    )?;
    Ok(())
}

/// The terfc operator and RI-MP2 configuration of an att-rimp2 optimize or
/// frequency run with `att_operator = "terfc"` (the operator of the energy
/// run, `r0` from `[mp2] att_r0` or the basis default, `att_omega` when
/// decoupled), or `None` for the default erfc operator.
fn att_rimp2_terfc_gradient(
    cfg: &Config,
    mol: &Molecule,
    bs: &BasisSet,
    budget_bytes: Option<usize>,
) -> Result<Option<(Operator, RiMp2Config)>, CliError> {
    let terfc = cfg
        .mp2
        .att_rimp2_op()
        .map(|o| o == config::AttRimp2Op::Terfc)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    if !terfc {
        return Ok(None);
    }
    if let Some(note) = cfg
        .mp2
        .att_terfc_r0(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
        .note
    {
        println!("{note}");
    }
    let op = cfg
        .mp2
        .att_rimp2_operator(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    let ri = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    Ok(Some((op, ri)))
}

/// The `[mp2]` attenuated RI-MP2 configuration of the optimize and frequency
/// runs: the erfc ω of the energy run (`omega`, Å⁻¹, default 0.420), its
/// frozen core and the memory budget. `[local]` is refused before this by
/// `Config::validate_task_compat`; `att_operator = "terfc"` takes
/// [`att_rimp2_terfc_gradient`] instead.
fn att_rimp2_gradient_config(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> AttenuatedMp2Config {
    AttenuatedMp2Config {
        omega: cfg.mp2.omega_per_angstrom() * ferric_core::units::BOHR_INV_PER_ANG_INV,
        scaling: 1.0,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        screen_thresh: None,
        memory_budget_bytes: budget_bytes,
    }
}

/// The `[mp2]` SCS-MP2(2terfc) configuration of the energy, optimize and
/// frequency runs: r0(1)/r0(2) in Å in the TOML (the Python convention),
/// Bohr in the library, resolved for the basis by
/// `ferric_mp2::terfc_r0::resolve_scs_2terfc` (its note, if any, is printed),
/// with `c_os`/`c_ss`, the frozen core and the memory budget. Exits 1 on a
/// bad value or `r0_nonbonded <= r0_bonded`.
fn scs_2terfc_config(
    cfg: &Config,
    mol: &Molecule,
    bs: &BasisSet,
    budget_bytes: Option<usize>,
) -> Result<ScsMp2TerfcConfig, CliError> {
    const ANG2BOHR: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
    let params = ferric_mp2::terfc_r0::resolve_scs_2terfc(
        &bs.name,
        cfg.mp2.r0_bonded,
        cfg.mp2.r0_nonbonded,
        cfg.mp2.c_os,
        cfg.mp2.c_ss,
    )
    .map_err(|e| CliError::verbatim(format!("config error: [mp2] {e}")))?;
    if let Some(note) = &params.note {
        println!("{note}");
    }
    let scs_config = ScsMp2TerfcConfig {
        r0_bonded: params.r0_bonded_angstrom * ANG2BOHR,
        r0_nonbonded: params.r0_nonbonded_angstrom * ANG2BOHR,
        c_os: params.c_os,
        c_ss: params.c_ss,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
    };
    if scs_config.r0_nonbonded <= scs_config.r0_bonded {
        return Err(CliError::msg(
            "[mp2] r0_nonbonded must be > r0_bonded".to_string(),
        ));
    }
    Ok(scs_config)
}

/// The `[mp2]` SCS-MP2 configuration of the energy and optimize runs.
fn scs_mp2_config(cfg: &Config, mol: &Molecule, budget_bytes: Option<usize>) -> ScsMp2Config {
    let d = ScsMp2Config::default();
    ScsMp2Config {
        c_os: cfg.mp2.c_os.unwrap_or(d.c_os),
        c_ss: cfg.mp2.c_ss.unwrap_or(d.c_ss),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
    }
}

/// The `[mp2] oo_*` OO-RI-MP2 configuration of the optimize and frequency runs.
fn oo_rimp2_config(cfg: &Config, mol: &Molecule, budget_bytes: Option<usize>) -> OoRiMp2Config {
    let d = OoRiMp2Config::default();
    OoRiMp2Config {
        max_iter: cfg.mp2.oo_max_iter.unwrap_or(d.max_iter),
        grad_conv: cfg.mp2.oo_grad_conv.unwrap_or(d.grad_conv),
        level_shift: cfg.mp2.oo_level_shift.unwrap_or(d.level_shift),
        diis_size: cfg.mp2.oo_diis_size.unwrap_or(d.diis_size),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        verbose: cfg.scf.verbose,
        ..d
    }
}

/// `method.kind = "oo-rimp2"`, `task = "optimize"`: closed-shell OO-RI-MP2
/// through [`ferric_mp2::optimize::optimize_geometry_oo_rimp2`] (the driver
/// the Python `run_optimize(method="oo-rimp2")` calls), with the `[mp2] oo_*`
/// loop keys of the energy run, on the four-centre or `[scf] jk = "rijk"`
/// reference that `rhf_config` carries.
fn run_optimize_oo_rimp2(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
) -> Result<(), CliError> {
    let GeometryRun {
        method,
        cfg,
        ctx,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
    } = run;
    // An open-shell molecule is refused at load time
    // (`Config::validate_multiplicity`: no unrestricted MP2 nuclear gradient).
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, bs, mol);
    let aux_bs = basis::bundled(aux_name)?;
    let oo_config = oo_rimp2_config(cfg, mol, budget_bytes);
    let opt_result = ferric_mp2::optimize::optimize_geometry_oo_rimp2(
        mol, bs, &aux_bs, op, rhf_config, &oo_config, opt_config,
    )
    .map_err(|e| CliError::verbatim(format!("error during OO-RI-MP2 optimization: {e}")))?;
    println!("\nFinal Optimized Geometry (Bohr):");
    for (i, atom) in opt_result.mol.atoms.iter().enumerate() {
        println!(
            "  {:2} {:2} {:12.8} {:12.8} {:12.8}",
            i, atom.symbol, atom.x, atom.y, atom.zpos
        );
    }
    println!("\nOO-RI-MP2 Optimization Result:");
    println!("  converged  = {}", opt_result.converged);
    println!("  steps      = {}", opt_result.steps);
    println!(
        "  final E    = {:.10} Hartree (OO-RI-MP2)",
        opt_result.energy
    );
    certify_optimization(
        method,
        cfg,
        ctx,
        bs,
        op,
        rhf_config,
        opt_config,
        &opt_result.mol,
        None,
        (opt_result.converged, opt_result.steps, opt_result.energy),
        opt_result.search,
        &ferric_mp2::optimize::oo_rimp2_gradient_label(rhf_config),
    )?;
    Ok(())
}

/// TDA/TDDFT on a functional with no complete f_xc kernel (VV10, a meta-GGA
/// without one), or with an unknown `[tddft] solver` or `spin`, is refused;
/// check it before the reference SCF is spent on a run that cannot finish.
fn refuse_tddft_xc_without_kernel(
    cfg: &Config,
    _sys: &PreparedSystem,
    _bs: &BasisSet,
    _budget: Option<usize>,
) -> Result<(), CliError> {
    cfg.tddft.solver().map_err(CliError::msg)?;
    cfg.tddft.spin().map_err(CliError::msg)?;
    if let Some(xc_name) = cfg.tddft.xc.as_deref() {
        ferric_dft::lr_kernel::resolve_response_xc(xc_name, "[tddft] xc").map_err(CliError::msg)?;
    }
    Ok(())
}

/// The exact exchange a TDDFT run used: `c_HF = 0.20` for a global hybrid,
/// `c_sr = 0.19, c_lr = 0.65, omega = 0.33` for a range-separated one.
fn tddft_exchange_label(r: &ferric_tddft::TddftResult) -> String {
    if r.omega == 0.0 {
        format!("c_HF = {:.2}", r.c_hf)
    } else {
        format!(
            "c_sr = {:.4}, c_lr = {:.4}, omega = {:.4} bohr^-1",
            r.c_hf, r.c_lr, r.omega
        )
    }
}

/// The grid line a KS `tda`/`tddft` run prints: the reference SCF and the
/// f_xc kernel share this grid, and the line says why it was chosen.
fn tddft_grid_line(xc: &str, g: &ferric_dft::grid::AtomicGridConfig, explicit: bool) -> String {
    format!(
        "TDDFT grid ({xc}, SCF and f_xc kernel): {}",
        ferric_tddft::certificate::response_grid_label(xc, g, explicit)
    )
}

/// `method.kind = "tda"` (`TddftMethod::Tda`) and `"tddft"` (Casida).
fn run_tddft_arm(
    run: PostScf<'_>,
    tddft_method: ferric_tddft::TddftMethod,
) -> Result<(), CliError> {
    use ferric_tddft::TddftConfig;

    let PostScf {
        cfg,
        sys,
        rhf_config,
        budget_bytes,
        result,
        cert: scf_cert,
        ..
    } = run;

    let auxbasis_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let dfbs_basis = basis::bundled(auxbasis_name)
        .map_err(|_| CliError::msg(format!("auxiliary basis '{auxbasis_name}' not found")))?;
    let dfbs = sys.prepare_aux(&dfbs_basis)?;

    // `[tddft] xc` is the functional the reference SCF was converged with
    // (`try_run()` routes it into `RhfConfig::xc`), and it selects BOTH the
    // exact-exchange fraction and the f_xc kernel inside `run_tddft`. The
    // kernel grid is the SCF's own main grid, so a `[dft] grid_prune` setting
    // reaches the response too. `[tddft] c_hf` overrides only the exact-
    // exchange fraction (refused by `run_tddft` without a functional).
    let config = TddftConfig {
        n_roots: cfg.tddft.n_roots,
        method: tddft_method,
        // `[memory] budget_gb` now reaches the dense (ia,jb) matrices; this
        // parameter used to be `_budget_bytes`, accepted and dropped.
        memory_budget_bytes: budget_bytes,
        xc: cfg.tddft.xc.clone(),
        grid: Some(ferric_scf::ks_gradient::KsGradGrids::from_config(rhf_config).main),
        c_hf_override: cfg.tddft.c_hf,
        solver: cfg.tddft.solver().map_err(CliError::msg)?,
        davidson: ferric_tddft::davidson::DavidsonSettings::default(),
        spin: cfg.tddft.spin().map_err(CliError::msg)?,
        // The CLI runs the reference's own response; the Hartree-only
        // (direct RPA) kernel is a Python-API option.
        kernel: ferric_tddft::ResponseKernel::Full,
        // `[pcm]`: the reference SCF ran with `rhf_config.pcm`; the response
        // takes the same ground-state model plus the response dielectric.
        pcm: rhf_config
            .pcm
            .clone()
            .map(|p| cfg.tddft_pcm(p))
            .transpose()
            .map_err(CliError::msg)?,
        // The atom-resolved character is a Python-side descriptor: the CLI
        // prints energies, oscillator strengths and `<S^2>`, and has no
        // output row for an (n_roots, n_atoms) table.
        atom_character: Vec::new(),
    };
    if let Some(p) = config.pcm.as_ref() {
        println!(
            "TDDFT IEF-PCM response: {}, ground state eps = {}, response eps = {}",
            p.solvation.name(),
            p.pcm.epsilon,
            p.response_epsilon()
        );
    }
    if let Some((xc, grid)) = config.xc.as_deref().zip(config.grid.as_ref()) {
        println!("{}", tddft_grid_line(xc, grid, cfg.dft.sets_any_grid_key()));
    }

    let r = ferric_tddft::run_tddft_on(&dfbs, result, &config)
        .map_err(|e| CliError::msg(format!("TDDFT failed: {e}")))?;
    let ha_to_ev = 27.211_386_245_988;
    println!(
        "{:?} — {} {} roots ({}, f_xc kernel: {}, solver: {}):",
        tddft_method,
        config.n_roots,
        r.spin
            .map_or("unrestricted (spin-conserving)", |s| s.name()),
        tddft_exchange_label(&r),
        if r.fxc_included {
            "included"
        } else {
            "none (HF reference)"
        },
        r.solver.name()
    );
    if r.reference == ferric_scf::Spin::Unrestricted {
        println!("  reference <S^2> = {:.6}", r.s2_reference);
    }
    // What the response declared, so a launcher sizing several jobs has the
    // number without parsing the plan's own stderr audit line. It is the
    // response's own tensors only; the real process peak is larger (see the
    // TDDFT page).
    println!(
        "  declared memory peak {:.3} GB of {:.3} GB budget ({})",
        r.memory.projected_peak_gb(),
        r.memory.budget_gb(),
        if r.memory.budget_explicit {
            "[memory] budget_gb"
        } else {
            "resolved default"
        }
    );
    println!(
        "  {:>5}  {:>12}  {:>10}  {:>10}  {:>8}  {:>10}",
        "Root", "Energy (Ha)", "eV", "f", "<S^2>", "residual"
    );
    for (i, (((&e, &f), &s2), &res)) in r
        .excitation_energies
        .iter()
        .zip(&r.oscillator_strengths)
        .zip(&r.s2)
        .zip(&r.residuals)
        .enumerate()
    {
        println!(
            "  {:>5}  {:>12.6}  {:>10.4}  {:>10.6}  {:>8.4}  {:>10.2e}",
            i + 1,
            e,
            e * ha_to_ev,
            f,
            s2,
            res
        );
    }
    print_and_note_certificate(&ferric_tddft::certificate::tddft_certificate(
        scf_cert,
        auxbasis_name,
        &config,
        &r,
        cfg.dft.sets_any_grid_key(),
    ));
    Ok(())
}

#[cfg(test)]
mod local_printout_tests {
    use super::{
        energy_outward, local_json, local_reference_lines, model_label, sci_outward, LocalPrint,
    };

    /// A printed bound must still be one: nearest rounding prints the upper
    /// bound 1.2344e-4 as 1.234e-4, below it.
    #[test]
    fn mask_certificate_bounds_print_rounded_outward() {
        assert_eq!(sci_outward(1.2344e-4, 3, true), "1.235e-4");
        assert_eq!(sci_outward(1.2346e-4, 3, false), "1.234e-4");
        assert_eq!(sci_outward(9.9991e-4, 3, true), "1.000e-3");
        assert_eq!(sci_outward(0.0, 3, false), "0.000e0");
        assert_eq!(energy_outward(-0.203_456_789_04, true), "-0.2034567890");
        assert_eq!(energy_outward(-0.203_456_789_04, false), "-0.2034567891");
        assert_eq!(energy_outward(-0.203_456_789_06, true), "-0.2034567890");
        for k in 1..2000 {
            let x = (f64::from(k) * 0.618_033_988_75).fract() * 10f64.powi(k % 13 - 11);
            for (x, up) in [(x, true), (x, false), (-x, true), (-x, false)] {
                for text in [sci_outward(x, 3, up), energy_outward(x, up)] {
                    let shown: f64 = text.parse().unwrap();
                    let ok = if up { shown >= x } else { shown <= x };
                    assert!(ok, "{x:e} printed {text} (up = {up})");
                }
            }
        }
    }

    /// With the opt-in reference OFF the printout must say so and must never
    /// show the library's NaN sentinel or a NaN difference.
    ///
    /// Fails if reverted to printing the raw reference unconditionally (NaN
    /// twice once the library default is off); a helper that formatted the
    /// raw NaN instead of branching on `None` fails the `!contains("NaN")`
    /// assert, and one that printed nothing fails the "not computed" assert.
    #[test]
    fn reference_off_prints_not_computed_and_no_nan() {
        let text = local_reference_lines(
            -0.2,
            None,
            "E_corr(canonical RI)",
            "threshold error",
            "note",
        )
        .join("\n");
        assert!(
            !text.contains("NaN"),
            "NaN leaked into the printout:\n{text}"
        );
        assert!(text.contains("not computed"), "{text}");
        assert!(
            text.contains("[local] reference = true"),
            "the printout must name the opt-in key:\n{text}"
        );
        assert!(!text.contains("threshold error"), "{text}");
    }

    /// With the reference ON the value and the difference are printed with
    /// the labels aligned on the `=` column.
    #[test]
    fn reference_on_prints_value_and_signed_difference() {
        let lines = local_reference_lines(
            -0.2,
            Some(-0.25),
            "E_corr(canonical RI)",
            "total error",
            "maps",
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0], "  E_corr(canonical RI)  = -0.2500000000 Ha");
        assert_eq!(lines[1], "  total error           = +5.000e-2 Ha (maps)");
    }

    /// The model line names the model: "(exact)" with no threshold, or the
    /// scheme, the threshold and the kept fraction. The run-log `local`
    /// component is `null` exactly for the exact method.
    #[test]
    fn model_line_and_log_state_the_model() {
        assert_eq!(model_label("dRPA", None), "dRPA (exact)");
        let l = LocalPrint {
            eps: 1e-4,
            maps: ferric_mp2::local_operators::LocalEps::new(1e-4).maps(),
            keep_fraction: 0.023,
            integral_direct: false,
        };
        assert_eq!(
            model_label("dRPA", Some(&l)),
            "dRPA (local: amplitude threshold, eps = 1.0e-4; kept 2.30% of amplitudes)"
        );
        let d = LocalPrint {
            integral_direct: true,
            ..l
        };
        assert!(model_label("MP2", Some(&d)).contains("integral-direct, eps = 1.0e-4"));
        let sharp = LocalPrint {
            maps: ferric_mp2::certificate::LocalMaps {
                switch_ratio: 1.0,
                ..d.maps
            },
            ..d
        };
        assert!(model_label("MP2", Some(&sharp)).contains("eps = 1.0e-4, switch_ratio = 1; "));
        assert!(local_json(None).is_null());
        let j = local_json(Some(&d));
        assert_eq!(j["scheme"], "amplitude-threshold");
        assert_eq!(j["eps"], 1e-4);
        assert_eq!(j["keep_fraction"], 0.023);
        assert_eq!(j["integral_direct"], true);
        assert_eq!(
            [&j["switch_ratio"], &j["fock_screen"], &j["lambda_boys"]],
            [2.0, 1.0, 10.0]
        );
    }
    /// Every `DirectStats` field set to a distinct value, for the JSON
    /// round-trip test.
    fn direct_stats_fixture() -> ferric_mp2::lmp2_direct::DirectStats {
        use ferric_mp2::lmp2_direct::DirectStats;
        DirectStats {
            strip_rows_mean: 10.5,
            strip_rows_max: 11,
            strip_cols_mean: 12.5,
            strip_cols_max: 13,
            strip_bytes_total: 14,
            n_strips_built: 97,
            strip_exchange_bytes: 98,
            strip_exchange_rounds: 99,
            t_strip_exchange_s: 96.5,
            n_eri3_shell_triples: 15,
            n_eri3_skipped: 16,
            n_metric_shell_pairs: 17,
            virt_cand_mean: 18.5,
            virt_cand_max: 19,
            t_maps_s: 20.5,
            t_eri3_s: 21.5,
            t_eri3_fill_thread_s: 22.5,
            t_eri3_eval_thread_s: f64::NAN,
            t_eri3_scatter_thread_s: 24.5,
            t_eri3_transform_thread_s: 25.5,
            t_eri3_setup_s: 40.5,
            n_eri3_slabs: 41,
            transform_flops: 42.5,
            transform_flops_own_support: 43.5,
            n_eri3_integrals: 44,
            n_eri3_null_blocks: 45,
            aux_major_task_bytes_max: 46,
            aux_major_concurrency: 47,
            aux_major_in_flight_peak: 48,
            aux_major_coeff_bytes: 49,
            n_batches: 26,
            batch_work_max_s: 27.5,
            batch_work_mean_s: 28.5,
            t_metric_s: 29.5,
            t_pairs_s: 30.5,
            n_pairs_here: 32,
            n_fit_solves: 34,
            fit_bytes: 36,
            fits_kept: true,
            t_loc_s: 31.5,
            memory: ferric_mp2::lmp2_direct::DirectMemoryEstimate {
                strips_bytes: 50,
                metric_bytes: 51,
                stage3_scratch_bytes: 52,
                pair_block_bytes: 53,
                least_strips_bytes: 50,
                pair_scratch_bytes: 0,
                pcg_vector_bytes: 54,
                pcg_vectors: 5,
                matvec_worker_bytes: 0,
                exact: true,
            },
            pair_scratch_bytes_max: 56,
            n_pair_waves: 58,
            pair_products_at_once: 77,
            n_strip_passes: 76,
            strips_on_disk: true,
            eri3_slab_bytes_max: 59,
            pair_fit_s: [60.5, 61.5, 62.5],
            pair_skip: ferric_mp2::lmp2_direct::PairSkip::Audit,
            n_pair_skip_bounded: 66,
            n_pairs_proved_empty: 67,
            n_pairs_empty: 69,
            t_pair_skip_s: 70.5,
            pair_skip_audit_n: 71,
            pair_skip_audit_max_ratio: 0.725,
            pair_skip_audit_gate_max_ratio: 0.735,
            pair_skip_audit_violations: 74,
        }
    }

    /// The run-log `timings` object carries every StageTimings field and,
    /// on the direct path, every DirectStats field, each with its own value
    /// (distinct per field, so a swapped key fails), and `direct: null` on
    /// the in-core path. A NaN timer is logged as `null`.
    #[test]
    fn lmp2_timings_json_carries_every_field() {
        use super::lmp2_timings_json;
        use ferric_mp2::lmp2_amplitude::StageTimings;
        let t = StageTimings {
            t_spaces_s: 1.5,
            t_loc_s: 5.5,
            t_assembly_s: 2.5,
            t_solve_s: 3.5,
            t_reference_s: 4.5,
        };
        let d = direct_stats_fixture();
        let stage: &[(&str, f64)] = &[
            ("t_spaces_s", 1.5),
            ("t_loc_s", 5.5),
            ("t_assembly_s", 2.5),
            ("t_solve_s", 3.5),
            ("t_reference_s", 4.5),
        ];
        let direct: &[(&str, f64)] = &[
            ("strip_rows_mean", 10.5),
            ("strip_rows_max", 11.0),
            ("strip_cols_mean", 12.5),
            ("strip_cols_max", 13.0),
            ("strip_bytes_total", 14.0),
            ("n_strips_built", 97.0),
            ("strip_exchange_bytes", 98.0),
            ("strip_exchange_rounds", 99.0),
            ("t_strip_exchange_s", 96.5),
            ("n_eri3_shell_triples", 15.0),
            ("n_eri3_skipped", 16.0),
            ("n_metric_shell_pairs", 17.0),
            ("virt_cand_mean", 18.5),
            ("virt_cand_max", 19.0),
            ("t_maps_s", 20.5),
            ("t_eri3_s", 21.5),
            ("t_eri3_fill_thread_s", 22.5),
            ("t_eri3_scatter_thread_s", 24.5),
            ("t_eri3_transform_thread_s", 25.5),
            ("t_eri3_setup_s", 40.5),
            ("n_eri3_slabs", 41.0),
            ("transform_flops", 42.5),
            ("transform_flops_own_support", 43.5),
            ("n_eri3_integrals", 44.0),
            ("n_eri3_null_blocks", 45.0),
            ("aux_major_task_bytes_max", 46.0),
            ("aux_major_concurrency", 47.0),
            ("aux_major_in_flight_peak", 48.0),
            ("aux_major_coeff_bytes", 49.0),
            ("n_batches", 26.0),
            ("batch_work_max_s", 27.5),
            ("batch_work_mean_s", 28.5),
            ("t_metric_s", 29.5),
            ("t_pairs_s", 30.5),
            ("n_pairs_here", 32.0),
            ("n_fit_solves", 34.0),
            ("fit_bytes", 36.0),
            ("t_loc_s", 31.5),
            ("pair_scratch_bytes_max", 56.0),
            ("n_pair_waves", 58.0),
            ("pair_products_at_once", 77.0),
            ("n_strip_passes", 76.0),
            ("eri3_slab_bytes_max", 59.0),
            ("n_pair_skip_bounded", 66.0),
            ("n_pairs_proved_empty", 67.0),
            ("n_pairs_empty", 69.0),
            ("t_pair_skip_s", 70.5),
            ("pair_skip_audit_n", 71.0),
            ("pair_skip_audit_max_ratio", 0.725),
            ("pair_skip_audit_gate_max_ratio", 0.735),
            ("pair_skip_audit_violations", 74.0),
            ("memory_strips_bytes", 50.0),
            ("memory_metric_bytes", 51.0),
            ("memory_stage3_scratch_bytes", 52.0),
            ("memory_pair_block_bytes", 53.0),
            ("memory_pcg_vector_bytes", 54.0),
            // max(50 + 51 + 53, 53 + 5·54)
            ("memory_resident_peak_bytes", 323.0),
        ];
        // round trip through text, as a log reader sees it
        let j: serde_json::Value =
            serde_json::from_str(&lmp2_timings_json(&t, Some(&d)).to_string()).unwrap();
        let obj = j.as_object().unwrap();
        assert_eq!(obj.len(), stage.len() + 1, "{j}");
        for (k, v) in stage {
            assert_eq!(j[*k].as_f64(), Some(*v), "{k}: {j}");
        }
        let dj = j["direct"].as_object().unwrap();
        assert_eq!(dj.len(), direct.len() + 6, "{j}");
        assert_eq!(dj["memory_exact"], true, "{j}");
        assert_eq!(dj["strips_on_disk"], true, "{j}");
        assert_eq!(dj["fits_kept"], true, "{j}");
        assert_eq!(dj["pair_skip"], "audit", "{j}");
        assert_eq!(
            dj["pair_fit_s"],
            serde_json::json!([60.5, 61.5, 62.5]),
            "{j}"
        );
        for (k, v) in direct {
            assert_eq!(j["direct"][*k].as_f64(), Some(*v), "{k}: {j}");
        }
        assert!(
            dj.contains_key("t_eri3_eval_thread_s") && dj["t_eri3_eval_thread_s"].is_null(),
            "{j}"
        );
        let incore = lmp2_timings_json(&t, None);
        assert!(incore["direct"].is_null(), "{incore}");
        assert_eq!(incore["t_solve_s"], 3.5);
    }

    /// Every certificate field survives the run-log JSON round trip
    /// (serialize to text, parse back) with its exact value, the maps nest
    /// with `null` for an unset knob, and the build stamp is attached.
    #[test]
    fn certificate_fields_round_trip() {
        use super::lmp2_local_json;
        use ferric_mp2::lmp2_certificate::{
            CertValue, DirectMaps, Lmp2Certificate, PairFitCounters,
        };
        let cert = Lmp2Certificate {
            scheme: "amplitude-threshold",
            eps: 1e-4,
            switch_ratio: 2.5,
            keep_fraction: 0.1234567890123,
            pair_fraction: 0.75,
            n_pairs_gated: 7,
            gate_cal: Some(0.7),
            fock_screen: Some(1.0),
            integral_direct: true,
            maps: Some(DirectMaps {
                aux_radius: 10.0,
                virt_radius: Some(12.0),
                ao_tail: 1e-3,
                schwarz_skip: 1e-5,
                batch_merge: 4,
                eri3_pass: "batches",
                virt_schwarz_kappa: None,
                exact_gate: true,
            }),
            pair_fit: Some(PairFitCounters {
                n_fit_solves: 93,
                fits: (1234, false),
                strips: (2, true),
            }),
            precision: "f64",
            cg_rtol: 1e-6,
            cg_rtol_source: "strict",
            cg_tightened: false,
            cg_energy_error_target: Some(1e-10),
            cg_energy_target_met: Some(true),
            cg_relres: 3.3e-7,
            cg_true_relres: 3.3e-7,
            cg_energy_error_bound: 2.5e-13,
            cg_converged: true,
            frozen_core: 4,
            operator: "coulomb".into(),
            solve_plan_bytes: 123_456_789,
            solve_resident_bytes: 987_654_321,
            matvec_path: "halved",
            validation_grade: "finite eps: measured error map, not validated".into(),
            eps_trust: "measured ...".into(),
            warnings: vec!["w1".into(), "w2".into()],
            solver_warnings: vec!["s1".into()],
            mask_certificate: None,
            mask_certificate_not_computed: Some("not computed: needs X, Y free".into()),
        };
        let local = LocalPrint {
            eps: 1e-4,
            maps: ferric_mp2::certificate::LocalMaps {
                switch_ratio: cert.switch_ratio,
                fock_screen: cert.fock_screen,
                lambda_boys: 10.0,
            },
            keep_fraction: cert.keep_fraction,
            integral_direct: true,
        };
        assert_eq!(
            super::mask_certificate_report(&cert),
            ["  mask certificate      = not computed: needs X, Y free"]
        );
        let text = serde_json::to_string(&lmp2_local_json(&local, &cert)).unwrap();
        let back: serde_json::Value = serde_json::from_str(&text).unwrap();
        fn same(j: &serde_json::Value, v: &CertValue) -> bool {
            match v {
                CertValue::Null => j.is_null(),
                CertValue::Bool(b) => j.as_bool() == Some(*b),
                CertValue::Usize(n) => j.as_u64() == Some(*n as u64),
                CertValue::F64(x) => j.as_f64().map(f64::to_bits) == Some(x.to_bits()),
                CertValue::Str(s) => j.as_str() == Some(s.as_str()),
                CertValue::StrList(l) => {
                    j.as_array()
                        .map(|a| a.iter().map(|x| x.as_str()).collect::<Vec<_>>())
                        == Some(l.iter().map(|s| Some(s.as_str())).collect())
                }
                CertValue::Map(m) => m.iter().all(|(k, x)| same(&j[*k], x)),
            }
        }
        let fields = cert.fields();
        assert_eq!(fields.len(), 32);
        for (k, v) in &fields {
            assert!(same(&back[*k], v), "field {k}: {} vs {v:?}", back[*k]);
        }
        assert!(back["maps"]["virt_schwarz_kappa"].is_null());
        assert_eq!(back["maps"]["exact_gate"], true);
        assert_eq!(back["fock_screen"], 1.0);
        assert_eq!(back["maps"]["batch_merge"], 4);
        assert_eq!(back["maps"]["eri3_pass"], "batches");
        assert_eq!(back["pair_fit"]["n_fit_solves"], 93);
        assert_eq!(back["pair_fit"]["fit_bytes"], 1234);
        assert_eq!(back["pair_fit"]["fits_kept"], false);
        assert_eq!(back["pair_fit"]["n_strip_passes"], 2);
        assert_eq!(back["pair_fit"]["strips_on_disk"], true);
        assert_eq!(back["build_commit"], ferric_build_info::COMMIT);
        assert_eq!(
            back["build_dirty"],
            serde_json::json!(ferric_build_info::DIRTY)
        );
    }
}

#[cfg(test)]
mod scf_functional_tests {
    use super::scf_functional;
    use ferric_scf::df_j::ri_j_site_for_functional;
    use ferric_scf::rhf::RhfConfig;

    /// The run-start RI-J site of `method` with `[dft] functional = xc`.
    fn overlap_site(method: &str, xc: Option<&str>) -> bool {
        let mut cfg = RhfConfig::default();
        cfg.xc = xc.map(str::to_string);
        ri_j_site_for_functional(300, scf_functional(method, &cfg)).jxc_overlap
    }

    #[test]
    fn a_double_hybrid_site_follows_its_own_reference_functional() {
        // wB97X-L-V is range-separated: an overlap site, whatever the config says.
        assert!(overlap_site("wb97x-l-v", None));
        assert!(overlap_site("wb97x-l-v", Some("B3LYP")));
        // B2PLYP and DSD-PBEP86 are global hybrids: never overlap sites.
        for kind in ["b2plyp", "dsd-pbep86"] {
            assert!(!overlap_site(kind, Some("PBE")), "{kind}");
        }
        // Every other kind follows the config.
        assert!(overlap_site("ksdft", Some("PBE")));
        assert!(!overlap_site("ksdft", Some("B3LYP")));
    }
}

#[cfg(test)]
mod rs_mp2_rpa_notice_tests {
    use super::rs_mp2_rpa_notices as notices;

    #[test]
    fn erf_prints_the_omega_notice_and_terf_adds_its_own() {
        let erf = notices(false);
        assert_eq!(erf.len(), 1);
        assert!(erf[0].contains("choice of omega is not"));
        let terf = notices(true);
        assert_eq!(terf.len(), 2);
        assert!(terf[1].contains("attenuator = \"terf\""));
    }
}

#[cfg(test)]
mod pre_scf_refusal_tests {
    //! `preflight_rpax` and `preflight_linlccd` count the orbitals of a closed
    //! shell as the run does, so they refuse what the run would refuse after
    //! its SCF. The input checks catch these molecules earlier; the preflights
    //! are called here directly.
    use super::*;

    type Preflight = fn(&Config, &PreparedSystem, Option<usize>) -> Result<(), CliError>;

    /// Each preflight and integral route, with its `[method]` and `[mp2]` keys.
    fn cases() -> [(&'static str, &'static str, Preflight); 3] {
        [
            ("rpax", "", preflight_rpax),
            ("linlccd", "", preflight_linlccd),
            (
                "linlccd",
                "linlccd_integrals = \"exact\"\n",
                preflight_linlccd,
            ),
        ]
    }

    /// Water (5 doubly occupied orbitals), or its singlet-labelled cation with
    /// 9 electrons, which no parser lets through.
    fn water(charge: i32) -> PreparedSystem {
        let xyz = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
        let mut mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        mol.charge = charge;
        PreparedSystem::new(mol, &basis::bundled("sto-3g").unwrap()).unwrap()
    }

    fn run(kind: &str, keys: &str, frozen: usize, check: Preflight, charge: i32) -> Option<String> {
        let text = format!(
            "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\n[mp2]\nfrozen_core = {frozen}\n{keys}"
        );
        let cfg: Config = toml::from_str(&text).unwrap();
        let checked = check(&cfg, &water(charge), Some(8 << 30));
        checked.err().map(|e| e.to_string())
    }

    /// FAILS if a preflight halves the electron count, as both did: 9
    /// electrons then pass as 4 pairs.
    #[test]
    fn an_odd_electron_count_is_refused() {
        for (kind, keys, check) in cases() {
            assert_eq!(run(kind, keys, 0, check, 0), None, "{kind} {keys}: neutral");
            let e = run(kind, keys, 0, check, 1).expect("9 electrons are no closed shell");
            assert!(
                e.contains("even") && e.contains("has 9"),
                "{kind} {keys}: {e}"
            );
        }
    }

    /// FAILS if a preflight subtracts the frozen core with saturation, as both
    /// did: no correlated orbitals then need no memory and pass.
    #[test]
    fn a_frozen_core_of_every_occupied_orbital_is_refused() {
        for (kind, keys, check) in cases() {
            assert_eq!(run(kind, keys, 4, check, 0), None, "{kind} {keys}: 4 of 5");
            for frozen in [5, 6] {
                let e = run(kind, keys, frozen, check, 0).expect("nothing to correlate");
                assert!(e.contains("frozen_core"), "{kind} {keys}: {e}");
            }
        }
    }
}

#[cfg(test)]
mod parameter_fit_notice_tests {
    use super::{parameter_fit_notices, Config, Molecule};

    fn notices(kind: &str, basis: &str, mp2: &str) -> Vec<String> {
        let cfg: Config = toml::from_str(&format!(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"{basis}\"\n\
             [method]\nkind = \"{kind}\"\n[mp2]\n{mp2}\n"
        ))
        .unwrap();
        let water = "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";
        parameter_fit_notices(&cfg, &Molecule::parse_xyz(water, 0, 1).unwrap())
    }

    #[test]
    fn the_fitted_setting_is_silent() {
        for (kind, basis, mp2) in [
            ("mp2-v", "aug-cc-pvtz", "frozen_core = 1"),
            ("scs-mp2-2terfc", "aug-cc-pvtz", "frozen_core = 1"),
            ("att-rimp2", "aug-cc-pvdz", ""),
            (
                "att-rimp2",
                "cc-pvdz",
                "frozen_core = 1\natt_operator = \"terfc\"",
            ),
            ("rimp2", "cc-pvdz", ""),
        ] {
            assert!(notices(kind, basis, mp2).is_empty(), "{kind} {basis}");
        }
    }

    #[test]
    fn another_basis_or_core_warns() {
        assert_eq!(notices("att-rimp2", "cc-pvdz", "").len(), 1);
        assert_eq!(
            notices("att-rimp2", "cc-pvdz", "att_operator = \"terfc\"").len(),
            1
        );
        assert_eq!(
            notices("scs-mp2-2terfc", "aug-cc-pvtz", "frozen_core = 0").len(),
            1
        );
        let n = notices(
            "mp2-v",
            "cc-pvdz",
            "frozen_core = 1\nmp2v_attenuator = \"erfc\"",
        );
        assert_eq!(n.len(), 2);
        assert!(n[0].contains("cc-pvdz") && n[1].contains("erfc"));
    }

    #[test]
    fn named_parameters_are_the_callers_own() {
        assert!(notices("att-rimp2", "cc-pvdz", "omega = 0.3").is_empty());
        let all = "r0_bonded = 0.8\nr0_nonbonded = 1.1\nc_os = 1.0\nc_ss = 1.0";
        assert!(notices("scs-mp2-2terfc", "cc-pvdz", all).is_empty());
    }
}

#[cfg(test)]
mod energy_conv_advisory_tests {
    use super::{energy_conv_advisory, load_config, Config, Molecule, RhfConfig};

    /// The advisory reads `FERRIC_SCF_INCREMENTAL` (the closed-shell incremental
    /// Fock switch); pin it for the duration of a test.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const ALKANE20: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/alkane_20.xyz"
    );

    fn load(kind: &str, scf: &str) -> Config {
        let dir = std::env::temp_dir().join(format!(
            "ferric_advisory_{}_{}",
            std::process::id(),
            kind.replace('-', "_")
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{}.toml", scf.len()));
        let toml = format!(
            "[molecule]\nxyz = \"{ALKANE20}\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\n[scf]\n{scf}\n"
        );
        std::fs::write(&path, toml).unwrap();
        load_config(path.to_str().unwrap()).expect("config parses")
    }

    /// With `FERRIC_SCF_INCREMENTAL` unset (the default gate).
    fn advise(kind: &str, scf: &str, rhf: RhfConfig) -> Option<String> {
        advise_with(kind, scf, rhf, None)
    }

    /// With the incremental Fock forced on: by default a tight `energy_conv`
    /// (below `1e4 * integral_thresh`, issue #415) turns it off, which removes
    /// the screening noise the advisory is about.
    fn advise_incremental(kind: &str, scf: &str, rhf: RhfConfig) -> Option<String> {
        advise_with(kind, scf, rhf, Some("1"))
    }

    fn advise_with(
        kind: &str,
        scf: &str,
        rhf: RhfConfig,
        incremental: Option<&str>,
    ) -> Option<String> {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        match incremental {
            // SAFETY: one test per process under nextest, which is how CI runs them.
            Some(v) => unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", v) },
            // SAFETY: one test per process under nextest, which is how CI runs them.
            None => unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") },
        }
        let cfg = load(kind, scf);
        let mol = Molecule::load_xyz(ALKANE20).unwrap();
        let out = energy_conv_advisory(&cfg, kind, &mol, 142, &rhf);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
        out
    }

    fn rhf(ec: f64, thresh: f64) -> RhfConfig {
        let mut c = RhfConfig::default().with_energy_conv(ec);
        c.integral_thresh = thresh;
        c
    }

    /// Reporter class: a written 1e-10 on alkane C20/STO-3G (142 functions, exact J/K).
    #[test]
    fn a_written_tight_energy_conv_warns() {
        let t = advise_incremental("rhf", "energy_conv = 1e-10", rhf(1e-10, 1e-12)).expect("fires");
        assert!(t.contains("energy_conv 1.0e-10"), "{t}");
        assert!(t.contains("142 basis functions"), "{t}");
        // With the default gate 1e-10 turns the incremental Fock off, leaving only
        // the rounding floor (~1e-12 Ha): reachable, so no advice.
        assert!(advise("rhf", "energy_conv = 1e-10", rhf(1e-10, 1e-12)).is_none());
    }

    /// The same effective tolerance, NOT written: no advice (the CLI default is
    /// not the user's choice), even with a loosened integral_thresh that puts the
    /// 1e-3 default below the floor.
    #[test]
    fn the_default_energy_conv_never_warns_even_with_a_loosened_integral_thresh() {
        let loose = rhf(1e-3, 1e-3); // floor ~ 0.022 * 1e-3 * 142^2 ~ 0.4, far above 1e-3
        assert!(advise_incremental("rhf", "integral_thresh = 1e-3", loose.clone()).is_none());
        // ... and the same configuration with energy_conv WRITTEN does warn,
        // so the gate (not the model) is what stayed quiet above.
        assert!(
            advise_incremental("rhf", "integral_thresh = 1e-3\nenergy_conv = 1e-3", loose)
                .is_some()
        );
    }

    #[test]
    fn written_ordinary_values_do_not_warn() {
        for ec in ["1e-6", "1e-8"] {
            let v: f64 = ec.parse().unwrap();
            assert!(advise("rhf", &format!("energy_conv = {ec}"), rhf(v, 1e-12)).is_none());
        }
    }

    /// The double-hybrid arms force a functional plus RI-JK; `rhf_config` is built
    /// before the arm and describes plain HF, so the advisory must stay silent.
    #[test]
    fn double_hybrid_kinds_are_skipped() {
        for kind in ["wb97x-l-v", "b2plyp", "dsd-pbep86"] {
            assert!(
                advise(kind, "energy_conv = 1e-10", rhf(1e-10, 1e-12)).is_none(),
                "{kind}"
            );
        }
    }
}

#[cfg(test)]
mod scf_config_lowering_tests {
    //! [`try_scf_config`] must reproduce, field by field, the `RhfConfig`
    //! literal `run` built before the `[scf]` section went through
    //! `ferric_scf::options`. [`old_literal`] is that literal (with the
    //! helpers it called), one field assignment per field on
    //! `RhfConfig::default()` since `RhfConfig` became `#[non_exhaustive]`
    //! (same values; a new field no longer fails to compile here), except
    //! that the one global it read, the installed `[gpu]` settings, is the
    //! `router_allowed` argument both sides receive. Configs are compared
    //! through their `Debug` text, except `guess_basis`, whose `BasisSet` keeps
    //! shells in a `HashMap` (its `Debug` order differs between equal values)
    //! and is compared with `PartialEq`.
    use super::*;
    use crate::config::Config;
    use crate::error::CliError;

    // ── the oracle: the pre-refactor literal and the helpers it called ──

    fn guess_basis_or_panic(cfg: &Config) -> Option<ferric_scf::basis2::GuessBasis> {
        cfg.scf
            .guess_basis_config()
            .unwrap_or_else(|e| panic!("error: {e}"))
    }

    fn resolve_pcm(cfg: &Config) -> Option<ferric_pcm::PcmConfig> {
        match cfg.pcm.as_ref()?.to_pcm_config() {
            Ok(p) => Some(p),
            Err(e) => {
                panic!("error: {e}");
            }
        }
    }

    fn resolve_polarizable(
        cfg: &Config,
        sys: Option<&ferric_scf::qmmm::QmmmSystem>,
    ) -> Option<ferric_scf::polarizable::PolarizableSites> {
        let (q, sys) = cfg.qmmm.as_ref().zip(sys)?;
        q.polarizable_embedding(sys)
            .unwrap_or_else(|e| panic!("error: {e}"))
    }

    fn scf_eri_mode(eri: Option<&str>) -> ferric_scf::incore_jk::EriMode {
        match eri.map(ferric_scf::incore_jk::EriMode::parse_config_str) {
            None => ferric_scf::incore_jk::EriMode::Auto,
            Some(Ok(m)) => m,
            Some(Err(e)) => {
                panic!("error: [scf] eri: {e}");
            }
        }
    }

    /// The inputs `run` computes before the literal, computed the same way.
    struct Pre {
        xc: Option<String>,
        grid_prune: Option<ferric_dft::prune::PruneScheme>,
        screening_kind: ferric_scf::screening::ScreeningKind,
        budget_bytes: Option<usize>,
    }

    /// `None` when `run` would have exited before reaching the literal (a
    /// bad `[scf] screening` or `[dft] grid_prune`); such a case has nothing
    /// to compare.
    fn pre(cfg: &Config) -> Option<Pre> {
        let screening_kind = cfg
            .scf
            .screening
            .as_deref()
            .map_or(Ok(ferric_scf::screening::ScreeningKind::default()), |s| {
                ferric_scf::screening::ScreeningKind::parse_config_str(s)
            })
            .ok()?;
        Some(Pre {
            xc: cfg.scf_functional(),
            grid_prune: resolve_grid_prune(cfg).ok()?,
            screening_kind,
            budget_bytes: cfg.memory.budget_bytes(),
        })
    }

    fn old_literal(
        cfg: &Config,
        task: &str,
        router_allowed: bool,
        qmmm_system: Option<&ferric_scf::qmmm::QmmmSystem>,
    ) -> RhfConfig {
        let Pre {
            xc,
            grid_prune,
            screening_kind,
            budget_bytes,
        } = pre(cfg).unwrap();
        // `run` held `Option<QmmmSystem>` and the literal borrowed it
        // (`match &qmmm_system`, `qmmm_system.as_ref()`); here the caller
        // hands in that borrow.
        let qmmm_system = qmmm_system.cloned();
        let mut c = RhfConfig::default();
        c.guess_basis = guess_basis_or_panic(cfg);
        c.xc_omega = None;
        c.max_iter = cfg.scf.max_iter;
        c.energy_conv = cfg.scf.energy_conv;
        // The one intended difference: a correlated gradient's reference
        // converges to 1e-9, and a correlated energy's to 1e-8, unless
        // `[scf] density_conv` says otherwise.
        let gradient = matches!(task, "optimize" | "frequencies") && cfg.method.kind == "rimp2";
        match cfg.scf.density_conv {
            v if gradient && v == 1e-6 => c.density_conv = 1e-9,
            v if v == 1e-6 && !methods::entry(&cfg.method.kind).is_scf() => {
                c.set_correlated_density_conv();
            }
            v => c.density_conv = v,
        }
        c.diis_size = cfg.scf.diis_size;
        c.diis_flavor = cfg
            .scf
            .diis_flavor()
            .unwrap_or_else(|e| panic!("error: {e}"));
        c.diis_switch_thresh = cfg.scf.diis_switch_thresh.unwrap_or(1e-1);
        c.smearing_sigma = cfg.scf.smearing_sigma;
        c.integral_thresh = cfg.scf.integral_thresh;
        c.integral_thresh_named = cfg.written_integral_thresh().is_some();
        // Verbatim then; the solver refused an unknown spelling, which
        // `old_first_error` reports where the lowering now does.
        c.k_builder = ferric_scf::options::KBuilderKind::parse_opt(cfg.scf.k_builder.as_deref())
            .ok()
            .flatten();
        c.cosx = cfg
            .scf
            .cosx_config(router_allowed)
            .unwrap_or_else(|e| panic!("error: {e}"));
        // Omitted fits: unset (exact) for Hartree-Fock and every energy,
        // def2-universal-jkfit for a Kohn-Sham geometry task (K only
        // without a named builder).
        let default_fit = |k: bool| match (&xc, ri_j_task_for(task)) {
            (None, _) | (_, ferric_scf::df_j::RiJTask::Energy) => None,
            _ if k && cfg.scf.k_builder.is_some() => None,
            _ => Some(ferric_scf::options::AuxBasis::default_jk()),
        };
        let k_unset = cfg.scf.rsh_lr_exchange.is_some()
            || cfg.scf.rsh_lr_anchor.is_some()
            || cfg.scf.rsh_sr_ace.is_some();
        c.df_j_aux = cfg.scf.df_j_aux_resolved().unwrap().or(default_fit(false));
        c.ri_j_precision = cfg
            .scf
            .ri_j_precision_resolved()
            .unwrap_or_else(|e| panic!("error: {e}"));
        c.ri_j_task = ri_j_task_for(task);
        c.ri_k_precision = cfg
            .scf
            .ri_k_precision_resolved()
            .unwrap_or_else(|e| panic!("error: {e}"));
        c.df_k_aux = cfg
            .scf
            .df_k_aux_resolved()
            .unwrap()
            .or(default_fit(true).filter(|_| !k_unset));
        c.xc = xc;
        c.dft_grid = cfg
            .main_dft_grid(grid_prune)
            .unwrap_or_else(|e| panic!("error: {e}"));
        c.nlc_grid = None;
        c.level_shift = cfg.scf.level_shift.unwrap_or(0.0);
        c.meta_gga_auto_level_shift = cfg.scf.level_shift.is_none();
        c.newton_trigger = if cfg.scf.soscf { 1e-3 } else { 0.0 };
        c.ah_trigger = 0.0;
        c.mom_after_iter = cfg.scf.mom_after_iter;
        c.mom_reference = cfg
            .scf
            .mom_reference_resolved()
            .unwrap_or_else(|e| panic!("error: {e}"));
        c.rohf_occupation_guard = true;
        c.constraints = Vec::new();
        c.cdft_lambda_tol = 1e-5;
        c.cdft_max_outer = 30;
        c.cdft_lambda_init = None;
        c.aurora = ferric_scf::aurora::AuroraConfig {
            enabled: cfg.scf.aurora,
            ..Default::default()
        };
        c.trah = Default::default();
        c.trah_trigger = cfg.scf.trah_trigger;
        c.cdft_stability_descent = true;
        c.scf_stability_descent = cfg.scf.stability_descent;
        c.fractional_occ = false;
        c.three_index_budget_bytes = budget_bytes.unwrap_or(0);
        c.init_guess_density = None;
        c.use_sad_guess = cfg
            .scf
            .use_density_guess()
            .unwrap_or_else(|e| panic!("error: {e}"));
        c.stall_window = None;
        c.divergence_tol = None;
        c.external_potential = match &qmmm_system {
            Some(sys) => sys.to_external_potential(),
            None => cfg.external_potential.to_external_potential(),
        };
        c.cosmo = cfg.cosmo.clone();
        c.pcm = resolve_pcm(cfg);
        c.polarizable = resolve_polarizable(cfg, qmmm_system.as_ref());
        c.verbose = cfg.scf.verbose;
        c.check_stability = cfg.scf.check_stability || cfg.scf.stability_descent;
        c.stability_limits = ferric_scf::stability::StabilityLimits {
            max_iter: cfg.scf.stability_max_iter.unwrap_or(100),
            max_subspace: cfg.scf.stability_max_subspace.unwrap_or(40),
        };
        c.screening = screening_kind;
        c.irrep_nelec = cfg.scf.irrep_nelec.as_ref().map(|m| {
            m.iter()
                .map(|(label, n)| (label.clone(), *n))
                .collect::<Vec<_>>()
        });
        c.symmetry = cfg.scf.symmetry;
        c.raw_handoff = None;
        c.eri = scf_eri_mode(cfg.scf.eri.as_deref());
        c.eri_route = Default::default();
        c.relativistic = cfg
            .scf
            .relativistic_resolved()
            .unwrap_or_else(|e| panic!("error: {e}"));
        c
    }

    /// The error `run` exited with while evaluating [`old_literal`], or
    /// `None` if the literal was built: the literal's fallible resolvers, in
    /// its field order, each mapped to the text its `or_exit` / bespoke exit
    /// printed after `error: `.
    fn old_first_error(
        cfg: &Config,
        router_allowed: bool,
        qmmm_system: Option<&ferric_scf::qmmm::QmmmSystem>,
    ) -> Option<String> {
        fn text<T, E: std::fmt::Display>(r: Result<T, E>) -> Result<(), String> {
            r.map(|_| ()).map_err(|e| e.to_string())
        }
        let grid_prune = pre(cfg)?.grid_prune;
        let first = || -> Result<(), String> {
            text(cfg.scf.guess_basis_config())?; // guess_basis
            text(cfg.scf.diis_flavor())?; // diis_flavor
            text(cfg.scf.cosx_config(router_allowed))?; // cosx
            text(cfg.scf.ri_j_precision_resolved())?; // ri_j_precision
            text(cfg.scf.ri_k_precision_resolved())?; // ri_k_precision
            text(cfg.main_dft_grid(grid_prune))?; // dft_grid
            text(cfg.scf.mom_reference_resolved())?; // mom_reference
            text(cfg.scf.use_density_guess())?; // use_sad_guess
            if let Some(pcm) = cfg.pcm.as_ref() {
                text(pcm.to_pcm_config())?; // pcm
            }
            if let Some((q, sys)) = cfg.qmmm.as_ref().zip(qmmm_system) {
                text(q.polarizable_embedding(sys))?; // polarizable
            }
            if let Some(eri) = cfg.scf.eri.as_deref() {
                // eri: `scf_eri_mode`'s own message
                ferric_scf::incore_jk::EriMode::parse_config_str(eri)
                    .map_err(|e| format!("[scf] eri: {e}"))?;
            }
            // relativistic
            text(cfg.scf.relativistic_resolved())?;
            // k_builder: copied verbatim by the literal and refused by the
            // solver after everything else; now refused by the lowering as
            // its last fallible step, naming the file.
            let kb = cfg
                .scf
                .k_builder_kind()
                .map_err(|e| format!("{INPUT}: {e}"))?;
            // A builder next to a named K fit: one of the two is not run.
            let fit = cfg.scf.df_k_aux_resolved()?;
            ferric_scf::scf_jk::defaults::refuse_builder_beside_k_fit(kb, fit.as_ref())
                .map_err(|e| format!("{INPUT}: [scf] {e}"))
        };
        first().err()
    }

    // ── the new path, fed exactly what `try_run` now passes ──

    /// The input file name the tests' lowering is given.
    const INPUT: &str = "in.toml";

    fn new_lowering(
        cfg: &Config,
        task: &str,
        router_allowed: bool,
        qmmm_system: Option<&ferric_scf::qmmm::QmmmSystem>,
    ) -> Option<Result<RhfConfig, CliError>> {
        let Pre {
            grid_prune,
            screening_kind,
            budget_bytes,
            ..
        } = pre(cfg)?;
        Some(try_scf_config(
            cfg,
            ScfConfigInputs {
                input_path: INPUT,
                task,
                cosx_router_allowed: router_allowed,
                grid_prune,
                budget_bytes,
                screening: screening_kind,
                qmmm_system,
            },
        ))
    }

    fn same(a: &RhfConfig, b: &RhfConfig, msg: &str) {
        assert_eq!(a.guess_basis, b.guess_basis, "{msg}: guess_basis");
        let (mut a, mut b) = (a.clone(), b.clone());
        a.guess_basis = None;
        b.guess_basis = None;
        assert_eq!(format!("{a:#?}"), format!("{b:#?}"), "{msg}");
    }

    /// `gc_rotation_route_warning`: an explicit `gc_rotation` warns only
    /// when the SCF's route has no four-centre direct J or K build: RI-JK
    /// (closed and open shell), RIJCOSX, and a pure functional on RI-J; not
    /// four-centre HF, RI-J next to four-centre K, a hybrid's auto RI-JK
    /// opted out with `""`, or an unset key.
    #[test]
    fn gc_rotation_warns_only_without_a_four_centre_build() {
        use ferric_scf::options::KBuilderKind;
        let hf = RhfConfig::default();
        let rijk = RhfConfig::default()
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
        let rij_direct_k = RhfConfig::default()
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
        let rijcosx = RhfConfig::default()
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
            .with_k_builder(KBuilderKind::Cosx);
        // The cosx-a backend runs the parent shells: gc_rotation is inert there.
        let rijcosx_a = rijcosx.clone().with_cosx(ferric_scf::cosx_k::CosxConfig {
            backend: ferric_scf::cosx_k::CosxBackend::CosxA,
            ..Default::default()
        });
        let pbe_exact = RhfConfig::default().with_xc("PBE");
        let pbe = pbe_exact.clone().with_ks_fits();
        let pbe0 = RhfConfig::default().with_xc("PBE0").with_ks_fits();
        let wb97x = RhfConfig::default()
            .with_xc("HYB_GGA_XC_WB97X")
            .with_ks_fits();
        let pbe0_exact = RhfConfig::default()
            .with_xc("PBE0")
            .with_df_j_aux(ferric_scf::options::AuxBasis::Off)
            .with_df_k_aux(ferric_scf::options::AuxBasis::Off);
        let rimp2 = ("rimp2", "optimize");
        let ksdft = ("ksdft", "energy");
        for (name, c, run, warns) in [
            ("hf", &hf, ("rhf", "energy"), false),
            ("rijk", &rijk, rimp2, true),
            ("ri-j + direct K", &rij_direct_k, ("rhf", "energy"), false),
            ("rijcosx", &rijcosx, ("rhf", "energy"), true),
            ("rijcosx cosx-a", &rijcosx_a, ("rhf", "energy"), true),
            ("pbe (RI-J, no K)", &pbe, ksdft, true),
            ("pbe (four-centre J)", &pbe_exact, ksdft, false),
            ("pbe0 (RI-JK)", &pbe0, ksdft, true),
            ("pbe0 opted out", &pbe0_exact, ksdft, false),
            // GW's exact-exchange diagonal is four-centre under gc_rotation.
            ("gw@pbe0", &pbe0, ("gw", "energy"), false),
            ("gw@wb97x", &wb97x, ("gw", "energy"), false),
            ("gw@pbe (no exact exchange)", &pbe, ("gw", "energy"), true),
        ] {
            // The md3c1e COSX kernel follows gc_rotation (not gc_kernel).
            let rot_reaches_cosx = name == "rijcosx";
            let w = gc_rotation_route_warning(&["gc_rotation"], c, run);
            assert_eq!(w.is_some(), warns && !rot_reaches_cosx, "{name}: {w:?}");
            if let Some(w) = w {
                assert!(w.contains("[scf] gc_rotation does not"), "{w}");
            }
            // `gc_kernel` alone, and both, warn the same way.
            let w = gc_rotation_route_warning(&["gc_kernel"], c, run);
            assert_eq!(w.is_some(), warns, "{name} gc_kernel: {w:?}");
            if let Some(w) = w {
                assert!(w.contains("[scf] gc_kernel does not"), "{w}");
            }
            let w = gc_rotation_route_warning(&["gc_rotation", "gc_kernel"], c, run);
            if let Some(w) = w {
                let want = if rot_reaches_cosx {
                    "[scf] gc_kernel does not"
                } else {
                    "[scf] gc_rotation and [scf] gc_kernel do not"
                };
                assert!(w.contains(want), "{w}");
            }
            assert_eq!(gc_rotation_route_warning(&[], c, run), None, "{name}");
        }
        // The advice is the opt-out the kind accepts: `jk = "exact"` where
        // `[scf] jk` is read, the df_*_aux opt-out (and no COSX) elsewhere.
        let jk = "set [scf] jk = \"exact\"";
        let df = "set [scf] df_j_aux = \"\" and df_k_aux = \"\"";
        for (c, run, want, not) in [
            (&rijk, ("rimp2", "optimize"), jk, df),
            (&rijk, ("rimp2", "frequencies"), jk, df),
            (&rijk, ("scs-mp2-2terfc", "optimize"), jk, df),
            (&rijk, ("rimp2", "energy"), jk, df),
            (&rijk, ("oo-rimp2", "optimize"), jk, df),
            (&rijk, ("pdep-rpa", "optimize"), df, jk),
            (&rijk, ("pdep-rpa", "energy"), df, jk),
            (&rijk, ("rhf", "energy"), df, jk),
            (&pbe0, ("ksdft", "optimize"), df, jk),
            (&pbe, ("gw", "energy"), df, jk),
        ] {
            let w = gc_rotation_route_warning(&["gc_rotation"], c, run).unwrap();
            assert!(w.ends_with(want) && !w.contains(not), "{run:?}: {w}");
        }
        let w = gc_rotation_route_warning(&["gc_kernel"], &rijcosx, ("rhf", "energy")).unwrap();
        assert!(w.ends_with("and drop k_builder = \"cosx\""), "{w}");
    }

    /// `[scf] gc_rotation` reaches `RhfConfig::gc_rotation`; unset leaves it
    /// `None`; a value outside auto | rot1 | off (another case included) is
    /// refused by key name.
    #[test]
    fn gc_rotation_key_reaches_the_config() {
        use ferric_scf::direct_jk::GcRotate;
        for (value, want) in [
            ("auto", GcRotate::Auto),
            ("rot1", GcRotate::Rot1),
            ("off", GcRotate::Off),
        ] {
            let cfg = parse(&header(
                "rhf",
                &format!("[scf]\ngc_rotation = \"{value}\"\n"),
            ));
            let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
            assert_eq!(c.gc_rotation, Some(want), "{value}");
        }
        let cfg = parse(&header("rhf", ""));
        let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
        assert_eq!(c.gc_rotation, None);
        // The spelling is exact, like the other `[scf]` string keys.
        for bad in ["ROT1", "Off", " auto"] {
            let cfg = parse(&header("rhf", &format!("[scf]\ngc_rotation = \"{bad}\"\n")));
            assert!(cfg.scf.validate().is_err(), "{bad:?}");
        }
        let cfg = parse(&header("rhf", "[scf]\ngc_rotation = \"none\"\n"));
        let e = new_lowering(&cfg, "energy", false, None)
            .unwrap()
            .unwrap_err();
        assert!(e.to_string().contains("[scf] gc_rotation"), "{e}");
        // ... and at load time, by the `[scf]` validation `load_config` runs.
        let e = cfg.scf.validate().unwrap_err();
        assert!(e.contains("[scf] gc_rotation"), "{e}");
        assert!(parse(&header("rhf", "[scf]\ngc_rotation = \"rot1\"\n"))
            .scf
            .validate()
            .is_ok());
    }

    /// With no `[scf]` key, the reference of every correlated gradient is
    /// bit for bit the config its library driver takes by default; a key the
    /// input sets reaches it.
    #[test]
    fn correlated_gradient_references_run_the_scf_section() {
        let kinds = methods::kinds(|m| config::re_solves_reference(m.kind, "optimize"));
        let mol = Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        // The config the driver solves its reference with.
        let reference = |kind: &str, task: &str, scf: &str| {
            let cfg = parse(&header(kind, &format!("task = \"{task}\"\n[scf]\n{scf}")));
            let mut c = new_lowering(&cfg, task, false, None).unwrap().unwrap();
            apply_scf_jk(&cfg, task, &mut c).unwrap();
            let r = if matches!(kind, "rpa" | "pdep-rpa") {
                let (_, _, route, _) =
                    rpa_gradient_setup(&cfg, &mol, &bs, Operator::coulomb(), &c, None).unwrap();
                route.reference.config(None)
            } else {
                let jk = rimp2_gradient_scf_jk(kind, &c).unwrap();
                jk.on_route(&jk.reference.config(None))
            };
            // The certificate's SCF runs on `c` itself.
            same(&c, &r, &format!("{kind} {task}: certificate vs gradient"));
            r
        };
        for kind in kinds {
            for task in ["optimize", "frequencies"] {
                let library = RhfConfig::gradient_reference(None).for_geometry_task();
                same(
                    &library,
                    &reference(
                        kind,
                        task,
                        if matches!(kind, "rpa" | "pdep-rpa") {
                            ""
                        } else {
                            "jk = \"exact\"\n"
                        },
                    ),
                    &format!("{kind} {task}"),
                );
                let c = reference(
                    kind,
                    task,
                    "max_iter = 7\nenergy_conv = 1e-7\ndensity_conv = 1e-5\n\
                     density_max_conv = 1e-4\ndiis = \"adiis\"\ndiis_size = 5\n\
                     diis_switch_thresh = 0.2\nguess = \"hcore\"\nsoscf = true\n\
                     level_shift = 0.3\ngc_rotation = \"off\"\nk_builder = \"link\"\n\
                     screening = \"csam\"\neri = \"direct\"\nintegral_thresh = 1e-11\n",
                );
                assert_eq!(
                    (
                        c.max_iter,
                        c.energy_conv,
                        c.density_conv,
                        c.density_max_conv
                    ),
                    (7, 1e-7, 1e-5, Some(1e-4)),
                    "{kind}"
                );
                assert_eq!(
                    (
                        c.diis_flavor,
                        c.diis_size,
                        c.diis_switch_thresh,
                        c.level_shift
                    ),
                    (ferric_scf::diis::DiisFlavor::Adiis, 5, 0.2, 0.3),
                    "{kind}"
                );
                assert!(!c.use_sad_guess && c.newton_trigger > 0.0, "{kind}");
                assert_eq!(c.gc_rotation, Some(ferric_scf::direct_jk::GcRotate::Off));
                assert_eq!(c.k_builder, Some(ferric_scf::options::KBuilderKind::Link));
                assert_eq!(c.screening, ferric_scf::screening::ScreeningKind::Csam);
                assert_eq!(c.eri, ferric_scf::incore_jk::EriMode::Direct);
                assert_eq!(c.integral_thresh, 1e-11);
            }
        }
        for key in ["smearing_sigma = 0.01\n", "mom_after_iter = 3\n"] {
            let cfg = parse(&header(
                "rimp2",
                &format!("task = \"optimize\"\n[scf]\n{key}"),
            ));
            let c = new_lowering(&cfg, "optimize", false, None)
                .unwrap()
                .unwrap();
            assert!(rimp2_gradient_scf_jk("rimp2", &c).is_err(), "{key}");
        }
    }

    /// The RI-MP2 family's geometry gradient carries `[scf] jk_digest` on
    /// its J/K route (`ScfJk::jk_digest`), four-centre and RI-JK alike; an
    /// unset key leaves the route's digest unset (the variable decides) and
    /// the route otherwise unchanged.
    #[test]
    fn rimp2_geometry_route_carries_jk_digest() {
        use ferric_scf::direct_jk::GcKernel;
        use ferric_scf::quartet_scatter::JkDigest;
        use ferric_scf::scf_jk::ScfJk;
        let fitted = |c: &mut ferric_scf::rhf::RhfConfig| {
            c.df_j_aux =
                Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
            c.df_k_aux =
                Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
        };
        for (fit, want) in [
            (false, ScfJk::exact()),
            (
                true,
                ScfJk::rijk(ferric_scf::FitBasis::bundled("def2-universal-jkfit").unwrap()),
            ),
        ] {
            let mut c = ferric_scf::rhf::RhfConfig::default();
            if fit {
                fitted(&mut c);
            }
            // The J/K route alone: the settings of the reference SCF are in
            // `correlated_gradient_references_run_the_scf_section`.
            let route = |kind: &str, c: &RhfConfig| {
                let mut jk = rimp2_gradient_scf_jk(kind, c).unwrap();
                jk.reference = Default::default();
                jk
            };
            assert_eq!(route("rimp2", &c), want.clone());
            for d in [JkDigest::Pair, JkDigest::Legacy] {
                c.jk_digest = Some(d);
                for kind in ["rimp2", "scs-mp2", "att-rimp2", "scs-mp2-2terfc"] {
                    assert_eq!(
                        route(kind, &c),
                        want.clone().with_jk_digest(Some(d)),
                        "{kind} fit={fit}"
                    );
                }
            }
            // `[scf] gc_kernel` travels the same way.
            for g in [GcKernel::Auto, GcKernel::Off] {
                c.gc_kernel = Some(g);
                for kind in ["rimp2", "scs-mp2", "att-rimp2", "scs-mp2-2terfc"] {
                    assert_eq!(
                        route(kind, &c),
                        want.clone()
                            .with_jk_digest(c.jk_digest)
                            .with_gc_kernel(Some(g)),
                        "{kind} fit={fit} {g}"
                    );
                }
            }
        }
    }

    /// The `pdep-rpa` gradient route (`optimize` and `frequencies` share
    /// `rpa_gradient_setup`) carries `[scf] jk_digest`; unset leaves it
    /// unset, and the method is the one the key does not touch.
    #[test]
    fn pdep_rpa_gradient_route_carries_jk_digest() {
        use ferric_scf::quartet_scatter::JkDigest;
        let mol = Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let route = |extra: &str| {
            let cfg = parse(&header(
                "pdep-rpa",
                &format!("task = \"optimize\"\n{extra}"),
            ));
            let c = new_lowering(&cfg, "optimize", false, None)
                .unwrap()
                .unwrap();
            rpa_gradient_setup(&cfg, &mol, &bs, Operator::coulomb(), &c, None)
                .unwrap()
                .2
        };
        let unset = route("");
        assert_eq!(unset.jk_digest, None);
        assert_eq!(unset.gc_kernel, None);
        for (value, want) in [("pair", JkDigest::Pair), ("legacy", JkDigest::Legacy)] {
            let r = route(&format!("[scf]\njk_digest = \"{value}\"\n"));
            assert_eq!(r.jk_digest, Some(want), "{value}");
            assert_eq!(r.method, unset.method, "{value}");
        }
        use ferric_scf::direct_jk::GcKernel;
        for (value, want) in [("auto", GcKernel::Auto), ("off", GcKernel::Off)] {
            let r = route(&format!("[scf]\ngc_kernel = \"{value}\"\n"));
            assert_eq!(r.gc_kernel, Some(want), "{value}");
            assert_eq!(r.method, unset.method, "{value}");
        }
    }

    /// `[scf] jk_digest` reaches `RhfConfig::jk_digest`; unset leaves it
    /// `None`; a value outside pair | legacy (another case included) is
    /// refused by key name, at load time and at lowering.
    #[test]
    fn jk_digest_key_reaches_the_config() {
        use ferric_scf::quartet_scatter::JkDigest;
        for (value, want) in [("pair", JkDigest::Pair), ("legacy", JkDigest::Legacy)] {
            let cfg = parse(&header("rhf", &format!("[scf]\njk_digest = \"{value}\"\n")));
            let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
            assert_eq!(c.jk_digest, Some(want), "{value}");
        }
        let cfg = parse(&header("rhf", ""));
        let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
        assert_eq!(c.jk_digest, None);
        for bad in ["Legacy", "PAIR", " pair", "8fold"] {
            let cfg = parse(&header("rhf", &format!("[scf]\njk_digest = \"{bad}\"\n")));
            let e = cfg.scf.validate().unwrap_err();
            assert!(e.contains("[scf] jk_digest"), "{bad:?}: {e}");
            let e = new_lowering(&cfg, "energy", false, None)
                .unwrap()
                .unwrap_err();
            assert!(e.to_string().contains("[scf] jk_digest"), "{e}");
        }
    }

    /// `[scf] gc_kernel` reaches `RhfConfig::gc_kernel` (unset: `None`) and
    /// is refused by key name outside auto | off.
    #[test]
    fn gc_kernel_key_reaches_the_config() {
        use ferric_scf::direct_jk::GcKernel;
        for (value, want) in [("auto", GcKernel::Auto), ("off", GcKernel::Off)] {
            let cfg = parse(&header("rhf", &format!("[scf]\ngc_kernel = \"{value}\"\n")));
            let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
            assert_eq!(c.gc_kernel, Some(want), "{value}");
        }
        let cfg = parse(&header("rhf", ""));
        let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
        assert_eq!(c.gc_kernel, None);
        for bad in ["Auto", "OFF", " auto", "on"] {
            let cfg = parse(&header("rhf", &format!("[scf]\ngc_kernel = \"{bad}\"\n")));
            let e = cfg.scf.validate().unwrap_err();
            assert!(e.contains("[scf] gc_kernel"), "{bad:?}: {e}");
            let e = new_lowering(&cfg, "energy", false, None)
                .unwrap()
                .unwrap_err();
            assert!(e.to_string().contains("[scf] gc_kernel"), "{e}");
        }
    }

    /// The task / `[gpu]` combinations that change the CLI policy: the RI-J
    /// task class (energy vs the geometry tasks) and the COSX fp64 router.
    const TASKS: &[&str] = &["energy", "optimize", "frequencies", "md"];

    fn parse(toml_text: &str) -> Config {
        toml::from_str(toml_text).unwrap_or_else(|e| panic!("{e}\n{toml_text}"))
    }

    fn header(kind: &str, extra: &str) -> String {
        format!(
            "[molecule]\nxyz = \"unused.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\n{extra}"
        )
    }

    /// The `[qmmm]` system `try_run` builds (`resolve_geometry`), if any.
    fn qmmm_system_of(cfg: &Config) -> Option<ferric_scf::qmmm::QmmmSystem> {
        let q = cfg.qmmm.as_ref()?;
        Some(
            q.to_system(cfg.molecule.charge, cfg.molecule.multiplicity)
                .unwrap(),
        )
    }

    /// Whether `[scf] trah_trigger` is one `TrahTrigger::new` refuses.
    fn bad_trah_trigger(cfg: &Config) -> bool {
        cfg.scf
            .trah_trigger
            .is_some_and(|t| ferric_scf::options::TrahTrigger::new(t).is_err())
    }

    /// Assert old == new for every task and router state -- the config when
    /// both build one, the first error text when either refuses; returns how
    /// many combinations the new lowering accepted.
    ///
    /// The one difference allowed: `try_scf_config` checks `trah_trigger`
    /// (`TrahTrigger::new`), which the old literal copied unchecked. That
    /// check is unreachable in production: before `try_scf_config`, `try_run`
    /// calls `Config::validate_task_compat`, which runs the same rule
    /// (`ScfCfg::validate_accelerators`, via `validate_cli_wired_keys`) and
    /// exits. So where the two sides disagree, the config must have a bad
    /// `trah_trigger` AND be one that validation refuses -- the run never
    /// got here.
    fn check_all(toml_text: &str, label: &str) -> usize {
        let cfg = parse(toml_text);
        let sys = qmmm_system_of(&cfg);
        let mut ok = 0;
        for task in TASKS {
            for router in [false, true] {
                let msg = format!("{label}, task = {task}, router = {router}\n{toml_text}");
                let Some(new) = new_lowering(&cfg, task, router, sys.as_ref()) else {
                    continue;
                };
                let old_err = old_first_error(&cfg, router, sys.as_ref());
                let new_err = new.as_ref().err().map(ToString::to_string);
                if new_err != old_err {
                    assert!(
                        bad_trah_trigger(&cfg) && cfg.validate_task_compat().is_err(),
                        "{msg}: error differs: new {new_err:?}, old {old_err:?}"
                    );
                    continue;
                }
                if let Ok(new) = new {
                    same(&old_literal(&cfg, task, router, sys.as_ref()), &new, &msg);
                    ok += 1;
                }
            }
        }
        ok
    }

    const KINDS: &[(&str, &str)] = &[
        ("rhf", ""),
        ("uhf", ""),
        ("ksdft", "[dft]\nfunctional = \"pbe0\"\n"),
        ("rimp2", ""),
        (
            "rhf",
            "[dft]\nfunctional = \"b3lyp\"\ngrid_radial = 50\ngrid_angular = 110\n",
        ),
    ];

    #[test]
    fn default_toml_matches_old_literal() {
        for (kind, extra) in KINDS {
            let ok = check_all(&header(kind, extra), &format!("default {kind}"));
            assert_eq!(ok, 2 * TASKS.len(), "{kind}");
        }
    }

    /// Every `[scf]` key the literal read, with values valid together, plus
    /// the other sections it read (`[memory]`, `[pcm]`, `[dft]` grid).
    const ALL_KEYS: &str = "\
[scf]
max_iter = 77
energy_conv = 1e-7
density_conv = 3e-9
diis_size = 5
diis = \"adiis\"
diis_switch_thresh = 0.05
smearing_sigma = 0.01
guess = \"hcore\"
guess_basis = \"sto-3g\"
guess_projection = \"overlap\"
soscf = true
aurora = true
trah_trigger = 1e-4
integral_thresh = 1e-11
ri_j_precision = \"f64\"
ri_k_precision = \"f32\"
k_builder = \"cosx\"
screening = \"csb\"
eri = \"direct\"
relativistic = \"x2c1e\"
cosx_grid = { radial = 35, angular = 194, prune = \"sgx\" }
cosx_final_pass = true
cosx_final_grid = { radial = 50, angular = 302 }
cosx_grid_schedule = true
cosx_overlap_fit = false
cosx_backend = \"md3c1e\"
cosx_screen_thresh = 1e-8
cosx_half_transform = \"dense\"
cosx_fp64_multiplier = 1e4
df_j_aux = \" def2-universal-jkfit \"
df_k_aux = \"Exact\"
level_shift = 0.0
mom_after_iter = 4
mom_reference = \"previous\"
verbose = true
check_stability = true
stability_descent = true
stability_max_iter = 77
stability_max_subspace = 31
symmetry = true
irrep_nelec = { A1 = 6, B2 = 2 }
[memory]
budget_gb = 2
[pcm]
solvent = \"water\"
";

    #[test]
    fn all_keys_toml_matches_old_literal() {
        for (kind, extra) in KINDS {
            let text = header(kind, &format!("{extra}{ALL_KEYS}"));
            // `cosx_fp64_multiplier` is only accepted with the router on.
            let ok = check_all(&text, &format!("all keys {kind}"));
            assert_eq!(ok, TASKS.len(), "{kind}");
        }
    }

    /// With the installed `[gpu]` settings of this (no-`gpu`-feature) test
    /// build as the router input, as `try_run` reads it.
    #[test]
    fn installed_gpu_settings_router_matches_old_literal() {
        let router =
            ferric_core::gpu::settings().mixed_allows(ferric_core::gpu::MixedKernel::CosxKern);
        let cfg = parse(&header(
            "rhf",
            "[scf]\nk_builder = \"cosx\"\ncosx_screen_thresh = 1e-7\n",
        ));
        for task in TASKS {
            let new = new_lowering(&cfg, task, router, None).unwrap().unwrap();
            same(&old_literal(&cfg, task, router, None), &new, task);
        }
    }

    /// The bundled Thole fixture: a QM water and three MM point charges.
    /// Resolved at run time (not via `CARGO_MANIFEST_DIR`), so an archived
    /// test binary run from another checkout still finds it.
    fn qmmm_pqr() -> String {
        crate::config::tests::runtime_workspace_root()
            .join("testdata/molecules/water_thole_sites.pqr")
            .display()
            .to_string()
    }

    /// `[qmmm]`: the MM point charges reach `external_potential` and the
    /// Thole sites `polarizable` (with the default and an explicit `thole_a`,
    /// and `thole_a = 0` = undamped), on the plain and the all-keys `[scf]`;
    /// a polarizability list with no MM entry is the polarizable error path.
    #[test]
    fn qmmm_matches_old_literal() {
        let pqr = qmmm_pqr();
        let base = format!("[qmmm]\npqr = {pqr:?}\nqm_indices = [0, 1, 2]\n");
        let alphas = "polarizabilities_angstrom3 = \
                      [0.0, 0.0, 0.0, 0.0740923557432, 0.0740923557432, 0.163003182635]\n";
        let qmmm = [
            base.clone(),
            format!("{base}{alphas}"),
            format!("{base}{alphas}thole_a = 2.1304\n"),
            format!("{base}{alphas}thole_a = 0.0\n"),
        ];
        for (kind, extra) in KINDS {
            for q in &qmmm {
                for scf in ["", ALL_KEYS] {
                    let text = header(kind, &format!("{extra}{scf}{q}"));
                    let cfg = parse(&text);
                    let sys = qmmm_system_of(&cfg).unwrap();
                    assert!(!sys.mm_charge_positions().is_empty());
                    let ok = check_all(&text, &format!("qmmm {kind}"));
                    let want = if scf.is_empty() { 2 } else { 1 } * TASKS.len();
                    assert_eq!(ok, want, "{kind}\n{text}");
                    let new = new_lowering(&cfg, "energy", true, Some(&sys))
                        .unwrap()
                        .unwrap();
                    assert!(new.external_potential.is_some(), "{text}");
                    assert_eq!(
                        new.polarizable.is_some(),
                        q.contains("polarizabilities"),
                        "{text}"
                    );
                }
            }
        }
        // No positive polarizability on an MM atom: the polarizable error,
        // which both sides must report identically.
        let text = header(
            "rhf",
            &format!("{base}polarizabilities_angstrom3 = [0.1, 0.1, 0.1, 0.0, 0.0, 0.0]\n"),
        );
        let cfg = parse(&text);
        let sys = qmmm_system_of(&cfg).unwrap();
        let old = old_first_error(&cfg, false, Some(&sys)).unwrap();
        assert!(old.contains("nothing would polarize"), "{old}");
        assert_eq!(check_all(&text, "qmmm no MM alpha"), 0);
    }

    /// splitmix64, as in `ferric_scf::options`' tests (no rand dependency).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn coin(&mut self) -> bool {
            self.next() & 1 == 1
        }
        /// True with probability 1/n.
        fn one_in(&mut self, n: u64) -> bool {
            self.next().is_multiple_of(n)
        }
        fn pick<T: Clone>(&mut self, xs: &[T]) -> T {
            xs[(self.next() % xs.len() as u64) as usize].clone()
        }
        /// A positive finite f64 spanning many decades, as TOML.
        fn pos(&mut self) -> String {
            let mantissa = 1.0 + (self.next() % 1000) as f64 / 1000.0;
            format!(
                "{:e}",
                mantissa * 10f64.powi((self.next() % 16) as i32 - 13)
            )
        }
        fn string(&mut self, xs: &[&str]) -> String {
            format!("{:?}", self.pick(xs))
        }
    }

    /// One random `[scf]` table (each key independently present, values
    /// mostly valid with an occasional bad one) plus optional `[memory]` /
    /// `[pcm]` / `[dft]` grid sections.
    fn random_toml(r: &mut Rng) -> String {
        const AUX: &[&str] = &[
            "def2-universal-jkfit",
            "  def2-svp-jkfit ",
            "Exact",
            "none",
            " OFF ",
            "",
            "conventional",
        ];
        let cosx = r.one_in(3);
        let mut keys: Vec<(&'static str, String)> = Vec::new();
        fn put(
            r: &mut Rng,
            keys: &mut Vec<(&'static str, String)>,
            key: &'static str,
            value: impl FnOnce(&mut Rng) -> String,
        ) {
            if r.coin() {
                let v = value(r);
                keys.push((key, v));
            }
        }
        put(r, &mut keys, "max_iter", |r| {
            (r.next() % 300 + 1).to_string()
        });
        put(r, &mut keys, "energy_conv", |r| r.pos());
        put(r, &mut keys, "density_conv", |r| r.pos());
        put(r, &mut keys, "diis_size", |r| {
            (r.next() % 20 + 1).to_string()
        });
        put(r, &mut keys, "diis", |r| {
            r.string(&["pulay", "adiis", "ediis", "pulay", "nope"])
        });
        put(r, &mut keys, "diis_switch_thresh", |r| r.pos());
        put(r, &mut keys, "smearing_sigma", |r| r.pos());
        put(r, &mut keys, "guess", |r| {
            r.string(&["minao", "sad", "hcore", "minao", "nope"])
        });
        put(r, &mut keys, "soscf", |r| r.coin().to_string());
        put(r, &mut keys, "aurora", |r| r.coin().to_string());
        put(r, &mut keys, "trah_trigger", |r| {
            if r.one_in(8) {
                "-1.0".into()
            } else {
                r.pos()
            }
        });
        put(r, &mut keys, "integral_thresh", |r| r.pos());
        put(r, &mut keys, "ri_j_precision", |r| {
            r.string(&["f32", "f64", "f32", "f16"])
        });
        put(r, &mut keys, "ri_k_precision", |r| {
            r.string(&["f32", "f64", "f64", "f16"])
        });
        put(r, &mut keys, "screening", |r| {
            r.string(&["schwarz", "csb", "csam", "csb", "nope"])
        });
        put(r, &mut keys, "eri", |r| {
            r.string(&["auto", "direct", "incore", "auto", "nope"])
        });
        put(r, &mut keys, "relativistic", |r| {
            r.string(&["x2c1e", "x2c1e", "x2c1e", "nope"])
        });
        put(r, &mut keys, "df_j_aux", |r| r.string(AUX));
        put(r, &mut keys, "df_k_aux", |r| r.string(AUX));
        put(r, &mut keys, "level_shift", |r| {
            if r.coin() {
                "0.0".into()
            } else {
                r.pos()
            }
        });
        put(r, &mut keys, "mom_after_iter", |r| {
            (r.next() % 10).to_string()
        });
        put(r, &mut keys, "mom_reference", |r| {
            r.string(&["previous", "initial", "previous", "nope"])
        });
        put(r, &mut keys, "verbose", |r| r.coin().to_string());
        put(r, &mut keys, "check_stability", |r| r.coin().to_string());
        put(r, &mut keys, "stability_descent", |r| r.coin().to_string());
        put(r, &mut keys, "stability_max_iter", |r| {
            (1 + r.next() % 300).to_string()
        });
        put(r, &mut keys, "stability_max_subspace", |r| {
            (4 + r.next() % 60).to_string()
        });
        put(r, &mut keys, "symmetry", |r| r.coin().to_string());
        put(r, &mut keys, "irrep_nelec", |r| {
            format!("{{ A1 = {}, B2 = {} }}", r.next() % 9, r.next() % 3)
        });
        if r.coin() {
            put(r, &mut keys, "guess_basis", |r| {
                r.string(&["sto-3g", "6-31g"])
            });
        }
        if r.one_in(4) {
            put(r, &mut keys, "guess_projection", |r| {
                r.string(&["fock", "overlap", "fock", "nope"])
            });
        }
        // The COSX knobs are an error without `k_builder = "cosx"` (or
        // `jk = "rijcosx"`), so they mostly come together.
        if cosx || r.one_in(8) {
            if cosx {
                keys.push(("k_builder", "\"cosx\"".into()));
            } else {
                keys.push(("k_builder", r.string(&["direct", "link"])));
            }
            put(r, &mut keys, "cosx_grid", |r| {
                let angular = r.pick(&[110, 194, 302, 195]);
                if r.coin() {
                    format!("{{ radial = 35, angular = {angular}, prune = \"sgx\" }}")
                } else {
                    format!("{{ radial = 35, angular = {angular} }}")
                }
            });
            put(r, &mut keys, "cosx_final_pass", |r| r.coin().to_string());
            if r.one_in(3) {
                put(r, &mut keys, "cosx_final_grid", |_| {
                    "{ radial = 50, angular = 302 }".into()
                });
            }
            put(r, &mut keys, "cosx_grid_schedule", |r| r.coin().to_string());
            put(r, &mut keys, "cosx_overlap_fit", |r| r.coin().to_string());
            put(r, &mut keys, "cosx_backend", |r| {
                r.string(&["md3c1e", "cosx-a", "md3c1e", "nope"])
            });
            put(r, &mut keys, "cosx_screen_thresh", |r| {
                r.pick(&["0.0", "1e-7", "1e-9", "-1.0"]).into()
            });
            put(r, &mut keys, "cosx_half_transform", |r| {
                r.string(&["sparse", "dense", "nope"])
            });
            if r.one_in(3) {
                put(r, &mut keys, "cosx_fp64_multiplier", |r| {
                    r.pick(&["0.0", "1e5"]).into()
                });
            }
        } else if r.coin() {
            keys.push(("k_builder", r.string(&["direct", "link"])));
        }
        let mut text = String::from("[scf]\n");
        for (k, v) in keys {
            text.push_str(&format!("{k} = {v}\n"));
        }
        if r.one_in(3) {
            text.push_str(&format!("[memory]\nbudget_gb = {}\n", r.next() % 8 + 1));
        }
        if r.one_in(4) {
            text.push_str("[pcm]\nsolvent = \"water\"\n");
        }
        text
    }

    /// `[scf] k_builder` is parsed by the lowering, as its last fallible
    /// step, with the text the solver refused an unknown spelling with; any
    /// key the lowering resolves earlier reports first, and the load-time
    /// COSX-knob check still quotes the spelling as written.
    #[test]
    fn unknown_k_builder_is_the_lowerings_last_error() {
        for kb in ["Link", "COSX", "Direct", "", " cosx", "bogus"] {
            let unknown = format!(
                "{INPUT}: [scf] k_builder: unknown k_builder '{kb}': valid options are 'direct', \
                 'link', 'cosx'"
            );
            let alone = parse(&header("rhf", &format!("[scf]\nk_builder = {kb:?}\n")));
            for task in TASKS {
                let e = new_lowering(&alone, task, false, None)
                    .unwrap()
                    .unwrap_err();
                assert_eq!(e.to_string(), unknown, "{kb:?} {task}");
            }
            assert_eq!(old_first_error(&alone, false, None), Some(unknown.clone()));
            let earlier = parse(&header(
                "rhf",
                &format!("[scf]\nk_builder = {kb:?}\ndiis = \"nope\"\n"),
            ));
            let e = new_lowering(&earlier, "energy", false, None)
                .unwrap()
                .unwrap_err()
                .to_string();
            assert!(e.starts_with("[scf] diis: "), "{kb:?}: {e}");
            let knob = parse(&header(
                "rhf",
                &format!("[scf]\nk_builder = {kb:?}\ncosx_overlap_fit = false\n"),
            ));
            let e = new_lowering(&knob, "energy", false, None)
                .unwrap()
                .unwrap_err()
                .to_string();
            assert!(
                e.ends_with(&format!(
                    "but k_builder = Some({kb:?}); they are only read with k_builder = \"cosx\""
                )),
                "{kb:?}: {e}"
            );
            assert!(!knob.scf.k_builder_is_cosx());
        }
        for kind in ferric_scf::options::KBuilderKind::ALL {
            let cfg = parse(&header(
                "rhf",
                &format!("[scf]\nk_builder = \"{}\"\n", kind.as_str()),
            ));
            let c = new_lowering(&cfg, "energy", false, None).unwrap().unwrap();
            assert_eq!(c.k_builder, Some(kind));
            assert_eq!(
                cfg.scf.k_builder_is_cosx(),
                kind == ferric_scf::options::KBuilderKind::Cosx
            );
        }
    }

    /// Seeded random `[scf]` tables across kinds, tasks and router states:
    /// wherever the new lowering accepts the config, it equals the old
    /// literal. A table with a bad value compares only the error text, and how
    /// many are bad shifts with every new key, so the test draws at least
    /// `CASES` tables and goes on until `COMPARED` configs were compared.
    #[test]
    fn random_scf_tables_match_old_literal() {
        const CASES: usize = 192;
        const COMPARED: usize = 384;
        let mut r = Rng(0x5eed_0c11_0007);
        let (mut ok, mut case) = (0, 0);
        // The stability limits of the compared tables.
        let mut limits = [(); 2].map(|()| std::collections::BTreeSet::new());
        while case < CASES || ok < COMPARED {
            assert!(
                case < 2 * CASES,
                "only {ok} combinations compared in {case} tables"
            );
            let (kind, extra) = r.pick(KINDS);
            let text = header(kind, &format!("{extra}{}", random_toml(&mut r)));
            let compared = check_all(&text, &format!("case {case}"));
            if compared > 0 {
                let scf = parse(&text).scf;
                limits[0].extend(scf.stability_max_iter);
                limits[1].extend(scf.stability_max_subspace);
            }
            ok += compared;
            case += 1;
        }
        eprintln!("{ok} combinations compared in {case} tables, limits {limits:?}");
        for (key, values) in ["stability_max_iter", "stability_max_subspace"]
            .iter()
            .zip(&limits)
        {
            assert!(values.len() > 5, "{key} hardly varied: {values:?}");
        }
    }
}
