//! Loading the input file, and the process-wide settings a run installs from it.

use crate::args::CliArgs;
use crate::config;
use crate::config::{load_config, Config};
use crate::error::CliError;

/// Install the GPU backend from `[gpu]`, or return the error when an explicit
/// `on` cannot be honoured. Extracted from `try_run` to keep its
/// cyclomatic complexity at the baseline.
pub(crate) fn install_gpu(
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

/// Load the input TOML with the command-line overrides applied, then install
/// what the run needs before any molecular setup: the serial BLAS thread
/// count, the integral settings and the JSON run log (each with its banner).
pub(crate) fn load_and_install(cli: &CliArgs) -> Result<Config, CliError> {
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
