//! The command line: the help and version text, [`CliArgs`], and what the program
//! says about a method kind or task it does not know.

use crate::error::CliError;
use crate::{gpu_flag, info_text, methods};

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
/// error lists them. SINGLE SOURCE for the accept check in [`try_run`](crate::try_run), the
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
pub(crate) fn warn_if_epistemically_unproven(method: &str) {
    if let Some(text) = epistemic_warning(method) {
        eprintln!("[warning] {text}");
    }
}

/// The command line of a run: the input path and the flags.
pub(crate) struct CliArgs {
    pub(crate) toml_path: String,
    /// `--verbose`/`-v`.
    pub(crate) verbose: bool,
    /// `--json <path>` (`Some(Some)`), `--no-json` (`Some(None)`), or neither
    /// (`None`: `[output] json` decides).
    pub(crate) json: Option<Option<String>>,
    /// `--gpu <preset>`.
    pub(crate) gpu: Option<ferric_core::gpu::GpuPreset>,
}

/// Parse argv (`[program, user_args...]`). `Ok(None)` when `--version` or
/// `--help` was given and its text printed; a bad command line is a
/// [`CliError::Usage`]. The text is written by [`info_text::write_info`]: a
/// broken pipe is not an error, any other write error is a
/// [`CliError::Msg`] (status 1), never a panic.
pub(crate) fn parse_args(args: Vec<String>) -> Result<Option<CliArgs>, CliError> {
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
