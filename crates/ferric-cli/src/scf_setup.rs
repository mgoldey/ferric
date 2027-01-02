//! From the input file to a solver configuration: the prepared system, the
//! geometry, and [`try_scf_config`].

use crate::args::ri_j_task_for;
use crate::config::Config;
use crate::error::CliError;
use crate::methods::{Frequencies, Functional};
use crate::{config, key_table, methods};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::{EcpMolecule, PrepareOptions, PreparedSystem};

/// Warn (stderr and the run log's `warning` note) about the keys the input
/// writes at their default that the run does not read.
pub(crate) fn warn_unused_default_keys(cfg: &Config) {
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
pub(crate) fn warn_loose_gradient_density_conv(cfg: &Config) {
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
pub(crate) fn geometry_df_guess_warning(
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
pub(crate) fn gc_rotation_route_warning(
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
pub(crate) fn warn_gc_rotation_without_four_centre(cfg: &Config, rhf_config: &RhfConfig) {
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

/// `[scf] jk` / `jk_aux` (MP2-family kinds): the shared `ferric_scf::scf_jk`
/// rule writes `df_j_aux` / `df_k_aux` /
/// `k_builder` (a run the rule does not govern is untouched). Already
/// validated at load, so an error here is not expected.
pub(crate) fn apply_scf_jk(
    cfg: &Config,
    task: &str,
    rhf_config: &mut RhfConfig,
) -> Result<(), CliError> {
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
pub(crate) fn decide_df_guess(
    cfg: &Config,
    config: &RhfConfig,
    mol: &Molecule,
    df_guess_aux: Option<&str>,
) -> Result<ferric_scf::ladder::DfGuessPlan, CliError> {
    decide_df_guess_with(cfg, config, mol, df_guess_aux, None)
}

/// [`decide_df_guess`] with a condition only the dispatch knows (the run goes
/// to an open-shell solver whatever the multiplicity).
pub(crate) fn decide_df_guess_with(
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
pub(crate) fn print_df_guess_outcome<T>(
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
pub(crate) fn refuse_dispersion_without_ks(cfg: &Config, method: &str) -> Result<(), CliError> {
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
pub(crate) fn resolve_grid_prune(
    cfg: &Config,
) -> Result<Option<ferric_dft::prune::PruneScheme>, CliError> {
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
pub(crate) struct ScfConfigInputs<'a> {
    /// The input file, named in a refused `[scf] k_builder` as load-time
    /// errors name it.
    pub(crate) input_path: &'a str,
    /// `method.task`: the recorded task class ([`ri_j_task_for`]).
    pub(crate) task: &'a str,
    /// The `[gpu]` side of the COSX fp64 router: `precision = "mixed"` with
    /// `cosx-kern` allowed (`GpuSettings::mixed_allows(MixedKernel::CosxKern)`).
    pub(crate) cosx_router_allowed: bool,
    /// `[dft] grid_prune`, already parsed.
    pub(crate) grid_prune: Option<ferric_dft::prune::PruneScheme>,
    /// The resolved `[memory]` budget (`None` = auto-detect).
    pub(crate) budget_bytes: Option<usize>,
    /// `[scf] screening`, parsed once in `try_run` (it also selects the bounds).
    pub(crate) screening: ferric_scf::screening::ScreeningKind,
    /// The QM/MM system when `[qmmm]` is set.
    pub(crate) qmmm_system: Option<&'a ferric_scf::qmmm::QmmmSystem>,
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
pub(crate) fn try_scf_config(
    cfg: &Config,
    inputs: ScfConfigInputs<'_>,
) -> Result<RhfConfig, CliError> {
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

/// The prepared system of a molecular run: `ecp` with its basis prepared
/// and its Coulomb Schwarz bounds built for `[scf] screening`, in `ctx`.
/// Exits (`error: ...`, status 1) on a basis error, then on a bad
/// `screening` value (`error: [scf] screening: ...`), then on a bounds
/// error: the order in which the run reported them before the system existed.
pub(crate) fn prepare_system(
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

/// Resolve the molecule to solve, and the QM/MM system behind it if `[qmmm]`
/// is set.
///
/// Split out of `try_run` rather than inlined: `try_run`'s cyclomatic complexity is
/// already at the project ceiling, and the QM/MM branch added +8. The logic is
/// one decision -- QM region or plain molecule -- so it reads better alone.
pub(crate) fn resolve_geometry(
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

/// Print the `[ferric] SCF J/K:` line for an SCF about to run with `scf`.
///
/// The line states the route the solver resolves
/// (`ferric_scf::resolve_jk_route`, the decision every SCF solver builds
/// from), so it cannot drift from what runs. An unparseable
/// functional name is reported by the SCF itself and counts as HF exchange
/// here.
pub(crate) fn log_jk_path(scf: &RhfConfig) {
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
