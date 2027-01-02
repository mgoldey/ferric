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
mod args;
mod cas;
mod cc;
mod cdft;
mod config;
mod dispersion;
mod double_hybrid;
#[cfg(test)]
mod energy_conv_advisory_tests;
pub mod error;
mod f12;
mod frequencies;
pub mod geom_resume;
mod gpu_flag;
mod gw;
mod info_text;
mod install;
mod key_table;
#[cfg(test)]
mod last_scf_tests;
#[cfg(test)]
mod local_printout_tests;
mod local_report;
mod md;
mod methods;
mod mp2;
mod mpi_launch;
mod opmp3;
mod optimize;
#[cfg(test)]
mod parameter_fit_notice_tests;
mod periodic;
mod polarization;
#[cfg(test)]
mod pre_scf_refusal_tests;
mod preflight;
pub mod reference_io;
mod rpa;
mod rs_mp2_rpa;
#[cfg(test)]
mod rs_mp2_rpa_notice_tests;
mod rt;
mod scf;
#[cfg(test)]
mod scf_config_lowering_tests;
#[cfg(test)]
mod scf_functional_tests;
mod scf_setup;
mod surfaces;
mod tddft;
mod thermo_ir;

#[doc(hidden)]
pub use acd_aux::GENERATED_AUX_KEYS;
pub use args::{
    epistemic_warning, libint_summary, logs_result, ri_j_task_for, unsupported_method_message,
    unsupported_task_message, version_text, SUPPORTED_TASKS,
};
/// The `[local]` model types, re-exported for the Python bindings, which
/// apply the SAME rules to their `local=`/`eps=` kwargs.
pub use config::{
    check_scratch_dir, parse_storage_policy, CgEnergyTargetSpec, GateCalSpec, LocalCfg,
    LocalDirectKnobs, LocalModel, LocalScheme, Mp2Cfg,
};
/// Every `method.kind` the CLI dispatches. The Python bindings read this
/// list; the method table (`methods`) fails to compile when it differs.
pub use ferric_core::capability::SUPPORTED_METHOD_KINDS;
pub use mpi_launch::run_launched;

use args::{parse_args, warn_if_epistemically_unproven};
use cc::{
    preflight_cc2, run_adc2, run_cc2, run_ccd, run_ccsd, run_ccsd_t, run_eom_ccsd, run_linlccd,
};
#[cfg(test)]
use config::{load_config, Config};
use dispersion::{dispersion_correction, dispersion_gradient_model, DispersionCorrection};
use double_hybrid::{run_mp2_double_hybrid_arm, run_wb97x_l_v_arm};
use error::CliError;
use ferric_core::basis;
#[cfg(test)]
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
#[cfg(test)]
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::EcpMolecule;
#[cfg(test)]
use ferric_scf::PreparedSystem;
use frequencies::run_frequencies;
use gw::{gw_open_shell_reference, preflight_bse_tda, preflight_gw, run_bse_tda, run_gw};
use install::{install_gpu, load_and_install};
#[cfg(test)]
use local_report::{
    energy_outward, lmp2_local_json, lmp2_timings_json, local_json, local_reference_lines,
    mask_certificate_report, model_label, sci_outward, LocalPrint,
};
use methods::{Energy, PostScf, PreScf};
#[cfg(test)]
use mp2::parameter_fit_notices;
use mp2::{
    run_att_rimp2, run_laplace_mp2, run_laplace_sos_mp2, run_mp2_v, run_mp3, run_oo_rimp2,
    run_rimp2, run_scs_mp2, run_scs_mp2_2terfc, warn_parameters_outside_fit,
};
#[cfg(test)]
use optimize::{rimp2_gradient_scf_jk, rpa_gradient_setup, LastScf};
use optimize::{
    run_optimize, run_optimize_att_rimp2, run_optimize_oo_rimp2, run_optimize_pdep_rpa,
    run_optimize_rhf, run_optimize_rimp2, run_optimize_rohf, run_optimize_scs_mp2,
    run_optimize_scs_mp2_2terfc, run_optimize_uhf, task_reference_certificate_from,
};
use preflight::{
    local_drpa_memory, local_linlccd_memory, local_mp2_memory, local_rs_mp2_rpa_memory,
    preflight_correlation, preflight_exact_drpa, preflight_linlccd, preflight_oo_rimp2,
    preflight_opmp3, preflight_ri_mp2_mo_side, preflight_rpax, preflight_u_mp3,
    refuse_2terfc_without_parameters,
};
use rpa::{eigpot_cube_spec, pdep_property_request, run_drpa, run_pdep_rpa, run_rpax};
#[cfg(test)]
use rs_mp2_rpa::rs_mp2_rpa_notices;
use rs_mp2_rpa::run_rs_mp2_rpa;
use scf::{
    add_scf_certificate, check_cuest_route, converged_reference, cosx_final_json,
    energy_conv_advisory, note_run_precision, open_shell_scf_label, print_and_note_certificate,
    print_certificate, report_cuest_run, report_lindep, rsh_lr_json, run_ksdft, run_precision_json,
    run_rhf, run_rohf, run_symmetric_rhf, run_uhf_or_cdft, scf_certificate_stamped, scf_functional,
    solve_open_shell_reference, ReferenceRoute,
};
#[cfg(test)]
use scf_setup::gc_rotation_route_warning;
use scf_setup::{
    apply_scf_jk, decide_df_guess, decide_df_guess_with, geometry_df_guess_warning, log_jk_path,
    prepare_system, print_df_guess_outcome, refuse_dispersion_without_ks, resolve_geometry,
    resolve_grid_prune, try_scf_config, warn_gc_rotation_without_four_centre,
    warn_loose_gradient_density_conv, warn_unused_default_keys, ScfConfigInputs,
};
use surfaces::{
    att_rimp2_surface, oo_rimp2_surface, pdep_rpa_surface, rimp2_surface, scs_mp2_2terfc_surface,
    scs_mp2_surface,
};
use tddft::{refuse_tddft_xc_without_kernel, run_tddft_arm, run_tdhf_static_polarizability};

/// Real entry point for the standalone `ferric`/`ferric-cli` binaries. Reads
/// the live process argv, which for a native binary is exactly
/// `[program_name, ...user_args]` -- `run()` below expects that same shape,
/// so this is a one-line adapter, not where the actual logic lives.
pub fn main() {
    run(std::env::args().collect())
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
