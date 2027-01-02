//! `task = "frequencies"`: the Hessian runs and the frequency printout.

use crate::config::Config;
use crate::dispersion::{
    dispersion_request, frequencies_maybe_dispersion, log_scf_dispersion, DispersionCorrection,
};
use crate::error::CliError;
use crate::methods::{Frequencies, GeometryRun, SurfaceOf};
use crate::optimize::{task_reference_certificate, task_reference_certificate_from, RefCert};
use crate::{geom_resume, methods, thermo_ir};
use ferric_core::basis::BasisSet;
use ferric_core::capability::GRADIENT_KINDS;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;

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
pub(crate) fn run_frequencies(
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
