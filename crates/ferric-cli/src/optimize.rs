//! `task = "optimize"`: the geometry searches and the certificate of their result.

use crate::config::Config;
use crate::dispersion::{dispersion_correction, dispersion_gradient_model};
use crate::error::CliError;
use crate::methods::GeometryRun;
use crate::mp2::correlation_aux_name;
use crate::scf::{
    cosx_final_json, open_shell_scf_label, print_and_note_certificate, print_cosx_final,
    scf_certificate_stamped,
};
use crate::surfaces::{
    att_rimp2_gradient_config, att_rimp2_terfc_gradient, oo_rimp2_config, scs_2terfc_config,
    scs_mp2_config,
};
use crate::{geom_resume, methods};
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::capability::GRADIENT_KINDS;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_rpa::PdepRpaConfig;
use ferric_scf::optimize::{
    optimize_geometry_rohf_with_scf_correction, optimize_geometry_uhf_with_scf_correction,
    optimize_geometry_with_scf_correction, OptimizeConfig,
};
use ferric_scf::rhf::RhfConfig;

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
pub(crate) struct LastScf<T = ferric_scf::result::ScfResult>(Option<(Vec<f64>, T)>);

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

    pub(crate) fn record(&mut self, mol: &Molecule, scf: &T) {
        self.0 = Some((Self::key(mol), scf.clone()));
    }

    /// The recorded SCF if it was solved at exactly `mol`'s geometry.
    pub(crate) fn take_for(self, mol: &Molecule) -> Option<T> {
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
pub(crate) enum RefCert {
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
pub(crate) fn task_reference_certificate(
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
pub(crate) fn task_reference_certificate_from(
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
pub(crate) fn rimp2_gradient_scf_jk(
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
pub(crate) fn rpa_gradient_setup(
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
pub(crate) fn run_optimize(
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
pub(crate) fn run_optimize_rhf(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
) -> Result<(), CliError> {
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
pub(crate) fn run_optimize_uhf(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
) -> Result<(), CliError> {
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
pub(crate) fn run_optimize_rohf(
    run: GeometryRun<'_>,
    opt_config: &OptimizeConfig,
) -> Result<(), CliError> {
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
pub(crate) fn run_optimize_pdep_rpa(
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
pub(crate) fn run_optimize_rimp2(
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
pub(crate) fn run_optimize_scs_mp2(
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
pub(crate) fn run_optimize_att_rimp2(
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
pub(crate) fn run_optimize_scs_mp2_2terfc(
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

/// `method.kind = "oo-rimp2"`, `task = "optimize"`: closed-shell OO-RI-MP2
/// through [`ferric_mp2::optimize::optimize_geometry_oo_rimp2`] (the driver
/// the Python `run_optimize(method="oo-rimp2")` calls), with the `[mp2] oo_*`
/// loop keys of the energy run, on the four-centre or `[scf] jk = "rijk"`
/// reference that `rhf_config` carries.
pub(crate) fn run_optimize_oo_rimp2(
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
