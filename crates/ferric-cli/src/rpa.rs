//! RPA runs: full-rank dRPA, RPAx and PDEP-RPA, with the PDEP export.

use crate::cc::require_restricted;
use crate::config;
use crate::config::Config;
use crate::error::CliError;
use crate::local_report::{local_json, local_reference_lines, model_label, LocalPrint};
use crate::methods::PostScf;
use crate::mp2::{correlation_aux, correlation_aux_name, reference_name};
use crate::preflight::EXACT_DRPA_MEMORY_HINT;
use crate::scf::{print_and_note_certificate, print_certificate};
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::certificate::Certificate;
use ferric_rpa::rpa_route::RpaRoute;
use ferric_rpa::PdepRpaConfig;
use ferric_scf::PreparedSystem;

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
pub(crate) fn run_drpa(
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
pub(crate) fn print_frequency_grid(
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
pub(crate) fn run_rpax(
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

/// `method.kind = "rpa"` and `"pdep-rpa"`, `task = "energy"`; `pdep-rpa` also
/// writes the NPZ property bundle and the eigenpotential cubes.
pub(crate) fn run_pdep_rpa(run: PostScf<'_>) -> Result<(), CliError> {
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
