//! Range-separated MP2 + RPA runs, and their scans over the range parameter.

use crate::config::{Config, LocalModel};
use crate::error::CliError;
use crate::local_report::local_maps_json;
use crate::mp2::{correlation_aux, reference_name};
use crate::rpa::print_frequency_grid;
use crate::scf::print_certificate;
use ferric_core::basis::BasisSet;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_rpa::PdepRpaConfig;
use ferric_scf::{PreparedAux, PreparedSystem};

/// `method.kind = "rs-mp2-rpa"`. Extracted verbatim from the former `main()`
/// `"rs-mp2-rpa" => { ... }` match arm.
pub(crate) fn run_rs_mp2_rpa(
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

/// Run-time notices for `rs-mp2-rpa`. The implementation is Proven at the
/// default omega against PySCF (see `site/src/reference/validation.md`); the
/// omega parameterization is not benchmarked, and the terf/terfc split has no
/// reference-code comparison. Not a `warning` of the method table, which is
/// reserved for kinds that are not Proven.
pub(crate) fn rs_mp2_rpa_notices(terf: bool) -> Vec<String> {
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
