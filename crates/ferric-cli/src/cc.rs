//! Coupled-cluster runs: CCD, CCSD, CCSD(T), linearized ladder CCD, CC2, and the
//! EOM-CCSD and ADC(2) excited states.

use crate::config;
use crate::config::Config;
use crate::error::CliError;
use crate::local_report::{local_json, local_reference_lines, model_label, LocalPrint};
use crate::mp2::{correlation_aux, correlation_aux_name};
use crate::scf::print_certificate;
use ferric_cc::ccd::ccd_on;
use ferric_cc::ccsd_closed_shell::ccsd_closed_shell_on;
use ferric_cc::ccsd_t_closed_shell::ccsd_t_closed_shell_on;
use ferric_cc::linlccd::{linlccd_on, LinLccdIntegrals};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_scf::{PreparedAux, PreparedSystem};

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
pub(crate) fn run_ccsd(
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
pub(crate) fn run_linlccd(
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

/// Refuse a non-restricted reference for a closed-shell-only arm with a clear
/// message instead of letting an `eps_r()`/`mos_r()` assert fire as a panic.
/// `Config::validate_multiplicity` already refuses multiplicity > 1 up front;
/// this is the backstop.
pub(crate) fn require_restricted(
    result: &ferric_scf::result::ScfResult,
    kind: &str,
) -> Result<(), CliError> {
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
pub(crate) fn run_ccd(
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
pub(crate) fn run_ccsd_t(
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
pub(crate) fn run_eom_ccsd(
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
pub(crate) fn run_cc2(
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
pub(crate) fn preflight_cc2(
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
pub(crate) fn run_adc2(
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
