//! GW and BSE runs.

use crate::config;
use crate::config::Config;
use crate::error::CliError;
use crate::mp2::{correlation_aux_name, correlation_aux_set};
use crate::rpa::print_frequency_grid;
use crate::scf::print_and_note_certificate;
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_rpa::PdepRpaConfig;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::rohf::solve_rohf;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::PreparedSystem;

/// `method.kind = "gw"`. Extracted verbatim from the former `main()`
/// `"gw" => { ... }` match arm.
/// The open-shell reference for `method.kind = "gw"` and its label.
///
/// `[gw] reference` = `"uhf"` (default) runs `solve_uhf`, `"rohf"` runs
/// `solve_rohf` -- UKS/ROKS when `[rpa] xc` put a functional in
/// `rhf_config.xc` -- with the run's `[scf]` keys. `ferric_gw::run_u_gw` accepts either reference.
pub(crate) fn gw_open_shell_reference(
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
pub(crate) fn gw_open_shell_reference_label(cfg: &Config) -> Result<&'static str, String> {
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

/// The closed-shell `gw` memory pre-flight (`ferric_gw::preflight::gw`),
/// before the reference SCF: the planes `run_gw`'s own guards check only after
/// the SCF and the screening. Open-shell GW keeps its late guards.
pub(crate) fn preflight_gw(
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
pub(crate) fn preflight_bse_tda(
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

pub(crate) fn run_gw(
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
pub(crate) fn run_bse_tda(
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
