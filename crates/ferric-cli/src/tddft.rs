//! TDDFT runs and the TDHF static polarizability.

use crate::config::Config;
use crate::error::CliError;
use crate::methods::PostScf;
use crate::mp2::correlation_aux_name;
use crate::scf::print_and_note_certificate;
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::certificate::Certificate;
use ferric_rpa::PdepRpaConfig;
use ferric_scf::PreparedSystem;

/// `method.kind = "tdhf-static-polarizability"`. Extracted verbatim from the
/// former `main()` `"tdhf-static-polarizability" => { ... }` match arm.
pub(crate) fn run_tdhf_static_polarizability(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    // RPAx@KS static (omega=0) polarizability only. SCOPE: this method
    // is deliberately narrow -- static alpha, nothing else. Do not
    // extend this arm to surface C6/dynamic alpha(iw):
    // site/src/reference/validation.md records a negative result for that extension of this
    // exact kernel (C6 stays ~63% low regardless of gap, worse than
    // ferric's production dRPA/PDEP C6 pipeline). See
    // ferric_gw::bse::run_rpax_static_polarizability's doc comment.
    if mol.multiplicity > 1 {
        return Err(CliError::msg(format!(
            "method.kind = \"tdhf-static-polarizability\" is closed-shell only; \
                 mol.multiplicity = {} is unsupported",
            mol.multiplicity
        )));
    }
    // The path is wired and checked for a KS reference only; require
    // [rpa].xc explicitly rather than silently falling back to an HF
    // reference (see the xc-routing block's comment above for why the old
    // "HF is much worse" justification was retracted).
    if cfg.rpa.xc.is_none() {
        return Err(CliError::msg(
            "method.kind = \"tdhf-static-polarizability\" requires [rpa] xc \
                 (e.g. xc = \"PBE\") -- this path is only wired and checked for a \
                 Kohn-Sham reference"
                .to_string(),
        ));
    }
    let aux_name = correlation_aux_name(&cfg.rpa.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let frozen_core = cfg
        .gw
        .frozen_core
        .unwrap_or(cfg.rpa.frozen_core)
        .resolve(mol);
    let scissor = cfg.gw.scissor_shift();
    let rpa_cfg = PdepRpaConfig {
        // No GW self-energy build in this path (static screening
        // modes from run_pdep_rpa only) -- unlike "gw"/"bse-tda",
        // this does NOT need the inverse-dielectric frequency stack.
        need_inv_dielectric_freq: false,
        need_eigenvalues_freq: true,
        ..cfg
            .rpa
            .rpa_quadrature()
            .and_then(|q| cfg.rpa.pdep_config(q, frozen_core, budget_bytes))
            .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
    };
    let res = ferric_gw::bse::run_rpax_static_polarizability_on(
        &dfbs,
        result,
        &rpa_cfg,
        frozen_core,
        scissor,
    )?;
    println!(
        "RPAx@KS[{}] static polarizability /{} (aux: {}) on {}",
        cfg.rpa.xc.as_deref().unwrap_or("?"),
        bs.name,
        aux_name,
        cfg.molecule.xyz
    );
    println!(
        "  NOTE: static polarizability only -- do not use for C6/dispersion \
             (known negative accuracy result, see site/src/reference/validation.md)"
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  KS energy  = {:.10} Hartree", result.energy);
    println!("  nocc = {}  nvir = {}", res.nocc, res.nvir);
    println!("  alpha tensor (a.u.):");
    for row in &res.tensor {
        println!("    {:>12.6} {:>12.6} {:>12.6}", row[0], row[1], row[2]);
    }
    println!("  alpha_iso (static) = {:.6} a.u.", res.iso);
    print_and_note_certificate(
        &ferric_gw::certificate::tdhf_static_polarizability_certificate(
            scf_cert, aux_name, &rpa_cfg, scissor,
        ),
    );
    Ok(())
}

/// TDA/TDDFT on a functional with no complete f_xc kernel (VV10, a meta-GGA
/// without one), or with an unknown `[tddft] solver` or `spin`, is refused;
/// check it before the reference SCF is spent on a run that cannot finish.
pub(crate) fn refuse_tddft_xc_without_kernel(
    cfg: &Config,
    _sys: &PreparedSystem,
    _bs: &BasisSet,
    _budget: Option<usize>,
) -> Result<(), CliError> {
    cfg.tddft.solver().map_err(CliError::msg)?;
    cfg.tddft.spin().map_err(CliError::msg)?;
    if let Some(xc_name) = cfg.tddft.xc.as_deref() {
        ferric_dft::lr_kernel::resolve_response_xc(xc_name, "[tddft] xc").map_err(CliError::msg)?;
    }
    Ok(())
}

/// The exact exchange a TDDFT run used: `c_HF = 0.20` for a global hybrid,
/// `c_sr = 0.19, c_lr = 0.65, omega = 0.33` for a range-separated one.
fn tddft_exchange_label(r: &ferric_tddft::TddftResult) -> String {
    if r.omega == 0.0 {
        format!("c_HF = {:.2}", r.c_hf)
    } else {
        format!(
            "c_sr = {:.4}, c_lr = {:.4}, omega = {:.4} bohr^-1",
            r.c_hf, r.c_lr, r.omega
        )
    }
}

/// The grid line a KS `tda`/`tddft` run prints: the reference SCF and the
/// f_xc kernel share this grid, and the line says why it was chosen.
fn tddft_grid_line(xc: &str, g: &ferric_dft::grid::AtomicGridConfig, explicit: bool) -> String {
    format!(
        "TDDFT grid ({xc}, SCF and f_xc kernel): {}",
        ferric_tddft::certificate::response_grid_label(xc, g, explicit)
    )
}

/// `method.kind = "tda"` (`TddftMethod::Tda`) and `"tddft"` (Casida).
pub(crate) fn run_tddft_arm(
    run: PostScf<'_>,
    tddft_method: ferric_tddft::TddftMethod,
) -> Result<(), CliError> {
    use ferric_tddft::TddftConfig;

    let PostScf {
        cfg,
        sys,
        rhf_config,
        budget_bytes,
        result,
        cert: scf_cert,
        ..
    } = run;

    let auxbasis_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let dfbs_basis = basis::bundled(auxbasis_name)
        .map_err(|_| CliError::msg(format!("auxiliary basis '{auxbasis_name}' not found")))?;
    let dfbs = sys.prepare_aux(&dfbs_basis)?;

    // `[tddft] xc` is the functional the reference SCF was converged with
    // (`try_run()` routes it into `RhfConfig::xc`), and it selects BOTH the
    // exact-exchange fraction and the f_xc kernel inside `run_tddft`. The
    // kernel grid is the SCF's own main grid, so a `[dft] grid_prune` setting
    // reaches the response too. `[tddft] c_hf` overrides only the exact-
    // exchange fraction (refused by `run_tddft` without a functional).
    let config = TddftConfig {
        n_roots: cfg.tddft.n_roots,
        method: tddft_method,
        // `[memory] budget_gb` now reaches the dense (ia,jb) matrices; this
        // parameter used to be `_budget_bytes`, accepted and dropped.
        memory_budget_bytes: budget_bytes,
        xc: cfg.tddft.xc.clone(),
        grid: Some(ferric_scf::ks_gradient::KsGradGrids::from_config(rhf_config).main),
        c_hf_override: cfg.tddft.c_hf,
        solver: cfg.tddft.solver().map_err(CliError::msg)?,
        davidson: ferric_tddft::davidson::DavidsonSettings::default(),
        spin: cfg.tddft.spin().map_err(CliError::msg)?,
        // The CLI runs the reference's own response; the Hartree-only
        // (direct RPA) kernel is a Python-API option.
        kernel: ferric_tddft::ResponseKernel::Full,
        // `[pcm]`: the reference SCF ran with `rhf_config.pcm`; the response
        // takes the same ground-state model plus the response dielectric.
        pcm: rhf_config
            .pcm
            .clone()
            .map(|p| cfg.tddft_pcm(p))
            .transpose()
            .map_err(CliError::msg)?,
        // The atom-resolved character is a Python-side descriptor: the CLI
        // prints energies, oscillator strengths and `<S^2>`, and has no
        // output row for an (n_roots, n_atoms) table.
        atom_character: Vec::new(),
    };
    if let Some(p) = config.pcm.as_ref() {
        println!(
            "TDDFT IEF-PCM response: {}, ground state eps = {}, response eps = {}",
            p.solvation.name(),
            p.pcm.epsilon,
            p.response_epsilon()
        );
    }
    if let Some((xc, grid)) = config.xc.as_deref().zip(config.grid.as_ref()) {
        println!("{}", tddft_grid_line(xc, grid, cfg.dft.sets_any_grid_key()));
    }

    let r = ferric_tddft::run_tddft_on(&dfbs, result, &config)
        .map_err(|e| CliError::msg(format!("TDDFT failed: {e}")))?;
    let ha_to_ev = 27.211_386_245_988;
    println!(
        "{:?} — {} {} roots ({}, f_xc kernel: {}, solver: {}):",
        tddft_method,
        config.n_roots,
        r.spin
            .map_or("unrestricted (spin-conserving)", |s| s.name()),
        tddft_exchange_label(&r),
        if r.fxc_included {
            "included"
        } else {
            "none (HF reference)"
        },
        r.solver.name()
    );
    if r.reference == ferric_scf::Spin::Unrestricted {
        println!("  reference <S^2> = {:.6}", r.s2_reference);
    }
    // What the response declared, so a launcher sizing several jobs has the
    // number without parsing the plan's own stderr audit line. It is the
    // response's own tensors only; the real process peak is larger (see the
    // TDDFT page).
    println!(
        "  declared memory peak {:.3} GB of {:.3} GB budget ({})",
        r.memory.projected_peak_gb(),
        r.memory.budget_gb(),
        if r.memory.budget_explicit {
            "[memory] budget_gb"
        } else {
            "resolved default"
        }
    );
    println!(
        "  {:>5}  {:>12}  {:>10}  {:>10}  {:>8}  {:>10}",
        "Root", "Energy (Ha)", "eV", "f", "<S^2>", "residual"
    );
    for (i, (((&e, &f), &s2), &res)) in r
        .excitation_energies
        .iter()
        .zip(&r.oscillator_strengths)
        .zip(&r.s2)
        .zip(&r.residuals)
        .enumerate()
    {
        println!(
            "  {:>5}  {:>12.6}  {:>10.4}  {:>10.6}  {:>8.4}  {:>10.2e}",
            i + 1,
            e,
            e * ha_to_ev,
            f,
            s2,
            res
        );
    }
    print_and_note_certificate(&ferric_tddft::certificate::tddft_certificate(
        scf_cert,
        auxbasis_name,
        &config,
        &r,
        cfg.dft.sets_any_grid_key(),
    ));
    Ok(())
}
