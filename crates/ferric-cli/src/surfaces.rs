//! Gradient surfaces of the correlated methods, shared by the geometry and
//! frequency runs, and the configurations their gradients use.

use crate::config;
use crate::config::Config;
use crate::error::CliError;
use crate::methods::{GeometryRun, GradientSurface};
use crate::mp2::correlation_aux_set;
use crate::optimize::{rimp2_gradient_scf_jk, rpa_gradient_setup};
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::attenuated::AttenuatedMp2Config;
use ferric_mp2::oo_rimp2::OoRiMp2Config;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::scs::{ScsMp2Config, ScsMp2TerfcConfig};

/// The RHF + dRPA gradient surface, on the route of its optimization.
pub(crate) fn pdep_rpa_surface(
    run: GeometryRun<'_>,
) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        cfg,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let (aux_bs, rpa_cfg, gradient, fallback) =
        rpa_gradient_setup(cfg, mol, bs, op, rhf_config, budget_bytes)?;
    let label = gradient.method.certificate_label_with(fallback.as_deref());
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        ferric_rpa::gradient::total_rpa_gradient_by(
            m,
            bs,
            &aux_bs,
            op,
            &rpa_cfg,
            gradient.clone(),
            warm,
        )
    });
    Ok((surface, label))
}

/// The RI-MP2 gradient surface, on the reference and settings of its
/// optimization.
pub(crate) fn rimp2_surface(
    run: GeometryRun<'_>,
) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let mp2_config = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    // An open shell runs on a UHF reference with the
    // unrestricted gradient, as in `run_optimize_rimp2`.
    let gradient_on = if mol.multiplicity > 1 {
        ferric_mp2::u_rimp2_gradient::total_u_rimp2_gradient_on
    } else {
        ferric_mp2::gradient::total_rimp2_gradient_on
    };
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        gradient_on(
            m,
            bs,
            &aux_bs,
            op,
            &mp2_config,
            rhf_config.external_potential.as_ref(),
            &scf_jk,
            warm,
        )
    });
    Ok((surface, label))
}

/// The SCS-MP2 gradient surface, on the reference and settings of its
/// optimization.
pub(crate) fn scs_mp2_surface(
    run: GeometryRun<'_>,
) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let scs_config = scs_mp2_config(cfg, mol, budget_bytes);
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    // An open shell runs on a UHF reference with the unrestricted gradient,
    // as in `run_optimize_scs_mp2`.
    let gradient_on = if mol.multiplicity > 1 {
        ferric_mp2::u_rimp2_gradient::total_u_scs_mp2_gradient_on
    } else {
        ferric_mp2::gradient::total_scs_mp2_gradient_on
    };
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        gradient_on(
            m,
            bs,
            &aux_bs,
            &scs_config,
            rhf_config.external_potential.as_ref(),
            &scf_jk,
            warm,
        )
    });
    Ok((surface, label))
}

/// The attenuated RI-MP2 gradient surface, on the reference and settings of its
/// optimization.
pub(crate) fn att_rimp2_surface(
    run: GeometryRun<'_>,
) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let att_config = att_rimp2_gradient_config(cfg, mol, budget_bytes);
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    if let Some((terfc_op, ri)) = att_rimp2_terfc_gradient(cfg, mol, bs, budget_bytes)? {
        // terfc: an open shell runs on a UHF reference with the
        // unrestricted gradient, as in `run_optimize_att_rimp2`.
        let gradient_on = if mol.multiplicity > 1 {
            ferric_mp2::att_rimp2_gradient::total_u_terfc_rimp2_gradient_on
        } else {
            ferric_mp2::att_rimp2_gradient::total_terfc_rimp2_gradient_on
        };
        let surface: GradientSurface<'_> = Box::new(move |m, warm| {
            gradient_on(
                m,
                bs,
                &aux_bs,
                terfc_op,
                &ri,
                rhf_config.external_potential.as_ref(),
                &scf_jk,
                warm,
            )
        });
        Ok((surface, label))
    } else {
        // An open shell runs on a UHF reference with the unrestricted gradient,
        // as in `run_optimize_att_rimp2`.
        let gradient_on = if mol.multiplicity > 1 {
            ferric_mp2::att_rimp2_gradient::total_u_att_rimp2_gradient_on
        } else {
            ferric_mp2::att_rimp2_gradient::total_att_rimp2_gradient_on
        };
        let surface: GradientSurface<'_> = Box::new(move |m, warm| {
            gradient_on(
                m,
                bs,
                &aux_bs,
                &att_config,
                rhf_config.external_potential.as_ref(),
                &scf_jk,
                warm,
            )
        });
        Ok((surface, label))
    }
}

/// The SCS-MP2(2terfc) gradient surface, on the reference and settings of its
/// optimization.
pub(crate) fn scs_mp2_2terfc_surface(
    run: GeometryRun<'_>,
) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        method,
        cfg,
        mol,
        bs,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let scs_config = scs_2terfc_config(cfg, mol, bs, budget_bytes)?;
    let scf_jk = rimp2_gradient_scf_jk(method, rhf_config).map_err(CliError::msg)?;
    let label = ferric_mp2::optimize::rimp2_gradient_label(&scf_jk);
    // An open shell runs on a UHF reference with the unrestricted gradient,
    // as in `run_optimize_scs_mp2_2terfc`.
    let gradient_on = if mol.multiplicity > 1 {
        ferric_mp2::scs_2terfc_gradient::total_u_scs_mp2_2terfc_gradient_on
    } else {
        ferric_mp2::scs_2terfc_gradient::total_scs_mp2_2terfc_gradient_on
    };
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        gradient_on(
            m,
            bs,
            &aux_bs,
            &scs_config,
            rhf_config.external_potential.as_ref(),
            &scf_jk,
            warm,
        )
    });
    Ok((surface, label))
}

/// The OO-RI-MP2 gradient surface, on the reference and settings of its
/// optimization.
pub(crate) fn oo_rimp2_surface(
    run: GeometryRun<'_>,
) -> Result<(GradientSurface<'_>, String), CliError> {
    let GeometryRun {
        cfg,
        mol,
        bs,
        op,
        rhf_config,
        budget_bytes,
        ..
    } = run;
    let aux_bs = correlation_aux_set(&cfg.mp2.auxbasis, bs, mol)?;
    let oo_config = oo_rimp2_config(cfg, mol, budget_bytes);
    ferric_mp2::optimize::check_oo_rimp2_surface(rhf_config, &oo_config).map_err(CliError::msg)?;
    let geometry_rhf = rhf_config.for_geometry_task();
    let label = ferric_mp2::optimize::oo_rimp2_gradient_label(rhf_config);
    let surface: GradientSurface<'_> = Box::new(move |m, warm| {
        ferric_mp2::optimize::oo_rimp2_energy_gradient(
            m,
            bs,
            &aux_bs,
            op,
            &geometry_rhf,
            &oo_config,
            warm,
        )
    });
    Ok((surface, label))
}

/// The terfc operator and RI-MP2 configuration of an att-rimp2 optimize or
/// frequency run with `att_operator = "terfc"` (the operator of the energy
/// run, `r0` from `[mp2] att_r0` or the basis default, `att_omega` when
/// decoupled), or `None` for the default erfc operator.
pub(crate) fn att_rimp2_terfc_gradient(
    cfg: &Config,
    mol: &Molecule,
    bs: &BasisSet,
    budget_bytes: Option<usize>,
) -> Result<Option<(Operator, RiMp2Config)>, CliError> {
    let terfc = cfg
        .mp2
        .att_rimp2_op()
        .map(|o| o == config::AttRimp2Op::Terfc)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    if !terfc {
        return Ok(None);
    }
    if let Some(note) = cfg
        .mp2
        .att_terfc_r0(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?
        .note
    {
        println!("{note}");
    }
    let op = cfg
        .mp2
        .att_rimp2_operator(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    let ri = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    Ok(Some((op, ri)))
}

/// The `[mp2]` attenuated RI-MP2 configuration of the optimize and frequency
/// runs: the erfc ω of the energy run (`omega`, Å⁻¹, default 0.420), its
/// frozen core and the memory budget. `[local]` is refused before this by
/// `Config::validate_task_compat`; `att_operator = "terfc"` takes
/// [`att_rimp2_terfc_gradient`] instead.
pub(crate) fn att_rimp2_gradient_config(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> AttenuatedMp2Config {
    AttenuatedMp2Config {
        omega: cfg.mp2.omega_per_angstrom() * ferric_core::units::BOHR_INV_PER_ANG_INV,
        scaling: 1.0,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        screen_thresh: None,
        memory_budget_bytes: budget_bytes,
    }
}

/// The `[mp2]` SCS-MP2(2terfc) configuration of the energy, optimize and
/// frequency runs: r0(1)/r0(2) in Å in the TOML (the Python convention),
/// Bohr in the library, resolved for the basis by
/// `ferric_mp2::terfc_r0::resolve_scs_2terfc` (its note, if any, is printed),
/// with `c_os`/`c_ss`, the frozen core and the memory budget. Exits 1 on a
/// bad value or `r0_nonbonded <= r0_bonded`.
pub(crate) fn scs_2terfc_config(
    cfg: &Config,
    mol: &Molecule,
    bs: &BasisSet,
    budget_bytes: Option<usize>,
) -> Result<ScsMp2TerfcConfig, CliError> {
    const ANG2BOHR: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
    let params = ferric_mp2::terfc_r0::resolve_scs_2terfc(
        &bs.name,
        cfg.mp2.r0_bonded,
        cfg.mp2.r0_nonbonded,
        cfg.mp2.c_os,
        cfg.mp2.c_ss,
    )
    .map_err(|e| CliError::verbatim(format!("config error: [mp2] {e}")))?;
    if let Some(note) = &params.note {
        println!("{note}");
    }
    let scs_config = ScsMp2TerfcConfig {
        r0_bonded: params.r0_bonded_angstrom * ANG2BOHR,
        r0_nonbonded: params.r0_nonbonded_angstrom * ANG2BOHR,
        c_os: params.c_os,
        c_ss: params.c_ss,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
    };
    if scs_config.r0_nonbonded <= scs_config.r0_bonded {
        return Err(CliError::msg(
            "[mp2] r0_nonbonded must be > r0_bonded".to_string(),
        ));
    }
    Ok(scs_config)
}

/// The `[mp2]` SCS-MP2 configuration of the energy and optimize runs.
pub(crate) fn scs_mp2_config(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> ScsMp2Config {
    let d = ScsMp2Config::default();
    ScsMp2Config {
        c_os: cfg.mp2.c_os.unwrap_or(d.c_os),
        c_ss: cfg.mp2.c_ss.unwrap_or(d.c_ss),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
    }
}

/// The `[mp2] oo_*` OO-RI-MP2 configuration of the optimize and frequency runs.
pub(crate) fn oo_rimp2_config(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> OoRiMp2Config {
    let d = OoRiMp2Config::default();
    OoRiMp2Config {
        max_iter: cfg.mp2.oo_max_iter.unwrap_or(d.max_iter),
        grad_conv: cfg.mp2.oo_grad_conv.unwrap_or(d.grad_conv),
        level_shift: cfg.mp2.oo_level_shift.unwrap_or(d.level_shift),
        diis_size: cfg.mp2.oo_diis_size.unwrap_or(d.diis_size),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        verbose: cfg.scf.verbose,
        ..d
    }
}
