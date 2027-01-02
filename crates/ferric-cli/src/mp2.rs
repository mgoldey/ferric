//! MP2-family runs: RI-MP2, MP3, orbital-optimized, attenuated, spin-scaled,
//! Laplace, CDD and MP2-V, with their auxiliary basis.

use crate::cc::require_restricted;
use crate::config::Config;
use crate::error::CliError;
use crate::local_report::{
    lambda_boys_line, lmp2_certificate, lmp2_local_json_with_vs, lmp2_timings_json, local_json,
    local_reference_lines, model_label, print_lmp2_certificate, LocalPrint,
};
use crate::scf::print_certificate;
use crate::surfaces::{scs_2terfc_config, scs_mp2_config};
use crate::{config, f12};
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_mp2::att_vv10::{
    att_mp2_vv10_on, u_att_mp2_vv10_on, AttVv10Attenuator, AttVv10SpinComponents,
};
use ferric_mp2::attenuated::{attenuated_ri_mp2_on, AttenuatedMp2Config};
use ferric_mp2::laplace::{
    laplace_ri_mp2_on, laplace_sos_mp2_on, SosFormulation, SosMp2Config, DEFAULT_SOS_C_OS,
};
use ferric_mp2::mp3::mp3_energy_on;
use ferric_mp2::oo_rimp2::{oo_ri_mp2_on, OoRiMp2Config};
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::scs::{scs_mp2_2terfc_on, scs_mp2_on};
use ferric_scf::{PreparedAux, PreparedSystem};

/// `method.kind = "rimp2"` with `[local] scheme = "amplitude-threshold"`:
/// amplitude-threshold local MP2 (`ferric_mp2::lmp2_amplitude`, WSHG23
/// single-threshold; closed-shell), or with `integral_direct = true` the
/// integral-direct local MP2 (`ferric_mp2::lmp2_direct`), which never forms
/// the global 3-index tensor and prints every locality map it used.
///
/// ε = 0 reproduces the exact RI-MP2 (library anchor <= 1e-9); a finite ε
/// carries a one-sided, ~linear-in-ε truncation error. The canonical RI-MP2
/// reference and the error against it are printed only with `[local]
/// reference = true` (OPT-IN: it is a full N^5 canonical RI-MP2 over the
/// global 3-index tensor -- the object the integral-direct path exists to
/// avoid). The direct path is described in
/// `book/src/13-local-mp2/02-integral-direct.md`.
///
/// `op` is the correlation operator: the system's Coulomb operator for
/// `rimp2`, the attenuated one for `att-rimp2` (`run_att_rimp2_local`).
#[allow(clippy::too_many_arguments)]
fn run_rimp2_local(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    model: &config::LocalModel,
    op: Operator,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let mol = sys.mol();
    use ferric_mp2::lmp2_amplitude::amplitude_lmp2_on;
    use ferric_mp2::lmp2_direct::amplitude_lmp2_direct_on;
    require_restricted(result, "rimp2")?;
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let eps = model.eps[0];
    let want_ref = model.reference;
    let (lcfg, dcfg) = model.rimp2_configs(cfg.mp2.frozen_core.resolve(mol), budget_bytes);
    let (r, maps) = match (&model.direct, &dcfg) {
        (Some(d), Some(dc)) => {
            let (r, st) = amplitude_lmp2_direct_on(&dfbs, op, result, &lcfg, dc)?;
            (r, Some((d, st)))
        }
        _ => (amplitude_lmp2_on(&dfbs, op, result, &lcfg)?, None),
    };
    let cert = lmp2_certificate(&lcfg, dcfg.as_ref(), &r, &maps, mol, bs, &op);
    let local = LocalPrint {
        eps,
        maps: model.maps(),
        keep_fraction: r.keep_fraction,
        integral_direct: model.direct.is_some(),
    };
    println!("{}", model_label("MP2", Some(&local)));
    print_lmp2_certificate(&cert);
    println!(
        "  occupied localization = {}",
        lambda_boys_line(&r.lambda_boys)
    );
    println!("  basis / aux           = {} / {aux_name}", bs.name);
    if cfg.method.kind == "att-rimp2" {
        // Name the correlation operator: a local number from the attenuated
        // MP2 must not read like the Coulomb one. Bohr units, as the operator
        // carries them (r0 in `distance`, omega in Bohr^-1).
        println!(
            "  correlation operator  = {:?} (r0 = {:.4} Bohr, omega = {:.5} Bohr^-1, \
             r0*omega = {:.4}); SCF reference is full Coulomb",
            op.kind,
            op.distance,
            op.omega,
            op.distance * op.omega
        );
    }
    if let Some((d, _)) = &maps {
        println!(
            "  locality maps         = r_aux {} Bohr, r_virt {} Bohr, ao_tail {:.0e}, \
             schwarz_skip {:.0e}, eri3_pass {}, batch_merge {}, gate_cal {}, virt_schwarz_kappa {}, \
             pair_skip {}, exact_gate {}",
            d.aux_radius,
            d.virt_radius,
            d.ao_tail,
            d.schwarz_skip,
            d.eri3_pass.as_config_str(),
            d.batch_merge,
            d.gate_cal.map_or("off".to_string(), |c| format!("{c}")),
            d.virt_schwarz_kappa
                .map_or("off".to_string(), |k| format!("{k}")),
            d.pair_skip.as_config_str(),
            d.exact_gate,
        );
    }
    println!(
        "  Fock screen           = {}",
        model
            .fock_screen
            .map_or("off (plain amplitude mask)".to_string(), |k| format!(
                "kappa {k} (in-core and integral-direct default)"
            ))
    );
    println!("  RHF energy            = {:.10} Ha", result.energy);
    println!("  E_corr(local MP2)     = {:.10} Ha", r.e_corr);
    let e_ref = want_ref.then_some(r.e_corr_canonical_ri);
    let (err_label, err_note) = if maps.is_some() {
        ("total error", "eps truncation + locality maps")
    } else {
        ("threshold error", "one-sided; ~linear in eps")
    };
    for line in local_reference_lines(r.e_corr, e_ref, "E_corr(canonical RI)", err_label, err_note)
    {
        println!("{line}");
    }
    println!("  total energy          = {:.10} Ha", r.e_total);
    let mut unified = ferric_mp2::certificate::local_rimp2_certificate(&cert, scf_cert);
    if op.kind != ferric_integrals::operator::OperatorKind::Coulomb {
        unified =
            unified.with_approximation("operator", ferric_scf::certificate::operator_label(&op));
    }
    match &maps {
        None => println!(
            "  keep {:.4}  pairs {:.3}  dom(mean/max) {:.1}/{}  cg {}",
            r.keep_fraction, r.pair_fraction, r.dom_mean, r.dom_max, r.cg_iterations
        ),
        Some((_, st)) => {
            println!(
                "  keep {:.4}  pairs {:.3}  gated {}  dom(mean/max) {:.1}/{}  \
                 cand(mean/max) {:.1}/{}  cg {}",
                r.keep_fraction,
                r.pair_fraction,
                r.n_pairs_gated,
                r.dom_mean,
                r.dom_max,
                st.virt_cand_mean,
                st.virt_cand_max,
                r.cg_iterations
            );
            println!(
                "  strips rows {:.0}/{} cols {:.0}/{}  eri3 {:.1}M evald / {:.1}M skipped  \
                 t spaces/loc/maps/eri3/metric/pairs/solve \
                 {:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{:.2} s",
                st.strip_rows_mean,
                st.strip_rows_max,
                st.strip_cols_mean,
                st.strip_cols_max,
                st.n_eri3_shell_triples as f64 / 1e6,
                st.n_eri3_skipped as f64 / 1e6,
                r.timings.t_spaces_s,
                st.t_loc_s,
                st.t_maps_s,
                st.t_eri3_s,
                st.t_metric_s,
                st.t_pairs_s,
                r.timings.t_solve_s,
            );
        }
    }
    let unified = print_certificate(&unified);
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            cfg.method.kind.as_str(),
            r.e_total,
            serde_json::json!({
                "e_corr": r.e_corr,
                // null when the opt-in reference was not computed
                "e_corr_canonical_ri": e_ref,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": lmp2_local_json_with_vs(&local, &cert, &r),
                "timings": lmp2_timings_json(&r.timings, maps.as_ref().map(|(_, st)| st)),
                "certificate": unified,
            }),
        );
    }
    Ok(())
}

/// `"rimp2" => { ... }` match arm.
pub(crate) fn run_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let model = cfg.local_model().map_err(CliError::msg)?;
    if let Some(model) = model {
        run_rimp2_local(cfg, sys, bs, &model, op, result, budget_bytes, scf_cert)?;
        return Ok(());
    }
    // An open-shell molecule arrives with a UHF or ROHF reference (see
    // `solve_open_shell_reference`) and takes the unrestricted RI-MP2.
    let fit = cfg.ri_fit().map_err(CliError::msg)?;
    if result.spin != ferric_scf::result::Spin::Restricted {
        if !fit.is_coulomb() {
            return Err(CliError::msg(
                "[ri] on rimp2 is closed-shell (RHF reference) only".to_string(),
            ));
        }
        run_u_rimp2(cfg, sys, bs, result, budget_bytes, scf_cert)?;
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let mp2_config = rimp2_config(cfg, mol, budget_bytes);
    let (mp2_result, mpi_share) = rimp2_energy_stage(&dfbs, result, &fit, &mp2_config)?;
    println!("{}", model_label("RI-MP2", None));
    if !fit.is_coulomb() {
        println!("  RI fit     = {}", fit.label());
    }
    println!(
        "RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    // A wall time is uninterpretable unless the iteration count is printed
    // beside it. The reference is converged (`converged_reference`).
    println!("  SCF iters  = {}", result.iterations);
    println!("  MP2 corr   = {:.10} Hartree", mp2_result.mp2_corr);
    println!("  Total      = {:.10} Hartree", mp2_result.total_energy);
    let f12_out = f12::run_if_requested(cfg, mol, bs, result, mp2_config.frozen_core)?;
    if let Some(o) = &f12_out {
        o.print(mp2_result.mp2_corr, mp2_result.total_energy);
    }
    let cert = ferric_mp2::certificate::with_rimp2_envelope(
        {
            let c = ferric_mp2::certificate::rimp2_certificate(
                scf_cert,
                aux_name,
                &mp2_config,
                &op,
                &mp2_result.precision,
            );
            if fit.is_coulomb() {
                c
            } else {
                c.with_approximation("omega-ri-fit", fit.label())
            }
        },
        scf_cert,
        mol,
        bs,
        &aux_bs,
    );
    let cert = f12::certify(cert, f12_out.as_ref());
    let cert = print_certificate(&cert);
    if let Some(rl) = ferric_scf::runlog::log() {
        // The ANSWER, not the SCF reference `run_end` carries.
        let f12_e = f12_out.as_ref().map_or(0.0, |o| o.result.total());
        rl.result(
            "rimp2",
            mp2_result.total_energy + f12_e,
            serde_json::json!({
                "e_corr": mp2_result.mp2_corr + f12_e,
                "e_mp2_corr": mp2_result.mp2_corr,
                "f12": f12_out.as_ref().map(f12::F12Outcome::to_json),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": local_json(None),
                "precision": mp2_result.precision.to_json(),
                "timings": serde_json::Value::Null,
                "certificate": cert,
                "mpi": mpi_share,
            }),
        );
    }
    Ok(())
}

/// The closed-shell RI-MP2 energy of `kind = "rimp2"`, distributed over the
/// MPI ranks when there are several (`ferric_mp2::mpi_rimp2::run_mpi_ri_mp2`:
/// each rank fills and transforms its own aux shells and owns a share of the
/// pair energies; every rank returns the same energy). The Coulomb fit
/// with a config the distributed path implements; anything else (omega-RI,
/// kappa) runs the serial stage on every rank, which is replicated but
/// correct. Also returns the run-log `mpi` record: `null` for the serial
/// stage, else the rank count and this rank's share.
fn rimp2_energy_stage(
    dfbs: &ferric_scf::PreparedAux<'_>,
    result: &ferric_scf::result::ScfResult,
    fit: &ferric_mo::omega_ri::RiFit,
    mp2_config: &RiMp2Config,
) -> Result<(ferric_mp2::rimp2::RiMp2Result, serde_json::Value), CliError> {
    let ctx = ParallelContext::new();
    if !rimp2_runs_distributed(&ctx, fit, mp2_config) {
        let r = ferric_mp2::rimp2::ri_mp2_fitted_on(dfbs, result, fit, mp2_config)?;
        return Ok((r, serde_json::Value::Null));
    }
    dfbs.check_restricted_reference(result)?;
    let sys = dfbs.system();
    let r = ferric_mp2::mpi_rimp2::run_mpi_ri_mp2(
        &ctx,
        sys.mol(),
        sys.basis(),
        dfbs.basis(),
        sys.op(),
        result,
        mp2_config,
    )?;
    let share = serde_json::json!({
        "ranks": ctx.size,
        "distributed": r.distributed,
        "aux_shells": [r.aux_shells.0, r.aux_shells.1],
        "occupied": [r.occ_rows.0, r.occ_rows.1],
    });
    Ok((
        ferric_mp2::rimp2::RiMp2Result {
            mp2_corr: r.mp2_corr,
            total_energy: r.total_energy,
            precision: r.precision,
        },
        share,
    ))
}

/// The closed-shell `kind = "rimp2"` energy stage's [`RiMp2Config`].
pub(crate) fn rimp2_config(
    cfg: &Config,
    mol: &Molecule,
    budget_bytes: Option<usize>,
) -> RiMp2Config {
    RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        kappa: cfg.mp2.kappa,
        ..Default::default()
    }
}

/// Whether [`rimp2_energy_stage`] takes the distributed RI-MP2 (several MPI
/// ranks, the Coulomb fit, a config it implements) rather than the serial
/// stage. The two admit the MO side differently: the distributed stage
/// charges each rank's panels and falls back to the serial need only when
/// they do not fit.
pub(crate) fn rimp2_runs_distributed(
    ctx: &ParallelContext,
    fit: &ferric_mo::omega_ri::RiFit,
    mp2_config: &RiMp2Config,
) -> bool {
    ctx.reduces() && fit.is_coulomb() && ferric_mp2::mpi_rimp2::mpi_ri_mp2_supports(mp2_config)
}

/// `method.kind = "rimp2"` on an open-shell molecule: unrestricted RI-MP2
/// (`ferric_mp2::u_rimp2::u_ri_mp2`, the UMP2 of PySCF's `mp.MP2(uhf)`) on
/// the UHF reference. Validated against PySCF UMP2 on OH/cc-pVDZ
/// (`u_rimp2_oh_cc_pvdz_matches_pyscf`) and against closed-shell RI-MP2 in
/// the closed-shell limit. `[mp2] reference = "rohf"` supplies a ROHF
/// reference, which `u_ri_mp2` semi-canonicalizes per spin; its singles energy
/// is printed apart from the doubles and is part of the total.
///
/// `[mp2] kappa` is refused with the input (`key_table`): the regularizer is
/// implemented for the closed-shell kernel only.
fn run_u_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let mp2_config = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let r = ferric_mp2::u_rimp2::u_ri_mp2_on(&dfbs, result, &mp2_config)?;
    // Same layout as the closed-shell printout (the "MP2 corr" / "Total"
    // labels are what downstream parsers read), with the reference named and
    // the three spin blocks shown.
    println!("{}", model_label("U-RI-MP2", None));
    println!(
        "U-RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  mult       = {}", mol.multiplicity);
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  SCF iters  = {}", result.iterations);
    println!("  E(aa)      = {:.10} Hartree", r.components.e_aa);
    println!("  E(bb)      = {:.10} Hartree", r.components.e_bb);
    println!("  E(ab)      = {:.10} Hartree", r.components.e_ab);
    println!("  MP2 corr   = {:.10} Hartree", r.mp2_corr);
    if let Some(s) = r.e_singles {
        println!("  E(singles) = {:.10} Hartree", s.total());
    }
    println!("  Total      = {:.10} Hartree", r.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::with_rimp2_envelope(
        ferric_mp2::certificate::rimp2_certificate(
            scf_cert,
            aux_name,
            &mp2_config,
            &op,
            &r.precision,
        ),
        scf_cert,
        mol,
        bs,
        &aux_bs,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "rimp2",
            r.total_energy,
            serde_json::json!({
                "reference": reference_name(result),
                "e_corr": r.mp2_corr,
                "e_singles": r.e_singles.map(|s| s.total()),
                "e_aa": r.components.e_aa,
                "e_bb": r.components.e_bb,
                "e_ab": r.components.e_ab,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "local": local_json(None),
                "precision": r.precision.to_json(),
                "timings": serde_json::Value::Null,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "mp3"`. Extracted verbatim from the former `main()`
/// `"mp3" => { ... }` match arm.
pub(crate) fn run_mp3(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    // An open-shell molecule arrives with a UHF reference (see
    // `solve_open_shell_reference`) and takes the spin-blocked U-MP3.
    if result.spin != ferric_scf::result::Spin::Restricted {
        return run_u_mp3(cfg, sys, bs, result, budget_bytes, scf_cert);
    }
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let mp3_result = mp3_energy_on(
        &dfbs,
        result,
        cfg.mp2.frozen_core.resolve(mol),
        budget_bytes,
    )?;
    println!(
        "MP3/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", mp3_result.e_hf);
    println!("  MP2 corr   = {:.10} Hartree", mp3_result.e_mp2);
    println!("  MP3 corr   = {:.10} Hartree", mp3_result.e_mp3);
    println!("  Total corr = {:.10} Hartree", mp3_result.e_corr);
    println!("  Total      = {:.10} Hartree", mp3_result.e_total);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::mp3_certificate(
            scf_cert,
            aux_name,
            cfg.mp2.frozen_core.resolve(mol),
            &op,
        ),
        "MP3",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        // MP3 carries BOTH orders separately, not just their sum: the MP2->MP3
        // step is the thing a reader checks for convergence of the series, and
        // a combined `e_corr` hides whether MP3 corrected or overcorrected.
        rl.result(
            "mp3",
            mp3_result.e_total,
            serde_json::json!({
                "e_corr": mp3_result.e_corr,
                "e_mp2": mp3_result.e_mp2,
                "e_mp3": mp3_result.e_mp3,
                "e_scf_reference": mp3_result.e_hf,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "mp3"` on an open-shell molecule: the RI spin-blocked U-MP3
/// ([`ferric_mp2::u_mp3::u_mp3_on`]) on the UHF reference, the same library
/// call as Python `run_mp3` at multiplicity > 1. The reference guard
/// (converged UHF, not ROHF or Kohn-Sham orbitals) is the entry's.
fn run_u_mp3(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let fc = cfg.mp2.frozen_core.resolve(mol);
    let r = ferric_mp2::u_mp3::u_mp3_on(
        &dfbs,
        result,
        &ferric_mp2::u_mp3::UMp3Config {
            frozen_core: fc,
            memory_budget_bytes: budget_bytes,
        },
    )?;
    println!(
        "U-MP3/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  mult       = {}", mol.multiplicity);
    println!("  UHF energy = {:.10} Hartree", r.e_ref);
    println!("  MP2 corr   = {:.10} Hartree", r.e2.total());
    println!("  MP3 corr   = {:.10} Hartree", r.e3.total());
    println!("  Total corr = {:.10} Hartree", r.e_corr());
    println!("  Total      = {:.10} Hartree", r.e_total);
    let cert = print_certificate(&ferric_mp2::certificate::mp3_certificate(
        scf_cert, &aux_name, fc, &op,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        let channels = |c: &ferric_mp2::u_mp3::UMp3Channels| serde_json::json!({ "aa": c.aa, "bb": c.bb, "ab": c.ab });
        rl.result(
            "mp3",
            r.e_total,
            serde_json::json!({
                "reference": "UHF",
                "e_corr": r.e_corr(),
                "e_mp2": r.e2.total(),
                "e_mp3": r.e3.total(),
                "e2_channels": channels(&r.e2),
                "e3_channels": channels(&r.e3),
                "e_scf_reference": r.e_ref,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "oo-rimp2"`. Extracted verbatim from the former `main()`
/// `"oo-rimp2" => { ... }` match arm.
pub(crate) fn run_oo_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    // An open-shell molecule arrives with a UHF reference (see
    // `solve_open_shell_reference`) and takes the unrestricted OO-RI-MP2.
    if result.spin != ferric_scf::result::Spin::Restricted {
        run_u_oo_rimp2(cfg, sys, bs, result, budget_bytes, ext, scf_cert)?;
        return Ok(());
    }
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    // `[mp2] oo_*` override the orbital-rotation loop; unset keys keep the
    // library default (the same values the Python `run_oo_rimp2` defaults to).
    let d = OoRiMp2Config::default();
    let oo_config = OoRiMp2Config {
        max_iter: cfg.mp2.oo_max_iter.unwrap_or(d.max_iter),
        grad_conv: cfg.mp2.oo_grad_conv.unwrap_or(d.grad_conv),
        level_shift: cfg.mp2.oo_level_shift.unwrap_or(d.level_shift),
        diis_size: cfg.mp2.oo_diis_size.unwrap_or(d.diis_size),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        verbose: cfg.scf.verbose,
        ..d
    };
    let oo_result = oo_ri_mp2_on(&dfbs, result, &oo_config, ext)?;
    println!(
        "OO-RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  converged  = {}", oo_result.converged);
    println!("  iterations = {}", oo_result.iterations);
    println!("  grad_norm  = {:.2e}", oo_result.grad_norm);
    println!("  HF energy  = {:.10} Hartree", oo_result.hf_energy);
    println!("  MP2 corr   = {:.10} Hartree", oo_result.mp2_corr);
    println!("  Total      = {:.10} Hartree", oo_result.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::oo_rimp2_certificate(
        scf_cert,
        &aux_name,
        oo_config.frozen_core,
        &op,
        oo_result.converged,
        oo_result.iterations,
        oo_result.grad_norm,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "oo-rimp2",
            oo_result.total_energy,
            serde_json::json!({
                "e_corr": oo_result.mp2_corr,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "oo_converged": oo_result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "oo-rimp2"` on an open-shell molecule: unrestricted
/// orbital-optimized RI-MP2 (`ferric_mp2::u_oo_rimp2::u_oo_ri_mp2`,
/// Bozkaya 2013) starting from the UHF reference. Its analytic orbital
/// gradient is validated against a PySCF finite-difference reference
/// (testdata/reference/oh_cc-pvdz_u-oomp2-fd.json), and it reduces to the
/// closed-shell OO-RI-MP2 on H2.
fn run_u_oo_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    ext: Option<&ferric_core::external_potential::ExternalPotential>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    // Same `[mp2] oo_*` overrides as the closed-shell path.
    let d = ferric_mp2::u_oo_rimp2::UOoRiMp2Config::default();
    let oo_config = ferric_mp2::u_oo_rimp2::UOoRiMp2Config {
        max_iter: cfg.mp2.oo_max_iter.unwrap_or(d.max_iter),
        grad_conv: cfg.mp2.oo_grad_conv.unwrap_or(d.grad_conv),
        level_shift: cfg.mp2.oo_level_shift.unwrap_or(d.level_shift),
        diis_size: cfg.mp2.oo_diis_size.unwrap_or(d.diis_size),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        verbose: cfg.scf.verbose,
        ..d
    };
    let oo_result = ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_on(&dfbs, result, &oo_config, ext)?;
    // Same layout as the closed-shell printout; "HF energy" is the UHF
    // reference.
    println!(
        "U-OO-RI-MP2/{} (aux: {}) on {}",
        bs.name, aux_name, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  mult       = {}", mol.multiplicity);
    println!("  converged  = {}", oo_result.converged);
    println!("  iterations = {}", oo_result.iterations);
    println!("  grad_norm  = {:.2e}", oo_result.grad_norm);
    println!("  HF energy  = {:.10} Hartree", oo_result.hf_energy);
    println!("  MP2 corr   = {:.10} Hartree", oo_result.mp2_corr);
    println!("  Total      = {:.10} Hartree", oo_result.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::oo_rimp2_certificate(
        scf_cert,
        &aux_name,
        oo_config.frozen_core,
        &op,
        oo_result.converged,
        oo_result.iterations,
        oo_result.grad_norm,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "oo-rimp2",
            oo_result.total_energy,
            serde_json::json!({
                "reference": "UHF",
                "e_corr": oo_result.mp2_corr,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "oo_converged": oo_result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `[local]` on att-rimp2: the amplitude-threshold local MP2 of the
/// ATTENUATED correlation. The SCF (already solved, full Coulomb) is the
/// reference; only the correlation operator is `[mp2] att_operator`. Returns
/// true when it ran (a `[local]` model was configured).
fn run_att_rimp2_local(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<bool, CliError> {
    let local_model = cfg.local_model().map_err(CliError::msg)?;
    let Some(model) = local_model else {
        return Ok(false);
    };
    let att_operator = cfg
        .mp2
        .att_rimp2_operator(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    print_terfc_r0_note(cfg, bs);
    run_rimp2_local(
        cfg,
        sys,
        bs,
        &model,
        att_operator,
        result,
        budget_bytes,
        scf_cert,
    )?;
    Ok(true)
}

/// The reference a post-SCF arm ran on, as its printout and run-log name it:
/// "RHF" for a closed-shell result, "UHF" or "ROHF" otherwise. The
/// closed-shell printout is unchanged ("RHF energy = ...").
pub(crate) fn reference_name(result: &ferric_scf::result::ScfResult) -> &'static str {
    match result.spin {
        ferric_scf::result::Spin::Restricted => "RHF",
        ferric_scf::result::Spin::Unrestricted => "UHF",
        ferric_scf::result::Spin::RestrictedOpen => "ROHF",
    }
}

/// The one line a terfc run prints when `r0` came from the basis table.
fn print_terfc_r0_note(cfg: &Config, bs: &BasisSet) {
    if cfg.mp2.att_r0.is_some() || cfg.mp2.att_rimp2_op() != Ok(config::AttRimp2Op::Terfc) {
        return;
    }
    if let Some(note) = cfg.mp2.att_terfc_r0(&bs.name).ok().and_then(|r| r.note) {
        println!("{note}");
    }
}

/// `method.kind = "att-rimp2"`. Extracted verbatim from the former `main()`
/// `"att-rimp2" => { ... }` match arm.
pub(crate) fn run_att_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    if run_att_rimp2_local(cfg, sys, bs, result, budget_bytes, scf_cert)? {
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    // `[mp2] att_operator = "terfc"` selects the exact tempered erfc (Python
    // `run_terfc_rimp2`); the default erfc path below is unchanged.
    let att_op = cfg
        .mp2
        .att_rimp2_op()
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    if att_op == config::AttRimp2Op::Terfc {
        run_att_rimp2_terfc(cfg, bs, &dfbs, aux_name, result, budget_bytes, scf_cert)?;
        return Ok(());
    }
    let omega_ang_inv = cfg.mp2.omega_per_angstrom();
    let att_config = AttenuatedMp2Config {
        omega: omega_ang_inv * ferric_core::units::BOHR_INV_PER_ANG_INV,
        scaling: 1.0,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        screen_thresh: None,
        memory_budget_bytes: budget_bytes,
    };
    let att_result = attenuated_ri_mp2_on(&dfbs, result, &att_config)?;
    // Name the operator explicitly. `attenuated_ri_mp2` is erfc-only
    // (attenuated.rs: `Operator::erfc(config.omega)`), while `scs-mp2-2terfc`
    // and `mp2-v` use terfc. An output that says only "Attenuated RI-MP2"
    // cannot be told apart from a terfc run downstream -- and a hardcoded
    // operator label in the rs-mp2-rpa arm caused exactly that confusion
    // (fixed 2026-07-26).
    println!(
        "Attenuated RI-MP2 (erfc)/{} (aux: {}, ω={:.3} Å⁻¹) on {}",
        bs.name, aux_name, omega_ang_inv, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  MP2 corr   = {:.10} Hartree", att_result.mp2_corr);
    println!(
        "  E_OS       = {:.10} Hartree",
        att_result.spin_components.e_os
    );
    println!(
        "  E_SS       = {:.10} Hartree",
        att_result.spin_components.e_ss
    );
    println!("  Total      = {:.10} Hartree", att_result.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::att_rimp2_certificate(scf_cert, aux_name, &att_config),
        "Attenuated RI-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "att-rimp2",
            att_result.total_energy,
            serde_json::json!({
                "e_corr": att_result.mp2_corr,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "att-rimp2"` with `[mp2] att_operator = "terfc"`: RI-MP2 with
/// the EXACT tempered-erfc operator `terfc(r, r0)/r` (Dutoi/Goldey
/// interpolation tables, `FERRIC_TERF_TABLE_DIR`) at `r0 = [mp2] att_r0` Å
/// (default: the basis-aware table of `ferric_mp2::terfc_r0`). The SCF stays full Coulomb; only the correlation is
/// attenuated. The same call as the Python `run_terfc_rimp2`:
/// `ri_mp2(.., Operator::terfc(r0_bohr), ..)` with the CLI's frozen core and
/// memory budget.
fn run_att_rimp2_terfc(
    cfg: &Config,
    bs: &BasisSet,
    dfbs: &PreparedAux<'_>,
    aux_name: &str,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (dfbs.system().mol(), dfbs.system().basis());
    let resolved = cfg
        .mp2
        .att_terfc_r0(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    if let Some(note) = &resolved.note {
        println!("{note}");
    }
    let r0_ang = resolved.r0_angstrom;
    let terfc_op = cfg
        .mp2
        .att_rimp2_operator(&bs.name)
        .map_err(|e| CliError::verbatim(format!("config error: {e}")))?;
    let mp2_config = RiMp2Config {
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    };
    let sc =
        ferric_mp2::u_rimp2::ri_mp2_spin_components_any_on(dfbs, terfc_op, result, &mp2_config)?;
    let total = result.energy + sc.e_total;
    println!(
        "Attenuated RI-MP2 (terfc)/{} (aux: {}, r0={:.3} Å{}) on {}",
        bs.name,
        aux_name,
        r0_ang,
        cfg.mp2
            .att_omega
            .map_or(String::new(), |w| format!(", omega={w:.4} Å⁻¹ (decoupled)")),
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  MP2 corr   = {:.10} Hartree", sc.e_total);
    println!("  E_OS       = {:.10} Hartree", sc.e_os);
    println!("  E_SS       = {:.10} Hartree", sc.e_ss);
    println!("  Total      = {:.10} Hartree", total);
    let cert = print_certificate(&ferric_scf::certificate::ri_correlation_certificate(
        "att-rimp2",
        scf_cert,
        aux_name,
        mp2_config.frozen_core,
        &terfc_op,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "att-rimp2",
            total,
            serde_json::json!({
                "operator": "terfc",
                "r0_angstrom": r0_ang,
                "omega_inv_angstrom": cfg.mp2.att_omega,
                "e_corr": sc.e_total,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "scs-mp2"`. Extracted verbatim from the former `main()`
/// `"scs-mp2" => { ... }` match arm.
pub(crate) fn run_scs_mp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let scs_config = scs_mp2_config(cfg, mol, budget_bytes);
    let scs_result = scs_mp2_on(&dfbs, result, &scs_config)?;
    println!(
        "SCS-MP2/{} (aux: {}, c_OS={:.3}, c_SS={:.3}) on {}",
        bs.name, aux_name, scs_config.c_os, scs_config.c_ss, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  SCS corr   = {:.10} Hartree", scs_result.scs_corr);
    println!("  E_OS       = {:.10} Hartree", scs_result.e_os);
    println!("  E_SS       = {:.10} Hartree", scs_result.e_ss);
    println!("  Total      = {:.10} Hartree", scs_result.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::scs_mp2_certificate(scf_cert, aux_name, &scs_config),
        "SCS-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "scs-mp2",
            scs_result.total_energy,
            serde_json::json!({
                "e_corr": scs_result.scs_corr,
                "e_os": scs_result.e_os,
                "e_ss": scs_result.e_ss,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "scs-mp2-2terfc"`. Extracted verbatim from the former
/// `main()` `"scs-mp2-2terfc" => { ... }` match arm.
pub(crate) fn run_scs_mp2_2terfc(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let scs_config = scs_2terfc_config(cfg, mol, bs, budget_bytes)?;
    let r0_bonded_ang = scs_config.r0_bonded * ferric_core::units::BOHR_TO_ANGSTROM;
    let r0_nonbonded_ang = scs_config.r0_nonbonded * ferric_core::units::BOHR_TO_ANGSTROM;
    let scs_result = scs_mp2_2terfc_on(&dfbs, result, &scs_config)?;
    println!(
        "SCS-MP2(2terfc)/{} (aux: {}, r0(1)={:.3} Å, r0(2)={:.3} Å, c_OS={:.3}, c_SS={:.3}) on {}",
        bs.name,
        aux_name,
        r0_bonded_ang,
        r0_nonbonded_ang,
        scs_config.c_os,
        scs_config.c_ss,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    println!("  SCS corr   = {:.10} Hartree", scs_result.scs_corr);
    println!("  E_OS       = {:.10} Hartree", scs_result.e_os);
    println!("  E_SS       = {:.10} Hartree", scs_result.e_ss);
    println!("  Total      = {:.10} Hartree", scs_result.total_energy);
    let cert = print_certificate(&ferric_mp2::certificate::scs_mp2_2terfc_certificate(
        scf_cert,
        &aux_name,
        &scs_config,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "scs-mp2-2terfc",
            scs_result.total_energy,
            serde_json::json!({
                "e_corr": scs_result.scs_corr,
                "e_os": scs_result.e_os,
                "e_ss": scs_result.e_ss,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// Print the notices of a run that uses an attenuated MP2 method's fitted
/// parameters outside the setting they were fitted in
/// ([`ferric_mp2::parameter_fit`]), for every task. The implementations are
/// Proven (narrow); their parameterizations are not benchmarked here, so this
/// is not a `warning` of the method table. A run that names every parameter
/// itself is told nothing, except for MP2-V, whose notice also covers named ones.
pub(crate) fn warn_parameters_outside_fit(cfg: &Config, mol: &Molecule) {
    for line in parameter_fit_notices(cfg, mol) {
        eprintln!("[warning] {line}");
    }
}

/// The lines of [`warn_parameters_outside_fit`].
pub(crate) fn parameter_fit_notices(cfg: &Config, mol: &Molecule) -> Vec<String> {
    use ferric_mp2::parameter_fit as fit;
    let mp2 = &cfg.mp2;
    let set = match cfg.method.kind.as_str() {
        "mp2-v" => Some(fit::MP2_V),
        "scs-mp2-2terfc" => {
            let named = [mp2.r0_bonded, mp2.r0_nonbonded, mp2.c_os, mp2.c_ss];
            named
                .iter()
                .any(Option::is_none)
                .then_some(fit::SCS_MP2_2TERFC)
        }
        "att-rimp2" => match mp2.att_rimp2_op() {
            Ok(config::AttRimp2Op::Erfc) => mp2.omega.is_none().then_some(fit::ATT_MP2_ERFC),
            Ok(config::AttRimp2Op::Terfc) => mp2.att_r0.is_none().then_some(fit::ATT_MP2_TERFC),
            Err(_) => None,
        },
        _ => None,
    };
    let Some(set) = set else {
        return Vec::new();
    };
    let mut out = set.notices(
        cfg.basis.name.as_deref(),
        mp2.frozen_core.resolve(mol),
        mol.auto_frozen_core(),
    );
    let erfc = mp2
        .mp2v_attenuator
        .as_deref()
        .is_some_and(|a| a.trim().eq_ignore_ascii_case("erfc"));
    if set == fit::MP2_V && erfc {
        out.push(
            "MP2-V with the erfc attenuator: the fitted (r0, b, C) belong to terfc and do \
             not transfer to erfc."
                .to_string(),
        );
    }
    out
}

/// `method.kind = "mp2-v"`: attenuated MP2 + long-range VV10 dispersion
/// ("MP2-V", Goldey/Belzunces/Head-Gordon, JCTC 11, 4159 (2015)).
///
/// Structured after `run_att_rimp2`/`run_scs_mp2_2terfc` (same aux-basis
/// resolution, same Å→Bohr boundary, same print block) with two additions the
/// library API forces:
///
///  * MP2-V's VV10 half needs the **unprepared** `BasisSet` (`obs_bs`) on top
///    of the `PreparedBasis`, because it evaluates AOs and their gradients on a
///    real-space grid (`ferric_dft::ao_grid::eval_basis_and_grad_on_points`),
///    which the shell-list form carries and `PreparedBasis` does not. `bs` was
///    already threaded to every arm, so this costs nothing.
///  * Spin dispatch, following the `run_ccsd` precedent exactly: branch on
///    `result.spin` and call the matching library entry point. The open-shell
///    reference itself comes from `main()`'s pre-arm SCF, whose UHF
///    route every open-shell kind takes (the shared
///    `solve_rhf` ignores multiplicity and fails outright on an odd-electron
///    molecule). So `result` is already UHF here for `multiplicity > 1`; this
///    function never re-solves.
pub(crate) fn run_mp2_v(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    let (aux_name, dfbs) = correlation_aux(cfg, sys)?;
    let att_cfg = cfg
        .mp2
        .build_att_vv10_config(mol, budget_bytes)
        .map_err(CliError::msg)?;

    // Dispatch on the reference's spin, exactly as `run_ccsd` does. The two
    // library entry points reject the wrong spin (a restricted result routed
    // through the unrestricted path would silently take the alpha orbitals as
    // an independent spin channel), so this branch is a correctness gate, not
    // an optimization.
    let is_closed_shell = matches!(result.spin, ferric_scf::result::Spin::Restricted);
    // Padded to the same width as the other row labels below ("attMP2corr").
    let ref_label = if is_closed_shell {
        "RHF energy "
    } else {
        "SCF energy "
    };
    let mp2v = if is_closed_shell {
        att_mp2_vv10_on(&dfbs, result, &att_cfg)
    } else {
        u_att_mp2_vv10_on(&dfbs, result, &att_cfg)
    }?;

    // The library flags this itself; surface it rather than let a user read an
    // open-shell number as if the parameters had been fitted for it.
    if mp2v.is_open_shell_extrapolation() {
        eprintln!("[warning] {}", ferric_mp2::parameter_fit::MP2_V_OPEN_SHELL);
    }

    let attenuator = match att_cfg.attenuator {
        AttVv10Attenuator::Terfc => "terfc",
        AttVv10Attenuator::Erfc => "erfc",
    };
    let damping = match att_cfg.vv10_damping {
        ferric_dft::vv10::Vv10Damping::Terfc { .. } => "terfc",
        ferric_dft::vv10::Vv10Damping::None => "none",
    };
    // Decoupled seam sharpness (2026-08): echo it in the boundary unit (Å⁻¹)
    // so a sweep's output is self-describing; the linked default prints
    // nothing extra (byte-identical behavior, no new label to misread).
    let omega_note = match att_cfg.omega {
        Some(w_bohr_inv) => format!(
            ", omega={:.4} Å⁻¹ (decoupled; UNPARAMETERIZED — b was fitted at the linked width)",
            w_bohr_inv / ferric_core::units::BOHR_INV_PER_ANG_INV
        ),
        None => String::new(),
    };
    println!(
        "MP2-V({attenuator})/{} (aux: {}, r0={:.3} Å{omega_note}, b={:.3}, C={:.4}, VV10 damping: {damping}) on {}",
        bs.name,
        aux_name,
        att_cfg.r0_angstrom(),
        att_cfg.vv10.b,
        att_cfg.vv10.c,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  {ref_label}= {:.10} Hartree", mp2v.e_hf);
    println!("  attMP2corr = {:.10} Hartree", mp2v.e_c_att_mp2);
    match &mp2v.spin_components {
        AttVv10SpinComponents::Restricted(s) => {
            println!("  E_OS       = {:.10} Hartree", s.e_os);
            println!("  E_SS       = {:.10} Hartree", s.e_ss);
        }
        AttVv10SpinComponents::Unrestricted(u) => {
            println!("  E_aa       = {:.10} Hartree", u.e_aa);
            println!("  E_bb       = {:.10} Hartree", u.e_bb);
            println!("  E_ab       = {:.10} Hartree", u.e_ab);
        }
    }
    println!("  VV10 E_nl  = {:.10} Hartree", mp2v.e_nl_vv10);
    println!("  NLC grid   = {} points", mp2v.n_nlc_points);
    println!("  Total      = {:.10} Hartree", mp2v.total);
    let cert = print_certificate(&ferric_mp2::certificate::mp2_v_certificate(
        scf_cert, &aux_name, &att_cfg,
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "mp2-v",
            mp2v.total,
            serde_json::json!({
                "e_corr": mp2v.total - result.energy,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// The `[mp2] auxbasis` (default [`correlation_aux_name`]) name and
/// its basis prepared on `sys`, or the error on failure. Shared by
/// the arms below, which resolve their RI aux exactly as `run_ccsd` does.
pub(crate) fn correlation_aux<'s>(
    cfg: &Config,
    sys: &'s PreparedSystem,
) -> Result<(String, PreparedAux<'s>), CliError> {
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    Ok((aux_name.to_string(), dfbs))
}

/// The omega-RI-CDD route of `laplace-mp2` (`sos = false`) and
/// `laplace-sos-mp2` (`sos = true`): selected by an `[ri]` section or any
/// `[mp2] cdd_*` key (`Config::uses_cdd_route`), validated by
/// `Config::validate_ri`.
fn run_omega_ri_cdd(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    sos: bool,
) -> Result<(), CliError> {
    let (mol, prep) = (sys.mol(), sys.basis());
    use ferric_mp2::omega_ri_cdd::{
        omega_ri_cdd_mp2_on, CddEnergy, OmegaRiCddConfig, PseudoOrbitals,
    };
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let d = OmegaRiCddConfig::default();
    let cdd_cfg = OmegaRiCddConfig {
        fit: cfg.ri_fit().map_err(CliError::msg)?,
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        n_quad: cfg.mp2.laplace_points(),
        orbitals: PseudoOrbitals::cholesky(cfg.mp2.cdd_tol),
        energy: if sos {
            CddEnergy::sos(cfg.mp2.c_os)
        } else {
            CddEnergy::Mp2
        },
        schwarz_thresh: cfg.mp2.cdd_schwarz_thresh.unwrap_or(d.schwarz_thresh),
        pair_thresh: cfg.mp2.cdd_pair_thresh.unwrap_or(d.pair_thresh),
        memory_budget_bytes: budget_bytes,
    };
    let r = omega_ri_cdd_mp2_on(&dfbs, result, &cdd_cfg)?;
    println!(
        "omega-RI-CDD-{}/{} (aux: {}) on {}",
        if sos { "SOS-MP2" } else { "MP2" },
        bs.name,
        aux_name,
        cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  {r}");
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            if sos {
                "laplace-sos-mp2"
            } else {
                "laplace-mp2"
            },
            r.total_energy,
            serde_json::json!({
                "e_corr": r.e_corr,
                "e_os": r.e_os,
                "e_ss": r.e_ss,
                "fit": r.fit,
                "n_quad": r.n_quad,
                "cdd_tol": cfg.mp2.cdd_tol.unwrap_or(0.0),
                "mean_rank_occ": r.mean_rank_occ,
                "mean_rank_vir": r.mean_rank_vir,
                "pair_fraction": r.pair_fraction,
                "virtual_fraction": r.virtual_fraction,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "laplace-mp2"`. Extracted verbatim from the former
/// `main()` `"laplace-mp2" => { ... }` match arm.
pub(crate) fn run_laplace_mp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    if cfg.uses_cdd_route() {
        run_omega_ri_cdd(cfg, sys, bs, result, budget_bytes, false)?;
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    let n_quad = cfg.mp2.laplace_points();
    let lap_result = laplace_ri_mp2_on(
        &dfbs,
        result,
        n_quad,
        cfg.mp2.frozen_core.resolve(mol),
        budget_bytes,
    )?;
    println!(
        "Laplace RI-MP2/{} (aux: {}, n_quad={}) on {}",
        bs.name, aux_name, n_quad, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!("  RHF energy = {:.10} Hartree", result.energy);
    println!("  MP2 corr   = {:.10} Hartree", lap_result.mp2_corr);
    println!("  E_OS       = {:.10} Hartree", lap_result.e_os);
    println!("  E_SS       = {:.10} Hartree", lap_result.e_ss);
    println!("  Total      = {:.10} Hartree", lap_result.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::laplace_mp2_certificate(
            scf_cert,
            aux_name,
            cfg.mp2.frozen_core.resolve(mol),
            &op,
            n_quad,
        ),
        "Laplace RI-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "laplace-mp2",
            lap_result.total_energy,
            serde_json::json!({
                "e_corr": lap_result.mp2_corr,
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// `method.kind = "laplace-sos-mp2"`.
///
/// Scaled-opposite-spin MP2 via the Laplace transform. `[mp2] c_os` selects the
/// scaling (default 1.3, Jung/Head-Gordon); `c_os = 1.0` recovers the bare
/// opposite-spin energy, which is the hard internal reference the tests use.
/// `[mp2] sos_formulation` picks the MO or AO algebra — same quantity either
/// way, so it is an implementation choice, not a physics one. An open-shell
/// molecule runs the MO algebra on its UHF reference.
pub(crate) fn run_laplace_sos_mp2(
    cfg: &Config,
    sys: &PreparedSystem,
    bs: &BasisSet,
    result: &ferric_scf::result::ScfResult,
    budget_bytes: Option<usize>,
    scf_cert: &Certificate,
) -> Result<(), CliError> {
    let (mol, prep, op) = (sys.mol(), sys.basis(), sys.op());
    if cfg.uses_cdd_route() {
        run_omega_ri_cdd(cfg, sys, bs, result, budget_bytes, true)?;
        return Ok(());
    }
    let aux_name = correlation_aux_name(&cfg.mp2.auxbasis, sys.basis_set(), sys.mol());
    let aux_bs = basis::bundled(aux_name)?;
    let dfbs = sys.prepare_aux(&aux_bs)?;
    // Strict parse: an unrecognized value errors rather than silently running
    // the default formulation.
    let formulation = SosFormulation::parse_config_str(
        cfg.mp2.sos_formulation.as_deref(),
        cfg.mp2.domain_cutoff_bohr,
    )?;
    // NOTE: `c_ss` is deliberately NOT read here. SOS-MP2 *is* the c_ss = 0
    // limit — that is what makes the Laplace denominator factorize — so a
    // `c_ss` in the TOML would be silently ignored. Warn instead of lying.
    if cfg.mp2.c_ss.is_some() {
        eprintln!(
            "warning: [mp2] c_ss is ignored for laplace-sos-mp2 — SOS-MP2 is the \
             c_ss = 0 limit by construction (that is what makes the Laplace form \
             factorize). Use method.kind = \"scs-mp2\" if you want a same-spin term."
        );
    }
    let sos_cfg = SosMp2Config {
        c_os: cfg.mp2.c_os.unwrap_or(DEFAULT_SOS_C_OS),
        frozen_core: cfg.mp2.frozen_core.resolve(mol),
        n_quad: cfg.mp2.laplace_points(),
        memory_budget_bytes: budget_bytes,
        domain_cutoff_bohr: cfg.mp2.domain_cutoff_bohr,
    };
    let sos = laplace_sos_mp2_on(&dfbs, result, &sos_cfg, formulation)?;
    let formulation_label = match formulation {
        SosFormulation::Mo => "MO".to_string(),
        SosFormulation::Ao => "AO (pseudo-density)".to_string(),
        SosFormulation::AoSparse(r) => {
            format!("AO sparse, domain cutoff {r} Bohr — APPROXIMATE")
        }
        SosFormulation::Local(r) => {
            format!("local (Boys LMO x VV-HV LVO), domain cutoff {r} Bohr — APPROXIMATE")
        }
    };
    println!(
        "Laplace SOS-MP2/{} (aux: {}, n_quad={}, {}) on {}",
        bs.name, aux_name, sos.n_quad, formulation_label, cfg.molecule.xyz
    );
    println!("  nbasis     = {}", prep.nbasis());
    println!(
        "  {} energy = {:.10} Hartree",
        reference_name(result),
        result.energy
    );
    if let SosFormulation::AoSparse(r) | SosFormulation::Local(r) = formulation {
        println!(
            "  NOTE: domain-restricted AO path (cutoff {r} Bohr) — this is an \
             APPROXIMATION to the exact AO/MO result, converging to it as the \
             cutoff grows. Cross-check against sos_formulation = \"ao\"."
        );
    }
    println!("  E_OS       = {:.10} Hartree  (unscaled)", sos.e_os);
    println!("  c_os       = {:.4}", sos.c_os);
    println!("  SOS corr   = {:.10} Hartree", sos.sos_corr);
    println!("  Total      = {:.10} Hartree", sos.total_energy);
    let cert = print_certificate(&ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::sos_mp2_certificate(
            scf_cert,
            aux_name,
            &sos_cfg,
            formulation,
            &op,
        ),
        "Laplace SOS-MP2",
        mol,
        bs,
        Some(&aux_bs),
    ));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "laplace-sos-mp2",
            sos.total_energy,
            serde_json::json!({
                "e_corr": sos.sos_corr,
                "e_os": sos.e_os,
                "reference": reference_name(result),
                "e_scf_reference": result.energy,
                "scf_converged": result.converged,
                "certificate": cert,
            }),
        );
    }
    Ok(())
}

/// The `auxbasis` a section names, or for an omitted one the RI set matched
/// to the orbital basis `bs` (`ferric_scf::scf_jk::defaults::omitted_ri_aux`,
/// the rule the Python bindings use). The warning of a basis with no matched
/// set goes to stderr and the run log.
pub(crate) fn correlation_aux_name<'c>(
    given: &'c Option<String>,
    bs: &BasisSet,
    mol: &Molecule,
) -> &'c str {
    if let Some(name) = given {
        return name;
    }
    let omitted = ferric_scf::scf_jk::defaults::omitted_ri_aux(&bs.name, &mol.atoms);
    if let Some(text) = omitted.warning {
        eprintln!("warning: {text}");
        if let Some(rl) = ferric_scf::runlog::log() {
            rl.note(
                "warning",
                serde_json::json!({
                    "kind": "auxbasis_not_matched",
                    "auxbasis": omitted.name,
                    "text": text,
                }),
            );
        }
    }
    omitted.name
}

/// The basis set of [`correlation_aux_name`].
pub(crate) fn correlation_aux_set(
    given: &Option<String>,
    bs: &BasisSet,
    mol: &Molecule,
) -> Result<BasisSet, CliError> {
    Ok(basis::bundled(correlation_aux_name(given, bs, mol))?)
}
