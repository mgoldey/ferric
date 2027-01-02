//! Refusals before the SCF: runs whose correlated step would not fit in memory,
//! or lacks parameters it needs.

use crate::config::Config;
use crate::error::CliError;
use crate::mp2::{correlation_aux, rimp2_config, rimp2_runs_distributed};
use crate::{config, methods};
use ferric_cc::linlccd::LinLccdIntegrals;
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::basis::BasisSet;
use ferric_core::parallel::ParallelContext;
use ferric_rpa::rpa_route::RpaRoute;
use ferric_scf::PreparedSystem;

/// Refuse an `rpax` run whose dense channels cannot fit the memory budget,
/// BEFORE the SCF: `ferric_rpa::rpax_peak_bytes`, the charge `run_rpax`
/// makes after it. In a closed shell every basis function counts as an
/// orbital, so a linearly dependent basis can be refused here and admitted
/// after the SCF, never the reverse; an open shell counts the orbitals kept.
pub(crate) fn preflight_rpax(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let have = ferric_core::memory::resolve_budget(budget);
    if mol.multiplicity > 1 {
        // The open-shell RPAx on a UHF reference (`ferric_rpa::rpax_on_uhf`).
        return ferric_rpa::rpax_preflight_uhf(
            mol,
            ferric_scf::lindep::retained_orbitals(sys.basis())?,
            dfbs.basis().nbasis(),
            cfg.mp2.frozen_core.resolve(mol),
            sys.op(),
            have.bytes,
        )
        .map_err(|e| {
            CliError::verbatim(format!(
                "error: method.kind = \"rpax\" (open shell) does not fit the memory budget \
                 [source: {}]; refused before the SCF.\n{e}\nhint: a smaller basis, more \
                 frozen core ([mp2] frozen_core) or a larger [memory] budget_gb reduce it; \
                 there is no lower-memory RPAx route.",
                have.source.label()
            ))
        });
    }
    let spaces = ferric_core::orbitals::OrbitalSpaces::restricted(
        mol,
        sys.basis().nbasis(),
        cfg.mp2.frozen_core.resolve(mol),
    )
    .map_err(CliError::msg)?;
    let space = spaces.closed_shell().map_err(CliError::msg)?;
    let (no, nv) = (space.nocc, space.nvir);
    let need = ferric_rpa::rpax_peak_bytes(no, nv, dfbs.basis().nbasis(), sys.op());
    if need > have.bytes {
        let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
        return Err(CliError::verbatim(format!(
            "error: rpax needs ~{:.2} GiB for its dense (no*nv)^2 channels (no = {no}, \
             nv = {nv}), over the {:.2} GiB memory budget [source: {}]; refused before the \
             SCF. A smaller basis, more frozen core ([mp2] frozen_core) or a larger [memory] \
             budget_gb reduce it; there is no lower-memory RPAx route.",
            gib(need),
            gib(have.bytes),
            have.source.label()
        )));
    }
    Ok(())
}

/// Refuse a canonical `linlccd` run whose minimum cannot fit the memory
/// budget, BEFORE the SCF: the plan the solver commits after it, from shapes
/// alone (`ferric_cc::linlccd_closed_shell::cs_linlccd_plan` for the RI
/// route, which already shrinks the DIIS history and the pp-ladder route to
/// what fits, so only a budget that cannot hold the solve with no history is
/// refused; `ferric_cc::linlccd_exact::exact_linlccd_memory_plan` for
/// `"exact"`). Every basis function counts as an orbital, so a linearly
/// dependent basis can be refused here and admitted after the SCF, never
/// the reverse. A `[local]` run has its own budget and is not checked.
pub(crate) fn preflight_linlccd(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    if !matches!(cfg.local_model(), Ok(None)) {
        return Ok(());
    }
    let mol = sys.mol();
    let variant = cfg.mp2.linlccd_variant().map_err(CliError::msg)?;
    let integrals = cfg.mp2.linlccd_integrals().map_err(CliError::msg)?;
    let nbas = sys.basis().nbasis();
    if mol.multiplicity > 1 {
        // The open-shell RI solver on a UHF reference (`u_linlccd_on`).
        let (_, dfbs) = correlation_aux(cfg, sys)?;
        let cc = CcConfig {
            frozen_core: cfg.mp2.frozen_core.resolve(mol),
            memory_budget_bytes: budget,
            ..Default::default()
        };
        let bytes = ferric_core::memory::resolve_budget_bytes(budget);
        return ferric_cc::linlccd_u::u_linlccd_preflight(
            mol,
            nbas,
            dfbs.basis().nbasis(),
            &cc,
            variant,
            bytes,
        )
        .map(drop)
        .map_err(|e| {
            CliError::verbatim(format!(
                "error: method.kind = \"linlccd\" (open shell, variant {}) does not fit the \
                 memory budget; refused before the SCF.\n{e}\nhint: more frozen core ([mp2] \
                 frozen_core), a smaller basis, or a larger [memory] budget_gb reduce it.",
                variant.as_str()
            ))
        });
    }
    let frozen_core = cfg.mp2.frozen_core.resolve(mol);
    let spaces = ferric_core::orbitals::OrbitalSpaces::restricted(mol, nbas, frozen_core)
        .map_err(CliError::msg)?;
    let space = spaces.closed_shell().map_err(CliError::msg)?;
    let cc = CcConfig {
        memory_budget_bytes: budget,
        ..Default::default()
    };
    let shape = ferric_cc::linlccd::LinLccdShape {
        no: space.nocc,
        nv: space.nvir,
        nbas,
        naux: 0,
        diis_subspace: cc.diis_subspace,
    };
    let bytes = ferric_core::memory::resolve_budget_bytes(budget);
    let plan = match integrals {
        LinLccdIntegrals::Ri => {
            let (_, dfbs) = correlation_aux(cfg, sys)?;
            let shape = ferric_cc::linlccd::LinLccdShape {
                naux: dfbs.basis().nbasis(),
                ..shape
            };
            ferric_cc::linlccd_closed_shell::cs_linlccd_plan(shape, variant, &cc, bytes)?.plan
        }
        LinLccdIntegrals::Exact => {
            ferric_cc::linlccd_exact::exact_linlccd_memory_plan(shape, variant, bytes)
        }
    };
    plan.check().map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"linlccd\" ({} integrals, variant {}) does not fit the \
             memory budget; refused before the SCF.\n{e}\nhint: more frozen core ([mp2] \
             frozen_core), a smaller basis, variant \"hh\" instead of \"full\", or a larger \
             [memory] budget_gb reduce it.",
            integrals.as_str(),
            variant.as_str()
        ))
    })
}

/// The local MP2 of `rimp2` / `att-rimp2` under `model`: the in-core or the
/// integral-direct route, at its smallest ε.
pub(crate) fn local_mp2_memory(
    _cfg: &Config,
    model: &config::LocalModel,
    frozen_core: usize,
    budget: Option<usize>,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    use ferric_mp2::lmp2_amplitude::LocalMp2Memory;
    Ok(Box::new(match model.rimp2_configs(frozen_core, budget) {
        (_, Some(_)) if model.direct.is_some() => LocalMp2Memory::direct(model.smallest_eps()),
        (lcfg, _) => LocalMp2Memory::in_core(&lcfg),
    }))
}

/// The local dRPA of `drpa` / `rs-mp2-rpa` under `model`, at its smallest ε,
/// with `diis` stored amplitude sets.
pub(crate) fn local_drpa_memory(
    model: &config::LocalModel,
    diis: usize,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    Ok(Box::new(ferric_mp2::drpa_amplitude::LocalDrpaMemory {
        eps: model.smallest_eps(),
        diis: Some(diis),
        direct: None,
    }))
}

/// The local `rs-mp2-rpa` under `model`: the pair solves of the matched
/// subtraction, or the masked rings, whose dRPA is the largest part.
pub(crate) fn local_rs_mp2_rpa_memory(
    model: &config::LocalModel,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    match model.matched {
        Some(m) => Ok(Box::new(m.memory())),
        None => local_drpa_memory(model, ferric_mp2::local_operators::DRPA_DIIS_SUBSPACE),
    }
}

/// The local LinLCCD under `model`, at its smallest ε.
pub(crate) fn local_linlccd_memory(
    cfg: &Config,
    model: &config::LocalModel,
    _frozen_core: usize,
    _budget: Option<usize>,
) -> Result<Box<dyn ferric_mp2::local_memory::LocalMemoryModel>, CliError> {
    Ok(Box::new(ferric_cc::linlccd_amplitude::LocalLinLccdMemory {
        eps: model.smallest_eps(),
        variant: cfg.mp2.linlccd_variant().map_err(CliError::msg)?,
    }))
}

/// The refusal of a `[local]` run whose smallest tier cannot fit, before the
/// SCF.
fn local_refusal(method: &str, e: ferric_core::FerricError) -> CliError {
    CliError::verbatim(format!(
        "error: method.kind = \"{method}\" with [local]: the local run does not fit the \
         memory budget at its smallest tier; refused before the SCF.\n{e}"
    ))
}

/// Refuse, BEFORE the SCF, a `[local]` run whose smallest tier cannot fit
/// the memory budget: the shared early check every local method takes after
/// the SCF (`ferric_mp2::local_memory::local_memory_check`), on the shapes
/// known now. Every basis function counts as an orbital, so a linearly
/// dependent basis can be refused here and admitted after the SCF, never the
/// reverse. The kind's row gives its route and solver settings, at the
/// smallest ε of the run; `opmp3` is checked by [`preflight_opmp3`].
fn preflight_local(
    cfg: &Config,
    sys: &PreparedSystem,
    method: &str,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let (Ok(Some(model)), Some(memory)) = (cfg.local_model(), methods::entry(method).local_memory)
    else {
        return Ok(());
    };
    let mol = sys.mol();
    let frozen_core = cfg.mp2.frozen_core.resolve(mol);
    let mem = memory(cfg, &model, frozen_core, budget)?;
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let shapes = ferric_mp2::local_memory::LocalShapes::pre_scf(
        mol,
        sys.basis().nbasis(),
        dfbs.basis().nbasis(),
        frozen_core,
    )?;
    ferric_mp2::local_memory::local_memory_check(method, mem.as_ref(), &shapes, budget)
        .map(drop)
        .map_err(|e| local_refusal(method, e))
}

/// Every pre-SCF memory refusal of a correlation method, in one place: an
/// exact `drpa`, an `rpax`, a `linlccd`, an `opmp3`, a `[local]` run of any
/// kind, an `[f12]` run, or an RI-MP2-family energy whose MO side cannot fit is refused
/// here, before the SCF, by the check its row of the method table names.
pub(crate) fn preflight_correlation(
    cfg: &Config,
    sys: &PreparedSystem,
    method: &str,
    budget: Option<usize>,
) -> Result<(), CliError> {
    if let Some(preflight) = methods::entry(method).preflight {
        preflight(cfg, sys, budget)?;
    }
    preflight_local(cfg, sys, method, budget)
}

/// Refuse, BEFORE the SCF, an open-shell `kind = "mp3"` run whose spin-blocked
/// U-MP3 peak ([`ferric_mp2::u_mp3::u_mp3_preflight`], the check `u_mp3` makes
/// after it) does not fit the memory budget. A no-op for a closed-shell
/// molecule.
pub(crate) fn preflight_u_mp3(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    if mol.multiplicity <= 1 {
        return Ok(());
    }
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    ferric_mp2::u_mp3::u_mp3_preflight(
        mol,
        sys.basis().nbasis(),
        dfbs.basis().nbasis(),
        cfg.mp2.frozen_core.resolve(mol),
        false,
        ferric_core::memory::resolve_budget_bytes(budget),
    )
    .map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"mp3\" (open shell) does not fit the memory budget; \
             refused before the SCF.\n{e}\nhint: more frozen core ([mp2] frozen_core), a \
             smaller [mp2] auxbasis or basis, or a larger [memory] budget_gb reduce it."
        ))
    })
}

/// Refuse, BEFORE the SCF, a `kind = "opmp3"` run whose canonical amplitude
/// stage cannot fit the memory budget: the check the run makes after the
/// SCF ([`ferric_mp2::opmp3_driver::opmp3_preflight`]), on the route it will
/// take (closed-shell RI for a singlet with `integrals = "ri"`, at the
/// narrowest pp-ladder panel; the spin-blocked U-MP3 otherwise). A `[local]`
/// run takes the shared early local check
/// (`ferric_mp2::local_opmp3::local_opmp3_memory_check`) first, and the
/// canonical one only with `[local] reference` (without it no canonical
/// stage runs).
pub(crate) fn preflight_opmp3(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let Some(plan) = cfg.opmp3_plan.as_ref() else {
        return Ok(());
    };
    let naux = plan
        .auxbasis
        .as_deref()
        .map(|name| -> Result<usize, CliError> {
            let a = basis::bundled(name).map_err(CliError::msg)?;
            Ok(sys.prepare_aux(&a).map_err(CliError::msg)?.basis().nbasis())
        })
        .transpose()?;
    if let (Some((lcfg, reference)), Some(naux)) = (&plan.local, naux) {
        let shapes = ferric_mp2::local_memory::LocalShapes::pre_scf(
            sys.mol(),
            sys.basis().nbasis(),
            naux,
            plan.config.frozen_core,
        )?;
        ferric_mp2::local_opmp3::local_opmp3_memory_check(&shapes, &plan.config, lcfg)
            .map_err(|e| local_refusal("opmp3", e))?;
        if !reference {
            return Ok(());
        }
    }
    let bytes = ferric_core::memory::resolve_budget_bytes(budget);
    ferric_mp2::opmp3_driver::opmp3_preflight(
        sys.mol(),
        sys.basis().nbasis(),
        naux,
        plan.config.frozen_core,
        bytes,
    )
    .map(drop)
    .map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"opmp3\": the amplitude stage does not fit the memory \
             budget; refused before the SCF.\n{e}\nhint: integrals = \"ri\" (closed shell: \
             the spin-adapted route), more frozen core ([opmp3] frozen_core), a smaller \
             basis, or a larger [memory] budget_gb reduce it."
        ))
    })
}

/// Where an exact dRPA that does not fit should go instead.
pub(crate) const EXACT_DRPA_MEMORY_HINT: &str =
    "hint: exact dRPA holds the dressed (P|ia) tensor and the aux metric for the whole run, and \
     one naux x naux dielectric per worker. While the tensor is built the (P|mn) AO tensor \
     is held at the tier the budget admits (in core, packed, or spilled to disk), so a smaller \
     budget already takes the cheaper tier before it refuses; the figure below is the \
     cheapest tier's. A smaller [mp2] auxbasis, more frozen core ([mp2] frozen_core), a larger \
     [memory] budget_gb, or [local] scheme = \"amplitude-threshold\" with a stated eps (the \
     local approximation) reduce it.";

/// Refuse an EXACT `drpa` run whose frequency route cannot fit the memory
/// budget, BEFORE the SCF: the same charge `run_pdep_rpa_energy`'s preflight
/// makes after it (`ferric_rpa::aux_route_charge_bytes`). A `[local]` run has
/// its own check ([`preflight_local`]).
pub(crate) fn preflight_exact_drpa(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    if !matches!(cfg.local_model(), Ok(None)) {
        return Ok(());
    }
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let core = cfg.mp2.frozen_core.resolve(mol);
    let (route, windows) = cfg.mp2.full_rank_rpa().map_err(CliError::Msg)?;
    if matches!(route, RpaRoute::Plasmon | RpaRoute::ImaginaryTime) {
        return preflight_rpa_route((route, &windows), &dfbs, core, budget);
    }
    preflight_log_det(&dfbs, core, budget)
}

/// The check of [`preflight_exact_drpa`] for the log-determinant, with either denominator.
fn preflight_log_det(
    dfbs: &ferric_scf::PreparedAux<'_>,
    core: usize,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let rpa_cfg = ferric_rpa::exact_drpa_config(core, budget);
    let charge = ferric_rpa::aux_route_charge_on(dfbs, &rpa_cfg)?;
    let have = ferric_core::memory::resolve_budget(budget);
    if charge.total > have.bytes {
        return Err(CliError::verbatim(exact_drpa_refusal(&charge, &have)));
    }
    Ok(())
}

/// The check of [`preflight_exact_drpa`] for the routes that hold more than the log-determinant.
fn preflight_rpa_route(
    (route, windows): (RpaRoute, &ferric_rpa::imaginary_time::ImaginaryTime),
    dfbs: &ferric_scf::PreparedAux<'_>,
    core: usize,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let sys = dfbs.system();
    let nmo = ferric_scf::lindep::retained_orbitals(sys.basis())?;
    let (mol, sizes) = (sys.mol(), (nmo, dfbs.basis().nbasis()));
    let fits = if route == RpaRoute::Plasmon {
        ferric_rpa::plasmon::plasmon_preflight(mol, false, sizes, core, budget)
    } else {
        ferric_rpa::imaginary_time::imaginary_time_preflight(mol, sizes, core, windows, budget)
    };
    fits.map_err(|e| {
        CliError::verbatim(format!(
            "error: {e}; refused before the SCF.\n[mp2] rpa_route = \"log-det\" gives the \
             same energy in less memory"
        ))
    })
}

/// The refusal text of [`preflight_exact_drpa`]: the figure, the AO tier it
/// was planned at, the planes held for the whole run, and the budget.
fn exact_drpa_refusal(
    charge: &ferric_rpa::budget::ScanCharge,
    have: &ferric_core::memory::BudgetResolution,
) -> String {
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    format!(
        "error: exact dRPA (kind = \"drpa\", no [local]) needs ~{:.2} GiB at the {} AO tier \
         ({:.2} GiB of planes held for the whole run, then the larger of the AO-tensor \
         phase and the dRPA phase), over the {:.2} GiB memory budget [source: {}]; refused \
         before the SCF.\n{EXACT_DRPA_MEMORY_HINT}",
        gib(charge.total),
        charge.ao_tier.name(),
        gib(charge.persistent),
        gib(have.bytes),
        have.source.label()
    )
}

/// Refuse, BEFORE the SCF, an energy run of a kind whose correlated stage is
/// the canonical RI-MP2 energy lane when that lane's MO side cannot fit the
/// memory budget: the same admission the lane makes after the SCF
/// (`ferric_mp2::rimp2::ri_mp2_preflight` for a closed-shell reference,
/// `ferric_mp2::u_rimp2::u_ri_mp2_preflight` for the UHF/ROHF one), from
/// shapes alone, so the job that cannot fit does not pay for the SCF first.
///
/// The kinds that take it are those whose stage IS that lane
/// (`ri_mp2_spin_components` or `u_ri_mp2`, through `ri_mp2_spin_components_any` for the scaled and
/// attenuated ones): `rimp2`, `scs-mp2`, `scs-mp2-2terfc` (two sequential
/// passes of the same shapes) and `att-rimp2` (erfc, or terfc). Not
/// preflighted here: a `[local]` model (its own maps and budget), a run that
/// several MPI ranks distribute (`has_mpi_route`, `rimp2` only: it charges
/// per-rank panels and can run a job the serial need refuses), and every kind
/// with another memory model (`mp3`, `mp2-v`, `rs-mp2-rpa`, the double hybrids, the CC kinds).
/// The closed-shell check counts every basis function as a molecular
/// orbital; a linearly dependent basis drops some, so it can refuse a job the
/// post-SCF check would have admitted, never the reverse.
pub(crate) fn preflight_ri_mp2_mo_side(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
    has_mpi_route: bool,
) -> Result<(), CliError> {
    if !matches!(cfg.local_model(), Ok(None)) {
        return Ok(());
    }
    let method = cfg.method.kind.as_str();
    let mol = sys.mol();
    let frozen_core = cfg.mp2.frozen_core.resolve(mol);
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let (nbas, naux) = (sys.basis().nbasis(), dfbs.basis().nbasis());
    let bytes = ferric_core::memory::resolve_budget_bytes(budget);
    let admitted = if mol.multiplicity > 1 {
        ferric_mp2::u_rimp2::u_ri_mp2_preflight(mol, nbas, naux, frozen_core, bytes)
    } else {
        if has_mpi_route {
            let fit = cfg.ri_fit().map_err(CliError::msg)?;
            let mp2_config = rimp2_config(cfg, mol, budget);
            if rimp2_runs_distributed(&ParallelContext::new(), &fit, &mp2_config) {
                return Ok(());
            }
        }
        ferric_mp2::rimp2::ri_mp2_preflight(mol, nbas, None, naux, frozen_core, bytes)
    };
    admitted.map(drop).map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"{method}\": the RI-MP2 MO side does not fit the memory \
             budget; refused before the SCF.\n{e}\nhint: a smaller [mp2] auxbasis, more frozen \
             core ([mp2] frozen_core), a larger [memory] budget_gb, or [local] scheme = \
             \"amplitude-threshold\" (rimp2, att-rimp2) reduce it."
        ))
    })
}

/// Refuse, before the SCF, an `oo-rimp2` run whose orbital gradient cannot fit
/// the memory budget.
pub(crate) fn preflight_oo_rimp2(
    cfg: &Config,
    sys: &PreparedSystem,
    budget: Option<usize>,
) -> Result<(), CliError> {
    let mol = sys.mol();
    let (_, dfbs) = correlation_aux(cfg, sys)?;
    let check = if mol.multiplicity > 1 {
        ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_preflight
    } else {
        ferric_mp2::oo_rimp2::oo_ri_mp2_preflight
    };
    check(
        mol,
        ferric_scf::lindep::retained_orbitals(sys.basis())?,
        dfbs.basis().nbasis(),
        cfg.mp2.frozen_core.resolve(mol),
        ferric_core::memory::resolve_budget_bytes(budget),
    )
    .map_err(|e| {
        CliError::verbatim(format!(
            "error: method.kind = \"oo-rimp2\": the orbital gradient does not fit the memory \
             budget; refused before the SCF.\n{e}\nhint: a smaller [mp2] auxbasis, more frozen \
             core ([mp2] frozen_core) or a larger [memory] budget_gb."
        ))
    })
}

/// SCS-MP2(2terfc) on a basis with no fitted parameters and no `r0`: the run
/// resolves them, but only after the SCF.
pub(crate) fn refuse_2terfc_without_parameters(
    cfg: &Config,
    _sys: &PreparedSystem,
    bs: &BasisSet,
    _budget: Option<usize>,
) -> Result<(), CliError> {
    ferric_mp2::terfc_r0::resolve_scs_2terfc(
        &bs.name,
        cfg.mp2.r0_bonded,
        cfg.mp2.r0_nonbonded,
        cfg.mp2.c_os,
        cfg.mp2.c_ss,
    )
    .map(drop)
    .map_err(|e| CliError::verbatim(format!("config error: [mp2] {e}")))
}
