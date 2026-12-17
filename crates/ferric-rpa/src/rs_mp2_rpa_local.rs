//! SR-MP2 + LR-RPA with the amplitude-threshold (ε) local approximation.
//!
//! This module only wires the existing local machinery to the per-range
//! formulation tables of [`crate::rs_mp2_rpa`]; it holds no local algorithm of
//! its own:
//!
//! - the localization (Boys occupieds, VV-HV virtuals, localized Fock blocks)
//!   is built ONCE ([`ferric_mp2::lmp2_amplitude::localized_spaces_lambda`])
//!   and shared by every range and every scan point;
//! - each range's RI factor `(P|op|ia)` with its own metric is
//!   [`ferric_mp2::lmp2_amplitude::assemble_basis_on_spaces`], the same
//!   `V_op^{-1/2}` fit the exact scan uses, so ε → 0 is the RI scan, not an
//!   exact-ERI number;
//! - the range's local MP2 is
//!   [`ferric_mp2::lmp2_amplitude::amplitude_lmp2_from_basis`];
//! - the range's local dRPA ring and its own second-order term (the masked
//!   `dMP2`, same ε pattern) are
//!   [`ferric_mp2::drpa_amplitude::amplitude_drpa_on_basis`];
//! - the assembly is [`Rings::assemble`], the one the exact scan uses.
//!
//! ## Approximations of this route
//!
//! RI (global fit, the same aux basis and per-operator metric as the exact
//! scan; the local fitting-domain knobs `fit_radius_bohr` / `aux_tail_frac` of
//! the amplitude assembly are NOT enabled); ε-threshold amplitude masks on
//! `|(ia|jb)|` in the plain-Boys localized basis, per range (each operator has
//! its own pattern); dense VV-HV virtuals. Nothing else is truncated.
//!
//! ## Error behaviour (measured, `tests/rs_mp2_rpa_local.rs`)
//!
//! Local errors are one-sided and superlinear in ε. `Δ[r] = E_ring[r] −
//! dMP2[r]` is formed from the ring and the second-order term of the SAME
//! masked problem, so the second-order loss cancels inside each `Δ` and what
//! remains is the loss in the higher-order rings. For T, `Δ[C] − Δ[SR]`
//! subtracts two such losses with patterns of different operators; whether
//! they cancel is a measured property, not assumed. Measured on water
//! cc-pVDZ, ω = 0.42 Å⁻¹ (errors against the RI scan, Ha): at ε = 3e-3 the
//! two Δ errors are −4.2e-4 and −4.0e-4 and T's difference is −1.4e-5, a
//! 30-fold cancellation; at ε = 1e-4 they are −2.4e-6 and −1.3e-5 and the
//! cancellation is gone (T's difference 1.0e-5). The end-to-end error is
//! dominated by the local `E_MP2[C]` at large ε (B 3.0e-3, T 3.0e-3 at
//! ε = 3e-3; B 1.6e-5, T 2.6e-5 at 1e-4); log-log slopes over 3e-3..1e-4
//! are 1.54 (B) and 1.40 (T): superlinear, as for the other local routes.
//! One system and one ω: a measurement, not a bound.
//!
//! The RI scan's frequency quadrature (20 Gauss-Legendre points by default)
//! is 3e-6 Ha from the exact-in-frequency Riccati energy on this system, so
//! the ε → 0 limit of this route is the RI scan at a converged quadrature.
//!
//! ## Not supported
//!
//! The terf long range (signed factor `[B_C; B_terfc]`: the amplitude solvers
//! whiten with one positive-definite metric and have no signed-factor path);
//! open-shell references (the amplitude solvers are closed shell); the other
//! `[local]` knobs of the CLI local MP2 (λ-Boys, Fock screen, integral-direct,
//! virtual-space build), which stay at the plain-mask defaults here.

use ferric_core::FerricError;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_mp2::drpa_amplitude::{
    amplitude_drpa_on_basis, exact_drpa_peak_bytes, AmplitudeDrpaConfig,
};
use ferric_mp2::lmp2_amplitude::{
    amplitude_lmp2_from_basis, assemble_basis_on_spaces, checked_vvhv, localized_spaces_lambda,
    AmplitudeLmp2Config, CgEnergyTarget,
};
use ferric_scf::{PreparedAux, ScfResult};

use crate::rs_mp2_rpa::{
    Attenuator, RangeTerms, Rings, RsMp2RpaConfig, RsMp2RpaFormulation, RsMp2RpaResult, ScanPoint,
};

/// The explicit `[local]` setting of an RS-MP2-RPA run. There is no default:
/// a local approximation is never on unless the caller states its ε.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RsMp2RpaLocal {
    /// Amplitude threshold ε on `|(ia|jb)|` (finite, ≥ 0); 0 keeps every
    /// amplitude and reproduces the RI scan.
    pub eps: f64,
    /// Stop of the local-MP2 PCG (its own tolerance, independent of ε).
    pub cg_energy_target: CgEnergyTarget,
}

impl RsMp2RpaLocal {
    /// Local at threshold `eps`, the PCG at the library's default energy target.
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            cg_energy_target: CgEnergyTarget::default(),
        }
    }
}

/// [`crate::rs_mp2_lr_rpa_points_on`] with every range's MP2 and dRPA under
/// the ε local approximation of `local`. One result per (point,
/// formulation), point-major.
///
/// Every range's ring is computed (the local route has no `rings = "needed"`
/// saving: the masked `dMP2` shares the ring's assembly, and the ring is one
/// more solve on it). `RangeTerms::e_os` / `e_ss` are NaN: the amplitude MP2
/// solver returns the total only.
///
/// # Errors
/// An open-shell reference, the terf attenuator or a terf point, a negative
/// or non-finite ε, and the checks of the exact scan.
pub fn rs_mp2_lr_rpa_local_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    local: &RsMp2RpaLocal,
    points: &[ScanPoint],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("rs_mp2_lr_rpa_local_on", rhf)?;
    refuse_unsupported(cfg, local, points, formulations)?;
    let (mol, obs, dfbs) = (sys.mol(), sys.basis(), aux.basis());
    let budget = cfg.drpa.memory_budget_bytes;
    let lcfg = AmplitudeLmp2Config {
        cg_energy_target: local.cg_energy_target,
        fock_screen: None,
        ..AmplitudeLmp2Config::plain_boys(local.eps, cfg.frozen_core, budget)
    };
    let dcfg = AmplitudeDrpaConfig {
        eps: local.eps,
        frozen_core: cfg.frozen_core,
        eri3_budget_bytes: budget,
        // DIIS as every production amplitude-dRPA run (the plain damped
        // iteration misses 1e-12 inside 500 steps on water).
        diis: Some(6),
        ..Default::default()
    };
    // The localization is operator- and point-independent: built once.
    let (vvhv, _) = checked_vvhv(mol, obs, sys.basis_set(), rhf, "rs_mp2_rpa_local")?;
    preflight(
        (mol, obs, dfbs),
        (vvhv.c_vloc.ncols(), cfg, local, &dcfg),
        cfg.drpa.memory_budget_bytes,
    )?;
    let t_loc = std::time::Instant::now();
    let spaces = localized_spaces_lambda(
        mol,
        obs,
        rhf,
        cfg.frozen_core,
        &vvhv,
        lcfg.lambda_boys_spec(),
    )?;
    let t_loc_s = t_loc.elapsed().as_secs_f64();
    let range = |op: Operator| -> Result<RangeTerms, FerricError> {
        let lb = assemble_basis_on_spaces((obs, dfbs), op, (&spaces, &vvhv), budget, t_loc_s)?;
        let mp2 = amplitude_lmp2_from_basis(
            (mol, obs, dfbs),
            op,
            rhf,
            (&lcfg, &vvhv),
            &lb,
            std::time::Instant::now(),
        )?;
        let (ring, second) = amplitude_drpa_on_basis((mol, obs, dfbs), op, rhf, &dcfg, &lb, true)?;
        Ok(RangeTerms {
            e_mp2: mp2.e_corr,
            e_os: f64::NAN,
            e_ss: f64::NAN,
            e_ss_split: None,
            dmp2: second.expect("second order requested"),
            ring: Some(ring.e_corr),
        })
    };
    let full = range(Operator::coulomb())?;
    let mut out = Vec::with_capacity(points.len() * formulations.len());
    for p in points {
        let rings = Rings {
            terms: [full, range(p.lr)?, range(p.sr)?],
        };
        for &f in formulations {
            out.push(RsMp2RpaResult {
                local_eps: Some(local.eps),
                ..rings.assemble(f, rhf.energy)
            });
        }
    }
    Ok(out)
}

/// The pre-flight the local route runs before any 3-index tensor exists:
/// refuse a run whose resident planes cannot fit the budget.
///
/// Charged here: the RI factor `(P|op|ia)` and metric of ONE operator (the
/// route holds one operator's basis at a time and drops it before the next),
/// and, at ε = 0 where the pattern keeps everything, the dRPA Riccati peak
/// ([`exact_drpa_peak_bytes`], the closed form the exact local-dRPA callers
/// use). At ε > 0 the ragged sets and the solve are smaller than that bound
/// and are charged by the solvers themselves when they are built
/// (`charge_mo_side` in `riccati_masked_solve` and the LMP2 assembly), so
/// charging the bound there would refuse runs that fit.
fn preflight(
    (mol, obs, dfbs): (
        &ferric_core::mol::Molecule,
        &ferric_integrals::basis_bridge::PreparedBasis,
        &ferric_integrals::basis_bridge::PreparedBasis,
    ),
    (nv, cfg, local, dcfg): (usize, &RsMp2RpaConfig, &RsMp2RpaLocal, &AmplitudeDrpaConfig),
    budget: Option<usize>,
) -> Result<(), FerricError> {
    let nocc = (mol.nelec() as usize) / 2;
    let no = ferric_mp2::rimp2::active_occ(nocc, cfg.frozen_core)?;
    let naux = dfbs.nbasis();
    let factor = naux.saturating_mul(no).saturating_mul(nv).saturating_mul(8);
    let metric = naux.saturating_mul(naux).saturating_mul(8);
    let ring = if local.eps == 0.0 {
        exact_drpa_peak_bytes(no, nv, dcfg.diis)
    } else {
        0
    };
    ferric_core::memory::check_alloc(
        &format!(
            "RS-MP2-RPA local preflight (naux={naux}, no={no}, nv={nv}, nbasis={}, eps={:e}; \
             RI factor + metric of one operator{})",
            obs.nbasis(),
            local.eps,
            if ring > 0 { " + exact dRPA peak" } else { "" }
        ),
        factor.saturating_add(metric).saturating_add(ring),
        ferric_core::memory::resolve_budget_bytes(budget),
    )
}

fn refuse_unsupported(
    cfg: &RsMp2RpaConfig,
    local: &RsMp2RpaLocal,
    points: &[ScanPoint],
    formulations: &[RsMp2RpaFormulation],
) -> Result<(), FerricError> {
    if formulations.is_empty() {
        return Err(FerricError::General(
            "rs-mp2-rpa needs at least one formulation".into(),
        ));
    }
    if !(local.eps.is_finite() && local.eps >= 0.0) {
        return Err(FerricError::General(format!(
            "rs-mp2-rpa local: eps must be finite and >= 0 (got {})",
            local.eps
        )));
    }
    if cfg.attenuator == Attenuator::Terf
        || points
            .iter()
            .any(|p| matches!(p.lr.kind, OperatorKind::Terf))
    {
        return Err(FerricError::unsupported(
            "rs-mp2-rpa local approximation with the terf split".to_string(),
            "the terf long range is the signed factor [B_C; B_terfc] (terf is not positive \
             definite); the amplitude solvers whiten with one positive-definite metric and have \
             no signed-factor path under masking. Use attenuator = erf, or run terf exactly \
             (no [local])",
        ));
    }
    Ok(())
}
