//! SR-MP2 + LR-RPA with the amplitude-threshold (ε) local approximation.
//!
//! This module is the per-range orchestration only: it holds no local
//! algorithm. Everything that is not specific to the SR/LR range assembly is
//! the shared [`ferric_mp2::local_operators`] (the localization built once,
//! each operator's RI factor on it, the masked MP2 and masked dRPA with its
//! second-order term, the memory pre-flight and the ε validation), and the
//! assembly is `Rings::assemble`, the one the exact scan uses. What is left
//! here: which operators the ranges are (Coulomb, the point's long range and
//! short range), the refusals that belong to this method (terf, no
//! formulation), and the result type.
//!
//! ## Approximations of this route
//!
//! RI (global fit, the same aux basis and per-operator metric as the exact
//! scan; the local fitting-domain knobs `fit_radius_bohr` / `aux_tail_frac` of
//! the amplitude assembly are NOT enabled); ε-threshold amplitude masks on
//! `|(ia|jb)|` in the λ-Boys localized basis, per range (each operator has
//! its own pattern); dense VV-HV virtuals. Nothing else is truncated.
//!
//! ## Error behaviour (measured, `tests/rs_mp2_rpa_local.rs`)
//!
//! Local errors are one-sided and superlinear in ε. `Δ[r] = E_ring[r] −
//! dMP2[r]` is formed from the ring and the second-order term of the SAME
//! masked problem, so the second-order loss cancels inside each `Δ` and what
//! remains is the loss in the higher-order rings. For `MixedRings`, `Δ[C] − Δ[SR]`
//! subtracts two such losses with patterns of different operators; whether
//! they cancel is a measured property, not assumed. Measured on water
//! cc-pVDZ, ω = 0.42 Å⁻¹ (errors against the RI scan, Ha): at ε = 3e-3 the
//! two Δ errors are −4.2e-4 and −4.0e-4 and the difference `MixedRings` takes is −1.4e-5, a
//! 30-fold cancellation; at ε = 1e-4 they are −2.4e-6 and −1.3e-5 and the
//! cancellation is gone (difference 1.0e-5). The end-to-end error is
//! dominated by the local `E_MP2[C]` at large ε (`LrRings` 3.0e-3,
//! `MixedRings` 3.0e-3 at ε = 3e-3; 1.6e-5 and 2.6e-5 at 1e-4); log-log slopes over 3e-3..1e-4
//! are 1.54 (`LrRings`) and 1.40 (`MixedRings`): superlinear, as for the other local routes.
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
//! `[local]` knobs of the CLI local MP2 (integral-direct, virtual-space build).

use ferric_core::FerricError;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_mp2::local_operators::{LocalEps, LocalOperatorSession};
use ferric_scf::{PreparedAux, ScfResult};

use crate::rs_mp2_rpa::{
    Attenuator, RangeTerms, Rings, RsMp2RpaConfig, RsMp2RpaFormulation, RsMp2RpaResult, ScanPoint,
};

/// The explicit `[local]` setting of an RS-MP2-RPA run (the shared
/// [`LocalEps`]: ε and the PCG stop). There is no default: a local
/// approximation is never on unless the caller states its ε.
pub type RsMp2RpaLocal = LocalEps;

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
    ferric_scf::occupations::require_gap(sys.mol(), rhf, "local rs-mp2-rpa")?;
    let session = LocalOperatorSession::new(
        "RS-MP2-RPA",
        (sys.mol(), sys.basis(), sys.basis_set(), aux.basis()),
        rhf,
        local,
        (cfg.frozen_core, cfg.drpa.memory_budget_bytes),
    )?;
    let range = |op: Operator| -> Result<RangeTerms, FerricError> {
        let t = session.terms(op)?;
        Ok(RangeTerms {
            e_mp2: t.e_mp2,
            e_os: f64::NAN,
            e_ss: f64::NAN,
            e_ss_split: None,
            dmp2: t.dmp2,
            ring: Some(t.ring),
            local_response: None,
            ring_seconds: 0.0,
            setup_seconds: 0.0,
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
                lambda_boys: Some(session.lambda_boys()),
                local_maps: Some(local.maps()),
                ..rings.assemble(f, (rhf.energy, None))
            });
        }
    }
    Ok(out)
}

/// Refuse `lr_aux_threshold` and the local fit in it: every range has the full set here.
fn refuse_small_set(cfg: &RsMp2RpaConfig) -> Result<(), FerricError> {
    if cfg.lr_local_fit.is_some() {
        return Err(FerricError::unsupported(
            "rs-mp2-rpa local approximation with lr_local_fit".to_string(),
            "the amplitude mask has its own fit and response; the run without it takes \
             lr_local_fit and lr_propagator, with lr_aux_threshold",
        ));
    }
    if cfg.lr_aux_threshold.is_some() {
        return Err(FerricError::unsupported(
            "rs-mp2-rpa local approximation with lr_aux_threshold".to_string(),
            "each range is fitted in the full set here; the run without the amplitude mask takes \
             lr_aux_threshold",
        ));
    }
    Ok(())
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
    local.validate("rs-mp2-rpa")?;
    refuse_small_set(cfg)?;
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
