//! Formulation B of SR-MP2 + LR-RPA with a local second order in which the
//! long-range subtraction is truncated like the MP2 energy it is taken from.
//!
//! ```text
//! E_B(K) = E_MP2[C](K) − E_dMP2[lr](K) + E_dRPA[lr]
//! ```
//!
//! Both second-order terms are solved on ONE set of kept elements
//! `(i, j, a, b)`, chosen by the Coulomb integrals. A dropped distant pair then
//! loses only its short-range and exchange energy: its long-range energy is
//! missing from both terms and cancels. The long-range dRPA is the canonical
//! one of [`crate::rs_mp2_rpa`], not truncated. Derivation:
//! `book/src/26-rs-mp2-rpa/08-matched-local.md`.
//!
//! This is not the route of [`crate::rs_mp2_rpa_local`], which gives every
//! operator its own mask and truncates the dRPA too. It holds no algorithm of
//! its own: the pattern, the stored values, the smooth cutoff and the solver
//! are [`ferric_mp2::local_pairs`].
//!
//! ## The cutoff
//!
//! `eps` acts on `g`, the root mean square of `(ia|jb)` and `(ib|ja)` over the
//! localized orbitals (Hartree). An element with `g ≤ eps` is dropped, one with
//! `g ≥ switch_ratio · eps` is kept whole, and in between its weight falls
//! smoothly, so no element enters or leaves with a step in the energy. The
//! price is a larger error than a hard cutoff has on the same elements.
//! `eps = 0` keeps everything and is formulation B.
//!
//! ## Approximations
//!
//! The RI fit of each operator in its own metric, as in the exact scan (terf:
//! Coulomb minus terfc), and the cutoff. The error has no sign: the matched
//! subtraction gives up the upper bound of local MP2.
//!
//! ## Not supported
//!
//! Open-shell references (the pair operator is closed shell) and formulation T
//! (its rings are not a subtraction from the MP2 energy).

use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    check_eps, checked_vvhv, localized_spaces_lambda, AmplitudeLmp2Config, LocalMp2Memory,
};
use ferric_mp2::local_memory::{local_memory_check, LocalRoute, LocalShapes};
use ferric_mp2::local_pairs::{dressed_local_factor, PairSystem, PairValues, Place};
use ferric_scf::{PreparedAux, ScfResult};
use std::sync::Arc;

use crate::rs_mp2_rpa::{
    long_range_ring, operators_from_cfg, RangeTerms, Rings, RsMp2RpaConfig, RsMp2RpaFormulation,
    RsMp2RpaResult,
};

/// The default of [`MatchedLocal::switch_ratio`].
pub const SWITCH_RATIO_DEFAULT: f64 = 3.0;

/// Relative residual of the two pair solves. The energies are in Hylleraas
/// form, so their error is quadratic in it.
const PAIR_RTOL: f64 = 1e-8;
/// Far above the 20 to 30 iterations these solves take.
const PAIR_MAX_ITER: usize = 200;

/// The setting of a matched local run. `eps` has no default: the
/// approximation is never on unless the caller states it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedLocal {
    /// Cutoff on the Coulomb integrals, Hartree (finite, ≥ 0; 0 keeps all).
    pub eps: f64,
    /// Elements are kept whole from `switch_ratio · eps` on (finite, > 1).
    pub switch_ratio: f64,
}

impl MatchedLocal {
    /// Cutoff `eps` with the default switch.
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            switch_ratio: SWITCH_RATIO_DEFAULT,
        }
    }

    /// The memory model of the pair stage, for the checks before it.
    pub fn memory(&self) -> LocalMp2Memory {
        LocalMp2Memory {
            eps: self.eps,
            route: LocalRoute::GlobalFactor,
            mask_certificate: false,
        }
    }

    /// `eps` finite and ≥ 0, the ratio finite and > 1.
    pub fn validate(&self) -> Result<(), FerricError> {
        check_eps("rs-mp2-rpa matched local: eps", self.eps).map_err(FerricError::General)?;
        if self.switch_ratio > 1.0 && self.switch_ratio.is_finite() {
            return Ok(());
        }
        Err(FerricError::General(format!(
            "rs-mp2-rpa matched local: the switch ratio must be finite and > 1, got {}",
            self.switch_ratio
        )))
    }
}

/// What a matched local run kept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedStats {
    /// The setting of the run.
    pub local: MatchedLocal,
    /// Kept pairs `i ≤ j`.
    pub pairs: usize,
    /// All pairs `i ≤ j`.
    pub pairs_total: usize,
    /// Mean number of virtuals of a kept pair.
    pub mean_domain: f64,
    /// Virtual orbitals.
    pub n_vir: usize,
    /// Kept elements over `(n_occ n_vir)²`.
    pub kept_fraction: f64,
    /// CG iterations of the Coulomb and the long-range solve.
    pub iterations: [usize; 2],
}

impl std::fmt::Display for MatchedStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "eps = {:e}, switch_ratio = {}, {} of {} pairs, {:.1} of {} virtuals per pair, kept \
             fraction {:.4}",
            self.local.eps,
            self.local.switch_ratio,
            self.pairs,
            self.pairs_total,
            self.mean_domain,
            self.n_vir,
            self.kept_fraction
        )
    }
}

/// Formulation B at the split of `cfg` with the matched local second order of
/// `local`, on the system `aux` was prepared on.
///
/// The MP2 energies of the short and the long range and all spin parts are not
/// computed: they are NaN in the result, and `e_corr_naive` is `None`.
///
/// # Errors
/// An open-shell reference, formulation T, a bad `eps` or switch ratio, the
/// checks of the exact scan, a memory budget below the least tier, and a pair
/// solve that does not converge.
pub fn rs_mp2_lr_rpa_matched_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    local: &MatchedLocal,
) -> Result<RsMp2RpaResult, FerricError> {
    const WHO: &str = "RS-MP2-RPA (matched)";
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("rs_mp2_lr_rpa_matched_on", rhf)?;
    local.validate()?;
    if cfg.formulation != RsMp2RpaFormulation::DeltaLr {
        return Err(FerricError::unsupported(
            "rs-mp2-rpa matched local approximation with coupled rings".to_string(),
            "the matched subtraction belongs to formulation B (delta-lr), where the second-order \
             long-range ring is taken out of the MP2 energy",
        ));
    }
    ferric_scf::occupations::require_gap(sys.mol(), rhf, "local rs-mp2-rpa")?;
    // Both stages refuse a budget they cannot run in before the first integral
    // of either: the pair stage here, the ring at its start.
    let budget = cfg.drpa.memory_budget_bytes;
    let shapes = LocalShapes::of_reference(sys.mol(), rhf, aux.basis().nbasis(), cfg.frozen_core)?;
    local_memory_check(WHO, &local.memory(), &shapes, budget)?;
    let point = operators_from_cfg(cfg);
    let ring = long_range_ring((sys.mol(), sys.basis(), aux.basis()), rhf, cfg, &point)?;
    let lcfg = AmplitudeLmp2Config::plain_boys(local.eps, cfg.frozen_core, budget);
    let (e_mp2, dmp2, stats) = second_order(aux, rhf, &lcfg, local, point.lr)?;

    let absent = RangeTerms {
        e_mp2: f64::NAN,
        e_os: f64::NAN,
        e_ss: f64::NAN,
        e_ss_split: None,
        dmp2: f64::NAN,
        ring: None,
    };
    let rings = Rings {
        terms: [
            RangeTerms { e_mp2, ..absent },
            RangeTerms {
                dmp2,
                ring: Some(ring),
                ..absent
            },
            absent,
        ],
    };
    Ok(RsMp2RpaResult {
        e_corr_naive: None,
        local_eps: Some(local.eps),
        matched: Some(stats),
        ..rings.assemble(RsMp2RpaFormulation::DeltaLr, (rhf.energy, None))
    })
}

/// Formulation B at the split of `cfg`: the exact run, or with `local` the
/// matched one.
///
/// # Errors
/// Those of [`crate::rs_mp2_lr_rpa_on`] or of [`rs_mp2_lr_rpa_matched_on`].
pub fn rs_mp2_lr_rpa_point_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    local: Option<&MatchedLocal>,
) -> Result<RsMp2RpaResult, FerricError> {
    match local {
        None => crate::rs_mp2_rpa::rs_mp2_lr_rpa_on(aux, rhf, cfg),
        Some(local) => rs_mp2_lr_rpa_matched_on(aux, rhf, cfg, local),
    }
}

/// `(E_MP2[C], E_dMP2[lr])` on the kept set of `local`.
fn second_order(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    lcfg: &AmplitudeLmp2Config,
    local: &MatchedLocal,
    lr: Operator,
) -> Result<(f64, f64, MatchedStats), FerricError> {
    let sys = aux.system();
    let (mol, obs) = (sys.mol(), sys.basis());
    let (vvhv, _) = checked_vvhv(mol, obs, sys.basis_set(), rhf, "local rs-mp2-rpa")?;
    let spec = lcfg.lambda_boys_spec();
    let sp = localized_spaces_lambda(mol, obs, rhf, lcfg.frozen_core, &vvhv, spec)?;
    let budget = lcfg.eri3_budget_bytes;
    let at = Place {
        tier: None,
        budget_bytes: budget,
    };
    let (basis, orbitals) = ((obs, aux.basis()), (&sp.c_locc, &sp.c_vloc));
    let (pairs, j_c) = {
        let b = dressed_local_factor(basis, Operator::coulomb(), orbitals, budget)?;
        let (f_oo, f_vv) = (sp.f_oo.clone(), sp.f_vv.clone());
        let pairs = PairSystem::from_factor(b.view(), f_oo, f_vv, local.eps, budget)?;
        let j_c = pairs.values_from_factor(b.view(), at)?;
        (pairs, j_c)
    };
    // terf is Coulomb minus terfc; its Coulomb part is already here.
    let j_l = match ferric_mo::metric_factor::signed_split(lr) {
        None => pairs.values_of_operator(basis, lr, orbitals, at)?,
        Some((_, terfc)) => {
            let short = pairs.values_of_operator(basis, terfc, orbitals, at)?;
            pairs.combine(&[(1.0, &j_c), (-1.0, &short)], at)?
        }
    };
    let kept = Kept {
        weights: if local.eps == 0.0 {
            None
        } else {
            Some(pairs.switch_weights(&j_c, local.eps, local.switch_ratio, at)?)
        },
        pairs,
        at,
    };
    let (direct, exchange, it_c) = kept.energies(j_c)?;
    let e_mp2 = exchange - 2.0 * direct;
    let (direct, _, it_l) = kept.energies(j_l)?;
    let stats = kept.stats(local, [it_c, it_l]);
    Ok((e_mp2, -2.0 * direct, stats))
}

/// The kept elements and their weights (`None`: all 1).
struct Kept {
    pairs: Arc<PairSystem>,
    weights: Option<PairValues>,
    at: Place,
}

impl Kept {
    /// `(⟨t, J⟩, ⟨S t, J⟩, iterations)` for the amplitudes `t` of the
    /// integrals `j`, `S` the swap of the virtuals. In Hylleraas form: with `y`
    /// the solution for `b = w J` and `Ay` the operator on it, `⟨y, 2b − Ay⟩`
    /// and `⟨S y, 2b − Ay⟩`, whose errors are quadratic in the solver's.
    fn energies(&self, j: PairValues) -> Result<(f64, f64, usize), FerricError> {
        let (s, at) = (&self.pairs, self.at);
        let w = self.weights.as_ref();
        let rhs = match w {
            None => j,
            Some(w) => j.times(w, at)?,
        };
        let (y, info) = s.solve_switched(&rhs, w, (PAIR_RTOL, PAIR_MAX_ITER), at)?;
        if !info.converged {
            return Err(FerricError::General(format!(
                "local rs-mp2-rpa: the pair amplitudes did not converge in {} iterations \
                 (relative residual {:.2e}, wanted {PAIR_RTOL:.0e})",
                info.iterations, info.relres
            )));
        }
        let ay = s.matvec_switched(&y, w, at)?;
        let v = s.combine(&[(2.0, &rhs), (-1.0, &ay)], at)?;
        drop((rhs, ay));
        let direct = y.dot(&v)?;
        Ok((direct, y.swap(at)?.dot(&v)?, info.iterations))
    }

    fn stats(&self, local: &MatchedLocal, iterations: [usize; 2]) -> MatchedStats {
        let (s, all) = (&self.pairs, self.pairs.pairs());
        let domains: usize = (0..all.len())
            .filter_map(|p| s.virtuals(p))
            .map(<[usize]>::len)
            .sum();
        MatchedStats {
            local: *local,
            pairs: all.iter().filter(|(i, j)| i <= j).count(),
            pairs_total: s.n_occ() * (s.n_occ() + 1) / 2,
            mean_domain: domains as f64 / all.len() as f64,
            n_vir: s.n_vir(),
            kept_fraction: s.kept_fraction(),
            iterations,
        }
    }
}
