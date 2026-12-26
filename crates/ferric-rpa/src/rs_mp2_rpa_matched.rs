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
//! Measured on linear alkanes in def2-SVP (erf 0.673 Å⁻¹), it takes more CPU
//! time than the exact run up to C16H34 at every cutoff tried, and less at
//! C20H42 and C24H50 only at `eps = 1e-4`, with errors of 33 and 40 mEh
//! (`site/src/methods/mp2.md`).
//!
//! ## Memory
//!
//! The pair integrals, the weights and the solver's vectors go to scratch disk
//! as the budget asks ([`MatchedMemory`]); the pattern, the search direction and
//! the element weights stay in memory. A budget that does not hold those is
//! refused when the pattern is known, before the vectors exist. No tier changes a
//! bit of the result.
//!
//! ## Not supported
//!
//! Open-shell references (the pair operator is closed shell) and formulation T
//! (its rings are not a subtraction from the MP2 energy).

use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{
    count_global, global, global_reservable_bytes, reserve_global, MemoryPool,
};
use ferric_core::memory::resolve_budget;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    check_eps, checked_vvhv, gram_partner_block, localized_spaces_lambda, AmplitudeLmp2Config,
};
use ferric_mp2::local_memory::{
    count_dressed_factor, decide_local_stores, dressed_factor_elems, exact_ragged_bytes,
    local_memory_check, local_storage_policy, spaces_elems, LocalMemoryModel, LocalRoute,
    LocalShapes,
};
use ferric_mp2::local_pairs::{dressed_local_factor, PairSystem, PairValues, Place};
use ferric_mp2::ragged::{amplitude_vector_bytes, largest_block_elems, Ragged};
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::store::{StoragePolicy, StoreWant, Tier};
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
    pub fn memory(&self) -> MatchedMemory {
        MatchedMemory { eps: self.eps }
    }

    /// What to tell a user who named the switch ratio (`named`) for a run that
    /// does not read it: `eps = 0` has no cutoff to smooth.
    pub fn unread_switch(&self, named: bool) -> Option<&'static str> {
        (named && self.eps == 0.0)
            .then_some("it has no effect at eps = 0, which keeps every element whole")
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

/// What the pair stage holds at its smallest tier, from the shapes alone: the
/// build of one dressed factor (the two factors never coexist), and at `eps = 0`
/// the complete pattern with the integrals of its assembly or the solve. At
/// `eps > 0` the pattern is not known yet; it is charged when it is, by the
/// same count, before the solver's vectors exist.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedMemory {
    /// The cutoff of the run.
    pub eps: f64,
}

impl LocalMemoryModel for MatchedMemory {
    /// The factors are not held beside the solve, as the shared route has them.
    fn route(&self) -> LocalRoute {
        LocalRoute::OwnIntegrals
    }

    fn eps(&self) -> f64 {
        self.eps
    }

    fn reserve_minimum(&self, s: &LocalShapes, plan: &mut MemoryPlan) -> String {
        let ov = s.no.saturating_mul(s.nv);
        plan.reserve(
            "dressed RI factor: (P|ia), its whitened copy and the metric",
            dressed_factor_elems(s.naux, ov),
            Lifetime::Transient,
        );
        if self.eps > 0.0 {
            return "pair pattern and solve on disk (charged when the pattern is known)".into();
        }
        let vector = ov.saturating_mul(ov);
        plan.reserve(
            "complete pair pattern and Fock blocks",
            (exact_ragged_bytes(s.no, s.nv) / 8).saturating_sub(vector),
            Lifetime::Resident,
        );
        // One worker's product: the factor of its partners, and their blocks.
        let partners = gram_partner_block(s.nv).min(s.no);
        let task = partners.saturating_mul(s.nv).saturating_mul(s.naux + s.nv);
        plan.reserve(
            "dressed RI factor, pair integrals and one product of the assembly",
            s.naux
                .saturating_mul(ov)
                .saturating_add(vector)
                .saturating_add(task),
            Lifetime::Transient,
        );
        let vectors = Vectors {
            weighted: false,
            elems: vector,
            block: s.nv.saturating_mul(s.nv),
        };
        // With no policy to read, the least of all.
        let memory = matches!(local_storage_policy(), Ok(StoragePolicy::Memory));
        let (tier, elems) = match memory {
            true => ("memory", vectors.in_memory()),
            false => ("disk", vectors.on_disk()),
        };
        plan.reserve("vectors of the solve", elems, Lifetime::Transient);
        format!("exact (eps = 0) solve in {tier}")
    }
}

/// The vectors of the solves over one pattern, in f64.
#[derive(Debug, Clone, Copy)]
struct Vectors {
    /// Whether the elements have weights.
    weighted: bool,
    /// One vector.
    elems: usize,
    /// Its largest block.
    block: usize,
}

/// The solver's vectors that may be on disk: `t`, `r` and `A p`.
const PCG_VECTORS: usize = 3;

impl Vectors {
    /// Whole in memory on every tier: the search direction, and with weights
    /// also the weights and the scaled direction. The product after the solve
    /// holds as many.
    fn whole(&self) -> usize {
        self.elems.saturating_mul(if self.weighted { 3 } else { 1 })
    }

    /// The value sets alive in a solve: its right-hand side, the integrals of
    /// the other solve, and the weights.
    fn sets(&self) -> usize {
        self.elems.saturating_mul(if self.weighted { 3 } else { 2 })
    }

    /// Everything in memory.
    fn in_memory(&self) -> usize {
        self.whole()
            .saturating_add(self.sets())
            .saturating_add(self.elems.saturating_mul(PCG_VECTORS))
    }

    /// The smallest tier: beside the whole vectors, two buffers of one block.
    /// Without weights a set read back whole needs its quarter-vector buffer
    /// where that is larger.
    fn on_disk(&self) -> usize {
        let blocks = self.block.saturating_mul(2);
        let buffers = match self.weighted {
            true => blocks,
            false => blocks.max(self.elems.div_ceil(4)),
        };
        self.whole().saturating_add(buffers)
    }
}

/// What the pair stage holds once its pattern is known, in f64: the count
/// behind its refusal and its tiers.
#[derive(Debug, Clone, Copy)]
struct PairStage {
    /// The localized spaces, the pattern and its Fock blocks.
    held: usize,
    /// The build of one dressed factor.
    factor: usize,
    vectors: Vectors,
}

impl PairStage {
    fn new(rg: &Ragged, s: &LocalShapes, weighted: bool) -> Self {
        Self {
            held: spaces_elems(s).saturating_add(rg.heap_bytes().div_ceil(8)),
            factor: dressed_factor_elems(s.naux, s.no.saturating_mul(s.nv)),
            vectors: Vectors {
                weighted,
                elems: amplitude_vector_bytes(rg) / 8,
                block: largest_block_elems(rg),
            },
        }
    }

    /// Bytes of the smallest tier: the long-range factor is built beside the
    /// pattern, with the Coulomb integrals on disk, or a solve runs there.
    fn least_bytes(&self) -> usize {
        let most = self.factor.max(self.vectors.on_disk());
        self.held.saturating_add(most).saturating_mul(8)
    }

    /// The tiers of the value sets and of the solver's vectors, the sets
    /// leaving memory first: a solve reads them once, and its own vectors in
    /// every iteration.
    ///
    /// # Errors
    /// A budget or pool below the least need, or below the need in memory when
    /// the storage policy allows no other tier.
    fn admit(&self, budget: Option<usize>) -> Result<(Tier, Tier), FerricError> {
        let (need, have) = (self.least_bytes(), resolve_budget(budget));
        if need > have.bytes {
            let gb = |b: usize| b as f64 / 1e9;
            return Err(FerricError::MemoryExhausted(format!(
                "RS-MP2-RPA (matched): no tier of the pair solve fits the memory budget: the \
                 smallest needs {:.3} GB ({need} bytes), the budget is {:.3} GB [source: {}]; \
                 refused before the solve.\n  localized spaces, pair pattern and Fock blocks: \
                 {:.3} GB\n  then the larger of the long-range RI factor, {:.3} GB, and the \
                 vectors of a solve that has the rest on disk, {:.3} GB (one vector: {:.3} GB)\n\
                 A larger [local] eps, more frozen core or a larger budget reduce or cover it.",
                gb(need),
                gb(have.bytes),
                have.source.label(),
                gb(8 * self.held),
                gb(8 * self.factor),
                gb(8 * self.vectors.on_disk()),
                gb(8 * self.vectors.elems),
            )));
        }
        // What other stages hold in the pool gives way here or refuses. The
        // stage itself is charged where it allocates.
        let others = |p: &MemoryPool| p.outstanding_bytes().saturating_sub(p.counted_bytes());
        if global().is_some_and(|p| others(&p).saturating_add(need) > p.capacity_bytes()) {
            drop(reserve_global("RS-MP2-RPA (matched) pair stage", need)?);
        }
        let left = have
            .bytes
            .min(global_reservable_bytes().unwrap_or(usize::MAX));

        let v = self.vectors;
        let mut plan = MemoryPlan::with_budget_bytes(left, "local rs-mp2-rpa pair solves");
        plan.reserve(
            "spaces, pattern, Fock blocks",
            self.held,
            Lifetime::Resident,
        );
        plan.reserve("weights, directions", v.whole(), Lifetime::Transient);
        // Beside the long-range factor only one set exists: what that phase
        // needs over the sets and vectors counted below.
        let later = v.sets().saturating_add(v.elems.saturating_mul(PCG_VECTORS));
        let factor = self.factor.saturating_add(v.elems).saturating_sub(later);
        plan.reserve("long-range RI factor", factor, Lifetime::Transient);
        let quarter = v.elems.div_ceil(4).max(v.block);
        let wants = [
            StoreWant::new("pair integrals and weights", v.sets(), 1, quarter),
            StoreWant::new("PCG vectors t, r, ap", PCG_VECTORS * v.elems, 1, quarter),
        ];
        match decide_local_stores(&mut plan, &wants) {
            Ok(d) => Ok((d[0].tier, d[1].tier)),
            Err(e) if matches!(local_storage_policy()?, StoragePolicy::Memory) => Err(e),
            // The least need fits, with narrower panels than the plan has.
            Err(_) => {
                eprintln!(
                    "[ferric] local rs-mp2-rpa: the pair integrals and the PCG vectors are kept \
                     on scratch disk, in narrow panels"
                );
                Ok((Tier::Disk, Tier::Disk))
            }
        }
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
        write!(f, "eps = {:e}, ", self.local.eps)?;
        if self.local.eps > 0.0 {
            write!(f, "switch_ratio = {}, ", self.local.switch_ratio)?;
        }
        write!(
            f,
            "{} of {} pairs, {:.1} of {} virtuals per pair, kept \
             fraction {:.4}",
            self.pairs, self.pairs_total, self.mean_domain, self.n_vir, self.kept_fraction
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
    let (e_mp2, dmp2, stats) = matched_second_order(aux, rhf, cfg, local)?;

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

/// The pair stage of [`rs_mp2_lr_rpa_matched_on`] without its checks and without
/// the ring: `(E_MP2[C], E_dMP2[lr])` and what was kept. For tests of its memory.
#[doc(hidden)]
pub fn matched_second_order(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    local: &MatchedLocal,
) -> Result<(f64, f64, MatchedStats), FerricError> {
    let budget = cfg.drpa.memory_budget_bytes;
    let lcfg = AmplitudeLmp2Config::plain_boys(local.eps, cfg.frozen_core, budget);
    second_order(aux, rhf, &lcfg, local, operators_from_cfg(cfg).lr)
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
    let shapes = LocalShapes::of_reference(mol, rhf, aux.basis().nbasis(), lcfg.frozen_core)?;
    let spaces = 8 * spaces_elems(&shapes);
    let ov = shapes.no * shapes.nv;
    let _spaces = count_global("localized spaces", spaces);
    let (vvhv, _) = checked_vvhv(mol, obs, sys.basis_set(), rhf, "local rs-mp2-rpa")?;
    let spec = lcfg.lambda_boys_spec();
    let sp = localized_spaces_lambda(mol, obs, rhf, lcfg.frozen_core, &vvhv, spec)?;
    let budget = lcfg.eri3_budget_bytes;
    // The AO blocks of a factor take the room its whitened copy needs later.
    let for_factor = Some(8 * dressed_factor_elems(shapes.naux, ov) + spaces);
    let place = |tier, budget_bytes| Place {
        tier: Some(tier),
        budget_bytes,
    };
    let (basis, orbitals) = ((obs, aux.basis()), (&sp.c_locc, &sp.c_vloc));
    let (pairs, j_c, (sets, vectors)) = {
        let _charge = count_dressed_factor(shapes.naux, ov);
        let b = dressed_local_factor(basis, Operator::coulomb(), orbitals, for_factor)?;
        let (f_oo, f_vv) = (sp.f_oo.clone(), sp.f_vv.clone());
        let pairs = PairSystem::from_factor(b.view(), f_oo, f_vv, local.eps, budget)?;
        let stage = PairStage::new(pairs.ragged(), &shapes, local.eps > 0.0);
        let tiers = stage.admit(budget)?;
        let j_c = pairs.values_from_factor(b.view(), place(tiers.0, budget))?;
        (pairs, j_c, tiers)
    };
    let at = place(sets, for_factor);
    // terf is Coulomb minus terfc; its Coulomb part is already here.
    let j_l = match ferric_mo::metric_factor::signed_split(lr) {
        None => pairs.values_of_operator(basis, lr, orbitals, at)?,
        Some((_, terfc)) => {
            let short = pairs.values_of_operator(basis, terfc, orbitals, at)?;
            pairs.combine(&[(1.0, &j_c), (-1.0, &short)], at)?
        }
    };
    let left = resolve_budget(budget).bytes.saturating_sub(spaces).max(1);
    let kept = Kept {
        weights: if local.eps == 0.0 {
            None
        } else {
            Some(pairs.switch_weights(&j_c, local.eps, local.switch_ratio, at)?)
        },
        pairs,
        sets: place(sets, Some(left)),
        vectors: place(vectors, Some(left)),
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
    /// Where value sets go.
    sets: Place,
    /// Where the solver's vectors go, and its solution.
    vectors: Place,
}

impl Kept {
    /// `(⟨t, J⟩, ⟨S t, J⟩, iterations)` for the amplitudes `t` of the
    /// integrals `j`, `S` the swap of the virtuals. In Hylleraas form: with `y`
    /// the solution for `b = w J` and `Ay` the operator on it, `⟨y, 2b − Ay⟩`
    /// and `⟨S y, 2b − Ay⟩`, whose errors are quadratic in the solver's.
    fn energies(&self, j: PairValues) -> Result<(f64, f64, usize), FerricError> {
        let (s, at) = (&self.pairs, self.sets);
        let w = self.weights.as_ref();
        let rhs = match w {
            None => j,
            Some(w) => {
                let rhs = j.times(w, at)?;
                drop(j);
                rhs
            }
        };
        let (y, info) = s.solve_switched(&rhs, w, (PAIR_RTOL, PAIR_MAX_ITER), self.vectors)?;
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
