//! `lr-rings` SR-MP2 + LR-RPA with a local second order in which the long-range
//! subtraction is truncated like the MP2 energy it is taken from.
//!
//! ```text
//! E(K) = E_MP2[C](K) − E_dMP2[lr](K) + E_dRPA[lr]
//! ```
//!
//! Both second-order terms are solved on ONE set of kept elements
//! `(i, j, a, b)`, chosen by the Coulomb integrals. A dropped distant pair then
//! loses only its short-range and exchange energy: its long-range energy is
//! missing from both terms and cancels. The long-range dRPA is the canonical
//! one of [`crate::rs_mp2_rpa`], without an amplitude mask; a PDEP truncation
//! ([`crate::PdepRpaConfig::trunc_thresh`]) still applies to it. Derivation:
//! `book/src/26-rs-mp2-rpa/08-matched-local.md`.
//!
//! This is not the route of [`crate::rs_mp2_rpa_local`], which gives every
//! operator its own mask and masks the dRPA too. It holds no algorithm of its
//! own: the pattern, the smooth cutoff, the stored values and the solver are
//! [`ferric_mp2::local_pairs`].
//!
//! ## The cutoff
//!
//! The cutoff is that of every local method ([`ferric_mp2::cutoff::Cutoff`]),
//! on the Coulomb integrals `(ia|jb)` and `(ib|ja)` over the localized orbitals:
//! an element is whole where either reaches `eps`, dropped where both are at most
//! `eps / switch_ratio`, and weighted smoothly in between, so no element enters
//! or leaves with a step in the energy. `switch_ratio = 1` is the sharp mask.
//! The weights enter as a level shift on the diagonal of the pair equations,
//! the same one for both operators. `eps = 0` keeps everything and is
//! `lr-rings`.
//!
//! ## Approximations
//!
//! The RI fit of each operator in its own metric, as in the exact scan (terf:
//! Coulomb minus terfc), and the cutoff. The error has no sign: the matched
//! subtraction gives up the upper bound of local MP2.
//!
//! ## Memory
//!
//! The pair integrals and the solver's vectors go to scratch disk as the budget
//! asks ([`MatchedMemory`]); the pattern and one vector stay in memory. A budget
//! that does not hold those is refused when the pattern is known, before the
//! vectors exist. No tier changes a bit of the result.
//!
//! ## Not supported
//!
//! Open-shell references (the pair operator is closed shell), `mixed-rings` (its
//! rings are not a subtraction from the MP2 energy), the rings of all ranges, and
//! the smaller fitting set of the long range with its local fit and response.

use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{
    count_global, global, global_reservable_bytes, reserve_global, MemoryPool,
};
use ferric_core::memory::resolve_budget;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_mo::boys::LambdaBoysReport;
use ferric_mp2::certificate::LocalMaps;
use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use ferric_mp2::lmp2_amplitude::{checked_vvhv, gram_partner_block, localized_spaces_lambda};
use ferric_mp2::local_memory::{
    decide_local_stores, dressed_factor_elems, exact_ragged_bytes, local_memory_check,
    local_storage_policy, spaces_elems, LocalMemoryModel, LocalRoute, LocalShapes,
};
use ferric_mp2::local_pairs::{charged_local_factor, PairSystem, PairValues, Place};
use ferric_mp2::ragged::{amplitude_vector_bytes, complete_header_bytes, PairBlock, Ragged};
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::store::{StoragePolicy, StoreWant, Tier};
use std::sync::Arc;

use crate::rs_mp2_rpa::{
    long_range_ring, operators_from_cfg, RangeTerms, RingSelection, Rings, RsMp2RpaConfig,
    RsMp2RpaFormulation, RsMp2RpaResult,
};

const WHO: &str = "local rs-mp2-rpa (matched)";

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
    /// Elements are dropped at `eps / switch_ratio` (finite, ≥ 1; 1 is the sharp
    /// mask).
    pub switch_ratio: f64,
    /// λ of the λ-Boys occupied orbitals (Bohr²/Ha², ≥ 0; 0: plain Boys).
    pub lambda_boys: f64,
    /// The localization of the occupied orbitals (default Boys, the only one
    /// that reads `lambda_boys`).
    pub localization: ferric_mo::localize::OccupiedScheme,
}

impl MatchedLocal {
    /// Cutoff `eps` with the switch and the occupied orbitals of the other local
    /// methods.
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            localization: Default::default(),
        }
    }

    /// The memory model of the pair stage, for the checks before it.
    pub fn memory(&self) -> MatchedMemory {
        MatchedMemory { eps: self.eps }
    }

    /// The settings beside `eps` that define the energy. There is no Fock screen:
    /// the mask reads the bare integrals.
    pub fn maps(&self) -> LocalMaps {
        LocalMaps {
            switch_ratio: self.switch_ratio,
            fock_screen: None,
            lambda_boys: self.lambda_boys,
        }
    }

    fn cutoff(&self) -> Cutoff {
        Cutoff {
            eps: self.eps,
            ratio: self.switch_ratio,
        }
    }

    /// The ranges of `eps`, `switch_ratio` and `lambda_boys`.
    pub fn validate(&self) -> Result<(), FerricError> {
        self.cutoff().validate(WHO)?;
        ferric_mo::boys::check_lambda_boys(self.lambda_boys)
            .map_err(|e| FerricError::General(format!("{WHO}: {e}")))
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
            "dressed RI factor: (P|ia), its whitened copy, the metric and its factor",
            dressed_factor_elems(s.naux, ov),
            Lifetime::Transient,
        );
        if self.eps > 0.0 {
            return "pair pattern and solve on disk (charged when the pattern is known)".into();
        }
        let pairs = s.no.saturating_mul(s.no + 1) / 2;
        let block = s.nv.saturating_mul(s.nv);
        let vectors = Vectors {
            elems: ov.saturating_mul(ov),
            stored: pairs.saturating_mul(block),
        };
        plan.reserve(
            "complete pair pattern and Fock blocks",
            (exact_ragged_bytes(s.no, s.nv) / 8)
                .saturating_sub(vectors.stored)
                .saturating_add(complete_header_bytes(s.no).div_ceil(8))
                .saturating_add(fock_elems(s)),
            Lifetime::Resident,
        );
        plan.reserve(
            "dressed RI factor, pair integrals and one product of the assembly",
            assembly_elems(s, vectors),
            Lifetime::Transient,
        );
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

/// The pair system's own Fock blocks, in f64.
fn fock_elems(s: &LocalShapes) -> usize {
    (s.no.saturating_mul(s.no)).saturating_add(s.nv.saturating_mul(s.nv))
}

/// What the integrals of a pattern are made with at the least, in f64: the RI
/// factor, one block per stored pair (the pattern's own, or two panels of a value
/// set on disk), and the product of one worker with its share of the factor.
fn assembly_elems(s: &LocalShapes, vectors: Vectors) -> usize {
    let partners = gram_partner_block(s.nv).min(s.no);
    let task = partners.saturating_mul(s.nv).saturating_mul(s.naux + s.nv);
    s.naux
        .saturating_mul(s.no.saturating_mul(s.nv))
        .saturating_add(vectors.stored)
        .saturating_add(task)
}

/// The vectors of the solves over one pattern, in f64.
#[derive(Debug, Clone, Copy)]
struct Vectors {
    /// One value set: a block per ordered pair.
    elems: usize,
    /// One vector of the solver: a block per stored pair.
    stored: usize,
}

/// The solver's vectors that may be on disk: `t`, `r` and `A p`.
const PCG_VECTORS: usize = 3;
/// The most value sets alive at once: `J` of both operators, `t`, `A t` and
/// `2J − A t`.
const VALUE_SETS: usize = 5;

impl Vectors {
    /// Everything in memory: the value sets after a solve. During it there are
    /// two, and four vectors of half their size.
    fn in_memory(&self) -> usize {
        self.elems.saturating_mul(VALUE_SETS)
    }

    /// The solver's vectors in memory, the value sets on disk.
    fn solver_in_memory(&self) -> usize {
        self.stored
            .saturating_mul(PCG_VECTORS + 1)
            .max(self.on_disk())
    }

    /// The smallest tier: one value set read back whole, with the buffers of a
    /// quarter of it. The solver's direction and its panels are smaller.
    fn on_disk(&self) -> usize {
        self.elems.saturating_add(self.elems.div_ceil(4))
    }
}

/// What the pair stage holds once its pattern is known, in f64: the count
/// behind its refusal and its tiers.
#[derive(Debug, Clone, Copy)]
struct PairStage {
    /// The localized spaces, the pattern and its Fock blocks.
    held: usize,
    /// The build of one dressed factor, or the integrals made from it.
    factor: usize,
    vectors: Vectors,
}

impl PairStage {
    fn new(pairs: &PairSystem, s: &LocalShapes) -> Self {
        let rg = pairs.ragged();
        let vectors = Vectors {
            elems: ordered_elems(rg),
            stored: amplitude_vector_bytes(rg) / 8,
        };
        Self {
            held: spaces_elems(s)
                .saturating_add(rg.heap_bytes().div_ceil(8))
                .saturating_add(fock_elems(s)),
            factor: dressed_factor_elems(s.naux, s.no.saturating_mul(s.nv))
                .max(assembly_elems(s, vectors)),
            vectors,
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
                 {:.3} GB\n  then the larger of the long-range RI factor with its integrals, \
                 {:.3} GB, and the vectors of a solve that has the rest on disk, {:.3} GB (one \
                 set of pair values: {:.3} GB)\n\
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
        // Beside the long-range factor there is one value set.
        let all = v.in_memory().max(self.factor.saturating_add(v.elems));
        if self.fits("pair integrals", all, left)? {
            return Ok((Tier::Memory, Tier::Memory));
        }
        let solver = v.solver_in_memory().max(self.factor);
        match self.fits("PCG vectors t, r, ap", solver, left)? {
            true => Ok((Tier::Disk, Tier::Memory)),
            false => Ok((Tier::Disk, Tier::Disk)),
        }
    }

    /// Whether `left` bytes hold `elems` beside the pattern, of which all but the
    /// smallest tier could be on disk, under the storage policy.
    ///
    /// # Errors
    /// A policy that keeps tensors in memory, which `left` does not hold.
    fn fits(&self, what: &str, elems: usize, left: usize) -> Result<bool, FerricError> {
        let least = self.factor.max(self.vectors.on_disk());
        let mut plan = MemoryPlan::with_budget_bytes(left, "local rs-mp2-rpa pair solves");
        plan.reserve(
            "spaces, pattern, Fock blocks",
            self.held,
            Lifetime::Resident,
        );
        plan.reserve("smallest tier", least, Lifetime::Resident);
        let want = StoreWant::new(what, elems.saturating_sub(least), 1, 0);
        match decide_local_stores(&mut plan, &[want]) {
            Ok(d) => Ok(d[0].tier == Tier::Memory),
            Err(e) if matches!(local_storage_policy()?, StoragePolicy::Memory) => Err(e),
            Err(_) => Ok(false),
        }
    }
}

/// Elements of one value set over `rg`: its blocks for both orders of a pair.
fn ordered_elems(rg: &Ragged) -> usize {
    let of = |(p, pb): (usize, &PairBlock)| rg.orders(p) * pb.da.len() * pb.db.len();
    rg.pairs.iter().enumerate().map(of).sum()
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

/// `lr-rings` at the split of `cfg` with the matched local second order of
/// `local`, on the system `aux` was prepared on.
///
/// The MP2 energies of the short and the long range and all spin parts are not
/// computed: they are NaN in the result, and `e_corr_split` is `None`.
///
/// # Errors
/// An open-shell reference, a bad [`MatchedLocal`], what the route does not run
/// (the module docs' list), the checks of the exact scan, a memory budget below
/// the least tier, a cutoff that drops every element, and a pair solve that does
/// not converge.
pub fn rs_mp2_lr_rpa_matched_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    local: &MatchedLocal,
) -> Result<RsMp2RpaResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("rs_mp2_lr_rpa_matched_on", rhf)?;
    local.validate()?;
    refuse_unsupported(cfg)?;
    ferric_scf::occupations::require_gap(sys.mol(), rhf, "local rs-mp2-rpa")?;
    // Both stages refuse a budget they cannot run in before the first integral
    // of either: the pair stage here, the ring at its start.
    let budget = cfg.drpa.memory_budget_bytes;
    let shapes = LocalShapes::of_reference(sys.mol(), rhf, aux.basis().nbasis(), cfg.frozen_core)?;
    local_memory_check("RS-MP2-RPA (matched)", &local.memory(), &shapes, budget)?;
    let point = operators_from_cfg(cfg);
    let ring = long_range_ring((sys.mol(), sys.basis(), aux.basis()), rhf, cfg, &point)?;
    let (e_mp2, dmp2, stats, lambda_boys) = second_order(aux, rhf, cfg, local, point.lr)?;

    let absent = RangeTerms::ABSENT;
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
        e_corr_split: None,
        local_eps: Some(local.eps),
        local_maps: Some(local.maps()),
        lambda_boys: Some(lambda_boys),
        matched: Some(stats),
        ..rings.assemble(RsMp2RpaFormulation::LrRings, (rhf.energy, None))
    })
}

/// The settings of `cfg` this route does not read, each refused by name.
fn refuse_unsupported(cfg: &RsMp2RpaConfig) -> Result<(), FerricError> {
    let what = |with: &str| format!("rs-mp2-rpa matched local approximation with {with}");
    if cfg.formulation != RsMp2RpaFormulation::LrRings {
        return Err(FerricError::unsupported(
            what(&format!("formulation {}", cfg.formulation.name())),
            "the matched subtraction belongs to lr-rings, where the second-order long-range \
             ring is taken out of the MP2 energy",
        ));
    }
    if cfg.rings == RingSelection::All {
        return Err(FerricError::unsupported(
            what("rings = all"),
            "only the long-range ring is computed; the run without the local approximation \
             gives the rings of all ranges",
        ));
    }
    let small = [
        (cfg.lr_aux_threshold.is_some(), "lr_aux_threshold"),
        (
            cfg.lr_local_fit.is_some(),
            "lr_local_fit (and lr_propagator)",
        ),
    ];
    match small.iter().find(|(set, _)| *set) {
        None => Ok(()),
        Some((_, key)) => Err(FerricError::unsupported(
            what(key),
            "the long-range second order and the dRPA are fitted in the full set here; the run \
             without the local approximation takes it",
        )),
    }
}

/// The energy at the split of `cfg`: the exact run, or with `local` the matched
/// one.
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
    let lr = operators_from_cfg(cfg).lr;
    second_order(aux, rhf, cfg, local, lr).map(|(e_mp2, dmp2, stats, _)| (e_mp2, dmp2, stats))
}

/// `(E_MP2[C], E_dMP2[lr])` on the kept set of `local`, what it kept, and what the
/// occupied localization did.
fn second_order(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    local: &MatchedLocal,
    lr: Operator,
) -> Result<(f64, f64, MatchedStats, LambdaBoysReport), FerricError> {
    let sys = aux.system();
    let (mol, obs) = (sys.mol(), sys.basis());
    let budget = cfg.drpa.memory_budget_bytes;
    let shapes = LocalShapes::of_reference(mol, rhf, aux.basis().nbasis(), cfg.frozen_core)?;
    let spaces = 8 * spaces_elems(&shapes);
    let ov = shapes.no * shapes.nv;
    let _spaces = count_global("localized spaces", spaces);
    let (vvhv, _) = checked_vvhv(mol, obs, sys.basis_set(), rhf, "local rs-mp2-rpa")?;
    let occupied = ferric_mo::boys::LambdaBoysSpec {
        scheme: local.localization,
        ..local.lambda_boys.into()
    };
    let sp = localized_spaces_lambda(mol, obs, rhf, cfg.frozen_core, &vvhv, occupied)?;
    // The AO blocks of a factor take the room its whitened copy needs later.
    let for_factor = Some(8 * dressed_factor_elems(shapes.naux, ov) + spaces);
    let place = |tier, budget_bytes| Place {
        tier: Some(tier),
        budget_bytes,
    };
    let (basis, orbitals) = ((obs, aux.basis()), (&sp.c_locc, &sp.c_vloc));
    let (pairs, j_c, (sets, vectors)) = {
        let (b, _charge) = charged_local_factor(basis, Operator::coulomb(), orbitals, for_factor)?;
        let pairs = PairSystem::from_spaces(b.view(), &sp, local.cutoff(), budget).map_err(
            |e| match e {
                FerricError::General(m) => FerricError::General(format!("{WHO}: {m}")),
                e => e,
            },
        )?;
        let tiers = PairStage::new(&pairs, &shapes).admit(budget)?;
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
        pairs,
        sets: place(sets, Some(left)),
        vectors: place(vectors, Some(left)),
    };
    let (direct, exchange, it_c) = kept.energies(j_c)?;
    let e_mp2 = exchange - 2.0 * direct;
    let (direct, _, it_l) = kept.energies(j_l)?;
    let stats = kept.stats(local, [it_c, it_l]);
    Ok((e_mp2, -2.0 * direct, stats, sp.lambda_boys))
}

/// The kept elements; the pair system carries their weights.
struct Kept {
    pairs: Arc<PairSystem>,
    /// Where value sets go.
    sets: Place,
    /// Where the solver's vectors go, and its solution.
    vectors: Place,
}

impl Kept {
    /// `(⟨t, J⟩, ⟨S t, J⟩, iterations)` for the amplitudes `t` of the
    /// integrals `j`, `S` the swap of the virtuals. In Hylleraas form: with `A`
    /// the operator of the pair system, `⟨t, 2J − At⟩` and `⟨S t, 2J − At⟩`,
    /// whose errors are quadratic in the solver's.
    fn energies(&self, j: PairValues) -> Result<(f64, f64, usize), FerricError> {
        let (s, at) = (&self.pairs, self.sets);
        let in_sets = |t: PairValues| match t.tier() == at.tier.unwrap_or(t.tier()) {
            true => Ok(t),
            false => s.combine(&[(1.0, &t)], at),
        };
        let (t, info) = s.solve(&j, PAIR_RTOL, PAIR_MAX_ITER, self.vectors)?;
        if !info.converged {
            return Err(FerricError::Convergence(format!(
                "{WHO}: the pair amplitudes did not converge in {} iterations \
                 (relative residual {:.2e}, wanted {PAIR_RTOL:.0e})",
                info.iterations, info.relres
            )));
        }
        let t = in_sets(t)?;
        let at_t = s.matvec(&t, at)?;
        let v = s.combine(&[(2.0, &j), (-1.0, &at_t)], at)?;
        drop((j, at_t));
        let direct = t.dot(&v)?;
        Ok((direct, t.swap(at)?.dot(&v)?, info.iterations))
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
