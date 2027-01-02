//! What the amplitude-threshold local coupled-cluster methods share: the
//! doubles residual on the ragged pair blocks, its DIIS solve, and the in-core
//! and integral-direct drivers that build the integrals and admit the memory.
//!
//! The doubles equation of local CCD,
//!
//! ```text
//! R = D + F(T) + HH(T) + PP(T) + P{F'vv T − T F'oo + W1 U − W2 T − S(W2 T̃)},
//! ```
//!
//! is that of every method of the family; they differ in the driver `D`, the
//! hole-hole coefficients, `W1`, `W2` and the Fock matrices `F'`. A method
//! ([`PairEquations`]) makes these [`Terms`] from its amplitudes at each
//! iteration and [`PairSpace::residual`] contracts them.
//!
//! Derivation: `book/src/16-coupled-cluster/13-local-ccd.md` and
//! `14-local-ccsd.md`.

use std::borrow::Cow;

use ndarray::{Array2, Axis};
use rayon::prelude::*;

use ferric_core::error::FerricError;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{reserve_global, Reservation};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::mo_transform::whitened_oo_vv;
use ferric_mp2::cutoff::Cutoff;
use ferric_mp2::ladders::{
    apply_ladder_operator_into, pp_apply_bytes, HhCount, HhSources, HoleHole, LadderOperator,
    PpSource,
};
use ferric_mp2::lmp2_amplitude::{
    assemble_basis, assemble_ragged_direct_aux, checked_vvhv, linear_energy,
    localized_spaces_lambda, whiten_b, AmplitudeLmp2Config,
};
use ferric_mp2::lmp2_direct::{
    assemble_ccd_fitted_direct_at, assemble_ccsd_fitted_direct_at,
    assemble_ragged_direct_local_screened, boo_direct, whiten_boo, DirectConfig, FitBlocks,
    HH_LISTED_BYTES,
};
use ferric_mp2::local_memory::{local_memory_check, LocalMemoryModel, LocalShapes};
use ferric_mp2::pair_product::{check_system, PairProduct, Parity};
use ferric_mp2::ragged::{
    flatten_kept, gather_into, kept_fraction, ring_product, unflatten_kept, PairBlock, PairRef,
    Ragged,
};
use ferric_mp2::singles_coupling::{internal_blocks_global, InternalBlocks};
use ferric_scf::{PreparedAux, ScfResult};
use ferric_solve::diis::Diis;

use crate::ccd_amplitude::{AmplitudeCcdConfig, AmplitudeCcdResult, KeptSingles};
use crate::linlccd::LadderVariant;
use crate::linlccd_amplitude::{
    ladder_setup, reserve_ladder_minimum, reserve_ladders, DirectEarly, DirectLadders,
};

/// One method of the family, for the drivers of this module.
pub(crate) trait PairEquations {
    /// Its name in messages and plans.
    const NAME: &'static str;
    /// The integral blocks it reads beside the ladder factors.
    const BLOCKS: FitBlocks;

    /// Elements (8 bytes) its iteration holds beside the pair blocks, the
    /// hole-hole list and the particle-particle factors, with a DIIS subspace
    /// of `diis`.
    fn iteration_elems(shape: &IterationShape, diis: usize) -> usize;

    /// The converged amplitudes on `space`.
    fn solve(
        space: &PairSpace<'_>,
        integrals: Integrals<'_>,
        cfg: &AmplitudeCcdConfig,
    ) -> Result<Solved, FerricError>;
}

/// A converged amplitude iteration.
pub(crate) struct Solved {
    pub(crate) singles: Option<KeptSingles>,
    pub(crate) doubles: Vec<Array2<f64>>,
    pub(crate) iterations: usize,
    pub(crate) relres: f64,
}

/// The integrals the iteration reads, from the global RI or from pair fits.
pub(crate) struct Integrals<'a> {
    /// The source pairs of each stored pair's hole-hole ladder.
    pub(crate) hh: HhSources,
    /// `(ik|jl)` of each listed entry.
    pub(crate) oo: Vec<f64>,
    /// `(ia|jb)` and `(ij|ab)` of each stored pair, on all of its domain.
    pub(crate) v: Vec<Array2<f64>>,
    pub(crate) j: Vec<Array2<f64>>,
    pub(crate) pp: PpSource<'a>,
    /// `(ki|jb)` of each stored pair; empty without singles.
    pub(crate) internal: Vec<InternalBlocks>,
}

/// What the size of an amplitude iteration follows from.
pub(crate) struct IterationShape {
    /// Elements of the pair domains, over the ordered pairs.
    pub(crate) ordered: usize,
    /// The same over the stored pairs.
    pub(crate) stored: usize,
    /// Elements of `(ki|jb)` over the ordered pairs.
    pub(crate) internal: usize,
    /// Entries of the hole-hole list.
    pub(crate) listed: usize,
    /// Elements of the singles, `(no, nv)`; kept or not, they are stored dense.
    pub(crate) singles: usize,
}

impl IterationShape {
    fn of(rg: &Ragged, listed: usize, singles: usize) -> Self {
        let of = |p: usize| rg.pairs[p].da.len().pow(2);
        let no = rg.pairs.iter().map(|pb| pb.j + 1).max().unwrap_or(0);
        let internal = |pb: &PairBlock| InternalBlocks::elems(no, pb.da.len(), pb.i == pb.j);
        Self {
            internal: rg.pairs.iter().map(internal).sum(),
            ordered: rg.ordered().iter().map(|r| of(r.p)).sum(),
            stored: (0..rg.pairs.len()).map(of).sum(),
            listed,
            singles,
        }
    }

    /// Every pair with every virtual (ε = 0), and every source pair for every
    /// stored pair.
    fn full(s: &LocalShapes) -> Self {
        let (no, nv2) = (s.no, s.nv.saturating_pow(2));
        let pairs = no.saturating_mul(no + 1) / 2;
        Self {
            ordered: no.saturating_mul(no).saturating_mul(nv2),
            stored: pairs.saturating_mul(nv2),
            internal: no.saturating_pow(3).saturating_mul(s.nv),
            listed: pairs.saturating_mul(no.saturating_mul(no)),
            singles: no.saturating_mul(s.nv),
        }
    }
}

/// The reference, bases and operator of a run.
#[derive(Clone, Copy)]
pub(crate) struct LocalSystem<'a> {
    pub(crate) mol: &'a Molecule,
    pub(crate) obs: &'a PreparedBasis,
    pub(crate) obs_bs: &'a ferric_core::basis::BasisSet,
    pub(crate) dfbs: &'a PreparedBasis,
    pub(crate) op: Operator,
    pub(crate) rhf: &'a ScfResult,
}

impl<'a> LocalSystem<'a> {
    /// The system `aux` was prepared on.
    pub(crate) fn of(aux: &'a PreparedAux<'_>, rhf: &'a ScfResult) -> Self {
        let sys = aux.system();
        Self {
            mol: sys.mol(),
            obs: sys.basis(),
            obs_bs: sys.basis_set(),
            dfbs: aux.basis(),
            op: sys.op(),
            rhf,
        }
    }

    /// A converged Hartree-Fock reference and a valid cutoff.
    fn checked_cutoff<M: PairEquations>(
        &self,
        cfg: &AmplitudeCcdConfig,
    ) -> Result<Cutoff, FerricError> {
        let what = format!("{} (run solve_rhf)", M::NAME);
        crate::helpers::require_hf_reference(self.rhf, &what)?;
        crate::helpers::require_converged_reference(self.rhf)?;
        let cut = Cutoff {
            eps: cfg.eps,
            ratio: cfg.switch_ratio,
        };
        cut.validate(M::NAME)?;
        Ok(cut)
    }
}

/// The in-core driver: assembly on the global RI factor.
pub(crate) fn run_in_core<M: PairEquations>(
    sys: LocalSystem<'_>,
    cfg: &AmplitudeCcdConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    let LocalSystem {
        mol,
        obs,
        obs_bs,
        dfbs,
        op,
        rhf,
    } = sys;
    let cut = sys.checked_cutoff::<M>(cfg)?;
    let s = LocalShapes::of_reference(mol, rhf, dfbs.nbasis(), cfg.frozen_core)?;
    let early = InCoreMemory::<M>::of(cfg);
    local_memory_check(M::NAME, &early, &s, cfg.memory_budget_bytes)?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, M::NAME)?;
    let lcfg = AmplitudeLmp2Config {
        localization: cfg.localization,
        ..AmplitudeLmp2Config::family(
            (
                cfg.eps,
                cfg.fock_screen,
                (cfg.lambda_boys, cfg.lambda_boys_solver),
            ),
            cfg.frozen_core,
            cfg.memory_budget_bytes,
        )
    };
    let lb = assemble_basis(mol, obs, dfbs, op, rhf, &lcfg, &vvhv)?;
    let (no, nv) = (lb.no, lb.nv);
    let screen = cfg.fock_screen;
    let (rg, ..) =
        assemble_ragged_direct_aux(mol, dfbs, op, &lb, cut, 1.0, None, None, None, screen)?;

    // The pair blocks that exist, the ladder blocks of local LinLCCD, the
    // whitened B for V and J, and the blocks on the pair domains.
    let naux = dfbs.nbasis();
    let mut plan = MemoryPlan::resolve(
        cfg.memory_budget_bytes,
        format!("{} (no={no}, nv={nv}, naux={naux})", M::NAME),
    );
    let shapes = LocalShapes {
        nbas: obs.nbasis(),
        naux,
        no,
        nv,
    };
    let (counted, counting) = count_hole_hole(&rg, cfg.memory_budget_bytes)?;
    let listed = (
        "(ik|jl) on the pairs the hole-hole ladder reads",
        listed_elems(counted.len()),
    );
    reserve_ladders(&mut plan, &shapes, LadderVariant::Full, listed);
    plan.reserve(
        "products forming (ik|jl)",
        HhSources::gram_worker_bytes(naux, no) / 8,
        Lifetime::Transient,
    );
    let shape = IterationShape::of(&rg, counted.len(), no.saturating_mul(nv));
    plan.reserve(
        "ragged pair blocks",
        rg.heap_bytes().div_ceil(8),
        Lifetime::Resident,
    );
    let ov = naux.saturating_mul(no).saturating_mul(nv);
    plan.reserve("localized B (P|ia)", ov, Lifetime::Resident);
    let singles = M::BLOCKS == FitBlocks::Singles;
    if singles {
        plan.reserve("whitened B (P|ia)", ov, Lifetime::Resident);
    }
    plan.reserve(
        "whitened B, V and J on the pair domains",
        ov.saturating_add(shape.stored.saturating_mul(2))
            .saturating_add(if singles { shape.internal } else { 0 }),
        Lifetime::Transient,
    );
    let apply = rg
        .pairs
        .iter()
        .map(|pb| pp_apply_bytes(naux, pb.da.len(), pb.db.len(), pb.da == pb.db))
        .max()
        .unwrap_or(0);
    plan.reserve(
        "amplitude iteration",
        M::iteration_elems(&shape, cfg.diis).saturating_add(apply / 8),
        Lifetime::Transient,
    );
    if let Some(pool) = ferric_core::memory::pool::global() {
        plan = plan.with_pool(&pool);
    }
    let ao = ladder_setup(&shapes, LadderVariant::Full, listed.1).decide(&mut plan)?;
    let _charge = plan.commit()?;
    let hh = counted.build(&rg);
    drop(counting);

    let (boo_t, bvv_t) =
        whitened_oo_vv(op, obs, dfbs, &lb.v2c, &lb.c_locc, Some(&vvhv.c_vloc), ao)?;
    let bvv_t = bvv_t.ok_or_else(|| FerricError::General(format!("{}: no Bvv block", M::NAME)))?;
    // V on the whole pair domains: the pair blocks hold it on the pattern only.
    let bov_t = whiten_b(&lb.v2c, &lb.b_flat, op)?;
    let (v, j) = global_blocks(&rg, &boo_t, &bvv_t, &bov_t, (no, nv));
    let (internal, bov_t) = match singles {
        true => {
            let blocks = internal_blocks_global(&rg, &boo_t, &bov_t, (no, nv));
            (blocks, Some(bov_t))
        }
        false => (Vec::new(), None),
    };
    let columns: Vec<usize> = (0..no * no).collect();
    let oo = hh.gram(&rg, boo_t.view(), &columns, cfg.memory_budget_bytes);
    drop(boo_t);
    let integrals = Integrals {
        hh,
        oo,
        v,
        j,
        pp: PpSource::GlobalWhitened {
            bvv_t: &bvv_t,
            nv,
            bov_t: bov_t.as_ref(),
        },
        internal,
    };
    finish::<M>(
        (&rg, &lb.f_oo, (no, nv)),
        integrals,
        cfg,
        (rhf.energy, lb.lambda_boys, None),
    )
}

/// The integral-direct driver (see
/// [`crate::ccd_amplitude::amplitude_ccd_direct_on`]).
pub(crate) fn run_direct<M: PairEquations>(
    sys: LocalSystem<'_>,
    cfg: &AmplitudeCcdConfig,
    dcfg: &DirectConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    let LocalSystem {
        mol,
        obs,
        obs_bs,
        dfbs,
        op,
        rhf,
    } = sys;
    let cut = sys.checked_cutoff::<M>(cfg)?;
    let name = format!("direct {}", M::NAME);
    DirectEarly::check(
        &name,
        (mol, dfbs, rhf),
        (cfg.eps, cfg.frozen_core, cfg.memory_budget_bytes),
        (dcfg, cfg.pair_gate_cal),
        |s| full_iteration_bytes::<M>(s, cfg.diis),
    )?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, &name)?;
    let spec = ferric_mo::boys::LambdaBoysSpec {
        scheme: cfg.localization,
        ..(cfg.lambda_boys, cfg.lambda_boys_solver).into()
    };
    let spaces = localized_spaces_lambda(mol, obs, rhf, cfg.frozen_core, &vvhv, spec)?;
    let (no, nv) = (spaces.no, spaces.nv);
    let (rg, ..) = assemble_ragged_direct_local_screened(
        mol,
        obs,
        dfbs,
        op,
        &spaces,
        cut,
        1.0,
        cfg.pair_gate_cal,
        dcfg,
        cfg.fock_screen,
        cfg.memory_budget_bytes,
    )?;

    let naux = dfbs.nbasis();
    let plan = MemoryPlan::resolve(
        cfg.memory_budget_bytes,
        format!("{name} (no={no}, nv={nv}, naux={naux})"),
    );
    let (counted, counting) = count_hole_hole(&rg, cfg.memory_budget_bytes)?;
    let (dcfg, _charge, place) = DirectLadders {
        system: (mol, obs, dfbs),
        spaces: &spaces,
        rg: &rg,
        dcfg: &dcfg.under(cut),
        hole_hole: Some((cut.floor(), cfg.pair_gate_cal, Some(counted.len()))),
        particle_particle: Some(M::BLOCKS),
        iteration_bytes: M::iteration_elems(
            &IterationShape::of(&rg, counted.len(), no.saturating_mul(nv)),
            cfg.diis,
        )
        .saturating_mul(8),
    }
    .admit(plan)?;
    let hh = counted.build(&rg);
    drop(counting);

    let maps = (cut.floor(), cfg.pair_gate_cal);
    let (boo, columns) = boo_direct((obs, dfbs, op), &spaces, maps, &dcfg)?;
    let boo_t = whiten_boo((obs, dfbs, op), &boo)?;
    // the unwhitened factor is for the (ki|jb) of the pair fits
    let boo = (M::BLOCKS == FitBlocks::Singles).then_some(boo);
    let oo = hh.gram(&rg, boo_t.view(), &columns, cfg.memory_budget_bytes);
    drop(boo_t);
    let system = (mol, obs, dfbs, op);
    let under = (&dcfg, place);
    let ((fitted, internal), factors) = match &boo {
        None => {
            let (fitted, factors) = assemble_ccd_fitted_direct_at(system, &spaces, &rg, under)?;
            ((fitted, Vec::new()), factors)
        }
        Some(boo) => {
            let occupied = (boo, &columns[..]);
            let (made, factors) =
                assemble_ccsd_fitted_direct_at(system, &spaces, &rg, under, occupied)?;
            (made.into_iter().unzip(), factors)
        }
    };
    drop(boo);
    let (v, j) = fitted.into_iter().map(|pair| (pair.v, pair.j)).unzip();
    let integrals = Integrals {
        hh,
        oo,
        v,
        j,
        pp: PpSource::Fitted(&factors),
        internal,
    };
    finish::<M>(
        (&rg, &spaces.f_oo, (no, nv)),
        integrals,
        cfg,
        (rhf.energy, spaces.lambda_boys, Some(place.name())),
    )
}

/// Solve and report.
fn finish<M: PairEquations>(
    (rg, f_oo, (no, nv)): (&Ragged, &Array2<f64>, (usize, usize)),
    integrals: Integrals<'_>,
    cfg: &AmplitudeCcdConfig,
    (e_rhf, lambda_boys, pp_factors): (
        f64,
        ferric_mo::boys::LambdaBoysReport,
        Option<&'static str>,
    ),
) -> Result<AmplitudeCcdResult, FerricError> {
    let space = PairSpace::new(rg, f_oo, (no, nv), M::NAME)?;
    let solved = M::solve(&space, integrals, cfg)?;
    let e_corr = linear_energy(rg, &solved.doubles);
    Ok(AmplitudeCcdResult {
        e_corr,
        e_total: e_rhf + e_corr,
        keep_fraction: kept_fraction(rg, no, nv),
        iterations: solved.iterations,
        singles: solved.singles,
        relres: solved.relres,
        lambda_boys,
        pp_factors,
    })
}

/// Admit what counting the hole-hole list of `rg` holds
/// ([`HhSources::count_bytes`]), then count it. The budget is checked with the
/// pair blocks, which exist already; the pool is debited for the counting
/// alone, as long as the returned reservation lives. The list itself is in the
/// plan of the caller.
fn count_hole_hole(
    rg: &Ragged,
    budget: Option<usize>,
) -> Result<(HhCount, Reservation), FerricError> {
    let label = "the hole-hole list of local coupled cluster";
    let bytes = HhSources::count_bytes(rg);
    let mut plan = MemoryPlan::resolve(budget, label);
    plan.reserve(
        "ragged pair blocks",
        rg.heap_bytes().div_ceil(8),
        Lifetime::Resident,
    );
    plan.reserve(
        "counting its entries",
        bytes.div_ceil(8),
        Lifetime::Transient,
    );
    plan.check()?;
    let charge = reserve_global(label, bytes)?;
    Ok((HhSources::count(rg), charge))
}

/// `(ia|jb)` and `(ij|ab)` of every stored pair on its domain, from the
/// whitened factors.
fn global_blocks(
    rg: &Ragged,
    boo_t: &Array2<f64>,
    bvv_t: &Array2<f64>,
    bov_t: &Array2<f64>,
    (no, nv): (usize, usize),
) -> (Vec<Array2<f64>>, Vec<Array2<f64>>) {
    let one = |pb: &PairBlock| {
        let d = &pb.da;
        let ov = |i: usize| {
            let columns: Vec<usize> = d.iter().map(|&a| i * nv + a).collect();
            bov_t.select(Axis(1), &columns)
        };
        let columns: Vec<usize> = d
            .iter()
            .flat_map(|&a| d.iter().map(move |&b| a * nv + b))
            .collect();
        let j = bvv_t
            .select(Axis(1), &columns)
            .t()
            .dot(&boo_t.column(pb.i * no + pb.j));
        let j = Array2::from_shape_fn((d.len(), d.len()), |(a, b)| j[a * d.len() + b]);
        (ov(pb.i).t().dot(&ov(pb.j)), j)
    };
    rg.pairs.par_iter().map(one).unzip()
}

/// Elements (8 bytes) of the resident hole-hole list of `listed` entries.
fn listed_elems(listed: usize) -> usize {
    listed.saturating_mul(HH_LISTED_BYTES).div_ceil(8)
}

/// [`PairEquations::iteration_elems`] on the full pattern (ε = 0), in bytes,
/// with one worker's pp application ([`pp_apply_bytes`]) and the hole-hole list.
fn full_iteration_bytes<M: PairEquations>(s: &LocalShapes, diis: usize) -> usize {
    let shape = IterationShape::full(s);
    M::iteration_elems(&shape, diis)
        .saturating_mul(8)
        .saturating_add(shape.listed.saturating_mul(HH_LISTED_BYTES))
        .saturating_add(pp_apply_bytes(s.naux, s.nv, s.nv, true))
}

/// The in-core driver's part of the early memory check
/// ([`ferric_mp2::local_memory::local_memory_check`]): the ladder blocks of
/// local LinLCCD at any ε, and at ε = 0 the iteration on the full pattern.
struct InCoreMemory<M> {
    eps: f64,
    diis: usize,
    method: std::marker::PhantomData<M>,
}

impl<M> InCoreMemory<M> {
    fn of(cfg: &AmplitudeCcdConfig) -> Self {
        Self {
            eps: cfg.eps,
            diis: cfg.diis,
            method: std::marker::PhantomData,
        }
    }
}

impl<M: PairEquations> LocalMemoryModel for InCoreMemory<M> {
    fn eps(&self) -> f64 {
        self.eps
    }

    fn reserve_minimum(&self, s: &LocalShapes, plan: &mut MemoryPlan) -> String {
        // the hole-hole list is known from the shapes only on the full
        // pattern, where `full_iteration_bytes` holds it
        let listed = ("(ik|jl) on the kept pairs", 0);
        reserve_ladder_minimum(plan, s, LadderVariant::Full, listed);
        if self.eps == 0.0 {
            plan.reserve(
                "amplitude iteration on the full pattern",
                full_iteration_bytes::<M>(s, self.diis) / 8,
                Lifetime::Transient,
            );
        }
        "dense ladder blocks and the intermediates of the doubles".into()
    }
}

/// The pairs, their domains and the Fock matrices of an amplitude iteration.
/// Vectors "over the ordered pairs" hold one block per entry of `ordered`.
pub(crate) struct PairSpace<'a> {
    pub(crate) rg: &'a Ragged,
    pub(crate) f_oo: &'a Array2<f64>,
    pub(crate) no: usize,
    pub(crate) nv: usize,
    pub(crate) ordered: Vec<PairRef>,
    /// Position of the ordered pair `(i, j)`.
    at: Vec<Option<usize>>,
    /// Virtual weights of the stored pairs.
    pub(crate) weights: Vec<Vec<f64>>,
    name: &'static str,
}

/// What the doubles residual contracts with the amplitudes in one iteration.
pub(crate) struct Terms<'t> {
    /// The driver of each stored pair.
    pub(crate) driver: Vec<Cow<'t, Array2<f64>>>,
    /// One hole-hole coefficient per listed entry.
    pub(crate) hole_hole: Cow<'t, [f64]>,
    /// `W1` (of the type `(ia|kc)`) and `W2` (`(ki|ac)`) over the ordered pairs.
    pub(crate) w1: Cow<'t, [Array2<f64>]>,
    pub(crate) w2: Cow<'t, [Array2<f64>]>,
    /// `F'vv[a, c]` and `F'oo[k, i]`, added to the Fock matrices of the space.
    pub(crate) fock: Option<(Array2<f64>, Array2<f64>)>,
}

/// `T`, `T̃` and `U = 2T − T̃` over the ordered pairs.
pub(crate) struct OrderedAmplitudes {
    pub(crate) t: Vec<Array2<f64>>,
    pub(crate) tx: Vec<Array2<f64>>,
    pub(crate) u: Vec<Array2<f64>>,
}

impl OrderedAmplitudes {
    /// Of the stored blocks `t`.
    pub(crate) fn of(space: &PairSpace<'_>, t: &[Array2<f64>]) -> Self {
        let t: Vec<Array2<f64>> = space.ordered.iter().map(|o| o.owned(&t[o.p])).collect();
        let tx: Vec<Array2<f64>> = t.iter().map(|t| t.t().to_owned()).collect();
        let u = t.iter().zip(&tx).map(|(t, x)| 2.0 * t - x).collect();
        Self { t, tx, u }
    }
}

impl<'a> PairSpace<'a> {
    fn new(
        rg: &'a Ragged,
        f_oo: &'a Array2<f64>,
        (no, nv): (usize, usize),
        name: &'static str,
    ) -> Result<Self, FerricError> {
        check_system(rg, f_oo)?;
        if rg.pairs.iter().any(|pb| pb.da != pb.db) {
            return Err(FerricError::General(format!(
                "{name}: a pair with different row and column virtuals"
            )));
        }
        let ordered = rg.ordered();
        let mut at = vec![None; no * no];
        for (o, r) in ordered.iter().enumerate() {
            at[r.i * no + r.j] = Some(o);
        }
        let weights = rg.pairs.iter().map(PairBlock::virtual_weights).collect();
        Ok(Self {
            rg,
            f_oo,
            no,
            nv,
            ordered,
            at,
            weights,
            name,
        })
    }

    /// The stored blocks `x` over the ordered pairs, times the virtual weights.
    pub(crate) fn on_domains(&self, x: &[Array2<f64>]) -> Vec<Array2<f64>> {
        self.weighted(self.ordered.iter().map(|r| r.owned(&x[r.p])).collect())
    }

    /// `x`, one block per ordered pair, times the virtual weights of its pair.
    pub(crate) fn weighted(&self, mut x: Vec<Array2<f64>>) -> Vec<Array2<f64>> {
        x.par_iter_mut().zip(&self.ordered).for_each(|(x, r)| {
            let w = &self.weights[r.p];
            for ((a, b), v) in x.indexed_iter_mut() {
                *v *= w[a] * w[b];
            }
        });
        x
    }

    /// The driver of the bare equations: `(ia|jb)` on the pattern.
    pub(crate) fn bare_driver(&self) -> Vec<Cow<'a, Array2<f64>>> {
        self.rg
            .pairs
            .iter()
            .map(|pb| Cow::Borrowed(&pb.j_blk))
            .collect()
    }

    /// `P{F'vv T − T F'oo + W1 U − W2 T − S(W2 T̃)}` added into the stored
    /// blocks `r`.
    fn add_compound(
        &self,
        amplitudes: &OrderedAmplitudes,
        (w1, w2): (Cow<'_, [Array2<f64>]>, Cow<'_, [Array2<f64>]>),
        fock: Option<&(Array2<f64>, Array2<f64>)>,
        r: &mut [Array2<f64>],
    ) {
        let (no, rg) = (self.no, self.rg);
        let OrderedAmplitudes { t, tx, u } = amplitudes;
        let mut x_o = ring_product(rg, &w1, u);
        drop(w1);
        let w2_t = ring_product(rg, &w2, t);
        let w2_tx = ring_product(rg, &w2, tx);
        drop(w2);
        x_o.par_iter_mut().enumerate().for_each(|(o, x)| {
            *x -= &w2_t[o];
            *x -= &w2_tx[o].t();
            if let Some(fock) = fock {
                self.add_fock(fock, t, o, x);
            }
        });
        // P: (ij) and the transpose of (ji), into the stored blocks
        for (p, r) in r.iter_mut().enumerate() {
            let pb = &rg.pairs[p];
            let (Some(ij), Some(ji)) = (self.at[pb.i * no + pb.j], self.at[pb.j * no + pb.i])
            else {
                continue;
            };
            *r += &x_o[ij];
            *r += &x_o[ji].t();
        }
    }

    /// `F'vv T − T F'oo` of the ordered pair `o` added to `x`.
    fn add_fock(
        &self,
        (f_vv, f_oo): &(Array2<f64>, Array2<f64>),
        t: &[Array2<f64>],
        o: usize,
        x: &mut Array2<f64>,
    ) {
        let (rg, out) = (self.rg, self.ordered[o]);
        let pb = &rg.pairs[out.p];
        let d = &pb.da;
        let f = Array2::from_shape_fn((d.len(), d.len()), |(a, c)| f_vv[(d[a], d[c])]);
        *x += &f.dot(&t[o]);
        let mut flops = 0u64;
        for &k in rg.with_first(out.i) {
            // the amplitudes of (k, j)
            let Some(kj) = self.at[k.j * self.no + out.j] else {
                continue;
            };
            let src = &rg.pairs[self.ordered[kj].p];
            gather_into(x, src, pb, -f_oo[(k.j, out.i)], &t[kj], &mut flops);
        }
    }

    /// The residual at the stored amplitudes `t` (`amplitudes` over the ordered
    /// pairs), on the pattern.
    pub(crate) fn residual(
        &self,
        (t, amplitudes): (&[Array2<f64>], &OrderedAmplitudes),
        terms: Terms<'_>,
        (hh, pp): (&HhSources, &PpSource<'_>),
        memory_budget_bytes: Option<usize>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let rg = self.rg;
        let mut r: Vec<Array2<f64>> = t.iter().map(|t| Array2::zeros(t.dim())).collect();
        let mut flops = 0u64;
        let fock = PairProduct::new(rg, self.f_oo, &[], Parity::Even)?;
        fock.apply_from(t, 0, &mut r, &mut flops);
        let ladders = LadderOperator {
            hole_hole: Some(HoleHole::Listed(hh, &terms.hole_hole)),
            pp,
            memory_budget_bytes,
        };
        apply_ladder_operator_into(rg, t, &ladders, 0, &mut r, &mut flops)?;
        self.add_compound(
            amplitudes,
            (terms.w1, terms.w2),
            terms.fock.as_ref(),
            &mut r,
        );
        for ((r, pb), driver) in r.iter_mut().zip(&rg.pairs).zip(&terms.driver) {
            *r += &**driver;
            for (x, _) in r.iter_mut().zip(&pb.pat).filter(|&(_, &on)| !on) {
                *x = 0.0;
            }
        }
        Ok(r)
    }

    /// Preconditioned DIIS iteration `t ← t − R/D` from `t = 0`, the singles and
    /// the doubles in one history. `singles` is the inverse preconditioner of
    /// the singles, `(no, nv)` and 0 for a single that is not kept; `(0, 0)` for
    /// a method without singles.
    pub(crate) fn solve(
        &self,
        singles: &Array2<f64>,
        cfg: &AmplitudeCcdConfig,
        mut residual: impl FnMut(&Amplitudes) -> Result<Amplitudes, FerricError>,
    ) -> Result<(Amplitudes, usize, f64), FerricError> {
        let _timing = ferric_core::timing::Stage::scope("local coupled cluster: solve");
        let rg = self.rg;
        let blocks: Vec<&PairBlock> = rg.pairs.iter().collect();
        let norm = |x: &Amplitudes| {
            (rg.dot(&x.doubles, &x.doubles) + (&x.singles * &x.singles).sum()).sqrt()
        };
        let mut t = Amplitudes {
            singles: Array2::zeros(singles.dim()),
            doubles: blocks
                .iter()
                .map(|pb| Array2::zeros(pb.j_blk.dim()))
                .collect(),
        };
        // t = 0: the residual is the driver on the pattern
        let mut r = residual(&t)?;
        let first = norm(&r).max(1e-300);
        let mut relres = norm(&r) / first;
        let mut diis = Diis::new(cfg.diis);
        for it in 1..=cfg.max_iter {
            let next = Amplitudes {
                singles: &t.singles - &(&r.singles * singles),
                doubles: (t.doubles.iter().zip(&r.doubles).zip(&rg.pairs))
                    .map(|((t, r), pb)| t - &pb.denom.divide(r))
                    .collect(),
            };
            // DIIS on (iterate, increment) pairs of the kept elements
            let mut flat = next.flatten(&blocks);
            let mut err = t.flatten(&blocks);
            err.zip_mut_with(&flat, |e, &n| *e = n - *e);
            diis.try_step_in_place(&mut flat, &err)?;
            t = Amplitudes::unflatten(&blocks, singles.dim(), &flat);
            r = residual(&t)?;
            relres = norm(&r) / first;
            if !relres.is_finite() {
                break;
            }
            if relres < cfg.rtol {
                return Ok((t, it, relres));
            }
        }
        Err(FerricError::Convergence(format!(
            "{} did not converge (relres {relres:.2e} after at most {} iterations)",
            self.name, cfg.max_iter
        )))
    }
}

/// A vector of the amplitude iteration: amplitudes or residuals.
pub(crate) struct Amplitudes {
    /// `t_i^a` over all orbitals, `(0, 0)` for a method without singles.
    pub(crate) singles: Array2<f64>,
    /// `t_ij^ab` of the stored pairs.
    pub(crate) doubles: Vec<Array2<f64>>,
}

impl Amplitudes {
    /// The singles, then the kept doubles, as one row.
    fn flatten(&self, blocks: &[&PairBlock]) -> Array2<f64> {
        let kept = flatten_kept(blocks, &self.doubles);
        if self.singles.is_empty() {
            return kept;
        }
        let values = self.singles.iter().chain(&kept).copied();
        let n = self.singles.len() + kept.len();
        Array2::from_shape_vec((1, n), values.collect()).expect("one row of n values")
    }

    /// Inverse of [`Self::flatten`].
    fn unflatten(blocks: &[&PairBlock], singles: (usize, usize), flat: &Array2<f64>) -> Self {
        let n = singles.0 * singles.1;
        if n == 0 {
            return Self {
                singles: Array2::zeros(singles),
                doubles: unflatten_kept(blocks, flat),
            };
        }
        let (head, tail) = flat.view().split_at(Axis(1), n);
        Self {
            singles: Array2::from_shape_vec(singles, head.iter().copied().collect())
                .expect("one value per single"),
            doubles: unflatten_kept(blocks, &tail.to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccd_amplitude::Ccd;
    use crate::linlccd_amplitude::LocalLinLccdMemory;

    /// At a truncated ε the early check of local CCD charges no `(ik|jl)`,
    /// whose size then follows the pattern; local LinLCCD's still charges the
    /// dense one.
    #[test]
    fn the_early_check_holds_no_dense_hole_hole() {
        // few basis functions, so that the AO tensor, which is gone before
        // the coefficients exist, does not set the peak
        let s = LocalShapes {
            nbas: 20,
            naux: 4000,
            no: 145,
            nv: 435,
        };
        let charge = |model: &dyn LocalMemoryModel| {
            let mut plan = MemoryPlan::resolve(Some(usize::MAX), "test");
            model.reserve_minimum(&s, &mut plan);
            plan.peak_bytes()
        };
        let ccd = charge(&InCoreMemory::<Ccd>::of(&AmplitudeCcdConfig::default()));
        let linlccd = charge(&LocalLinLccdMemory {
            eps: 1e-4,
            variant: LadderVariant::Full,
        });
        assert!(
            linlccd.saturating_sub(ccd) >= 4 * s.no.pow(4),
            "{linlccd} {ccd}"
        );
    }

    /// The hole-hole list is not built before its counting is admitted.
    #[test]
    fn counting_the_hole_hole_list_is_admitted() {
        let rg = crate::linlccd_amplitude::memory_tests::small_ragged();
        let short = rg.heap_bytes() + HhSources::count_bytes(&rg) - 16;
        let refused = count_hole_hole(&rg, Some(short)).map(drop);
        assert!(
            matches!(refused, Err(FerricError::MemoryExhausted(_))),
            "{refused:?}"
        );
        let (counted, _charge) = count_hole_hole(&rg, Some(1 << 30)).unwrap();
        // every source for every stored pair
        assert_eq!(counted.len(), 3 * 4);
        assert_eq!(counted.build(&rg), HhSources::of(&rg));
    }
}
