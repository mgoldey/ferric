//! Amplitude-threshold closed-shell CCD in the localized basis: the ring and
//! quadratic member of the single-threshold family (MP2:
//! `ferric_mp2::lmp2_amplitude`; dRPA: `ferric_mp2::drpa_amplitude`; LinLCCD:
//! [`crate::linlccd_amplitude`]).
//!
//! The equations are those of `book/src/16-coupled-cluster/13-local-ccd.md`,
//! proved by `scripts/cc_local_ccd_sympy.py`. With every quantity a matrix
//! over the pair index `(ia)` and `U = 2T − T̃`:
//!
//! ```text
//! R  = V + F(T) + HH(T) + PP(T) + P{F'vv T − T F'oo + W1 U − W2 T − S(W2 T̃)}
//! M  = U V,   W1 = V + (M − T Ṽ)/2,   W2 = J − (T̃ Ṽ)/2
//! F'vv[a,c] = −Σ_k M[ka,kc],   F'oo[k,i] = Σ_c M[ic,kc]
//! HH_ij = Σ_kl [(ik|jl) + Σ_cd (kc|ld) t_ij^cd] t_kl
//! E  = Σ V U
//! ```
//!
//! Every product is block-wise on the ragged pair blocks: the ladders are
//! [`ferric_mp2::ladders`] (the dressed hole-hole coefficients go in as one
//! value per entry of an [`HhSources`] list), the compound products are
//! [`ferric_mp2::ragged::ring_product`].
//!
//! # Where the compound matrices live
//!
//! Amplitudes are kept on the pattern. Every other compound matrix (V, J, M,
//! W1, W2) is kept on the virtual domain of its pair and multiplied by the
//! virtual weights of [`PairBlock::virtual_weights`], so that a virtual
//! enters a domain with no step in the energy. On a sharp mask the weights
//! are 1 on the domain. At `eps = 0` the domains are all virtuals and the
//! equations are canonical CCD ([`crate::ccd::ccd`]) in a rotated basis.
//!
//! `(ik|jl)` and its dressing are held only where the hole-hole ladder reads
//! them: for a kept pair `(i, j)` and a source pair `(k, l)` whose patterns
//! share an element ([`HhSources`]).
//!
//! Scope: assembly on the global RI factor, dense J and ladder blocks
//! (`naux·nv²`, `no²·nv²`). No cost or scaling claim attaches to this module.
//! Closed-shell RHF.

use ndarray::{Array2, Axis};
use rayon::prelude::*;

use ferric_core::basis::BasisSet;
use ferric_core::error::FerricError;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{reserve_global, Reservation};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::mo_transform::whitened_oo_vv;
use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use ferric_mp2::ladders::{
    apply_ladder_operator_into, pp_apply_bytes, HhCount, HhSources, HoleHole, LadderOperator,
    PpSource,
};
use ferric_mp2::lmp2_amplitude::{
    assemble_basis, assemble_ragged_direct_aux, checked_vvhv, linear_energy,
    localized_spaces_lambda, whiten_b, AmplitudeLmp2Config, FOCK_SCREEN_KAPPA_DEFAULT,
};
use ferric_mp2::lmp2_direct::{
    assemble_ccd_fitted_direct_at, assemble_ragged_direct_local_screened, whitened_boo_direct,
    DirectConfig, HH_LISTED_BYTES,
};
use ferric_mp2::local_memory::{local_memory_check, LocalMemoryModel, LocalShapes};
use ferric_mp2::pair_product::{check_system, PairProduct, Parity};
use ferric_mp2::ragged::{
    flatten_kept, gather_into, kept_fraction, ring_product, unflatten_kept, PairBlock, PairRef,
    Ragged,
};
use ferric_scf::{PreparedAux, ScfResult};
use ferric_solve::diis::Diis;

use crate::linlccd::LadderVariant;
use crate::linlccd_amplitude::{
    ladder_setup, reserve_ladder_minimum, reserve_ladders, DirectEarly, DirectLadders,
};

/// Configuration for amplitude-threshold CCD.
#[derive(Debug, Clone)]
pub struct AmplitudeCcdConfig {
    /// Threshold ε on |(ia|jb)| (swap-closed test); 0 keeps everything.
    pub eps: f64,
    /// Width of the smooth cutoff ([`ferric_mp2::cutoff`]); 1 is the sharp
    /// mask. Unused at `eps = 0`.
    pub switch_ratio: f64,
    /// The Fock-propagated screen of the local MP2 at this κ
    /// ([`AmplitudeLmp2Config::fock_screen`]).
    pub fock_screen: Option<f64>,
    /// λ of the λ-Boys occupied orbitals ([`AmplitudeLmp2Config::lambda_boys`]).
    pub lambda_boys: f64,
    /// [`AmplitudeLmp2Config::lambda_boys_solver`].
    pub lambda_boys_solver: ferric_mo::boys::LambdaBoysSolver,
    /// The integral-free pair gate of the direct route
    /// ([`AmplitudeLmp2Config::pair_gate_cal`]); `None` keeps every pair.
    pub pair_gate_cal: Option<f64>,
    /// The localization of the occupied orbitals.
    pub localization: ferric_mo::localize::OccupiedScheme,
    /// Lowest occupied MOs excluded from the localized occupied space.
    pub frozen_core: usize,
    /// Residual bar, `‖R‖ / ‖V‖` over the pattern.
    pub rtol: f64,
    /// Iteration cap; reaching it is an error.
    pub max_iter: usize,
    /// DIIS subspace of the amplitude iteration.
    pub diis: usize,
    /// Byte budget; `None` auto-resolves.
    pub memory_budget_bytes: Option<usize>,
}

impl Default for AmplitudeCcdConfig {
    fn default() -> Self {
        Self {
            eps: 1e-4,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            fock_screen: Some(FOCK_SCREEN_KAPPA_DEFAULT),
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            lambda_boys_solver: ferric_mo::boys::LAMBDA_BOYS_SOLVER,
            pair_gate_cal: None,
            localization: Default::default(),
            frozen_core: 0,
            rtol: 1e-9,
            max_iter: 200,
            diis: 8,
            memory_budget_bytes: None,
        }
    }
}

/// Result of an amplitude-threshold CCD calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct AmplitudeCcdResult {
    /// CCD correlation energy (Hartree), `Σ (ia|jb)(2 t_ij^ab − t_ij^ba)`.
    pub e_corr: f64,
    /// Reference SCF energy plus `e_corr` (Hartree).
    pub e_total: f64,
    /// Kept `(ia, jb)` amplitude entries divided by `(no·nv)²`.
    pub keep_fraction: f64,
    /// Amplitude iterations.
    pub iterations: usize,
    /// Final `‖R‖ / ‖V‖`.
    pub relres: f64,
    /// What the localization did.
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
    /// Where the direct route kept its particle-particle factors (`"memory"`
    /// or `"disk"`); `None` in core.
    pub pp_factors: Option<&'static str>,
}

/// [`amplitude_ccd`] on the system `aux` was prepared on.
pub fn amplitude_ccd_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    amplitude_ccd(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        sys.op(),
        rhf,
        cfg,
    )
}

/// Amplitude-threshold CCD of a closed-shell Hartree-Fock reference.
///
/// # Errors
///
/// A reference that is not converged Hartree-Fock, a plan over budget, or an
/// iteration that does not reach `rtol`.
pub fn amplitude_ccd(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    crate::helpers::require_hf_reference(rhf, "local CCD (run solve_rhf)")?;
    crate::helpers::require_converged_reference(rhf)?;
    let cut = Cutoff {
        eps: cfg.eps,
        ratio: cfg.switch_ratio,
    };
    cut.validate("amplitude CCD")?;
    let s = LocalShapes::of_reference(mol, rhf, dfbs.nbasis(), cfg.frozen_core)?;
    let early = LocalCcdMemory {
        eps: cfg.eps,
        diis: cfg.diis,
    };
    local_memory_check("amplitude CCD", &early, &s, cfg.memory_budget_bytes)?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "ccd_amplitude")?;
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
    let (rg, ..) = assemble_ragged_direct_aux(
        mol,
        dfbs,
        op,
        &lb,
        cut,
        1.0,
        None,
        None,
        None,
        cfg.fock_screen,
    )?;

    // The pair blocks that exist, the ladder blocks of local LinLCCD, the
    // whitened B for V and J, and the blocks on the pair domains.
    let naux = dfbs.nbasis();
    let mut plan = MemoryPlan::resolve(
        cfg.memory_budget_bytes,
        format!("amplitude CCD (no={no}, nv={nv}, naux={naux})"),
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
    let (ordered, stored) = domain_elems(&rg);
    plan.reserve(
        "ragged pair blocks",
        rg.heap_bytes().div_ceil(8),
        Lifetime::Resident,
    );
    let ov = naux.saturating_mul(no).saturating_mul(nv);
    plan.reserve("localized B (P|ia)", ov, Lifetime::Resident);
    plan.reserve(
        "whitened B, V and J on the pair domains",
        ov.saturating_add(stored.saturating_mul(2)),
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
        iteration_bytes((ordered, stored), counted.len(), cfg.diis).saturating_add(apply) / 8,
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
    let bvv_t = bvv_t.ok_or_else(|| FerricError::General("amplitude CCD: no Bvv block".into()))?;
    // V on the whole pair domains: the pair blocks hold it on the pattern only.
    let bov_t = whiten_b(&lb.v2c, &lb.b_flat, op)?;
    let (v, j) = global_blocks(&rg, &boo_t, &bvv_t, &bov_t, (no, nv));
    drop(bov_t);
    let columns: Vec<usize> = (0..no * no).collect();
    let oo = hh.gram(&rg, boo_t.view(), &columns, cfg.memory_budget_bytes);
    drop(boo_t);
    let integrals = Integrals {
        hh,
        oo,
        v,
        j,
        pp: PpSource::GlobalWhitened { bvv_t: &bvv_t, nv },
    };

    let problem = Problem::new(&rg, &lb.f_oo, integrals, (no, nv))?;
    let (t, iterations, relres) = problem.solve(cfg)?;
    let e_corr = linear_energy(&rg, &t);
    Ok(AmplitudeCcdResult {
        e_corr,
        e_total: rhf.energy + e_corr,
        keep_fraction: kept_fraction(&rg, no, nv),
        iterations,
        relres,
        lambda_boys: lb.lambda_boys,
        pp_factors: None,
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
    let label = "the hole-hole list of local CCD";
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

/// The integrals the iteration reads, from the global RI or from pair fits.
struct Integrals<'a> {
    /// The source pairs of each stored pair's hole-hole ladder.
    hh: HhSources,
    /// `(ik|jl)` of each listed entry.
    oo: Vec<f64>,
    /// `(ia|jb)` and `(ij|ab)` of each stored pair, on all of its domain.
    v: Vec<Array2<f64>>,
    j: Vec<Array2<f64>>,
    pp: PpSource<'a>,
}

/// Integral-direct [`amplitude_ccd`]: the global `(P|ia)`, `(P|ab)` and AO
/// 3-index tensors are never formed. The pattern and the driver come from the
/// per-occupied strips of direct local MP2, `(ik|jl)` from the direct
/// occupied pass, and each pair's `(ia|jb)`, `(ij|ab)` and `(ac|bd)` from a fit
/// in its aux domain ([`assemble_ccd_fitted_direct_at`]). The fit is a second
/// approximation, set by `dcfg`.
///
/// # Errors
///
/// As [`amplitude_ccd`].
pub fn amplitude_ccd_direct_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
    dcfg: &DirectConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    let (mol, obs, obs_bs) = (sys.mol(), sys.basis(), sys.basis_set());
    let (dfbs, op) = (aux.basis(), sys.op());
    crate::helpers::require_hf_reference(rhf, "local CCD (run solve_rhf)")?;
    crate::helpers::require_converged_reference(rhf)?;
    let cut = Cutoff {
        eps: cfg.eps,
        ratio: cfg.switch_ratio,
    };
    cut.validate("amplitude CCD")?;
    DirectEarly::check(
        "direct amplitude CCD",
        (mol, dfbs, rhf),
        (cfg.eps, cfg.frozen_core, cfg.memory_budget_bytes),
        (dcfg, cfg.pair_gate_cal),
        |s| full_iteration_bytes(s, cfg.diis),
    )?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "ccd_amplitude(direct)")?;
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
        format!("direct amplitude CCD (no={no}, nv={nv}, naux={naux})"),
    );
    let (counted, counting) = count_hole_hole(&rg, cfg.memory_budget_bytes)?;
    let (dcfg, _charge, place) = DirectLadders {
        system: (mol, obs, dfbs),
        spaces: &spaces,
        rg: &rg,
        dcfg: &dcfg.under(cut),
        hole_hole: Some((cut.floor(), cfg.pair_gate_cal, Some(counted.len()))),
        particle_particle: Some(true),
        iteration_bytes: iteration_bytes(domain_elems(&rg), counted.len(), cfg.diis),
    }
    .admit(plan)?;
    let hh = counted.build(&rg);
    drop(counting);

    let gate = cfg.pair_gate_cal;
    let maps = (cut.floor(), gate);
    let (boo_t, columns) = whitened_boo_direct((obs, dfbs, op), &spaces, maps, &dcfg)?;
    let oo = hh.gram(&rg, boo_t.view(), &columns, cfg.memory_budget_bytes);
    drop(boo_t);
    let system = (mol, obs, dfbs, op);
    let (fitted, factors) = assemble_ccd_fitted_direct_at(system, &spaces, &rg, (&dcfg, place))?;
    let (v, j) = fitted.into_iter().map(|pair| (pair.v, pair.j)).unzip();
    let integrals = Integrals {
        hh,
        oo,
        v,
        j,
        pp: PpSource::Fitted(&factors),
    };
    let problem = Problem::new(&rg, &spaces.f_oo, integrals, (no, nv))?;
    let (t, iterations, relres) = problem.solve(cfg)?;
    let e_corr = linear_energy(&rg, &t);
    Ok(AmplitudeCcdResult {
        e_corr,
        e_total: rhf.energy + e_corr,
        keep_fraction: kept_fraction(&rg, no, nv),
        iterations,
        relres,
        lambda_boys: spaces.lambda_boys,
        pp_factors: Some(place.name()),
    })
}

/// Elements of the pair domains: over the ordered pairs, and over the stored
/// ones.
fn domain_elems(rg: &Ragged) -> (usize, usize) {
    let of = |p: usize| rg.pairs[p].da.len().pow(2);
    let ordered = rg.ordered().iter().map(|r| of(r.p)).sum();
    (ordered, (0..rg.pairs.len()).map(of).sum())
}

/// Bytes the amplitude iteration holds beside the pair blocks and the
/// integrals: at its residual, `V`, `Ṽ`, `J`, `T`, `T̃`, `U` and five
/// intermediates on the ordered pairs; the DIIS history and five more
/// amplitude vectors on the stored ones; and the dressed hole-hole coefficients,
/// one per `listed` entry.
fn iteration_bytes((ordered, stored): (usize, usize), listed: usize, diis: usize) -> usize {
    ordered
        .saturating_mul(11)
        .saturating_add(stored.saturating_mul(2 * diis + 5))
        .saturating_add(listed)
        .saturating_mul(8)
}

/// [`iteration_bytes`] when every pair holds every virtual (ε = 0), with one
/// worker's pp application ([`pp_apply_bytes`]) and the hole-hole list, which
/// then has every source pair for every stored pair.
fn full_iteration_bytes(s: &LocalShapes, diis: usize) -> usize {
    let (no, nv2) = (s.no, s.nv.saturating_pow(2));
    let ordered = no.saturating_mul(no).saturating_mul(nv2);
    let pairs = no.saturating_mul(no + 1) / 2;
    let stored = pairs.saturating_mul(nv2);
    let listed = pairs.saturating_mul(no.saturating_mul(no));
    iteration_bytes((ordered, stored), listed, diis)
        .saturating_add(listed.saturating_mul(HH_LISTED_BYTES))
        .saturating_add(pp_apply_bytes(s.naux, s.nv, s.nv, true))
}

/// The in-core local CCD's part of the early memory check
/// ([`ferric_mp2::local_memory::local_memory_check`]): the ladder blocks of
/// local LinLCCD at any ε, and at ε = 0 the iteration on the full pattern.
#[derive(Debug, Clone, Copy)]
struct LocalCcdMemory {
    eps: f64,
    diis: usize,
}

impl LocalMemoryModel for LocalCcdMemory {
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
                full_iteration_bytes(s, self.diis) / 8,
                Lifetime::Transient,
            );
        }
        "dense ladder blocks and the CCD intermediates".into()
    }
}

/// The constant data of the amplitude iteration. `ordered` lists every ordered
/// pair; the `*_o` vectors hold one block per entry of it.
struct Problem<'a> {
    rg: &'a Ragged,
    f_oo: &'a Array2<f64>,
    pp: PpSource<'a>,
    no: usize,
    nv: usize,
    ordered: Vec<PairRef>,
    /// Position of the ordered pair `(i, j)`.
    at: Vec<Option<usize>>,
    /// Virtual weights of the stored pairs.
    weights: Vec<Vec<f64>>,
    /// V = (ia|jb), Ṽ = (ib|ja) and J = (ij|ab) on the domains, weighted.
    v_o: Vec<Array2<f64>>,
    vx_o: Vec<Array2<f64>>,
    j_o: Vec<Array2<f64>>,
    /// The source pairs of each stored pair's hole-hole ladder, and `(ik|jl)`
    /// of each entry.
    hh: HhSources,
    oo: Vec<f64>,
}

impl<'a> Problem<'a> {
    fn new(
        rg: &'a Ragged,
        f_oo: &'a Array2<f64>,
        integrals: Integrals<'a>,
        (no, nv): (usize, usize),
    ) -> Result<Self, FerricError> {
        check_system(rg, f_oo)?;
        if rg.pairs.iter().any(|pb| pb.da != pb.db) {
            return Err(FerricError::General(
                "amplitude CCD: a pair with different row and column virtuals".into(),
            ));
        }
        let ordered = rg.ordered();
        let mut at = vec![None; no * no];
        for (o, r) in ordered.iter().enumerate() {
            at[r.i * no + r.j] = Some(o);
        }
        let weights: Vec<Vec<f64>> = rg.pairs.iter().map(PairBlock::virtual_weights).collect();
        let Integrals { hh, oo, v, j, pp } = integrals;
        let mut this = Problem {
            rg,
            f_oo,
            pp,
            no,
            nv,
            ordered,
            at,
            weights,
            v_o: Vec::new(),
            vx_o: Vec::new(),
            j_o: Vec::new(),
            hh,
            oo,
        };
        let on_ordered = |x: &[Array2<f64>]| -> Vec<Array2<f64>> {
            rg.ordered().iter().map(|r| r.owned(&x[r.p])).collect()
        };
        this.v_o = this.weighted(on_ordered(&v));
        this.j_o = this.weighted(on_ordered(&j));
        this.vx_o = this.v_o.iter().map(|v| v.t().to_owned()).collect();
        Ok(this)
    }

    /// `x`, one block per ordered pair, times the virtual weights of its pair.
    fn weighted(&self, mut x: Vec<Array2<f64>>) -> Vec<Array2<f64>> {
        x.par_iter_mut().zip(&self.ordered).for_each(|(x, r)| {
            let w = &self.weights[r.p];
            for ((a, b), v) in x.indexed_iter_mut() {
                *v *= w[a] * w[b];
            }
        });
        x
    }

    /// The hole-hole coefficients at the stored amplitudes `t`:
    /// `(ik|jl) + Σ_cd (kc|ld) t_ij^cd` for each listed pair `(i,j)` and source
    /// `(k,l)`, `c` and `d` over the virtuals that both keep.
    fn dressed_oo(&self, t: &[Array2<f64>]) -> Vec<f64> {
        let mut w = self.oo.clone();
        let runs = self.hh.per_pair_mut(&mut w);
        runs.into_par_iter().enumerate().for_each(|(p, run)| {
            let domain = |p: usize| &self.rg.pairs[p].da;
            let t = &t[p];
            let mut position = vec![usize::MAX; self.nv];
            for (a, &v) in domain(p).iter().enumerate() {
                position[v] = a;
            }
            // (position in (k,l), position in (i,j)) of the shared virtuals
            let mut shared: Vec<(usize, usize)> = Vec::new();
            for (w, &s) in run.iter_mut().zip(self.hh.of_pair(p)) {
                let (src, v) = (&self.ordered[s as usize], &self.v_o[s as usize]);
                shared.clear();
                let on = domain(src.p).iter().enumerate();
                shared.extend(
                    on.filter(|&(_, &x)| position[x] != usize::MAX)
                        .map(|(c, &x)| (c, position[x])),
                );
                let mut sum = 0.0;
                for &(cs, co) in &shared {
                    for &(ds, d_o) in &shared {
                        sum += v[(cs, ds)] * t[(co, d_o)];
                    }
                }
                *w += sum;
            }
        });
        w
    }

    /// `P{F'vv t − t F'oo + W1 U − W2 T − S(W2 T̃)}` added into the stored
    /// blocks `r`.
    fn add_ring(&self, t_o: &[Array2<f64>], r: &mut [Array2<f64>]) {
        let (no, nv, rg) = (self.no, self.nv, self.rg);
        let tx_o: Vec<Array2<f64>> = t_o.iter().map(|t| t.t().to_owned()).collect();
        let u_o: Vec<Array2<f64>> = t_o.iter().zip(&tx_o).map(|(t, x)| 2.0 * t - x).collect();

        let m = self.weighted(ring_product(rg, &u_o, &self.v_o));
        let t_vx = self.weighted(ring_product(rg, t_o, &self.vx_o));
        let tx_vx = self.weighted(ring_product(rg, &tx_o, &self.vx_o));

        // the partial traces of M
        let mut fvv = Array2::<f64>::zeros((nv, nv));
        let mut trace_oo = Array2::<f64>::zeros((no, no)); // [k, i] = Σ_c M[ic,kc]
        for (r, m) in self.ordered.iter().zip(&m) {
            trace_oo[(r.j, r.i)] = m.diag().sum();
            if r.i == r.j {
                let d = &rg.pairs[r.p].da;
                for ((a, c), &x) in m.indexed_iter() {
                    fvv[(d[a], d[c])] -= x;
                }
            }
        }

        let w1: Vec<Array2<f64>> = (self.v_o.iter().zip(&m).zip(&t_vx))
            .map(|((v, m), x)| v + &(0.5 * (m - x)))
            .collect();
        let w2: Vec<Array2<f64>> = (self.j_o.iter().zip(&tx_vx))
            .map(|(j, x)| j - &(0.5 * x))
            .collect();
        drop((m, t_vx, tx_vx));

        let mut x_o = ring_product(rg, &w1, &u_o);
        drop(w1);
        let w2_t = ring_product(rg, &w2, t_o);
        let w2_tx = ring_product(rg, &w2, &tx_o);
        x_o.par_iter_mut().enumerate().for_each(|(o, x)| {
            let out = self.ordered[o];
            let pb = &rg.pairs[out.p];
            *x -= &w2_t[o];
            *x -= &w2_tx[o].t();
            let d = &pb.da;
            let f = Array2::from_shape_fn((d.len(), d.len()), |(a, c)| fvv[(d[a], d[c])]);
            *x += &f.dot(&t_o[o]);
            let mut flops = 0u64;
            for &k in rg.with_first(out.i) {
                // the amplitudes of (k, j)
                let Some(kj) = self.at[k.j * no + out.j] else {
                    continue;
                };
                let coeff = -trace_oo[(k.j, out.i)];
                let src = &rg.pairs[self.ordered[kj].p];
                gather_into(x, src, pb, coeff, &t_o[kj], &mut flops);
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

    /// The residual at the stored amplitudes `t`, on the pattern.
    fn residual(
        &self,
        fock: &PairProduct<'_>,
        t: &[Array2<f64>],
        memory_budget_bytes: Option<usize>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let rg = self.rg;
        let mut r: Vec<Array2<f64>> = t.iter().map(|t| Array2::zeros(t.dim())).collect();
        let mut flops = 0u64;
        fock.apply_from(t, 0, &mut r, &mut flops);
        let t_o: Vec<Array2<f64>> = self.ordered.iter().map(|o| o.owned(&t[o.p])).collect();
        let dressed = self.dressed_oo(t);
        let ladders = LadderOperator {
            hole_hole: Some(HoleHole::Listed(&self.hh, &dressed)),
            pp: &self.pp,
            memory_budget_bytes,
        };
        apply_ladder_operator_into(rg, t, &ladders, 0, &mut r, &mut flops)?;
        drop(dressed);
        self.add_ring(&t_o, &mut r);
        for (r, pb) in r.iter_mut().zip(&rg.pairs) {
            *r += &pb.j_blk;
            for (x, _) in r.iter_mut().zip(&pb.pat).filter(|&(_, &on)| !on) {
                *x = 0.0;
            }
        }
        Ok(r)
    }

    /// Preconditioned DIIS iteration `t ← t − R/D`.
    fn solve(
        &self,
        cfg: &AmplitudeCcdConfig,
    ) -> Result<(Vec<Array2<f64>>, usize, f64), FerricError> {
        let _timing = ferric_core::timing::Stage::scope("ccd: solve");
        let rg = self.rg;
        let fock = PairProduct::new(rg, self.f_oo, &[], Parity::Even)?;
        let blocks: Vec<&PairBlock> = rg.pairs.iter().collect();
        let norm = |x: &[Array2<f64>]| rg.dot(x, x).sqrt();
        let step = |r: &[Array2<f64>]| -> Vec<Array2<f64>> {
            r.iter()
                .zip(&rg.pairs)
                .map(|(r, pb)| pb.denom.divide(r))
                .collect()
        };
        let zero: Vec<Array2<f64>> = blocks
            .iter()
            .map(|pb| Array2::zeros(pb.j_blk.dim()))
            .collect();
        // t = 0: the residual is V on the pattern
        let driver = self.residual(&fock, &zero, cfg.memory_budget_bytes)?;
        let vnorm = norm(&driver).max(1e-300);
        let mut t = zero;
        let mut r = driver;
        let mut diis = Diis::new(cfg.diis);
        let mut relres = norm(&r) / vnorm;
        for it in 1..=cfg.max_iter {
            let next: Vec<Array2<f64>> = t.iter().zip(step(&r)).map(|(t, s)| t - &s).collect();
            // DIIS on (iterate, increment) pairs of the kept elements
            let mut flat = flatten_kept(&blocks, &next);
            let mut err = flatten_kept(&blocks, &t);
            err.zip_mut_with(&flat, |e, &n| *e = n - *e);
            diis.try_step_in_place(&mut flat, &err)?;
            t = unflatten_kept(&blocks, &flat);
            r = self.residual(&fock, &t, cfg.memory_budget_bytes)?;
            relres = norm(&r) / vnorm;
            if !relres.is_finite() {
                break;
            }
            if relres < cfg.rtol {
                return Ok((t, it, relres));
            }
        }
        Err(FerricError::Convergence(format!(
            "amplitude CCD did not converge (relres {relres:.2e} after at most {} iterations)",
            cfg.max_iter
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let ccd = charge(&LocalCcdMemory { eps: 1e-4, diis: 8 });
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
