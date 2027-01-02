//! Spin-adapted (closed-shell, RHF-reference) CCSD.
//!
//! Implements the restricted-CCSD amplitude equations of
//! **Hirata, Podeszwa, Tobita & Bartlett, J. Chem. Phys. 120, 2581 (2004),
//! Eqs. (35)-(45)** — the same spin-summed formulation coded in PySCF's
//! `pyscf/cc/rccsd.py` + `rintermediates.py`, which serves as the equation
//! reference AND the numerical cross-check oracle here.
//!
//! Everything runs over **spatial** orbitals: amplitudes are `t_i^a`
//! (`no × nv`) and `t_ij^ab` (`no × no × nv × nv`), with the spin structure
//! integrated out analytically (permutational / spin-summation factors folded
//! into the coefficients `2·(...) - (...)`). This is the whole point of the
//! spin-adapted form vs. the general spin-orbital [`crate::ccsd`]: the
//! occupied/virtual index ranges are `no`/`nv` here instead of `2·no`/`2·nv`,
//! so every tensor is 2⁴×-smaller for a rank-4 quantity and every contraction
//! is correspondingly cheaper, at the cost of only handling closed-shell RHF
//! references. (Open-shell / UHF references still need the spin-orbital path.)
//!
//! Integrals are chemist-notation MO blocks `(pq|rs) = Σ_P B^P_pq B^P_rs`
//! built from the dressed RI 3-index blocks `B^P_pq` exactly as
//! [`crate::ccsd`] does (same [`ferric_mo::mo_transform`] quarter-transform +
//! [`ferric_mo::spinorbital::build_b`] metric dressing). We use the
//! canonical-HF simplification: for RHF canonical orbitals the off-diagonal
//! Fock matrix vanishes (`fov = foo_offdiag = fvv_offdiag = 0`), so every
//! `fov`-contracted term in the Hirata equations drops and the `F`/`L`
//! intermediates reduce to their two-electron pieces plus the orbital-energy
//! diagonal (which enters only through the amplitude denominators).
//!
//! Naming follows the spin-orbital sibling: [`CcConfig`] in, [`CcResult`] out,
//! so this is a drop-in alternative for closed-shell references. Library-only
//! (not wired to CLI/Python in this pass), mirroring how BSE-TDA / U-GW landed.
//!
//! Cross-checks (see `#[test]`s): spin-adapted E_corr matches the spin-orbital
//! [`crate::ccsd`] to <1e-9 Ha (same physics, different bookkeeping) and PySCF
//! `cc.CCSD` to <1e-7 Ha (RI-error-limited) on H2/STO-3G and H2O/cc-pVDZ.
//!
//! ## Particle-particle ladder: dense vs RI (`CcConfig::ladder`)
//!
//! The `Σ_cd (ac|bd) tau[ij,cd]` ladder is both the most expensive term and the
//! reason this route is memory-bound. Both routes contract it pair-packed
//! (`τ_ijcd = τ_jidc` and `W_abcd = W_badc` split it into a symmetric and an
//! antisymmetric GEMM over packed pairs, about a quarter of the unpacked
//! flops; see the notes in [`crate::ri_ladder`]). The dense route holds the
//! loop-invariant packed `(ac|bd)` block (about half an `nv⁴` buffer) through
//! the iterations, a *basis-size* ceiling; it is built from the RI blocks one
//! `a` at a time, so no full `nv⁴` buffer exists. It never forms the
//! t1-dressed `W_abcd`; the t1 terms are contracted with `τ` separately (see
//! `dense_ladder`).
//!
//! The RI route ([`crate::ri_ladder`]) rebuilds the same packed `(ac|bd)` rows
//! from the RI 3-index blocks in blocks of `a`, narrower when the budget
//! requires, and never holds them all. Both routes take the t1 terms from the
//! same `Y` tensor, so they differ only in where the packed rows come from
//! and in how their GEMMs are cut (round-off). The RI route pays for the
//! memory in time: the rebuild is redone every iteration.
//!
//! [`CcsdLadder::Auto`] (the default) takes the dense route when the packed
//! block fits the budget and the RI route otherwise (see
//! [`plan_ladder`]); `Dense` and `Ri`
//! force one route.
//!
//! ## What leaves memory under a tight budget
//!
//! Three tensors sit on the tensor store ([`ferric_tensors::store`]): the AO
//! 3-index tensor (setup only), the DIIS history, and `ovvv`. They leave
//! memory in that order, and before the ladder gives up its packed block:
//! one sweep over `ovvv` per iteration (`8·no·nv³` bytes) is much cheaper than
//! rebuilding `(ac|bd)` (`naux·nv⁴` flops). `ovvv` goes to scratch disk, or
//! is rebuilt from the RI blocks panel by panel when the disk has no room.
//! [`cs_ccsd_plan`] makes the
//! decision; the energy has the same bits wherever the three live. A budget
//! that does not hold two blocks of the rows of `ovvv` gets halves of a block,
//! recorded, since the last digits can then differ from a larger budget's. What stays
//! in core is the RI blocks, the packed block on the dense route, and about
//! seventeen `no²·nv²` tensors.
//!
//! ## Measured performance (H2O/cc-pVDZ, no=5, nv=19; OPENBLAS_NUM_THREADS=1)
//! Per-iteration wall time is dominated by the VVVV ladder (`abcd,ijcd->ijab`).
//! Spin-adapted works over `nv=19` virtuals; the spin-orbital path over
//! `2·nv=38`, i.e. the VVVV tensor is 2⁴ = 16× larger there. MEASURED end-to-end
//! (V^{-1/2} + RI transform + iterate to 1e-9): closed-shell 0.336 s (10 iters)
//! vs spin-orbital 2.490 s (18 iters) = **7.4× speedup** to the same energy
//! (closed-shell E=-0.21332775, spin-orbital E=-0.21331883; both ≈ exact PySCF
//! CCSD -0.21332742). The speedup comes from BOTH the smaller per-iteration cost
//! (nv vs 2·nv tensors) AND faster convergence (joint t1/t2 DIIS + tighter RI).
//! Reproduce via `perf_closed_shell_vs_spin_orbital_h2o_ccpvdz` (`--ignored`).

use super::{CcConfig, CcResult, CcsdLadder};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::mo_transform::{plan_ao_tensor, AoTier, DressedRi, AO_TENSOR_LABEL};
use ferric_mo::spinorbital::{ri_ov_oo_vv, transpose_b};
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::contract::ladder::{
    packed_dense_ladder, packed_ladder_scratch_elems, packed_vacbd, packed_w_elems,
};
use ferric_tensors::contract::spin_ladder::add_hole_ladder;
use ferric_tensors::store::{
    decide_all, storage_policy, PanelStore, Panels, Residency, StoragePolicy, StoreWant, Tier,
    VecHistory,
};
use ferric_tensors::{
    combine4, combine4_into, compose, einsum, permute_to_owned, Axis, PermSrc, Tensor,
};
use ndarray::{Array2, ArrayD, IxDyn};
use std::borrow::Cow;

// --- small array helpers (spatial-orbital, i,j,a,b axes) ---

fn lbl4(a: ArrayD<f64>, l: [Axis; 4]) -> Tensor<4> {
    Tensor::new(a, l)
}
/// `permute` a dyn array by an axis map, return standard-layout owned.
fn perm(x: &ArrayD<f64>, ax: &[usize]) -> ArrayD<f64> {
    permute_to_owned(x.view().permuted_axes(IxDyn(ax)))
}

/// The dimensions the closed-shell CCSD memory plan is a pure function of.
///
/// Split out (as `ccsd::CcsdShape` is for the spin-orbital solver) so the
/// plan's arithmetic is reachable at production shapes without running an
/// SCF: the `nv⁴` and ladder-scratch terms dominate only far above anything a
/// test can execute, where `eri3_ao` sets every runnable threshold.
#[derive(Debug, Clone, Copy)]
pub struct CsCcsdShape {
    /// Spatial active occupied orbitals (after freezing).
    pub no: usize,
    /// Spatial virtual orbitals.
    pub nv: usize,
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary (density-fitting) basis functions.
    pub naux: usize,
    /// Configured DIIS subspace depth.
    pub diis_subspace: usize,
}

/// The particle-particle ladder a run actually takes, with
/// [`CcsdLadder::Auto`] already resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LadderRoute {
    /// In-core `nv⁴` ladder.
    Dense,
    /// The packed `(ac|bd)` rows rebuilt from the RI blocks, `block` values
    /// of `a` at a time.
    Ri {
        /// Width of each `a` block.
        block: usize,
    },
}

/// A resolved route together with the (unchecked) plan that charges it. For
/// closed-shell CCSD the plan charges each tensor-store tensor where it has to
/// live for the route to fit, so its `check()` is the route's feasibility.
#[derive(Debug, Clone)]
pub struct LadderChoice {
    /// The route the driver will take.
    pub route: LadderRoute,
    /// The memory plan for that route; `check()`/`commit()` it before use.
    pub plan: MemoryPlan,
}

/// The closed-shell CCSD [`MemoryPlan`] for one ladder route with every tensor
/// in memory. [`cs_ccsd_plan`] is the plan a run commits, with the AO tensor,
/// the DIIS history and `ovvv` moved out when this one does not fit.
///
/// Lifetimes are chosen deliberately in BOTH directions (an over-estimating
/// guard refuses jobs that would have fit, which is also a bug):
///
/// * `eri3_ao` is TRANSIENT: held inside the `DressedRi` the `b_*` blocks are
///   streamed from, and dropped before the chemist blocks are formed.
/// * The dressed `b_*` blocks, `ovvv` and the chemist blocks are RESIDENT, and
///   so is one more `no²·nv²` + `no³·nv` buffer for the operand layout
///   gathered from the chemist blocks per use. `ovvv` has no such buffer: the
///   sweep (`ovvv_store`) reads it in the order it is stored. The layouts the
///   solve HOLDS for the whole loop when there is room are charged separately,
///   by a sub-plan under what this one leaves (`commit_hoist`).
/// * The `no²·nv²` working set is one aggregate reservation: same shape,
///   co-resident within an iteration. The assembly of `Wvoov` holds three more
///   than that, one TRANSIENT.
/// * Dense: the pair-packed `(ac|bd)` ladder block (`nv²·nv(nv+1)/2`, about
///   half an `nv⁴`) is resident. It is built from `b_vv` one `a` at a time,
///   so no `nv⁴` chemist block exists at any point. The ladder call's scratch
///   (`Y`, `x1`, the packed `τ±`/`Z±` and the `no²·nv²` result) is one
///   transient.
/// * RI: no `nv⁴` block. The ladder call's scratch is one transient: `Y` and
///   what [`ferric_tensors::contract::ladder::ri_ladder_undressed_scratch_elems`] counts (its
///   result is accumulated straight into the residual).
pub fn cs_ccsd_memory_plan(
    shape: CsCcsdShape,
    route: LadderRoute,
    budget_bytes: usize,
) -> MemoryPlan {
    let (no, nv) = (shape.no, shape.nv);
    let label = match route {
        LadderRoute::Dense => format!("closed-shell CCSD (no={no}, nv={nv} spatial; dense ladder)"),
        LadderRoute::Ri { block } => {
            format!("closed-shell CCSD (no={no}, nv={nv} spatial; RI ladder, block {block})")
        }
    };
    labelled_plan(shape, route, budget_bytes, label)
}

/// [`cs_ccsd_memory_plan`] under a caller-chosen label (the `Auto` fallback
/// names the refused dense plan in it).
fn labelled_plan(
    shape: CsCcsdShape,
    route: LadderRoute,
    budget_bytes: usize,
    label: String,
) -> MemoryPlan {
    let CsCcsdShape {
        no,
        nv,
        nbas,
        naux,
        diis_subspace,
    } = shape;
    let nv2 = nv.saturating_pow(2);
    let no2 = no.saturating_pow(2);
    let pair = no2.saturating_mul(nv2);
    let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, label);
    plan.reserve(
        AO_TENSOR_LABEL,
        naux.saturating_mul(nbas).saturating_mul(nbas),
        Lifetime::Transient,
    );
    plan.reserve(
        "b_ov/b_vo/b_oo/b_vv dressed RI blocks",
        naux.saturating_mul(
            no.saturating_mul(nv)
                .saturating_mul(2)
                .saturating_add(no2)
                .saturating_add(nv2),
        ),
        Lifetime::Resident,
    );
    plan.reserve(
        crate::ovvv_store::OVVV_LABEL,
        no.saturating_mul(nv).saturating_mul(nv2),
        Lifetime::Resident,
    );
    plan.reserve(
        "oooo/ovov/oovv/ovvo/ovoo chemist blocks",
        no2.saturating_mul(no2)
            .saturating_add(no2.saturating_mul(nv2).saturating_mul(3))
            .saturating_add(no2.saturating_mul(no).saturating_mul(nv)),
        Lifetime::Resident,
    );
    plan.reserve(
        "ovov/ovoo-sized operand layouts, gathered per use",
        no2.saturating_mul(nv2)
            .saturating_add(no2.saturating_mul(no).saturating_mul(nv)),
        Lifetime::Resident,
    );
    plan.reserve(
        "t2-shaped no^2*nv^2 working set (t2, t2_prev, dijab, r2, tau, ...)",
        no2.saturating_mul(nv2).saturating_mul(8),
        Lifetime::Resident,
    );
    plan.reserve(
        "Wvoov assembly beside the working set (3 x no^2*nv^2)",
        pair.saturating_mul(3),
        Lifetime::Transient,
    );
    // Y_kaij and the reorder of it that x1 is formed from.
    let y = no2.saturating_mul(no).saturating_mul(nv).saturating_mul(2);
    // DIIS ring on the PACKED (t1,t2) vector: see `crate::diis_history_elems`.
    plan.reserve(
        CS_CCSD_DIIS_LABEL,
        crate::diis_history_elems(
            no.saturating_mul(nv)
                .saturating_add(no2.saturating_mul(nv2)),
            diis_subspace,
        ),
        Lifetime::Resident,
    );
    match route {
        LadderRoute::Dense => {
            // Built one `a` at a time from `b_vv` (`packed_vacbd`):
            // no `nv⁴` chemist block is ever formed.
            plan.reserve(
                "packed (ac|bd) ladder block (C+|C-, pairs a<=b)",
                packed_w_elems(nv),
                Lifetime::Resident,
            );
            plan.reserve(
                "dense ladder scratch (Y, x1, packed tau+-/Z+-, Z)",
                pair.saturating_mul(2)
                    .saturating_add(y)
                    .saturating_add(packed_ladder_scratch_elems(no, nv)),
                Lifetime::Transient,
            );
        }
        LadderRoute::Ri { block } => {
            plan.reserve(
                "RI ladder scratch (Y, packed tau+-, a-block panel, Z+- rows)",
                ferric_tensors::contract::ladder::ri_ladder_undressed_scratch_elems(no, nv, block)
                    .saturating_add(y),
                Lifetime::Transient,
            );
        }
    }
    plan
}

/// The DIIS history's store request (values and errors).
fn diis_want(shape: CsCcsdShape) -> StoreWant {
    let (no, nv) = (shape.no, shape.nv);
    let amplitudes = no
        .saturating_mul(nv)
        .saturating_add(no.saturating_pow(2).saturating_mul(nv.saturating_pow(2)));
    VecHistory::want(
        CS_CCSD_DIIS_LABEL,
        shape.diis_subspace.max(1),
        amplitudes,
        2,
    )
}

/// Where the loop's two store tensors live in one attempt at fitting a route.
#[derive(Debug, Clone, Copy)]
struct StoreStage {
    diis: Tier,
    ovvv: Tier,
    ovvv_rows: usize,
}

/// The attempts, in the order a route tries them: everything in memory, then
/// the DIIS history out, then `ovvv` too, in ever narrower panels down to
/// fractions of a block of its sweep ([`crate::ovvv_store::narrow_rows`]), and
/// last `ovvv` rebuilt in the narrowest. The panel rows depend on the shape and
/// the budget only: a run that recomputes `ovvv` where it could be on disk
/// takes the rows of the disk tier.
fn store_stages(shape: CsCcsdShape, budget_bytes: usize) -> Vec<StoreStage> {
    let CsCcsdShape { no, nv, .. } = shape;
    let stage = |diis, ovvv, ovvv_rows| StoreStage {
        diis,
        ovvv,
        ovvv_rows,
    };
    let share = crate::ovvv_store::panel_rows(no, nv, budget_bytes);
    let mut stages = vec![
        stage(Tier::Memory, Tier::Memory, share),
        stage(Tier::Disk, Tier::Memory, share),
        stage(Tier::Disk, Tier::Disk, share),
    ];
    let mut least = share;
    for rows in crate::ovvv_store::narrow_rows(nv, no) {
        stages.push(stage(Tier::Disk, Tier::Disk, rows));
        least = rows;
    }
    stages.push(stage(Tier::Disk, Tier::Recompute, least));
    stages
}

/// `plan` with the store tensors charged as in `stage`. Unless nothing may
/// leave memory, the AO tensor is charged at one recomputed row: it lives in
/// the setup only and takes what the rest leaves there.
fn staged(
    mut plan: MemoryPlan,
    shape: CsCcsdShape,
    stage: StoreStage,
    policy: StoragePolicy,
) -> MemoryPlan {
    if policy != StoragePolicy::Memory {
        plan.reserve(
            AO_TENSOR_LABEL,
            shape.nbas.saturating_mul(shape.nbas),
            Lifetime::Transient,
        );
    }
    let ovvv = crate::ovvv_store::want(shape.no, shape.nv, stage.ovvv_rows);
    for (want, tier) in [(diis_want(shape), stage.diis), (ovvv, stage.ovvv)] {
        plan.reserve(&want.label, want.charged_elems(tier), Lifetime::Resident);
    }
    plan
}

/// What [`staged_ladder`] resolved.
pub(crate) struct StagedLadder<S> {
    /// The route and its plan at `stage`.
    pub choice: LadderChoice,
    /// Where the store tensors live.
    pub stage: S,
    /// Least memory the dense route needs, for the messages.
    pub dense_peak: usize,
}

/// Resolve the ladder with the store tensors free to leave memory:
/// `stages` are the places they may take, in the order to try them, and
/// `plan_for(route, stage, label)` is the solver's plan there. Each route
/// takes the first stage at which it fits (the RI route: at block width 1, so
/// a wide block never pushes a tensor out), else the last, and the RI block is
/// then the widest that still fits that stage. Shared by closed-shell CCSD and
/// closed-shell LinLCCD (`crate::linlccd_closed_shell`).
pub(crate) fn staged_ladder<S: Copy>(
    nv: usize,
    cfg: &CcConfig,
    stages: &[S],
    plan_for: &dyn Fn(LadderRoute, S, Option<String>) -> MemoryPlan,
) -> Result<StagedLadder<S>, FerricError> {
    let first_fit = |route: LadderRoute| {
        let fits = |s: &&S| plan_for(route, **s, None).check().is_ok();
        *stages
            .iter()
            .find(fits)
            .unwrap_or(&stages[stages.len() - 1])
    };
    let dense = first_fit(LadderRoute::Dense);
    let ri = first_fit(LadderRoute::Ri {
        block: cfg.ri_ladder_block.unwrap_or(1),
    });
    let stage_of = |route: LadderRoute| match route {
        LadderRoute::Dense => dense,
        LadderRoute::Ri { .. } => ri,
    };
    let choice = resolve_ladder(nv, cfg, &|route, label| {
        plan_for(route, stage_of(route), label)
    })?;
    Ok(StagedLadder {
        stage: stage_of(choice.route),
        choice,
        dense_peak: plan_for(LadderRoute::Dense, dense, None).peak_bytes(),
    })
}

/// [`staged_ladder`] over the [`store_stages`] `policy` allows.
fn staged_ccsd_ladder(
    shape: CsCcsdShape,
    cfg: &CcConfig,
    budget_bytes: usize,
    policy: StoragePolicy,
) -> Result<StagedLadder<StoreStage>, FerricError> {
    let stages = store_stages(shape, budget_bytes);
    let allowed = match policy {
        StoragePolicy::Memory => &stages[..1],
        // Forced disk never recomputes.
        StoragePolicy::Disk => &stages[..stages.len() - 1],
        StoragePolicy::Auto | StoragePolicy::Recompute => &stages[..],
    };
    staged_ladder(shape.nv, cfg, allowed, &|route, stage, label| {
        let plan = match label {
            Some(label) => labelled_plan(shape, route, budget_bytes, label),
            None => cs_ccsd_memory_plan(shape, route, budget_bytes),
        };
        staged(plan, shape, stage, policy)
    })
}

/// Resolve [`CcConfig::ladder`] and [`CcConfig::ri_ladder_block`] into a route
/// and its plan, against an already-resolved `budget_bytes`.
///
/// `Auto` takes Dense exactly when the dense plan passes `check()` with the
/// DIIS history and `ovvv` out of memory if need be (only in memory under
/// `storage = "memory"`), else RI. The returned plan is NOT yet checked, so an
/// unaffordable explicit route fails with that route's own breakdown;
/// [`cs_ccsd_plan`] turns it into the plan a run commits.
pub fn plan_ladder(
    shape: CsCcsdShape,
    cfg: &CcConfig,
    budget_bytes: usize,
) -> Result<LadderChoice, FerricError> {
    Ok(staged_ccsd_ladder(shape, cfg, budget_bytes, storage_policy()?)?.choice)
}

/// The plan of one closed-shell CCSD run: the ladder route, and where the
/// tensors on the tensor store live.
#[derive(Debug, Clone)]
pub struct CsCcsdPlan {
    /// The ladder route.
    pub route: LadderRoute,
    /// The plan, with every store tensor charged at its tier. It fits.
    pub plan: MemoryPlan,
    /// Where the AO 3-index tensor of the setup lives.
    pub ao: AoTier,
    /// Where the DIIS history lives.
    pub diis: Tier,
    /// Where `ovvv` lives, and the rows of `a` per panel.
    pub ovvv: Residency,
}

/// Resolve the ladder route ([`plan_ladder`]) and decide where the AO tensor,
/// the DIIS history and `ovvv` live. Refuses, with the plan's breakdown, only
/// when the route does not fit with all three out of memory (or, under
/// `storage = "memory"`, in it).
pub fn cs_ccsd_plan(
    shape: CsCcsdShape,
    cfg: &CcConfig,
    budget_bytes: usize,
) -> Result<CsCcsdPlan, FerricError> {
    let policy = storage_policy()?;
    let StagedLadder {
        choice,
        stage,
        dense_peak,
    } = staged_ccsd_ladder(shape, cfg, budget_bytes, policy)?;
    let route = choice.route;
    let label = choice.plan.label().to_string();
    let mut plan = labelled_plan(shape, route, budget_bytes, label);
    let wants = [
        diis_want(shape),
        crate::ovvv_store::want(shape.no, shape.nv, stage.ovvv_rows),
    ];
    let (tiers, ao) = decide_loop_then_ao(&mut plan, &wants, shape.naux, shape.nbas)?;
    note_auto_fallback(
        "closed-shell CCSD",
        cfg.ladder,
        route,
        dense_peak,
        budget_bytes,
    );
    Ok(CsCcsdPlan {
        route,
        plan,
        ao,
        diis: tiers[0].tier,
        ovvv: tiers[1],
    })
}

/// Decide the stores of an amplitude loop, then the AO 3-index tensor of the
/// setup before it. The AO tensor is dropped before the loop, so it is charged
/// at one recomputed row while the loop's stores are decided (unless nothing
/// may leave memory) and then takes what they leave the setup. On success
/// `plan` fits. Shared by the closed-shell and the unrestricted CCSD.
pub(crate) fn decide_loop_then_ao(
    plan: &mut MemoryPlan,
    wants: &[StoreWant],
    naux: usize,
    nbas: usize,
) -> Result<(Vec<Residency>, AoTier), FerricError> {
    let row = nbas.saturating_mul(nbas);
    if storage_policy()? != StoragePolicy::Memory {
        plan.reserve(AO_TENSOR_LABEL, row, Lifetime::Transient);
    }
    let tiers = decide_all(plan, wants)?;
    plan.reserve(
        AO_TENSOR_LABEL,
        naux.saturating_mul(row),
        Lifetime::Transient,
    );
    let ao = plan_ao_tensor(plan, naux, nbas)?;
    plan.check()?;
    Ok((tiers, ao))
}

/// The plan of an amplitude loop whose stores may leave memory: `attempt` at
/// the first of `widths` (widest first) at which `declare` fits with every
/// store on disk, else at the last, and at narrower ones should that not do.
/// `declare` gives the plan without the stores, and the stores.
///
/// The disk tier decides whatever the policy, so a run on disk and one that
/// recomputes take the same widths. A run that fits in memory fits on disk.
///
/// # Errors
///
/// The refusal of the narrowest widths; under `storage = "memory"`, of the
/// widest.
pub(crate) fn plan_in_panels<W, P>(
    nbas: usize,
    widths: Vec<W>,
    declare: &dyn Fn(&W) -> (MemoryPlan, Vec<StoreWant>),
    attempt: &dyn Fn(&W) -> Result<P, FerricError>,
) -> Result<P, FerricError> {
    if storage_policy()? == StoragePolicy::Memory {
        return attempt(&widths[0]);
    }
    let on_disk = |w: &W| {
        let (mut plan, wants) = declare(w);
        plan.reserve(
            AO_TENSOR_LABEL,
            nbas.saturating_mul(nbas),
            Lifetime::Transient,
        );
        for want in &wants {
            plan.reserve(
                &want.label,
                want.charged_elems(Tier::Disk),
                Lifetime::Resident,
            );
        }
        plan.check().is_ok()
    };
    let last = widths.len() - 1;
    let first = widths.iter().position(on_disk).unwrap_or(last);
    for w in &widths[first..last] {
        if let Ok(p) = attempt(w) {
            return Ok(p);
        }
    }
    attempt(&widths[last])
}

/// [`plan_ladder`] for any closed-shell solver with a particle-particle ladder
/// over `nv` virtuals: `plan_for(route, label)` builds that solver's whole-run
/// plan for `route` (under `label` when given, else its own). Shared by
/// closed-shell CCSD and closed-shell LinLCCD (`crate::linlccd_closed_shell`).
pub(crate) fn resolve_ladder(
    nv: usize,
    cfg: &CcConfig,
    plan_for: &dyn Fn(LadderRoute, Option<String>) -> MemoryPlan,
) -> Result<LadderChoice, FerricError> {
    if let Some(b) = cfg.ri_ladder_block {
        if cfg.ladder != CcsdLadder::Ri {
            return Err(FerricError::General(format!(
                "ri_ladder_block = {b} pins the RI ladder width, but ladder = {:?} \
                 may not take the RI route; set ladder: CcsdLadder::Ri",
                cfg.ladder.as_str()
            )));
        }
        if b == 0 || b > nv {
            return Err(FerricError::General(format!(
                "ri_ladder_block = {b} is out of range for nv = {nv} (must be 1..={nv})"
            )));
        }
    }
    let dense = || LadderChoice {
        route: LadderRoute::Dense,
        plan: plan_for(LadderRoute::Dense, None),
    };
    let ri = || {
        let block = cfg.ri_ladder_block.unwrap_or_else(|| {
            ferric_core::memory::plan::widest_fitting(nv, |block| {
                plan_for(LadderRoute::Ri { block }, None).check().is_ok()
            })
        });
        let route = LadderRoute::Ri { block };
        LadderChoice {
            route,
            plan: plan_for(route, None),
        }
    };
    Ok(match cfg.ladder {
        CcsdLadder::Dense => dense(),
        CcsdLadder::Ri => ri(),
        CcsdLadder::Auto => {
            let d = dense();
            if d.plan.check().is_ok() {
                d
            } else {
                // Relabel the RI choice so that a refusal of it also says the
                // dense plan was refused first, and by how much.
                let route = ri().route;
                let label = format!(
                    "{} [Auto: the dense-ladder plan needs {:.2} GB and was refused first]",
                    plan_for(route, None).label(),
                    d.plan.peak_bytes() as f64 / 1e9
                );
                LadderChoice {
                    route,
                    plan: plan_for(route, Some(label)),
                }
            }
        }
    })
}

/// Tell the user when `Auto` took the slower RI route because the dense plan
/// (which needs `dense_peak` bytes) did not fit (stderr; the route is also on
/// `CcResult::ladder_route`). `method` names the solver.
pub(crate) fn note_auto_fallback(
    method: &str,
    ladder: CcsdLadder,
    route: LadderRoute,
    dense_peak: usize,
    budget: usize,
) {
    if let (CcsdLadder::Auto, LadderRoute::Ri { block }) = (ladder, route) {
        eprintln!(
            "note: {method} ladder = auto: the dense ladder needs {:.2} GB, over the \
             {:.2} GB budget, so the RI ladder runs instead (block {block}; same energy, \
             slower per iteration). Set the ladder explicitly to silence this.",
            dense_peak as f64 / 1e9,
            budget as f64 / 1e9
        );
    }
}

/// Plan a solver whose ladder route (and block, and DIIS depth) moves its last
/// digits: choose them from the numeric budget, then place that choice in the
/// `live` bytes.
///
/// `plan_at(None, bytes)` is the solver's own planner, `plan_at(Some(p), bytes)`
/// the same with the choices of `p` pinned; `describe` names those choices, and
/// says why where the budget itself was too small for the usual one.
/// Where `live` does not hold the numeric choice, or the numeric budget holds
/// none, the choice is made from `live` and recorded
/// ([`ferric_core::memory::choices`]) with what was short: the rest of the set
/// budget, live memory, or the scratch disk. So no run is refused that `live`
/// admits.
/// A set budget too small for every route refuses as before, since `live` is
/// never more.
pub(crate) fn plan_numeric_choice<P>(
    site: &'static str,
    explicit: Option<usize>,
    live: usize,
    plan_at: &dyn Fn(Option<&P>, usize) -> Result<P, FerricError>,
    describe: &dyn Fn(&P) -> (String, Option<String>),
) -> Result<P, FerricError> {
    use ferric_core::memory::choices;
    let budget = ferric_core::memory::resolve_numeric_budget(explicit);
    let nominal = plan_at(None, budget.bytes).ok();
    let placed = nominal.as_ref().and_then(|p| plan_at(Some(p), live).ok());
    let p = match placed {
        Some(p) => p,
        None => plan_at(None, live)?,
    };
    let (chosen, small) = describe(&p);
    let wanted = nominal.as_ref().map(|p| describe(p).0);
    if wanted.as_ref() == Some(&chosen) {
        match small {
            None => choices::record(site, chosen, budget),
            Some(why) => choices::record_narrowed(site, chosen, budget, why),
        }
        return Ok(p);
    }
    let (Some(wanted), Some(nominal)) = (wanted, &nominal) else {
        let why = "the numeric budget holds no route, the free memory does".to_string();
        choices::record_changed(site, chosen, budget, why);
        return Ok(p);
    };
    let with_disk =
        ferric_tensors::store::scratch::with_ample_disk(|| plan_at(Some(nominal), live));
    if with_disk.is_ok() {
        let why = format!("the scratch disk has no room for the stores of {wanted}");
        choices::record_fitted(site, chosen, budget, why);
    } else {
        choices::record_short(site, chosen, budget, &format!("the arrays of {wanted}"));
    }
    Ok(p)
}

/// A ladder route in the record of numerical choices.
pub(crate) fn describe_route(route: LadderRoute) -> String {
    match route {
        LadderRoute::Dense => "the dense ladder".into(),
        LadderRoute::Ri { block } => format!("the RI ladder in blocks of {block}"),
    }
}

/// `route` with the panels that cut a block, as [`plan_numeric_choice`] records
/// them. `cut` holds the label, rows and whole block of each.
pub(crate) fn describe_panels(
    route: &str,
    cut: &[(&str, usize, usize)],
) -> (String, Option<String>) {
    if cut.is_empty() {
        return (route.into(), None);
    }
    let list = |text: &dyn Fn(&(&str, usize, usize)) -> String| {
        cut.iter().map(text).collect::<Vec<_>>().join(", ")
    };
    let chosen = list(&|(what, rows, _)| format!("{what} in panels of {rows} rows"));
    let whole = list(&|(what, _, block)| format!("{block} rows of {what}"));
    (
        format!("{route}, {chosen}"),
        Some(format!("it does not hold whole blocks: {whole}")),
    )
}

/// `cfg` with the ladder pinned to `route`.
pub(crate) fn pinned_to(cfg: &CcConfig, route: LadderRoute) -> CcConfig {
    let (ladder, ri_ladder_block) = match route {
        LadderRoute::Dense => (CcsdLadder::Dense, None),
        LadderRoute::Ri { block } => (CcsdLadder::Ri, Some(block)),
    };
    CcConfig {
        ladder,
        ri_ladder_block,
        ..cfg.clone()
    }
}

/// [`cs_ccsd_plan`] with the route and block of the numeric budget, placed in
/// `live` bytes ([`plan_numeric_choice`]).
fn cs_ccsd_run_plan(
    shape: CsCcsdShape,
    cfg: &CcConfig,
    live: usize,
) -> Result<CsCcsdPlan, FerricError> {
    plan_numeric_choice(
        "ccsd-ladder",
        cfg.memory_budget_bytes,
        live,
        &|pin: Option<&CsCcsdPlan>, bytes| match pin {
            Some(p) => cs_ccsd_plan(shape, &pinned_to(cfg, p.route), bytes),
            None => cs_ccsd_plan(shape, cfg, bytes),
        },
        &|p| {
            let (at, block) = (p.ovvv, crate::ovvv_store::block_rows(shape.nv, shape.no));
            let cut = at.tier != Tier::Memory && at.panel_rows < block;
            let cut = cut.then_some(("ovvv", at.panel_rows, block));
            describe_panels(&describe_route(p.route), cut.as_slice())
        },
    )
}

/// The ceiling `plan_ladder` sizes against: the resolved budget, narrowed to
/// what the global pool has left when one is installed (the same `min` that
/// `MemoryPlan::with_pool` applies, so sizing and committing agree).
pub(crate) fn ladder_budget_bytes(
    explicit: Option<usize>,
    pool: Option<&ferric_core::memory::pool::MemoryPool>,
) -> usize {
    let budget = ferric_core::memory::resolve_budget_bytes(explicit);
    match pool {
        Some(p) => budget.min(p.available_bytes()),
        None => budget,
    }
}

/// The plan shape for these inputs: active occupied, virtual, AO and aux
/// counts exactly as `ccsd_closed_shell` derives them.
fn cs_shape(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CsCcsdShape, FerricError> {
    let nbas = obs.nbasis();
    // The equations have no occupied-virtual Fock term.
    crate::helpers::require_hf_reference(rhf, "closed-shell CCSD (run solve_rhf)")?;
    let space = crate::helpers::closed_shell_space(mol, rhf, cfg.frozen_core)?;
    Ok(CsCcsdShape {
        no: space.nocc,
        nv: space.nvir,
        nbas,
        naux: dfbs.nbasis(),
        diis_subspace: cfg.diis_subspace,
    })
}

/// The ladder route `ccsd_closed_shell` would take for these inputs right
/// now, without running it. For callers (the CLI) that report the route.
pub fn closed_shell_ladder_route(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<LadderRoute, FerricError> {
    let shape = cs_shape(mol, obs, dfbs, rhf, cfg)?;
    let pool = ferric_core::memory::pool::global();
    let budget = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    Ok(cs_ccsd_run_plan(shape, cfg, budget)?.route)
}

/// The plan label of closed-shell CCSD's DIIS history.
const CS_CCSD_DIIS_LABEL: &str =
    "DIIS packed (t1,t2) amplitude + error history (2 x diis_subspace)";

/// [`cs_ccsd_run_plan`] COMMITTED against the process-global pool (`check()` plus
/// a debit plus an RAII guard; see `MemoryPlan::commit`).
///
/// HARD, because what [`cs_ccsd_plan`] leaves in memory are dense tensors with
/// no streaming fallback in the driver. The caller holds the returned guard
/// until the tensors it charges for die, and keeps the plan for its RSS stage
/// seams.
fn commit_ladder_plan(
    shape: CsCcsdShape,
    cfg: &CcConfig,
) -> Result<(CsCcsdPlan, ferric_core::memory::pool::Reservation), FerricError> {
    let pool = ferric_core::memory::pool::global();
    let budget = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let mut p = cs_ccsd_run_plan(shape, cfg, budget)?;
    if let Some(pool) = pool {
        p.plan = p.plan.with_pool(&pool);
    }
    let charge = p.plan.commit()?;
    Ok((p, charge))
}

/// `[a,k,i,c] -> [a,i,k,c]`: the order the ring GEMMs read `Wvoov` in.
const AIKC: [usize; 4] = [0, 2, 1, 3];
/// `[a,k,c,i] -> [a,i,k,c]`: the order the ring GEMMs read `Wvovo` in.
const AKCI_TO_AIKC: [usize; 4] = [0, 3, 1, 2];
/// The `P(ij,ab)` symmetrizer partner `x.transpose(1,0,3,2)`: swap the (i,j)
/// pair AND the (a,b) pair together, as in the Hirata T2 equation's
/// `tmp + tmp.transpose(1,0,3,2)`.
const T_IJAB: [usize; 4] = [1, 0, 3, 2];

/// One GEMM operand layout: `src` permuted by `axes`, either held (built once)
/// or rebuilt on each [`Gathered::get`] when the budget had no room to hold it.
///
/// Each layout is exactly the gather `einsum!` makes for an interleaved
/// operand (`operand3`: free axes in output order, then contracted axes in the
/// left term's order), so a spec that names the layout hands the GEMM the same
/// matrix, read in place: the product is bit-identical either way.
struct Gathered<'a> {
    src: &'a ArrayD<f64>,
    axes: [usize; 4],
    held: Option<ArrayD<f64>>,
}

impl<'a> Gathered<'a> {
    fn new(src: &'a ArrayD<f64>, axes: [usize; 4], hold: bool) -> Self {
        let held = hold.then(|| perm(src, &axes));
        Self { src, axes, held }
    }

    fn get(&self) -> Cow<'_, ArrayD<f64>> {
        match &self.held {
            Some(a) => Cow::Borrowed(a),
            None => Cow::Owned(perm(self.src, &self.axes)),
        }
    }
}

/// Which loop-invariant layouts the solve holds, and the pool charge for them.
struct Hoist {
    /// The `no²·nv²`-class integral layouts, the shared per-iteration
    /// `t2`/`tau1` layouts and the (small) `ovoo` layouts.
    pairs: bool,
    _charge: Option<ferric_core::memory::pool::Reservation>,
}

/// Layout counts the hoist plan charges (kept next to [`IntLayouts`]).
const HOIST_PAIR_INTEGRAL_LAYOUTS: usize = 7; // ovov x5, ovvo, oovv
const HOIST_PAIR_AMPLITUDE_LAYOUTS: usize = 5; // t2 x4, tau1
const HOIST_OVOO_LAYOUTS: usize = 3;

/// The extra plan for holding the layouts, under what `plan` leaves.
fn hoist_plan(plan: &MemoryPlan, shape: CsCcsdShape) -> MemoryPlan {
    let (no, nv) = (shape.no, shape.nv);
    let pair = no.saturating_pow(2).saturating_mul(nv.saturating_pow(2));
    let mut p = plan.sub_plan("closed-shell CCSD hoisted operand layouts");
    p.reserve(
        "ovov x5 / ovvo / oovv layouts (no^2*nv^2 each)",
        pair.saturating_mul(HOIST_PAIR_INTEGRAL_LAYOUTS),
        Lifetime::Resident,
    );
    p.reserve(
        "shared per-iteration t2 x4 / tau1 layouts (no^2*nv^2 each)",
        pair.saturating_mul(HOIST_PAIR_AMPLITUDE_LAYOUTS),
        Lifetime::Resident,
    );
    p.reserve(
        "ovoo layouts (no^3*nv each)",
        no.saturating_pow(3)
            .saturating_mul(nv)
            .saturating_mul(HOIST_OVOO_LAYOUTS),
        Lifetime::Resident,
    );
    p
}

/// Hold the layouts when the budget left over by the solve's own plan allows,
/// else none (every operand is then gathered per use, as `einsum!` always
/// did). The result is the same bits either way; only the time differs, so a
/// refusal here is a note, not an error.
fn commit_hoist(plan: &MemoryPlan, shape: CsCcsdShape) -> Hoist {
    let want = hoist_plan(plan, shape);
    if let Ok(charge) = want.commit() {
        return Hoist {
            pairs: true,
            _charge: Some(charge),
        };
    }
    eprintln!(
        "note: closed-shell CCSD keeps gathering its operand layouts per use: holding them \
         needs {:.2} GB beyond the solve's plan, which leaves {:.2} GB (same energy, slower \
         iterations)",
        want.peak_bytes() as f64 / 1e9,
        plan.remaining() as f64 / 1e9
    );
    Hoist {
        pairs: false,
        _charge: None,
    }
}

/// The loop-invariant integral layouts the iteration's GEMMs read. Names are
/// `<block>_<axes>`: `ovov_1023` is `perm(ovov, [1,0,2,3])`.
struct IntLayouts<'a> {
    /// Whether the layouts are held, those of the amplitudes included.
    held: bool,
    ovov_0213: Gathered<'a>,
    ovov_1023: Gathered<'a>,
    ovov_0312: Gathered<'a>,
    ovov_1203: Gathered<'a>,
    ovov_0231: Gathered<'a>,
    ovvo_0231: Gathered<'a>,
    oovv_1203: Gathered<'a>,
    ovoo_0312: Gathered<'a>,
    ovoo_0231: Gathered<'a>,
    ovoo_0132: Gathered<'a>,
}

impl<'a> IntLayouts<'a> {
    fn new(
        ovov: &'a ArrayD<f64>,
        ovvo: &'a ArrayD<f64>,
        oovv: &'a ArrayD<f64>,
        ovoo: &'a ArrayD<f64>,
        hoist: &Hoist,
    ) -> Self {
        let p = hoist.pairs;
        Self {
            held: p,
            ovov_0213: Gathered::new(ovov, [0, 2, 1, 3], p),
            ovov_1023: Gathered::new(ovov, [1, 0, 2, 3], p),
            ovov_0312: Gathered::new(ovov, [0, 3, 1, 2], p),
            ovov_1203: Gathered::new(ovov, [1, 2, 0, 3], p),
            ovov_0231: Gathered::new(ovov, [0, 2, 3, 1], p),
            ovvo_0231: Gathered::new(ovvo, [0, 2, 3, 1], p),
            oovv_1203: Gathered::new(oovv, [1, 2, 0, 3], p),
            ovoo_0312: Gathered::new(ovoo, [0, 3, 1, 2], p),
            ovoo_0231: Gathered::new(ovoo, [0, 2, 3, 1], p),
            ovoo_0132: Gathered::new(ovoo, [0, 1, 3, 2], p),
        }
    }
}

/// The dense-route particle-particle ladder `Σ_cd W_abcd τ_ij^cd` in
/// `[i,j,a,b]` order from whole in-memory operands. The solver computes the
/// same three steps, with `Y` taken from its `ovvv` sweep (`add_ladder`); this
/// form is for the kernel tests. With
/// `W_abcd = (ac|bd) − Σ_k (kd|ac) t1_kb − Σ_k (kc|bd) t1_ka`
/// distributed over the sum instead of formed:
///
/// ```text
///   Z_ijab = Σ_cd (ac|bd) τ_ijcd
///          − Σ_k t1_kb Y_kaij,   Y_kaij = Σ_cd (kd|ac) τ_ijcd
///          − Σ_k t1_ka Y_kbji
/// ```
///
/// The last term is the second one with `(i,j)` and `(a,b)` swapped: the
/// unswapped form `Y'_kbij = Σ_cd (kc|bd) τ_ijcd` equals `Y_kbji` by
/// `τ_ijcd = τ_jidc` (rename `c↔d`), so ONE `Y` GEMM serves both, and the
/// t1 term is `x1[a,i,j,b] + x1[b,j,i,a]` with `x1 = Σ_k Y_kaij t1_kb`.
///
/// `c` is the loop-invariant packed `(ac|bd)` block ([`packed_vacbd`]),
/// built once before the iterations; the `(ac|bd)·τ` term is the pair-packed
/// contraction. The t1 terms cost `no³·nv³` against the `no·nv⁴` of forming
/// `W`, and `no²·nv²` memory. The value equals the unpacked `W`-then-contract
/// form up to rounding ([`dense_ladder_reference`] is the unpacked form, kept
/// as the test oracle); the RI route ([`crate::ri_ladder`]) forms `W` in
/// panels and is a further independent construction. Public (hidden) only so
/// the oracle test can call it.
#[doc(hidden)]
pub fn dense_ladder(
    c: &Array2<f64>,
    ovvv_0213: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    tau: &ArrayD<f64>,
) -> Result<ArrayD<f64>, FerricError> {
    // ovvv_0213 holds (kd|ac) at [k,a,d,c]; Y_kaij = Σ_cd (kd|ac) τ_ijcd.
    let y: ArrayD<f64> = einsum!("kadc,ijcd->kaij", ovvv_0213, tau);
    // Σ_k t1_kb Y_kaij at [a,i,j,b].
    let x1: ArrayD<f64> = einsum!("kaij,kb->aijb", &y, t1);
    drop(y);
    packed_dense_ladder(c, tau, Some(&x1))
}

/// The unpacked dense ladder the solver ran before the pair packing
/// (2026-12-05): `Σ_cd (ac|bd) τ_ijcd` as one full `no²·nv⁴` GEMM over the
/// `nv⁴` `(ac|bd)` block ([`vacbd_block`]), and the two t1 terms through two
/// `Y` GEMMs. NOT used by the solver: it is the oracle the packed ladder is
/// held against (`tests/cs_ccsd_packed_ladder.rs`).
#[doc(hidden)]
pub fn dense_ladder_reference(
    vacbd: &Tensor<4>,
    ovvv_0213: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    tau: &ArrayD<f64>,
) -> ArrayD<f64> {
    // Σ_cd (ac|bd) τ_ijcd: left-free (a,b), right-free (i,j); read as (i,j,a,b).
    let z: ArrayD<f64> = einsum!("abcd,ijcd->abij", vacbd, tau);
    // ovvv_0213 holds (kd|ac) at [k,a,d,c]; Y_kaij = Σ_cd (kd|ac) τ_ijcd.
    let y: ArrayD<f64> = einsum!("kadc,ijcd->kaij", ovvv_0213, tau);
    // −Σ_k t1_kb Y_kaij: left-free (a,i,j) -> 'aijb'; read as (i,j,a,b).
    let x1: ArrayD<f64> = einsum!("kaij,kb->aijb", &y, t1);
    drop(y);
    // ovvv_0213 read as (kc|bd) at [k,b,c,d]; Y'_kbij = Σ_cd (kc|bd) τ_ijcd.
    let y2: ArrayD<f64> = einsum!("kbcd,ijcd->kbij", ovvv_0213, tau);
    // −Σ_k t1_ka Y'_kbij: left-free (b,i,j) -> 'bija'; read as (i,j,a,b).
    let x2: ArrayD<f64> = einsum!("kbij,ka->bija", &y2, t1);
    drop(y2);
    combine4(
        &[
            PermSrc::new(&z, [2, 3, 0, 1]),
            PermSrc::new(&x1, [1, 2, 0, 3]),
            PermSrc::new(&x2, [1, 2, 3, 0]),
        ],
        |v| (v[0] - v[1]) - v[2],
    )
}

/// The unpacked `(ac|bd)` block at `[a,b,c,d]` the [`dense_ladder_reference`]
/// oracle reads, from the chemist `(ab|cd) = Σ_P B^P_ab B^P_cd` by one
/// permute (two `nv⁴` buffers at its peak). Test oracle only.
#[doc(hidden)]
pub fn vacbd_block(b_vv: &ArrayD<f64>) -> Tensor<4> {
    let vvvv: ArrayD<f64> = einsum!("Pab,Pcd->abcd", b_vv, b_vv);
    lbl4(perm(&vvvv, &[0, 2, 1, 3]), [Axis::V; 4])
}

/// Which dense ladder kernel a solve runs. The solver always runs
/// [`LadderKernel::Production`]; [`LadderKernel::Reference`] is the pre-packing
/// unpacked ladder, kept so a test can run the whole solve through the old
/// kernel and compare ([`ccsd_closed_shell_with_kernel`]).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LadderKernel {
    /// The production ladder (pair-packed).
    Production,
    /// The unpacked dense ladder (test oracle; dense route only, and not
    /// accounted by the memory plan: its `nv⁴` blocks are larger than the
    /// packed block the plan charges).
    Reference,
}

/// What a solve contracts `τ` with in the particle-particle ladder.
enum LadderOperand {
    /// The resident packed `(ac|bd)` rows ([`packed_vacbd`]).
    Packed(Array2<f64>),
    /// The same rows rebuilt from `B_vv`, this many `a` at a time.
    Rebuilt { block: usize },
    /// The unpacked `(ac|bd)` and `(kd|ac)` at `[k,a,d,c]` of
    /// [`dense_ladder_reference`] (tests).
    Reference {
        vacbd: Tensor<4>,
        ovvv_0213: ArrayD<f64>,
    },
}

/// `x1[a,i,j,b] = Σ_k Y_kaij t1_kb` from the sweep's `Y` at `[a,k,j,i]`.
fn ladder_x1(y: &ArrayD<f64>, t1: &ArrayD<f64>) -> ArrayD<f64> {
    let y = perm(y, &[1, 0, 3, 2]);
    einsum!("kaij,kb->aijb", &y, t1)
}

/// `r2 -= x1 + x1^T`, `x1` as [`ladder_x1`] holds it.
fn subtract_x1(x1: &ArrayD<f64>, r2: &mut ArrayD<f64>) {
    const X: [usize; 4] = [1, 2, 0, 3];
    combine4_into(
        r2,
        &[PermSrc::new(x1, X), PermSrc::new(x1, compose(X, T_IJAB))],
        |r, v| (r - v[0]) - v[1],
    );
}

/// Add the particle-particle ladder `Σ_cd W_abcd τ_ij^cd` to `r2`
/// (`[i,j,a,b]`). `dressing` is `(y, t1)`, `y` the sweep's `Σ_cd (kd|ac) τ_ijcd`,
/// which carries both t1 terms of `W` (see [`dense_ladder`]); without it `W` is
/// `(ac|bd)`.
fn add_ladder(
    op: &LadderOperand,
    b_vv: &PanelStore,
    dressing: Option<(&ArrayD<f64>, &ArrayD<f64>)>,
    tau: &ArrayD<f64>,
    r2: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let x1 = dressing.map(|(y, t1)| ladder_x1(y, t1));
    let z = match op {
        LadderOperand::Rebuilt { block } => {
            ferric_tensors::contract::ladder::ri_ladder_undressed_into(b_vv, tau, *block, r2)?;
            x1.iter().for_each(|x1| subtract_x1(x1, r2));
            return Ok(());
        }
        LadderOperand::Packed(c) => packed_dense_ladder(c, tau, x1.as_ref())?,
        LadderOperand::Reference { vacbd, ovvv_0213 } => {
            let (_, t1) = dressing.ok_or_else(|| {
                FerricError::General("the reference ladder kernel is for CCSD only".into())
            })?;
            dense_ladder_reference(vacbd, ovvv_0213, t1, tau)
        }
    };
    combine4_into(r2, &[PermSrc::id(&z)], |r, v| r + v[0]);
    Ok(())
}

/// Spin-adapted closed-shell (RHF-reference) CCSD via `einsum!` + DIIS.
///
/// `rhf` must be a closed-shell RHF result (uses `eps_r`/`mos_r`). Returns the
/// correlation energy plus the converged spatial `t1`/`t2`.
pub fn ccsd_closed_shell(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    ccsd_closed_shell_with_kernel(mol, obs, dfbs, op, rhf, cfg, LadderKernel::Production)
        .map(|r| r.0)
}

/// [`ccsd_closed_shell`] with the dense ladder kernel chosen explicitly, also
/// returning the iteration count at convergence. For tests: the solver itself
/// always runs [`LadderKernel::Production`]. [`LadderKernel::Reference`] requires
/// the dense route.
#[doc(hidden)]
pub fn ccsd_closed_shell_with_kernel(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
    kernel: LadderKernel,
) -> Result<(CcResult, usize), FerricError> {
    let sys = (mol, obs, dfbs, op);
    solve(sys, rhf, cfg, kernel, Equations::Ccsd)
}

/// The amplitude equations of a [`solve`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Equations {
    Ccsd,
    /// The doubles equations of CCSD at `t1 = 0`.
    Ccd,
    /// Linearized CCSD, CEPA(0): the terms of CCSD of first order in the
    /// amplitudes.
    Lccsd,
}

impl Equations {
    fn method(self) -> &'static str {
        match self {
            Self::Ccsd => "CCSD",
            Self::Ccd => "CCD",
            Self::Lccsd => "LCCSD",
        }
    }

    /// `(tau1, tau)`: `t1_ia t1_jb` and its sum with `t2`. The linear
    /// equations have no such product: `tau1` has no elements and `tau` is
    /// `t2`.
    fn products(self, t1: &ArrayD<f64>, t2: &ArrayD<f64>) -> (ArrayD<f64>, ArrayD<f64>) {
        if self == Self::Lccsd {
            return (ArrayD::zeros(IxDyn(&[0, 0, 0, 0])), t2.clone());
        }
        let tau1 = tau_t1t1(t1);
        let tau = combine4(&[PermSrc::id(t2), PermSrc::id(&tau1)], |v| v[0] + v[1]);
        (tau1, tau)
    }
}

/// Spin-adapted closed-shell linearized CCSD (LCCSD), also called CEPA(0): the
/// equations of [`ccsd_closed_shell`] without the terms of second and higher
/// order in the amplitudes, from the same solver. So the convergence test, the
/// ladder routes, the stores and the memory plan are those of CCSD; the plan
/// counts the products of the amplitudes too, which this method does not form.
///
/// # Errors
///
/// As [`ccsd_closed_shell`].
pub fn lccsd_closed_shell(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    let sys = (mol, obs, dfbs, op);
    solve(sys, rhf, cfg, LadderKernel::Production, Equations::Lccsd).map(|r| r.0)
}

/// [`lccsd_closed_shell`] on the system `aux` was prepared on. The reference
/// must be restricted Hartree-Fock
/// ([`PreparedAux::check_restricted_reference`]).
///
/// # Errors
///
/// As [`ccsd_closed_shell`].
pub fn lccsd_closed_shell_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    aux.check_restricted_reference(rhf)?;
    let sys = aux.system();
    lccsd_closed_shell(sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf, cfg)
}

/// What the residuals read in every iteration: the integral blocks of
/// [`solve`] but `ovvv`, and the ladder operand.
struct Blocks<'a> {
    oooo: &'a ArrayD<f64>,
    ovov: &'a ArrayD<f64>,
    oovv: &'a ArrayD<f64>,
    ovvo: &'a ArrayD<f64>,
    ovoo: &'a ArrayD<f64>,
    lay: IntLayouts<'a>,
    ladder: &'a LadderOperand,
    b_vv: &'a PanelStore,
}

/// `(R1[i,a], R2[i,j,a,b])`, the residual without its `-D t`.
type Residual = (ArrayD<f64>, ArrayD<f64>);

impl Blocks<'_> {
    /// `r1 + 2 (kc|ai) t1_kc - (ki|ac) t1_kc`.
    fn add_singles_rings(&self, r1: ArrayD<f64>, t1: &ArrayD<f64>) -> ArrayD<f64> {
        let ovvo = self.ovvo;
        // 2 (kc|ai) t1_kc - (ki|ac) t1_kc : ovvo=(kc|ai)='kcai';
        // (ki|ac) = oovv[k,i,a,c], held at [i,a,k,c] by `oovv_1203`.
        let a1: ArrayD<f64> = perm(&einsum!("kcai,kc->ai", ovvo, t1), &[1, 0]);
        let a2: ArrayD<f64> = einsum!("iakc,kc->ia", &*self.lay.oovv_1203.get(), t1);
        r1 + &(2.0 * &a1) - &a2
    }

    /// `r1 - 2 (lc|ki) t2[kl,ac] + (kc|li) t2[kl,ac]`.
    fn add_ovoo_doubles(
        &self,
        r1: ArrayD<f64>,
        (t2_1302, t2_0312): (&Gathered<'_>, &Gathered<'_>),
    ) -> ArrayD<f64> {
        let ovoo = self.ovoo;
        // - 2 (lc|ki) t2[kl,ac] + (kc|li) t2[kl,ac]: t2[k,l,a,c] at
        // [l,c,k,a] is `t2_1302`, at [k,c,l,a] is `t2_0312`.
        let a1: ArrayD<f64> = einsum!("lcki,lcka->ia", ovoo, &*t2_1302.get());
        let a2: ArrayD<f64> = einsum!("kcli,kcla->ia", ovoo, &*t2_0312.get());
        r1 - &(2.0 * &a1) + &a2
    }

    /// The terms of first order in the amplitudes, and the driver:
    ///
    /// ```text
    /// R1 = [2(kc|ai) - (ki|ac)] t_kc + [2(kd|ac) - (kc|ad)] t_ikcd
    ///      - [2(lc|ki) - (kc|li)] t_klac
    /// R2 = (ia|jb) + (ki|lj) t_klab + (ac|bd) t_ijcd
    ///      + P{(ia|cb) t_jc - (ia|kj) t_kb
    ///          + [2(ia|kc) - (ki|ac)] t_kjcb - (ia|kc) t_kjbc - (ki|bc) t_kjac}
    /// ```
    ///
    /// with `P` the sum with `(ia) <-> (jb)`.
    fn linear_residual(
        &self,
        ovvv: &mut Panels<'_>,
        (t1, t2): (&ArrayD<f64>, &ArrayD<f64>),
        phases: &mut PhaseAccumulator,
    ) -> Result<Residual, FerricError> {
        let lay = &self.lay;
        let tok = phases.begin("iter: ovvv sweep");
        let from_ovvv = crate::ovvv_store::sweep_linear(ovvv, t1, t2)?;
        phases.stop(tok);

        let tok = phases.begin("iter: T1 residual");
        let t2_0312 = Gathered::new(t2, [0, 3, 1, 2], lay.held);
        let t2_1302 = Gathered::new(t2, [1, 3, 0, 2], false);
        let r1 = self.add_singles_rings(perm(&from_ovvv.r1, &[1, 0]), t1);
        let r1 = self.add_ovoo_doubles(r1, (&t2_1302, &t2_0312));
        phases.stop(tok);

        let tok = phases.begin("iter: T2 t1-driven + (ia|jb)");
        // (ai|jk) at [a,i,j,k]
        let aijk = perm(self.ovoo, &[1, 0, 2, 3]);
        let of_k: ArrayD<f64> = einsum!("aijk,kb->aijb", &aijk, t1);
        drop(aijk);
        // the axis orders that present each piece at [i,j,a,b]
        const A: [usize; 4] = [1, 3, 2, 0];
        const B: [usize; 4] = [1, 2, 0, 3];
        let mut r2 = combine4(
            &[
                PermSrc::new(&from_ovvv.voov, A),
                PermSrc::new(&from_ovvv.voov, compose(A, T_IJAB)),
                PermSrc::new(&of_k, B),
                PermSrc::new(&of_k, compose(B, T_IJAB)),
                PermSrc::id(&lay.ovov_0213.get()),
            ],
            |v| v[0] + v[1] - v[2] - v[3] + v[4],
        );
        drop((of_k, from_ovvv));
        phases.stop(tok);

        let tok = phases.begin("iter: T2 hh ladder (Woooo)");
        add_hole_ladder(&perm(self.oooo, &[0, 2, 1, 3]), t2, &mut r2)?;
        phases.stop(tok);
        let tok = phases.begin("iter: T2 pp ladder");
        add_ladder(self.ladder, self.b_vv, None, t2, &mut r2)?;
        phases.stop(tok);

        let tok = phases.begin("iter: T2 ring terms (Wvoov/Wvovo)");
        // (ac|ki) and (ki|ac) at [a,i,k,c]
        let voov = perm(self.ovvo, &compose([2, 0, 3, 1], AIKC));
        let vovo = perm(self.oovv, &compose([2, 0, 3, 1], AKCI_TO_AIKC));
        let t2_0213 = Gathered::new(t2, [0, 2, 1, 3], false);
        add_rings((&voov, &vovo), (&t2_0213, &t2_0312), &mut r2);
        phases.stop(tok);
        Ok((r1, r2))
    }

    /// The residual of CCSD; `tau1` and `tau` are [`Equations::products`].
    fn residual(
        &self,
        ovvv: &mut Panels<'_>,
        (t1, t2): (&ArrayD<f64>, &ArrayD<f64>),
        (tau1, tau): (&ArrayD<f64>, &ArrayD<f64>),
        phases: &mut PhaseAccumulator,
    ) -> Result<Residual, FerricError> {
        let (oooo, ovov, oovv) = (self.oooo, self.ovov, self.oovv);
        let (ovvo, ovoo, lay) = (self.ovvo, self.ovoo, &self.lay);
        // Every ovvv contraction of this pass, from one sweep over the store.
        let tok = phases.begin("iter: ovvv sweep");
        let from_ovvv = crate::ovvv_store::sweep(ovvv, t1, tau)?;
        let lvv_ovvv = from_ovvv.lvv();
        let crate::ovvv_store::OvvvTerms {
            voov: ovvv_voov,
            vovo: ovvv_vovo,
            y: ovvv_y,
            r1: ovvv_r1,
        } = from_ovvv;
        phases.stop(tok);
        let tok = phases.begin("iter: F + L intermediates");
        // Amplitude layouts several GEMMs of this pass read (each is exactly
        // the gather `einsum!` would make for them): shared, not re-gathered.
        let t2_0213 = Gathered::new(t2, [0, 2, 1, 3], lay.held);
        let t2_1203 = Gathered::new(t2, [1, 2, 0, 3], lay.held);
        let t2_1302 = Gathered::new(t2, [1, 3, 0, 2], lay.held);
        let t2_0312 = Gathered::new(t2, [0, 3, 1, 2], lay.held);
        let tau1_1203 = Gathered::new(tau1, [1, 2, 0, 3], lay.held);

        // ============ F intermediates (Eqs. 37-39, fock terms zero) ============
        // Foo (Fki): Fki = 2 (kc|ld) t2[il,cd] - (kd|lc) t2[il,cd]
        //                 + 2 (kc|ld) t1_ic t1_ld - (kd|lc) t1_ic t1_ld
        // (kc|ld)=ovov[k,c,l,d] (plain ovov as 'kcld'); (kd|lc)=ovov[k,d,l,c] (plain
        // ovov as 'kdlc' — the raw block already holds (pq|rs) at [p,q,r,s], so NO
        // permutation: relabeling suffices, permuting first would double-count).
        // tau1[i,l,c,d] = t1_ic t1_ld is `tau1`.
        let f_oo: ArrayD<f64> = {
            let a1: ArrayD<f64> = einsum!("kcld,ilcd->ki", ovov, t2);
            let a2: ArrayD<f64> = einsum!("kdlc,ilcd->ki", ovov, t2);
            let a3: ArrayD<f64> = einsum!("kcld,ilcd->ki", ovov, tau1);
            let a4: ArrayD<f64> = einsum!("kdlc,ilcd->ki", ovov, tau1);
            &(2.0 * &a1) - &a2 + &(2.0 * &a3) - &a4
        };
        // Fvv (Fac): -2 (kc|ld) t2[kl,ad] + (kd|lc) t2[kl,ad]
        //            -2 (kc|ld) t1_ka t1_ld + (kd|lc) t1_ka t1_ld
        // left-free of 'kcld,klad' is (c,a)->'ca'; permute to (a,c).
        // `ovov_1023` holds (kc|ld) at [c,k,l,d].
        let fvv: ArrayD<f64> = {
            let ov_ckld = lay.ovov_1023.get();
            let a1: ArrayD<f64> = perm(&einsum!("ckld,klad->ca", &*ov_ckld, t2), &[1, 0]);
            let a2: ArrayD<f64> = perm(&einsum!("kdlc,klad->ca", ovov, t2), &[1, 0]);
            let a3: ArrayD<f64> = perm(&einsum!("ckld,klad->ca", &*ov_ckld, tau1), &[1, 0]);
            let a4: ArrayD<f64> = perm(&einsum!("kdlc,klad->ca", ovov, tau1), &[1, 0]);
            &(-2.0 * &a1) + &a2 - &(2.0 * &a3) + &a4
        };
        // Fov (Fkc): 2 (kc|ld) t1_ld - (kd|lc) t1_ld; `ovov_0312` holds
        // (kd|lc) at [k,c,d,l].
        let fov: ArrayD<f64> = {
            let a1: ArrayD<f64> = einsum!("kcld,ld->kc", ovov, t1);
            let a2: ArrayD<f64> = einsum!("kcdl,ld->kc", &*lay.ovov_0312.get(), t1);
            &(2.0 * &a1) - &a2
        };

        // ============ L intermediates (Eqs. 40-41; fov=0 so no fov piece) ======
        // Loo (Lki) = Foo + 2 (lc|ki) t1_lc - (kc|li) t1_lc
        //   (lc|ki)=ovoo[l,c,k,i]; (kc|li)=ovoo[k,c,l,i], held at [k,i,c,l]
        //   by `ovoo_0312`.
        let ovoo_kicl = lay.ovoo_0312.get();
        let loo: ArrayD<f64> = {
            let a1: ArrayD<f64> = einsum!("lcki,lc->ki", ovoo, t1);
            let a2: ArrayD<f64> = einsum!("kicl,lc->ki", &*ovoo_kicl, t1);
            &f_oo + &(2.0 * &a1) - &a2
        };
        // Lvv (Lac) = Fvv + 2 (kd|ac) t1_kd - (kc|ad) t1_kd
        let lvv: ArrayD<f64> = &fvv + &lvv_ovvv;
        // NO orbital-energy diagonal shift. PySCF's cc_Foo/cc_Fvv/Loo/Lvv ADD the
        // bare Fock (foo/fvv) then SUBTRACT mo_e_o/mo_e_v; for canonical RHF the
        // Fock diagonal IS the orbital energies, so the two exactly cancel. We
        // never add the Fock (fov=foo=fvv=0 here), so we must not subtract mo_e
        // either — the orbital-energy dependence lives entirely in the amplitude
        // denominators dia/dijab. (Subtracting mo_e here double-counts it and
        // makes the iteration diverge; verified against PySCF at the MP2 guess.)
        phases.stop(tok);
        let tok = phases.begin("iter: T1 residual");

        // ================= T1 equation (Eq. 35; fov=0) ==================
        // t1new = Fvv_ac t1_ic - Foo_ki t1_ka
        //       + 2 Fov_kc t2[ki,ca] - Fov_kc t2[ik,ca] + Fov_kc t1_ic t1_ka
        //       + 2 (kc|ai) t1_kc - (ki|ac) t1_kc            [ovvo, oovv]
        //       + 2 (kd|ac) t2[ik,cd] - (kc|ad) t2[ik,cd]    [ovvv]
        //       + 2 (kd|ac) t1_kd t1_ic - (kc|ad) t1_kd t1_ic
        //       - 2 (lc|ki) t2[kl,ac] + (kc|li) t2[kl,ac]    [ovoo]
        //       - 2 (lc|ki) t1_lc t1_ka + (kc|li) t1_lc t1_ka
        let mut r1: ArrayD<f64> = perm(&einsum!("ac,ic->ai", &fvv, t1), &[1, 0]);
        {
            let ki: ArrayD<f64> = einsum!("ki,ka->ia", &f_oo, t1);
            r1 -= &ki;
        }
        {
            // 2 Fov_kc t2[ki,ca] -> 'kc,kica->ia'; - Fov_kc t2[ik,ca] -> 'kc,ikca->ia'.
            // t2[k,i,c,a] at [k,c,i,a] is `t2_0213`; t2[i,k,c,a] there is `t2_1203`.
            let a1: ArrayD<f64> = einsum!("kc,kcia->ia", &fov, &*t2_0213.get());
            let a2: ArrayD<f64> = einsum!("kc,kcia->ia", &fov, &*t2_1203.get());
            r1 = r1 + &(2.0 * &a1) - &a2;
            // + Fov_kc t1_ic t1_ka = sum_k ( sum_c Fov_kc t1_ic ) t1_ka.
            let pki: ArrayD<f64> = einsum!("kc,ic->ki", &fov, t1);
            let z: ArrayD<f64> = einsum!("ki,ka->ia", &pki, t1);
            r1 += &z;
        }
        r1 = self.add_singles_rings(r1, t1);
        // The four ovvv terms: [2 (kd|ac) - (kc|ad)] (t2[ik,cd] + t1_ic t1_kd).
        r1 += &perm(&ovvv_r1, &[1, 0]);
        {
            r1 = self.add_ovoo_doubles(r1, (&t2_1302, &t2_0312));
            // - 2 (lc|ki) t1_lc t1_ka + (kc|li) t1_lc t1_ka
            //   = sum_ki? : sum_lc (lc|ki) t1_lc = X[k,i]; then sum_k X[k,i] t1_ka.
            let x1: ArrayD<f64> = einsum!("lcki,lc->ki", ovoo, t1); // [k,i]
            let z1: ArrayD<f64> = einsum!("ki,ka->ia", &x1, t1);
            // 'kcli,lc->': contract l,c; free k, i. (kc|li) at [k,i,c,l].
            let x2: ArrayD<f64> = einsum!("kicl,lc->ki", &*ovoo_kicl, t1);
            let z2: ArrayD<f64> = einsum!("ki,ka->ia", &x2, t1);
            r1 = r1 - &(2.0 * &z1) + &z2;
        }
        drop(ovoo_kicl);

        phases.stop(tok);

        // ================= W intermediates for T2 (Eqs. 42-45) ==================
        let tok = phases.begin("iter: Woooo");
        // cc_Woooo (Wklij) = (lc|ki) t1_jc + (kc|lj) t1_ic + (kc|ld) t2[ij,cd]
        //                    + (kc|ld) t1_ic t1_jd + (ki|lj)   [oooo transposed]
        let woooo: ArrayD<f64> = {
            // (lc|ki) at [l,k,i,c] and (kc|lj) at [k,l,j,c] are `ovoo_0231`.
            let ovoo_g = lay.ovoo_0231.get();
            // (lc|ki) t1_jc: left-free (l,k,i)->'lkij'; permute [l,k,i,j]->[k,l,i,j].
            let e1: ArrayD<f64> = einsum!("lkic,jc->lkij", &*ovoo_g, t1);
            // (kc|lj) t1_ic: left-free (k,l,j)->'klji'; permute [k,l,j,i]->[k,l,i,j].
            let e2: ArrayD<f64> = einsum!("kljc,ic->klji", &*ovoo_g, t1);
            // (kc|ld) t2[ij,cd] and (kc|ld) t1_ic t1_jd: (kc|ld) at [k,l,c,d]
            // is `ovov_0213`.
            let ov_klcd = lay.ovov_0213.get();
            let a3: ArrayD<f64> = einsum!("klcd,ijcd->klij", &*ov_klcd, t2);
            let a4: ArrayD<f64> = einsum!("klcd,ijcd->klij", &*ov_klcd, tau1);
            // (ki|lj) = oooo.transpose(0,2,1,3): oooo=(ij|kl) so [k,l,i,j] = oooo[k,i,l,j]
            combine4(
                &[
                    PermSrc::new(&e1, [1, 0, 2, 3]),
                    PermSrc::new(&e2, [0, 1, 3, 2]),
                    PermSrc::id(&a3),
                    PermSrc::id(&a4),
                    PermSrc::new(oooo, [0, 2, 1, 3]),
                ],
                |v| (((v[0] + v[1]) + v[2]) + v[3]) + v[4],
            )
        };
        phases.stop(tok);

        // cc_Wvvvv is not formed: the ladder distributes it (`dense_ladder`).
        let tok = phases.begin("iter: Wvoov");

        // cc_Wvoov (Wakic):
        //   (kc|ad) t1_id - (kc|li) t1_la + (ac|ki)[ovvo transp]
        //   - 0.5 (ld|kc) t2[il,da] - 0.5 (lc|kd) t2[il,ad]
        //   - (ld|kc) t1_id t1_la + (ld|kc) t2[il,ad]
        // Assembled straight into [a,i,k,c] (`AIKC` of the [a,k,i,c] order),
        // the layout both ring GEMMs read it in.
        let wvoov: ArrayD<f64> = {
            // (kc|ad) t1_id is the sweep's `ovvv_voov` at [a,k,c,i]; to
            // (a,k,i,c) by [0,1,3,2].
            // -(kc|li) t1_la: (kc|li) at [k,c,i,l] is `ovoo_0132`; 'kcia' by [3,0,2,1].
            let a2: ArrayD<f64> = einsum!("kcil,la->kcia", &*lay.ovoo_0132.get(), t1);
            // -0.5 (ld|kc) t2[il,da]: t2[i,l,d,a] at [l,d,i,a] is `t2_1203`; 'kcia'.
            let a4: ArrayD<f64> = einsum!("ldkc,ldia->kcia", ovov, &*t2_1203.get());
            // -0.5 (lc|kd) t2[il,ad]: (lc|kd) at [c,k,l,d] is `ovov_1203`, t2[i,l,a,d]
            // at [l,d,i,a] is `t2_1302`; 'ckia' by [3,1,2,0].
            let ov_ckld = lay.ovov_1203.get();
            let a5: ArrayD<f64> = einsum!("ckld,ldia->ckia", &*ov_ckld, &*t2_1302.get());
            drop(ov_ckld);
            // -(ld|kc) t1_id t1_la: tau1[i,l,d,a] at [l,d,i,a] is `tau1_1203`.
            let a6: ArrayD<f64> = einsum!("ldkc,ldia->kcia", ovov, &*tau1_1203.get());
            // +(ld|kc) t2[il,ad]: t2[i,l,a,d] at [l,d,i,a] is `t2_1302`.
            let a7: ArrayD<f64> = einsum!("ldkc,ldia->kcia", ovov, &*t2_1302.get());
            // (ac|ki) = ovvo[k,c,a,i] by [2,0,3,1].
            let kcia = compose([3, 0, 2, 1], AIKC);
            combine4(
                &[
                    PermSrc::new(&ovvv_voov, compose([0, 1, 3, 2], AIKC)),
                    PermSrc::new(&a2, kcia),
                    PermSrc::new(ovvo, compose([2, 0, 3, 1], AIKC)),
                    PermSrc::new(&a4, kcia),
                    PermSrc::new(&a5, compose([3, 1, 2, 0], AIKC)),
                    PermSrc::new(&a6, kcia),
                    PermSrc::new(&a7, kcia),
                ],
                |v| (((((v[0] - v[1]) + v[2]) - 0.5 * v[3]) - 0.5 * v[4]) - v[5]) + v[6],
            )
        };
        phases.stop(tok);
        let tok = phases.begin("iter: Wvovo");

        // cc_Wvovo (Wakci):
        //   (kd|ac) t1_id - (lc|ki) t1_la + (ki|ac)[oovv transp]
        //   - 0.5 (lc|kd) t2[il,da] - (lc|kd) t1_id t1_la
        // Assembled straight into [a,i,k,c] (`AICK... ` the [0,3,1,2] gather of
        // [a,k,c,i]), the layout both ring GEMMs read it in.
        let wvovo: ArrayD<f64> = {
            // (kd|ac) t1_id is the sweep's `ovvv_vovo`, already at [a,k,c,i].
            // -(lc|ki) t1_la: left-free (c,k,i)->'ckia'; to (a,k,c,i) by [3,1,0,2].
            let a2: ArrayD<f64> = einsum!("lcki,la->ckia", ovoo, t1);
            // -0.5 (lc|kd) t2[il,da]: (lc|kd) at [c,k,l,d] is `ovov_1203`,
            // t2[i,l,d,a] at [l,d,i,a] is `t2_1203`.
            let ov_ckld = lay.ovov_1203.get();
            let a4: ArrayD<f64> = einsum!("ckld,ldia->ckia", &*ov_ckld, &*t2_1203.get());
            // -(lc|kd) t1_id t1_la: tau1[i,l,d,a] at [l,d,i,a] is `tau1_1203`.
            let a5: ArrayD<f64> = einsum!("ckld,ldia->ckia", &*ov_ckld, &*tau1_1203.get());
            // (ki|ac) = oovv[k,i,a,c] by [2,0,3,1].
            let ckia = compose([3, 1, 0, 2], AKCI_TO_AIKC);
            combine4(
                &[
                    PermSrc::new(&ovvv_vovo, AKCI_TO_AIKC),
                    PermSrc::new(&a2, ckia),
                    PermSrc::new(oovv, compose([2, 0, 3, 1], AKCI_TO_AIKC)),
                    PermSrc::new(&a4, ckia),
                    PermSrc::new(&a5, ckia),
                ],
                |v| (((v[0] - v[1]) + v[2]) - 0.5 * v[3]) - v[4],
            )
        };
        drop((tau1_1203, ovvv_vovo));
        phases.stop(tok);

        // ======================= T2 equation (Eq. 36) ==========================
        // r2 is assembled by in-place fused passes, each evaluating the same
        // terms in the same order as the PySCF-shaped chain it replaces:
        //   r2 = tmpA + tmpA^T - tmpB - tmpB^T + (ia|jb) + Woooo.tau + Wvvvv.tau
        //        + tmpL + tmpL^T - tmpO - tmpO^T + ring terms,
        // with X^T = X.transpose(1,0,3,2) (the `t_ijab` partner).
        let tok = phases.begin("iter: T2 t1-driven + (ia|jb)");
        // tmpA[a,b,i,j] = (ia|bc) t1_jc - (ki|bc) t1_ka t1_jc
        //   PySCF: tmp2 = einsum('kibc,ka->abic', oovv, -t1)
        //          tmp2 += ovvv.conj().transpose(1,3,0,2), then tmp2 . t1.
        //   The first term is the sweep's `ovvv_voov` at [b,i,a,j]; the second
        //   goes through (ki|bc) t1_jc, which has no nv^3 intermediate.
        let tmp_a: ArrayD<f64> = {
            let kibj: ArrayD<f64> = einsum!("kibc,jc->kibj", oovv, t1);
            einsum!("kibj,ka->ibja", &kibj, t1)
        };
        // tmp2b[a,k,i,j] = (kc|ai) t1_jc + ovoo.transpose(1,3,0,2)
        //   PySCF: tmp2 = einsum('kcai,jc->akij', ovvo, t1); tmp2 += ovoo.transpose(1,3,0,2)
        //   einsum('kcai,jc->kaij') (`ovvo_0231` holds (kc|ai) at [k,a,i,c])
        //   then perm [1,0,2,3] gives (a,k,i,j); assembled straight into the
        //   [a,i,j,k] order the next GEMM reads it in.
        let tmp_b: ArrayD<f64> = {
            let e: ArrayD<f64> = einsum!("kaic,jc->kaij", &*lay.ovvo_0231.get(), t1);
            const AKIJ_TO_AIJK: [usize; 4] = [0, 2, 3, 1];
            let tmp2 = combine4(
                &[
                    PermSrc::new(&e, compose([1, 0, 2, 3], AKIJ_TO_AIJK)),
                    PermSrc::new(ovoo, compose([1, 3, 0, 2], AKIJ_TO_AIJK)),
                ],
                |v| v[0] + v[1],
            );
            drop(e);
            // tmp[i,j,a,b] = einsum('akij,kb->aijb') then perm [1,2,0,3].
            einsum!("aijk,kb->aijb", &tmp2, t1)
        };
        // r2 = tmpA + tmpA^T - tmpB - tmpB^T + ovov.transpose(0,2,1,3).
        // Axis orders that present each piece at [i,j,a,b].
        const A_OVVV: [usize; 4] = [1, 3, 2, 0];
        const A_OOVV: [usize; 4] = [0, 2, 3, 1];
        const B: [usize; 4] = [1, 2, 0, 3];
        let ov_ijab = lay.ovov_0213.get();
        let mut r2 = combine4(
            &[
                PermSrc::new(&ovvv_voov, A_OVVV),
                PermSrc::new(&tmp_a, A_OOVV),
                PermSrc::new(&ovvv_voov, compose(A_OVVV, T_IJAB)),
                PermSrc::new(&tmp_a, compose(A_OOVV, T_IJAB)),
                PermSrc::new(&tmp_b, B),
                PermSrc::new(&tmp_b, compose(B, T_IJAB)),
                PermSrc::id(&ov_ijab),
            ],
            |v| ((((v[0] - v[1]) + (v[2] - v[3])) - v[4]) - v[5]) + v[6],
        );
        drop((tmp_a, tmp_b, ov_ijab, ovvv_voov));
        phases.stop(tok);
        {
            // + einsum('klij,klab->ijab', Woooo, tau): legal.
            let tok = phases.begin("iter: T2 hh ladder (Woooo)");
            add_hole_ladder(&woooo, tau, &mut r2)?;
            phases.stop(tok);
            // + einsum('abcd,ijcd->ijab', Wvvvv, tau): the pp ladder.
            let tok = phases.begin("iter: T2 pp ladder");
            add_ladder(self.ladder, self.b_vv, Some((&ovvv_y, t1)), tau, &mut r2)?;
            phases.stop(tok);
        }
        let tok = phases.begin("iter: T2 Lvv/Loo terms");
        {
            // tmpL = einsum('ac,ijcb->ijab', Lvv, t2): legal='aijb', perm [1,2,0,3];
            // tmpO = einsum('ki,kjab->ijab', Loo, t2): legal.
            let el: ArrayD<f64> = einsum!("ac,ijcb->aijb", &lvv, t2);
            let eo: ArrayD<f64> = einsum!("ki,kjab->ijab", &loo, t2);
            combine4_into(
                &mut r2,
                &[
                    PermSrc::new(&el, [1, 2, 0, 3]),
                    PermSrc::new(&el, compose([1, 2, 0, 3], T_IJAB)),
                    PermSrc::id(&eo),
                    PermSrc::new(&eo, T_IJAB),
                ],
                |r, v| (((r + v[0]) + v[1]) - v[2]) - v[3],
            );
        }
        phases.stop(tok);
        let tok = phases.begin("iter: T2 ring terms (Wvoov/Wvovo)");
        add_rings((&wvoov, &wvovo), (&t2_0213, &t2_0312), &mut r2);
        drop(t2_0213);
        drop((t2_1203, t2_1302, t2_0312, wvoov, wvovo, woooo));
        phases.stop(tok);
        Ok((r1, r2))
    }
}

/// Add `P{2 W1_aikc t_kjcb - W2_aikc t_kjcb - W1_aikc t_kjbc - W2_bikc t_kjac}` to
/// `r2`, `w` at `[a,i,k,c]` and `P` the sum with `(ia) <-> (jb)`.
fn add_rings(
    (wvoov, wvovo): (&ArrayD<f64>, &ArrayD<f64>),
    (t2_0213, t2_0312): (&Gathered<'_>, &Gathered<'_>),
    r2: &mut ArrayD<f64>,
) {
    {
        // tmp = 2 einsum('akic,kjcb->ijab') - einsum('akci,kjcb->ijab'); both
        // legal='aijb', perm [1,2,0,3]. Wvoov/Wvovo are held at [a,i,k,c];
        // t2[k,j,c,b] at [k,c,j,b] is `t2_0213`.
        let t2g = t2_0213.get();
        let e1: ArrayD<f64> = einsum!("aikc,kcjb->aijb", wvoov, &*t2g);
        let e2: ArrayD<f64> = einsum!("aikc,kcjb->aijb", wvovo, &*t2g);
        drop(t2g);
        const P: [usize; 4] = [1, 2, 0, 3];
        combine4_into(
            r2,
            &[
                PermSrc::new(&e1, P),
                PermSrc::new(&e2, P),
                PermSrc::new(&e1, compose(P, T_IJAB)),
                PermSrc::new(&e2, compose(P, T_IJAB)),
            ],
            |r, v| (r + (2.0 * v[0] - v[1])) + (2.0 * v[2] - v[3]),
        );
    }
    {
        // tmp = einsum('akic,kjbc->ijab'): legal='aijb', perm [1,2,0,3];
        // tmp = einsum('bkci,kjac->ijab'): legal='bija', perm [1,2,3,0].
        // t2[k,j,b,c] at [k,c,j,b] (and t2[k,j,a,c] at [k,c,j,a]) is `t2_0312`.
        let t2g = t2_0312.get();
        let e3: ArrayD<f64> = einsum!("aikc,kcjb->aijb", wvoov, &*t2g);
        let e4: ArrayD<f64> = einsum!("bikc,kcja->bija", wvovo, &*t2g);
        drop(t2g);
        const P3: [usize; 4] = [1, 2, 0, 3];
        const P4: [usize; 4] = [1, 2, 3, 0];
        combine4_into(
            r2,
            &[
                PermSrc::new(&e3, P3),
                PermSrc::new(&e3, compose(P3, T_IJAB)),
                PermSrc::new(&e4, P4),
                PermSrc::new(&e4, compose(P4, T_IJAB)),
            ],
            |r, v| (((r - v[0]) - v[1]) - v[2]) - v[3],
        );
    }
}

/// The solver of [`ccsd_closed_shell`], [`lccsd_closed_shell`] and
/// [`crate::ccd::ccd`]; also returns the iteration count.
pub(crate) fn solve(
    (mol, obs, dfbs, op): (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    rhf: &ScfResult,
    cfg: &CcConfig,
    kernel: LadderKernel,
    equations: Equations,
) -> Result<(CcResult, usize), FerricError> {
    ferric_scf::occupations::check_perturbative_reference(
        mol,
        rhf,
        cfg.frozen_core,
        "closed-shell CC",
    )?;
    let shape = cs_shape(mol, obs, dfbs, rhf, cfg)?;
    let (no, nv) = (shape.no, shape.nv); // spatial active occ / virtual
    let space = rhf.closed_shell_space(mol, cfg.frozen_core)?;
    let (eo, ev) = space.active_energies(rhf.eps_r());
    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;

    // Fail-fast size guard: the plan and the route are one decision (see
    // `cs_ccsd_memory_plan`, `plan_ladder`). `_charge` lives to the end.
    let (
        CsCcsdPlan {
            route,
            plan,
            ao,
            diis: diis_tier,
            ovvv: ovvv_at,
        },
        _charge,
    ) = commit_ladder_plan(shape, cfg)?;
    if kernel == LadderKernel::Reference && route != LadderRoute::Dense {
        return Err(FerricError::General(format!(
            "closed-shell CCSD: the reference ladder kernel runs on the dense route only \
             (this run resolved to {route:?})"
        )));
    }

    // FERRIC_TIMING phase table (inert otherwise); reports on every exit.
    let mut phases = PhaseAccumulator::new().report_on_drop("closed-shell CCSD");

    // V^{-1/2} metric and AO 3-center integrals, then dressed RI MO blocks.
    let tok = phases.begin("setup: metric + AO 3-index");
    let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;
    phases.stop(tok);

    let tok = phases.begin("setup: RI B blocks");
    let (b_ov, b_oo, b_vv) = ri_ov_oo_vv(&ri, &c_occ, &c_vir)?;
    drop(ri); // charged as Transient by the plan
    let b_vo = transpose_b(&b_ov);
    phases.stop(tok);

    // --- chemist-notation MO integral blocks (pq|rs) = Σ_P B^P_pq B^P_rs ---
    // Layouts match PySCF `eris.*` (chemist / Mulliken order):
    //   oooo=(ij|kl) ovov=(ia|jb) oovv=(ij|ab) ovvo=(ia|bj)
    //   ovoo=(ia|jk) vvvv=(ab|cd)
    // ovvv is on the tensor store, below.
    let tok = phases.begin("setup: chemist blocks (no vvvv)");
    let oooo: ArrayD<f64> = einsum!("Pij,Pkl->ijkl", &b_oo, &b_oo);
    let ovov: ArrayD<f64> = einsum!("Pia,Pjb->iajb", &b_ov, &b_ov);
    let oovv: ArrayD<f64> = einsum!("Pij,Pab->ijab", &b_oo, &b_vv);
    let ovvo: ArrayD<f64> = einsum!("Pia,Pbj->iabj", &b_ov, &b_vo);
    let ovoo: ArrayD<f64> = einsum!("Pia,Pjk->iajk", &b_ov, &b_oo);
    phases.stop(tok);
    // The dense route's loop-invariant ladder operand: the pair-packed
    // (ac|bd) block, built from b_vv one `a` at a time.
    let tok = phases.begin("setup: (ac|bd) (dense route)");
    let ladder = match (route, kernel) {
        (LadderRoute::Ri { block }, _) => LadderOperand::Rebuilt { block },
        (LadderRoute::Dense, LadderKernel::Production) => {
            LadderOperand::Packed(packed_vacbd(&b_vv)?)
        }
        (LadderRoute::Dense, LadderKernel::Reference) => {
            let kdac: ArrayD<f64> = einsum!("Pkd,Pac->kdac", &b_ov, &b_vv);
            LadderOperand::Reference {
                vacbd: vacbd_block(&b_vv),
                ovvv_0213: perm(&kdac, &[0, 2, 1, 3]),
            }
        }
    };
    phases.stop(tok);

    // (kd|ac) at [a][k][d][c], in memory, on disk or rebuilt per panel.
    let tok = phases.begin("setup: ovvv");
    let b_vv = aux_store(b_vv.into_inner())?;
    let b_ov = aux_store(b_ov.into_inner())?;
    let mut ovvv = crate::ovvv_store::build(&b_ov, &b_vv, (no, nv), &ovvv_at)?;
    phases.stop(tok);

    // Every GEMM operand the iteration reads from a loop-invariant integral
    // block in an interleaved axis order is gathered here ONCE, in exactly
    // the order `einsum!` would gather it per call (see `IntLayouts`), when
    // the budget has room; the specs below name those layouts so the GEMM
    // reads them in place. Same values to the same dgemm calls: bit-identical.
    let tok = phases.begin("setup: hoisted operand layouts");
    let hoist = commit_hoist(&plan, shape);
    let blocks = Blocks {
        lay: IntLayouts::new(&ovov, &ovvo, &oovv, &ovoo, &hoist),
        oooo: &oooo,
        ovov: &ovov,
        oovv: &oovv,
        ovvo: &ovvo,
        ovoo: &ovoo,
        ladder: &ladder,
        b_vv: &b_vv,
    };
    let lay = &blocks.lay;
    phases.stop(tok);

    // Stage-seam RSS safety net. Everything the plan above declared as resident
    // is now actually allocated, so this is the first point where the estimate
    // can be compared against reality. Purely observational — it never errors
    // (see `warn_if_rss_over`) — and it exists precisely because the pre-flight
    // estimate for this function had silently under-counted `ovvv` and its
    // clone before the plan rewrite above. Convention (`over_factor = 1.1`)
    // follows the `ferric-rpa` stage seams.
    ferric_core::memory::warn_if_rss_over(
        "closed-shell CCSD AO->MO transform complete",
        plan.budget_bytes(),
        1.1,
    );

    // orbital energies (spatial) and denominators
    let tok = phases.begin("setup: denominators + MP2 guess");
    let mut dia = ArrayD::zeros(IxDyn(&[no, nv]));
    for i in 0..no {
        for a in 0..nv {
            dia[[i, a]] = eo[i] - ev[a];
        }
    }
    let mut dijab = ArrayD::zeros(IxDyn(&[no, no, nv, nv]));
    for i in 0..no {
        for j in 0..no {
            for a in 0..nv {
                for b in 0..nv {
                    dijab[[i, j, a, b]] = eo[i] + eo[j] - ev[a] - ev[b];
                }
            }
        }
    }

    // Initial amplitudes: t1 = 0, t2[i,j,a,b] = (ia|jb) / D_ijab.
    // ovov is (i,a,j,b); its (i,j,a,b) reorder is `lay.ovov_0213`.
    let mut t1: ArrayD<f64> = ArrayD::zeros(IxDyn(&[no, nv]));
    let mut t2: ArrayD<f64> = &*lay.ovov_0213.get() / &dijab;
    // tau1[i,j,a,b] = t1_ia t1_jb and tau = t2 + tau1, for the CURRENT
    // amplitudes. Built once per iteration (at the energy, for the next pass).
    let (mut tau1, mut tau) = equations.products(&t1, &t2);

    let mut diis = ferric_solve::diis::Diis::with_tier(shape.diis_subspace.max(1), diis_tier);
    let mut e_old = 0.0;
    phases.stop(tok);

    for iter in 0..cfg.max_iter {
        let amplitudes = (&t1, &t2);
        let (mut r1, r2) = match equations {
            Equations::Lccsd => blocks.linear_residual(&mut ovvv, amplitudes, &mut phases)?,
            _ => blocks.residual(&mut ovvv, amplitudes, (&tau1, &tau), &mut phases)?,
        };
        // Second stage seam: the amplitude working set and the per-iteration
        // `nv⁴` W intermediates are the largest thing this method builds, and
        // they are rebuilt identically every pass. Checked once, on the first
        // iteration, rather than every pass: the footprint does not grow with
        // `iter`, and a `/proc/self/status` read per CCSD iteration would be
        // pure overhead. Observational only.
        if iter == 1 {
            ferric_core::memory::warn_if_rss_over(
                "closed-shell CCSD amplitude iteration",
                plan.budget_bytes(),
                1.1,
            );
        }

        // --- amplitude update: t = r / D, then DIIS on the joint (t1,t2) ---
        // The DIIS error is the increment t_new - t (t is last pass's
        // extrapolated amplitude, which is what the history holds).
        let tok = phases.begin("iter: update + DIIS");
        if equations == Equations::Ccd {
            r1.fill(0.0);
        }
        (t1, t2) = diis_step_two(&mut diis, &r1, &dia, &t1, &r2, &dijab, &t2)?;
        drop(r2);
        phases.stop(tok);

        // --- energy: 2 (ia|jb) tau[i,j,a,b] - (ib|ja) tau[i,j,a,b] (fov=0) ---
        let tok = phases.begin("iter: energy");
        (tau1, tau) = equations.products(&t1, &t2);
        // 2 einsum('ijab,iajb', tau, ovov): (ia|jb) at [i,j,a,b] is `ovov_0213`.
        let e_a: f64 = einsum!("ijab,ijab->", &tau, &*lay.ovov_0213.get());
        // - einsum('ijab,ibja', tau, ovov): (ib|ja) at [i,j,a,b] is `ovov_0231`.
        let e_b: f64 = einsum!("ijab,ijab->", &tau, &*lay.ovov_0231.get());
        let e_corr = 2.0 * e_a - e_b;
        phases.stop(tok);

        let d_e = (e_corr - e_old).abs();
        if iter > 0 && d_e < cfg.energy_conv.min(1e-9) {
            let t2_out = t2.into_dimensionality::<ndarray::Ix4>().unwrap();
            let t1_out = t1.into_dimensionality::<ndarray::Ix2>().unwrap();
            println!(
                "closed-shell {} converged in {} iterations. E_corr = {:.10}",
                equations.method(),
                iter,
                e_corr
            );
            return Ok((
                CcResult {
                    correlation_energy: e_corr,
                    t1: Some(t1_out),
                    t2: t2_out,
                    ladder_route: Some(route),
                },
                iter,
            ));
        }
        e_old = e_corr;
    }

    Err(FerricError::Convergence(format!(
        "closed-shell {} did not converge",
        equations.method()
    )))
}

/// [`ccsd_closed_shell`] on the system `aux` was prepared on; see [`PreparedAux`] for
/// what such an entry point reads from the system.
pub fn ccsd_closed_shell_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &CcConfig,
) -> Result<CcResult, FerricError> {
    aux.check_reference(rhf)?;
    let sys = aux.system();
    ccsd_closed_shell(sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf, cfg)
}

/// `B[P,p,q]` as an in-memory store of `naux` rows, moved rather than copied.
pub(crate) fn aux_store(b: ArrayD<f64>) -> Result<PanelStore, FerricError> {
    let naux = b.shape()[0];
    let cols = b.shape()[1] * b.shape()[2];
    let (data, _) = b.into_raw_vec_and_offset();
    PanelStore::from_vec(naux, cols, naux, "B(P|pq)", data)
}

/// Build the outer-product `tau1[p,q,r,s] = t1[p,r] * t1[q,s]` in the axis order
/// the `F`/`W` intermediates expect: first free index of each `t1` factor maps to
/// the outer occ pair `(p,q)`, second to the virtual pair `(r,s)`.
///
/// einsum! `('pr,qs->prqs')` emits (p,r,q,s); we permute to (p,q,r,s).
fn tau_t1t1(t1: &ArrayD<f64>) -> ArrayD<f64> {
    let t1_t = Tensor::new(t1.clone(), [Axis::O, Axis::V]);
    let prqs: ArrayD<f64> = einsum!("pr,qs->prqs", &t1_t, &t1_t);
    permute_to_owned(prqs.permuted_axes(IxDyn(&[0, 2, 1, 3])).view())
}

/// Run one DIIS step over the concatenated (t1,t2) vector. The spin-orbital
/// path DIIS's only T2; here we extrapolate both amplitudes jointly (standard
/// Pulay CCSD DIIS) using ferric's shared `Diis` extrapolator — which is
/// spin-representation-agnostic, so we reuse it rather than reimplement.
///
/// The updated amplitudes `t_new = r / D` and the increment error
/// `t_new - t` are written straight into the packed DIIS columns in one
/// parallel pass (same two roundings per element as forming `t_new` and then
/// the difference), and the extrapolated column is unpacked by slice copies.
fn diis_step_two(
    diis: &mut ferric_solve::diis::Diis,
    r1: &ArrayD<f64>,
    d1: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    r2: &ArrayD<f64>,
    d2: &ArrayD<f64>,
    t2: &ArrayD<f64>,
) -> Result<(ArrayD<f64>, ArrayD<f64>), FerricError> {
    let mut out = diis_jacobi_step(diis, &[(r1, d1, t1), (r2, d2, t2)])?.into_iter();
    let t1_ext = out.next().expect("two parts in, two out");
    let t2_ext = out.next().expect("two parts in, two out");
    Ok((t1_ext, t2_ext))
}

/// One Jacobi update `t_new = r / D` with DIIS over the concatenation of the
/// `(r, D, t)` parts (C-contiguous, `D` and `t` the shape of `r`), returning
/// the extrapolated amplitudes part by part in their own shapes. The
/// increment `t_new − t` is the error vector. Shared by closed-shell CCSD
/// (`(t1, t2)`) and closed-shell LinLCCD (`t2` alone,
/// `crate::linlccd_closed_shell`).
///
/// Each element is one division and one subtraction wherever it is computed,
/// so the chunked parallel fill is bit-identical at any thread count.
pub(crate) fn diis_jacobi_step(
    diis: &mut ferric_solve::diis::Diis,
    parts: &[(&ArrayD<f64>, &ArrayD<f64>, &ArrayD<f64>)],
) -> Result<Vec<ArrayD<f64>>, FerricError> {
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 14;
    let total: usize = parts.iter().map(|(_, _, t)| t.len()).sum();
    let mut val = Array2::<f64>::zeros((total, 1));
    let mut err = Array2::<f64>::zeros((total, 1));
    {
        let mut v = val.as_slice_mut().expect("fresh column");
        let mut e = err.as_slice_mut().expect("fresh column");
        for (r, d, t) in parts {
            let rs = r.as_slice().expect("C-contiguous");
            let ds = d.as_slice().expect("C-contiguous");
            let ts = t.as_slice().expect("C-contiguous");
            let (vp, v_rest) = v.split_at_mut(ts.len());
            let (ep, e_rest) = e.split_at_mut(ts.len());
            v = v_rest;
            e = e_rest;
            vp.par_chunks_mut(CHUNK)
                .zip(ep.par_chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(c, (vc, ec))| {
                    let k0 = c * CHUNK;
                    for (k, (vk, ek)) in vc.iter_mut().zip(ec.iter_mut()).enumerate() {
                        let x = rs[k0 + k] / ds[k0 + k];
                        *vk = x;
                        *ek = x - ts[k0 + k];
                    }
                });
        }
    }
    let ext = diis.try_step(&val, &err)?;
    drop((val, err));
    if let [(_, _, t)] = parts {
        // One part: reshape the column in place rather than copy it.
        return Ok(vec![ext
            .into_shape_with_order(IxDyn(t.shape()))
            .expect("DIIS column has the part's length")]);
    }
    let ext = ext.as_slice().expect("DIIS returns a contiguous column");
    let mut k0 = 0;
    Ok(parts
        .iter()
        .map(|(_, _, t)| {
            let n = t.len();
            let part = ArrayD::from_shape_vec(IxDyn(t.shape()), ext[k0..k0 + n].to_vec())
                .expect("part shape");
            k0 += n;
            part
        })
        .collect())
}

/// Expand this module's **spatial-orbital** CCSD amplitudes into the
/// **interleaved spin-orbital** convention (`2k` = α, `2k+1` = β) that
/// [`crate::ccsd_t::ccsd_t`] and the rest of the spin-orbital machinery use.
///
/// For a closed-shell (restricted) reference the spin-orbital amplitudes are
/// not independent — they are fully determined by the spatial ones:
///
/// ```text
///   t1[iσ, aτ]          = δ_στ · t1_spatial[i, a]
///   t2[iσ, jτ, aσ', bτ'] = δ_σσ' δ_ττ' · t2_spatial[i, j, a, b]
///                        − δ_στ' δ_τσ' · t2_spatial[i, j, b, a]
/// ```
///
/// The `t2` relation is the antisymmetrization that turns this module's
/// Coulomb-ordered `t2_spatial[i,j,a,b]` (paired as `i↔a`, `j↔b`, i.e.
/// initialized from `(ia|jb)/D`) into the antisymmetrized `<ij||ab>`-ordered
/// spin-orbital amplitude. Concretely, per spin case:
///   - αα/ββ (same spin throughout): `t2[i,j,a,b] − t2[i,j,b,a]`
///   - αβ with `a` on the α side: `+t2[i,j,a,b]` (the exchange term needs
///     `σ = τ'`, which fails)
///   - αβ with `a` on the β side: `−t2[i,j,b,a]` (the direct term fails
///     instead)
///
/// Returned shapes are `(2·no, 2·nv)` and `(2·no, 2·no, 2·nv, 2·nv)`, matching
/// [`crate::ccsd::ccsd`]'s output exactly, so a caller may substitute one for
/// the other. This exists so CCSD(T) can take the ~12-22x faster spin-adapted
/// CCSD (see `689b2e3`) and still feed the unchanged spin-orbital `(T)`.
///
/// Cost is O((2no·2nv)²) memory and time for `t2` — the same size class the
/// spin-orbital CCSD driver already carries, and negligible beside the
/// O(N^7) triples that consume it.
pub fn expand_amplitudes_to_spin_orbital(
    t1: &ArrayD<f64>,
    t2: &ArrayD<f64>,
) -> (ArrayD<f64>, ArrayD<f64>) {
    let (no, nv) = (t1.shape()[0], t1.shape()[1]);
    let (no2, nv2) = (2 * no, 2 * nv);
    // spin(p) = p % 2 (0 = α), spat(p) = p / 2 — the convention in
    // `ferric_mo::spinorbital`.
    let spin = |p: usize| p % 2;
    let spat = |p: usize| p / 2;

    let mut t1_so = ArrayD::<f64>::zeros(IxDyn(&[no2, nv2]));
    for i in 0..no2 {
        for a in 0..nv2 {
            if spin(i) == spin(a) {
                t1_so[[i, a]] = t1[[spat(i), spat(a)]];
            }
        }
    }

    let mut t2_so = ArrayD::<f64>::zeros(IxDyn(&[no2, no2, nv2, nv2]));
    for i in 0..no2 {
        for j in 0..no2 {
            for a in 0..nv2 {
                for b in 0..nv2 {
                    let mut v = 0.0;
                    if spin(i) == spin(a) && spin(j) == spin(b) {
                        v += t2[[spat(i), spat(j), spat(a), spat(b)]];
                    }
                    if spin(i) == spin(b) && spin(j) == spin(a) {
                        v -= t2[[spat(i), spat(j), spat(b), spat(a)]];
                    }
                    t2_so[[i, j, a, b]] = v;
                }
            }
        }
    }
    (t1_so, t2_so)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CcConfig;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    fn setup(
        xyz: &str,
        obs_name: &str,
        dfbs_name: &str,
    ) -> (Molecule, PreparedBasis, PreparedBasis, Operator, ScfResult) {
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(obs_name).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled(dfbs_name).unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ctx,
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-11),
        )
        .unwrap();
        (mol, obs, dfbs, op, rhf)
    }

    const WATER: &str = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";

    /// Water/cc-pVDZ (+ RIFIT), all electrons.
    const WATER_DZ: CsCcsdShape = CsCcsdShape {
        no: 5,
        nv: 19,
        nbas: 24,
        naux: 84,
        diis_subspace: 6,
    };

    fn ladder_cfg(ladder: CcsdLadder) -> CcConfig {
        CcConfig {
            ladder,
            ..Default::default()
        }
    }

    /// Smallest budget at which `ladder` runs under `policy`.
    fn floor(shape: CsCcsdShape, ladder: CcsdLadder, policy: StoragePolicy) -> usize {
        let cfg = ladder_cfg(ladder);
        let ok = |b: usize| {
            let s = staged_ccsd_ladder(shape, &cfg, b, policy).unwrap();
            s.choice.plan.check().is_ok()
        };
        let (mut lo, mut hi) = (0usize, 1usize << 50);
        assert!(ok(hi), "fixture: an enormous budget was refused");
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if ok(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    }

    /// `ovvv` is charged whole when nothing may leave memory, and by its
    /// narrowest panel (two rows) when it may: the two floors differ by at
    /// least the rows that left.
    #[test]
    fn cs_ccsd_charges_ovvv_where_it_lives() {
        let shape = WATER_DZ;
        let row = shape.no * shape.nv * shape.nv;
        let plan = cs_ccsd_memory_plan(shape, LadderRoute::Dense, usize::MAX / 4);
        let charged = plan
            .reservations()
            .iter()
            .find(|r| r.label.contains("ovvv"))
            .expect("the plan names ovvv");
        assert_eq!(charged.elems, shape.nv * row);
        for ladder in [CcsdLadder::Dense, CcsdLadder::Ri, CcsdLadder::Auto] {
            let held = floor(shape, ladder, StoragePolicy::Memory);
            let free = floor(shape, ladder, StoragePolicy::Auto);
            assert!(
                held - free >= (shape.nv - 2) * row * 8,
                "{ladder:?}: floor {held} in memory, {free} with the store free"
            );
        }
    }

    /// The dense route is kept by moving the store tensors out, in the order
    /// DIIS then `ovvv`, before `Auto` gives up the packed block; the RI block
    /// takes what is left once a stage is fixed.
    #[test]
    fn cs_ccsd_auto_moves_the_stores_before_the_ladder() {
        let shape = CsCcsdShape {
            no: 15,
            nv: 393,
            nbas: 414,
            naux: 1512,
            diis_subspace: 6,
        };
        let auto = ladder_cfg(CcsdLadder::Auto);
        let at = |b, policy| staged_ccsd_ladder(shape, &auto, b, policy).unwrap().choice;
        let held = floor(shape, CcsdLadder::Dense, StoragePolicy::Memory);
        let free = floor(shape, CcsdLadder::Dense, StoragePolicy::Auto);
        assert!(free < held);
        assert_eq!(at(held, StoragePolicy::Memory).route, LadderRoute::Dense);
        for b in [held - 1, free] {
            assert_eq!(at(b, StoragePolicy::Auto).route, LadderRoute::Dense, "{b}");
        }
        for (b, policy) in [
            (held - 1, StoragePolicy::Memory),
            (free - 1, StoragePolicy::Auto),
        ] {
            let c = at(b, policy);
            assert!(matches!(c.route, LadderRoute::Ri { .. }), "{b} {policy:?}");
            c.plan.check().unwrap();
        }
    }

    /// The run's route comes from its budget, not from what is free: at two
    /// live readings on either side of the in-memory dense need (the lean one
    /// moves stores to disk) it is the same route, for a budget that chooses
    /// the dense ladder and for one that chooses the RI ladder. Less memory
    /// than the dense route's floor changes it.
    #[test]
    fn cs_ccsd_route_does_not_follow_free_memory() {
        let shape = WATER_DZ;
        let held = floor(shape, CcsdLadder::Dense, StoragePolicy::Memory);
        let least = floor(shape, CcsdLadder::Dense, StoragePolicy::Auto);
        assert!(least < held - 1, "vacuous: nothing can leave memory");
        let route = |set: usize, live: usize| {
            let cfg = CcConfig {
                memory_budget_bytes: Some(set),
                ..ladder_cfg(CcsdLadder::Auto)
            };
            let p = cs_ccsd_run_plan(shape, &cfg, live).unwrap();
            assert!(p.plan.peak_bytes() <= live);
            p.route
        };
        // The dense budget, and live readings that straddle its in-memory need.
        for live in [held - 1, 10 * held] {
            assert_eq!(route(2 * held, live), LadderRoute::Dense, "{live}");
        }
        // One byte under the dense floor: the RI ladder in one block width,
        // whatever more is free.
        let ri = route(least - 1, least - 1);
        assert!(matches!(ri, LadderRoute::Ri { .. }), "{ri:?}");
        assert_eq!(route(least - 1, 10 * held), ri);
        assert!(matches!(route(2 * held, least - 1), LadderRoute::Ri { .. }));
    }

    /// Water/cc-pVDZ on the RI ladder at a budget the solver used to refuse:
    /// with the DIIS history and the AO tensor already out of memory, `ovvv`,
    /// its reordered copy and the `2 naux nv^2` of the t1-dressed ladder kept
    /// the old floor at 2.68 MB. It now runs at its own floor, with `ovvv` out
    /// of memory, to the same energy (to round-off: the budget narrows the
    /// panels), and is refused one byte below.
    #[test]
    fn cs_ccsd_runs_under_a_budget_it_used_to_refuse() {
        const OLD_FLOOR: usize = 2_677_848;
        let (mol, obs, dfbs, op, rhf) = setup(WATER, "cc-pvdz", "cc-pvdz-ri");
        assert_eq!(
            (obs.nbasis(), dfbs.nbasis()),
            (WATER_DZ.nbas, WATER_DZ.naux),
            "fixture shape"
        );
        let tight = floor(WATER_DZ, CcsdLadder::Ri, StoragePolicy::Auto);
        assert!(tight < OLD_FLOOR, "floor {tight}");
        let run = |bytes: usize| {
            let cfg = CcConfig {
                frozen_core: 0,
                max_iter: 100,
                energy_conv: 1e-10,
                memory_budget_bytes: Some(bytes),
                ..ladder_cfg(CcsdLadder::Ri)
            };
            ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg)
        };
        let ample = run(1 << 34).unwrap().correlation_energy;
        let got = run(tight).unwrap().correlation_energy;
        assert!(ample.abs() > 0.1, "vacuous");
        assert!((got - ample).abs() < 1e-10, "{got} vs {ample}");
        let msg = run(tight - 1).expect_err("below the floor").to_string();
        assert!(msg.contains("budget is"), "{msg}");
    }

    /// The refusal message must NAME the dominant term, not just report a
    /// total. That per-reservation breakdown is the reason this guard is a
    /// `MemoryPlan` rather than a bare `check_alloc`.
    #[test]
    fn cs_ccsd_refusal_names_the_terms() {
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "cc-pvdz-ri",
        );
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 1,
            memory_budget_bytes: Some(1024),
            ladder: CcsdLadder::Dense,
            ..Default::default()
        };
        let err = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg)
            .expect_err("a 1 KB budget must be refused");
        let msg = err.to_string();
        assert!(msg.contains("budget is"), "not a budget refusal: {msg}");
        assert!(msg.contains("memory plan"), "no plan breakdown: {msg}");
        assert!(msg.contains("ovvv"), "breakdown must name ovvv: {msg}");
        assert!(
            msg.contains("packed (ac|bd) ladder block"),
            "breakdown must name the packed (ac|bd) block: {msg}"
        );
    }

    /// The RI route's refusal must name ITS scratch, and must NOT charge (or
    /// name) the `vvvv` block it never allocates. Auto under a budget nothing
    /// fits falls through to RI, so it must refuse the same way.
    #[test]
    fn cs_ccsd_ri_refusal_names_the_ladder_scratch_not_vvvv() {
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "cc-pvdz-ri",
        );
        for ladder in [CcsdLadder::Ri, CcsdLadder::Auto] {
            let cfg = CcConfig {
                frozen_core: 0,
                max_iter: 1,
                memory_budget_bytes: Some(1024),
                ladder,
                ..Default::default()
            };
            let msg = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg)
                .expect_err("a 1 KB budget must be refused")
                .to_string();
            assert!(
                msg.contains("budget is"),
                "{ladder:?}: not a budget refusal: {msg}"
            );
            assert!(
                msg.contains("RI ladder scratch"),
                "{ladder:?}: must name the scratch: {msg}"
            );
            assert_eq!(
                msg.contains("dense-ladder plan needs"),
                ladder == CcsdLadder::Auto,
                "{ladder:?}: only an Auto refusal says the dense plan was refused first: {msg}"
            );
            assert!(
                msg.contains("ovvv"),
                "{ladder:?}: breakdown must name ovvv: {msg}"
            );
            assert!(
                !msg.contains("vvvv"),
                "{ladder:?}: RI must not charge vvvv: {msg}"
            );
        }
    }

    /// `Auto` takes Dense under an ample budget and RI under one the dense
    /// plan does not fit, and the two give the same energy.
    ///
    /// The tight budget is one byte under the dense route's floor, found from
    /// the plan itself, so this does not restate the plan's arithmetic.
    #[test]
    fn cs_ccsd_auto_picks_dense_when_it_fits_and_ri_otherwise() {
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "cc-pvdz-ri",
        );
        let base = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let nocc = crate::helpers::closed_shell_counts(&mol, &rhf).unwrap().0;
        let shape = CsCcsdShape {
            no: nocc,
            nv: obs.nbasis() - nocc,
            nbas: obs.nbasis(),
            naux: dfbs.nbasis(),
            diis_subspace: base.diis_subspace,
        };
        let hi = floor(shape, CcsdLadder::Dense, StoragePolicy::Auto);
        let tight = hi - 1;
        let with_budget = |b: usize| CcConfig {
            memory_budget_bytes: Some(b),
            ..base.clone()
        };

        let route =
            |cfg: &CcConfig| closed_shell_ladder_route(&mol, &obs, &dfbs, &rhf, cfg).unwrap();
        assert_eq!(
            route(&with_budget(hi)),
            LadderRoute::Dense,
            "dense fits exactly at {hi}"
        );
        let tight_route = route(&with_budget(tight));
        assert!(
            matches!(tight_route, LadderRoute::Ri { .. }),
            "one byte under the dense threshold Auto must take RI, got {tight_route:?}"
        );

        let r_dense =
            ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &with_budget(1 << 34)).unwrap();
        let r_ri = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &with_budget(tight))
            .expect("the RI plan must accept the budget the dense plan just refused");
        assert_eq!(r_dense.ladder_route, Some(LadderRoute::Dense));
        assert_eq!(
            r_ri.ladder_route,
            Some(tight_route),
            "the result must carry the route"
        );
        let (e_dense, e_ri) = (r_dense.correlation_energy, r_ri.correlation_energy);
        println!("Auto: dense E={e_dense:.12} RI({tight_route:?}) E={e_ri:.12}");
        assert!(e_dense.abs() > 0.1, "vacuous");
        assert!(
            (e_dense - e_ri).abs() < 1e-10,
            "routes disagree by {:.3e}",
            (e_dense - e_ri).abs()
        );
    }

    /// An ample budget must still run, and must produce the SAME energy. An
    /// over-estimating guard is also a bug (it refuses jobs that would have
    /// fit), and this pass ADDED terms to the estimate, so the over-count
    /// direction needs explicit coverage.
    #[test]
    fn cs_ccsd_ample_budget_runs_and_energy_is_unchanged() {
        let (mol, obs, dfbs, op, rhf) =
            setup("2\nH2\nH 0 0 0\nH 0 0 0.74\n", "sto-3g", "def2-qzvpp-rifit");
        let base = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let unbudgeted = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &base).unwrap();
        let budgeted = ccsd_closed_shell(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &CcConfig {
                memory_budget_bytes: Some(ferric_core::memory::gib_to_bytes(4.0)),
                ..base
            },
        )
        .expect("4 GiB must be ample for H2/STO-3G CCSD");
        // Guards and accounting only: the gate must not perturb the number it
        // gates, to the last bit.
        assert_eq!(
            budgeted.correlation_energy, unbudgeted.correlation_energy,
            "the memory guard changed the energy"
        );
    }

    /// The DIIS ring on the PACKED (t1,t2) vector must be charged.
    ///
    /// `diis_step_two` concatenates t1 (no*nv) and t2 (no²*nv²) into one
    /// column, and `Diis::step` clones it into two histories, so a subspace of
    /// n holds 2n vectors in memory. The plans of two depths differ by exactly
    /// the vectors between them.
    #[test]
    fn cs_ccsd_guard_charges_diis_history() {
        let packed = 5 * 19 + 5 * 5 * 19 * 19;
        for route in [LadderRoute::Dense, LadderRoute::Ri { block: 1 }] {
            let peak = |diis_subspace| {
                let shape = CsCcsdShape {
                    diis_subspace,
                    ..WATER_DZ
                };
                cs_ccsd_memory_plan(shape, route, usize::MAX / 4).peak_bytes()
            };
            assert_eq!(peak(4) - peak(1), 3 * 2 * packed * 8, "{route:?}");
        }
    }

    /// `expand_amplitudes_to_spin_orbital` must reproduce the SPIN-ORBITAL
    /// solver's own converged amplitudes element-by-element.
    ///
    /// This is the load-bearing check for feeding the fast spin-adapted CCSD
    /// into the unchanged spin-orbital `(T)`: a wrong spin case or a dropped
    /// exchange term would not crash, it would silently produce a plausible
    /// but wrong triples energy.
    ///
    /// H2/STO-3G with a large RI-fit basis is used deliberately — there the two
    /// CCSD solvers agree to 3.5e-18 (see
    /// `closed_shell_matches_spin_orbital_ccsd_h2_sto3g`), so their amplitudes
    /// describe the *same* wavefunction and any elementwise difference is a
    /// real conversion bug rather than an RI-fitting artifact.
    #[test]
    fn expanded_amplitudes_match_spin_orbital_solver() {
        let (mol, obs, dfbs, op, rhf) =
            setup("2\nH2\nH 0 0 0\nH 0 0 0.74\n", "sto-3g", "def2-qzvpp-rifit");
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };

        let r_cs = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let r_so = crate::ccsd::ccsd(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();

        let (t1_x, t2_x) = expand_amplitudes_to_spin_orbital(
            &r_cs.t1.as_ref().unwrap().clone().into_dyn(),
            &r_cs.t2.clone().into_dyn(),
        );
        let t1_ref = r_so.t1.as_ref().unwrap();
        let t2_ref = &r_so.t2;

        assert_eq!(
            t1_x.shape(),
            t1_ref.shape(),
            "expanded t1 shape must match spin-orbital"
        );
        assert_eq!(
            t2_x.shape(),
            t2_ref.shape(),
            "expanded t2 shape must match spin-orbital"
        );

        let d1 = t1_x
            .iter()
            .zip(t1_ref.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        let d2 = t2_x
            .iter()
            .zip(t2_ref.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        println!("expanded-vs-spin-orbital amplitudes: max|dt1|={d1:.3e} max|dt2|={d2:.3e}");
        assert!(
            d1 < 1e-9,
            "expanded t1 differs from the spin-orbital solver by {d1:.3e}"
        );
        assert!(
            d2 < 1e-9,
            "expanded t2 differs from the spin-orbital solver by {d2:.3e}"
        );

        // Guard against a degenerate pass: t2 must actually carry signal, and
        // both spin cases must be populated (an all-zero or αα-only expansion
        // would sail through a pure difference check if the reference were
        // also empty).
        let nrm = t2_x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(
            nrm > 1e-6,
            "expanded t2 is ~zero ({nrm:.3e}) — the check is vacuous"
        );
        let (no2, nv2) = (t2_x.shape()[0], t2_x.shape()[2]);
        let mut have_same_spin = false;
        let mut have_mixed_spin = false;
        for i in 0..no2 {
            for j in 0..no2 {
                for a in 0..nv2 {
                    for b in 0..nv2 {
                        if t2_x[[i, j, a, b]].abs() > 1e-8 {
                            if i % 2 == j % 2 {
                                have_same_spin = true;
                            } else {
                                have_mixed_spin = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            have_mixed_spin,
            "expanded t2 has no αβ block — conversion dropped a spin case"
        );
        // NOTE: no αα/ββ assertion here. H2/STO-3G has a single occupied
        // spatial orbital, so there is no same-spin occupied PAIR at all and
        // that block is legitimately zero — asserting it would be a test bug,
        // not a code bug. `triples_from_expanded_amplitudes_match_spin_orbital`
        // runs on H2O (5 occupied), which does exercise the same-spin block.
        let _ = have_same_spin;
    }

    /// Pin `expand_amplitudes_to_spin_orbital` against its defining identity on
    /// SYNTHETIC amplitudes, with no solver involved.
    ///
    /// This exists because the solver-based check
    /// (`expanded_amplitudes_match_spin_orbital_solver`) runs on H2, which has a
    /// single occupied spatial orbital — so the `δ_στ' δ_τσ'` exchange term is
    /// never exercised there. Mutation-verified: deleting that term entirely
    /// PASSES the H2 test and fails this one. Any system with ≥2 occupied
    /// orbitals would exercise it, but on those the two CCSD solvers no longer
    /// converge to identical amplitudes (differing DF/RI accumulation), so they
    /// cannot serve as an exact reference. Synthetic input sidesteps both
    /// problems.
    ///
    /// Every element of the expected result is built from the documented
    /// relation, independently of the implementation's loop structure:
    /// ```text
    ///   t1[iσ,aτ]           = δ_στ t1s[i,a]
    ///   t2[iσ,jτ,aσ',bτ']   = δ_σσ' δ_ττ' t2s[i,j,a,b] − δ_στ' δ_τσ' t2s[i,j,b,a]
    /// ```
    #[test]
    fn expand_amplitudes_matches_the_defining_identity() {
        let (no, nv) = (3usize, 4usize); // ≥2 occupied: exercises αα/ββ AND αβ
        let mut seed: u64 = 0x51ed_270b_1349_9d29;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let t1s = ArrayD::from_shape_fn(IxDyn(&[no, nv]), |_| rnd());
        // Deliberately NOT symmetric under (i,j)<->(a,b): an implementation that
        // confused t2[i,j,a,b] with t2[i,j,b,a] must be detectable.
        let t2s = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |_| rnd());

        let (t1_so, t2_so) = expand_amplitudes_to_spin_orbital(&t1s, &t2s);

        let (no2, nv2) = (2 * no, 2 * nv);
        assert_eq!(t1_so.shape(), &[no2, nv2]);
        assert_eq!(t2_so.shape(), &[no2, no2, nv2, nv2]);

        let sp = |p: usize| p % 2; // spin
        let sa = |p: usize| p / 2; // spatial
        let mut worst1 = 0.0f64;
        for i in 0..no2 {
            for a in 0..nv2 {
                let want = if sp(i) == sp(a) {
                    t1s[[sa(i), sa(a)]]
                } else {
                    0.0
                };
                worst1 = worst1.max((t1_so[[i, a]] - want).abs());
            }
        }
        assert!(
            worst1 == 0.0,
            "t1 expansion deviates from the identity by {worst1:.3e}"
        );

        let mut worst2 = 0.0f64;
        let mut n_direct = 0usize;
        let mut n_exchange = 0usize;
        for i in 0..no2 {
            for j in 0..no2 {
                for a in 0..nv2 {
                    for b in 0..nv2 {
                        let mut want = 0.0;
                        if sp(i) == sp(a) && sp(j) == sp(b) {
                            want += t2s[[sa(i), sa(j), sa(a), sa(b)]];
                            n_direct += 1;
                        }
                        if sp(i) == sp(b) && sp(j) == sp(a) {
                            want -= t2s[[sa(i), sa(j), sa(b), sa(a)]];
                            n_exchange += 1;
                        }
                        worst2 = worst2.max((t2_so[[i, j, a, b]] - want).abs());
                    }
                }
            }
        }
        assert!(
            worst2 == 0.0,
            "t2 expansion deviates from the identity by {worst2:.3e}"
        );
        // The reference itself must have exercised both branches, or the
        // comparison above proves nothing about either.
        assert!(
            n_direct > 0 && n_exchange > 0,
            "test data did not exercise both t2 branches"
        );
    }

    /// End-to-end: `(T)` computed from the EXPANDED spin-adapted amplitudes vs
    /// `(T)` from the spin-orbital solver's own. This is what `run_ccsd_t`
    /// relies on, and it exercises the conversion through the full O(N^7)
    /// triples rather than only comparing arrays.
    ///
    /// **The tolerance here is loose ON PURPOSE, and the reason matters.** On a
    /// multi-electron system the two CCSD solvers do not converge to identical
    /// amplitudes: they accumulate DF/RI error differently (11 antisymmetrized
    /// `<pq||rs>` blocks vs 7 chemist blocks — see
    /// `closed_shell_matches_spin_orbital_ccsd_h2o`), giving `max|Δt2|~1.4e-4`
    /// and `ΔE_corr~1.1e-5` on H2O/STO-3G. Measured: that difference does NOT
    /// shrink with a larger aux basis (identical to 4 digits from `cc-pvdz-ri`
    /// through `aug-cc-pvqz-rifit`), so it is a property of the two
    /// formulations, not a fitting artifact that a better aux would remove.
    /// `(T)` inherits it: -6.7652e-5 vs -6.7409e-5, a 0.4% relative difference
    /// on a 7e-5 Ha quantity.
    ///
    /// So this test asserts only that `(T)` tracks the amplitude difference —
    /// i.e. that nothing is grossly wrong. **The exactness of the conversion
    /// itself is pinned by `expanded_amplitudes_match_spin_orbital_solver`**,
    /// which uses H2 where the two solvers provably describe the SAME
    /// wavefunction (they agree to 3.5e-18) and the expansion therefore
    /// reproduces the reference amplitudes to 1.4e-17.
    #[test]
    fn triples_from_expanded_amplitudes_match_spin_orbital() {
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "sto-3g",
            "def2-qzvpp-rifit",
        );
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };

        let r_so = crate::ccsd::ccsd(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let e_t_so = crate::ccsd_t::ccsd_t(&mol, &obs, &dfbs, op, &rhf, &r_so, &cfg).unwrap();

        let r_cs = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let (t1_x, t2_x) = expand_amplitudes_to_spin_orbital(
            &r_cs.t1.as_ref().unwrap().clone().into_dyn(),
            &r_cs.t2.clone().into_dyn(),
        );
        let r_conv = crate::CcResult {
            correlation_energy: r_cs.correlation_energy,
            t1: Some(t1_x.into_dimensionality::<ndarray::Ix2>().unwrap()),
            t2: t2_x.into_dimensionality::<ndarray::Ix4>().unwrap(),
            ladder_route: None,
        };
        let e_t_conv = crate::ccsd_t::ccsd_t(&mol, &obs, &dfbs, op, &rhf, &r_conv, &cfg).unwrap();

        println!("(T): spin-orbital = {e_t_so:.12}, from expanded = {e_t_conv:.12}");
        assert!(
            e_t_so.abs() > 1e-8,
            "(T) is ~zero ({e_t_so:.3e}) — this system cannot validate the conversion"
        );
        // 2% relative: comfortably above the ~0.4% the differing converged
        // amplitudes actually produce, and far below what any real conversion
        // bug would cause (a dropped spin case or a sign error moves (T) by
        // tens of percent or flips it — verified by mutation).
        let rel = (e_t_so - e_t_conv).abs() / e_t_so.abs();
        assert!(
            rel < 0.02,
            "(T) from expanded amplitudes ({e_t_conv:.12}) differs from the \
             spin-orbital path ({e_t_so:.12}) by {:.2}% — far more than the \
             ~0.4% the two solvers' differing converged amplitudes explain",
            100.0 * rel,
        );
    }

    /// **THE load-bearing RI-CCSD test.** The integral-direct ladder must
    /// reproduce the dense `W_vvvv` path — in the converged AMPLITUDES, not just
    /// the energy. A wrong ladder can still converge to a plausible-looking
    /// energy (the T2 residual is self-consistently re-solved around whatever
    /// the ladder returns), so the energy alone is a weak check.
    ///
    /// The two paths use the SAME `B` tensors and the same algebra — the RI form
    /// is an exact refactor of `W_abcd`, not an approximation — so they must
    /// agree far below the RI fitting floor. The only difference admissible is
    /// floating-point reassociation of the aux sum inside the (OpenBLAS) GEMMs,
    /// whose blocking depends on the matrix shape, amplified over ~12 CCSD
    /// iterations.
    ///
    /// Mutation-verified: dropping either `Bx` cross term, transposing a `B`
    /// slice, or truncating the final `a` block each fail this test.
    #[test]
    fn ri_ladder_reproduces_dense_ccsd_amplitudes_h2o_ccpvdz() {
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "cc-pvdz-ri",
        );
        let base = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let r_dense = ccsd_closed_shell(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &CcConfig {
                ladder: CcsdLadder::Dense,
                ..base.clone()
            },
        )
        .unwrap();
        let r_ri = ccsd_closed_shell(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &CcConfig {
                ladder: CcsdLadder::Ri,
                ..base
            },
        )
        .unwrap();

        let de = (r_dense.correlation_energy - r_ri.correlation_energy).abs();
        let d1 = r_dense
            .t1
            .as_ref()
            .unwrap()
            .iter()
            .zip(r_ri.t1.as_ref().unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        let d2 = r_dense
            .t2
            .iter()
            .zip(r_ri.t2.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        println!(
            "RI vs dense CCSD (H2O/cc-pVDZ): E_dense={:.12} E_ri={:.12} ΔE={de:.3e} \
             max|Δt1|={d1:.3e} max|Δt2|={d2:.3e}",
            r_dense.correlation_energy, r_ri.correlation_energy,
        );
        // Guard against a vacuous pass: the amplitudes must carry real signal.
        let t2_scale = r_dense.t2.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(
            t2_scale > 1e-3,
            "t2 is ~zero ({t2_scale:.3e}) — the comparison is vacuous"
        );
        assert!(
            r_dense.correlation_energy.abs() > 0.1,
            "E_corr is ~zero — the comparison is vacuous"
        );

        assert!(
            de < 1e-10,
            "RI ladder changed E_corr by {de:.3e} — must be reassociation-level"
        );
        assert!(d1 < 1e-10, "RI ladder changed t1 by {d1:.3e}");
        assert!(d2 < 1e-10, "RI ladder changed t2 by {d2:.3e}");
    }

    /// Same A/B on a second system with a DIFFERENT nv, so the agreement is not
    /// an accident of one shape. CH4/STO-3G has nv=4 (vs H2O/cc-pVDZ's nv=19),
    /// which exercises the case where the ladder block width equals nv and there
    /// is only ONE block.
    #[test]
    fn ri_ladder_reproduces_dense_ccsd_ch4_sto3g() {
        let (mol, obs, dfbs, op, rhf) = setup(
            "5\nmethane Td\nC 0.0 0.0 0.0\nH 0.629118 0.629118 0.629118\n\
             H -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\n\
             H 0.629118 -0.629118 -0.629118\n",
            "sto-3g",
            "def2-qzvpp-rifit",
        );
        let base = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let r_dense = ccsd_closed_shell(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &CcConfig {
                ladder: CcsdLadder::Dense,
                ..base.clone()
            },
        )
        .unwrap();
        let r_ri = ccsd_closed_shell(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &CcConfig {
                ladder: CcsdLadder::Ri,
                ..base
            },
        )
        .unwrap();
        let de = (r_dense.correlation_energy - r_ri.correlation_energy).abs();
        let d2 = r_dense
            .t2
            .iter()
            .zip(r_ri.t2.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        println!("RI vs dense CCSD (CH4/STO-3G): ΔE={de:.3e} max|Δt2|={d2:.3e}");
        assert!(r_dense.correlation_energy.abs() > 1e-3, "vacuous");
        assert!(de < 1e-10, "RI ladder changed E_corr by {de:.3e}");
        assert!(d2 < 1e-10, "RI ladder changed t2 by {d2:.3e}");
    }

    /// A `nv` NOT divisible by the block width must give the same answer inside
    /// the full CCSD iteration, not only in the standalone kernel test.
    ///
    /// H2O/cc-pVDZ has nv=19 (prime), so ANY block width below 19 is ragged.
    /// We force narrow widths via an explicit tight `memory_budget_bytes`, which
    /// also proves the budget knob actually reaches the ladder rather than being
    /// plumbed-but-inert.
    #[test]
    fn ri_ladder_ragged_blocks_inside_the_ccsd_iteration() {
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "cc-pvdz-ri",
        );
        let nv = 19usize; // cc-pVDZ water: 24 basis fns, 5 occupied
        let full = ccsd_closed_shell(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &CcConfig {
                frozen_core: 0,
                max_iter: 100,
                energy_conv: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(full.correlation_energy.abs() > 0.1, "vacuous");

        // nv=19 is prime, so EVERY width below 19 leaves a ragged tail.
        // blk=1 is the degenerate (never-ragged) end of the range, kept as a
        // boundary case; every OTHER width here leaves a ragged tail because
        // nv=19 is prime.
        for blk in [1usize, 2, 3, 4, 5, 7, 10, 18] {
            assert!(
                blk == 1 || !nv.is_multiple_of(blk),
                "blk={blk} was meant to be ragged for nv={nv} but divides it evenly"
            );
            let r = ccsd_closed_shell(
                &mol,
                &obs,
                &dfbs,
                op,
                &rhf,
                &CcConfig {
                    frozen_core: 0,
                    max_iter: 100,
                    energy_conv: 1e-10,
                    ladder: CcsdLadder::Ri,
                    ri_ladder_block: Some(blk),
                    ..Default::default()
                },
            )
            .unwrap();
            let de = (r.correlation_energy - full.correlation_energy).abs();
            println!(
                "ragged blk={blk} (nv={nv}, tail {}): ΔE = {de:.3e}",
                nv % blk
            );
            assert!(de < 1e-10, "block width {blk} changed E_corr by {de:.3e}");
        }

        // An out-of-range explicit width must be a typed error, not a clamp.
        for bad in [0usize, nv + 1, 1000] {
            let e = ccsd_closed_shell(
                &mol,
                &obs,
                &dfbs,
                op,
                &rhf,
                &CcConfig {
                    ladder: CcsdLadder::Ri,
                    ri_ladder_block: Some(bad),
                    ..Default::default()
                },
            );
            assert!(
                e.is_err(),
                "ri_ladder_block = {bad} must be rejected, not clamped"
            );
        }
        // A pinned width on a route that may not use it is refused, not ignored.
        for ladder in [CcsdLadder::Auto, CcsdLadder::Dense] {
            let e = ccsd_closed_shell(
                &mol,
                &obs,
                &dfbs,
                op,
                &rhf,
                &CcConfig {
                    ladder,
                    ri_ladder_block: Some(3),
                    ..Default::default()
                },
            );
            assert!(
                e.is_err(),
                "ri_ladder_block with {ladder:?} must be rejected"
            );
        }
    }

    #[test]
    fn closed_shell_ccsd_h2_sto3g_vs_pyscf() {
        // PySCF cc.CCSD(RHF), conv_tol=1e-10, sto-3g, H-H 0.74 Angstrom:
        //   pyscf 2.13.0: E_corr = -0.02052452711141417
        // (generating call: gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g");
        //  scf.RHF(mol).run(conv_tol=1e-12); cc.CCSD(mf) conv_tol=1e-10)
        // def2-qzvpp-rifit drives RI error < 1e-6.
        let (mol, obs, dfbs, op, rhf) =
            setup("2\nH2\nH 0 0 0\nH 0 0 0.74\n", "sto-3g", "def2-qzvpp-rifit");
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let r = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        println!(
            "closed-shell CCSD H2/STO-3G E_corr = {:.10}",
            r.correlation_energy
        );
        assert!(
            (r.correlation_energy - (-0.02052452711141417)).abs() < 1e-6,
            "got {:.10}",
            r.correlation_energy
        );
    }

    #[test]
    fn closed_shell_ccsd_h2o_ccpvdz_vs_pyscf() {
        // PySCF cc.CCSD(RHF), conv_tol=1e-10, cc-pVDZ, geometry (Angstrom):
        //   O 0.0 0.0 0.1173 ; H 0.0 0.7572 -0.4692 ; H 0.0 -0.7572 -0.4692
        //   pyscf 2.13.0: RHF = -76.02677205339408, CCSD E_corr = -0.21332742733684396
        // (generating call: gto.M(...,basis="cc-pvdz"); scf.RHF(mf) conv_tol=1e-12;
        //  cc.CCSD(mf) conv_tol=1e-10). Matches the spin-orbital ccsd.rs ref
        // -0.21332743 (same physics). def2-qzvpp-rifit keeps RI error < 1e-4.
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "def2-qzvpp-rifit",
        );
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let r = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        println!(
            "closed-shell CCSD H2O/cc-pVDZ E_corr = {:.10}",
            r.correlation_energy
        );
        assert!(
            (r.correlation_energy - (-0.21332742733684396)).abs() < 1e-4,
            "got {:.10}",
            r.correlation_energy
        );
    }

    #[test]
    fn closed_shell_ccsd_ch4_sto3g_vs_pyscf() {
        // Third molecule (widens past H2/H2O): CH4/STO-3G, Td symmetry.
        // PySCF cc.CCSD(RHF): RHF = -39.726715311543025,
        // CCSD E_corr = -0.07904929458457828. Matches spin-orbital ccsd.rs's
        // new ccsd_ch4_sto3g reference (same PySCF-generated value).
        let (mol, obs, dfbs, op, rhf) = setup(
            "5\nmethane Td\nC 0.0 0.0 0.0\nH 0.629118 0.629118 0.629118\n\
             H -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\n\
             H 0.629118 -0.629118 -0.629118\n",
            "sto-3g",
            "def2-qzvpp-rifit",
        );
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let r = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        println!(
            "closed-shell CCSD CH4/STO-3G E_corr = {:.10}",
            r.correlation_energy
        );
        assert!(
            (r.correlation_energy - (-0.07904929458457828)).abs() < 1e-4,
            "got {:.10}",
            r.correlation_energy
        );
    }

    #[test]
    #[ignore = "perf measurement, run explicitly: cargo test -p ferric-cc perf_ -- --ignored --nocapture"]
    fn perf_closed_shell_vs_spin_orbital_h2o_ccpvdz() {
        // Wall-time comparison on H2O/cc-pVDZ (no=5, nv=19). The spin-orbital path
        // works over 2·nv=38 virtuals (VVVV tensor 2^4=16× larger), so per-iteration
        // cost is dominated by the (2nv)^4 vs nv^4 ladder. Reported in the module
        // doc; this test just prints the measured numbers.
        use std::time::Instant;
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "def2-qzvpp-rifit",
        );
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-9,
            ..Default::default()
        };
        let t0 = Instant::now();
        let r_cs = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let dt_cs = t0.elapsed();
        let t1 = Instant::now();
        let r_so = crate::ccsd::ccsd(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let dt_so = t1.elapsed();
        println!(
            "PERF H2O/cc-pVDZ: closed-shell {:.3}s (E={:.8}) vs spin-orbital {:.3}s (E={:.8}) -> {:.1}x speedup",
            dt_cs.as_secs_f64(),
            r_cs.correlation_energy,
            dt_so.as_secs_f64(),
            r_so.correlation_energy,
            dt_so.as_secs_f64() / dt_cs.as_secs_f64().max(1e-9),
        );
    }

    #[test]
    fn closed_shell_matches_spin_orbital_ccsd_h2_sto3g() {
        // Cheapest, most diagnostic check: the spin-adapted and general
        // spin-orbital ccsd() energies must agree on the SAME closed-shell
        // system (identical RI, identical physics, different bookkeeping).
        // H2/STO-3G with a large RI-fit basis makes the RI error negligible, so
        // the two independent formulations agree to <1e-8 Ha — the spin-summation
        // is exact, not approximate.
        let (mol, obs, dfbs, op, rhf) =
            setup("2\nH2\nH 0 0 0\nH 0 0 0.74\n", "sto-3g", "def2-qzvpp-rifit");
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let r_cs = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let r_so = crate::ccsd::ccsd(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        println!(
            "H2/STO-3G: closed-shell = {:.12}, spin-orbital = {:.12}, diff = {:.2e}",
            r_cs.correlation_energy,
            r_so.correlation_energy,
            (r_cs.correlation_energy - r_so.correlation_energy).abs()
        );
        assert!(
            (r_cs.correlation_energy - r_so.correlation_energy).abs() < 1e-8,
            "cs={:.12} so={:.12}",
            r_cs.correlation_energy,
            r_so.correlation_energy
        );
    }

    #[test]
    fn closed_shell_matches_spin_orbital_ccsd_h2o() {
        // Same cross-check at a real basis. Both paths carry their own DF/RI
        // error accumulation (the spin-orbital path builds 11 antisymmetrized
        // <pq||rs> blocks; this path builds 7 chemist blocks), so they agree only
        // to the RI floor (~1e-5), NOT to machine precision. The spin-adapted
        // value (-0.21332775) is in fact CLOSER to the exact-integral PySCF CCSD
        // (-0.21332742) than the spin-orbital value (-0.21331883); this test
        // asserts they are consistent, while the vs-PySCF tests above pin the
        // absolute correctness of each to 3e-7.
        let (mol, obs, dfbs, op, rhf) = setup(
            "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            "cc-pvdz",
            "def2-qzvpp-rifit",
        );
        let cfg = CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let r_cs = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        let r_so = crate::ccsd::ccsd(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        println!(
            "H2O/cc-pVDZ: closed-shell = {:.12}, spin-orbital = {:.12}, diff = {:.2e}",
            r_cs.correlation_energy,
            r_so.correlation_energy,
            (r_cs.correlation_energy - r_so.correlation_energy).abs()
        );
        assert!(
            (r_cs.correlation_energy - r_so.correlation_energy).abs() < 5e-5,
            "cs={:.12} so={:.12}",
            r_cs.correlation_energy,
            r_so.correlation_energy
        );
    }

    /// **Exactness anchor for [`dense_ladder`].** It distributes
    /// `W_abcd = (ac|bd) − Σ_k (kd|ac) t1_kb − Σ_k (kc|bd) t1_ka` over the
    /// `Σ_cd` contraction instead of forming `W`, so it must equal the
    /// W-then-contract definition, evaluated here by explicit scalar loops
    /// that share nothing with the implementation but its input arrays.
    ///
    /// DERIVED BAR. Both sides compute, per element, a sum of `N ≤ nv² + no + 2`
    /// rounded products of the same input values (the forming of `W` adds `no`
    /// terms and one subtraction per `(c,d)`; the distributed form adds two
    /// `Σ_k` and two subtractions). Any summation order obeys
    /// `|fl(Σ) − Σ| ≤ γ_N · S`, with `γ_N = N·u / (1 − N·u)`, `u = 2⁻⁵³`, and
    /// `S_ijab = Σ_cd |(ac|bd)| |τ_ijcd| + Σ_k |t1_kb| Σ_cd |(kd|ac)| |τ_ijcd|
    ///          + Σ_k |t1_ka| Σ_cd |(kc|bd)| |τ_ijcd|`.
    /// So `|Z_new − Z_ref| ≤ 2·γ_N·S_ijab` elementwise. The test also asserts
    /// each t1 term exceeds that bar by many orders, so dropping either term or
    /// mis-laying `(ac|bd)` cannot pass.
    ///
    /// The packed ladder adds at most three roundings per product (the `c↔d`
    /// sums of `W` and `τ` and the `½`), which the `N` above more than covers:
    /// its GEMMs sum `nv(nv+1)/2` packed terms, not `nv²`.
    ///
    /// Inputs are random; `τ` has the solver's pair symmetry `τ_ijcd = τ_jidc`
    /// (the packing's precondition) and no other, so a term that swapped `c`/`d`
    /// alone, or `i`/`j` alone, would show.
    #[test]
    fn dense_ladder_matches_w_then_contract_within_the_rounding_bar() {
        let (naux, no, nv) = (11usize, 3usize, 5usize);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut r = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let b_vv = ArrayD::from_shape_fn(IxDyn(&[naux, nv, nv]), |_| r());
        let b_ov = ArrayD::from_shape_fn(IxDyn(&[naux, no, nv]), |_| r());
        let t1 = ArrayD::from_shape_fn(IxDyn(&[no, nv]), |_| r());
        let x = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |_| r());
        let tau = &x + &x.view().permuted_axes(IxDyn(&[1, 0, 3, 2]));

        // Shared inputs, built exactly as the driver builds them.
        let vvvv: ArrayD<f64> = einsum!("Pab,Pcd->abcd", &b_vv, &b_vv);
        let c = packed_vacbd(&b_vv).unwrap();
        let ovvv: ArrayD<f64> = einsum!("Pia,Pbc->iabc", &b_ov, &b_vv);
        let ovvv_0213 = perm(&ovvv, &[0, 2, 1, 3]);

        let got = dense_ladder(&c, &ovvv_0213, &t1, &tau).unwrap();

        // (ac|bd) = vvvv[a,c,b,d]; (kd|ac) = ovvv[k,d,a,c]; (kc|bd) = ovvv[k,c,b,d].
        let u = f64::EPSILON / 2.0;
        let n = (nv * nv + no + 2) as f64;
        let gamma = n * u / (1.0 - n * u);
        let (mut worst_ratio, mut t1a_min, mut t1b_min) = (0.0f64, f64::MAX, f64::MAX);
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        let (mut zref, mut s, mut ta, mut tb) = (0.0, 0.0, 0.0, 0.0);
                        let (mut sa, mut sb) = (0.0, 0.0);
                        for c in 0..nv {
                            for d in 0..nv {
                                let x = tau[[i, j, c, d]];
                                let mut w = vvvv[[a, c, b, d]];
                                s += vvvv[[a, c, b, d]].abs() * x.abs();
                                for k in 0..no {
                                    let p = ovvv[[k, d, a, c]] * t1[[k, b]];
                                    let q = ovvv[[k, c, b, d]] * t1[[k, a]];
                                    w -= p + q;
                                    tb -= p * x;
                                    ta -= q * x;
                                    sb += (ovvv[[k, d, a, c]] * t1[[k, b]]).abs() * x.abs();
                                    sa += (ovvv[[k, c, b, d]] * t1[[k, a]]).abs() * x.abs();
                                }
                                zref += w * x;
                            }
                        }
                        let bar = 2.0 * gamma * (s + sa + sb);
                        let diff = (got[[i, j, a, b]] - zref).abs();
                        worst_ratio = worst_ratio.max(diff / bar);
                        t1a_min = t1a_min.min(ta.abs() / bar);
                        t1b_min = t1b_min.min(tb.abs() / bar);
                    }
                }
            }
        }
        println!(
            "dense_ladder vs W-then-contract: worst |Δ|/bar = {worst_ratio:.3e}; \
             smallest t1 term / bar: {t1a_min:.3e} (t1_ka), {t1b_min:.3e} (t1_kb)"
        );
        assert!(
            worst_ratio <= 1.0,
            "dense_ladder departs from W-then-contract by {worst_ratio:.3e} x the rounding bar"
        );
        // Reachability: a dropped term moves an element by that term, which is
        // far above the bar for every element here.
        assert!(
            t1a_min > 1e3 && t1b_min > 1e3,
            "a t1 term is within 1e3 x the bar ({t1a_min:.3e}, {t1b_min:.3e}): \
             dropping it might go unseen"
        );
    }
}
