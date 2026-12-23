//! Closed-shell, spin-adapted RI LinLCCD — the default [`crate::linlccd::linlccd`].
//!
//! Same method as the spin-orbital solver ([`crate::linlccd::linlccd_spin_orbital`],
//! Carter-Fenk JPCA 2025 eq. 7 / eq. 14), in spatial orbitals on an RHF
//! reference, with every integral taken from the dressed RI factors
//! `B^P_pq = Σ_Q (pq|Q) V^{-1/2}_{QP}` of `[mp2] auxbasis`:
//!
//! ```text
//! T_ij^ab = t_{iα jβ}^{aα bβ}             (opposite-spin block; T_ij^ab = T_ji^ba)
//! 0 = (ia|jb) + Δ_ij^ab T_ij^ab + Σ_kl (ik|jl) T_kl^ab   [hh: Hh, Full]
//!                               + Σ_cd (ac|bd) T_ij^cd   [pp: Full]
//! E = Σ_ijab (ia|jb) (2 T_ij^ab − T_ij^ba)
//! ```
//!
//! derived from the spin-orbital equations in
//! `book/src/16-coupled-cluster/05-linlccd.md#linlccd-closed-shell-ri` and
//! checked against them in
//! `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py` (claims 6
//! and 8). LinLCCD has no ring or crossed-ring terms (that is the method:
//! the paper removes them), so nothing beyond the driver, Fock and ladder
//! terms needs adapting; the ring-retaining closed-shell LCCD/CEPA(0) is
//! `ferric_mp2::lccd_cepa0`, a different method.
//!
//! [`LadderVariant::Hh`](crate::linlccd::LadderVariant::Hh) and [`LadderVariant::DriversOnly`](crate::linlccd::LadderVariant::DriversOnly) are solved
//! directly, without iterating ([`crate::linlccd_hh_direct`]). What follows
//! is [`LadderVariant::Full`](crate::linlccd::LadderVariant::Full), whose pp ladder couples every `(a,b)`.
//!
//! # Contractions
//!
//! * `(ia|jb)` at `[i,j,a,b]`: `Σ_P B_ov B_ov`, `naux·o²v²`, once, one GEMM per
//!   panel of `i` (an eighth of them).
//! * hh ladder: `W[(ij),(kl)] = (ik|jl) = Σ_P B^P_ik B^P_jl` (`o⁴`, built
//!   once), then per iteration one GEMM `R[(ij),(ab)] += W·T`, `o⁴v²`, written
//!   into the residual in place.
//! * pp ladder: the closed-shell CCSD particle–particle machinery
//!   ([`crate::ri_ladder`]) at `t1 = 0`, route resolved exactly as
//!   `CcConfig::ladder` resolves it for CCSD ([`crate::CcsdLadder`]): `Dense` holds
//!   the pair-packed `(ac|bd)` rows (`nv²·nv(nv+1)/2`, built from `B_vv`
//!   one `a` at a time, never an `nv⁴` chemist block) and costs `≈ o²v⁴/4`
//!   per iteration; `Ri` never holds it, rebuilding `(ac|bd)` in
//!   `a`-panels of width `blk` from `B_vv` (`≈ naux·v⁴/2` per iteration for
//!   the panels plus the same packed `o²v⁴/4`, panel memory
//!   `nv²·(blk·nv − blk(blk−1)/2)`); `Auto` takes Dense when it fits.
//!   Contracting per pair through `X^P_{ij,ad} = Σ_c B^P_ac T_ij^cd` instead
//!   costs `2·naux·o²v³`, more than the panel rebuild whenever `o² > v/4`.
//!
//! # Memory
//!
//! The direct solve's is in [`crate::linlccd_hh_direct`]. For `Full`,
//! resident: `T` and `R` (`2·o²v²`; the denominators are formed as they are
//! divided by, and the DIIS step runs in place, its error in the old `T`),
//! `W_hh` (`o⁴`), and on the tensor store `(ia|jb)` (`o²v²`, read once per
//! iteration), the DIIS history (`2·n·o²v²`) and the RI route's `B_vv` (read
//! once per ladder block); the dense route holds its packed rows instead.
//! Transients: the setup (`eri3_ao` and the dressed blocks, charged above what
//! the solve allocates after it), the build of `(ia|jb)`, the ladder scratch.
//! `eri3_ao` is on the store too, read in its one pass.
//!
//! [`cs_linlccd_plan`](crate::linlccd_closed_shell::cs_linlccd_plan) decides.
//! What leaves memory first is the DIIS history, then `(ia|jb)`, then `B_vv`;
//! the pp route is the dense one if any of these places lets it fit. The DIIS
//! depth is the last knob: `CcConfig::diis_subspace` unless not even that
//! fits, else the deepest history that does (down to plain Jacobi, no
//! history), with a warning. Only a budget that cannot hold the solve with no
//! history at all is refused.

use crate::ccsd_closed_shell::{
    describe_route, ladder_budget_bytes, note_auto_fallback, pinned_to, plan_numeric_choice,
    staged_ladder, LadderRoute,
};
use crate::linlccd::{LadderVariant, LinLccdShape};
use crate::linlccd_hh_direct::{self as hh_direct, pair_energies};
use crate::{CcConfig, CcResult};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{dressed_setup_elems, AoSetup, AoTier, DressedRi};
use ferric_mp2::rimp2::active_occ;
use ferric_mp2::spinorbital::ri_bs;
use ferric_scf::ScfResult;
use ferric_tensors::contract::ladder::{
    packed_dense_ladder_into, packed_ladder_scratch_elems, packed_vacbd, packed_w_elems,
    ri_ladder_undressed_into, ri_ladder_undressed_scratch_elems,
};
use ferric_tensors::store::{
    decide_all, placed, storage_policy, PanelStore, Panels, Residency, StoragePolicy, StoreWant,
    Tier, VecHistory,
};
use ferric_tensors::{einsum, einsum_dyn_into, permute_to_owned, Axis};
use ndarray::{s, Array2, ArrayD, ArrayViewMutD, IxDyn};
use rayon::prelude::*;

/// `[p,q,r,s] -> [p,r,q,s]`: a `[i,a,j,b]` GEMM image to `[i,j,a,b]`.
const IAJB_TO_IJAB: [usize; 4] = [0, 2, 1, 3];

/// The route and DIIS depth a closed-shell RI LinLCCD run takes, with its
/// (unchecked) whole-run plan.
#[derive(Debug, Clone)]
pub struct CsLinLccdPlan {
    /// The particle–particle ladder route (`Full` only; `None` otherwise).
    pub pp_route: Option<LadderRoute>,
    /// DIIS history depth: `CcConfig::diis_subspace` (at least 1) when it
    /// fits, less when the budget requires; 0 is plain Jacobi. Always 0 for
    /// the variants solved directly (all but `Full`).
    pub diis_subspace: usize,
    /// Virtuals `a` per panel of the direct solve ([`crate::linlccd_hh_direct`]);
    /// all of them when they fit, and for `Full`.
    pub panel_virtuals: usize,
    /// Where the AO 3-index tensor of the setup lives.
    pub ao: AoTier,
    /// Where the DIIS history lives (`Full`; in memory otherwise).
    pub diis: Tier,
    /// Where `(ia|jb)` lives, in rows of `(i,j)` pairs (`Full` only).
    pub drivers: Option<Residency>,
    /// Where `B_vv` lives (the RI route of `Full` only).
    pub b_vv: Option<Residency>,
    /// Least memory the dense pp route needs (`Full`; 0 otherwise).
    pub dense_peak: usize,
    /// The plan; `check()` / `commit()` it before use.
    pub plan: MemoryPlan,
}

/// The tiers of `Full`'s stores in the solve.
#[derive(Clone, Copy, Debug)]
struct Stores {
    diis: Tier,
    drivers: Tier,
    b_vv: Tier,
}

impl Stores {
    const MEMORY: Self = Self {
        diis: Tier::Memory,
        drivers: Tier::Memory,
        b_vv: Tier::Memory,
    };

    /// The places `policy` allows, in the order `decide_all` moves the
    /// wants of [`store_wants`].
    fn stages(policy: StoragePolicy) -> Vec<Self> {
        let diis = Self {
            diis: Tier::Disk,
            ..Self::MEMORY
        };
        let drivers = Self {
            drivers: Tier::Disk,
            ..diis
        };
        let all = Self {
            b_vv: Tier::Disk,
            ..drivers
        };
        match policy {
            StoragePolicy::Memory => vec![Self::MEMORY],
            StoragePolicy::Disk | StoragePolicy::Recompute => vec![all],
            StoragePolicy::Auto => vec![Self::MEMORY, diis, drivers, all],
        }
    }
}

/// `(ia|jb)` as rows `(i,j)`, an eighth of the `i` per panel.
fn drivers_want(no: usize, nv: usize) -> StoreWant {
    StoreWant::new(
        "(ia|jb) at [(i,j)][(a,b)]",
        no.saturating_mul(no),
        nv.saturating_mul(nv),
        no.saturating_mul(no.div_ceil(8)),
    )
}

/// `B_vv` as rows `P`, an eighth of them per panel but at least 256, so a
/// panel is a full block of the ladder's GEMM.
fn b_vv_want(naux: usize, nv: usize) -> StoreWant {
    let rows = naux.div_ceil(8).max(256);
    StoreWant::new(
        "B_vv (RI pp ladder operand)",
        naux,
        nv.saturating_mul(nv),
        rows,
    )
}

/// The solve's store tensors and the tier each has in `at`, in the order they
/// leave memory.
fn store_wants(
    shape: LinLccdShape,
    route: Option<LadderRoute>,
    diis_subspace: usize,
    at: Stores,
) -> Vec<(StoreWant, Tier)> {
    let LinLccdShape { no, nv, naux, .. } = shape;
    let drivers = drivers_want(no, nv);
    let mut wants = Vec::new();
    if diis_subspace > 0 {
        let len = drivers.rows.saturating_mul(drivers.cols);
        let want = VecHistory::want(crate::DIIS_LABEL, diis_subspace, len, 2);
        wants.push((want, at.diis));
    }
    wants.push((drivers, at.drivers));
    if let Some(LadderRoute::Ri { .. }) = route {
        wants.push((b_vv_want(naux, nv), at.b_vv));
    }
    wants
}

/// The setup stage of `Full`: the AO tensor and the dressed blocks built from
/// it, before `(ia|jb)`, `T` and `R` exist. The part of `B_vv` that the RI
/// route keeps in memory is a resident of the plan and does not count here.
fn ao_setup(
    shape: LinLccdShape,
    pp_route: Option<LadderRoute>,
    (drivers, b_vv): (Tier, Tier),
) -> AoSetup<'static> {
    let LinLccdShape {
        no, nv, nbas, naux, ..
    } = shape;
    let vv = nv.saturating_pow(2);
    let width = no.saturating_mul(no.saturating_add(nv)).saturating_add(vv);
    let resident = match pp_route {
        Some(LadderRoute::Ri { .. }) => b_vv_want(naux, nv).charged_elems(b_vv),
        _ => 0,
    };
    AoSetup {
        label: "setup: eri3_ao (P|mn) + dressed B_ov/B_oo/B_vv blocks",
        naux,
        nao: nbas,
        beside: dressed_setup_elems(naux, width).saturating_sub(resident),
        later: amplitude_elems(no, nv).saturating_add(drivers_want(no, nv).charged_elems(drivers)),
    }
}

/// f64 of the solve's `T` and `R`.
fn amplitude_elems(no: usize, nv: usize) -> usize {
    let oovv = no.saturating_pow(2).saturating_mul(nv.saturating_pow(2));
    oovv.saturating_mul(2)
}

/// The whole-run memory plan of closed-shell RI LinLCCD for one pp route and
/// DIIS depth with everything in memory (see the module notes for what each
/// term is). `Hh` and `DriversOnly` have neither: theirs is the plan of the
/// direct solve.
pub fn cs_linlccd_memory_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    pp_route: Option<LadderRoute>,
    diis_subspace: usize,
    budget_bytes: usize,
) -> MemoryPlan {
    if !variant.needs_vvvv() {
        return hh_direct::memory_plan(shape, variant, budget_bytes, shape.nv).0;
    }
    full_plan(shape, pp_route, diis_subspace, Stores::MEMORY, budget_bytes)
}

/// The plan of `Full` with its stores where `at` puts them.
fn full_plan(
    shape: LinLccdShape,
    pp_route: Option<LadderRoute>,
    diis_subspace: usize,
    at: Stores,
    budget_bytes: usize,
) -> MemoryPlan {
    let LinLccdShape { no, nv, naux, .. } = shape;
    let route = match pp_route {
        Some(LadderRoute::Dense) => "; dense pp ladder".to_string(),
        Some(LadderRoute::Ri { block }) => format!("; RI pp ladder, block {block}"),
        None => String::new(),
    };
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "closed-shell RI LinLCCD {} (no={no}, nv={nv}, naux={naux}{route}, DIIS {diis_subspace})",
            LadderVariant::Full.as_str()
        ),
    );
    let amplitudes = amplitude_elems(no, nv);
    let b_vv = naux.saturating_mul(nv.saturating_pow(2));
    for (want, tier) in store_wants(shape, pp_route, diis_subspace, at) {
        plan.reserve(&want.label, want.charged_elems(tier), Lifetime::Resident);
    }
    ao_setup(shape, pp_route, (at.drivers, at.b_vv)).reserve_dense(&mut plan);
    plan.reserve("T, R (2 x o^2v^2)", amplitudes, Lifetime::Resident);
    plan.reserve(
        "hh operand (ik|jl) at [(ij),(kl)]",
        no.saturating_pow(4),
        Lifetime::Resident,
    );
    // Every dressed block is held while `(ia|jb)` is formed, a panel's GEMM
    // image at a time, before T and R exist.
    let b_vv_resident = match pp_route {
        Some(LadderRoute::Ri { .. }) => b_vv_want(naux, nv).charged_elems(at.b_vv),
        _ => 0,
    };
    let image = drivers_want(no, nv).charged_elems(Tier::Recompute);
    plan.reserve(
        "B_ov, B_oo, B_vv + GEMM image while (ia|jb) is formed (before T, R)",
        naux.saturating_mul(no.saturating_mul(no.saturating_add(nv)))
            .saturating_add(b_vv - b_vv_resident)
            .saturating_add(image)
            .saturating_sub(amplitudes),
        Lifetime::Transient,
    );
    match pp_route {
        Some(LadderRoute::Dense) => {
            plan.reserve(
                "packed (ac|bd) ladder rows (C+|C-, pairs a<=b)",
                packed_w_elems(nv),
                Lifetime::Resident,
            );
            plan.reserve(
                "dense pp ladder scratch (packed tau+-/Z+-)",
                packed_ladder_scratch_elems(no, nv),
                Lifetime::Transient,
            );
        }
        Some(LadderRoute::Ri { block }) => {
            plan.reserve(
                "RI pp ladder scratch (packed tau+-, a-block panel, Z+- rows)",
                ri_ladder_undressed_scratch_elems(no, nv, block),
                Lifetime::Transient,
            );
        }
        None => {}
    }
    plan
}

/// Resolve the pp route (`CcConfig::ladder`, as closed-shell CCSD resolves
/// it), where the stores live and the DIIS depth for `shape` under
/// `budget_bytes`: the requested depth if any allowed place of the stores
/// lets it fit, then one less, down to 0 (plain Jacobi). Returns the first
/// that fits, or the depth-0 plan, whose `check()` then refuses naming the
/// terms. Unless the storage policy is `memory`, the AO tensor of the setup is
/// charged at one row in that search, and then takes what the solve leaves the
/// setup ([`AoSetup::decide`]).
pub fn cs_linlccd_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    cfg: &CcConfig,
    budget_bytes: usize,
) -> Result<CsLinLccdPlan, FerricError> {
    if !variant.needs_vvvv() {
        return direct_plan(shape, variant, budget_bytes, shape.nv);
    }
    let policy = storage_policy()?;
    let stages = Stores::stages(policy);
    let mut refused = None;
    for n in (0..=shape.diis_subspace.max(1)).rev() {
        // The plan with the AO tensor at its least.
        let at = |route: LadderRoute, stores: Stores, label: Option<String>| {
            let mut p = full_plan(shape, Some(route), n, stores, budget_bytes);
            if policy != StoragePolicy::Memory {
                ao_setup(shape, Some(route), (stores.drivers, stores.b_vv))
                    .reserve(&mut p, shape.nbas.saturating_pow(2));
            }
            match label {
                Some(l) => relabel(p, l),
                None => p,
            }
        };
        let staged = staged_ladder(shape.nv, cfg, &stages, &at)?;
        let route = staged.choice.route;
        let mut choice = CsLinLccdPlan {
            pp_route: Some(route),
            diis_subspace: n,
            panel_virtuals: shape.nv,
            ao: AoTier::Dense,
            diis: Tier::Memory,
            drivers: None,
            b_vv: None,
            dense_peak: staged.dense_peak,
            plan: staged.choice.plan,
        };
        if choice.plan.check().is_err() {
            refused = Some(choice);
            continue;
        }
        let wants: Vec<StoreWant> = store_wants(shape, Some(route), n, staged.stage)
            .into_iter()
            .map(|(want, _)| want)
            .collect();
        let Ok(tiers) = decide_all(&mut choice.plan, &wants) else {
            // No room on the scratch disk: a shallower history may do.
            refused = Some(choice);
            continue;
        };
        let mut tiers = tiers.into_iter();
        let mut next = || tiers.next().expect("one residency per want");
        if n > 0 {
            choice.diis = next().tier;
        }
        let drivers = next();
        choice.drivers = Some(drivers);
        if let LadderRoute::Ri { .. } = route {
            choice.b_vv = Some(next());
        }
        let b_vv = choice.b_vv.map_or(Tier::Memory, |r| r.tier);
        choice.ao = ao_setup(shape, Some(route), (drivers.tier, b_vv)).decide(&mut choice.plan)?;
        return Ok(choice);
    }
    Ok(refused.expect("the depth loop runs at least once"))
}

/// The plan of the variants solved directly, in panels of at most `most`
/// virtuals.
fn direct_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    budget_bytes: usize,
    most: usize,
) -> Result<CsLinLccdPlan, FerricError> {
    let (mut plan, rows) = hh_direct::memory_plan(shape, variant, budget_bytes, most);
    let ao = hh_direct::ao_setup(shape, variant, rows).decide(&mut plan)?;
    Ok(CsLinLccdPlan {
        pp_route: None,
        diis_subspace: 0,
        panel_virtuals: rows,
        ao,
        diis: Tier::Memory,
        drivers: None,
        b_vv: None,
        dense_peak: 0,
        plan,
    })
}

/// [`cs_linlccd_plan`] with the ladder route, block and DIIS depth of the
/// numeric budget, or the panel height of the direct solve, placed in `live`
/// bytes.
fn cs_linlccd_run_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    cfg: &CcConfig,
    live: usize,
) -> Result<CsLinLccdPlan, FerricError> {
    if !variant.needs_vvvv() {
        let rows = hh_direct::choose_panels(
            "linlccd-virtual-panels",
            hh_direct::PairKind::All,
            ([shape.no; 2], [shape.nv; 2]),
            hh_direct::held_elems(shape, variant),
            (cfg.memory_budget_bytes, live),
        );
        return direct_plan(shape, variant, live, rows);
    }
    plan_numeric_choice(
        "linlccd-ladder",
        cfg.memory_budget_bytes,
        live,
        &|pin: Option<&CsLinLccdPlan>, bytes| {
            let Some((p, route)) = pin.and_then(|p| Some((p, p.pp_route?))) else {
                return cs_linlccd_plan(shape, variant, cfg, bytes);
            };
            let mut shape = shape;
            shape.diis_subspace = p.diis_subspace;
            cs_linlccd_plan(shape, variant, &pinned_to(cfg, route), bytes)
        },
        &|p| {
            let route = p.pp_route.map_or_else(String::new, describe_route);
            format!("{route}, {} DIIS vectors", p.diis_subspace)
        },
    )
}

/// `plan` with every reservation kept under a new label.
fn relabel(plan: MemoryPlan, label: String) -> MemoryPlan {
    let mut p = MemoryPlan::with_budget_bytes(plan.budget_bytes(), label);
    for r in plan.reservations() {
        p.reserve_sized(&r.label, r.elems, r.elem_bytes, r.lifetime, r.workers);
    }
    p
}

/// Closed-shell RI LinLCCD on a converged RHF (or RKS) reference.
///
/// The library entry is [`crate::linlccd::linlccd`], which calls this; see
/// the module notes for the equations, routes and memory plan.
pub(crate) fn cs_linlccd(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &CcConfig,
    variant: LadderVariant,
) -> Result<CcResult, FerricError> {
    if !matches!(rhf.spin, ferric_scf::result::Spin::Restricted) {
        return Err(FerricError::General(
            "closed-shell RI LinLCCD needs a restricted closed-shell (RHF/RKS) reference; \
             open-shell LinLCCD is ferric_cc::linlccd_u::u_linlccd"
                .into(),
        ));
    }
    crate::helpers::require_converged_reference(rhf)?;
    let (nocc_total, nmo) = crate::helpers::closed_shell_counts(mol, rhf)?;
    let first_occ = cfg.frozen_core;
    let no = active_occ(nocc_total, first_occ)?;
    let nv = nmo - nocc_total;
    let shape = LinLccdShape {
        no,
        nv,
        nbas: obs.nbasis(),
        naux: dfbs.nbasis(),
        diis_subspace: cfg.diis_subspace,
    };

    // Fail-fast size guard: route, DIIS depth and plan are one decision.
    // HARD commit (every reservation is a dense tensor); `_charge` lives to
    // the end, where those tensors die.
    let pool = ferric_core::memory::pool::global();
    let budget = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let CsLinLccdPlan {
        pp_route,
        diis_subspace,
        panel_virtuals,
        ao,
        diis,
        drivers,
        b_vv: b_vv_at,
        dense_peak,
        mut plan,
    } = cs_linlccd_run_plan(shape, variant, cfg, budget)?;
    if let Some(route) = pp_route {
        note_auto_fallback(
            "closed-shell LinLCCD",
            cfg.ladder,
            route,
            dense_peak,
            budget,
        );
    }
    let requested = cfg.diis_subspace.max(1);
    if let Some(pool) = &pool {
        plan = plan.with_pool(pool);
    }
    let mut diis = match diis_subspace {
        0 => None,
        n => Some(ferric_scf::diis::Diis::with_tier(n, diis)),
    };
    let _charge = plan.commit()?;
    if variant.needs_vvvv() && diis_subspace < requested {
        ferric_core::memory::warn_width_collapsed(
            "closed-shell LinLCCD DIIS history",
            diis_subspace,
            requested,
            budget,
            "fewer DIIS vectors (0 = plain Jacobi) may take more iterations; same energy",
        );
    }

    let eps = rhf.eps_r();
    let c = rhf.mos_r();
    let c_occ = c.slice(ndarray::s![.., first_occ..nocc_total]).to_owned();
    let c_vir = c.slice(ndarray::s![.., nocc_total..nmo]).to_owned();

    // --- dressed RI blocks, then the loop-invariant operands -------------
    // Every block the variant reads, in one pass over the AO tensor.
    let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;
    let mut specs = vec![(&c_occ, &c_vir, Axis::O, Axis::V)];
    if variant.needs_oooo() {
        specs.push((&c_occ, &c_occ, Axis::O, Axis::O));
    }
    if variant.needs_vvvv() {
        specs.push((&c_vir, &c_vir, Axis::V, Axis::V));
    }
    let mut b = ri_bs(&ri, &specs)?.into_iter();
    drop(ri);
    let b_ov = b.next().expect("b_ov was requested");
    let b_oo = variant
        .needs_oooo()
        .then(|| b.next().expect("b_oo was requested"));
    let b_vv = variant
        .needs_vvvv()
        .then(|| b.next().expect("b_vv was requested"));

    let eo: Vec<f64> = (first_occ..nocc_total).map(|i| eps[i]).collect();
    let ev: Vec<f64> = (nocc_total..nmo).map(|a| eps[a]).collect();
    if !variant.needs_vvvv() {
        let (correlation_energy, t2) = hh_direct::solve(
            b_ov.into_inner(),
            b_oo.map(|b| b.into_inner()),
            (&eo, &ev),
            panel_virtuals,
        )?;
        return Ok(CcResult {
            correlation_energy,
            t1: None,
            t2,
            ladder_route: None,
        });
    }

    let drivers = drivers.ok_or_else(|| FerricError::General("LinLCCD: no plan".into()))?;
    let v = driver_store(&b_ov.into_inner(), (no, nv), drivers)?;
    // W[i,j,k,l] = (ik|jl): R[(ij),(ab)] += W[(ij),(kl)] T[(kl),(ab)].
    let w_hh: Option<ArrayD<f64>> = b_oo.map(|b| {
        let g: ArrayD<f64> = einsum!("Pik,Pjl->ikjl", &b, &b);
        permute_to_owned(g.view().permuted_axes(IxDyn(&IAJB_TO_IJAB)))
    });
    let pp = match (pp_route, b_vv) {
        (Some(LadderRoute::Dense), Some(b)) => Some(PpOperand::Packed(packed_vacbd(&b)?)),
        (Some(LadderRoute::Ri { block }), Some(b)) => {
            let at = b_vv_at.unwrap_or(Residency::memory(shape.naux));
            let b_vv = keep(b.into_inner(), &b_vv_want(shape.naux, nv).label, at)?;
            Some(PpOperand::Ri { b_vv, block })
        }
        _ => None,
    };
    ferric_core::memory::warn_if_rss_over(
        "closed-shell LinLCCD operands built",
        plan.budget_bytes(),
        1.1,
    );

    // MP2 guess T = (ia|jb)/D.
    let dims = IxDyn(&[no, no, nv, nv]);
    let column = (no * no * nv * nv, 1);
    let shape_error = |e: ndarray::ShapeError| FerricError::General(format!("LinLCCD t2: {e}"));
    let mut t = ArrayD::<f64>::zeros(dims.clone());
    load_drivers(&v, flat(&mut t), |_, _| {})?;
    over_denominators(flat(&mut t), &eo, &ev);
    let mut r = ArrayD::<f64>::zeros(dims.clone());
    let mut e_old = 0.0;
    for iter in 0..cfg.max_iter {
        // One pass over (ia|jb): the start of the residual, and the energy.
        let mut parts = Vec::with_capacity(no * no);
        load_drivers(&v, flat(&mut r), |ij0, p| {
            parts.extend(pair_energies(p, ij0, t.as_slice().expect("fresh"), no))
        })?;
        let e_corr: f64 = parts.iter().sum();
        if iter > 0 && (e_corr - e_old).abs() < cfg.energy_conv {
            return Ok(CcResult {
                correlation_energy: e_corr,
                t1: None,
                t2: t
                    .into_dimensionality::<ndarray::Ix4>()
                    .map_err(shape_error)?,
                ladder_route: pp_route,
            });
        }
        e_old = e_corr;

        add_ladders(&t, w_hh.as_ref(), pp.as_ref(), &mut r)?;
        over_denominators(flat(&mut r), &eo, &ev);
        if let Some(diis) = diis.as_mut() {
            // The old amplitudes' buffer becomes the error vector.
            flat(&mut t)
                .par_iter_mut()
                .zip(flat(&mut r).par_iter())
                .for_each(|(old, new)| *old = new - *old);
            let err = t.into_shape_with_order(column).map_err(shape_error)?;
            let mut new = r.into_shape_with_order(column).map_err(shape_error)?;
            diis.try_step_in_place(&mut new, &err)?;
            t = err
                .into_shape_with_order(dims.clone())
                .map_err(shape_error)?;
            r = new
                .into_shape_with_order(dims.clone())
                .map_err(shape_error)?;
        }
        std::mem::swap(&mut t, &mut r);
    }
    Err(FerricError::Convergence(format!(
        "closed-shell LinLCCD {} did not converge in {} iterations",
        variant.as_str(),
        cfg.max_iter
    )))
}

/// The elements of an array this module allocated in standard layout.
fn flat(x: &mut ArrayD<f64>) -> &mut [f64] {
    x.as_slice_mut().expect("standard layout")
}

/// `(ia|jb)` at `[(i,j)][(a,b)]`, kept at `at`: one GEMM image `[i,a,j,b]` per
/// panel (whole `i`), gathered into the panel's rows.
fn driver_store(
    b_ov: &ArrayD<f64>,
    (no, nv): (usize, usize),
    at: Residency,
) -> Result<PanelStore, FerricError> {
    let label = drivers_want(no, nv).label;
    let at = placed(no * no, nv * nv, at);
    let mut image = vec![0.0; at.panel_rows.min(no * no) * nv * nv];
    let shape_error = |e: ndarray::ShapeError| FerricError::General(format!("LinLCCD ovov: {e}"));
    let b_ov = b_ov
        .view()
        .into_dimensionality::<ndarray::Ix3>()
        .map_err(shape_error)?;
    let panels = Panels::build(no * no, nv * nv, &label, &at, |ij0, mut out| {
        let out = out.as_slice_mut().expect("panels are contiguous");
        if out.is_empty() {
            return Ok(());
        }
        let (i0, ni) = (ij0 / no, out.len() / (no * nv * nv));
        let g = &mut image[..out.len()];
        einsum_dyn_into(
            "Pia,Pjb->iajb",
            b_ov.slice(s![.., i0..i0 + ni, ..]).into_dyn(),
            b_ov.into_dyn(),
            ArrayViewMutD::from_shape(IxDyn(&[ni, nv, no, nv]), &mut *g).map_err(shape_error)?,
            1.0,
            0.0,
        )
        .map_err(|e| FerricError::General(format!("LinLCCD (ia|jb) GEMM: {e}")))?;
        let g = &*g;
        out.par_chunks_mut(nv * nv)
            .enumerate()
            .for_each(|(k, slab)| {
                let (i, j) = (k / no, k % no);
                for (a, row) in slab.chunks_exact_mut(nv).enumerate() {
                    let at = ((i * nv + a) * no + j) * nv;
                    row.copy_from_slice(&g[at..at + nv]);
                }
            });
        Ok(())
    })?;
    panels
        .into_store()
        .ok_or_else(|| FerricError::General("LinLCCD: (ia|jb) has no store".into()))
}

/// `b` as a store of its first index at `at`, moved when that is memory.
fn keep(b: ArrayD<f64>, label: &str, at: Residency) -> Result<PanelStore, FerricError> {
    let (rows, cols) = (b.shape()[0], b.shape()[1] * b.shape()[2]);
    let at = placed(rows, cols, at);
    let (data, _) = b.into_raw_vec_and_offset();
    if at.tier == Tier::Memory {
        return PanelStore::from_vec(rows, cols, at.panel_rows, label, data);
    }
    let mut store = PanelStore::new(rows, cols, label, &at)?;
    store.write_rows(0, &data)?;
    store.finish_writes()?;
    Ok(store)
}

/// Copy `(ia|jb)` into `out` in one pass over its store; `seen(ij0, panel)`
/// gets each panel, in order.
fn load_drivers(
    v: &PanelStore,
    out: &mut [f64],
    mut seen: impl FnMut(usize, &[f64]),
) -> Result<(), FerricError> {
    let cols = v.cols();
    v.for_each_panel(|ij0, p| {
        let p = p.to_slice().expect("panels are contiguous");
        out[ij0 * cols..ij0 * cols + p.len()].copy_from_slice(p);
        seen(ij0, p);
        Ok(())
    })
}

/// The loop-invariant pp-ladder operand of the resolved route.
enum PpOperand {
    /// Dense route: the pair-packed `(ac|bd)` rows ([`packed_vacbd`]).
    Packed(Array2<f64>),
    /// RI route: `B_vv` and the panel width.
    Ri { b_vv: PanelStore, block: usize },
}

/// Add `Σ_kl (ik|jl) T_kl + Σ_cd (ac|bd) T^cd` to `r` (`[i,j,a,b]`). With
/// `(ia|jb)` in it, `r` is the non-Fock residual and the Jacobi update is
/// `T ← R / D`.
fn add_ladders(
    t: &ArrayD<f64>,
    w_hh: Option<&ArrayD<f64>>,
    pp: Option<&PpOperand>,
    r: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let (no, nv) = (t.shape()[0], t.shape()[2]);
    if let Some(w) = w_hh {
        let (o2, v2) = (no * no, nv * nv);
        let reshape = |e: ndarray::ShapeError| FerricError::General(format!("LinLCCD hh: {e}"));
        let w2 = w.view().into_shape_with_order((o2, o2)).map_err(reshape)?;
        let t2 = t.view().into_shape_with_order((o2, v2)).map_err(reshape)?;
        let r2 = r
            .view_mut()
            .into_shape_with_order((o2, v2))
            .map_err(reshape)?;
        einsum_dyn_into(
            "pq,qr->pr",
            w2.into_dyn(),
            t2.into_dyn(),
            r2.into_dyn(),
            1.0,
            1.0,
        )
        .map_err(|e| FerricError::General(format!("LinLCCD hh GEMM: {e}")))?;
    }
    match pp {
        Some(PpOperand::Packed(c)) => packed_dense_ladder_into(c, t, None, r),
        Some(PpOperand::Ri { b_vv, block }) => ri_ladder_undressed_into(b_vv, t, *block, r),
        None => Ok(()),
    }
}

/// `x_ij^ab /= ε_i + ε_j − ε_a − ε_b` at `[i,j,a,b]`.
fn over_denominators(x: &mut [f64], eo: &[f64], ev: &[f64]) {
    let (no, nv) = (eo.len(), ev.len());
    if nv == 0 {
        return;
    }
    x.par_chunks_mut(nv * nv)
        .enumerate()
        .for_each(|(ij, slab)| {
            let eij = eo[ij / no] + eo[ij % no];
            for (row, ea) in slab.chunks_exact_mut(nv).zip(ev) {
                for (y, eb) in row.iter_mut().zip(ev) {
                    *y /= eij - ea - eb;
                }
            }
        });
}
