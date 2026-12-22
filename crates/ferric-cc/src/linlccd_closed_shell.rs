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
//! [`LadderVariant::Hh`] and [`LadderVariant::DriversOnly`] are solved
//! directly, without iterating ([`crate::linlccd_hh_direct`]). What follows
//! is [`LadderVariant::Full`], whose pp ladder couples every `(a,b)`.
//!
//! # Contractions
//!
//! * `(ia|jb)` at `[i,j,a,b]`: one GEMM `Σ_P B_ov B_ov`, `naux·o²v²`, once.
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
//! resident: `(ia|jb)`, `D`, `T`, `R` and the DIIS step's three columns
//! (`7·o²v²`), the DIIS history (`2·n·o²v²`), `W_hh` (`o⁴`) and the pp
//! operand (`B_vv` or the packed rows). Transients: the setup (`eri3_ao` and
//! the dressed blocks, charged above what the solve allocates after it), the
//! `(ia|jb)` GEMM image, the ladder scratch. `eri3_ao` is on the tensor store:
//! read back from scratch disk or rebuilt from the integrals, in its one pass,
//! when the setup does not fit or `[memory] storage` says so. The
//! spin-orbital solver held every `o²v²` tensor at `(2o)²(2v)²`, 16 times the
//! size, plus `(2v)⁴` for Full.
//!
//! The DIIS depth is the soft knob ([`cs_linlccd_plan`](crate::linlccd_closed_shell::cs_linlccd_plan)): the requested
//! `CcConfig::diis_subspace` when everything fits, else the deepest history
//! that does (down to plain Jacobi, no history), with a warning. Only a
//! budget that cannot hold the solve with no history at all is refused.

use crate::ccsd_closed_shell::{
    diis_jacobi_step, ladder_budget_bytes, note_auto_fallback, resolve_ladder, LadderChoice,
    LadderRoute,
};
use crate::linlccd::{LadderVariant, LinLccdShape};
use crate::linlccd_hh_direct::{self as hh_direct, pair_energy};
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
    packed_dense_ladder, packed_ladder_scratch_elems, packed_vacbd, packed_w_elems,
    ri_ladder_contract_bare, ri_panel_elems,
};
use ferric_tensors::store::{decide_all_with, StoragePolicy, VecHistory};
use ferric_tensors::{einsum, einsum_dyn_into, permute_to_owned, Axis};
use ndarray::{ArrayD, IxDyn};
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
    /// The plan; `check()` / `commit()` it before use.
    pub plan: MemoryPlan,
}

/// The setup stage of `Full`: the AO tensor and the dressed blocks built from
/// it, before the seven `o^2v^2` arrays of the solve exist. `B_vv` outlives the
/// setup as the RI route's ladder operand, a resident of the plan, so only its
/// MO chunk counts here on that route.
fn ao_setup(shape: LinLccdShape, pp_route: Option<LadderRoute>) -> AoSetup<'static> {
    let LinLccdShape {
        no, nv, nbas, naux, ..
    } = shape;
    let vv = nv.saturating_pow(2);
    let width = no.saturating_mul(no.saturating_add(nv)).saturating_add(vv);
    let resident = match pp_route {
        Some(LadderRoute::Ri { .. }) => naux.saturating_mul(vv),
        _ => 0,
    };
    AoSetup {
        label: "setup: eri3_ao (P|mn) + dressed B_ov/B_oo/B_vv blocks",
        naux,
        nao: nbas,
        beside: dressed_setup_elems(naux, width).saturating_sub(resident),
        later: solve_elems(no, nv),
    }
}

/// f64 of the solve's `(ia|jb)`, `D`, `T`, `R` and DIIS columns.
fn solve_elems(no: usize, nv: usize) -> usize {
    let oovv = no.saturating_pow(2).saturating_mul(nv.saturating_pow(2));
    oovv.saturating_mul(7)
}

/// The whole-run memory plan of closed-shell RI LinLCCD for one pp route and
/// DIIS depth (see the module notes for what each term is). `Hh` and
/// `DriversOnly` have neither: theirs is the plan of the direct solve.
pub fn cs_linlccd_memory_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    pp_route: Option<LadderRoute>,
    diis_subspace: usize,
    budget_bytes: usize,
) -> MemoryPlan {
    if !variant.needs_vvvv() {
        return hh_direct::memory_plan(shape, variant, budget_bytes).0;
    }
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
            variant.as_str()
        ),
    );
    let oovv = no.saturating_pow(2).saturating_mul(nv.saturating_pow(2));
    let b_ov = naux.saturating_mul(no).saturating_mul(nv);
    let b_vv = naux.saturating_mul(nv.saturating_pow(2));
    ao_setup(shape, pp_route).reserve_dense(&mut plan);
    plan.reserve(
        "(ia|jb) GEMM image + B_ov",
        oovv.saturating_add(b_ov),
        Lifetime::Transient,
    );
    plan.reserve(
        "(ia|jb), D, T, R + DIIS value/error/extrapolant (7 x o^2v^2)",
        solve_elems(no, nv),
        Lifetime::Resident,
    );
    plan.reserve(
        "hh operand (ik|jl) at [(ij),(kl)]",
        no.saturating_pow(4),
        Lifetime::Resident,
    );
    match pp_route {
        Some(LadderRoute::Dense) => {
            plan.reserve(
                "packed (ac|bd) ladder rows (C+|C-, pairs a<=b)",
                packed_w_elems(nv),
                Lifetime::Resident,
            );
            plan.reserve(
                "B_vv while the packed ladder rows are formed (before D, T, R, DIIS)",
                b_vv.saturating_sub(oovv.saturating_mul(6)),
                Lifetime::Transient,
            );
            plan.reserve(
                "dense pp ladder scratch (packed tau+-/Z+-, Z)",
                packed_ladder_scratch_elems(no, nv).saturating_add(oovv),
                Lifetime::Transient,
            );
        }
        Some(LadderRoute::Ri { block }) => {
            plan.reserve("B_vv (RI pp ladder operand)", b_vv, Lifetime::Resident);
            plan.reserve(
                "RI pp ladder scratch (panel, packed tau+-/Z+-, Z)",
                ri_panel_elems(nv, block)
                    .saturating_add(packed_ladder_scratch_elems(no, nv))
                    .saturating_add(oovv),
                Lifetime::Transient,
            );
        }
        None => {}
    }
    if diis_subspace > 0 {
        plan.reserve(
            crate::DIIS_LABEL,
            crate::diis_history_elems(oovv, diis_subspace),
            Lifetime::Resident,
        );
    }
    plan
}

/// Resolve the pp route (`CcConfig::ladder`, as closed-shell CCSD resolves
/// it) and the DIIS depth for `shape` under `budget_bytes`, deepest history
/// first: the requested depth with the best route that fits it, then one
/// less, down to 0 (plain Jacobi). Returns the first that passes `check()`
/// or fits with its DIIS history on scratch disk, or the depth-0 plan, whose
/// `check()` then refuses naming the terms. Unless the storage policy is
/// `memory`, the AO tensor of the setup may leave memory too: the route and
/// the depth are chosen with one row of it, and it then takes what they leave
/// the setup ([`AoSetup::decide`]).
pub fn cs_linlccd_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    cfg: &CcConfig,
    budget_bytes: usize,
) -> Result<CsLinLccdPlan, FerricError> {
    if !variant.needs_vvvv() {
        let (mut plan, rows) = hh_direct::memory_plan(shape, variant, budget_bytes);
        let ao = hh_direct::ao_setup(shape, variant, rows).decide(&mut plan)?;
        return Ok(CsLinLccdPlan {
            pp_route: None,
            diis_subspace: 0,
            panel_virtuals: rows,
            ao,
            plan,
        });
    }
    let requested = shape.diis_subspace.max(1);
    let policy = ferric_tensors::store::storage_policy()?;
    // The plan with the AO tensor at its least.
    let least = |route: Option<LadderRoute>, n: usize| {
        let mut p = cs_linlccd_memory_plan(shape, variant, route, n, budget_bytes);
        if policy != StoragePolicy::Memory {
            ao_setup(shape, route).reserve(&mut p, shape.nbas.saturating_pow(2));
        }
        p
    };
    let with_ao = |mut choice: CsLinLccdPlan| -> Result<CsLinLccdPlan, FerricError> {
        choice.ao = ao_setup(shape, choice.pp_route).decide(&mut choice.plan)?;
        Ok(choice)
    };
    let mut last = None;
    for n in (0..=requested).rev() {
        let LadderChoice { route, plan } = resolve_ladder(shape.nv, cfg, &|route, label| {
            let p = least(Some(route), n);
            match label {
                Some(l) => relabel(p, l),
                None => p,
            }
        })?;
        let choice = CsLinLccdPlan {
            pp_route: Some(route),
            diis_subspace: n,
            panel_virtuals: shape.nv,
            ao: AoTier::Dense,
            plan,
        };
        if choice.plan.check().is_ok() {
            return with_ao(choice);
        }
        if n > 0 && policy != StoragePolicy::Memory {
            // Before shrinking the history, try this depth with it on scratch
            // disk (same bits; `crate::plan_diis` makes the same decision on
            // the returned plan).
            let mut trial = choice.plan.clone();
            let oovv = shape.no.pow(2) * shape.nv.pow(2);
            let want = VecHistory::want(crate::DIIS_LABEL, n, oovv, 2);
            let free =
                ferric_tensors::store::scratch::free_bytes(&ferric_tensors::store::scratch_dir());
            if decide_all_with(
                &mut trial,
                &[want],
                StoragePolicy::Auto,
                free,
                &mut |_, _| {},
            )
            .is_ok()
            {
                return with_ao(CsLinLccdPlan {
                    plan: trial,
                    ..choice
                });
            }
        }
        last = Some(choice);
    }
    with_ao(last.expect("the depth loop runs at least once"))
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
        mut plan,
    } = cs_linlccd_plan(shape, variant, cfg, budget)?;
    if let Some(route) = pp_route {
        let dense = cs_linlccd_memory_plan(
            shape,
            variant,
            Some(LadderRoute::Dense),
            diis_subspace,
            budget,
        );
        note_auto_fallback(
            "closed-shell LinLCCD",
            cfg.ladder,
            route,
            dense.peak_bytes(),
            budget,
        );
    }
    let requested = cfg.diis_subspace.max(1);
    if let Some(pool) = &pool {
        plan = plan.with_pool(pool);
    }
    let mut diis = match diis_subspace {
        0 => None,
        n => Some(crate::plan_diis(
            &mut plan,
            crate::DIIS_LABEL,
            no * no * nv * nv,
            n,
        )?),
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

    // (ia|jb) at [i,j,a,b]: the GEMM image at [i,a,j,b], then one gather.
    let v = {
        let g: ArrayD<f64> = einsum!("Pia,Pjb->iajb", &b_ov, &b_ov);
        permute_to_owned(g.view().permuted_axes(IxDyn(&IAJB_TO_IJAB)))
    };
    drop(b_ov);
    // W[i,j,k,l] = (ik|jl): R[(ij),(ab)] += W[(ij),(kl)] T[(kl),(ab)].
    let w_hh: Option<ArrayD<f64>> = b_oo.map(|b| {
        let g: ArrayD<f64> = einsum!("Pik,Pjl->ikjl", &b, &b);
        permute_to_owned(g.view().permuted_axes(IxDyn(&IAJB_TO_IJAB)))
    });
    let pp = match (pp_route, b_vv) {
        (Some(LadderRoute::Dense), Some(b)) => Some(PpOperand::Packed(packed_vacbd(&b)?)),
        (Some(LadderRoute::Ri { block }), Some(b)) => Some(PpOperand::Ri {
            b_vv: b.into_inner(),
            block,
        }),
        _ => None,
    };
    ferric_core::memory::warn_if_rss_over(
        "closed-shell LinLCCD operands built",
        plan.budget_bytes(),
        1.1,
    );

    let d = denominators(&eo, &ev);

    // MP2 guess T = (ia|jb)/D.
    let mut t = &v / &d;
    let mut e_old = 0.0;
    for iter in 0..cfg.max_iter {
        let e_corr = cs_energy(&v, &t);
        if iter > 0 && (e_corr - e_old).abs() < cfg.energy_conv {
            return Ok(CcResult {
                correlation_energy: e_corr,
                t1: None,
                t2: t
                    .into_dimensionality::<ndarray::Ix4>()
                    .map_err(|e| FerricError::General(format!("LinLCCD t2 shape: {e}")))?,
                ladder_route: pp_route,
            });
        }
        e_old = e_corr;

        let r = residual(&v, &t, w_hh.as_ref(), pp.as_ref())?;
        t = match diis.as_mut() {
            Some(diis) => diis_jacobi_step(diis, &[(&r, &d, &t)])?
                .pop()
                .expect("one part in, one out"),
            None => &r / &d,
        };
    }
    Err(FerricError::Convergence(format!(
        "closed-shell LinLCCD {} did not converge in {} iterations",
        variant.as_str(),
        cfg.max_iter
    )))
}

/// The loop-invariant pp-ladder operand of the resolved route.
enum PpOperand {
    /// Dense route: the pair-packed `(ac|bd)` rows ([`packed_vacbd`]).
    Packed(ndarray::Array2<f64>),
    /// RI route: `B_vv` and the panel width.
    Ri { b_vv: ArrayD<f64>, block: usize },
}

/// The non-Fock residual `R = (ia|jb) + Σ_kl (ik|jl) T_kl + Σ_cd (ac|bd) T^cd`
/// at `[i,j,a,b]`, so that the Jacobi update is `T ← R / D`.
fn residual(
    v: &ArrayD<f64>,
    t: &ArrayD<f64>,
    w_hh: Option<&ArrayD<f64>>,
    pp: Option<&PpOperand>,
) -> Result<ArrayD<f64>, FerricError> {
    let (no, nv) = (t.shape()[0], t.shape()[2]);
    let mut r = v.clone();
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
        Some(PpOperand::Packed(c)) => r += &packed_dense_ladder(c, t, None)?,
        Some(PpOperand::Ri { b_vv, block }) => r += &ri_ladder_contract_bare(b_vv, t, *block)?,
        None => {}
    }
    Ok(r)
}

/// `D_ijab = ε_i + ε_j − ε_a − ε_b` at `[i,j,a,b]`.
fn denominators(eo: &[f64], ev: &[f64]) -> ArrayD<f64> {
    let (no, nv) = (eo.len(), ev.len());
    let mut d = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
    if nv == 0 {
        return d;
    }
    d.as_slice_mut()
        .expect("fresh")
        .par_chunks_mut(nv * nv)
        .enumerate()
        .for_each(|(ij, slab)| {
            let eij = eo[ij / no] + eo[ij % no];
            for (a, row) in slab.chunks_exact_mut(nv).enumerate() {
                for (b, x) in row.iter_mut().enumerate() {
                    *x = eij - ev[a] - ev[b];
                }
            }
        });
    d
}

/// `E = Σ_ijab (ia|jb) (2 T_ij^ab − T_ij^ba)` for amplitudes with the pair
/// symmetry `T_ij^ab = T_ji^ba` (`T_ij^ba` is read as `T_ji^ab`), deterministic
/// at any thread count.
pub fn cs_energy(v: &ArrayD<f64>, t: &ArrayD<f64>) -> f64 {
    pair_energy(
        v.as_slice().expect("C-contiguous"),
        t.as_slice().expect("C-contiguous"),
        t.shape()[0],
    )
}
