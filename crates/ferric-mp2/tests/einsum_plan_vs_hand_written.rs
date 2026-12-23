//! The contraction planner (`ferric_tensors::contract::plan`) on the three
//! kernels of the closed-shell third-order residual, against the terms of the
//! hand-written plan (`cs_opmp3_memory_plan`). Where the two hold different
//! amounts, the test states the difference in elements and why.
//!
//! No contraction runs and no molecule is built: shapes only.

use ferric_mp2::opmp3_closed_shell::{cs_opmp3_memory_plan, CsOpmp3Shape};
use ferric_mp2::third_order::Widths;
use ferric_tensors::contract::ladder::{ladder_block_elems, npair, npair_strict, packed_tau_elems};
use ferric_tensors::contract::plan::{plan, ContractPlan, IndexClass, Placement, Placements};
use ferric_tensors::store::Tier;

const NO: usize = 10;
const NV: usize = 40;
const NAUX: usize = 200;
const OOVV: usize = NO * NO * NV * NV;
const OVV: usize = NO * NV * NV;

/// The elements of the hand-written plan's term whose label starts with
/// `stage`, at `widths`, with the stores at `tiers` (none: in memory).
fn by_hand(stage: &str, widths: Widths, tiers: &[Tier]) -> usize {
    let (plan, _) = cs_opmp3_memory_plan(shape(), widths, usize::MAX, tiers);
    let term = plan
        .reservations()
        .iter()
        .find(|r| r.label.starts_with(stage));
    term.unwrap_or_else(|| panic!("no term {stage:?}")).elems
}

fn shape() -> CsOpmp3Shape {
    CsOpmp3Shape {
        no: NO,
        nv: NV,
        nbas: NO + NV,
        naux: NAUX,
    }
}

/// `spec` with the first operand twice, as the RI factor it is.
fn planned(
    spec: &str,
    shapes: [&[usize]; 3],
    factor: Placement,
    output: Placement,
    elems: usize,
) -> ContractPlan {
    let placements = Placements {
        operands: vec![factor, Placement::SameAs(0), Placement::Memory],
        output,
    };
    plan(spec, &shapes, &placements, elems * 8).unwrap()
}

fn transient(p: &ContractPlan) -> usize {
    p.steps.iter().map(|s| s.transient_elems).max().unwrap()
}

fn resident(p: &ContractPlan) -> usize {
    p.resident.iter().map(|r| r.1).sum()
}

const VV: [usize; 3] = [NAUX, NV, NV];
const T: [usize; 4] = [NO, NO, NV, NV];

fn ladder_with(factor: Placement, elems: usize) -> ContractPlan {
    let shapes: [&[usize]; 3] = [&VV, &VV, &T];
    planned(
        "Pac,Pbd,ijcd->ijab",
        shapes,
        factor,
        Placement::Memory,
        elems,
    )
}

fn plan_ladder(elems: usize) -> ContractPlan {
    ladder_with(Placement::Memory, elems)
}

/// RI pp ladder. The planner splits `a` around both steps, as the hand-written
/// loop does. At the same `a` width it holds:
///
/// - more: the whole `b` range (the packed panel has only `b >= a`), and a
///   gathered copy of the panel, because `[a][c][b][d]` cannot be read as
///   `(ab|cd)` in place while the packed one is rewritten in place; and the
///   output block for the same extra `b`;
/// - less: the packed `tau+-` and the per-job packing rows.
///
/// So the plain einsum needs less than the packed ladder only for panels of one
/// `a`.
#[test]
fn ladder() {
    let held = NAUX * NV * NV + 2 * OOVV;
    for blk in [1, 2, 4, 10] {
        let need = 2 * blk * NV.pow(3) + NO * NO * blk * NV;
        let p = plan_ladder(held + need);
        let s = p.split.unwrap();
        assert_eq!(
            (s.index, s.class, s.width),
            ('a', IndexClass::FreeRight, blk)
        );
        assert!(p.fits && p.steps.iter().all(|s| s.per_slice));
        assert_eq!((resident(&p), transient(&p)), (held, need));

        let rows: usize = (0..blk).map(|a| NV - a).sum();
        let widths = Widths {
            pp_rows: rows,
            ..Widths::full(shape())
        };
        let hand = by_hand("pp ladder:", widths, &[]);
        let taus = packed_tau_elems(NO, NV);
        let block = ladder_block_elems((NO, NV), rows);
        assert_eq!(hand, taus + block);
        let packing = block - rows * (NV * NV + NO * NO);
        let more = (2 * blk * NV - rows) * NV * NV + (blk * NV - rows) * NO * NO;
        assert_eq!(need + taus + packing, hand + more);
        assert!(2 * blk * NV >= 2 * rows, "twice the panel at least");
        assert_eq!(need > hand, blk > 1, "{blk}: {need} vs {hand}");
    }

    // Everything in memory: (ac|bd) and its gathered copy.
    let p = plan_ladder(usize::MAX / 8);
    assert!(p.split.is_none());
    assert_eq!(transient(&p), 2 * NV.pow(4));

    // FLOPs: symmetry halves the first step and quarters the second.
    let w = (2 * NAUX * NV * NV * npair(NV)) as f64;
    let packed = npair(NO) * npair(NV) + npair_strict(NO) * npair_strict(NV);
    let z = (2 * npair(NV) * packed) as f64;
    let (w, z) = (p.steps[0].flops / w, p.steps[1].flops / z);
    assert!(
        (1.9..2.0).contains(&w) && (3.5..4.0).contains(&z),
        "{w} {z}"
    );
}

/// With `B_vv` on disk in panels of `P` the planner still splits `a`, and
/// streams `P` inside each slice: one pass over `B_vv` per slice and two
/// panels held, which is how the hand-written ladder reads it. Splitting `P`
/// instead would read it once but leaves `(ac|bd)` whole.
#[test]
fn ladder_on_disk() {
    let panels = Placement::Panels {
        index: 'P',
        rows: 64,
        tier: Tier::Disk,
    };
    let held = 2 * 64 * NV * NV + 2 * OOVV;
    let p = ladder_with(panels, held + 2 * 4 * NV.pow(3) + NO * NO * 4 * NV);
    let s = p.split.unwrap();
    assert_eq!((s.index, s.width, s.slices), ('a', 4, 10));
    assert_eq!(p.steps[0].stream, Some(('P', 64)));
    assert_eq!(resident(&p), held);
    assert_eq!(p.bytes_read, (8 * NAUX * NV * NV * 10) as u64);
}

/// hh ladder. With the residual whole the two agree exactly: `(ik|jl)` as the
/// GEMM leaves it and its copy at `[(ij),(kl)]`. With the residual on disk in
/// panels of `i`, the planner slices `(ik|jl)` too, where the hand-written loop
/// forms all of it again for each panel: `2 no^3 (no - w)` fewer elements.
#[test]
fn hole_ladder() {
    let oo = [NAUX, NO, NO];
    let shapes: [&[usize]; 3] = [&oo, &oo, &T];
    let hole = |output, elems| {
        planned(
            "Pik,Pjl,klab->ijab",
            shapes,
            Placement::Memory,
            output,
            elems,
        )
    };
    let stage = "R panel + hh ladder";
    let p = hole(Placement::Memory, usize::MAX / 8);
    assert!(p.split.is_none());
    assert_eq!(transient(&p), by_hand(stage, Widths::full(shape()), &[]));
    assert_eq!(transient(&p), 2 * NO.pow(4));

    let w = 2;
    let held = NAUX * NO * NO + OOVV;
    let r = Placement::Panels {
        index: 'i',
        rows: 1,
        tier: Tier::Disk,
    };
    let p = hole(r, held + w * OVV + 2 * w * NO.pow(3));
    let s = p.split.unwrap();
    assert_eq!((s.index, s.width), ('i', w));
    let widths = Widths {
        r_occ: w,
        ..Widths::full(shape())
    };
    let hand = by_hand(stage, widths, &[Tier::Disk, Tier::Disk, Tier::Disk]);
    // Beside the integrals and T1: the R panel is resident in the plan.
    let ours = resident(&p) - held + transient(&p);
    assert_eq!(hand - ours, 2 * NO.pow(3) * (NO - w));
}

/// One ring, `sum_kc T_ikac (kc|jb)`. The hand-written loop forms `J_k` in
/// blocks of `k` (here all 10 at once, whatever batch is asked for) and, as a
/// last resort, one `k` at a time. The planner may not cut the contracted `k`
/// that way: slices of `k` must be whole
/// 128-blocks of the `(k, c)` sum, at 40 virtuals 16 `k` at a time, and there
/// are only 10. What is left is a free index, and then one of `(kc|jb)` and the
/// gathered `T` stays whole, so its smallest plan holds `no^2 nv^2` where the
/// hand-written stage holds `6 no nv^2 + 2 nv^2` (and that for all three rings:
/// three kernels, two images, one J batch, two T slabs).
#[test]
fn ring() {
    let ov = [NAUX, NO, NV];
    let shapes: [&[usize]; 3] = [&ov, &ov, &T];
    let ring = |elems| {
        let m = Placement::Memory;
        planned("Pkc,Pjb,ikac->iajb", shapes, m, m, elems)
    };
    let held = NAUX * NO * NV + 2 * OOVV;
    let whole = ring(usize::MAX / 8);
    assert_eq!((resident(&whole), transient(&whole)), (held, 2 * OOVV));

    let one_k = Widths {
        k_batch: 1,
        ..Widths::full(shape())
    };
    let block = by_hand("R panel + rings", one_k, &[]);
    assert_eq!(block, (5 + NO) * OVV + 2 * NV * NV);
    let narrowest = Widths {
        k_block: 1,
        ..one_k
    };
    let hand = by_hand("R panel + rings", narrowest, &[]);
    assert_eq!(hand, 6 * OVV + 2 * NV * NV);
    for x in 0..=20 {
        let p = ring(held + x * OVV);
        assert!(p.split.is_none_or(|s| s.class != IndexClass::Contracted));
    }
    let least = ring(0);
    assert!(!least.fits);
    // (kc|jb) whole; the T slice of one `a` gathered; the output block.
    assert_eq!(transient(&least), OOVV + 2 * NO * NO * NV);
    assert!(transient(&least) > hand);
}
