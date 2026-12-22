//! MWE: the closed-shell CCSD plan charges each ladder route for what that
//! route allocates, and sizes the RI block from the same plan.
//!
//! # Why this tests the plan and not a CCSD run
//!
//! Same trap as `mwe_ccsd_charges_both_vvvv_blocks.rs`: at any shape small
//! enough to execute, `eri3_ao` sets every accept/refuse threshold and the
//! `nv⁴` and ladder-scratch terms are inert. So the arithmetic is exercised
//! through `cs_ccsd_memory_plan` (every tensor in memory) and `plan_ladder`
//! (the DIIS history, `ovvv` and the AO tensor free to leave it) at a
//! production shape.

use ferric_cc::ccsd_closed_shell::{cs_ccsd_memory_plan, plan_ladder, CsCcsdShape, LadderRoute};
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_tensors::contract::ladder::ri_ladder_undressed_scratch_elems;

/// benzene/aug-cc-pVTZ-scale, the fixture the spin-orbital plan test uses.
const NO: usize = 21;
const NV: usize = 393;
const NBAS: usize = 414;
const NAUX: usize = 1512;
const F64: usize = 8;

fn shape(diis_subspace: usize) -> CsCcsdShape {
    CsCcsdShape {
        no: NO,
        nv: NV,
        nbas: NBAS,
        naux: NAUX,
        diis_subspace,
    }
}

fn nv4_bytes() -> usize {
    NV.pow(4) * F64
}

/// Smallest budget `ok` accepts, by bisection.
fn smallest(ok: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0usize, usize::MAX / 4);
    assert!(ok(hi), "fixture is broken: an enormous budget was refused");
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

/// Smallest budget a route's all-in-memory plan accepts.
fn smallest_accepted(route: LadderRoute, diis_subspace: usize) -> usize {
    smallest(|b| {
        cs_ccsd_memory_plan(shape(diis_subspace), route, b)
            .check()
            .is_ok()
    })
}

/// Smallest budget `ladder` runs at with the store tensors free to move.
fn floor(ladder: CcsdLadder) -> usize {
    smallest(|b| {
        let c = plan_ladder(shape(6), &cfg(ladder), b).unwrap();
        c.plan.check().is_ok()
    })
}

/// Elements of the one reservation whose label contains `what`.
fn charged(plan: &MemoryPlan, what: &str) -> usize {
    let hits: Vec<_> = plan
        .reservations()
        .iter()
        .filter(|r| r.label.contains(what))
        .collect();
    assert_eq!(hits.len(), 1, "{what}: {hits:?}");
    hits[0].elems
}

fn in_memory(route: LadderRoute) -> MemoryPlan {
    cs_ccsd_memory_plan(shape(6), route, usize::MAX / 4)
}

fn cfg(ladder: CcsdLadder) -> CcConfig {
    CcConfig {
        ladder,
        ..Default::default()
    }
}

/// Packed `(ac|bd)` block: `nv(nv+1)/2` pair rows of `nv²` (`contract::ladder::packed_w_elems`).
fn packed_w_bytes() -> usize {
    NV * (NV + 1) / 2 * NV * NV * F64
}

/// The dense route's per-call ladder scratch: `Y` and its reorder
/// `2·no³·nv`, `x1` and the result `2·no²·nv²`, and the packed `τ±`/`Z±`.
fn dense_scratch_elems() -> usize {
    2 * NO.pow(3) * NV + 2 * NO * NO * NV * NV + packed_scratch_elems()
}

/// `τ⁺`, `τ⁻`, `Z⁺`, `Z⁻` of the pair-packed ladder (`contract::ladder::packed_ladder_scratch_elems`).
fn packed_scratch_elems() -> usize {
    let (po, pom) = (NO * (NO + 1) / 2, NO * (NO - 1) / 2);
    let (pv, pvm) = (NV * (NV + 1) / 2, NV * (NV - 1) / 2);
    po * pv + pom * pvm + pv * (po + pom)
}

/// CONTRACT 1: the dense route charges the resident packed `(ac|bd)` block
/// (about half an `nv⁴`), and no longer a second, setup-time `nv⁴` block: the
/// packed block is built one `a` at a time from `b_vv` (2026-12-05).
#[test]
fn dense_route_charges_the_packed_ladder_block() {
    let t = smallest_accepted(LadderRoute::Dense, 6);
    assert!(
        t >= packed_w_bytes(),
        "dense plan accepts {t} bytes but the packed (ac|bd) block alone is {}",
        packed_w_bytes()
    );
    assert!(
        t < nv4_bytes(),
        "dense plan needs {t} bytes, at or above a full nv^4 block ({}): the \
         packed block is about half of one",
        nv4_bytes()
    );
}

/// CONTRACT 2: the RI route charges NO `nv⁴`-class block at narrow widths:
/// at `blk = 1` it needs less than one `nv⁴` block and less than the dense
/// route.
#[test]
fn ri_route_charges_no_nv4_block() {
    let narrow = smallest_accepted(LadderRoute::Ri { block: 1 }, 6);
    let dense = smallest_accepted(LadderRoute::Dense, 6);
    assert!(
        narrow < nv4_bytes(),
        "RI at blk=1 demands {narrow} bytes, at or above one nv^4 block ({})",
        nv4_bytes()
    );
    assert!(
        narrow < dense,
        "RI at blk=1 ({narrow}) must undercut dense ({dense})"
    );
}

/// CONTRACT 3: each route's ladder scratch is charged in full, term by term,
/// and neither charges an `naux·nv²` transient or an `ovvv` reorder.
#[test]
fn ladder_scratch_terms_are_charged_exactly() {
    assert_eq!(
        charged(&in_memory(LadderRoute::Dense), "dense ladder scratch"),
        dense_scratch_elems()
    );
    let (po, pom) = (NO * (NO + 1) / 2, NO * (NO - 1) / 2);
    let (pv, pvm) = (NV * (NV + 1) / 2, NV * (NV - 1) / 2);
    let packed_tau = po * pv + pom * pvm;
    for blk in [1usize, 7, NV] {
        // Pair rows (a, b >= a) of the first block.
        let rows: usize = (0..blk).map(|a| NV - a).sum();
        // A block is a fixed number of pairs, so the last ones, whose `a` have
        // the fewest, touch the most `a`: k + 1 of them at k(k + 1)/2 >= rows.
        let k = (0..NV).find(|k| k * (k + 1) / 2 >= rows).unwrap_or(NV);
        let packing = (16 + (k + 1).min(NV)) * NV * NV;
        let block = rows * NV * NV + rows * (po + pom) + packing;
        let tau_copy = NO * NO * NV * NV;
        let want = packed_tau + block.max(tau_copy) + 2 * NO.pow(3) * NV;
        assert_eq!(
            charged(
                &in_memory(LadderRoute::Ri { block: blk }),
                "RI ladder scratch"
            ),
            want,
            "blk={blk}"
        );
    }
}

/// CONTRACT 3b: one `ovvv`, whole, when everything is in memory: no operand
/// layout of that size beside it on either route.
#[test]
fn ovvv_is_charged_once() {
    for route in [LadderRoute::Dense, LadderRoute::Ri { block: 1 }] {
        assert_eq!(charged(&in_memory(route), "ovvv"), NO * NV.pow(3));
    }
}

/// CONTRACT 4: `plan_ladder` sizes the RI block from the plan: the plan it
/// returns fits, and with the scratch of one more row of width it would not.
#[test]
fn ri_block_width_is_the_widest_the_plan_fits() {
    let ri_floor = floor(CcsdLadder::Ri);
    let y = 2 * NO.pow(3) * NV;
    let mut widths = Vec::new();
    for budget in [ri_floor, ri_floor * 2, ri_floor * 4, ri_floor * 8] {
        let c = plan_ladder(shape(6), &cfg(CcsdLadder::Ri), budget).unwrap();
        let LadderRoute::Ri { block } = c.route else {
            panic!("{:?}", c.route)
        };
        c.plan.check().unwrap();
        let held: usize = c
            .plan
            .reservations()
            .iter()
            .filter(|r| r.lifetime != Lifetime::Transient)
            .map(|r| r.bytes())
            .sum();
        if block < NV {
            let wider = (ri_ladder_undressed_scratch_elems(NO, NV, block + 1) + y) * F64;
            assert!(
                held + wider > budget,
                "budget {budget}: block {block} could grow"
            );
        }
        widths.push(block);
    }
    assert!(widths[3] > widths[0], "vacuous: {widths:?}");
    let c = plan_ladder(shape(6), &cfg(CcsdLadder::Ri), ri_floor - 1).unwrap();
    assert!(
        c.plan.check().is_err(),
        "below its floor the RI plan must refuse, not run at an unaffordable width"
    );
}

/// CONTRACT 5: Auto takes Dense exactly when the dense route fits with the
/// store tensors free to move, RI just below that, and RI's refusal when
/// nothing fits.
#[test]
fn auto_switches_at_the_dense_threshold() {
    let dense = floor(CcsdLadder::Dense);
    assert!(dense < smallest_accepted(LadderRoute::Dense, 6));
    let auto = |b| plan_ladder(shape(6), &cfg(CcsdLadder::Auto), b).unwrap();
    assert_eq!(auto(dense).route, LadderRoute::Dense);
    let below = auto(dense - 1);
    assert!(
        matches!(below.route, LadderRoute::Ri { .. }),
        "just below the dense threshold: {:?}",
        below.route
    );
    assert!(below.plan.check().is_ok());
    let ri_floor = floor(CcsdLadder::Ri);
    assert!(4 * ri_floor < dense, "RI {ri_floor}, dense {dense}");
    let starved = auto(ri_floor - 1);
    assert!(matches!(starved.route, LadderRoute::Ri { block: 1 }));
    let msg = starved.plan.check().unwrap_err().to_string();
    assert!(
        msg.contains("RI ladder scratch") && !msg.contains("vvvv"),
        "{msg}"
    );
}

/// CONTRACT 6: the DIIS ring is charged on the RI route too.
#[test]
fn ri_route_charges_the_diis_history() {
    let r = LadderRoute::Ri { block: 1 };
    assert!(smallest_accepted(r, 12) > smallest_accepted(r, 1));
}

/// CONTRACT 7: a pinned width is validated, never clamped or ignored.
#[test]
fn pinned_block_width_is_validated() {
    let big = usize::MAX / 4;
    let pinned = |ladder, b| {
        plan_ladder(
            shape(6),
            &CcConfig {
                ladder,
                ri_ladder_block: Some(b),
                ..Default::default()
            },
            big,
        )
    };
    assert_eq!(
        pinned(CcsdLadder::Ri, 5).unwrap().route,
        LadderRoute::Ri { block: 5 }
    );
    assert!(pinned(CcsdLadder::Ri, 0).is_err());
    assert!(pinned(CcsdLadder::Ri, NV + 1).is_err());
    assert!(
        pinned(CcsdLadder::Auto, 5).is_err(),
        "Auto may not use the pin"
    );
    assert!(
        pinned(CcsdLadder::Dense, 5).is_err(),
        "Dense never uses the pin"
    );
}

/// CONTRACT 8 (reachability): at this shape the packed block, not `eri3_ao`,
/// sets the dense thresholds above.
#[test]
fn the_packed_block_dominates_eri3_at_this_shape() {
    assert!(packed_w_bytes() > 5 * NAUX * NBAS * NBAS * F64);
}

/// The config spelling is strict.
#[test]
fn ladder_parse_is_strict() {
    for l in [CcsdLadder::Auto, CcsdLadder::Dense, CcsdLadder::Ri] {
        assert_eq!(CcsdLadder::parse_config_str(l.as_str()).unwrap(), l);
    }
    for bad in ["", "Auto", "RI", "direct", "dense "] {
        assert!(CcsdLadder::parse_config_str(bad).is_err(), "{bad:?}");
    }
    assert_eq!(CcsdLadder::default(), CcsdLadder::Auto);
}
