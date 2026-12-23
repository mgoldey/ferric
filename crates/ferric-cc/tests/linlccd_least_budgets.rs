//! The least budgets the directly solved LinLCCD variants plan in, closed and
//! open shell, as they were before the panels could be wide (4427f11dd): the
//! wide panels are a use of spare memory and no run may need more for them.
//!
//! The storage policy is process-global, so everything runs in ONE test.

use ferric_cc::linlccd::{LadderVariant, LinLccdShape};
use ferric_cc::linlccd_closed_shell::cs_linlccd_plan;
use ferric_cc::linlccd_u::{u_linlccd_plan, ULinLccdShape};
use ferric_cc::CcConfig;
use ferric_tensors::store::{set_storage_policy, StoragePolicy};

/// The least number of bytes `fits` holds for.
fn least(fits: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, 1 << 44);
    assert!(fits(high));
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if fits(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    high
}

/// Closed- and open-shell bytes of each policy, variant and shape below, the
/// last fastest. The open shell has one beta electron fewer.
const LEAST: [(usize, usize); 24] = [
    // Auto
    (222336, 351360),
    (39615912, 59083280),
    (245030184, 361923872),
    (6505920000, 9671396168),
    (188736, 296256),
    (38060064, 57030480),
    (243474336, 359871072),
    (6499440000, 9662508480),
    // Disk
    (226944, 355968),
    (39615912, 59083280),
    (245030184, 361923872),
    (6505920000, 9671396168),
    (193344, 300864),
    (38060064, 57030480),
    (243474336, 359871072),
    (6499440000, 9662508480),
    // Recompute
    (222336, 351360),
    (39615912, 59083280),
    (245030184, 361923872),
    (6505920000, 9671396168),
    (188736, 296256),
    (38060064, 57030480),
    (243474336, 359871072),
    (6499440000, 9662508480),
];

#[test]
fn wide_panels_raise_no_least_budget() {
    // Water and benzene in cc-pVDZ, benzene in cc-pVTZ, and a large one.
    let shapes = [(5, 19, 84), (21, 93, 420), (21, 243, 798), (30, 900, 3000)];
    let mut got = Vec::new();
    for policy in [
        StoragePolicy::Auto,
        StoragePolicy::Disk,
        StoragePolicy::Recompute,
    ] {
        set_storage_policy(Some(policy));
        for variant in [LadderVariant::Hh, LadderVariant::DriversOnly] {
            for (no, nv, naux) in shapes {
                let closed = LinLccdShape {
                    no,
                    nv,
                    nbas: no + nv,
                    naux,
                    diis_subspace: 6,
                };
                let open = ULinLccdShape {
                    no: [no, no - 1],
                    nv: [nv, nv + 1],
                    nbas: no + nv,
                    naux,
                    diis_subspace: 6,
                };
                let cfg = CcConfig::default();
                let c = least(|b| {
                    cs_linlccd_plan(closed, variant, &cfg, b).is_ok_and(|p| p.plan.check().is_ok())
                });
                let u = least(|b| u_linlccd_plan(open, variant, b).is_ok());
                got.push((c, u));
            }
        }
    }
    set_storage_policy(None);
    assert_eq!(got, LEAST, "the least budgets moved");
}
