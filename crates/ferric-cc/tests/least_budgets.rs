//! The planners of coupled cluster run in the budgets of the table:
//! the least ones (bytes, to 1 part in 10^6) of the code before the products ran
//! on fixed blocks. A block that a budget does not hold must be halved, never
//! refused. FAILS if a planner's narrowest panel or scratch grows.
//!
//! Shapes only; no integral is computed.

use ferric_cc::adc2::{adc2_plan, Adc2Shape};
use ferric_cc::ccsd_closed_shell::{cs_ccsd_plan, CsCcsdShape};
use ferric_cc::ccsd_t_closed_shell::{cs_t_plan, CsTShape};
use ferric_cc::linlccd::LadderVariant;
use ferric_cc::linlccd_u::{u_linlccd_plan, ULinLccdShape};
use ferric_cc::u_ccsd::{u_ccsd_plan, UCcsdShape};
use ferric_cc::u_ccsd_t::u_ccsd_t_plan;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::FerricError;
use ferric_testkit::tiers::{placed_under, policy_lock, StoragePolicy, Tier};
use StoragePolicy::{Auto, Disk, Recompute};

/// `(method, shape, storage policy, bytes)`.
const LEAST: &[(&str, &str, StoragePolicy, usize)] = &[
    ("adc2", "small", Auto, 4_552_728),
    ("adc2", "mid", Auto, 55_213_920),
    ("adc2", "large", Auto, 2_742_401_024),
    ("adc2", "small", Disk, 4_642_616),
    ("adc2", "mid", Disk, 56_390_048),
    ("adc2", "small", Recompute, 4_552_728),
    ("adc2", "mid", Recompute, 55_213_920),
    ("cs_ccsd", "small", Auto, 10_977_592),
    ("cs_t", "small", Auto, 3_695_400),
    ("cs_ccsd", "mid", Auto, 333_174_016),
    ("cs_t", "mid", Auto, 79_857_408),
    ("cs_ccsd", "large", Auto, 33_592_475_648),
    ("cs_t", "large", Auto, 8_762_540_032),
    ("u_ccsd", "small", Auto, 10_133_256),
    ("u_ccsd_t", "small", Auto, 11_649_072),
    ("u_linlccd", "small", Auto, 6_090_344),
    ("u_ccsd", "mid", Auto, 226_761_600),
    ("u_ccsd_t", "mid", Auto, 159_380_480),
    ("u_linlccd", "mid", Auto, 128_054_656),
    ("u_ccsd", "large", Auto, 70_861_651_968),
    ("u_ccsd_t", "large", Auto, 27_006_173_184),
    ("u_linlccd", "large", Auto, 33_412_448_256),
    ("cs_ccsd", "small", Disk, 11_157_368),
    ("cs_t", "small", Disk, 3_695_400),
    ("cs_ccsd", "mid", Disk, 349_639_936),
    ("cs_t", "mid", Disk, 79_857_408),
    ("u_ccsd", "small", Disk, 10_876_488),
    ("u_ccsd_t", "small", Disk, 11_699_008),
    ("u_linlccd", "small", Disk, 6_484_712),
    ("u_ccsd", "mid", Disk, 233_300_736),
    ("u_ccsd_t", "mid", Disk, 167_984_384),
    ("u_linlccd", "mid", Disk, 130_139_776),
    ("cs_ccsd", "small", Recompute, 10_977_592),
    ("cs_t", "small", Recompute, 5_185_352),
    ("cs_ccsd", "mid", Recompute, 333_174_016),
    ("cs_t", "mid", Recompute, 117_778_368),
    ("u_ccsd", "small", Recompute, 10_133_256),
    ("u_ccsd_t", "small", Recompute, 11_721_776),
    ("u_linlccd", "small", Recompute, 6_090_344),
    ("u_ccsd", "mid", Recompute, 226_761_600),
    ("u_ccsd_t", "mid", Recompute, 159_380_480),
    ("u_linlccd", "mid", Recompute, 128_054_656),
];

/// `(no, nv, nbas, naux)`.
fn closed(size: &str) -> (usize, usize, usize, usize) {
    match size {
        "small" => (4, 53, 58, 141),
        "mid" => (15, 99, 114, 420),
        _ => (40, 400, 440, 1500),
    }
}

fn open(size: &str) -> UCcsdShape {
    let (no, nv, nbas, naux) = match size {
        "small" => ([4, 3], [39, 40], 44, 111),
        "mid" => ([9, 8], [90, 91], 101, 300),
        _ => ([40, 39], [400, 401], 440, 1500),
    };
    UCcsdShape {
        no,
        nv,
        nbas,
        naux,
        diis_subspace: 6,
    }
}

fn cs_ccsd_shape(size: &str) -> CsCcsdShape {
    let (no, nv, nbas, naux) = closed(size);
    CsCcsdShape {
        no,
        nv,
        nbas,
        naux,
        diis_subspace: 6,
    }
}

fn ri_block_1() -> CcConfig {
    CcConfig {
        ladder: CcsdLadder::Ri,
        ri_ladder_block: Some(1),
        ..Default::default()
    }
}

fn plan(method: &str, size: &str, budget: usize) -> Result<(), FerricError> {
    let (no, nv, nbas, naux) = closed(size);
    let u = open(size);
    match method {
        "adc2" => {
            let shape = Adc2Shape {
                no,
                nv,
                nbas,
                naux,
                max_space: 50,
            };
            adc2_plan(shape, budget).map(|_| ())
        }
        "cs_ccsd" => cs_ccsd_plan(cs_ccsd_shape(size), &ri_block_1(), budget).map(|_| ()),
        "cs_t" => cs_t_plan(CsTShape { no, nv, nbas, naux }, budget).map(|_| ()),
        "u_ccsd" => u_ccsd_plan(u, budget).map(|_| ()),
        "u_ccsd_t" => u_ccsd_t_plan(u, budget).map(|_| ()),
        "u_linlccd" => {
            let shape = ULinLccdShape {
                no: u.no,
                nv: u.nv,
                nbas: u.nbas,
                naux: u.naux,
                diis_subspace: u.diis_subspace,
            };
            u_linlccd_plan(shape, LadderVariant::Full, budget).map(|_| ())
        }
        _ => panic!("{method}"),
    }
}

#[test]
fn no_least_budget_rises() {
    let _lock = policy_lock();
    let refused: Vec<_> = LEAST
        .iter()
        .filter_map(|&(method, size, policy, budget)| {
            let r = placed_under(policy, || plan(method, size, budget)).0;
            r.err()
                .map(|e| format!("{method} {size} {policy:?} {budget} B: {e}"))
        })
        .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// The panel rows of the narrow `(kd|ac)` and ladder panels are those of the
/// budget, whichever tier holds them, and the narrowest cut their blocks.
#[test]
fn halved_panels_do_not_follow_the_tier() {
    let _lock = policy_lock();
    let mut halved = false;
    for budget in (0..12).map(|k| 11_200_000 + k * 400_000) {
        let rows = [Disk, Recompute].map(|policy| {
            let p = || cs_ccsd_plan(cs_ccsd_shape("small"), &ri_block_1(), budget);
            placed_under(policy, p).0.unwrap().ovvv.panel_rows
        });
        assert_eq!(rows[0], rows[1], "{budget} B");
        // One block is 32 rows at 4 occupied orbitals.
        halved |= rows[0] < 32;
        let rows = [Disk, Recompute].map(|policy| {
            let p = placed_under(policy, || u_ccsd_plan(open("small"), budget)).0;
            let p = p.unwrap();
            (p.ovvv.map(|r| r.panel_rows), p.vvvv.map(|r| r.panel_rows))
        });
        assert_eq!(rows[0], rows[1], "{budget} B");
    }
    assert!(halved, "vacuous: no budget halves a block");
}

/// Vinyl/cc-pVDZ (frozen core 2) and OH/cc-pVTZ (frozen core 1) in 20 MB: the
/// ladder is recomputed and a `(kd|ac)` block leaves memory. FAILS if a
/// `(kd|ac)` panel has to be a whole block of its GEMMs (32 of 35 virtuals).
#[test]
fn small_radicals_plan_in_20_mb() {
    let _lock = policy_lock();
    for (no, nv, nbas, naux) in [([6, 5], [35, 36], 43, 154), ([4, 3], [39, 40], 44, 111)] {
        let shape = UCcsdShape {
            no,
            nv,
            nbas,
            naux,
            diis_subspace: 6,
        };
        let p = placed_under(Auto, || u_ccsd_plan(shape, 20_000_000)).0;
        let p = p.unwrap();
        assert!(p.vvvv.iter().any(|r| r.tier == Tier::Recompute), "{p:?}");
        assert!(p.ovvv.iter().any(|r| r.tier != Tier::Memory), "{p:?}");
    }
}
