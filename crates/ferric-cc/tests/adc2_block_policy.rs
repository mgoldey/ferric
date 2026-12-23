//! The orbital block of an ADC(2) run, which can move its last digits, is the
//! same with the storage forced to disk, forced to recompute and left free.
//! One test, because the storage policy is global to the process.

use ferric_cc::adc2::{adc2_plan, Adc2Shape};
use ferric_tensors::store::{set_storage_policy, StoragePolicy};

/// Catches: a block chosen at the cost of the tier the policy allows. A disk
/// panel is charged twice, so just below the budget where a block fits on disk a
/// recompute run would keep it and a disk run would halve it.
#[test]
fn the_orbital_block_of_a_budget_does_not_follow_the_storage_policy() {
    // (no, nv, nbas, naux, max_space)
    let shapes = [
        (20, 32, 52, 336, 4),
        (5, 8, 13, 84, 50),
        (30, 60, 95, 480, 20),
    ];
    for (no, nv, nbas, naux, max_space) in shapes {
        let shape = Adc2Shape {
            no,
            nv,
            nbas,
            naux,
            max_space,
        };
        let at = |policy, budget| {
            set_storage_policy(Some(policy));
            adc2_plan(shape, budget)
        };
        let mut budget = 1usize << 40;
        let mut blocks = Vec::new();
        // Down to the least budget of a disk run: below it only recompute runs.
        while let Ok(disk) = at(StoragePolicy::Disk, budget) {
            for policy in [StoragePolicy::Recompute, StoragePolicy::Auto] {
                let other = at(policy, budget).unwrap();
                assert_eq!(
                    disk.block, other.block,
                    "{shape:?} at {budget} B, {policy:?}"
                );
            }
            if blocks.last() != Some(&disk.block) {
                blocks.push(disk.block);
            }
            budget -= budget / 200;
        }
        assert_eq!(blocks.last(), Some(&1), "vacuous: {shape:?} {blocks:?}");
        assert!(blocks.len() > 1, "vacuous: {shape:?} {blocks:?}");
        // A recompute run goes on below it, at one orbital.
        let below = at(StoragePolicy::Recompute, budget).map(|p| p.block);
        assert!(!matches!(below, Ok(b) if b != 1), "{shape:?}: {below:?}");
    }
    set_storage_policy(None);
}
