//! What nearby-aux RI-K records when the pool does not hold what its budget
//! allows. One test: it installs the process-global pool.

// Only the builders of it are used here.
#[allow(dead_code)]
mod nearby_support;

use ferric_core::memory::choices;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use nearby_support::*;

/// A pool of the budget itself is short by what the run holds beside the
/// builder, which repeats at that budget: the budget is too small. A larger pool
/// is short by what else holds memory, and a smaller one is the free memory of
/// a run without a set budget (or a pool joined from another run).
#[test]
fn a_pool_of_the_budget_itself_is_not_a_change_by_live_memory() {
    const BUDGET: usize = 64 << 20;
    let s = system(&chain(3));
    let choice = |capacity: usize| {
        let pool = MemoryPool::with_capacity_bytes(capacity);
        install_global(pool.clone());
        let held = pool
            .reserve("the rest of the run", capacity - 1000)
            .unwrap();
        let k = nearby(&s, 1e-5, BUDGET);
        let mut all = choices::snapshot();
        drop((k, held));
        clear_global();
        all.retain(|c| c.site == "nearby-aux RI-K");
        assert_eq!(all.len(), 1, "{all:?}");
        all.remove(0)
    };
    let same = choice(BUDGET);
    assert!(
        same.changed.is_none() && same.narrowed.is_some(),
        "{same:?}"
    );
    for capacity in [2 * BUDGET, BUDGET / 2] {
        let other = choice(capacity);
        assert!(other.changed.is_some(), "{capacity}: {other:?}");
    }
}
