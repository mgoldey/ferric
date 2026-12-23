//! The heap of a nearby-aux K build against what the pool had free for it. One
//! test: it installs the process-global pool and counts every allocation.

// Not every builder of it is used here.
#[allow(dead_code)]
mod nearby_support;

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_testkit::heap::{peak_of, Counting};
use nearby_support::*;

#[global_allocator]
static HEAP: Counting = Counting;

/// What a build holds that is charged to nobody: the plan's lists, `P`, engines.
const REST: usize = 4 << 20;

/// Kept integrals and factors would take every byte the pool has free. The
/// scratch of the groups, the metrics of the factors and all integrals one
/// group reads (about 78 MB here) need room beside them.
#[test]
fn a_short_build_fits_in_what_the_pool_has_free() {
    let s = system(&chain(10));
    let c = banded_factor(s.obs.nbasis(), 50, 6.0);
    let run = |free: usize| {
        let pool = MemoryPool::with_capacity_bytes(1 << 32);
        install_global(pool.clone());
        let rest = pool.reserve("the rest of the run", (1 << 32) - free);
        let (peak, (k, report)) = peak_of(|| {
            let mut b = nearby(&s, 1e-5, 1 << 32);
            (nearby_k(&mut b, &c, 2), b.report())
        });
        drop(rest);
        clear_global();
        eprintln!("free {free}: heap {peak}, {report:?}");
        (peak, k)
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3);
    pool.build().unwrap().install(|| {
        let (_, all) = run(1 << 32);
        for free in [160 << 20, 128 << 20, 96 << 20] {
            let (peak, k) = run(free);
            let off = max_abs(&(&k - &all));
            assert!(off <= 1e-12 * max_abs(&all), "off by {off:e}");
            assert!(peak <= free + REST, "{peak} bytes held, {free} free");
        }
    });
}
