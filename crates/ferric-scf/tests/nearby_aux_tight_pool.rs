//! Nearby-aux RI-K when the process pool refuses what the numeric budget
//! allows. Alone in its binary: the pool is process-global.

mod nearby_support;

use ferric_core::memory::{choices, pool};
use nearby_support::*;

const SITE: &str = "nearby-aux RI-K";

/// Free memory narrows what is kept, the record says so, and neither the
/// domains nor K move. The full pool leaves nothing to keep, the half-full one
/// some of it.
#[test]
fn a_full_pool_narrows_the_storage_and_nothing_else() {
    let s = system(&chain(10));
    let n = s.obs.nbasis();
    let (a, b) = (banded_factor(n, 50, 5.0), banded_factor(n, 40, 6.0));
    let moved = banded_factor(n, 50, 9.0);
    let run = |capacity: usize| {
        pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
        let mut k = nearby(&s, 1e-3, 1 << 34);
        for _ in 0..3 {
            nearby_k(&mut k, &a, 1);
            nearby_k(&mut k, &b, 1);
        }
        let out = nearby_k(&mut k, &moved, 1);
        let why = choices::snapshot()
            .into_iter()
            .find(|c| c.site == SITE)
            .and_then(|c| c.changed);
        pool::clear_global();
        (out, k.report(), why)
    };
    let (all, r, why) = run(1 << 34);
    assert_eq!(why, None, "an ample pool changes nothing");
    assert!(r.stored_bytes > 0 && r.fit_bytes > 0, "{r:?}");
    for capacity in [r.reserved_bytes / 4, 1] {
        let (k, tight, why) = run(capacity);
        let why = why.expect("the narrowed storage is recorded");
        assert!(why.contains("free memory"), "{why}");
        assert!(tight.reserved_bytes <= capacity, "{tight:?}");
        assert!(tight.fit_bytes < r.fit_bytes, "vacuous: {tight:?}");
        assert_eq!(
            (tight.radius, tight.groups, tight.max_aux, tight.mean_aux),
            (r.radius, r.groups, r.max_aux, r.mean_aux)
        );
        let off = max_abs(&(&k - &all));
        assert!(
            off <= 1e-12 * max_abs(&all),
            "{capacity} bytes: off by {off:e}"
        );
    }
}
