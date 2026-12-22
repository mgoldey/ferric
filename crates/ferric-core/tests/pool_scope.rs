//! `PoolScope`: the scoped install of the process-global memory pool that the
//! Python entry points open for their duration.
//!
//! The global slot is process state, so every case runs inside ONE test
//! function, in sequence: separate `#[test]`s would race on the slot in this
//! binary's parallel harness.

use std::sync::{Arc, Barrier};

use ferric_core::memory::pool::{
    clear_global, global, install_global, live_scopes, MemoryPool, PoolScope,
};

const GB: usize = 1_000_000_000;

fn assert_clean(when: &str) {
    assert!(global().is_none(), "{when}: a pool is still installed");
    assert_eq!(live_scopes(), 0, "{when}: scopes still counted live");
}

#[test]
fn pool_scope_installs_joins_and_restores() {
    clear_global();
    assert_clean("start");

    // 1. The outermost scope installs a pool of exactly its budget, and the
    //    slot is empty again once it drops.
    {
        let s = PoolScope::enter(Some(3 * GB));
        assert!(s.installed());
        let g = global().expect("installed");
        assert_eq!(g.capacity_bytes(), 3 * GB);
        assert!(g.same_pool(s.pool()));
    }
    assert_clean("after one scope");

    // 2. A nested scope JOINS: it installs nothing, its own budget does not
    //    resize the ledger, and dropping it leaves the outer pool in place.
    {
        let outer = PoolScope::enter(Some(2 * GB));
        let held = outer.pool().reserve("outer plane", GB).unwrap();
        {
            let inner = PoolScope::enter(Some(50 * GB));
            assert!(!inner.installed());
            assert!(inner.pool().same_pool(outer.pool()));
            assert_eq!(global().unwrap().capacity_bytes(), 2 * GB);
            // The inner call sees only what the outer left.
            assert!(inner.pool().reserve("inner plane", 3 * GB / 2).is_err());
            assert_eq!(live_scopes(), 2);
        }
        assert!(
            global().unwrap().same_pool(outer.pool()),
            "inner drop cleared the outer pool"
        );
        assert_eq!(live_scopes(), 1);
        drop(held);
    }
    assert_clean("after nesting");

    // 3. Repeated calls each get a fresh ledger (no capacity leaks across).
    for budget in [GB, 4 * GB, GB] {
        let s = PoolScope::enter(Some(budget));
        assert_eq!(s.pool().capacity_bytes(), budget);
        assert_eq!(s.pool().outstanding_bytes(), 0);
    }
    assert_clean("after repeats");

    // 4. A pool installed by someone else (the CLI, a test) is joined and
    //    never removed by a scope.
    let cli = MemoryPool::with_capacity_bytes(7 * GB);
    install_global(cli.clone());
    {
        let s = PoolScope::enter(Some(GB));
        assert!(!s.installed());
        assert!(s.pool().same_pool(&cli));
    }
    assert!(
        global().unwrap().same_pool(&cli),
        "a scope removed a pool it did not install"
    );
    clear_global();
    assert_clean("after the foreign pool");

    // 5. Threads: the first scope's pool is shared, and it stays installed
    //    until the LAST live scope drops, whichever thread opened it.
    let first_in = Arc::new(Barrier::new(2));
    let first_out = Arc::new(Barrier::new(2));
    let t = {
        let (first_in, first_out) = (first_in.clone(), first_out.clone());
        std::thread::spawn(move || {
            let s = PoolScope::enter(Some(5 * GB));
            first_in.wait(); // main enters while this one is live
            first_out.wait(); // main has checked it joined
            drop(s); // the opener leaves first
        })
    };
    first_in.wait();
    let joined = PoolScope::enter(Some(GB));
    assert!(!joined.installed());
    assert_eq!(joined.pool().capacity_bytes(), 5 * GB);
    first_out.wait();
    t.join().unwrap();
    assert!(
        global().is_some_and(|g| g.same_pool(joined.pool())),
        "the pool was removed while a scope on another thread was still live"
    );
    drop(joined);
    assert_clean("after the threads");

    // 6. A panic inside a scope still uninstalls it, and a reservation made
    //    in a scope credits its own pool after the slot is cleared.
    let r = std::panic::catch_unwind(|| {
        let _s = PoolScope::enter(Some(GB));
        panic!("driver failed");
    });
    assert!(r.is_err());
    assert_clean("after a panic");
    let (pool, held) = {
        let s = PoolScope::enter(Some(GB));
        let held = s.pool().reserve("outlives the scope", GB / 2).unwrap();
        (s.pool().clone(), held)
    };
    assert_clean("after a scope whose reservation outlives it");
    assert_eq!(pool.outstanding_bytes(), GB / 2);
    drop(held);
    assert_eq!(pool.outstanding_bytes(), 0);

    // 7. A slot cleared under a live scope (a test's `clear_global`) is
    //    refilled by the next scope, and that pool is removed at the end.
    {
        let _a = PoolScope::enter(Some(GB));
        clear_global();
        let b = PoolScope::enter(Some(2 * GB));
        assert!(b.installed());
        assert_eq!(global().unwrap().capacity_bytes(), 2 * GB);
    }
    assert_clean("after a refill");
}
