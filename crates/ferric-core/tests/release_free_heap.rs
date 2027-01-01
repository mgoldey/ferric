//! `memory::sys::release_free_heap` makes RSS count only memory in use, and
//! the budget gates that read RSS or `MemAvailable` call it first.
//!
//! Its own test binary: RSS is process-wide, so a concurrent test in the same
//! process could move it between the two readings. The tests here hold
//! [`RSS_LOCK`] for the same reason.

#![cfg(all(target_os = "linux", target_env = "gnu"))]

use ferric_core::memory::sys::{own_rss_bytes, release_free_heap};
use std::sync::Mutex;

static RSS_LOCK: Mutex<()> = Mutex::new(());

const BLOCK: usize = 64 << 10;
const TOTAL: usize = 256 << 20;

/// Allocate and free `TOTAL` bytes in heap-sized blocks, leaving them in the
/// arena: 64 KiB stays under glibc's default mmap threshold (128 KiB), and the
/// returned fence, allocated after them, keeps `free` from trimming the
/// arena's top itself. That is the retained-heap state a second SCF in one
/// process used to see. Returns the fence and `(rss live, rss retained)`.
fn retain_freed_heap() -> (Vec<u8>, usize, usize) {
    let blocks: Vec<Vec<u8>> = (0..TOTAL / BLOCK)
        .map(|i| vec![(i % 251) as u8 + 1; BLOCK])
        .collect();
    let fence = vec![1u8; 4096];
    let live = own_rss_bytes().expect("VmRSS readable on Linux");
    drop(blocks);
    let retained = own_rss_bytes().unwrap();
    // The precondition, so a glibc that starts trimming on free cannot make an
    // assertion on the release pass vacuously.
    assert!(
        retained + (TOTAL / 2) > live,
        "free returned the blocks itself (live {live}, retained {retained}); the test no longer \
         exercises the retained-heap case"
    );
    (fence, live, retained)
}

/// Past the gate trim's throttle, so the gate read under test is not skipped
/// because an earlier one trimmed a moment ago. The throttle is 20x the time
/// the previous trim took (50 ms at least), so a fixed sleep fails on a loaded
/// box (seen: a 200 ms sleep, the trim skipped, "left the freed heap
/// resident"); wait what the gate itself says is left.
fn past_trim_throttle() {
    let margin = std::time::Duration::from_millis(20);
    std::thread::sleep(ferric_core::memory::gate_trim_wait() + margin);
}

/// Catches: a `release_free_heap` that does not return the arenas' free pages
/// (a no-op, or a trim of the main arena only: this test frees from a
/// rayon-free spawned test thread, so its blocks sit in a non-main arena).
#[test]
fn freed_heap_leaves_rss_after_release() {
    let _g = RSS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (fence, _, retained) = retain_freed_heap();
    assert!(release_free_heap(), "malloc_trim reported nothing released");
    let after = own_rss_bytes().unwrap();
    std::hint::black_box(&fence);
    assert!(
        retained >= after + TOTAL / 2,
        "release_free_heap left the freed heap resident: {retained} -> {after} bytes"
    );
}

/// Catches: a budget gate that subtracts RSS without handing the free heap
/// back first. A second solve in one process then saw the first one's freed
/// memory as in use and got a smaller budget (C16 PBE 31.6 -> 87.8 s).
/// Same budget, same live memory: the figure must not fall by the freed heap.
#[test]
fn a_gate_reading_rss_does_not_count_the_freed_heap() {
    let _g = RSS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let budget = 64usize << 30;
    release_free_heap();
    past_trim_throttle();
    let first = ferric_core::memory::available_budget_now(budget);
    let (fence, _, _) = retain_freed_heap();
    past_trim_throttle();
    let second = ferric_core::memory::available_budget_now(budget);
    std::hint::black_box(&fence);
    assert!(
        second + TOTAL / 4 > first,
        "the second gate read counted the freed heap: {first} -> {second} bytes"
    );
}

/// Catches: an auto-detected budget read (`MemAvailable`, which counts the
/// retained heap as used) that does not hand the free heap back first.
/// Asserted on this process's RSS, which only this process moves: resolving
/// the auto budget must leave the freed heap released.
#[test]
fn resolving_the_auto_budget_releases_the_freed_heap() {
    let _g = RSS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for var in [
        ferric_core::memory::ENV_UNIFIED,
        ferric_core::memory::ENV_LEGACY_OOC,
        ferric_core::memory::ENV_LEGACY_ERI3,
    ] {
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(var) };
    }
    let (fence, _, retained) = retain_freed_heap();
    past_trim_throttle();
    let res = ferric_core::memory::resolve_budget(None);
    let after = own_rss_bytes().unwrap();
    std::hint::black_box(&fence);
    assert_eq!(res.source, ferric_core::memory::BudgetSource::AutoDetected);
    assert!(
        retained >= after + TOTAL / 2,
        "resolving the auto budget left the freed heap resident: {retained} -> {after} bytes"
    );
}

/// Catches: an entry point that returns with its freed heap still resident.
/// With an explicit budget no gate reads RSS or `MemAvailable`, so nothing
/// trimmed it, and the next Python call held it beside its own whole budget
/// (C12H26 wB97X, `memory_budget_gb=4`: peak 1.54 GB, then 2.20 GB). Closing
/// the outermost scope hands it back; a nested scope closing does not, since
/// its caller is still running.
#[test]
fn closing_the_outermost_pool_scope_releases_the_freed_heap() {
    use ferric_core::memory::pool::{scope_close_trims_for_test, PoolScope};
    let _g = RSS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(ferric_core::memory::pool::live_scopes(), 0);
    let outer = PoolScope::enter(Some(1 << 30));
    assert!(outer.installed());
    let (fence, _, retained) = retain_freed_heap();
    let trims = scope_close_trims_for_test();
    drop(PoolScope::enter(Some(1 << 30)));
    assert_eq!(
        scope_close_trims_for_test(),
        trims,
        "a nested scope closing trimmed under its live caller"
    );
    drop(outer);
    let after = own_rss_bytes().unwrap();
    std::hint::black_box(&fence);
    assert_eq!(scope_close_trims_for_test(), trims + 1);
    assert!(
        retained >= after + TOTAL / 2,
        "closing the pool scope left the freed heap resident: {retained} -> {after} bytes"
    );
}
