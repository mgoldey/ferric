//! A counting global allocator for the tests that hold a memory plan's charge
//! against the Rust heap. A test binary that has it must hold ONE test: the
//! counters see every thread, and the storage policy and the pool the runs
//! install are process-global.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_tensors::store::{set_storage_policy, StoragePolicy};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static HIGH: AtomicUsize = AtomicUsize::new(0);

fn grew(by: usize) {
    let now = LIVE.fetch_add(by, SeqCst) + by;
    HIGH.fetch_max(now, SeqCst);
}

// SAFETY: every method forwards to `System` unchanged and only updates two
// atomics afterwards; no allocation happens inside the allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe {
            let p = System.alloc(l);
            if !p.is_null() {
                grew(l.size());
            }
            p
        }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        unsafe {
            let p = System.alloc_zeroed(l);
            if !p.is_null() {
                grew(l.size());
            }
            p
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            System.dealloc(p, l);
            LIVE.fetch_sub(l.size(), SeqCst);
        }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        unsafe {
            let q = System.realloc(p, l, new);
            if !q.is_null() {
                if new >= l.size() {
                    grew(new - l.size());
                } else {
                    LIVE.fetch_sub(l.size() - new, SeqCst);
                }
            }
            q
        }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// `f` on one worker thread under `policy`, with a pool of `budget` bytes:
/// `(result, heap high-water)`. Asserts that the pool's peak plus
/// `slack` covers the high-water.
pub fn charged_run<T: Send>(
    what: &str,
    policy: StoragePolicy,
    budget: usize,
    slack: usize,
    f: impl FnOnce() -> T + Send,
) -> (T, usize) {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool = MemoryPool::with_capacity_bytes(budget);
    install_global(pool.clone());
    set_storage_policy(Some(policy));
    let base = LIVE.load(SeqCst);
    HIGH.store(base, SeqCst);
    let r = ferric_core::exec::in_pool(&one, f);
    let high = HIGH.load(SeqCst) - base;
    set_storage_policy(None);
    clear_global();
    let charge = pool.peak_bytes();
    eprintln!("{what} {policy:?}: heap high-water {high} B, charge {charge} B");
    assert!(
        high <= charge + slack,
        "{what} {policy:?}: heap high-water {high} B over the charge {charge} B"
    );
    (r, high)
}
