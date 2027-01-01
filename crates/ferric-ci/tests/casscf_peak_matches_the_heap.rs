//! What a CASSCF evaluation holds on the Rust heap stays within what its
//! memory plans charge the pool, with the AO block in memory and in disk
//! panels at the smallest budget the problem accepts.
//!
//! `measured <= charged + SLACK`, `SLACK = 64 KiB` for what the plans leave
//! out: shell and pair lists, labels, the CI's string tables' headers and one
//! worker's integral buffers (a `(dd|dd)` quartet is 5 KB). The AO block of
//! the fixture is 2.7 MB, so one uncharged panel or quarter transform at the
//! tight budget (over 100 KB a row) fails.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

mod casscf_common;

use casscf_common::{molecule_text, setup_text};
use ferric_ci::casscf::{CasScfConfig, CasScfIntegrals, CasScfOptimizer, CasScfProblem};
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::FerricError;
use ferric_mo::ao_eri::AO_ERI_LABEL;
use ferric_testkit::tiers::{placed_under, policy_lock, StoragePolicy, Tier};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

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

const SLACK: usize = 64 * 1024;
const AMPLE: usize = 8_000_000_000;

#[test]
fn a_casscf_evaluation_stays_within_its_charge() {
    let _g = policy_lock();
    let (mol, prep, rhf) = setup_text(&molecule_text("water.xyz"), "cc-pvdz");
    let c = rhf.mos_r().clone();
    let run = |budget: usize| -> Result<(), FerricError> {
        let cfg = CasScfConfig {
            n_active: 4,
            n_elec_active: (2, 2),
            n_core: 3,
            integrals: CasScfIntegrals::Dense,
            optimizer: CasScfOptimizer::Bfgs,
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        CasScfProblem::new(&mol, &prep, c.ncols(), &cfg)?
            .evaluate(&c)
            .map(|_| ())
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    // Heap high-water and pool high-water of one run.
    let measure = |p: StoragePolicy, budget: usize| {
        let pool = MemoryPool::with_capacity_bytes(AMPLE);
        install_global(pool.clone());
        let base = LIVE.load(SeqCst);
        HIGH.store(base, SeqCst);
        let ((), placed) = placed_under(p, || run(budget).unwrap());
        let heap = HIGH.load(SeqCst) - base;
        clear_global();
        eprintln!(
            "{p:?} at {budget} B: heap {heap} B, charge {} B",
            pool.peak_bytes()
        );
        assert!(
            heap <= pool.peak_bytes() + SLACK,
            "{p:?} at {budget} B: heap {heap} B over the charge {} B",
            pool.peak_bytes()
        );
        (heap, placed)
    };
    clear_global();
    one.install(|| {
        // Set up what is allocated once per process before measuring.
        run(AMPLE).unwrap();
        let ao_bytes = prep.nbasis().pow(4) * 8;
        let (heap, placed) = measure(StoragePolicy::Memory, AMPLE);
        assert!(placed.is_empty(), "{placed:?}");
        assert!(heap > ao_bytes, "{heap} B do not hold the AO block");

        // `Auto` leaves memory by itself once the block does not fit.
        let (mut lo, mut hi) = (0usize, 1usize << 30);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            match run(mid) {
                Ok(()) => hi = mid,
                Err(FerricError::MemoryExhausted(_)) => lo = mid,
                Err(e) => panic!("budget {mid}: {e}"),
            }
        }
        let (heap, placed) = measure(StoragePolicy::Auto, hi);
        assert!(
            placed.iter().any(|s| s.what.contains(AO_ERI_LABEL)
                && s.tier != Tier::Memory
                && s.panel_rows < s.rows),
            "budget {hi} B kept the block in memory: {placed:?}"
        );
        assert!(heap < ao_bytes, "{heap} B at a budget of {hi} B");
    });
}
