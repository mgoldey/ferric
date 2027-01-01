//! The open-shell log-det dRPA loop (`u_b_ov_store::u_trace_log_summands`)
//! against the Rust heap, through a counting global allocator, and against
//! the ring term its plan charges.
//!
//! On one rayon worker a batch of `n` frequencies over `m` aux functions holds
//! `n` accumulators `(m, m)` for both spins together, then beside them the
//! larger of one scaled panel `(m, width)` and `logdet_lu`'s copy `(m, m)`.
//! `UStorePlan::ring_bytes` charges the accumulators and a scaled panel per
//! frequency group (eight workers); the LU copy is the per-worker plane no
//! dRPA plan here charges (`rpa_logdet_loop_matches_the_heap.rs`).
//!
//! Mutations this catches: accumulators per spin instead of summed; a copy of
//! a factor in memory; a batch wider than the plan's.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_mp2::u_rimp2::SpinPanels;
use ferric_rpa::u_b_ov_store::{u_trace_log_summands, UStoreLoad, UStorePlan, UStoreShape};
use ferric_tensors::store::{Panels, Residency, StoragePolicy, Tier};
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
// `alloc_zeroed` and `realloc` keep their defaults, which call these two.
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
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            System.dealloc(p, l);
            LIVE.fetch_sub(l.size(), SeqCst);
        }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Scale factors, LU pivots, summand lists and rayon bookkeeping. One `m²`
/// plane at m = 96 is 73 728 B, so a plane more or less leaves the window.
const SLACK: usize = 24 * 1024;

#[test]
fn both_spins_share_one_set_of_dielectrics() {
    let (m, spins, n_freq) = (96usize, [(5usize, 11usize), (4, 12)], 20usize);
    let shape = UStoreShape {
        naux: m,
        nao: 16,
        spins,
        n_freq,
    };
    let plan = UStorePlan::decide_with(
        "test",
        (shape, UStoreLoad::default()),
        1 << 34,
        (StoragePolicy::Memory, None),
        &mut |_, _| {},
    )
    .unwrap();
    // The first batch (eight frequencies) and whole panels, by hand.
    assert_eq!((plan.batch, plan.width), (8, 55));
    assert_eq!(plan.ring_bytes, (8 * m * m + 8 * m * 55) * 8);
    assert_eq!(plan.resident_bytes, m * (5 * 11 + 4 * 12) * 8);

    let factor = |(o, v): (usize, usize)| {
        let r = Residency {
            tier: Tier::Memory,
            panel_rows: o,
        };
        Panels::build(o, m * v, "test factor", &r, |r0, mut p| {
            for ((i, c), x) in p.indexed_iter_mut() {
                *x = 0.03 * (((r0 + i) * 31 + c * 17) as f64 * 0.37).sin();
            }
            Ok(())
        })
        .unwrap()
    };
    let (mut a, mut b) = (factor(spins[0]), factor(spins[1]));
    let eo: Vec<f64> = (0..5).map(|i| -1.0 + 0.1 * i as f64).collect();
    let ev: Vec<f64> = (0..12).map(|a| 0.2 + 0.05 * a as f64).collect();
    let freqs: Vec<f64> = (0..n_freq).map(|k| 0.1 + 0.4 * k as f64).collect();

    // The global pool: panels may hold a producer that is not `Send`.
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .unwrap();
    let mut run = || {
        let mut factors = [
            SpinPanels {
                pos: &mut a,
                neg: None,
            },
            SpinPanels {
                pos: &mut b,
                neg: None,
            },
        ];
        let e = [(&eo[..], &ev[..11]), (&eo[..4], &ev[..])];
        u_trace_log_summands(&mut factors, e, &freqs, (plan.width, plan.batch)).unwrap()
    };
    let base = LIVE.load(SeqCst);
    HIGH.store(base, SeqCst);
    let sums = run();
    let measured = HIGH.load(SeqCst) - base;
    assert!(sums.iter().all(|&x| x < 0.0), "vacuous summands: {sums:?}");
    let held = (plan.batch * m * m + m * m) * 8;
    assert!(
        held <= measured && measured - held <= SLACK,
        "heap high-water {measured} B vs {} dielectrics and the LU copy = {held} B",
        plan.batch
    );
    assert!(measured <= plan.ring_bytes + m * m * 8 + SLACK);
}
