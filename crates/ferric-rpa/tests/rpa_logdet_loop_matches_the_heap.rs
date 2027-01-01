//! The aux-basis log-det frequency loop (`energy::eval_trace_log_summands_aux_budgeted`,
//! the loop `run_pdep_rpa_energy` runs when nothing is truncated) is checked
//! against the Rust heap through a counting global allocator: the
//! independent construction behind the pool charge
//! (`budget::closed_shell_run_charge` on `EnergyRoutePlanes::AuxBasisLogDet`).
//!
//! On one rayon worker the loop holds, beside the caller's `b_ov`:
//!
//! ```text
//!   charged   per-worker scratch  (naux, width) + (naux, naux)   quad_scratch_bytes_at_width
//!   NOT       logdet_lu's buffer  (naux, naux)                  ferric_core::linalg::logdet_lu
//!   charged
//! ```
//!
//! and nothing else of `naux²` size: no route-level ε̃(0) (the keep-all
//! certificate's, withdrawn in dbc5e9ace), no static eigenvectors, no
//! projection. The LU copy is a per-worker plane the pool charge omits (as
//! does the static route's for `eigvalsh_dc`); it is written out here so the
//! window below is tight, and named so it is visible.
//!
//! Mutations this catches: an `naux²` plane allocated beside the loop (the
//! withdrawn certificate's assembly, re-added) puts the high-water above the
//! window; a loop that stopped allocating its `(naux, naux)` scratch, or ran
//! panelled at full budget, puts it below.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use ndarray::Array2;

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

/// O(nov) and O(naux) vectors the plan leaves out (the per-frequency scale
/// factors, LU pivots, the summand list, rayon bookkeeping). Every `naux²`
/// term at the fixture's naux = 96 is 73 728 B, so one missing or extra plane
/// leaves the window.
const SLACK: usize = 16 * 1024;

fn heap_peak<T>(f: impl FnOnce() -> T) -> usize {
    let base = LIVE.load(SeqCst);
    HIGH.store(base, SeqCst);
    let out = f();
    let peak = HIGH.load(SeqCst) - base;
    drop(out);
    peak
}

#[test]
fn logdet_loop_holds_its_scratch_and_the_lu_copy_only() {
    let (naux, nocc, nvir) = (96usize, 6usize, 25usize);
    let nov = nocc * nvir;
    let b_ov = Array2::from_shape_fn((naux, nov), |(p, ia)| {
        let x = (p * 31 + ia * 17) as f64;
        0.05 * (x * 0.37).sin() / (1.0 + 0.01 * p as f64)
    });
    let eps_occ: Vec<f64> = (0..nocc).map(|i| -1.0 + 0.1 * i as f64).collect();
    let eps_vir: Vec<f64> = (0..nvir).map(|a| 0.2 + 0.05 * a as f64).collect();
    let freqs = [0.1, 0.7, 2.5, 9.0];

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let measured = pool.install(|| {
        heap_peak(|| {
            ferric_rpa::energy::eval_trace_log_summands_aux_budgeted(
                &b_ov, &eps_occ, &eps_vir, &freqs, None,
            )
            .expect("synthetic log-det summands")
        })
    });

    let scratch = (naux * nov + naux * naux) * 8;
    let lu_copy = naux * naux * 8;
    let plan = scratch + lu_copy;
    assert!(
        plan <= measured && measured - plan <= SLACK,
        "heap high-water {measured} B vs scratch {scratch} + LU copy {lu_copy} = {plan} B \
         (measured - plan = {} B, window [0, {SLACK}])",
        measured as i64 - plan as i64
    );
}
