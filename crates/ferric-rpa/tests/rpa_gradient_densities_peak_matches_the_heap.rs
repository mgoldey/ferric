//! The memory plan the analytic RPA gradient gates its frequency loop on
//! (`gradient_analytic::densities_memory_plan`) is checked against the Rust
//! heap itself, through a counting global allocator.
//!
//! The plan's table was derived by reading `rpa_ri_densities`; a misread (a
//! copy `eigh` makes, a buffer alive one phase longer than it looks) would sit
//! in any formula written from the same reading. This file is the independent
//! construction: it runs the loop on a synthetic `b_ov` (no SCF needed, the
//! function is pure) and requires the plan's charge to lie in a fixed window
//! below the measured live-heap high-water.
//!
//! The measured peak is ABOVE the heap live when the call starts, so it
//! excludes the RI intermediates the caller already holds (`b_ov`,
//! `v_inv_sqrt`); the charge compared is the plan's peak minus those two
//! resident terms.
//!
//! Two shapes, so that each regime's dominant phase is the one measured:
//!
//! * `nov >> naux` (naux 40, nov 150): the `2 naux·nov` phase (`Q·B` with its
//!   scaled temporary / occupied-inner copy) dominates.
//! * `naux >> nov` (naux 96, nov 20): the `4 naux²` eigh phase dominates.
//!
//! A tensor added to the loop without a matching plan row moves the measured
//! peak above the window in whichever regime it lands; a row whose tensor is
//! removed moves it below.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use ferric_rpa::gradient_analytic::{densities_memory_plan, rpa_ri_densities, RingOrder};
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

/// What the plan deliberately leaves out, MEASURED on both shapes below
/// (see the assertion message for the per-shape figure): O(nov) vectors
/// (`gaps`, `g`), O(naux) eigenvalue/`d` vectors, the `p_oo`/`p_vv`
/// accumulators and their per-block `B_iᵀ(QB)_i` products (O(nvir²)), and
/// LAPACK's `syev` work array that `lax` allocates on the Rust heap. Every
/// charged term on both shapes is larger than this (smallest: `naux·nov` at
/// 96·20 = 15 360 B), so dropping or double-counting any row leaves the window.
const SLACK: usize = 12 * 1024;

fn heap_peak<T>(f: impl FnOnce() -> T) -> usize {
    let base = LIVE.load(SeqCst);
    HIGH.store(base, SeqCst);
    let out = f();
    let peak = HIGH.load(SeqCst) - base;
    drop(out);
    peak
}

/// Deterministic, well-conditioned synthetic B (no RNG dependency).
fn synthetic_b(naux: usize, nov: usize) -> Array2<f64> {
    Array2::from_shape_fn((naux, nov), |(p, ia)| {
        let x = (p * 31 + ia * 17) as f64;
        0.05 * (x * 0.37).sin() / (1.0 + 0.01 * p as f64)
    })
}

fn check(naux: usize, nocc: usize, nvir: usize) {
    let nov = nocc * nvir;
    let b_ov = synthetic_b(naux, nov);
    let eps_occ: Vec<f64> = (0..nocc).map(|i| -1.0 + 0.1 * i as f64).collect();
    let eps_vir: Vec<f64> = (0..nvir).map(|a| 0.2 + 0.05 * a as f64).collect();
    let freqs = [0.1, 0.7, 2.5];
    let weights = [0.3, 0.5, 0.2];

    let measured = heap_peak(|| {
        rpa_ri_densities(&b_ov, &eps_occ, &eps_vir, &freqs, &weights, RingOrder::Full)
            .expect("synthetic densities")
    });

    let plan = densities_memory_plan("test", usize::MAX, naux, nov);
    // The caller already holds b_ov and v_inv_sqrt when the loop starts.
    let held = (naux * nov + naux * naux) * 8;
    let charge = plan.peak_bytes() - held;
    assert!(
        charge <= measured && measured - charge <= SLACK,
        "naux={naux}, nov={nov}: heap high-water {measured} B vs charge {charge} B \
         (measured - charge = {} B, window [0, {SLACK}])\n{}",
        measured as i64 - charge as i64,
        plan.report()
    );
}

#[test]
fn densities_plan_matches_the_heap_in_both_regimes() {
    // Serial BLAS and a one-thread pool: the loop has no rayon fan-out, and a
    // threaded BLAS would not allocate through the Rust heap anyway; pinning
    // keeps the measurement free of unrelated thread-local allocations.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        check(40, 5, 30); // nov >> naux
        check(96, 4, 5); // naux >> nov
    });
}
