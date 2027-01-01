//! The peak `u_mp3` and `u_mp3_w` pre-flight and charge is checked against
//! the Rust heap, through a counting global allocator.
//!
//! The plan is derived by reading the driver, so a misread (a copy a
//! permutation makes, a block alive one stage longer than it looks) would sit
//! in both the plan and any re-derivation of it. The live-heap high-water of
//! the call is the independent construction.
//!
//! # The window
//!
//! `measured - charged <= SLACK = 16 KiB`: the heap holds no tensor the plan
//! leaves out. What the plan excludes is O(n) bookkeeping (orbital energies,
//! labels, shell lists, the engine pool) and, on a ONE-thread rayon pool, one
//! worker's transform scratch.
//!
//! `measured >= FILL * charged`: the plan is not a loose bound. It is an upper
//! bound where a stage's parts peak at different moments (the widest ring
//! product beside the widest kernels, say), so equality is not required;
//! [`FILL`] = 0.8.
//!
//! OH ²Π UHF / cc-pVDZ (+ cc-pVDZ-RI), RI and exact, energies and `W`, at an
//! ample budget and at the narrowest plan (stores on disk or recomputed).
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::third_order::Output;
use ferric_mp2::u_mp3::{u_mp3, u_mp3_plan, u_mp3_w, UMp3Config, UMp3Eri, UMp3SpinReference};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tensors::store::StoragePolicy;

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

const SLACK: usize = 16 * 1024;
/// The least part of the charge the heap must reach.
const FILL: f64 = 0.8;
const AMPLE: usize = 64_000_000_000;

fn heap_peak<T>(f: impl FnOnce() -> T) -> usize {
    let base = LIVE.load(SeqCst);
    HIGH.store(base, SeqCst);
    let out = f();
    let peak = HIGH.load(SeqCst) - base;
    drop(out);
    peak
}

fn charged<T>(f: impl FnOnce() -> T) -> usize {
    let pool = MemoryPool::with_capacity_bytes(AMPLE);
    install_global(pool.clone());
    let out = f();
    clear_global();
    drop(out);
    pool.peak_bytes()
}

#[test]
fn u_mp3_charge_covers_the_measured_heap_peak() {
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_MEM_BUDGET_GB", "64") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_OOC_BUDGET_GB") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_ERI3_BUDGET_GB") };
    clear_global();

    let mol = Molecule::load_xyz_with_charge("../../testdata/molecules/validation/oh.xyz", 0, 2)
        .expect("oh.xyz");
    let obs = PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux =
        PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let uhf = solve_uhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        &bounds,
        &RhfConfig::default(),
    )
    .expect("uhf");

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let spins = [
        (uhf.mos_a(), uhf.eps_a(), mol.nelec() as usize / 2 + 1),
        (uhf.mos_b(), uhf.eps_b(), mol.nelec() as usize / 2),
    ]
    .map(|(mos, eps, nocc)| UMp3SpinReference { mos, eps, nocc });
    let mut failed = Vec::new();
    for (label, eri) in [("RI", UMp3Eri::Ri { aux: &aux }), ("exact", UMp3Eri::Exact)] {
        let r = u_mp3(&mol, &obs, op, &uhf, eri, &UMp3Config::default()).unwrap();
        for output in [Output::Energies, Output::W] {
            let on = (StoragePolicy::Auto, None);
            let (_, floor) = u_mp3_plan(r.dims, r.eri, output, 0, on);
            for budget in [AMPLE, floor.peak_bytes()] {
                let config = UMp3Config {
                    memory_budget_bytes: Some(budget),
                    ..Default::default()
                };
                let call = || match output {
                    Output::Energies => {
                        let r = u_mp3(&mol, &obs, op, &uhf, eri, &config).unwrap();
                        r.e3.total()
                    }
                    Output::W => {
                        let r = u_mp3_w(&obs, op, spins, eri, &config).unwrap();
                        r.e3.total()
                    }
                };
                let measured = one.install(|| heap_peak(call));
                let charge = one.install(|| charged(call));
                let gap = measured as i64 - charge as i64;
                eprintln!(
                    "U-MP3 {label} {output:?} at {budget} B: heap high-water {measured} B, \
                     charge {charge} B, gap {gap} B"
                );
                assert!(charge <= budget);
                if gap > SLACK as i64 || (measured as f64) < FILL * charge as f64 {
                    failed.push(format!("{label} {output:?} at {budget}: gap {gap} B"));
                }
            }
        }
    }
    assert!(
        failed.is_empty(),
        "heap outside the plan's window: {failed:?}"
    );
}
