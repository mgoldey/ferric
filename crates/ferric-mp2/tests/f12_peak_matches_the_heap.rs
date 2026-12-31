//! The peak an MP2-F12 correction checks and charges (`f12_memory`) against the
//! Rust heap, through a counting global allocator: the plan was derived by
//! reading the code, the live-heap high-water is the independent construction.
//!
//! `|measured - charged| <= SLACK`, with SLACK = 16 KiB for what the plan leaves
//! out: O(n) bookkeeping, and the shell scratch of the ONE rayon worker here if
//! an integral stage set the peak. One `p^2 o^2` array of this fixture
//! (p = 108, o = 5) is 2.3 MB and the smallest listed term, `o^4`, is 5 KB, so a
//! misread large array fails by a factor over 100.
//!
//! The same runs show that the budget only admits or refuses: at exactly the
//! charge the energies equal the ample ones bit for bit, and one byte less is
//! refused.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::f12_mp2::{mp2_f12_correction, F12Config, F12Result};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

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
const AMPLE: usize = 64_000_000_000;

fn heap_peak<T>(f: impl FnOnce() -> T) -> usize {
    let base = LIVE.load(SeqCst);
    HIGH.store(base, SeqCst);
    let out = f();
    let peak = HIGH.load(SeqCst) - base;
    drop(out);
    peak
}

/// `f` with a global pool of `capacity` bytes, and the pool's peak.
fn pooled<T>(capacity: usize, f: impl FnOnce() -> T) -> (T, usize) {
    let pool = MemoryPool::with_capacity_bytes(capacity);
    install_global(pool.clone());
    let out = f();
    clear_global();
    (out, pool.peak_bytes())
}

fn bits(r: &F12Result) -> [u64; 4] {
    [r.e_f12, r.e_coupling, r.e_coupling_second, r.e_singles].map(f64::to_bits)
}

#[test]
fn f12_charge_matches_the_measured_heap_peak() {
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_MEM_BUDGET_GB", "64") };
    clear_global();

    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let obs = basis::bundled("cc-pvdz").unwrap();
    let ri = basis::bundled("cc-pvdz-ri").unwrap();
    let prep = PreparedBasis::new(&mol, &obs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &prep,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    let nocc = (mol.nelec() / 2) as usize;

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    for (label, fit_aux) in [("fitted", Some(ri.clone())), ("exact", None)] {
        let cfg = F12Config {
            frozen_core: 1,
            fit_aux,
            ..Default::default()
        };
        let call = || {
            one.install(|| {
                mp2_f12_correction(&mol, &obs, &ri, rhf.mos_r(), rhf.eps_r(), nocc, &cfg)
            })
        };
        let measured = heap_peak(|| call().unwrap());
        let (ample, charge) = pooled(AMPLE, || call().unwrap());
        eprintln!("MP2-F12 {label}: heap high-water {measured} B, charge {charge} B");
        assert!(
            measured.abs_diff(charge) <= SLACK,
            "MP2-F12 {label}: heap high-water {measured} B vs charge {charge} B"
        );
        let (exact_fit, _) = pooled(charge, || call().unwrap());
        assert_eq!(bits(&ample), bits(&exact_fit), "{label}");
        let (short, _) = pooled(charge - 1, call);
        let err = short.expect_err("one byte short must refuse").to_string();
        assert!(err.contains("MP2-F12 correction"), "{label}: {err}");
    }
}
