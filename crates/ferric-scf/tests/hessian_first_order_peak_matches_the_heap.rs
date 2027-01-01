//! What the first-order AO matrices of the Hessian hold on the Rust heap stays
//! within what they charge the pool, in memory and in atom panels on disk
//! under a pool that does not hold them.
//!
//! `measured <= charged + copies + SLACK`: `copies` is the one matrix per
//! coordinate `exact_first_order_fock` returns (not charged), `SLACK = 64 KiB`
//! the shell lists, labels and one worker's tiles. Every charged term of the
//! fixture (propane/6-31G: a panel of one atom is 3 x 43^2 doubles = 44 KB, the
//! whole set 488 KB) is comparable or larger, and the tight run must
//! stay below half of the ample one, which a whole array left in memory would
//! break.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::hessian::rij_support::{exact_first_order_fock, FIRST_ORDER_LABELS};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::tiers::{placed_under, policy_lock, StoragePolicy, Tier};
use ndarray::Array2;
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
const PROPANE: &str = "11\n\n\
    C 0.000 0.000 0.000\nC 1.526 0.000 0.000\nC 2.035 1.439 0.000\n\
    H -0.364 -1.028 0.000\nH -0.364 0.514 0.890\nH -0.364 0.514 -0.890\n\
    H 1.890 -0.514 0.890\nH 1.890 -0.514 -0.890\nH 3.129 1.439 0.000\n\
    H 1.671 1.953 0.890\nH 1.671 1.953 -0.890\n";

#[test]
fn first_order_matrices_stay_within_their_charge() {
    let _g = policy_lock();
    let mol = Molecule::parse_xyz(PROPANE, 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &ferric_core::basis::bundled("6-31g").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let (n, natoms) = (prep.nbasis(), mol.atoms.len());
    let d = Array2::from_shape_fn((n, n), |(i, j)| 0.8 * (-(i.abs_diff(j) as f64)).exp());
    let set = 8 * 3 * natoms * n * n;
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let measure = |capacity: usize| {
        let pool = MemoryPool::with_capacity_bytes(capacity);
        install_global(pool.clone());
        let base = LIVE.load(SeqCst);
        HIGH.store(base, SeqCst);
        let (f, placed) = placed_under(StoragePolicy::Auto, || {
            exact_first_order_fock(&prep, op, &bounds, natoms, &d, false).unwrap()
        });
        let heap = HIGH.load(SeqCst) - base;
        clear_global();
        eprintln!(
            "pool {capacity} B: heap {heap} B, charge {} B, one set {set} B",
            pool.peak_bytes()
        );
        assert!(
            heap <= pool.peak_bytes() + set + SLACK,
            "pool {capacity} B: heap {heap} B over the charge {} B",
            pool.peak_bytes()
        );
        (f, heap, placed)
    };
    one.install(|| {
        let (whole, ample, placed) = measure(8_000_000_000);
        assert!(placed.is_empty(), "{placed:?}");
        assert!(ample > 3 * set, "{ample} B do not hold two sets and a copy");
        let (cut, tight, placed) = measure(set * 6 / 5);
        assert!(
            placed.iter().any(|p| p.what == FIRST_ORDER_LABELS[0]
                && p.tier == Tier::Disk
                && p.panel_rows < p.rows),
            "{placed:?}"
        );
        assert!(tight < ample / 2, "tight {tight} B, ample {ample} B");
        for (a, b) in cut.iter().flatten().zip(whole.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    });
}
