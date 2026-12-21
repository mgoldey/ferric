//! The closed-shell CCSD plan against the Rust heap, through a counting global
//! allocator: what the solver charges covers what it holds, and a tensor the
//! store moved out is really gone.
//!
//! Water/cc-pVTZ, one frozen core orbital, RI ladder. `ovvv` is 4.8 MB and the
//! DIIS history 4.3 MB there. The `Memory` run has a budget that holds both,
//! the `Disk` and `Recompute` runs one that holds neither.
//!
//! * `heap high-water <= charge + SLACK`. SLACK = 1 MiB is for what the plan
//!   leaves out: integral engine buffers, orbital coefficients and energies,
//!   and one worker's dressing scratch. A fifth of `ovvv`.
//! * The `Memory` high-water exceeds the others by more than all of `ovvv`,
//!   which neither the history nor `ovvv` leaving alone would give.
//!
//! Keep this file to ONE test: the counting allocator sees every thread, and
//! the storage policy and the pool are process-global.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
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
        let p = System.alloc(l);
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        LIVE.fetch_sub(l.size(), SeqCst);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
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

#[global_allocator]
static COUNTING: Counting = Counting;

const SLACK: usize = 1 << 20;

#[test]
fn cs_ccsd_charge_covers_the_heap_on_every_tier() {
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let prepared =
        |name| PreparedBasis::new(&mol, &ferric_core::basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (prepared("cc-pvtz"), prepared("cc-pvtz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let ovvv_bytes = 4 * (obs.nbasis() - 5).pow(3) * 8;

    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let run = |policy, budget: usize| {
        let cfg = CcConfig {
            frozen_core: 1,
            ladder: CcsdLadder::Ri,
            // Pinned: a free width would grow into the budget.
            ri_ladder_block: Some(1),
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        let pool = MemoryPool::with_capacity_bytes(budget);
        install_global(pool.clone());
        set_storage_policy(Some(policy));
        let base = LIVE.load(SeqCst);
        HIGH.store(base, SeqCst);
        let r = one.install(|| ccsd_closed_shell(&mol, &obs, &aux, op, &rhf, &cfg));
        let high = HIGH.load(SeqCst) - base;
        set_storage_policy(None);
        clear_global();
        let e = r.unwrap().correlation_energy;
        let charge = pool.peak_bytes();
        eprintln!("CCSD {policy:?}: heap high-water {high} B, charge {charge} B, E {e:.12}");
        assert!(
            high <= charge + SLACK,
            "{policy:?}: heap high-water {high} B over the charge {charge} B"
        );
        (high, e)
    };
    let (held, e_held) = run(StoragePolicy::Memory, 24_000_000);
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let (moved, e) = run(policy, 14_000_000);
        assert!((e - e_held).abs() < 1e-8, "{policy:?}: {e} vs {e_held}");
        assert!(
            held > moved + ovvv_bytes,
            "{policy:?}: high-water {moved} B, in memory {held} B, ovvv {ovvv_bytes} B"
        );
    }
}
