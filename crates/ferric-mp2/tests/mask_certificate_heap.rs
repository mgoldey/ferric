//! The mask certificate stage of a local MP2 run is charged for everything it
//! holds: the pool's peak against the live-heap high-water of a counting global
//! allocator.
//!
//! The run is water in cc-pVDZ from an assembled basis with the near-set
//! threshold at 0, so nearly every amplitude is a retained entry and the
//! certificate, not the solve, sets both peaks. The heap window opens before the
//! basis is assembled, so the RI factor and the metric count as live.
//!
//! `0 <= measured - charged <= slack`: the one rayon worker's scratch the module
//! doc excludes (two naux x nv gathers of the whitened factor and up to eight
//! nv x nv squares) and 8 KiB of small arrays (coefficients, Fock blocks, index
//! lists). Each listed input (the ragged system, the RI factor, its whitened
//! copy) is larger than the slack, which the test checks.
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
use ferric_mp2::lmp2_amplitude::{
    amplitude_lmp2_from_basis, assemble_basis, build_vvhv, AmplitudeLmp2Config,
};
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

#[test]
fn certificate_stage_charge_covers_its_heap() {
    clear_global();
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let vvhv = build_vvhv(&mol, &obs, &obs_bs, &rhf).unwrap();
    let cfg = AmplitudeLmp2Config {
        eps: 1e-4,
        frozen_core: 0,
        mask_certificate: true,
        mask_certificate_tau: Some(0.0),
        ..AmplitudeLmp2Config::strict_cg()
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool = MemoryPool::with_capacity_bytes(64_000_000_000);
    let (r, measured, sizes) = one.install(|| {
        let base = LIVE.load(SeqCst);
        let lb = assemble_basis(&mol, &obs, &aux, op, &rhf, &cfg, &vvhv).unwrap();
        HIGH.store(LIVE.load(SeqCst), SeqCst);
        install_global(pool.clone());
        let t0 = std::time::Instant::now();
        let r = amplitude_lmp2_from_basis((&mol, &obs, &aux), op, &rhf, (&cfg, &vvhv), &lb, t0);
        clear_global();
        let peak = HIGH.load(SeqCst) - base;
        (r.unwrap(), peak, (lb.v2c.nrows(), lb.no, lb.nv))
    });
    let (naux, no, nv) = sizes;
    let cert = r.mask_certificate.expect("requested");
    let charge = pool.peak_bytes();
    let slack = 8 * (2 * naux * nv + 8 * nv * nv) + 8 * 1024;
    eprintln!(
        "heap high-water {measured} B, charge {charge} B, gap {} B, slack {slack} B, kept {} near {} far {}",
        measured as i64 - charge as i64,
        cert.n_kept,
        cert.n_near,
        cert.n_far
    );
    // 33 bytes per kept amplitude is a floor for the ragged system
    assert!(8 * naux * no * nv > slack && 33 * cert.n_kept as usize > slack);
    assert!(
        charge <= measured && measured - charge <= slack,
        "heap high-water {measured} B vs charge {charge} B (slack {slack} B)"
    );
    assert_eq!(pool.outstanding_bytes(), 0);
}
