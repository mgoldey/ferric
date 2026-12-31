//! Microbench of [`ParallelContext::all_reduce_sum`] on `n x n` matrices, the
//! shape the SCF reduces every iteration (J, K, the XC matrix).
//!
//! For each `n` it times `reps` back-to-back reductions (a min/max all-reduce
//! before and after brackets the loop, so every rank enters and leaves it
//! together) and counts the heap allocations made inside the loop with a
//! counting global allocator. It also prints an FNV-1a hash of the bits of one
//! reduction of rank-seeded random data, so two builds can be compared for a
//! bit-identical result, and checks that every rank holds the same bits.
//!
//! ```text
//! cargo build --release -p ferric-core --features mpi --example mpi_reduce_bench
//! mpirun -np 2 target/release/examples/mpi_reduce_bench [reps] [n...]
//! ```
//!
//! Without the `mpi` feature (or at one rank) every reduction is a no-op.
//! Every rank calls `ferric_core::parallel::finalize_mpi` before exiting.

use ferric_core::parallel::ParallelContext;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            System.alloc(layout)
        }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            System.alloc_zeroed(layout)
        }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Deterministic per-rank data: xorshift64* seeded by `seed`, mapped to
/// `[-1, 1)` with full 52-bit mantissas so the sums round.
fn seeded(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (r >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

fn fnv1a(data: &[f64]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| {
        x.to_bits()
            .to_le_bytes()
            .iter()
            .fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
    })
}

fn main() {
    ferric_core::blas_threads::init_threading();
    let ctx = ParallelContext::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let reps: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(1000);
    let ns: Vec<usize> = if args.len() > 1 {
        args[1..].iter().filter_map(|a| a.parse().ok()).collect()
    } else {
        vec![300, 600, 1200]
    };

    for &n in &ns {
        let len = n * n;

        // Bits of one reduction of rank-seeded data, and cross-rank agreement.
        let mut probe = seeded(len, 1000 + ctx.rank as u64);
        ctx.all_reduce_sum(&mut probe);
        let h = fnv1a(&probe);
        let (hi_hi, hi_lo) = ctx.all_reduce_extremes((h >> 32) as f64);
        let (lo_hi, lo_lo) = ctx.all_reduce_extremes((h & 0xffff_ffff) as f64);
        let ranks_agree = hi_hi == hi_lo && lo_hi == lo_lo;

        // Timed loop on zeros (no growth, no denormals): reduction cost only.
        let mut data = vec![0.0_f64; len];
        ctx.all_reduce_sum(&mut data); // warm-up (connection setup, page faults)
        let _ = ctx.all_reduce_extremes(0.0);
        let (a0, b0) = (
            ALLOCS.load(Ordering::Relaxed),
            BYTES.load(Ordering::Relaxed),
        );
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            ctx.all_reduce_sum(&mut data);
        }
        let wall = t0.elapsed().as_secs_f64();
        let (a1, b1) = (
            ALLOCS.load(Ordering::Relaxed),
            BYTES.load(Ordering::Relaxed),
        );
        let (wall_max, wall_min) = ctx.all_reduce_extremes(wall);
        if ctx.is_root() {
            println!(
                "n={n} np={} reps={reps} wall_max={wall_max:.4}s wall_min={wall_min:.4}s \
                 per_call_ms={:.4} allocs_in_loop={} alloc_bytes_in_loop={} \
                 probe_fnv=0x{h:016x} ranks_agree={ranks_agree}",
                ctx.size,
                wall_max * 1e3 / reps as f64,
                a1 - a0,
                b1 - b0,
            );
        }
        assert!(ranks_agree, "ranks hold different reduced bits at n={n}");
    }
    // Every rank leaves the loop together (each pass ends in reductions, and a
    // disagreement fails the assert on every rank alike), so all of them
    // finalize; without it `mpirun` reports an abnormal termination.
    ferric_core::parallel::finalize_mpi();
}
