//! Wall time of the MINAO/SAD initial guess (`guess::minao_projection_guess`,
//! the driver's default) per rank layout, and whether every rank built the
//! same bits.
//!
//! ```text
//! cargo build --release -p ferric-scf --features mpi --example mpi_guess_bench
//! mpirun -np 2 target/release/examples/mpi_guess_bench MOL.xyz BASIS [reps]
//! ```
//!
//! The body runs in the rank's own rayon pool (`with_rank_pool`, as the CLI
//! does), so `-np 1` uses every physical core, `-np 2` half each, and so on.
//! Prints the first (cold) and the fastest of `reps` builds, the max over
//! ranks, and an FNV-1a hash of the guess density's bits with a cross-rank
//! min/max check of it.

use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;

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
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(xyz), Some(basis)) = (args.first(), args.get(1)) else {
        eprintln!("usage: mpi_guess_bench MOL.xyz BASIS [reps]");
        std::process::exit(2);
    };
    let reps: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(5);
    let ctx = ParallelContext::new();
    let text = std::fs::read_to_string(xyz).expect("read xyz");
    let mol = ferric_core::mol::Molecule::parse_xyz(&text, 0, 1).expect("parse xyz");
    let bs = ferric_core::basis::bundled(basis).expect("bundled basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prepare basis");

    let threads = ctx.rayon_threads();
    let (times, hash) = ctx
        .with_rank_pool(|| {
            let mut times = Vec::with_capacity(reps);
            let mut hash = 0u64;
            for _ in 0..reps {
                let _ = ctx.all_reduce_extremes(0.0); // enter together
                let t0 = std::time::Instant::now();
                let d = ferric_scf::guess::minao_projection_guess(&mol, &prep, prep.basis_set())
                    .expect("guess");
                times.push(t0.elapsed().as_secs_f64());
                let h = fnv1a(d.as_standard_layout().as_slice().unwrap());
                assert!(
                    hash == 0 || hash == h,
                    "guess not deterministic on one rank"
                );
                hash = h;
            }
            (times, hash)
        })
        // A pool that cannot be built fails before this rank's first
        // collective, while its peers may already wait in it: end the whole
        // job (MPI_Abort) rather than leave them there.
        .unwrap_or_else(|e| {
            eprintln!("mpi_guess_bench: rank {}: {e}", ctx.rank);
            ferric_core::parallel::abort_mpi(1)
        });

    let first = times[0];
    let best = times.iter().copied().fold(f64::INFINITY, f64::min);
    let (first_max, _) = ctx.all_reduce_extremes(first);
    let (best_max, _) = ctx.all_reduce_extremes(best);
    let (hh, hl) = ctx.all_reduce_extremes((hash >> 32) as f64);
    let (lh, ll) = ctx.all_reduce_extremes((hash & 0xffff_ffff) as f64);
    let agree = hh == hl && lh == ll;
    if ctx.is_root() {
        println!(
            "mol={xyz} basis={basis} layout={}x{threads} reps={reps} first_max={first_max:.4}s \
             best_max={best_max:.4}s guess_fnv=0x{hash:016x} ranks_agree={agree}",
            ctx.size
        );
    }
    // Every rank reaches this point with the same verdict (it follows a
    // reduction), so all of them finalize; `mpirun` then exits 0 or 1.
    ferric_core::parallel::finalize_mpi();
    if !agree {
        eprintln!("ranks built different guess bits");
        std::process::exit(1);
    }
}
