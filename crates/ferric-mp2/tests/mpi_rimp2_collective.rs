//! Collective safety of the distributed RI-MP2 entry points under a real
//! `mpirun`: a rank-local failure before the stage's first collective is
//! reported on every rank (no rank waits alone), and the serial fallback
//! returns the shared reference's total energy on every rank.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-mp2 --features mpi \
//!     --test mpi_rimp2_collective --no-run
//! mpirun --bind-to none -np 2 <bin> --nocapture --test-threads=1
//! ```
//!
//! The libtest harness owns `main` (no `finalize_mpi`), so `mpirun` exits
//! non-zero even when every rank passes; read the `test result:` lines.

#![cfg(feature = "mpi")]

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mpi_rimp2::{
    fail_rank_pool, mpi_ri_mp2_memory_figures, run_mpi_ri_mp2, share_reference,
};
use ferric_mp2::rimp2::RiMp2Config;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[path = "common/mpi_watchdog.rs"]
mod mpi_watchdog;
use mpi_watchdog::Watchdog;

/// The process-wide pool-failure hook reaches every test of this binary:
/// one at a time, whatever `--test-threads` says.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Water / cc-pVDZ / cc-pVDZ-RI with a collective RHF.
struct Water {
    ctx: ParallelContext,
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ferric_scf::ScfResult,
}

fn water() -> Water {
    let ctx = ParallelContext::default();
    let mol = Molecule::parse_xyz(
        "3\nH2O\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
        0,
        1,
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    Water {
        ctx,
        mol,
        obs,
        dfbs,
        rhf,
    }
}

/// The last rank's rank pool fails to build. Every rank must return an
/// error from the stage within the watchdog's time (before, that rank
/// returned while its peers waited in the first budget reduction). The memory
/// figures are for one worker per rank and build no pool, so on every rank
/// they must be the ones of a healthy run, asked from 1 thread or from 4. The
/// watchdog stays armed through the result vote.
#[test]
fn mpi_rimp2_collective_one_rank_pool_failure() {
    let _serial = one_at_a_time();
    let w = water();
    let ctx = w.ctx;
    let op = Operator::coulomb();
    let cfg = RiMp2Config::default();
    let failing = ctx.rank + 1 == ctx.size;
    let dog = Watchdog::arm(300, "one rank's pool fails");
    let memory_figures = || mpi_ri_mp2_memory_figures(&ctx, &w.mol, &w.obs, &w.dfbs, &cfg);
    let healthy = memory_figures().unwrap();
    let on_threads = [1, 4].map(|n| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build();
        pool.unwrap().install(memory_figures).unwrap()
    });
    fail_rank_pool(failing);
    let run = run_mpi_ri_mp2(&ctx, &w.mol, &w.obs, &w.dfbs, op, &w.rhf, &cfg)
        .err()
        .map(|e| e.to_string());
    let figures = memory_figures().map_err(|e| e.to_string());
    fail_rank_pool(false);
    eprintln!(
        "[pool failure] rank {}/{}: run {run:?}, figures {figures:?}",
        ctx.rank, ctx.size
    );
    // One rank (no reducing world) runs the serial stage on the caller's
    // pool.
    let run_ok = !ctx.reduces() || run.is_some();
    let same = figures == Ok(healthy) && on_threads == [healthy; 2];
    let all = ctx.all_true(run_ok && same, "test: run ok");
    dog.disarm();
    assert!(
        run_ok,
        "rank {}: the stage did not report the failure",
        ctx.rank
    );
    assert_eq!(
        figures,
        Ok(healthy),
        "rank {}: the memory figures depend on the rank pool",
        ctx.rank
    );
    assert_eq!(
        on_threads, [healthy; 2],
        "rank {}: the memory figures depend on the thread count",
        ctx.rank
    );
    assert!(
        all,
        "some rank did not report the pool failure, or changed its figures"
    );
}

/// Every rank's total energy is the SHARED reference energy plus the
/// correlation it was computed from, on both routes: distributed, and the
/// serial fallback (a budget between the serial stage's need and the
/// smallest distributed one). Each rank is handed a reference whose energy
/// differs from rank 0's by `rank * 1e-6`, as ranks' own SCF energies can
/// differ in the last bits. Both routes and the figures run inside one
/// one-thread pool, so the window does not depend on `RAYON_NUM_THREADS`.
#[test]
fn mpi_rimp2_collective_total_energy_uses_the_shared_reference() {
    let _serial = one_at_a_time();
    let w = water();
    let ctx = w.ctx;
    let op = Operator::coulomb();
    let dog = Watchdog::arm(300, "total energy on both routes");
    let mut mine = w.rhf.clone();
    mine.energy += ctx.rank as f64 * 1e-6;
    let shared = share_reference(&ctx, &mine);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let cfg = RiMp2Config::default();
        let (smallest, serial) =
            mpi_ri_mp2_memory_figures(&ctx, &w.mol, &w.obs, &w.dfbs, &cfg).unwrap();
        let fallback = RiMp2Config::default()
            .with_memory_budget_bytes(serial + smallest.saturating_sub(serial) / 2);
        for (route, cfg) in [("distributed", &cfg), ("fallback", &fallback)] {
            let r = run_mpi_ri_mp2(&ctx, &w.mol, &w.obs, &w.dfbs, op, &mine, cfg).unwrap();
            eprintln!(
                "[total energy] rank {}/{} {route}: distributed={} total 0x{:016x} shared E \
                 0x{:016x} own E 0x{:016x} corr 0x{:016x}",
                ctx.rank,
                ctx.size,
                r.distributed,
                r.total_energy.to_bits(),
                shared.energy.to_bits(),
                mine.energy.to_bits(),
                r.mp2_corr.to_bits()
            );
            if ctx.reduces() {
                assert!(
                    serial < smallest,
                    "no fallback window: {serial} >= {smallest}"
                );
                assert_eq!(
                    r.distributed,
                    route == "distributed",
                    "{route}: wrong route"
                );
            }
            assert_eq!(
                r.total_energy.to_bits(),
                (shared.energy + r.mp2_corr).to_bits(),
                "rank {} {route}: total energy is not the shared reference's",
                ctx.rank
            );
        }
    });
    // The fallback ends without a collective. A rank that left here first would
    // exit without MPI_Finalize, and mpirun then kills the ranks still at work.
    ctx.all_true(true, "test: every rank done");
    dog.disarm();
}
