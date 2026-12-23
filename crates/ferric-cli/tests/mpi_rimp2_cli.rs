//! `kind = "rimp2"` under `mpirun`: the CLI's RI-MP2 stage runs DISTRIBUTED
//! (once, collectively: `ferric_mp2::mpi_rimp2::run_mpi_ri_mp2`) instead of
//! the whole serial stage on every rank, and gives the single-rank energy.
//!
//! Launched like the other MPI test binaries:
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cli --features mpi \
//!       --test mpi_rimp2_cli --no-run
//!   mpirun -np 2 <bin> --nocapture --test-threads=1
//!
//! The CLI runs in-process (`ferric_cli::try_run`), each rank with its own
//! `--json` run log. What is asserted:
//!   * every rank completed exactly one distributed stage under >1 rank, and
//!     none under one rank (`ferric_mp2::mpi_rimp2::distributed_runs`);
//!   * rank 0's run-log `rimp2` result: `e_corr` equals the single-rank value
//!     (see `E_CORR_NP1`), and its `mpi` record names the rank count.
//! How many result blocks are PRINTED is the process-level stdout gate's
//! business, not this stage's.

#![cfg(feature = "mpi")]

use ferric_core::parallel::ParallelContext;

/// `e_corr` of this input from `mpirun -np 1` (the serial stage). The
/// reference SCF is exact J/K (`[scf] jk = "exact"`), whose shell-pair stripe
/// is the same build under any rank count up to the order of the J/K sums
/// (the default RI-JK route switches DF-K layout with the rank count, which
/// moves E_corr by ~2e-7 Eh and is not this stage's doing); the ranks'
/// re-associated sums can still move the converged density in the last
/// digits, which `E_CORR_TOL` bounds (measured: np 2 and np 3 both give
/// -0.204033455649788, 7.2e-12 Eh from np 1; the stage itself is bit-exact
/// on a fixed reference, see `mpi_rimp2_banding`).
const E_CORR_NP1: f64 = -0.204_033_455_657_011;
const E_CORR_TOL: f64 = 1e-10;

fn rimp2_input(dir: &std::path::Path) -> std::path::PathBuf {
    let xyz = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/water.xyz"
    );
    let toml = format!(
        "[molecule]\nxyz = \"{xyz}\"\n\n[basis]\nname = \"cc-pvdz\"\n\n[method]\nkind = \"rimp2\"\n\n\
         [mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n[scf]\njk = \"exact\"\n"
    );
    let path = dir.join("water_rimp2.toml");
    std::fs::write(&path, toml).unwrap();
    path
}

#[test]
fn mpi_rimp2_cli_runs_the_stage_distributed_water() {
    let ctx = ParallelContext::new();
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("mpi_rimp2_cli_np{}_rank{}", ctx.size, ctx.rank));
    std::fs::create_dir_all(&dir).unwrap();
    let input = rimp2_input(&dir);
    let log = dir.join("run.jsonl");
    let _ = std::fs::remove_file(&log);

    let before = ferric_mp2::mpi_rimp2::distributed_runs();
    ferric_cli::try_run(vec![
        "ferric".into(),
        "--json".into(),
        log.to_string_lossy().into_owned(),
        input.to_string_lossy().into_owned(),
    ])
    .unwrap();
    let ran = ferric_mp2::mpi_rimp2::distributed_runs() - before;
    let mut all = [ran as f64];
    ctx.all_reduce_sum(&mut all);
    eprintln!(
        "[cli] rank {}/{}: distributed stages here {ran}, over all ranks {}",
        ctx.rank, ctx.size, all[0]
    );
    let want = if ctx.reduces() { 1 } else { 0 };
    assert_eq!(ran, want, "rank {}: distributed RI-MP2 stages", ctx.rank);
    assert_eq!(
        all[0] as usize,
        want * ctx.size,
        "every rank joins the one stage"
    );

    // Only the root reads the log. A rank that left before it would exit without
    // MPI_Finalize, and mpirun then kills the root at work.
    if !ctx.is_root() {
        ctx.all_true(true, "test: every rank done");
        return;
    }
    let text = std::fs::read_to_string(&log).unwrap();
    let rec: serde_json::Value = text
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|v| v["record"] == "result" && v["kind"] == "rimp2")
        .unwrap_or_else(|| panic!("no rimp2 result in the run log:\n{text}"));
    let e_corr = rec
        .pointer("/components/e_corr")
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| panic!("no e_corr in {rec}"));
    let mpi = rec.pointer("/components/mpi").cloned();
    eprintln!(
        "[cli] rank 0/{}: e_corr = {e_corr:.15} (0x{:016x})  mpi = {mpi:?}",
        ctx.size,
        e_corr.to_bits()
    );
    if ctx.reduces() {
        let mpi = mpi.expect("distributed run logs an mpi record");
        assert_eq!(mpi["ranks"].as_u64(), Some(ctx.size as u64), "{mpi}");
        assert_eq!(mpi["distributed"].as_bool(), Some(true), "{mpi}");
    }
    assert!(
        (e_corr - E_CORR_NP1).abs() <= E_CORR_TOL,
        "rimp2 e_corr {e_corr:.15} vs single-rank {E_CORR_NP1:.15}"
    );
    ctx.all_true(true, "test: every rank done");
}
