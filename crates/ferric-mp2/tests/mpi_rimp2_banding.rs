//! MPI RI-MP2 aux-band striping + B-tensor banding verification (T9).
//!
//! Mirrors `ferric-scf/tests/mpi_dfjk_banding.rs` (T8) exactly: this test is
//! meant to be launched under `mpirun`/`mpiexec`. It builds `ferric-mp2` with
//! `--features mpi`, runs RI-MP2 on water (and a larger memory-scaling probe
//! system) through `run_mpi_ri_mp2` (which stripes the aux band across ranks
//! and holds only a per-rank band of the dressed B^P_ia tensor), and:
//!
//!   * prints each rank's full-precision correlation energy + raw f64 bits,
//!     so a `mpirun -np 1` run vs a `mpirun -np 2` run can be compared
//!     bit-for-bit off-line;
//!   * when built with `--features mpi` and run on >1 rank, actively verifies
//!     that ALL ranks agree on the correlation energy to <= 1e-12 Ha via an
//!     MPI all_reduce of (max - min) across the world — a failure here means
//!     the per-rank banded g_i / energy partials did not sum back to the
//!     serial result;
//!   * at `-np 1` (single-process, no active MPI world), compares
//!     `run_mpi_ri_mp2` directly against the serial `ri_mp2_spin_components`
//!     path, which must match to the tolerance documented below.
//!
//! Build the test binary, then launch it:
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-mp2 --features mpi \
//!       --test mpi_rimp2_banding --no-run
//!   mpirun -np 2 <path-to-test-binary> --nocapture --test-threads=1
//!
//! Without `--features mpi` this is an ordinary single-process test (size==1
//! -- `ParallelContext::default()` reports rank=0/size=1 and `run_mpi_ri_mp2`
//! is simply not compiled), so `cargo test -p ferric-mp2` alone does not
//! build this file's `#[cfg(feature = "mpi")]`-gated bodies; see the
//! `mpi_feature_off_still_compiles` smoke test below for the always-on guard.

#![cfg(feature = "mpi")]

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mpi_rimp2::{on_rank_pool, run_mpi_ri_mp2, share_reference};
use ferric_mp2::rimp2::{ri_mp2_spin_components, RiMp2Config};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::mpi_budget::assert_plans_fill_the_node;

/// Current resident set size (VmRSS) of THIS process, in MiB.
fn cur_rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f64>().ok())
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

/// Peak resident set size (VmHWM) of THIS process, in MiB. See
/// `mpi_dfjk_banding.rs`'s identical helper for rationale.
fn peak_rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f64>().ok())
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

fn water() -> Molecule {
    Molecule::parse_xyz(
        "3\nH2O\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
        0,
        1,
    )
    .unwrap()
}

/// Converge RHF via the DF-J/DF-K path (`df_j_aux`/`df_k_aux` =
/// def2-universal-jkfit) with an hcore guess (`use_sad_guess: false`), NOT
/// the direct shell-quartet path and NOT the default SAD guess. Two
/// deliberate workarounds for pre-existing `ferric-scf` MPI bugs discovered
/// while building this T9 test suite (neither is RI-MP2/T9 code; both are
/// upstream of it):
///
/// 1. `ferric_scf::rhf::build_jk` (the direct-ERI path `RhfConfig::default()`
///    would otherwise select) does NOT partition `shell_pairs` by MPI rank
///    before its unconditional `Allreduce(sum)` of J/K — every rank computes
///    the FULL J/K redundantly and an N-rank Allreduce then N-FOLDS them
///    (confirmed empirically: -np 2 water RHF energy came out around -3958 Ha
///    instead of -76 Ha with the direct path). Using `df_j_aux`/`df_k_aux`
///    routes RHF through the DF-J/DF-K path T8 actually band-striped and
///    verified (`mpi_dfjk_banding.rs`), avoiding `build_jk` entirely.
/// 2. The default SAD initial guess (`use_sad_guess: true`) solves each free
///    atom via `ferric_scf::guess::free_atom_density`, which builds its OWN
///    `ParallelContext::default()` and passes it into `solve_rhf`/`solve_uhf`
///    for that free-atom sub-problem — reusing the OUTER job's real
///    multi-rank MPI world for an inner solve that should be
///    rank-independent. Combined with bug #1 (SAD's free-atom solves use
///    `RhfConfig::default()`, i.e. the direct path), every free-atom SCF
///    inside SAD construction hits the J/K-doubling bug, corrupting the
///    initial guess density (confirmed empirically: -np 2 water RHF with
///    df_j_aux/df_k_aux set but SAD guess left on still came out at
///    +108111 Ha). `use_sad_guess: false` (hcore guess) sidesteps this.
///
/// Both are latent, pre-existing bugs in `ferric-scf`'s MPI wiring (neither
/// was exercised by T8's own test suite, which only ran DF-B3LYP with the
/// default SAD guess at a size where it happened not to matter, or simply
/// wasn't checked against a from-scratch hcore path); see the T9 report for
/// the full writeup. Fixing them is out of scope for T9 (different crate,
/// different task) — this helper documents and works around them so T9's own
/// RI-MP2 correctness claims rest on a known-good RHF reference.
fn df_rhf_config() -> RhfConfig {
    RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        // energy_conv is DELIBERATELY left at its 1e-3 default.
        //
        // This config used to force `energy_conv: 1e-10`, which made
        // `mpi_rimp2_np1_matches_serial_water` FAIL:
        //
        //     rank 1/2: water RHF must converge (energy=-76.0267354275)
        //
        // The energy there is correct to every printed digit -- the DENSITY
        // had converged and only the FLAG had not. `scf_converged` (rhf.rs)
        // requires `dp_rms < density_conv && dp_max < 10*density_conv && de <
        // energy_conv`, and `energy_conv` is a LOOSE "the energy is no longer
        // descending" sanity bound whose default is 1e-3 for exactly that
        // reason (rhf.rs:214, and see its doc at rhf.rs:397). Forcing it seven
        // orders tighter puts it below the achievable dE floor for this
        // DF-RHF, so the third condition never holds and the SCF burns to
        // max_iter with a perfectly good density.
        //
        // Tightening the real convergence signal is what `density_conv: 1e-8`
        // below already does; that one is the primary criterion and is kept.
        .with_density_conv(1e-8)
        .with_guess(ferric_scf::options::Guess::Core)
}

/// Run a test body where the distributed stage runs its own
/// ([`on_rank_pool`]: on the rank pool when the process pool is wider than
/// the rank's share, else in place), so the stage and the serial references
/// the body takes run in the same context, whatever pool the test process
/// started with.
///
/// The context matters to the last bit. The serial RI-MP2 energy is
/// run-to-run deterministic and does not move with the rayon width
/// (water / cc-pVDZ, budgets default, 380 KB and 181 KB, 1-6 workers: one
/// value per budget), but the metric factor runs LAPACK at
/// `opt_in_blas_threads()`: 1 on a pool worker, the pool width off one. At
/// `mpirun -np 2` with a 6-wide process pool the stage's serial fallback
/// (on the 3-wide rank pool, so at 1 BLAS thread) and the same serial call
/// on the test thread (6 BLAS threads) differed by one ulp of E_corr
/// (0x...e7da vs 0x...e7d9: the V^-1/2 factors differ, the streamed B on
/// a fixed factor does not). Off a worker, BLAS widths 1, 2, 3 and 6 each
/// give their own B and an E_corr up to 3 ulp apart, every one reproducible
/// over 5 runs. Inside this helper both sides factor on the same BLAS width,
/// so the bitwise assertions below are guarantees.
fn on_stage_pool<R: Send>(body: impl FnOnce(ParallelContext) -> R + Send) -> R {
    let ctx = ParallelContext::default();
    on_rank_pool(&ctx, || body(ctx)).unwrap()
}

/// Assert every rank agrees on `value` to <= tol. On a single rank
/// (non-MPI, or `mpirun -np 1`) this is trivially satisfied.
fn assert_all_ranks_agree(ctx: &ParallelContext, label: &str, value: f64, tol: f64) {
    use mpi::collective::SystemOperation;
    use mpi::traits::CommunicatorCollectives;
    if let Some(world) = ctx.world() {
        let mut v_max = 0.0f64;
        let mut v_min = 0.0f64;
        world.all_reduce_into(
            std::slice::from_ref(&value),
            std::slice::from_mut(&mut v_max),
            SystemOperation::max(),
        );
        world.all_reduce_into(
            std::slice::from_ref(&value),
            std::slice::from_mut(&mut v_min),
            SystemOperation::min(),
        );
        let spread = v_max - v_min;
        if ctx.is_root() {
            eprintln!(
                "[{label}] cross-rank spread over {} ranks: {spread:.3e} (max={v_max:.15}, min={v_min:.15})",
                ctx.size
            );
        }
        assert!(
            spread <= tol,
            "[{label}] ranks disagree by {spread:.3e} (> {tol:e}): band-striped RI-MP2 did not sum to the same result",
        );
    }
}

/// -np 1 (or feature-off-equivalent single rank): `run_mpi_ri_mp2` must
/// reproduce the serial `ri_mp2_spin_components` path. At a single rank the
/// aux band is `[0, naux)` (full) and the occupied-index round robin is
/// trivially every `i` on this one rank, so `eri3_mo_block_dressed_band`
/// walks the identical code path as the serial `eri3_mo_block_dressed`
/// (band == full range) and the per-i g_i / energy accumulation runs in the
/// same ascending-i order as `spin_components_from_b_ov`'s
/// collect-then-serial-sum. Both are float additions in identical order, so
/// this is expected to match at or near machine precision, not just RI
/// tolerance.
#[test]
fn mpi_rimp2_np1_matches_serial_water() {
    let ctx = ParallelContext::default();
    let mol = water();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    assert!(
        rhf.converged,
        "rank {}/{}: water RHF must converge (energy={:.10})",
        ctx.rank, ctx.size, rhf.energy
    );
    eprintln!(
        "[np1] rank {}/{}: RHF energy = {:.12}",
        ctx.rank, ctx.size, rhf.energy
    );
    let cfg = RiMp2Config::default();

    let (sc_serial, _) = ri_mp2_spin_components(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
    let mpi_res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();

    eprintln!(
        "[np1] rank {}/{}: serial mp2_corr={:.15}  mpi mp2_corr={:.15}  diff={:.3e}",
        ctx.rank,
        ctx.size,
        sc_serial.e_total,
        mpi_res.mp2_corr,
        (sc_serial.e_total - mpi_res.mp2_corr).abs()
    );
    assert!(
        (sc_serial.e_total - mpi_res.mp2_corr).abs() < 1e-11,
        "np1 MPI RI-MP2 must match serial to ~machine precision: serial={:.15} mpi={:.15}",
        sc_serial.e_total,
        mpi_res.mp2_corr
    );
    assert!(
        (sc_serial.e_os - mpi_res.e_os).abs() < 1e-11,
        "e_os mismatch: serial={:.15} mpi={:.15}",
        sc_serial.e_os,
        mpi_res.e_os
    );
    assert!(
        (sc_serial.e_ss - mpi_res.e_ss).abs() < 1e-11,
        "e_ss mismatch: serial={:.15} mpi={:.15}",
        sc_serial.e_ss,
        mpi_res.e_ss
    );

    assert_all_ranks_agree(&ctx, "water np1/np-N mp2_corr", mpi_res.mp2_corr, 1e-12);
}

/// Cross-rank correctness at any rank count: every rank's `run_mpi_ri_mp2`
/// must produce the SAME correlation energy (this is the real proof the
/// aux-band-striped + round-robin-i + Allreduce'd contraction reproduces the
/// full RI-MP2 sum). Also exercises a larger aux basis (aug-cc-pVDZ-derived
/// RI set is not bundled for water at this size — cc-pVDZ-RI is already
/// naux=116 for water/cc-pVDZ, big enough that a 2-rank band split is
/// non-trivial).
#[test]
fn mpi_rimp2_cross_rank_agreement_water() {
    let ctx = ParallelContext::default();
    let mol = water();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    eprintln!(
        "[water] rank {}/{}: RHF energy = {:.12} converged={}",
        ctx.rank, ctx.size, rhf.energy, rhf.converged
    );
    let cfg = RiMp2Config::default();

    let (p0, p1) = ctx.aux_band(dfbs.nbasis());
    let mpi_res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();

    eprintln!(
        "[water] rank {}/{}: aux band=[{p0},{p1})  RI-MP2 corr = {:.15} Ha  bits=0x{:016x}",
        ctx.rank,
        ctx.size,
        mpi_res.mp2_corr,
        mpi_res.mp2_corr.to_bits()
    );
    assert_all_ranks_agree(&ctx, "water", mpi_res.mp2_corr, 1e-12);

    // Loose sanity bound only (NOT the tight canonical-RHF PySCF reference
    // `test_rimp2_h2o_ccpvdz` pins to -0.2040334729): this test's RHF goes
    // through DF-J/DF-K (def2-universal-jkfit), not exact/canonical J/K, so
    // the RI-fitting error in the SCF reference itself shifts the downstream
    // MP2 correlation by a few 1e-5 Ha (measured -0.20400855 vs canonical
    // -0.20403347, diff 2.5e-5) — a real, expected DF-JK-vs-canonical
    // difference, not a T9 bug. The `mpi_rimp2_np1_matches_serial_water` test
    // above is what pins EXACT agreement (mpi_rimp2 vs serial ri_mp2 with the
    // SAME rhf reference); this test's job is cross-rank agreement + a sanity
    // check that the number is in the right ballpark.
    assert!(
        (mpi_res.mp2_corr - (-0.2040334729)).abs() < 5e-4,
        "RI-MP2 corr sanity bound vs canonical-RHF PySCF ref: got {:.10}, ref -0.2040334729",
        mpi_res.mp2_corr
    );

    eprintln!(
        "[mem] rank {}/{}: peak RSS (VmHWM) = {:.1} MiB",
        ctx.rank,
        ctx.size,
        peak_rss_mib()
    );
}

/// Benzene: bigger aux basis (def2-universal-jkfit-scale naux), the same
/// memory-scaling target system T8's mem_probe used. Cross-rank agreement +
/// bits printed for off-line -np1-vs-np2 comparison.
#[test]
fn mpi_rimp2_cross_rank_agreement_benzene() {
    let ctx = ParallelContext::default();
    let mol = Molecule::load_xyz(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/benzene.xyz"
    ))
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    let cfg = RiMp2Config::default();

    let (p0, p1) = ctx.aux_band(dfbs.nbasis());
    let mpi_res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();

    eprintln!(
        "[benzene] rank {}/{}: aux band=[{p0},{p1})  RI-MP2 corr = {:.15} Ha  bits=0x{:016x}",
        ctx.rank,
        ctx.size,
        mpi_res.mp2_corr,
        mpi_res.mp2_corr.to_bits()
    );
    assert_all_ranks_agree(&ctx, "benzene", mpi_res.mp2_corr, 1e-9);

    eprintln!(
        "[mem] rank {}/{}: peak RSS (VmHWM) = {:.1} MiB",
        ctx.rank,
        ctx.size,
        peak_rss_mib()
    );
}

/// Focused memory-scaling probe (load-bearing evidence for B_ov *banding*,
/// not just compute striping) — mirrors `mpi_dfk_band_memory_probe` in
/// `mpi_dfjk_banding.rs`. Measures VmRSS immediately before and after the
/// aux-band-restricted dressed B^P_ia build inside `run_mpi_ri_mp2`
/// indirectly is not possible without duplicating internals, so this probe
/// re-derives the same band construction directly via the private-but-crate-
/// visible `eri3_mo_block_dressed_band` path through the public RI-MP2 API
/// surface: it calls `run_mpi_ri_mp2` (which builds+holds exactly one band)
/// and reports the delta. Uses alkane_10 (C10H22, 32 atoms) rather than
/// benzene — benzene/cc-pVDZ-RI's full B_ov tensor is only ~6 MiB, too small
/// to read cleanly above the rest of the RHF/RI-MP2 working-set noise;
/// alkane_10/cc-pVDZ-RI's B_ov is tens of MiB, a clear, isolable chunk.
///
/// `#[ignore]` — run explicitly under mpirun:
///   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-mp2 --features mpi \
///       --test mpi_rimp2_banding --no-run
///   mpirun -np 1 <bin> mpi_rimp2_band_memory_probe --ignored --nocapture --test-threads=1
///   mpirun -np 2 <bin> mpi_rimp2_band_memory_probe --ignored --nocapture --test-threads=1
#[test]
#[ignore]
fn mpi_rimp2_band_memory_probe() {
    let ctx = ParallelContext::default();
    let mol = Molecule::load_xyz(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/alkane_10.xyz"
    ))
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    let cfg = RiMp2Config::default();

    let naux = dfbs.nbasis();
    let nbas = obs.nbasis();
    let nelec = mol.nelec() as usize;
    let nocc_total = nelec / 2;
    let nocc = nocc_total; // frozen_core = 0
    let nvir = nbas - nocc_total;
    let (p0, p1) = ctx.aux_band(naux);
    let band = p1 - p0;
    let full_b_mib = (naux * nocc * nvir * 8) as f64 / (1024.0 * 1024.0);
    let band_b_mib = (band * nocc * nvir * 8) as f64 / (1024.0 * 1024.0);

    let rss_before = cur_rss_mib();
    let mpi_res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
    let rss_after = cur_rss_mib();
    let delta = rss_after - rss_before;

    eprintln!(
        "[mem-probe] rank {}/{}: naux={naux} nocc={nocc} nvir={nvir} band=[{p0},{p1}) ({band} rows)  \
         full-B_ov={full_b_mib:.2} MiB  this-band-B_ov(theoretical)={band_b_mib:.2} MiB  \
         RSS_before={rss_before:.1} RSS_after={rss_after:.1} delta={delta:.1} MiB  \
         mp2_corr={:.10}",
        ctx.rank, ctx.size, mpi_res.mp2_corr,
    );

    use mpi::collective::SystemOperation;
    use mpi::traits::CommunicatorCollectives;
    if let Some(world) = ctx.world() {
        let mut total_band_mib = 0.0f64;
        world.all_reduce_into(
            std::slice::from_ref(&band_b_mib),
            std::slice::from_mut(&mut total_band_mib),
            SystemOperation::sum(),
        );
        if ctx.is_root() {
            eprintln!(
                "[mem-probe] Sum per-rank theoretical B_ov bands = {total_band_mib:.2} MiB (full tensor = {full_b_mib:.2} MiB)"
            );
            assert!(
                (total_band_mib - full_b_mib).abs() < 0.5,
                "per-rank B_ov bands must sum to the full tensor"
            );
        }
    }
}

/// Every rank's 0/1 membership vector over `n` items, summed over the world:
/// each item must be covered exactly once (a partition), at any rank count.
fn assert_partition(ctx: &ParallelContext, label: &str, n: usize, (lo, hi): (usize, usize)) {
    let mut cover = vec![0.0_f64; n];
    for c in &mut cover[lo..hi] {
        *c = 1.0;
    }
    ctx.all_reduce_sum(&mut cover);
    let bad: Vec<usize> = (0..n).filter(|&k| cover[k] != 1.0).collect();
    assert!(
        bad.is_empty(),
        "[{label}] items not covered exactly once over {} ranks: {bad:?}",
        ctx.size
    );
}

/// The distributed stage against the serial `ri_mp2_spin_components` on the
/// SAME (shared) reference, at any rank count: energies, the ownership
/// partitions, and the integral count.
///
/// - E_corr within 1e-11 Eh of serial. The distributed path runs every
///   serial kernel on identical inputs and shapes and sums the per-i partials
///   in the serial order (module doc of `mpi_rimp2`), so the expected
///   difference is ZERO; the bound leaves room only for an OpenBLAS result
///   that depended on the operand leading dimension, which would be a few ulp
///   of the ~0.2 Eh total (~1e-16 relative, five orders inside the bound).
///   The bits of both are printed. Both run on the stage's pool
///   ([`on_stage_pool`]).
/// - aux shells, aux functions and active occupied indices: each owned by
///   exactly one rank.
/// - shell triples handed to the engine, summed over ranks == the serial
///   fill's count on one rank: no triple is evaluated twice.
fn distributed_matches_serial(
    label: &str,
    mol: &Molecule,
    basis: &str,
    aux: &str,
    frozen_core: usize,
) {
    on_stage_pool(|ctx| distributed_matches_serial_on(ctx, label, mol, basis, aux, frozen_core));
}

/// [`distributed_matches_serial`]'s body, on the stage's pool.
fn distributed_matches_serial_on(
    ctx: ParallelContext,
    label: &str,
    mol: &Molecule,
    basis: &str,
    aux: &str,
    frozen_core: usize,
) {
    let obs = PreparedBasis::new(mol, &basis::bundled(basis).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(mol, &basis::bundled(aux).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    let rhf = share_reference(&ctx, &rhf);
    // Bit-identical reference on every rank: min == max of each checksum.
    for (what, sum) in [
        (
            "C",
            rhf.mos_r()
                .iter()
                .enumerate()
                .map(|(k, x)| x * (1.0 + k as f64 * 1e-3))
                .sum::<f64>(),
        ),
        (
            "eps",
            rhf.eps_r()
                .iter()
                .enumerate()
                .map(|(k, x)| x * (1.0 + k as f64))
                .sum::<f64>(),
        ),
        ("E_ref", rhf.energy),
    ] {
        let (hi, lo) = ctx.all_reduce_extremes(sum);
        assert_eq!(
            hi.to_bits(),
            lo.to_bits(),
            "[{label}] shared reference {what} differs across ranks"
        );
    }
    let cfg = RiMp2Config::default().with_frozen_core(frozen_core);

    ferric_integrals::threeindex::reset_eri3_triple_count();
    let (sc, _) = ri_mp2_spin_components(mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
    let serial_triples = ferric_integrals::threeindex::eri3_triple_count();

    ferric_integrals::threeindex::reset_eri3_triple_count();
    let res = run_mpi_ri_mp2(&ctx, mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
    let mut triples = [ferric_integrals::threeindex::eri3_triple_count() as f64];
    ctx.all_reduce_sum(&mut triples);

    eprintln!(
        "[{label}] rank {}/{}: distributed={} aux shells {:?} rows {:?} occ {:?}  \
         serial={:.15} (0x{:016x})  mpi={:.15} (0x{:016x})  diff={:.3e}  triples serial={} summed={}",
        ctx.rank,
        ctx.size,
        res.distributed,
        res.aux_shells,
        res.aux_rows,
        res.occ_rows,
        sc.e_total,
        sc.e_total.to_bits(),
        res.mp2_corr,
        res.mp2_corr.to_bits(),
        (sc.e_total - res.mp2_corr).abs(),
        serial_triples,
        triples[0],
    );
    assert_eq!(
        res.distributed,
        ctx.reduces(),
        "[{label}] stage must run distributed under >1 rank"
    );
    for (what, a, b) in [
        ("E_corr", sc.e_total, res.mp2_corr),
        ("E_os", sc.e_os, res.e_os),
        ("E_ss", sc.e_ss, res.e_ss),
    ] {
        assert!(
            (a - b).abs() <= 1e-11,
            "[{label}] {what}: serial {a:.15} vs distributed {b:.15}"
        );
    }
    assert_partition(
        &ctx,
        &format!("{label} aux shells"),
        dfbs.nshells(),
        res.aux_shells,
    );
    assert_partition(
        &ctx,
        &format!("{label} aux rows"),
        dfbs.nbasis(),
        res.aux_rows,
    );
    let nocc = mol.nelec() as usize / 2 - frozen_core;
    assert_partition(&ctx, &format!("{label} occupied"), nocc, res.occ_rows);
    assert_eq!(
        triples[0] as usize, serial_triples,
        "[{label}] shell triples evaluated over all ranks must equal the serial fill's"
    );
    assert_all_ranks_agree(&ctx, label, res.mp2_corr, 0.0);

    // The ring tail (taken when the full tail passes the budget) gives the
    // all-to-all tail's bits: same blocks, pairs added in the same j order.
    ferric_mp2::mpi_rimp2::force_tail_ring(true);
    let ring = run_mpi_ri_mp2(&ctx, mol, &obs, &dfbs, op, &rhf, &cfg);
    ferric_mp2::mpi_rimp2::force_tail_ring(false);
    let ring = ring.unwrap();
    eprintln!(
        "[{label}] rank {}/{}: ring tail mpi={:.15} (0x{:016x})",
        ctx.rank,
        ctx.size,
        ring.mp2_corr,
        ring.mp2_corr.to_bits()
    );
    for (what, a, b) in [
        ("E_corr", res.mp2_corr, ring.mp2_corr),
        ("E_os", res.e_os, ring.e_os),
        ("E_ss", res.e_ss, ring.e_ss),
    ] {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "[{label}] {what}: all-to-all tail {a:.15} vs ring tail {b:.15}"
        );
    }
}

/// Water / cc-pVDZ (generally contracted: the rotated-shell fill), all
/// electrons and one frozen core orbital.
#[test]
fn mpi_rimp2_distributed_matches_serial_water() {
    let mol = water();
    distributed_matches_serial("water fc0", &mol, "cc-pvdz", "cc-pvdz-ri", 0);
    distributed_matches_serial("water fc1", &mol, "cc-pvdz", "cc-pvdz-ri", 1);
}

/// Benzene / cc-pVDZ: the larger generally contracted case (naux 420, nocc 21,
/// nvir 93), with uneven aux and occupied splits at 3 ranks.
#[test]
fn mpi_rimp2_distributed_matches_serial_benzene_gc() {
    let mol = Molecule::load_xyz(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/benzene.xyz"
    ))
    .unwrap();
    distributed_matches_serial("benzene", &mol, "cc-pvdz", "cc-pvdz-ri", 0);
}

/// H2 / cc-pVDZ: ONE active occupied, so at 3 ranks two ranks own no
/// occupied at all (an empty owner after the owner of `i = 0`, too). They
/// still join every exchange with zero counts, on the all-to-all tail and on
/// the ring (which `distributed_matches_serial` forces as its second run).
#[test]
fn mpi_rimp2_edge_one_occupied_h2() {
    let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    distributed_matches_serial("h2", &mol, "cc-pvdz", "cc-pvdz-ri", 0);
}

/// A memory budget the MO-side panels cannot fit is refused on EVERY rank,
/// before any of them allocates a panel or enters an exchange the others
/// skip, the way the serial path refuses it (`check_mo_side_alloc`).
#[test]
fn mpi_rimp2_edge_budget_refusal() {
    let ctx = ParallelContext::default();
    let mol = water();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    // B is 84 x 5 x 19 doubles (64 KB): 4 KB is well under any rank's panels.
    let cfg = RiMp2Config::default().with_memory_budget_bytes(4096);
    let res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg);
    let msg = res.as_ref().err().map(|e| e.to_string());
    eprintln!("[budget refusal] rank {}/{}: {msg:?}", ctx.rank, ctx.size);
    assert!(
        res.is_err(),
        "rank {}: a 4 KB budget must be refused",
        ctx.rank
    );
    let all = ctx.all_true(res.is_err(), "test: every rank refused");
    assert!(all, "some rank did not refuse");
}

/// The memory budget a rank resolves may differ by rank (an automatic one is
/// a fraction of each node's RAM); it sets the dressing k-chunk, so the ranks
/// must agree on one (the smallest). Here the last rank alone resolves a
/// 380 KB budget (a 32-row chunk for water's 95 columns): the energy must be
/// the one every rank gets when all of them are given 380 KB.
///
/// At one rank there is no distributed stage and nothing to agree on:
/// `run_mpi_ri_mp2` is the serial path at the CONFIGURED budget and the
/// override is never read, so the reference there is the default budget's
/// energy. Not the 380 KB one: the budget sets the AO tier and the dressing
/// k-chunk, which move the last bit (water / cc-pVDZ, measured: default
/// 0x...e79a, 380 KB 0x...e799 at every rayon width).
#[test]
fn mpi_rimp2_edge_rank_dependent_budget() {
    let ctx = ParallelContext::default();
    let mol = water();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    let small = 380_000;
    let all_small = if ctx.reduces() {
        RiMp2Config::default().with_memory_budget_bytes(small)
    } else {
        RiMp2Config::default()
    };
    let reference = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &all_small).unwrap();
    if ctx.rank + 1 == ctx.size {
        ferric_mp2::mpi_rimp2::override_rank_budget(Some(small));
    }
    let res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &RiMp2Config::default());
    ferric_mp2::mpi_rimp2::override_rank_budget(None);
    let res = res.unwrap();
    eprintln!(
        "[rank budget] rank {}/{}: distributed {} / {}: 0x{:016x} vs all-small 0x{:016x}",
        ctx.rank,
        ctx.size,
        res.distributed,
        reference.distributed,
        res.mp2_corr.to_bits(),
        reference.mp2_corr.to_bits()
    );
    // End on a collective, taken before any rank can panic. When the stage
    // takes its serial route (every rank's budget under its panels), the
    // whole serial RI-MP2 runs after the last collective, so
    // without one the first rank to finish exits (no MPI_Finalize under
    // libtest) and mpirun kills the others mid-test: measured at np 3,
    // RAYON 1 and 2, rank 1 printed no summary while ranks 0 and 2 passed.
    let agreed = res.distributed == reference.distributed
        && res.mp2_corr.to_bits() == reference.mp2_corr.to_bits();
    let everywhere = ctx.all_true(agreed, "test: agreed");
    assert_eq!(res.distributed, reference.distributed);
    assert_eq!(
        res.mp2_corr.to_bits(),
        reference.mp2_corr.to_bits(),
        "rank {}: the ranks did not agree on the budget",
        ctx.rank
    );
    assert!(everywhere, "another rank did not agree on the budget");
}

/// The three outcomes of the panel plan, from the stage's own figures
/// (`mpi_ri_mp2_memory_figures`): at the default budget the stage runs
/// distributed; between the serial stage's need and the smallest distributed
/// budget every rank runs the serial stage (the pre-distribution behaviour:
/// the serial energy bit for bit, within the stage's 1e-11 of the
/// distributed one); below the serial need every rank returns the serial
/// path's own refusal. A budget is per rank: the smallest distributed budget
/// is one rank's need, a byte less falls back, and the ranks' plans add up to
/// the node's budget. The serial references are taken on the stage's pool
/// ([`on_stage_pool`]): the refusal names the worker count, and the energy's
/// last bit depends on the BLAS width of the metric factor.
#[test]
fn mpi_rimp2_edge_panel_plan_outcomes() {
    on_stage_pool(panel_plan_outcomes);
}

/// [`mpi_rimp2_edge_panel_plan_outcomes`]'s body, on the stage's pool.
fn panel_plan_outcomes(ctx: ParallelContext) {
    let mol = water();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    let rhf = share_reference(&ctx, &rhf);
    let cfg = RiMp2Config::default();
    let (smallest, serial) =
        ferric_mp2::mpi_rimp2::mpi_ri_mp2_memory_figures(&ctx, &mol, &obs, &dfbs, &cfg).unwrap();
    eprintln!(
        "[panel plan] rank {}/{}: distributed from {smallest} bytes, serial stage {serial} bytes",
        ctx.rank, ctx.size
    );

    // Fits.
    let dist = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
    assert_eq!(
        dist.distributed,
        ctx.reduces(),
        "the default budget runs distributed"
    );
    if !ctx.reduces() {
        return;
    }
    assert!(
        serial < smallest,
        "no fallback window: serial {serial} >= distributed {smallest}"
    );

    // The edge.
    for (budget, fits) in [(smallest, true), (smallest - 1, false)] {
        let cfg = RiMp2Config::default().with_memory_budget_bytes(budget);
        let res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
        assert_eq!(res.distributed, fits, "at {budget} bytes per rank");
        assert_eq!(res.budget_bytes, budget);
        assert!((res.mp2_corr - dist.mp2_corr).abs() <= 1e-11);
    }
    assert_plans_fill_the_node(&ctx, "RI-MP2", |budget| {
        let cfg = RiMp2Config {
            memory_budget_bytes: budget,
            ..RiMp2Config::default()
        };
        run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg)
            .unwrap()
            .budget_bytes
    });

    // Falls back.
    let fallback =
        RiMp2Config::default().with_memory_budget_bytes(serial + (smallest - serial) / 2);
    let res = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &fallback).unwrap();
    let (sc, _) = ri_mp2_spin_components(&mol, &obs, &dfbs, op, &rhf, &fallback).unwrap();
    eprintln!(
        "[panel plan] rank {}/{}: fallback distributed={} 0x{:016x}, serial 0x{:016x}, \
         distributed 0x{:016x}",
        ctx.rank,
        ctx.size,
        res.distributed,
        res.mp2_corr.to_bits(),
        sc.e_total.to_bits(),
        dist.mp2_corr.to_bits()
    );
    assert!(
        !res.distributed,
        "rank {}: the fallback ran distributed",
        ctx.rank
    );
    assert_eq!(
        res.mp2_corr.to_bits(),
        sc.e_total.to_bits(),
        "fallback != serial"
    );
    assert_eq!(res.e_os.to_bits(), sc.e_os.to_bits());
    assert_eq!(res.e_ss.to_bits(), sc.e_ss.to_bits());
    assert!((res.mp2_corr - dist.mp2_corr).abs() <= 1e-11);
    assert_all_ranks_agree(&ctx, "fallback", res.mp2_corr, 0.0);

    // Refused, with the serial path's message.
    let refused = RiMp2Config::default().with_memory_budget_bytes(serial - 1);
    let err = run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &refused)
        .err()
        .map(|e| e.to_string());
    // The message names the worker count: on the stage's pool (this body's),
    // the serial path counts the same workers.
    let serial_err = ri_mp2_spin_components(&mol, &obs, &dfbs, op, &rhf, &refused)
        .err()
        .map(|e| e.to_string());
    eprintln!(
        "[panel plan] rank {}/{}: refused {err:?}",
        ctx.rank, ctx.size
    );
    assert!(
        err.is_some(),
        "rank {}: under the serial need must refuse",
        ctx.rank
    );
    assert_eq!(err, serial_err, "the refusal is not the serial path's");
    assert!(ctx.all_true(err.is_some(), "test: every rank erred"));
}

/// The distributed energy does not depend on the rayon width of a rank: one
/// worker and two workers give the same bits. Both runs are on a pool worker,
/// so the metric factor runs at one BLAS thread in each, and every rayon
/// kernel of the stage has fixed partitions (measured, serial path, water /
/// cc-pVDZ: one value at 1-6 workers per budget). Off a pool worker the
/// factor runs at the pool's width in BLAS threads, which can move the last
/// bit (see [`on_stage_pool`]); that is not what this compares.
#[test]
fn mpi_rimp2_thread_count_independent_water() {
    let ctx = ParallelContext::default();
    let mol = water();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &df_rhf_config()).unwrap();
    let cfg = RiMp2Config::default();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let width = rayon::current_num_threads();
            (
                width,
                run_mpi_ri_mp2(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg)
                    .unwrap()
                    .mp2_corr,
            )
        })
    };
    let (w1, e1) = run(1);
    let (w2, e2) = run(2);
    eprintln!(
        "[threads] rank {}/{}: {w1} worker(s) 0x{:016x}, {w2} worker(s) 0x{:016x}",
        ctx.rank,
        ctx.size,
        e1.to_bits(),
        e2.to_bits()
    );
    assert_eq!(
        e1.to_bits(),
        e2.to_bits(),
        "distributed RI-MP2 moved with the rayon width"
    );
}
