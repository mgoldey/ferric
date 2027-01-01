//! MPI rank stripe of the integral-direct LMP2 (`DirectConfig::mpi`: strips,
//! metric, pair fits, and the PCG solve over each rank's own pair blocks),
//! checked under a real `mpirun`.
//!
//! Each rank runs the serial driver and the striped driver in the same
//! process and compares them, then the ranks compare with each other. The
//! reference SCF is solved serially on every rank (a rank-pinned context has
//! no MPI world), so the only distributed step is the one under test.
//!
//! ```text
//! cargo test -p ferric-mp2 --features mpi \
//!     --test mpi_lmp2_direct --no-run
//! mpirun --bind-to none -np 2 <bin> --nocapture --test-threads=1
//! ```
//!
//! The libtest harness owns `main`, so nothing here can call
//! `ferric_core::parallel::finalize_mpi`: `mpirun` exits non-zero even when
//! every rank's tests pass; read the `test result:` lines.
//!
//! What a run at `-np 1` shows: the striped path with one rank is the serial
//! path (the stripe is off at `size == 1`). The cross-rank and
//! serial-vs-striped checks only mean something at `-np >= 2`.
//!
//! The ignored `..._memory_alkane` case prints each rank's strip bytes and
//! peak resident set for the striped and the serial run. Give each rank its
//! share of the cores, e.g. `RAYON_NUM_THREADS=3 mpirun --bind-to none -np 2 <bin>
//! --ignored --nocapture --test-threads=1`; `FERRIC_MPI_LMP2_ALKANE` picks
//! the chain length (default 20), `FERRIC_MPI_LMP2_SCRATCH_MIB` the stage-3
//! scratch of the production aux-major pass (`DirectConfig::scratch_budget_bytes`,
//! MiB per process), and `FERRIC_MEM_TRACE=1` prints RSS per stage.

#![cfg(feature = "mpi")]

use ferric_core::basis;
use ferric_core::exec::WorkerWidth;
use ferric_core::memory::pool;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{checked_vvhv, hylleraas_energy, localized_spaces};
use ferric_mp2::lmp2_amplitude::{AmplitudeLmp2Config, AmplitudeLmp2Result};
use ferric_mp2::lmp2_direct::{
    amplitude_lmp2_direct, assemble_ragged_direct_local, DirectConfig, DirectStats,
};
use ferric_mp2::local_memory::with_storage_policy;
use ferric_mp2::ragged::{solve_ragged_with, Ragged, RaggedShare};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::StoragePolicy;

/// A `/proc/self/status` field in bytes.
fn status_bytes(field: &str) -> usize {
    let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    ferric_core::memory::sys::parse_status_kb_field(&status, field).expect(field)
}

/// Peak resident set of this process since the last [`reset_hwm`], bytes.
fn vm_hwm() -> usize {
    status_bytes("VmHWM")
}

/// Resets the high-water mark to the current resident set and returns it.
/// The two runs share a process, so the second starts on whatever the
/// allocator kept from the first; its peak is only comparable as a
/// rise above this start.
fn reset_hwm() -> usize {
    std::fs::write("/proc/self/clear_refs", "5").expect("clear_refs");
    status_bytes("VmRSS")
}

/// What one rank saw: the two runs' counters and peak resident sets.
struct Case {
    ctx: ParallelContext,
    e_serial: f64,
    e_striped: f64,
    pairs_serial: usize,
    pairs_striped: usize,
    strips_serial: usize,
    strips_striped: usize,
    /// Strips built and (P|mn) shell triples evaluated by each run.
    built_serial: usize,
    built_striped: usize,
    triples_serial: u64,
    triples_striped: u64,
    hwm_serial: usize,
    hwm_striped: usize,
    /// Resident set when each run started (the high-water mark's reset).
    start_serial: usize,
    start_striped: usize,
}

/// [`DirectConfig::production`], with the stage-3 scratch of its aux-major
/// pass (`scratch_budget_bytes`, per process) taken from
/// `FERRIC_MPI_LMP2_SCRATCH_MIB` when it is set (a measurement knob; the
/// batch pass's `slab_budget_bytes` is not read by this pass).
fn production_maps() -> DirectConfig {
    let base = DirectConfig::production();
    match std::env::var("FERRIC_MPI_LMP2_SCRATCH_MIB") {
        Ok(v) => DirectConfig {
            scratch_budget_bytes: v.parse::<usize>().expect("scratch MiB") << 20,
            ..base
        },
        Err(_) => base,
    }
}

/// `alkane_<n>` / 6-31G / cc-pVDZ-RI with its serial RHF reference.
struct Alkane {
    mol: Molecule,
    obs_bs: ferric_core::basis::BasisSet,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ferric_scf::ScfResult,
}

fn alkane(n: usize) -> Alkane {
    let xyz = format!(
        "{}/../../testdata/molecules/alkane_{n}.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&xyz).unwrap();
    let obs_bs = basis::bundled("6-31g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    // Serial SCF on every rank: `for_rank(0, 1)` has no MPI world.
    let serial_ctx = ParallelContext::for_rank(0, 1);
    let rhf = solve_rhf(&serial_ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    assert!(rhf.converged, "RHF must converge");
    Alkane {
        mol,
        obs_bs,
        obs,
        dfbs,
        rhf,
    }
}

/// Maps with which the strips of octane take more than the pairs do, so a budget below
/// the strips still runs.
fn local_maps() -> DirectConfig {
    DirectConfig {
        aux_radius_bohr: 6.0,
        virt_radius_bohr: Some(6.0),
        ao_tail: 1e-3,
        ..DirectConfig::production()
    }
}

/// `alkane_<n>` / 6-31G / cc-pVDZ-RI at eps = 1e-4 with the production maps,
/// striped over the world and then serial, on every rank.
fn run_alkane(n: usize) -> Case {
    let ctx = ParallelContext::default();
    let Alkane {
        mol,
        obs_bs,
        obs,
        dfbs,
        rhf,
    } = alkane(n);
    let op = Operator::coulomb();

    // The production model (Fock screen on), as the CLI runs it.
    let cfg = AmplitudeLmp2Config::production(1e-4, n, None);
    let striped_maps = DirectConfig {
        mpi: Some(ctx),
        ..production_maps()
    };
    let start_striped = reset_hwm();
    let (striped, st_striped) =
        amplitude_lmp2_direct(&mol, &obs, &obs_bs, &dfbs, op, &rhf, &cfg, &striped_maps).unwrap();
    let hwm_striped = vm_hwm();
    let start_serial = reset_hwm();
    let serial_maps = production_maps();
    let (serial, st_serial) =
        amplitude_lmp2_direct(&mol, &obs, &obs_bs, &dfbs, op, &rhf, &cfg, &serial_maps).unwrap();
    let hwm_serial = vm_hwm();
    let case = Case {
        ctx,
        e_serial: serial.e_corr,
        e_striped: striped.e_corr,
        pairs_serial: st_serial.n_pairs_here,
        pairs_striped: st_striped.n_pairs_here,
        strips_serial: st_serial.strip_bytes_total,
        strips_striped: st_striped.strip_bytes_total,
        built_serial: st_serial.n_strips_built,
        built_striped: st_striped.n_strips_built,
        triples_serial: st_serial.n_eri3_shell_triples,
        triples_striped: st_striped.n_eri3_shell_triples,
        hwm_serial,
        hwm_striped,
        start_serial,
        start_striped,
    };
    let mb = |b: usize| b as f64 / (1 << 20) as f64;
    for (label, r) in [("striped", &striped), ("serial", &serial)] {
        eprintln!(
            "[alkane_{n}] rank {}/{} {label} solve: {} matvec, {} iters, {:.3} s, plan {:.1} MiB, \
             resident {:.1} MiB",
            ctx.rank,
            ctx.size,
            r.matvec_path.as_str(),
            r.cg_iterations,
            r.timings.t_solve_s,
            mb(r.solve_plan_bytes),
            mb(r.solve_resident_bytes),
        );
    }
    eprintln!(
        "[alkane_{n}] rank {}/{}: e_corr serial {:.15} striped {:.15} diff {:.3e} | pairs \
         {}/{} | strips {:.1}/{:.1} MiB | peak RSS {:.0}/{:.0} MiB, rise above start \
         {:.0}/{:.0} MiB (striped/serial)",
        ctx.rank,
        ctx.size,
        case.e_serial,
        case.e_striped,
        (case.e_striped - case.e_serial).abs(),
        case.pairs_striped,
        case.pairs_serial,
        mb(case.strips_striped),
        mb(case.strips_serial),
        mb(case.hwm_striped),
        mb(case.hwm_serial),
        mb(case.hwm_striped - case.start_striped),
        mb(case.hwm_serial - case.start_serial),
    );
    case
}

/// The checks every case must pass: striped == serial to rounding on every
/// rank, the ranks agree, and their pairs together are the serial pairs.
fn check(case: &Case) {
    let Case { ctx, .. } = *case;
    assert!(
        case.e_serial < -0.1,
        "a real correlation energy, got {}",
        case.e_serial
    );
    // A strip over fewer partners goes through differently shaped GEMMs, so
    // the striped blocks are the serial ones to rounding, not bit for bit.
    let diff = (case.e_striped - case.e_serial).abs();
    assert!(
        diff <= 1e-10,
        "rank {}: striped LMP2 differs from serial by {diff:.3e} Ha",
        ctx.rank
    );
    if ctx.size > 1 {
        // The stripe was on: this rank fitted a strict share of the pairs
        // and built no more strip than the serial run.
        assert!(
            case.pairs_striped < case.pairs_serial,
            "rank {}: has {} of {} pairs, so nothing was striped",
            ctx.rank,
            case.pairs_striped,
            case.pairs_serial
        );
        assert!(
            case.strips_striped <= case.strips_serial,
            "rank {}: {} strip bytes, serial {}",
            ctx.rank,
            case.strips_striped,
            case.strips_serial
        );
    } else {
        assert_eq!(case.pairs_striped, case.pairs_serial);
        assert_eq!(case.strips_striped, case.strips_serial);
        assert_eq!(case.e_striped.to_bits(), case.e_serial.to_bits());
    }
    let (hi, lo) = ctx.all_reduce_extremes(case.e_striped);
    if ctx.is_root() {
        eprintln!("cross-rank spread over {} ranks: {:.3e}", ctx.size, hi - lo);
    }
    assert!(
        hi - lo <= 1e-12,
        "ranks disagree on the striped energy by {:.3e} Ha",
        hi - lo
    );
    // Every rank's pairs together are the serial pairs.
    let mut totals = [
        case.pairs_striped as f64,
        case.built_striped as f64,
        case.triples_striped as f64,
    ];
    ctx.all_reduce_sum(&mut totals);
    if ctx.is_root() {
        eprintln!(
            "strips built over {} ranks: {} (serial {}); (P|mn) triples summed {} (serial {}, \
             overlap x{:.2})",
            ctx.size,
            totals[1],
            case.built_serial,
            totals[2],
            case.triples_serial,
            totals[2] / case.triples_serial.max(1) as f64
        );
    }
    if ctx.world().is_some() {
        assert_eq!(totals[0] as usize, case.pairs_serial);
        // Strip ownership: every aux-shell task of the serial build has ONE
        // owner, so the shell triples summed over the ranks are the serial
        // count exactly; each rank holds only the strips its own pairs read
        // (never more than the serial run), and together they hold every one.
        assert!(case.built_striped <= case.built_serial);
        if ctx.size > 1 {
            assert_eq!(
                totals[2] as u64, case.triples_serial,
                "(P|mn) shell triples summed over ranks vs serial"
            );
        }
        assert!(totals[1] as usize >= case.built_serial);
    }
}

/// Octane: long enough that the aux domains differ.
#[test]
fn mpi_lmp2_direct_striped_matches_serial_octane() {
    let _serial = one_at_a_time();
    check(&run_alkane(8));
}

/// A longer chain (default C20), for the per-rank memory printout: at more
/// than one rank some rank must hold fewer strip bytes than the serial run.
#[test]
#[ignore = "minutes; run under mpirun for the per-rank memory numbers"]
fn mpi_lmp2_direct_striped_memory_alkane() {
    let _serial = one_at_a_time();
    let n = std::env::var("FERRIC_MPI_LMP2_ALKANE")
        .ok()
        .map_or(20, |v| {
            v.parse().expect("FERRIC_MPI_LMP2_ALKANE is a chain length")
        });
    let case = run_alkane(n);
    check(&case);
    let (hi, lo) = case.ctx.all_reduce_extremes(case.strips_striped as f64);
    if case.ctx.is_root() {
        eprintln!(
            "[alkane_{n}] strip bytes over {} ranks: largest {:.3}, smallest {:.3} of serial",
            case.ctx.size,
            hi / case.strips_serial as f64,
            lo / case.strips_serial as f64
        );
    }
    if case.ctx.size > 1 {
        assert!(lo < case.strips_serial as f64, "no rank's strips shrank");
    }
}

#[path = "common/mpi_watchdog.rs"]
mod mpi_watchdog;
use mpi_watchdog::Watchdog;

/// Serializes this binary's tests. The failure and exchange-budget hooks are
/// process-wide statics, and libtest runs a binary's tests on parallel
/// threads unless told `--test-threads=1` (the MPI launches are; a plain
/// `cargo test` is not): a hook armed by one test would reach another's run.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Each place where one rank may fail alone (its own memory gate) while its
/// peers go on to a collective: the last rank is made to fail there, and
/// every rank must return an error, within the watchdog's time, instead of
/// the others hanging in the next exchange. The uninjected run must succeed
/// on every rank (else an early refusal would pass every point unreached),
/// and the injecting rank must report the point it was given.
#[test]
fn mpi_lmp2_direct_one_rank_fails_octane() {
    use ferric_mp2::lmp2_direct::{inject_rank_failure, FailPoint};
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let a = alkane(8);
    let cfg = AmplitudeLmp2Config::production(1e-4, 8, None);
    let maps = DirectConfig {
        mpi: Some(ctx),
        ..DirectConfig::production()
    };
    let run = || {
        amplitude_lmp2_direct(
            &a.mol,
            &a.obs,
            &a.obs_bs,
            &a.dfbs,
            Operator::coulomb(),
            &a.rhf,
            &cfg,
            &maps,
        )
    };
    let dog = Watchdog::arm(300, "uninjected baseline");
    let base = run().map(|_| ()).map_err(|e| e.to_string());
    let base_ok = ctx.all_true(base.is_ok(), "test: base ok");
    dog.disarm();
    assert!(
        base_ok,
        "rank {}: the uninjected run failed: {base:?}",
        ctx.rank
    );
    let injecting = ctx.rank + 1 == ctx.size;
    for at in [
        FailPoint::Preflight,
        FailPoint::StripPass,
        FailPoint::Fits,
        FailPoint::Gather,
        FailPoint::Solve,
    ] {
        // At one rank the gather never runs (no stripe): nothing to fail.
        if at == FailPoint::Gather && ctx.size == 1 {
            continue;
        }
        let dog = Watchdog::arm(300, "one-rank failure");
        if injecting {
            inject_rank_failure(Some(at));
        }
        let res = run();
        inject_rank_failure(None);
        let err = res.err().map(|e| e.to_string());
        eprintln!("[fail {at:?}] rank {}/{}: {err:?}", ctx.rank, ctx.size);
        // The injecting rank reports its own point; every peer an error.
        let marker = format!("injected failure at {at:?}");
        let mine = match &err {
            Some(e) => !injecting || e.contains(&marker),
            None => false,
        };
        // Vote before asserting, the watchdog still armed: a rank that
        // panicked here would leave its peers in the vote.
        let all = ctx.all_true(mine, "test: mine");
        dog.disarm();
        assert!(
            mine,
            "rank {}: {at:?}: expected {}, got {err:?}",
            ctx.rank,
            if injecting {
                marker.as_str()
            } else {
                "an error"
            }
        );
        assert!(all, "{at:?}: some rank did not report the failure");
    }
}

/// A `FERRIC_STORAGE` that only the last rank cannot read: every rank must return an
/// error, and that rank the one that names the variable. Without a vote on it the ranks
/// reach different collectives.
#[test]
fn mpi_lmp2_direct_one_rank_misreads_the_storage_policy() {
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let a = alkane(4);
    let cfg = AmplitudeLmp2Config::production(1e-3, 4, None);
    let maps = DirectConfig {
        mpi: Some(ctx),
        ..DirectConfig::production()
    };
    let misread = ctx.rank + 1 == ctx.size;
    let before = std::env::var("FERRIC_STORAGE").ok();
    let dog = Watchdog::arm(120, "one rank misreads the storage policy");
    if misread {
        unsafe { std::env::set_var("FERRIC_STORAGE", "nonsense") };
    }
    let res = amplitude_lmp2_direct(
        &a.mol,
        &a.obs,
        &a.obs_bs,
        &a.dfbs,
        Operator::coulomb(),
        &a.rhf,
        &cfg,
        &maps,
    );
    match before {
        Some(v) => unsafe { std::env::set_var("FERRIC_STORAGE", v) },
        None => unsafe { std::env::remove_var("FERRIC_STORAGE") },
    }
    let err = res.err().map(|e| e.to_string());
    eprintln!("[policy] rank {}/{}: {err:?}", ctx.rank, ctx.size);
    let named = |e: &String| !misread || e.contains("FERRIC_STORAGE");
    let mine = err.as_ref().is_some_and(named);
    let all = ctx.all_true(mine, "test: mine");
    dog.disarm();
    assert!(mine, "rank {}: got {err:?}", ctx.rank);
    assert!(all, "some rank did not report the policy");
}

/// The strip exchange's rounds are planned from a stage-3 budget that can
/// differ by rank (it is what the memory budget leaves beside that rank's
/// strips). Here the last rank alone plans with a 4 KiB budget (so many
/// small rounds) while the others keep the default: the ranks must still
/// exchange identical layouts, so the energy is the default plan's, bit for
/// bit (the strips are copies, whatever the rounds), and every rank reports
/// the same round count. Ranks that disagree on the round count deadlock in
/// the exchange: the watchdog turns that into a failure.
#[test]
fn mpi_lmp2_direct_rank_dependent_exchange_budget_octane() {
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let dog = Watchdog::arm(300, "rank-dependent exchange budget");
    let a = alkane(8);
    let cfg = AmplitudeLmp2Config::production(1e-4, 8, None);
    let maps = DirectConfig {
        mpi: Some(ctx),
        ..DirectConfig::production()
    };
    let run = || {
        amplitude_lmp2_direct(
            &a.mol,
            &a.obs,
            &a.obs_bs,
            &a.dfbs,
            Operator::coulomb(),
            &a.rhf,
            &cfg,
            &maps,
        )
    };
    let (base, st_base) = run().unwrap();
    let last = ctx.rank + 1 == ctx.size;
    ferric_mp2::lmp2_direct::override_strip_exchange_budget(last.then_some(4096));
    let tight = run();
    ferric_mp2::lmp2_direct::override_strip_exchange_budget(None);
    let (tight, st_tight) = tight.unwrap();
    eprintln!(
        "[rank-dependent budget] rank {}/{}: rounds {} -> {}, e_corr 0x{:016x} / 0x{:016x}",
        ctx.rank,
        ctx.size,
        st_base.strip_exchange_rounds,
        st_tight.strip_exchange_rounds,
        base.e_corr.to_bits(),
        tight.e_corr.to_bits()
    );
    // Both runs share this process's pool and memory budget; the override
    // moves only the round boundaries, and the strips are copies whatever
    // the rounds, so the bits are guaranteed equal. Collectives first, the
    // watchdog armed, then the assertions.
    let (hi, lo) = ctx.all_reduce_extremes(st_tight.strip_exchange_rounds as f64);
    let same = ctx.all_true(
        base.e_corr.to_bits() == tight.e_corr.to_bits(),
        "test: same bits",
    );
    dog.disarm();
    assert_eq!(
        base.e_corr.to_bits(),
        tight.e_corr.to_bits(),
        "rank {}: the exchange rounds moved the energy",
        ctx.rank
    );
    assert!(same, "some rank's energy moved with the rounds");
    assert_eq!(hi, lo, "ranks report different round counts");
    if ctx.size > 1 {
        assert!(
            st_tight.strip_exchange_rounds > st_base.strip_exchange_rounds,
            "the small budget did not split the exchange further"
        );
    }
}

/// `alkane_<n>` at a loose eps, with the maps `base`, on every rank of the world.
fn loose_run(
    (a, n): (&Alkane, usize),
    base: DirectConfig,
    (policy, budget): (StoragePolicy, usize),
) -> (AmplitudeLmp2Result, DirectStats) {
    let maps = DirectConfig {
        mpi: Some(ParallelContext::default()),
        ..base
    };
    let cfg = AmplitudeLmp2Config::production(3e-2, n, Some(budget));
    let op = Operator::coulomb();
    let go = || amplitude_lmp2_direct(&a.mol, &a.obs, &a.obs_bs, &a.dfbs, op, &a.rhf, &cfg, &maps);
    with_storage_policy(policy, go).unwrap()
}

/// The ranks may keep the strips of the occupied gate in different places: here
/// the last rank has an ample budget and the others one that sends them to disk
/// in parts, each of a pass of its own. All vote for these passes, make the same collective
/// calls and agree with the run whose ranks all have the ample budget. Each rank's
/// stores say where its strips were, so the test fails if they did not differ; the
/// results say on every rank that some were on disk. In octane both of two ranks have
/// strips to divide, so without the vote they make different calls; in butane the first
/// has hardly any.
#[test]
fn mpi_lmp2_direct_ranks_place_their_strips_differently() {
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let last = ctx.rank + 1 == ctx.size;
    for (n, base) in [(4, DirectConfig::production()), (8, local_maps())] {
        let dog = Watchdog::arm(240, "rank-dependent place of the strips");
        let a = alkane(n);
        let run = |budget| loose_run((&a, n), base.clone(), (StoragePolicy::Auto, budget));
        let ample = 1usize << 40;
        let (want, st) = run(ample);
        let m = st.memory;
        let part = m.strips_bytes / 4 * 3;
        let tight = match ctx.size > 1 && n == 4 {
            true => 2 * (m.strips_bytes + m.metric_bytes) + part,
            false => part,
        };
        let budget = if last && ctx.size > 1 { ample } else { tight };
        let ((got, st_got), stores) = ferric_tensors::store::trace::record(|| run(budget));
        let here = stores.iter().any(|p| p.what.contains("RI strips"));
        eprintln!(
            "[place] C{n} rank {}/{}: passes {} -> {}, on disk {} -> {}, energy off by {:.1e}",
            ctx.rank,
            ctx.size,
            st.n_strip_passes,
            st_got.n_strip_passes,
            st.strips_on_disk,
            st_got.strips_on_disk,
            (got.e_corr - want.e_corr).abs()
        );
        dog.disarm();
        assert_eq!((st.n_strip_passes, st.strips_on_disk), (1, false));
        assert!(st_got.n_strip_passes > 1, "one rank's no is every rank's");
        assert_eq!(here, !last || ctx.size == 1, "{stores:?}");
        assert!(st_got.strips_on_disk, "one rank's disk is in every result");
        assert!((got.e_corr - want.e_corr).abs() < 1e-10);
    }
}

/// The last rank keeps its strips in memory and the others may use the disk. Main's
/// budget for butane, twice the strips and the metric, holds them all. In octane the
/// budget is below the strips and the metric, and only the last rank goes over it, because
/// its scratch disk fails: every rank's record says so, with that rank's figures. (In
/// butane the metric and one pair take more than the strips.)
#[test]
fn mpi_lmp2_direct_one_rank_over_its_budget_is_in_every_record() {
    use ferric_core::memory::choices::{snapshot, OVER_BUDGET_SITE};
    use ferric_tensors::store::scratch::set_scratch_dir;
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let dog = Watchdog::arm(300, "one rank over its budget");
    let last = ctx.rank + 1 == ctx.size;
    let run = |a: &Alkane, n, base, policy, budget| loose_run((a, n), base, (policy, budget));
    let a = alkane(4);
    let (base, st) = run(
        &a,
        4,
        DirectConfig::production(),
        StoragePolicy::Auto,
        1 << 40,
    );
    let mains = 2 * (st.memory.strips_bytes + st.memory.metric_bytes);
    let policy = match last {
        true => StoragePolicy::Memory,
        false => StoragePolicy::Auto,
    };
    let (got, _) = run(&a, 4, DirectConfig::production(), policy, mains);
    assert!((got.e_corr - base.e_corr).abs() < 1e-10);

    let a = alkane(8);
    let (base, st) = run(&a, 8, local_maps(), StoragePolicy::Auto, 1 << 40);
    // the metric is not divided over the ranks: of three, the last cannot hold it and one
    // pair in three quarters of its strips
    let tight = st.memory.strips_bytes + st.memory.metric_bytes / 2;
    if last {
        set_scratch_dir(Some("/nonexistent-scratch".into()));
    }
    pool::install_global(pool::MemoryPool::with_capacity_bytes(1 << 40));
    let (got, st_got) = run(&a, 8, local_maps(), StoragePolicy::Auto, tight);
    set_scratch_dir(None);
    let said = snapshot().into_iter().find(|c| c.site == OVER_BUDGET_SITE);
    pool::clear_global();
    let said = said.and_then(|c| c.fitted);
    eprintln!("[over] rank {}/{}: {said:?}", ctx.rank, ctx.size);
    dog.disarm();
    let said = said.expect("not in this rank's record");
    let of = match ctx.size {
        1 => "in memory, because".to_string(),
        n => format!("in memory on rank {} of {n}, because", n - 1),
    };
    assert!(said.contains(&of), "{said}");
    assert_eq!(st_got.strips_on_disk, ctx.size > 1);
    assert!((got.e_corr - base.e_corr).abs() < 1e-10);
}

/// The strips of a rank have the virtuals of the partners it has, and those of a run with the
/// pair gate the virtuals of the pairs that are kept. The estimates of the integrals sum over
/// neither, so one energy comes out on every number of ranks where the gate drops pairs.
#[test]
fn mpi_lmp2_direct_estimates_do_not_follow_the_ranks() {
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let dog = Watchdog::arm(300, "the estimates on every number of ranks");
    let a = alkane(12);
    for eps in [1e-2, 3e-3, 1e-3] {
        let cfg = AmplitudeLmp2Config {
            pair_gate_cal: Some(5.6),
            ..AmplitudeLmp2Config::production(eps, 12, None)
        };
        let run = |mpi| {
            let maps = DirectConfig {
                mpi,
                ..local_maps()
            };
            let op = Operator::coulomb();
            amplitude_lmp2_direct(&a.mol, &a.obs, &a.obs_bs, &a.dfbs, op, &a.rhf, &cfg, &maps)
                .unwrap()
                .0
        };
        let (striped, serial) = (run(Some(ctx)), run(None));
        let off = striped.e_corr - serial.e_corr;
        eprintln!(
            "[ranks] rank {} of {}, eps {eps:.0e}: {} pairs gated, off by {off:.1e}",
            ctx.rank, ctx.size, serial.n_pairs_gated
        );
        assert!(serial.n_pairs_gated > 0);
        assert!(off.abs() < 1e-10, "{off:.1e}");
    }
    dog.disarm();
}

/// The first rank alone keeps its strips in memory (`storage = "memory"`) and has no room
/// for its fits beside them: it makes the integrals of its pairs first, in blocks of
/// occupieds, and its strips go with them. Its pairs have partners without a pair of their
/// own on that rank. A disk that fails takes the same order; the unit test
/// `rows_of_integrals_need_few_fits_and_move_no_bit` has both.
#[test]
fn mpi_lmp2_direct_first_rank_makes_its_integrals_first() {
    use ferric_core::memory::choices::snapshot;
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let first = ctx.rank == 0;
    let dog = Watchdog::arm(300, "integrals first on the first rank");
    let a = alkane(8);
    let ample = (StoragePolicy::Auto, 1 << 40);
    // the estimated gate makes fewer integrals, which may fit in one block
    for (exact_gate, order) in [
        (true, "blocks of occupied orbitals"),
        (false, "made again for"),
    ] {
        let maps = || DirectConfig {
            exact_gate,
            ..local_maps()
        };
        let (base, st) = loose_run((&a, 8), maps(), ample);
        // room for the integrals where the strips were
        let budget = st.memory.metric_bytes + 2 * st.memory.strips_bytes;
        pool::install_global(pool::MemoryPool::with_capacity_bytes(1 << 40));
        let at = match first {
            true => (StoragePolicy::Memory, budget),
            false => ample,
        };
        let (got, st) = loose_run((&a, 8), maps(), at);
        let said = snapshot().into_iter().find(|c| c.site == "lmp2-local-fits");
        pool::clear_global();
        let said = said.map(|c| c.chosen);
        eprintln!(
            "[first] rank {} of {}, exact {exact_gate}: {budget} B, off by {:.1e}, {} fits \
             made, {said:?}",
            ctx.rank,
            ctx.size,
            got.e_corr - base.e_corr,
            st.n_fit_solves
        );
        let ordered = said.is_some_and(|s| s.contains(order) && !s.contains("every tile"));
        assert_eq!(ordered, first, "exact {exact_gate}");
        assert!((got.e_corr - base.e_corr).abs() < 1e-10);
    }
    dog.disarm();
}

/// Stage-3 scratch cap small enough that one aux shell's block of the strip
/// exchange (the planner's indivisible unit) is over it on some rank.
const TINY_SCRATCH: usize = 1024;

/// One aux shell's block is the strip exchange's floor: the planner cannot
/// split it, so a scratch cap below it cannot hold that round's buffers.
/// Ungated (no memory budget), the scratch cap is the only budget there is,
/// so every rank must refuse together, before any strip exists, instead of
/// allocating the round over the cap. Gated, the floor is charged against
/// the memory budget beside the strips, which admits it here. Untouched
/// scratch, the ungated run succeeds (else the refusal could be anything).
/// At `-np 1` the stripe is off and there is no exchange to refuse.
#[test]
fn mpi_lmp2_direct_exchange_floor_over_scratch_octane() {
    use ferric_core::error::FerricError;
    use ferric_mp2::lmp2_amplitude::{checked_vvhv, localized_spaces_lambda};
    use ferric_mp2::lmp2_direct::assemble_ragged_direct_local;

    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let dog = Watchdog::arm(300, "exchange floor over the scratch cap");
    let a = alkane(8);
    let cfg = AmplitudeLmp2Config::production(1e-4, 8, None);
    let (vvhv, _) = checked_vvhv(&a.mol, &a.obs, &a.obs_bs, &a.rhf, "test").unwrap();
    let spaces = localized_spaces_lambda(
        &a.mol,
        &a.obs,
        &a.rhf,
        cfg.frozen_core,
        &vvhv,
        cfg.lambda_boys_spec(),
    )
    .unwrap();
    let maps = |scratch_budget_bytes| DirectConfig {
        mpi: Some(ctx),
        scratch_budget_bytes,
        ..DirectConfig::production()
    };
    let ungated = |d: &DirectConfig| {
        assemble_ragged_direct_local(
            &a.mol,
            &a.obs,
            &a.dfbs,
            Operator::coulomb(),
            &spaces,
            cfg.cutoff(),
            1.0,
            cfg.pair_gate_cal,
            d,
        )
    };
    let base = ungated(&maps(DirectConfig::production().scratch_budget_bytes));
    let tiny = ungated(&maps(TINY_SCRATCH));
    let gated = amplitude_lmp2_direct(
        &a.mol,
        &a.obs,
        &a.obs_bs,
        &a.dfbs,
        Operator::coulomb(),
        &a.rhf,
        &cfg,
        &maps(TINY_SCRATCH),
    );
    let refused = matches!(&tiny, Err(FerricError::MemoryExhausted(_)));
    eprintln!(
        "[exchange floor] rank {}/{}: base ok {}, tiny {}, gated {}",
        ctx.rank,
        ctx.size,
        base.is_ok(),
        match &tiny {
            Ok(_) => "ok".to_string(),
            Err(e) => format!("{e}"),
        },
        match &gated {
            Ok((_, st)) => format!("ok ({} rounds)", st.strip_exchange_rounds),
            Err(e) => format!("{e}"),
        },
    );
    // Collectives first, the watchdog armed, then the assertions.
    let all_base = ctx.all_true(base.is_ok(), "test: base ok");
    let all_refused = ctx.all_true(refused, "test: refused");
    let all_tiny_ok = ctx.all_true(tiny.is_ok(), "test: tiny ok");
    let all_gated = ctx.all_true(gated.is_ok(), "test: gated ok");
    dog.disarm();
    assert!(
        all_base,
        "the ungated run failed on some rank at the default scratch"
    );
    if ctx.size > 1 {
        assert!(
            all_refused,
            "rank {}: an exchange round over the scratch cap was admitted ungated \
             (this rank: {})",
            ctx.rank,
            if refused { "refused" } else { "admitted" }
        );
    } else {
        assert!(all_tiny_ok, "one rank has no exchange, nothing to refuse");
    }
    assert!(
        all_gated,
        "the memory budget admits one aux shell's block over the scratch cap"
    );
}

/// `rg` with every pair (i, j) on the rank `owner(i + j)`, the
/// other blocks hollow, as the striped assembly leaves them.
fn shared(rg: &Ragged, ctx: ParallelContext, owner: impl Fn(usize) -> usize) -> Ragged {
    let mut rg = rg.clone();
    let mine = |i: usize, j: usize| owner(i + j) == ctx.rank;
    let owned: Vec<bool> = rg.pairs.iter().map(|pb| mine(pb.i, pb.j)).collect();
    for (pb, _) in rg.pairs.iter_mut().zip(&owned).filter(|&(_, &own)| !own) {
        pb.j_blk = ndarray::Array2::zeros((0, 0));
    }
    rg.share = Some(RaggedShare { ctx, owned });
    rg
}

/// The pair system of n-butane at ε = 1e-4 and its occupied Fock block, whole on
/// every rank.
fn butane_system() -> (Ragged, ndarray::Array2<f64>) {
    let a = alkane(4);
    let (vvhv, _) = checked_vvhv(&a.mol, &a.obs, &a.obs_bs, &a.rhf, "test").unwrap();
    let spaces = localized_spaces(&a.mol, &a.obs, &a.rhf, 4, &vvhv).unwrap();
    let (op, maps) = (Operator::coulomb(), production_maps());
    let (rg, _, _) =
        assemble_ragged_direct_local(&a.mol, &a.obs, &a.dfbs, op, &spaces, 1e-4, 1.0, None, &maps)
            .unwrap();
    (rg, spaces.f_oo.clone())
}

/// The ranks agree with the solve of one rank, at 1e-11: with the pairs spread
/// over the ranks, with every pair on rank 0, so that the others hold no block,
/// and with a process pool that holds one worker of the products on every rank
/// but the first, which may move no collective call.
#[test]
fn mpi_lmp2_direct_ranks_agree_on_the_solve_butane() {
    let _serial = one_at_a_time();
    let ctx = ParallelContext::default();
    let dog = Watchdog::arm(240, "solves over pairs of several ranks");
    let (rg, f_oo) = butane_system();
    let solve = |rg: &Ragged| {
        let b = solve_ragged_with(rg, &f_oo, 1e-11, 200, 0.0).unwrap();
        assert!(b.solve.converged && b.solve.iterations > 3);
        let e = hylleraas_energy(rg, &f_oo, b.plan(), &b.solve.t).unwrap();
        let unplanned = hylleraas_energy(rg, &f_oo, None, &b.solve.t).unwrap();
        assert!((e - unplanned).abs() < 1e-12);
        (b.solve.t, e)
    };
    let (t, e) = solve(&rg);
    for (spread, narrow) in [(true, false), (false, false), (true, true), (false, true)] {
        let owner = |ij: usize| if spread { ij % ctx.size } else { 0 };
        if narrow && ctx.rank > 0 {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(1));
            let left = WorkerWidth::beside_live(8, 0, None);
            assert_eq!(left.width, 1, "the pool does not narrow the products");
        }
        let (got, e_got) = solve(&shared(&rg, ctx, owner));
        pool::clear_global();
        let off = got
            .iter()
            .zip(&t)
            .map(|(x, y)| (x - y).iter().fold(0.0f64, |m, d| m.max(d.abs())));
        let off = off.fold(0.0f64, f64::max);
        eprintln!(
            "[agree] rank {}/{} spread {spread}: amplitudes off by {off:.1e}, energy by {:.1e}",
            ctx.rank,
            ctx.size,
            (e_got - e).abs()
        );
        assert!(off < 1e-11, "rank {}: {off:.1e}", ctx.rank);
        assert!((e_got - e).abs() < 1e-11);
    }
    dog.disarm();
}
