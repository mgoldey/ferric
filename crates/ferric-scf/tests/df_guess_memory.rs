//! The DF-guess pre-stage only chooses a starting density, so running short of
//! memory for it must not end a run that could otherwise proceed.
//!
//! Own test binary: these install the PROCESS-GLOBAL pool (see
//! `ferric-integrals/tests/mwe_three_index_pool_charges.rs` for why that must
//! not share a process with unit tests), and the mutex keeps them apart.
//!
//! EXACTNESS ANCHOR: all routes must reach the same fixed point. Stages differ
//! only in where they start, so the energy is compared to the SCF tolerance
//! rather than bitwise, and the ample run is pinned bitwise against no pool.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::ladder::{
    solve_rhf_with_df_guess, with_df_pre_stage_refused, DfGuessResult, Refuse, DF_GUESS_DEFAULT_AUX,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use std::sync::{Mutex, MutexGuard};

static SLOT: Mutex<()> = Mutex::new(());

fn slot() -> MutexGuard<'static, ()> {
    let g = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    clear_global();
    g
}

fn water() -> (Molecule, PreparedBasis) {
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    (mol, prep)
}

/// Bytes of one unpacked DF 3-index tensor for this system.
fn tensor_bytes(mol: &Molecule, prep: &PreparedBasis) -> usize {
    let aux = PreparedBasis::new(mol, &basis::bundled(DF_GUESS_DEFAULT_AUX).unwrap()).unwrap();
    aux.nbasis() * prep.nbasis() * prep.nbasis() * 8
}

fn run(budget: usize, aux: Option<&str>) -> Result<DfGuessResult, FerricError> {
    let (mol, prep) = water();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8);
    cfg.three_index_budget_bytes = budget;
    solve_rhf_with_df_guess(
        &ParallelContext::default(),
        &mol,
        &prep,
        op,
        &bounds,
        &cfg,
        aux,
    )
}

fn same_energy(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a:.12} vs {b:.12}: {:.3e}", a - b);
}

/// FAILURE 1, at its smallest: the tensor fits the budget once but not twice,
/// which is what C20/6-31G hit at 2 GiB. The guess must still RUN, on a spilled
/// dressed tensor; falling back would also converge, so it is asserted against.
#[test]
fn the_budget_band_runs_the_guess_on_a_spilled_tensor() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let ample = run(needed * 4, None).expect("ample");
    assert!(ample.fallback.is_none() && ample.df_iterations > 0);

    let budget = needed + needed / 2;
    let pool = MemoryPool::with_capacity_bytes(budget);
    install_global(pool.clone());
    let got = run(budget, None).expect("the band must not refuse the run");
    assert!(
        pool.peak_bytes() >= needed,
        "the raw tensor must have charged"
    );
    assert_eq!(
        pool.outstanding_bytes(),
        0,
        "stage charges must be released"
    );
    clear_global();

    assert!(got.result.converged);
    assert!(
        got.fallback.is_none(),
        "guess fell back: {:?}",
        got.fallback
    );
    assert!(
        got.df_iterations > 0,
        "the DF pre-stage must really have run"
    );
    same_energy(got.result.energy, ample.result.energy);
}

/// The same, with the pool as the only thing refusing: at `pool == budget` a
/// tensor this small is already turned away by the fast path's per-worker plan.
#[test]
fn a_band_only_the_pool_refuses_runs_the_guess_on_a_spilled_tensor() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let ample = run(needed * 16, None).expect("ample");
    let pool = MemoryPool::with_capacity_bytes(needed + needed / 2);
    install_global(pool.clone());
    let got = run(needed * 16, None).expect("the pool must not refuse the run");
    clear_global();
    assert!(
        got.fallback.is_none(),
        "guess fell back: {:?}",
        got.fallback
    );
    assert!(got.df_iterations > 0);
    same_energy(got.result.energy, ample.result.energy);
}

/// A pre-stage whose stored tensors are refused runs again on recomputed ones:
/// the SCF starts from the same density as with ample memory, not from another
/// guess.
#[test]
fn a_refused_stored_tensor_recomputes_the_same_starting_density() {
    let _s = slot();
    let (mol, prep) = water();
    let budget = tensor_bytes(&mol, &prep) * 4;
    let ample = run(budget, None).expect("ample");
    let got = with_df_pre_stage_refused(Refuse::Stored, || run(budget, None)).expect("recompute");
    assert!(got.fallback.is_none(), "fell back: {:?}", got.fallback);
    assert_eq!(got.df_iterations, ample.df_iterations);
    // One fitted SCF, its integrals stored or recomputed: rounding apart.
    assert!((got.df_energy - ample.df_energy).abs() < 1e-10);
    assert_eq!(got.result.iterations, ample.result.iterations);
    same_energy(got.result.energy, ample.result.energy);
}

/// A rerun on recomputed integrals stays inside its own run: while one thread
/// repeats it, another sees the process's policy unchanged and holds its own
/// tensor in memory.
#[test]
fn a_recomputed_rerun_does_not_reach_a_concurrent_run() {
    use ferric_integrals::three_index_source::{jk_storage, recompute_if_refused, JkStorage};
    let _s = slot();
    let start = std::sync::Barrier::new(2);
    let in_rerun = std::sync::Barrier::new(2);
    std::thread::scope(|s| {
        s.spawn(|| {
            start.wait();
            let policies = std::cell::RefCell::new(Vec::new());
            let got = recompute_if_refused("test rerun", JkStorage::Auto, |policy| {
                policies.borrow_mut().push(policy);
                if policy == JkStorage::Auto {
                    return Err(FerricError::MemoryExhausted("test".into()));
                }
                in_rerun.wait(); // the other thread looks now
                in_rerun.wait();
                Ok(policy)
            });
            assert_eq!(got.unwrap(), JkStorage::Direct);
            assert_eq!(*policies.borrow(), [JkStorage::Auto, JkStorage::Direct]);
        });
        start.wait();
        in_rerun.wait();
        let seen = jk_storage();
        in_rerun.wait();
        assert_eq!(
            seen,
            JkStorage::Auto,
            "the rerun moved another run's policy"
        );
    });
}

/// A guess that genuinely cannot get its memory gives way, says so in the
/// result, and reaches the same energy.
///
/// Reached through `with_df_pre_stage_refused`, not a pool: since the fitted
/// tiers are admitted against the pool's FREE bytes (8eb6856e9), a pool too
/// small for the in-core tiers sends the pre-stage to spilled or recomputed
/// tensors whose charges are soft, so it runs; below that the exact stage is
/// refused at the same pool sizes (`admission_is_monotone_in_the_pool_size`
/// prints the sweep: no size falls back). Half the tensor, this test's old
/// pool, failed the guess only because the unpacked tier then asked the
/// budget alone and was refused by the pool after admission (reverting that
/// pool check alone makes the old test pass again).
#[test]
fn a_memory_failure_of_the_guess_falls_back_to_the_same_energy() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let ample = run(needed * 4, None).expect("ample");

    let pool = MemoryPool::with_capacity_bytes(needed * 4);
    install_global(pool.clone());
    let got = with_df_pre_stage_refused(Refuse::Always, || run(needed * 4, None));
    assert_eq!(pool.outstanding_bytes(), 0, "the failed stage must release");
    clear_global();
    assert!(
        got.is_ok(),
        "a guess's memory failure must not end the run: {:?}",
        got.as_ref().err()
    );
    let got = got.unwrap();

    assert!(got.fallback.is_some(), "must report the fallback");
    let reason = got.fallback.clone().unwrap();
    assert!(reason.contains("memory pool exhausted"), "{reason}");
    assert_eq!(got.df_iterations, 0, "must record that no pre-stage ran");
    assert!(!got.df_converged && got.df_energy.is_nan());
    assert!(got.result.converged);
    same_energy(got.result.energy, ample.result.energy);
}

/// Whether a run under a pool was admitted (`false`: refused for memory).
fn admitted<T>(got: &Result<T, FerricError>, what: &str, size: usize) -> bool {
    match got {
        Ok(_) => true,
        Err(FerricError::MemoryExhausted(_)) => false,
        Err(e) => panic!("{what} at {size} B: not a memory refusal: {e}"),
    }
}

/// A smaller pool never admits what a larger one refuses, for the exact stage
/// alone and for the run behind the DF guess, and no admitted run's ledger
/// peak exceeds its pool.
///
/// The defect this pins: the direct J/K build cached the optional
/// shared-primitive kernel data whenever it fitted, then charged its own pair
/// digest beside it; at a pool that held the data the digest was refused,
/// while a smaller pool, too small for the data, ran libint and fitted.
/// Swept in 1/64ths of the unpacked DF tensor through the band where the
/// data and the digest compete (before the fix: refused at 9/64 while 7/64 ran).
#[test]
fn admission_is_monotone_in_the_pool_size() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let op = Operator::coulomb();
    let mut table = Vec::new();
    let (mut exact_refused, mut guess_refused) = (None, None);
    for sixty_fourths in (1..=24).rev() {
        let size = needed * sixty_fourths / 64;
        let mut row = format!("{sixty_fourths:2}/64");
        for guess in [false, true] {
            let pool = MemoryPool::with_capacity_bytes(size);
            install_global(pool.clone());
            let got = if guess {
                run(needed * 4, None).map(|r| r.fallback.is_some())
            } else {
                let bounds = SchwarzBounds::compute(op, &prep).unwrap();
                let mut cfg = RhfConfig::default()
                    .with_energy_conv(1e-10)
                    .with_density_conv(1e-8);
                cfg.three_index_budget_bytes = needed * 4;
                solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg)
                    .map(|_| false)
            };
            let (peak, outstanding) = (pool.peak_bytes(), pool.outstanding_bytes());
            clear_global();
            let what = if guess { "guess run" } else { "exact stage" };
            assert_eq!(
                outstanding, 0,
                "{what} at {size} B: charges must be released"
            );
            let ok = admitted(&got, what, size);
            let outcome = match got {
                Ok(true) => "fell back",
                Ok(false) => "ran",
                Err(_) => "refused",
            };
            row.push_str(&format!("  {what}: {outcome} (peak {peak} B)"));
            if ok {
                assert!(peak <= size, "{what} at {size} B: ledger peak {peak} B");
            }
            let first_refused = if guess {
                &mut guess_refused
            } else {
                &mut exact_refused
            };
            assert!(
                !(ok && first_refused.is_some()),
                "{what} refused at {}/64 but ran at {sixty_fourths}/64 of the tensor\n{}",
                first_refused.unwrap_or_default(),
                table.join("\n")
            );
            if !ok && first_refused.is_none() {
                *first_refused = Some(sixty_fourths);
            }
        }
        table.push(row);
    }
    eprintln!(
        "pool sweep (of the unpacked DF tensor):\n{}",
        table.join("\n")
    );
    assert!(
        exact_refused.is_some() && exact_refused < Some(24),
        "the sweep must cross the exact stage's refusal (else it proves nothing):\n{}",
        table.join("\n")
    );
}

/// Any other failure of the guess is a real error: a bad aux name must not be
/// papered over by quietly running without the stage it asked for.
#[test]
fn a_non_memory_failure_of_the_guess_still_propagates() {
    let _s = slot();
    let err = run(0, Some("no-such-aux-basis")).expect_err("must propagate");
    assert!(
        !matches!(err, FerricError::MemoryExhausted(_)),
        "wrong classification: {err}"
    );
    assert!(err.to_string().contains("no-such-aux-basis"), "{err}");
}

/// A run where the guess works takes the identical path whether or not a pool
/// is watching it.
#[test]
fn a_run_where_the_guess_works_is_bit_identical_under_an_ample_pool() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let free_run = run(needed * 4, None).expect("no pool");
    install_global(MemoryPool::with_capacity_bytes(needed * 4));
    let pooled = run(needed * 4, None).expect("ample pool");
    clear_global();
    assert_eq!(
        free_run.result.energy.to_bits(),
        pooled.result.energy.to_bits()
    );
    assert_eq!(free_run.result.iterations, pooled.result.iterations);
    assert_eq!(free_run.df_iterations, pooled.df_iterations);
    assert_eq!(free_run.df_energy.to_bits(), pooled.df_energy.to_bits());
}

/// Under MPI a memory failure must stay a hard error: one rank falling back while
/// the others sit in DF collectives would hang the job.
///
/// The refusal comes from `with_df_pre_stage_refused`: this test's old pool
/// (an eighth of the tensor) refused the EXACT stage's pair digest beside the
/// cached gc kernel data, not the pre-stage, and runs since that was fixed.
#[cfg(not(feature = "mpi"))]
#[test]
fn under_mpi_a_memory_failure_of_the_guess_stays_an_error() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let mut cfg = RhfConfig::default();
    cfg.three_index_budget_bytes = needed * 4;
    let ctx = ParallelContext { rank: 0, size: 2 };
    let got = with_df_pre_stage_refused(Refuse::Always, || {
        solve_rhf_with_df_guess(&ctx, &mol, &prep, op, &bounds, &cfg, None)
    });
    assert!(
        matches!(got, Err(FerricError::MemoryExhausted(_))),
        "must not fall back alone under MPI: {:?}",
        got.map(|r| r.fallback)
    );
}

/// `jk_storage = "memory"` is the user's instruction, so it must stop the job
/// instead of falling back or quietly going to disk.
struct MemoryPolicy;
impl MemoryPolicy {
    fn set() -> Self {
        ferric_integrals::three_index_source::set_jk_storage(Some(
            ferric_integrals::three_index_source::JkStorage::Memory,
        ));
        Self
    }
}
impl Drop for MemoryPolicy {
    fn drop(&mut self) {
        ferric_integrals::three_index_source::set_jk_storage(None);
    }
}

#[test]
fn memory_policy_refusal_stops_a_guess_run_for_the_raw_tensor() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let _policy = MemoryPolicy::set();
    install_global(MemoryPool::with_capacity_bytes(needed / 2));
    let got = run(needed * 16, None);
    clear_global();
    let err = got.map(|r| r.fallback).expect_err("must not fall back");
    assert!(matches!(err, FerricError::General(_)), "{err}");
}

#[test]
fn memory_policy_refusal_stops_a_guess_run_for_the_dressed_tensor() {
    let _s = slot();
    let (mol, prep) = water();
    let needed = tensor_bytes(&mol, &prep);
    let _policy = MemoryPolicy::set();
    // Raw fits, its dressed twin does not: this used to spill to disk. The raw
    // build is admitted at the square size, then both tensors are held as
    // packed triangles (about 0.52 x needed each here, FERRIC_OOC_TRACE), so
    // the band is [needed, ~1.04 x needed): a pool just above the square.
    install_global(MemoryPool::with_capacity_bytes(needed + needed / 100));
    let got = run(needed * 16, None);
    clear_global();
    let err = got
        .map(|r| r.fallback)
        .expect_err("must not spill or fall back");
    assert!(matches!(err, FerricError::General(_)), "{err}");
    assert!(err.to_string().contains("jk_storage"), "{err}");
}
