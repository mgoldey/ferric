//! A budget-derived width in ferric-mp2 may depend on the BUDGET and the
//! PROBLEM. Never on the pool LEDGER, live RSS, or the thread count.
//!
//! # The defect this pins, and why it costs the most to get wrong
//!
//! This is the ferric-mp2 sibling of `19ade072`
//! (`mwe_grid_batching_is_not_rss_dependent.rs`), which found that the KS grid
//! batch width was sized from `available_budget_now(..)` -- a figure that
//! subtracts this process's LIVE RSS. Batch width sets accumulation order, so
//! the SCF ENERGY depended on transient allocator state: the same input gave
//! -390.3794282913 and -390.3794337741 Ha on the 27-atom terpinyl cation.
//!
//! ferric-mp2 has the same hazard in three places, and `rimp2.rs`'s own docs
//! already state the rule:
//!
//! > The width is a pure function of `(width, budget)` -- never of
//! > `rayon::current_num_threads()`, free memory at call time, or anything
//! > else ambient. Pin `[memory] budget_gb` and the numerics are pinned with
//! > it.
//!
//! because `stream_dressed_mo_band`'s dressing step is
//! `general_mat_mul(1.0, &msub, &mo_blk, 1.0, &mut b_flat)` -- **beta = 1** --
//! so the chunk k-blocks a partial-sum accumulation. Measured in
//! `three_index_source.rs`: every ODD split perturbs a GEMM by ~7e-15.
//!
//! Installing a shared pool creates a NEW way to break this rule that did not
//! exist before: `pool.available_bytes()` is a perfectly deterministic,
//! perfectly reasonable-looking number that nevertheless depends on how many
//! bytes some OTHER plane happened to be holding when this one asked. Sizing a
//! width from it makes the MP2 energy a function of allocation ORDER. That is
//! why the migration deliberately keeps every width on `budget_bytes`.
//!
//! # What is pinned
//!
//! At a fixed budget the energy is bit-identical whether the pool is empty or
//! already holds a large unrelated reservation, and it is bit-identical at
//! every budget too: the GEMMs of the MO stream, the dressing and the pair loop
//! run on grids of the shape (`ferric_tensors::grid`), so a budget only decides
//! how many blocks are held and where. (The MO-stream chunk used to follow the
//! budget; an outstanding reservation read by mistake then moved the benzene
//! energy from -7.98474628154927313e-1 to -7.98474628154927202e-1.)
//!
//! # The fixture
//!
//! benzene/cc-pVDZ: nao = 114, naux = 420, nocc = 21, nvir = 93. naux exceeds
//! the 256-row chunk, so the dressing really is blocked (water/cc-pVDZ, naux
//! 84, would pass with any chunk of 84 rows or more), and `PANEL_BUDGET` cuts
//! `B(P|ia)` into occupied panels that split the pair loop's blocks.

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::pool::CleanSlot;

/// A budget that holds `B(P|ia)` whole beside one pair-loop worker.
const LIVE_BUDGET: usize = 48_000_000;
/// A budget that does not: the factor runs in occupied panels.
const PANEL_BUDGET: usize = 7_000_000;
/// Pool capacity and ballast for `an_outstanding_reservation_does_not_move_the_energy`:
/// both runs complete, with little left of the pool in the second.
const POOL_CAPACITY: usize = 800_000_000;
const BALLAST_BYTES: usize = 700_000_000;

struct Fixture {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ferric_scf::ScfResult,
    naux: usize,
    nocc: usize,
    nvir: usize,
}

fn fixture() -> Fixture {
    let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").expect("benzene.xyz");
    let bs = ferric_core::basis::bundled("cc-pvdz").expect("cc-pvdz");
    let dfbs_set = ferric_core::basis::bundled("cc-pvdz-ri").expect("cc-pvdz-ri");
    let obs = PreparedBasis::new(&mol, &bs).expect("prepared obs");
    let dfbs = PreparedBasis::new(&mol, &dfbs_set).expect("prepared dfbs");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).expect("rhf");
    let nao = obs.nbasis();
    let naux = dfbs.nbasis();
    let nocc = (mol.nelec() as usize) / 2;
    let nvir = nao - nocc;
    Fixture {
        mol,
        obs,
        dfbs,
        rhf,
        naux,
        nocc,
        nvir,
    }
}

impl Fixture {
    fn b_flat_bytes(&self) -> usize {
        self.naux * self.nocc * self.nvir * 8
    }
    fn run_at(&self, budget: usize) -> Result<f64, ferric_core::FerricError> {
        ri_mp2(
            &self.mol,
            &self.obs,
            &self.dfbs,
            Operator::coulomb(),
            &self.rhf,
            &RiMp2Config::default().with_memory_budget_bytes(budget),
        )
        .map(|r| r.mp2_corr)
    }
}

/// REACHABILITY GUARD: the two budgets put the factor in different places.
///
/// If both held `B(P|ia)` whole, the comparison over budgets below would run
/// the same code twice and pass against an implementation whose GEMMs follow
/// the panels.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn the_budgets_straddle_the_whole_factor() {
    let f = fixture();
    let worker = f.nocc * f.nvir * f.nvir * 8;
    let need = f.b_flat_bytes() + worker;
    assert!(
        PANEL_BUDGET < need && need < LIVE_BUDGET,
        "B(P|ia) and one worker need {need} bytes: {PANEL_BUDGET} must not hold them and \
         {LIVE_BUDGET} must"
    );
    assert!(f.naux > 256, "one chunk covers the aux basis");
}

/// CONTRACT: a non-empty pool ledger must not move the energy.
///
/// This is the contract mutation M6 (size a width from
/// `global_available_bytes()` instead of the configured budget) must fail.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn an_outstanding_reservation_does_not_move_the_energy() {
    let _s = CleanSlot::acquire();
    let f = fixture();

    // Capacity is generous enough that the MP2 planes themselves always fit
    // (the run must COMPLETE in both arms -- a refusal would prove nothing),
    // so the ballast is what moves `available_bytes`, not the MP2 charges.
    let capacity = POOL_CAPACITY;
    let ballast_bytes = BALLAST_BYTES;

    // Run A: pool installed, ledger nearly EMPTY when the MP2 planes ask.
    let pool_a = MemoryPool::with_capacity_bytes(capacity);
    install_global(pool_a);
    let empty_ledger = f.run_at(LIVE_BUDGET).expect("run A must succeed");
    clear_global();

    // Run B: identical, except an unrelated reservation is outstanding the
    // whole time, dropping `available_bytes()` from 40 MB to 3 MB. Nothing
    // about the configured budget or the problem changed.
    let pool_b = MemoryPool::with_capacity_bytes(capacity);
    install_global(pool_b.clone());
    let ballast = pool_b
        .reserve("unrelated incumbent plane", ballast_bytes)
        .expect("ballast must fit");
    let before = pool_b.available_bytes();
    let full_ledger = f.run_at(LIVE_BUDGET).expect("run B must succeed");
    drop(ballast);
    clear_global();

    assert!(
        before < capacity,
        "sanity: the ballast must actually have reduced available_bytes (got {before})"
    );
    assert_eq!(
        empty_ledger.to_bits(),
        full_ledger.to_bits(),
        "the MP2 energy MOVED when an unrelated plane was holding {BALLAST_BYTES} bytes of the pool: \
         {empty_ledger:.17e} (empty ledger) vs {full_ledger:.17e} (ballast outstanding). \
         Nothing about the PROBLEM or the BUDGET changed between these two runs -- only \
         the ledger. A width is reading `available_bytes()`, which makes the reported \
         energy a function of allocation ORDER. This is the ferric-mp2 form of the \
         19ade072 defect and it must be fixed by taking the width from the configured \
         budget, never from what the pool has left."
    );
}

/// CONTRACT: the budget decides where the factor lives, never the energy.
///
/// Whole in memory at 64 GB and at `LIVE_BUDGET` (where the AO tensor barely
/// fits), in occupied panels at `PANEL_BUDGET`: the same bits. This is the
/// stronger form of the contract above, and the one a chunk or a panel that
/// cuts a GEMM fails.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn the_budget_does_not_move_the_energy() {
    let _s = CleanSlot::acquire();
    let f = fixture();
    let ample = f.run_at(64_000_000_000).expect("ample run");
    assert!(ample.is_finite() && ample < 0.0, "{ample}");
    for budget in [LIVE_BUDGET, PANEL_BUDGET] {
        let e = f.run_at(budget).expect("tight run");
        assert_eq!(
            e.to_bits(),
            ample.to_bits(),
            "{budget} bytes: {e:.17e}, 64 GB: {ample:.17e}"
        );
    }
}
