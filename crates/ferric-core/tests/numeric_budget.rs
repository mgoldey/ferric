//! Numerical choices are sized from a budget that does not follow free memory.
//!
//! Process state (environment, the pool slot, the RAM override) is shared, so
//! every test holds [`CleanSlot`].

use ferric_core::memory::plan::{sum_blocks, SumBlocks, WidthRule};
use ferric_core::memory::pool::{
    clear_global, global, install_global, install_resolved_global, reserve_global, MemoryPool,
    PoolScope,
};
use ferric_core::memory::{
    choices, numeric_budget, override_available_ram_for_test, resolve_budget,
    resolve_numeric_budget, BudgetSource, ENV_LEGACY_ERI3, ENV_LEGACY_OOC, ENV_UNIFIED,
    NOMINAL_BUDGET_BYTES,
};

const GIB: usize = 1 << 30;

/// The binary's lock with an empty pool slot on entry and exit
/// (`ferric_testkit::pool::CleanSlot`, which depends on this crate).
struct CleanSlot(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl CleanSlot {
    fn acquire() -> Self {
        static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let g = L.lock().unwrap_or_else(|e| e.into_inner());
        clear_global();
        Self(g)
    }
}

impl Drop for CleanSlot {
    fn drop(&mut self) {
        clear_global();
    }
}

fn unset_env() {
    for v in [ENV_UNIFIED, ENV_LEGACY_OOC, ENV_LEGACY_ERI3] {
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(v) };
    }
}

/// Catches: a numerical choice sized from live memory, or from what an
/// auto-sized pool has left.
#[test]
fn the_numeric_budget_does_not_follow_free_memory() {
    let _s = CleanSlot::acquire();
    unset_env();
    let at = |avail: usize| {
        override_available_ram_for_test(Some(avail));
        let _run = PoolScope::enter(None);
        (resolve_budget(None), resolve_numeric_budget(None))
    };
    let (lean, roomy) = (at(2 * GIB), at(64 * GIB));
    override_available_ram_for_test(None);
    // Not vacuous: two readings, one below the nominal figure (a cgroup limit
    // may hold the other below it too).
    assert_eq!(lean.0.source, BudgetSource::AutoDetected);
    assert!(lean.0.bytes < NOMINAL_BUDGET_BYTES.min(roomy.0.bytes));
    assert_eq!(lean.1, roomy.1);
    assert_eq!(lean.1.bytes, NOMINAL_BUDGET_BYTES);
    assert_eq!(lean.1.source, BudgetSource::Nominal);
}

/// Catches: an auto-detected budget read again on every call, so that one run
/// decides from several figures; and a pool that admits more than is free.
#[test]
fn the_auto_budget_is_read_once_and_the_pool_admits_no_more_than_is_free() {
    let _s = CleanSlot::acquire();
    unset_env();
    override_available_ram_for_test(Some(4 * GIB));
    let first = resolve_budget(None);
    assert_eq!(first.source, BudgetSource::AutoDetected);
    // The override itself forgets the kept reading (the reset hook).
    override_available_ram_for_test(Some(2 * GIB));
    let second = resolve_budget(None);
    assert!(second.bytes < first.bytes, "the reset hook does nothing");
    override_available_ram_for_test(None);
    let kept = resolve_budget(None);
    // Something this process holds does not move the kept figure.
    let hog = vec![1u8; 256 << 20];
    assert_eq!(resolve_budget(None), kept);
    std::hint::black_box(&hog);
    let (r, pool) = install_resolved_global(None);
    assert_eq!(r.bytes, pool.capacity_bytes());
    assert!(pool.capacity_bytes() <= kept.bytes);
}

/// Catches: a budget set in the input file or as a keyword that code taking no
/// budget argument does not see (TDDFT and BSE ignored it).
#[test]
fn a_runs_set_budget_reaches_calls_that_pass_none() {
    let _s = CleanSlot::acquire();
    unset_env();
    let run = PoolScope::enter(Some(3 * GIB));
    assert_eq!(numeric_budget(None), 3 * GIB);
    assert_eq!(resolve_budget(None).bytes, 3 * GIB);
    assert_eq!(resolve_budget(None).source, BudgetSource::Explicit);
    // The call's own argument still wins, and the pool's remainder never shows.
    assert_eq!(numeric_budget(Some(GIB)), GIB);
    let _held = run.pool().reserve("a plane", 2 * GIB).unwrap();
    assert_eq!(numeric_budget(None), 3 * GIB);
    drop(run);
    assert_eq!(numeric_budget(None), NOMINAL_BUDGET_BYTES);
}

/// Catches: a change forced by live memory lost from the record when the same
/// site is decided again, or a record that outlives its run.
#[test]
fn a_choice_changed_by_live_memory_stays_in_the_record() {
    use ferric_core::certificate::Certificate;
    let _s = CleanSlot::acquire();
    unset_env();
    let run = PoolScope::enter(Some(GIB));
    let b = resolve_numeric_budget(None);
    choices::record("site-a", "wide", b);
    choices::record_changed("site-b", "narrow", b, "0.1 GB free");
    choices::record("site-b", "wide", b);
    let all = choices::snapshot();
    assert_eq!(all.len(), 2);
    assert!(all[1].changed.is_some(), "{all:?}");
    let scf = Certificate::for_method_kind("rhf").with_run_choices();
    assert_eq!(scf.routes.len(), 2);
    assert_eq!(scf.warnings.len(), 1);
    // A post-SCF certificate carries each once, under the reference's name.
    let post = Certificate::for_post_scf("rimp2", &scf);
    assert_eq!(post.routes.len(), 2, "{:?}", post.routes);
    drop(run);
    assert!(global().is_none() && choices::snapshot().is_empty());
}

/// Catches: a width that a full pool cuts recorded as a change by live memory
/// where the pool is the budget itself, so that it is as short at every run; or
/// not recorded as one in any other pool.
#[test]
fn a_cut_width_is_a_change_only_in_a_pool_that_is_not_the_budget() {
    let _s = CleanSlot::acquire();
    unset_env();
    let budget = resolve_numeric_budget(Some(GIB));
    const FREE: usize = 1024;
    for (capacity, changed) in [(GIB / 2, true), (GIB, false), (2 * GIB, true)] {
        install_global(MemoryPool::with_capacity_bytes(capacity));
        let _held = reserve_global("held", capacity - FREE).unwrap();
        choices::record_short("direct", "less", budget, "two things");
        let rule = WidthRule::up_to(100);
        let width = rule.for_site("width", (budget, GIB), FREE, 64, "vectors");
        let sum = SumBlocks::for_site("sum", 1000, 256, (Some(GIB), 1), 64);
        assert_eq!((width, sum.block), (16, 16), "vacuous");
        let all = choices::snapshot();
        assert_eq!(all.len(), 3, "{all:?}");
        for c in &all {
            let is = (c.changed.is_some(), c.narrowed.is_some());
            assert_eq!(is, (changed, !changed), "pool of {capacity}: {c:?}");
        }
        clear_global();
    }
}

/// Catches: a stage that sizes from the rest of a set budget (what another
/// tensor left of it) recorded as changed by live memory, though the pool is the
/// set budget and is as short at every run.
#[test]
fn the_rest_of_a_set_budget_is_not_live_memory() {
    let _s = CleanSlot::acquire();
    unset_env();
    for (set, changed) in [(Some(GIB), false), (None, true)] {
        let pool = match set {
            Some(_) => install_resolved_global(set).1,
            None => {
                let pool = MemoryPool::with_capacity_bytes(GIB);
                install_global(pool.clone());
                pool
            }
        };
        let mut rest = resolve_numeric_budget(None);
        rest.bytes = pool.capacity_bytes() / 2;
        choices::record_short("rest", "less", rest, "two things");
        let c = choices::snapshot().pop().expect("recorded");
        assert_eq!(c.changed.is_some(), changed, "{set:?}: {c:?}");
        clear_global();
    }
}

/// Catches: a pre-stage's choice recorded as the calculation's own (a fitted
/// guess named as the J/K route of an exact SCF), or one that hides it.
#[test]
fn a_stages_choices_are_kept_under_its_name() {
    let _s = CleanSlot::acquire();
    unset_env();
    let run = PoolScope::enter(Some(GIB));
    let b = resolve_numeric_budget(None);
    choices::record("route", "exact", b);
    let out = choices::in_stage("guess", || {
        assert!(choices::snapshot().is_empty());
        choices::record_changed("route", "fitted", b, "0.1 GB free");
        7
    });
    assert_eq!(out, 7);
    choices::record("route", "exact again", b);
    let all = choices::snapshot();
    let seen: Vec<_> = all.iter().map(|c| (&*c.site, &*c.chosen)).collect();
    assert_eq!(seen, [("route", "exact again"), ("guess route", "fitted")]);
    // Read back from a file, they are the same record.
    drop(run);
    let _run = PoolScope::enter(Some(GIB));
    choices::restore(all.clone());
    assert_eq!(choices::snapshot(), all);
}

/// Catches: an outer width that moves a block edge, so that two budgets sum in
/// different blocks.
#[test]
fn every_outer_width_that_holds_a_block_gives_the_same_blocks() {
    let (n, block) = (1000, 256);
    let cut = |units: usize| {
        let s = SumBlocks::within(n, block, units * 8, 8);
        let blocks: Vec<_> = s.spans(n).flat_map(|(a, b)| s.blocks_in(a, b)).collect();
        (s, blocks)
    };
    let want: Vec<_> = sum_blocks(block, 0, n).collect();
    assert_eq!(want, [(0, 256), (256, 512), (512, 768), (768, 1000)]);
    let mut outers = std::collections::BTreeSet::new();
    for units in [256, 300, 600, 999, 1000, 5000] {
        let (s, blocks) = cut(units);
        assert_eq!(blocks, want, "{units}");
        assert!(s.outer <= units && s.narrowed_from(n, block).is_none());
        outers.insert(s.outer);
    }
    assert!(outers.len() >= 3, "vacuous: {outers:?}");
    // Below one block the cut narrows and says so.
    let (s, blocks) = cut(100);
    assert_eq!((s.block, s.outer), (100, 100));
    assert_eq!(s.narrowed_from(n, block), Some(256));
    assert_ne!(blocks, want);
    // A sum shorter than a block is one block.
    assert_eq!(SumBlocks::within(7, 256, 8 * 7, 8).outer, 7);
}
