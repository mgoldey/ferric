//! The unset three-index budget is detected from this machine's RAM, not the old
//! blind 2 GiB cap, so the DF-JK tensor stays in memory where it fits. A set one
//! is taken as given: config over environment over detection.
//!
//! Keep this file to ONE test. The detected budget is the first reading of the
//! process, kept from then on, so it can be compared with free memory only right
//! after that reading; and the test changes the process environment.

use ferric_core::memory::{detect_available_bytes, resolve_budget, BudgetSource};
use ferric_scf::rhf::resolve_three_index_budget;

const GIB: usize = 1 << 30;
/// The old default, a cap whatever the RAM.
const OLD_CAP: usize = 2 * GIB;
/// The part of the available RAM the resolver documents for a detected budget.
const DETECTED_PART: f64 = 0.8;
/// How far free memory may move, relatively, between two readings in a row
/// while other jobs run.
const DRIFT: f64 = 0.1;

#[test]
fn three_index_budget_auto_detects_ram_on_default() {
    // The legacy and the unified variable both feed the resolver.
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_OOC_BUDGET_GB") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_MEM_BUDGET_GB") };

    // (1) Unset (0) is detected. A reading on each side of the resolver's own.
    let read = || detect_available_bytes().expect("free memory is readable here");
    let before = read();
    let auto = resolve_three_index_budget(0);
    let after = read();
    eprintln!("free {before} B, then {after} B; detected budget {auto} B");
    assert_eq!(resolve_budget(None).source, BudgetSource::AutoDetected);
    let least = DETECTED_PART * before.min(after) as f64 * (1.0 - DRIFT);
    let most = DETECTED_PART * before.max(after) as f64 * (1.0 + DRIFT);
    assert!(
        (least..=most).contains(&(auto as f64)),
        "budget {auto} B is not {DETECTED_PART} of the {before} to {after} B available"
    );
    if least > OLD_CAP as f64 {
        assert!(auto > OLD_CAP, "{auto} B is capped at the old 2 GiB");
    }
    assert_eq!(resolve_three_index_budget(0), auto, "the reading is kept");

    // (2) A set config value is taken as given, a deliberate 2 GiB included.
    let set = 7 * GIB;
    for config in [set, OLD_CAP] {
        assert_eq!(resolve_three_index_budget(config), config);
    }

    // (3) Each variable fills in for an unset config only.
    for (var, gib) in [("FERRIC_OOC_BUDGET_GB", 3), ("FERRIC_MEM_BUDGET_GB", 5)] {
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(var, gib.to_string()) };
        assert_eq!(resolve_three_index_budget(0), gib * GIB, "{var}");
        assert_eq!(resolve_three_index_budget(set), set, "config over {var}");
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(var) };
    }
}
