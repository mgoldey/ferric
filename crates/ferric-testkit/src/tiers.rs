//! Storage-tier equality: a result is bitwise the same with its tensors in
//! memory, on scratch disk and recomputed (principle 2 of the tensor store),
//! and the stores under test really left memory.
//!
//! The storage policy is process-global. Everything here runs under
//! [`POLICY`], so tests of one binary that use it may run side by side; a test
//! that sets the policy by hand must hold the same lock.

use ferric_tensors::store::set_storage_policy;
use ferric_tensors::store::trace::record;
pub use ferric_tensors::store::trace::Placed;
pub use ferric_tensors::store::{StoragePolicy, Tier};
use std::sync::{Mutex, MutexGuard};

/// Held while a test sets the process storage policy.
pub static POLICY: Mutex<()> = Mutex::new(());

/// [`POLICY`], recovered if an earlier test panicked while holding it.
pub fn policy_lock() -> MutexGuard<'static, ()> {
    POLICY.lock().unwrap_or_else(|e| e.into_inner())
}

/// `f()` under the storage policy `p` (restored afterwards, also on a panic),
/// and the stores it put off memory on this thread. The caller holds
/// [`policy_lock`].
pub fn placed_under<T>(p: StoragePolicy, f: impl FnOnce() -> T) -> (T, Vec<Placed>) {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            set_storage_policy(None);
        }
    }
    set_storage_policy(Some(p));
    let _restore = Restore;
    record(f)
}

/// A store a family must move: its label (or a part of it) and the tier it
/// takes under `storage = "recompute"`: [`Tier::Recompute`], or
/// [`Tier::Disk`] for values that cannot be recomputed (a DIIS history).
pub type Moves<'a> = (&'a str, Tier);

/// Under `p`, every store of `moves` was put at the tier `p` asks for.
fn assert_moved(what: &str, p: StoragePolicy, moves: &[Moves<'_>], placed: &[Placed]) {
    for &(label, recomputed) in moves {
        let want = match p {
            StoragePolicy::Disk => Tier::Disk,
            _ => recomputed,
        };
        let mut hits = placed.iter().filter(|s| s.what.contains(label)).peekable();
        assert!(
            hits.peek().is_some() && hits.all(|s| s.tier == want),
            "{what}, storage {p:?}: \"{label}\" was not (always) at {want:?}; stores off memory: \
             {placed:?}"
        );
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_same_bits(what: &str, p: StoragePolicy, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: {p:?} result length");
    let changed: Vec<(usize, f64)> = (0..got.len())
        .filter(|&i| got[i].to_bits() != want[i].to_bits())
        .map(|i| (i, (got[i] - want[i]).abs()))
        .collect();
    let worst = changed.iter().fold(
        (0, 0.0),
        |m: (usize, f64), c| {
            if c.1 > m.1 {
                *c
            } else {
                m
            }
        },
    );
    assert!(
        changed.is_empty(),
        "{what}: storage {p:?} changed {} of {} numbers; largest difference {:e} in number {}; \
         the first (number, difference): {:?}",
        changed.len(),
        got.len(),
        worst.1,
        worst.0,
        &changed[..changed.len().min(4)]
    );
}

/// `f` returns the numbers a family reports (energies, gradient elements).
/// Runs it under `storage = "memory"`, `"disk"` and `"recompute"` and asserts:
///
/// * the memory run put nothing off memory;
/// * each store of `moves` left memory under the other two, at the tier asked
///   for, so the comparison is not memory against memory;
/// * all three results are finite, nonempty and the same bits.
///
/// Returns the result. Use a budget the memory run fits in; for a budget only
/// the other tiers can meet, [`assert_off_memory_tiers_agree`].
pub fn assert_tiers_agree(
    what: &str,
    moves: &[Moves<'_>],
    mut f: impl FnMut() -> Vec<f64>,
) -> Vec<f64> {
    assert!(!moves.is_empty(), "{what}: name the stores under test");
    let _g = policy_lock();
    let (want, placed) = placed_under(StoragePolicy::Memory, &mut f);
    assert!(
        placed.is_empty(),
        "{what}: storage \"memory\" left memory: {placed:?}"
    );
    assert!(
        !want.is_empty() && want.iter().all(|x| x.is_finite()),
        "{what}: result {want:?}"
    );
    for p in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let (got, placed) = placed_under(p, &mut f);
        assert_moved(what, p, moves, &placed);
        assert_same_bits(what, p, &got, &want);
    }
    want
}

/// [`assert_tiers_agree`] for a budget the memory tier does not fit: disk
/// against recompute, with every store of `moves` in more than one panel.
pub fn assert_off_memory_tiers_agree(
    what: &str,
    moves: &[Moves<'_>],
    mut f: impl FnMut() -> Vec<f64>,
) -> Vec<f64> {
    assert!(!moves.is_empty(), "{what}: name the stores under test");
    let _g = policy_lock();
    let mut run = |p| {
        let (got, placed) = placed_under(p, &mut f);
        assert_moved(what, p, moves, &placed);
        for s in &placed {
            assert!(
                s.panel_rows < s.rows || !moves.iter().any(|m| s.what.contains(m.0)),
                "{what}, storage {p:?}: one panel only: {s:?}"
            );
        }
        got
    };
    let want = run(StoragePolicy::Disk);
    let got = run(StoragePolicy::Recompute);
    assert!(
        !want.is_empty() && want.iter().all(|x| x.is_finite()),
        "{what}: result {want:?}"
    );
    assert_same_bits(what, StoragePolicy::Recompute, &got, &want);
    want
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::memory::plan::MemoryPlan;
    use ferric_tensors::store::{decide_all, Panels, StoreWant};

    /// A family with one recomputable store; `skew` is added off memory, to
    /// stand for a tier that changes the result.
    fn family(ignores_policy: bool, skew: f64) -> Vec<f64> {
        let mut plan = MemoryPlan::with_budget_bytes(1 << 20, "toy");
        let want = StoreWant::new("toy store", 6, 4, 2).recomputable();
        let mut r = decide_all(&mut plan, &[want]).unwrap()[0];
        if ignores_policy {
            r.tier = Tier::Memory;
        }
        let off = f64::from(r.tier != Tier::Memory) * skew;
        let mut p = Panels::build(6, 4, "toy store", &r, |r0, mut v| {
            v.fill(r0 as f64 + 0.1);
            Ok(())
        })
        .unwrap();
        let mut sum = off;
        p.for_each_panel(|_, v| {
            sum += v.sum();
            Ok(())
        })
        .unwrap();
        vec![sum]
    }

    #[test]
    fn a_family_whose_store_moves_and_keeps_its_bits_passes() {
        let moves = [("toy", Tier::Recompute)];
        let v = assert_tiers_agree("toy", &moves, || family(false, 0.0));
        assert_eq!(
            v,
            assert_off_memory_tiers_agree("toy", &moves, || family(false, 0.0))
        );
    }

    #[test]
    #[should_panic(expected = "was not (always) at Disk")]
    fn a_family_that_stays_in_memory_fails() {
        assert_tiers_agree("toy", &[("toy", Tier::Recompute)], || family(true, 0.0));
    }

    #[test]
    #[should_panic(expected = "changed bits")]
    fn a_tier_that_changes_one_bit_fails() {
        assert_tiers_agree("toy", &[("toy", Tier::Recompute)], || family(false, 1e-13));
    }
}
