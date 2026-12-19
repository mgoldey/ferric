//! Which tensors stay in memory and which go to scratch disk.
//!
//! A method declares its file-backable tensors as [`StoreWant`]s, in the order
//! they should move to disk, beside the rest of its [`MemoryPlan`]. [`decide_all`]
//! keeps everything in memory when the plan fits; otherwise it moves wants to disk
//! one at a time, in order, until it does. A disk-backed tensor charges two read
//! panels (the one being used and the one being read ahead) instead of its full
//! size. The run is refused only when the plan does not fit with every movable want
//! on disk.
//!
//! The panel width is the consumer's, fixed before the decision from (shape,
//! budget) alone, so the arithmetic is the same on either tier and so are the bits.

use ferric_core::error::FerricError;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use std::sync::atomic::{AtomicU8, Ordering};

/// Where a tensor lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Whole tensor in memory.
    Memory,
    /// Unlinked scratch file, read in panels.
    Disk,
}

/// The user's storage policy: `[memory] storage`, env `FERRIC_STORAGE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoragePolicy {
    /// Memory when the plan fits, else disk (the default).
    Auto,
    /// Never use disk; refuse when memory does not fit.
    Memory,
    /// Every movable tensor on disk (tests, and very small memory).
    Disk,
}

impl std::str::FromStr for StoragePolicy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "memory" => Ok(Self::Memory),
            "disk" => Ok(Self::Disk),
            other => Err(format!(
                "storage = \"{other}\": expected \"auto\", \"memory\" or \"disk\""
            )),
        }
    }
}

/// Env var read when no explicit policy is set.
pub const STORAGE_ENV: &str = "FERRIC_STORAGE";

// 0 = unset (use env), 1 = Auto, 2 = Memory, 3 = Disk.
static EXPLICIT_POLICY: AtomicU8 = AtomicU8::new(0);

/// Set the storage policy for the rest of the process (`None` restores the env
/// default). Called once at startup by the CLI and Python.
pub fn set_storage_policy(policy: Option<StoragePolicy>) {
    let v = match policy {
        None => 0,
        Some(StoragePolicy::Auto) => 1,
        Some(StoragePolicy::Memory) => 2,
        Some(StoragePolicy::Disk) => 3,
    };
    EXPLICIT_POLICY.store(v, Ordering::Relaxed);
}

/// The policy in force: explicit, else `FERRIC_STORAGE`, else [`StoragePolicy::Auto`].
/// A malformed env value is an error rather than a silent default.
pub fn storage_policy() -> Result<StoragePolicy, FerricError> {
    match EXPLICIT_POLICY.load(Ordering::Relaxed) {
        1 => return Ok(StoragePolicy::Auto),
        2 => return Ok(StoragePolicy::Memory),
        3 => return Ok(StoragePolicy::Disk),
        _ => {}
    }
    match ferric_core::config::env_lookup(STORAGE_ENV) {
        Some(v) => v
            .parse()
            .map_err(|e| FerricError::General(format!("{STORAGE_ENV}: {e}"))),
        None => Ok(StoragePolicy::Auto),
    }
}

/// One file-backable tensor of a method.
#[derive(Clone, Debug)]
pub struct StoreWant {
    /// Plan label, e.g. `"B(P|ab) [a][P][c]"`.
    pub label: String,
    /// Rows along the panel axis.
    pub rows: usize,
    /// f64 per row.
    pub cols: usize,
    /// Rows per panel the consumer reads (and computes with). At least 1.
    pub panel_rows: usize,
    /// Whether it may go to disk. A tensor the consumer only has an in-memory
    /// code path for stays in memory.
    pub movable: bool,
}

impl StoreWant {
    /// A movable want.
    pub fn new(label: impl Into<String>, rows: usize, cols: usize, panel_rows: usize) -> Self {
        Self {
            label: label.into(),
            rows,
            cols,
            panel_rows: panel_rows.clamp(1, rows.max(1)),
            movable: true,
        }
    }

    fn elems(&self) -> usize {
        self.rows.saturating_mul(self.cols)
    }

    /// Current read panel plus the read-ahead panel.
    fn disk_elems(&self) -> usize {
        2usize
            .saturating_mul(self.panel_rows)
            .saturating_mul(self.cols)
            .min(self.elems())
    }
}

/// The decision for one want.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Residency {
    /// Memory or disk.
    pub tier: Tier,
    /// The want's panel rows (echoed so a store can be built from this alone).
    pub panel_rows: usize,
}

impl Residency {
    /// In memory, read in panels of `panel_rows`.
    pub fn memory(panel_rows: usize) -> Self {
        Self {
            tier: Tier::Memory,
            panel_rows: panel_rows.max(1),
        }
    }
}

fn declare(plan: &mut MemoryPlan, w: &StoreWant, tier: Tier) {
    match tier {
        Tier::Memory => plan.reserve(&w.label, w.elems(), Lifetime::Resident),
        Tier::Disk => plan.reserve(&w.label, w.disk_elems(), Lifetime::Resident),
    };
}

/// Decide every want of a method together, declaring each in `plan` at its tier.
///
/// `wants` is in the order they move to disk: put first what is read once per
/// iteration, before what is re-read once per panel of another tensor, and larger
/// before smaller within that. On success the plan fits and the returned
/// residencies are parallel to `wants`. A move to disk prints one line naming the
/// tensor, its size and the scratch directory.
pub fn decide_all(
    plan: &mut MemoryPlan,
    wants: &[StoreWant],
) -> Result<Vec<Residency>, FerricError> {
    let method = plan.label().to_string();
    decide_all_with(plan, wants, storage_policy()?, &mut |w| {
        eprintln!(
            "[ferric] {} ({:.2} GB) does not fit the memory budget beside the rest of \
             {method}; it is kept on scratch disk in {} and read in panels of {} rows",
            w.label,
            (w.elems() * 8) as f64 / 1e9,
            super::scratch::scratch_dir().display(),
            w.panel_rows,
        )
    })
}

/// [`decide_all`] with the policy and the move notice injected (tests).
pub fn decide_all_with(
    plan: &mut MemoryPlan,
    wants: &[StoreWant],
    policy: StoragePolicy,
    notice: &mut dyn FnMut(&StoreWant),
) -> Result<Vec<Residency>, FerricError> {
    let mut tiers: Vec<Tier> = wants
        .iter()
        .map(|w| {
            if policy == StoragePolicy::Disk && w.movable {
                Tier::Disk
            } else {
                Tier::Memory
            }
        })
        .collect();
    for (w, &t) in wants.iter().zip(&tiers) {
        declare(plan, w, t);
    }
    if policy == StoragePolicy::Auto {
        for (k, w) in wants.iter().enumerate() {
            if plan.check().is_ok() {
                break;
            }
            if w.movable {
                tiers[k] = Tier::Disk;
                declare(plan, w, Tier::Disk);
            }
        }
    }
    plan.check()?;
    if policy == StoragePolicy::Auto {
        for (w, &t) in wants.iter().zip(&tiers) {
            if t == Tier::Disk {
                notice(w);
            }
        }
    }
    Ok(wants
        .iter()
        .zip(tiers)
        .map(|(w, tier)| Residency {
            tier,
            panel_rows: w.panel_rows,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(gb: f64) -> MemoryPlan {
        let mut p = MemoryPlan::with_budget_bytes((gb * 1e9) as usize, "test");
        p.reserve("fixed", 100_000_000, Lifetime::Resident); // 0.8 GB
        p
    }

    fn wants() -> Vec<StoreWant> {
        vec![
            StoreWant::new("big", 1000, 250_000, 10), // 2.0 GB, panels 2×20 MB
            StoreWant::new("small", 100, 250_000, 10), // 0.2 GB
        ]
    }

    #[test]
    fn everything_in_memory_when_it_fits() {
        let mut p = plan(4.0);
        let r = decide_all_with(&mut p, &wants(), StoragePolicy::Auto, &mut |_| panic!()).unwrap();
        assert!(r.iter().all(|r| r.tier == Tier::Memory));
    }

    #[test]
    fn moves_in_order_until_it_fits() {
        let mut p = plan(1.5);
        let mut moved = Vec::new();
        let r = decide_all_with(&mut p, &wants(), StoragePolicy::Auto, &mut |w| {
            moved.push(w.label.clone())
        })
        .unwrap();
        assert_eq!(r[0].tier, Tier::Disk);
        assert_eq!(r[1].tier, Tier::Memory);
        assert_eq!(moved, vec!["big".to_string()]);
        assert!(p.peak_bytes() <= p.budget_bytes());
    }

    #[test]
    fn refuses_only_when_disk_does_not_fit_either() {
        let mut p = plan(0.85);
        let e = decide_all_with(&mut p, &wants(), StoragePolicy::Auto, &mut |_| {}).unwrap_err();
        assert!(format!("{e}").contains("memory plan"));
    }

    #[test]
    fn memory_policy_never_moves_and_disk_policy_always_does() {
        let mut p = plan(1.5);
        assert!(decide_all_with(&mut p, &wants(), StoragePolicy::Memory, &mut |_| {}).is_err());
        let mut p = plan(100.0);
        let r = decide_all_with(&mut p, &wants(), StoragePolicy::Disk, &mut |_| {}).unwrap();
        assert!(r.iter().all(|r| r.tier == Tier::Disk));
    }

    #[test]
    fn immovable_wants_stay() {
        let mut ws = wants();
        ws[0].movable = false;
        let mut p = plan(1.5);
        let r = decide_all_with(&mut p, &ws, StoragePolicy::Auto, &mut |_| {});
        assert!(r.is_err());
    }

    #[test]
    fn policy_parses() {
        assert_eq!("Disk".parse::<StoragePolicy>(), Ok(StoragePolicy::Disk));
        assert!("ssd".parse::<StoragePolicy>().is_err());
    }
}
