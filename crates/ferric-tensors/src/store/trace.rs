//! What the stores of a run did: a recorder tests use to prove that a run went
//! through the storage tier it was meant to test.
//!
//! [`record`] runs a closure and returns every store the calling thread put
//! off memory while it ran. Off (the normal state) a note costs one
//! thread-local read. The record is per thread, so tests running side by side
//! do not see each other's stores; a store built on another thread (inside a
//! rayon task) is not seen.

use super::Tier;
use std::cell::RefCell;

/// One store built on disk or as a recomputed tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    /// The store's label.
    pub what: String,
    /// [`Tier::Disk`] or [`Tier::Recompute`].
    pub tier: Tier,
    /// Rows of the store (its panel axis).
    pub rows: usize,
    /// Rows per panel, at most `rows`.
    pub panel_rows: usize,
}

/// Read and write calls on scratch files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoCalls<T = u64> {
    /// Reads.
    pub reads: T,
    /// Writes.
    pub writes: T,
}

/// The calls on one scratch file, noted when it is dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileIo {
    /// The file's label.
    pub what: String,
    /// Its reads and writes, from every thread.
    pub calls: IoCalls,
}

thread_local! {
    static IO: RefCell<Option<Vec<FileIo>>> = const { RefCell::new(None) };
    static RECORD: RefCell<Option<Vec<Placed>>> = const { RefCell::new(None) };
}

/// Note a store of `rows` rows in panels of `panel_rows` built at `tier`; a
/// no-op at [`Tier::Memory`] and outside [`record`].
pub fn note(what: &str, tier: Tier, rows: usize, panel_rows: usize) {
    if tier == Tier::Memory {
        return;
    }
    RECORD.with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push(Placed {
                what: what.to_string(),
                tier,
                rows,
                panel_rows: panel_rows.clamp(1, rows.max(1)),
            });
        }
    });
}

/// `f()` and the off-memory stores this thread built during it, in order.
/// Not nested: an inner `record` ends the outer one's list.
pub fn record<T>(f: impl FnOnce() -> T) -> (T, Vec<Placed>) {
    /// Stops recording even when `f` panics.
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            RECORD.with(|r| *r.borrow_mut() = None);
        }
    }
    RECORD.with(|r| *r.borrow_mut() = Some(Vec::new()));
    let _stop = Stop;
    let out = f();
    let placed = RECORD.with(|r| r.borrow_mut().take()).unwrap_or_default();
    (out, placed)
}

/// Note the calls on a file that is being dropped; a no-op outside
/// [`record_io`].
pub(super) fn note_io(what: &str, calls: IoCalls) {
    // `try_with`: a file may be dropped while its thread shuts down.
    let _ = IO.try_with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push(FileIo {
                what: what.to_string(),
                calls,
            });
        }
    });
}

/// `f()` and the calls on every scratch file this thread dropped during it, in
/// order: a test's guard against a store read or written in small pieces. The
/// calls of all threads count; files that outlive `f` are not listed. Not
/// nested, like [`record`].
pub fn record_io<T>(f: impl FnOnce() -> T) -> (T, Vec<FileIo>) {
    /// Stops recording even when `f` panics.
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            IO.with(|r| *r.borrow_mut() = None);
        }
    }
    IO.with(|r| *r.borrow_mut() = Some(Vec::new()));
    let _stop = Stop;
    let out = f();
    let files = IO.with(|r| r.borrow_mut().take()).unwrap_or_default();
    (out, files)
}

#[cfg(test)]
mod tests {
    use super::super::{PanelStore, Panels, RaggedStore, Residency, Tier, VecHistory};
    use super::*;

    /// Every off-memory store is recorded once, with its label, tier and
    /// panels; memory stores and stores outside `record` are not.
    #[test]
    fn every_off_memory_store_is_recorded_once() {
        let r = |tier| Residency {
            tier,
            panel_rows: 2,
        };
        let build = || {
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                Panels::build(5, 3, "panels", &r(tier), |_, _| Ok(())).unwrap();
                RaggedStore::build(&[1, 2, 3], 2, "ragged", tier, |_, _| Ok(())).unwrap();
            }
            for tier in [Tier::Memory, Tier::Disk] {
                PanelStore::new(4, 3, "store", &r(tier)).unwrap();
                VecHistory::new(3, 7, "history", tier).unwrap();
            }
        };
        build();
        let ((), placed) = record(build);
        let seen: Vec<_> = placed
            .iter()
            .map(|p| (p.what.as_str(), p.tier, p.rows))
            .collect();
        assert_eq!(
            seen,
            [
                ("panels", Tier::Disk, 5),
                ("ragged", Tier::Disk, 3),
                ("panels", Tier::Recompute, 5),
                ("ragged", Tier::Recompute, 3),
                ("store", Tier::Disk, 4),
                ("history", Tier::Disk, 3),
            ]
        );
        assert!(placed.iter().all(|p| p.panel_rows <= 2));
        assert!(record(|| ()).1.is_empty(), "nothing kept between records");
    }
}
