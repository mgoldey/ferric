//! Where scratch files go, and whether the disk there can hold them.
//!
//! One place for the scratch directory and the free-space preflight, shared by
//! every file-backed tensor ([`super::SlabFile`]) and by ferric-integrals' 3-index
//! spill.
//!
//! Directory precedence: [`set_scratch_dir`] (the CLI's `[memory] scratch_dir`, the
//! Python keyword), then `FERRIC_SCRATCH_DIR`, then `std::env::temp_dir()`
//! (`$TMPDIR`, else `/tmp`).

use super::os::free_bytes_at;
use super::residency::{storage_policy, StoragePolicy, STORAGE_ENV};
use ferric_core::error::FerricError;
use std::path::PathBuf;
use std::sync::RwLock;

/// Env var naming the scratch directory when no explicit one is set.
pub const SCRATCH_DIR_ENV: &str = "FERRIC_SCRATCH_DIR";

/// Absolute headroom floor: never leave the scratch partition with less than this.
///
/// 2 GB is larger than the working set of the things that share a `/tmp` with a
/// ferric run and break badly when it fills (OS and journal scratch, other jobs'
/// temp files, cargo/rustc incremental scratch). Being 2 GB conservative on a large
/// write costs nothing; being 0 GB conservative wedges the box.
pub const HEADROOM_BYTES: u64 = 2_000_000_000;

/// Proportional headroom: never use more than `1 - this` of the free space. On a
/// multi-TB scratch filesystem a flat 2 GB is noise, and filesystems degrade well
/// before literal zero. Below 100 GB free the flat floor is the larger arm.
pub const HEADROOM_FRACTION: f64 = 0.02;

static EXPLICIT_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Set the scratch directory for the rest of the process (`None` restores the
/// env/default precedence). Called once at startup by the CLI and Python.
pub fn set_scratch_dir(dir: Option<PathBuf>) {
    *EXPLICIT_DIR.write().unwrap_or_else(|e| e.into_inner()) = dir;
}

/// The directory scratch files are created in (see the module doc for precedence).
pub fn scratch_dir() -> PathBuf {
    scratch_dir_with(explicit_dir(), |k| std::env::var_os(k))
}

/// [`scratch_dir`] with the explicit value and the env lookup injected (tests
/// must not mutate the process environment).
pub fn scratch_dir_with(
    explicit: Option<PathBuf>,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> PathBuf {
    named_scratch_dir_with(explicit, env).unwrap_or_else(std::env::temp_dir)
}

/// The directory the user named, explicitly or by env; `None` when neither did.
fn named_scratch_dir_with(
    explicit: Option<PathBuf>,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    explicit.or_else(|| {
        env(SCRATCH_DIR_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
}

/// [`named_scratch_dir_with`] for this process.
pub(super) fn named_scratch_dir() -> Option<PathBuf> {
    named_scratch_dir_with(explicit_dir(), |k| std::env::var_os(k))
}

fn explicit_dir() -> Option<PathBuf> {
    EXPLICIT_DIR
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// The headroom kept free on a partition with `free` bytes available.
pub fn headroom_bytes(free: u64) -> u64 {
    HEADROOM_BYTES.max((free as f64 * HEADROOM_FRACTION) as u64)
}

/// Whether `needed` bytes fit in `free` with [`headroom_bytes`] to spare.
pub fn disk_fits(needed: u64, free: u64) -> bool {
    needed.saturating_add(headroom_bytes(free)) <= free
}

/// What [`free_bytes`] answers in place of the disk.
#[derive(Clone, Copy, PartialEq)]
enum Assumed {
    /// Room for everything ([`with_ample_disk`]).
    Ample,
    /// This many bytes ([`with_free_bytes`]).
    Free(u64),
}

impl Assumed {
    fn free_bytes(self) -> Option<u64> {
        match self {
            Self::Ample => None,
            Self::Free(free) => Some(free),
        }
    }
}

thread_local! {
    static ASSUMED: std::cell::Cell<Option<Assumed>> = const { std::cell::Cell::new(None) };
}

/// `run` with `assumed` in place of the disk, on this thread.
fn assuming<R>(assumed: Assumed, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<Assumed>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ASSUMED.set(self.0);
        }
    }
    let _restore = Restore(ASSUMED.replace(Some(assumed)));
    run()
}

/// Free bytes in `dir`, or `None` when it cannot be measured (and inside
/// [`with_ample_disk`]).
pub fn free_bytes(dir: &std::path::Path) -> Option<u64> {
    ASSUMED
        .get()
        .map_or_else(|| free_bytes_at(dir), Assumed::free_bytes)
}

/// What the planner `plan` answers if the scratch disk had room for every
/// store, on this thread: how a caller tells a plan that failed for want of
/// disk from one that failed for want of memory. Nothing it decides may be run,
/// so [`super::move_notice`] prints nothing in it.
pub fn with_ample_disk<R>(plan: impl FnOnce() -> R) -> R {
    assuming(Assumed::Ample, plan)
}

/// `run` as if the scratch disk had `free` bytes, on this thread: how a test
/// meets a full disk.
pub fn with_free_bytes<R>(free: u64, run: impl FnOnce() -> R) -> R {
    assuming(Assumed::Free(free), run)
}

/// Bytes the scratch files of one [`with_room_for_writes`] can still take.
pub(super) type WriteRoom = std::sync::Arc<std::sync::atomic::AtomicU64>;

thread_local! {
    static WRITE_ROOM: std::cell::RefCell<Option<WriteRoom>> =
        const { std::cell::RefCell::new(None) };
}

/// `run` with scratch files, of those this thread creates, that together take
/// `bytes` and then fail: how a test meets a disk that others fill after the
/// free space was measured.
pub fn with_room_for_writes<R>(bytes: u64, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<WriteRoom>);
    impl Drop for Restore {
        fn drop(&mut self) {
            WRITE_ROOM.replace(self.0.take());
        }
    }
    let room = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(bytes));
    let _restore = Restore(WRITE_ROOM.replace(Some(room)));
    run()
}

/// The room a file created on this thread is held to, inside
/// [`with_room_for_writes`].
pub(super) fn write_room() -> Option<WriteRoom> {
    WRITE_ROOM.with_borrow(Clone::clone)
}

/// Whether this thread is inside [`with_ample_disk`].
pub(super) fn asks_only() -> bool {
    ASSUMED.get() == Some(Assumed::Ample)
}

/// Refuse a scratch write of `needed` bytes for `what` that the scratch directory
/// cannot hold with headroom. An unmeasurable directory proceeds (the write itself
/// will fail loudly if the disk really is full), as the 3-index spill always has.
pub fn preflight(needed: u64, what: &str) -> Result<(), FerricError> {
    let dir = scratch_dir();
    match free_bytes(&dir) {
        Some(free) if !disk_fits(needed, free) => Err(FerricError::General(no_room(
            needed,
            what,
            &dir,
            free,
            storage_policy()?,
        ))),
        _ => Ok(()),
    }
}

/// The refusal of [`preflight`]. Under `disk` and `recompute` the policy sent the
/// tensor to disk, so a larger memory budget would not keep it in memory.
fn no_room(
    needed: u64,
    what: &str,
    dir: &std::path::Path,
    free: u64,
    policy: StoragePolicy,
) -> String {
    let named = match policy {
        StoragePolicy::Disk => Some("disk"),
        StoragePolicy::Recompute => Some("recompute"),
        StoragePolicy::Auto | StoragePolicy::Memory => None,
    };
    let larger_disk =
        format!("point scratch at a larger disk ([memory] scratch_dir / {SCRATCH_DIR_ENV})");
    let remedies = match named {
        Some(storage) => format!(
            "{larger_disk}, or leave out [memory] storage = \"{storage}\" ({STORAGE_ENV}), \
             which puts it on disk at every memory budget"
        ),
        None => format!(
            "raise [memory] budget_gb / FERRIC_MEM_BUDGET_GB so it stays in memory, or \
             {larger_disk}"
        ),
    };
    format!(
        "{what} needs {:.2} GB of scratch disk in {} but only {:.2} GB is free there (a {:.2} GB \
         margin is kept so the write cannot fill the partition). Remedies: {remedies}.",
        needed as f64 / 1e9,
        dir.display(),
        free as f64 / 1e9,
        headroom_bytes(free) as f64 / 1e9,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches: an ample-disk question that leaks out of its closure.
    #[test]
    fn ample_disk_is_assumed_only_inside_the_question() {
        let dir = std::env::temp_dir();
        assert!(free_bytes(&dir).is_some(), "vacuous: unmeasurable");
        with_ample_disk(|| {
            assert_eq!(free_bytes(&dir), None);
            with_ample_disk(|| ());
            assert_eq!(free_bytes(&dir), None);
        });
        with_free_bytes(7, || assert_eq!(free_bytes(&dir), Some(7)));
        assert!(free_bytes(&dir).is_some_and(|free| free != 7));
    }

    /// Catches: a run told to raise a budget that would not keep the tensor in
    /// memory, and one that is not told it could.
    #[test]
    fn the_refusal_names_only_remedies_that_help() {
        let text = |policy| {
            no_room(
                3_000_000_000,
                "B",
                std::path::Path::new("/small"),
                1_000_000_000,
                policy,
            )
        };
        for (policy, key) in [
            (StoragePolicy::Disk, "storage = \"disk\""),
            (StoragePolicy::Recompute, "storage = \"recompute\""),
        ] {
            let t = text(policy);
            for part in [
                "needs 3.00 GB",
                "/small",
                "1.00 GB is free",
                SCRATCH_DIR_ENV,
                key,
            ] {
                assert!(t.contains(part), "{part}: {t}");
            }
            assert!(!t.contains("budget_gb"), "{t}");
        }
        let t = text(StoragePolicy::Auto);
        assert!(
            t.contains("budget_gb") && t.contains(SCRATCH_DIR_ENV),
            "{t}"
        );
        assert!(!t.contains("leave out"), "{t}");
    }

    #[test]
    fn explicit_beats_env_beats_temp() {
        let env = |k: &str| (k == SCRATCH_DIR_ENV).then(|| "/from/env".into());
        assert_eq!(
            scratch_dir_with(Some("/explicit".into()), env),
            PathBuf::from("/explicit")
        );
        assert_eq!(scratch_dir_with(None, env), PathBuf::from("/from/env"));
        assert_eq!(scratch_dir_with(None, |_| None), std::env::temp_dir());
        assert_eq!(named_scratch_dir_with(None, env), Some("/from/env".into()));
        assert_eq!(named_scratch_dir_with(None, |_| None), None);
        // An empty env value is "unset", not the current directory.
        assert_eq!(
            scratch_dir_with(None, |_| Some("".into())),
            std::env::temp_dir()
        );
    }

    #[test]
    fn headroom_is_the_larger_arm() {
        assert_eq!(headroom_bytes(10_000_000_000), HEADROOM_BYTES);
        assert_eq!(headroom_bytes(1_000_000_000_000), 20_000_000_000);
        assert!(disk_fits(1_000_000_000, 4_000_000_000));
        assert!(!disk_fits(2_000_000_001, 4_000_000_000));
    }
}
