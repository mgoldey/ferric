//! Serialising tests that touch the process-global memory pool.
//!
//! `ferric_core::memory::pool` keeps one process-wide pool. Two tests in one
//! binary that install, charge or clear it concurrently see each other's
//! state (a killed mutation can look like a survivor, a sibling can be
//! refused a charge it never asked for). Hold a [`CleanSlot`] for the whole
//! test: it takes a binary-wide lock and clears the global pool on entry
//! **and** on exit. Both halves are needed.
//!
//! The lock stops only the tests that take it. Any other test of the binary
//! that runs a calculation meanwhile is charged to the installed pool, so a
//! library unit test that installs one runs in a process of its own
//! ([`rerun_in_own_process`]); a file of `tests/` already is one.

use std::sync::{Mutex, MutexGuard, OnceLock};

use ferric_core::memory::pool::clear_global;

/// The binary-wide lock behind [`CleanSlot`]. A poisoned lock (an earlier
/// test panicked while holding it) is recovered, so one failure does not
/// cascade into every sibling.
///
/// The `static` lives in this crate, so it is one lock per test binary, the
/// same scope the per-file copies had.
pub fn pool_lock() -> MutexGuard<'static, ()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    match L.get_or_init(|| Mutex::new(())).lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

/// Holds [`pool_lock`] and clears the global pool on acquire and on drop.
///
/// It touches only the pool: it does not read, set or restore any environment
/// variable. A test that sets one (`FERRIC_*`) must restore it itself.
#[must_use = "the lock is released when the slot is dropped"]
pub struct CleanSlot(#[allow(dead_code)] MutexGuard<'static, ()>);

impl CleanSlot {
    pub fn acquire() -> Self {
        let g = pool_lock();
        clear_global();
        Self(g)
    }
}

impl Drop for CleanSlot {
    fn drop(&mut self) {
        clear_global();
    }
}

/// Set in the process [`rerun_in_own_process`] starts.
const OWN_PROCESS: &str = "FERRIC_TEST_OWN_PROCESS";

/// Runs the test it is called from alone, in a new process of the same test
/// binary, and returns true once that passed; false when the caller is already
/// alone and goes on in place: in that new process, and with one test thread
/// (`--test-threads=1`), where libtest runs the tests one by one on the main
/// thread.
///
/// ```ignore
/// if ferric_testkit::pool::rerun_in_own_process() {
///     return;
/// }
/// let _slot = ferric_testkit::pool::CleanSlot::acquire();
/// ```
///
/// Call it first, on the test's own thread (libtest names that thread after
/// the test), and take a [`CleanSlot`] after it, so that a run in place leaves
/// no pool to the next test. Panics with the child's output when the child
/// fails or runs no test.
#[must_use = "return when this is true: the test already ran"]
pub fn rerun_in_own_process() -> bool {
    if std::env::var_os(OWN_PROCESS).is_some() {
        return false;
    }
    let thread = std::thread::current();
    let name = match thread.name() {
        Some(n) if n != "main" => n.to_string(),
        _ => return false,
    };
    let exe = std::env::current_exe().expect("the test binary");
    let out = std::process::Command::new(exe)
        .args([name.as_str(), "--exact", "--include-ignored", "--nocapture"])
        .args(["--test-threads", "2"])
        .env(OWN_PROCESS, "1")
        .output()
        .expect("start the test binary");
    let (text, err) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "{name} in its own process:\n{text}\n{err}"
    );
    true
}
