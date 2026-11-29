//! Process entry and exit of the CLI, for `mpirun -np N ferric input.toml`.
//!
//! [`crate::run`] (the `ferric` binaries) and `ferric-python`'s `_cli_main`
//! (the `ferric` console script) both go through [`run_launched`]:
//! [`Launch::begin`] right after MPI comes up, [`crate::try_run`] inside
//! `catch_unwind`, then the exit handling below. `run` also calls
//! [`plan_threads`] before any thread starts; the console script cannot (its
//! rayon pool exists from `import ferric` on), so its ranks keep the pool
//! they have.
//!
//! One process (a plain run, `mpirun -np 1`, a build without MPI) behaves as
//! it always has; the only addition is `MPI_Finalize` at the end when MPI was
//! initialized, so `mpirun -np 1` exits with the run's own status.
//!
//! With N > 1 ranks:
//!
//! * **Memory budget.** An unset budget is agreed once, at start-up
//!   (`ferric_core::memory::agree_unset_budget`): every rank takes the
//!   smallest rank's share of its free memory, and the smallest budget
//!   variable any rank set. An explicit `[memory] budget_gb` is per rank as
//!   given (every rank reads the same input).
//! * **Threads.** Without `RAYON_NUM_THREADS`, the global rayon pool takes
//!   `ferric_core::parallel::plan_rank_threads`: the node's physical cores
//!   split among its ranks, capped to the cores the launcher bound this rank
//!   to (rank 0 warns once when the cap bites). The serial-section BLAS
//!   width is the same figure (or `FERRIC_BLAS_THREADS`, warned about on
//!   rank 0 when the node's ranks then exceed its physical cores), and
//!   OpenBLAS's worker pool is held to it.
//! * **stdout.** Rank 0 only: every other rank's stdout goes to `/dev/null`,
//!   so the result block appears once. [`ALL_RANKS`] (`FERRIC_MPI_ALL_RANKS=1`)
//!   keeps every rank's stdout, each line of rank r > 0 prefixed `[rank r] `.
//! * **stderr.** Every rank, each line prefixed `[rank r] ` (rank 0 too), so a
//!   warning or an error says where it came from.
//! * **`FERRIC_TIMING` tables.** Rank 0 only, unless [`ALL_RANKS`].
//! * **Artifacts** (the JSON run log, MD trajectories, saved references):
//!   rank 0 only, always (`ferric_core::parallel::writes_artifacts`).
//! * **Exit.** A completed run finalizes MPI on every rank, so `mpirun` exits
//!   0. An error prints and calls `MPI_Abort` with the run's status: the
//!   failing rank may be the only one, with its peers blocked in a collective
//!   it will never join, and `MPI_Finalize` is collective too.
//! * **Panics.** No panic hook is installed: a hook runs before unwinding and
//!   cannot tell a panic the program catches (the GPU driver probe in
//!   `ferric_core::gpu::device`) from one that ends the run. A panic that
//!   reaches the top of the run (on the main thread, or on a rayon worker or
//!   scoped thread, which re-raise it on the thread that waited for them) is
//!   caught by [`run_launched`], already printed by the standard hook, and
//!   becomes `MPI_Abort(101)` from the main thread. The one thread nobody
//!   joins, the stderr-tagging forwarder, catches its own panic and puts its
//!   stream back untagged (`streams`).
//!
//! No rank's result depends on another's stdout: every rank computes the same
//! answer (the reductions are all-reduces), and the root-only branches in the
//! libraries print or write files on rank 0, which keeps its stdout.

use crate::error::CliError;

/// `FERRIC_MPI_ALL_RANKS`: every rank of a multi-rank MPI run prints its own
/// stdout and `FERRIC_TIMING` tables (lines of rank r > 0 prefixed
/// `[rank r] `), for debugging. Artifacts stay rank 0's. Off by default.
pub(crate) static ALL_RANKS: ferric_core::config::ConfigVar<bool> =
    ferric_core::config::ConfigVar {
        env_name: "FERRIC_MPI_ALL_RANKS",
        default: false,
        parse: ferric_core::config::parse_toggle,
        validate: ferric_core::config::accept_any,
    };

/// The warnings of the plan [`plan_threads`] applied, for rank 0 to print.
static THREAD_WARNINGS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// Size this rank's threads before any exists, from one plan
/// (`ferric_core::parallel::rank_thread_plan`): under a multi-rank MPI launch
/// without `RAYON_NUM_THREADS`, set that variable to the planned width, which
/// the pool `init_threading` builds then reads; and hold OpenBLAS's worker
/// pool to the rank's serial-section width (that same width, or
/// `FERRIC_BLAS_THREADS`), which the serial sections then run at
/// (`ferric_core::blas_threads::hold_blas_pool`: without it every serial
/// section of a plain-launched rank restarts OpenBLAS's load-time pool, one
/// thread per logical CPU of the node, and the idle ones spin). The plan's
/// warnings are kept for rank 0 to print once MPI says which rank this is.
/// Must run before any thread is spawned (it writes the environment); a
/// no-op for one rank and for a build without MPI.
pub(crate) fn plan_threads() {
    let plan = ferric_core::parallel::rank_thread_plan();
    if let Some(t) = plan.threads {
        std::env::set_var("RAYON_NUM_THREADS", t.to_string());
    }
    if let Some(n) = plan.serial_blas_threads {
        ferric_core::blas_threads::hold_blas_pool(Some(n));
    }
    let _ = THREAD_WARNINGS.set(plan.warnings);
}

/// One CLI invocation as the process's whole job, under MPI or not: MPI up
/// and, with N > 1 ranks, this rank's output policy applied (rank 0 alone on
/// stdout, every rank's stderr tagged `[rank r] `); [`crate::try_run`] with
/// panics caught; then
///
/// * success: `MPI_Finalize` (when MPI is up), `Ok(())`;
/// * an error: with N > 1 ranks, print it and `MPI_Abort` with its status
///   (never returns); with one, finalize and return it, for the caller to
///   print and exit with (`run` exits, `_cli_main` raises `SystemExit`);
/// * a panic that reached the top: with N > 1 ranks, `MPI_Abort(101)` (the
///   standard hook has printed it); with one, finalize and resume the panic,
///   which then ends the process as before.
///
/// The caller does the process initialisation [`crate::try_run`] asks for.
pub fn run_launched(args: Vec<String>) -> Result<(), CliError> {
    let launch = Launch::begin();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        debug_panic_trigger();
        crate::try_run(args)
    }));
    launch.finish(outcome)
}

/// Test hook, debug builds only: `FERRIC_DEBUG_PANIC=top` panics on every
/// rank but 0 before the run starts (rank 0 goes on into its collectives and
/// must be ended by the abort); `FERRIC_DEBUG_PANIC=caught` panics inside a
/// `catch_unwind` on every rank and the run carries on. Exercised by
/// `scripts/mpi-cli-check.sh`. Compiled out of release builds.
fn debug_panic_trigger() {
    #[cfg(debug_assertions)]
    match std::env::var("FERRIC_DEBUG_PANIC").as_deref() {
        Ok("top") if !ferric_core::parallel::writes_artifacts() => {
            panic!("FERRIC_DEBUG_PANIC=top: test panic at the top of the run")
        }
        Ok("caught") => {
            let caught = std::panic::catch_unwind(|| {
                panic!("FERRIC_DEBUG_PANIC=caught: test panic inside a caught region")
            });
            assert!(caught.is_err());
            eprintln!("[ferric] FERRIC_DEBUG_PANIC=caught: the panic was caught; continuing");
        }
        _ => {}
    }
}

/// The output stream policy of one rank, a pure function of where it sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RankOutput {
    /// This rank's stdout is kept (else it goes to `/dev/null`).
    pub(crate) stdout: bool,
    /// Prefix every stdout line with `[rank r] `.
    pub(crate) prefix_stdout: bool,
    /// Prefix every stderr line with `[rank r] `.
    pub(crate) prefix_stderr: bool,
    /// Keep `FERRIC_TIMING` on (when it is set).
    pub(crate) timing: bool,
}

impl RankOutput {
    /// Rank `rank` of `size`, with `all_ranks` = [`ALL_RANKS`]. One rank is
    /// left exactly as it is; see the module doc for N > 1.
    pub(crate) fn of(rank: usize, size: usize, all_ranks: bool) -> Self {
        if size <= 1 {
            return Self {
                stdout: true,
                prefix_stdout: false,
                prefix_stderr: false,
                timing: true,
            };
        }
        let root = rank == 0;
        Self {
            stdout: root || all_ranks,
            prefix_stdout: !root && all_ranks,
            prefix_stderr: true,
            timing: root || all_ranks,
        }
    }
}

/// The running launch: whether there is a multi-rank world to tear down, and
/// how this process finalizes MPI ([`ferric_core::parallel::finalize_mpi`];
/// a unit test passes a recorder instead, since finalizing ends MPI for every
/// other test in the binary).
struct Launch {
    multi_rank: bool,
    finalize: fn(),
}

impl Launch {
    /// Bring MPI up (a no-op without the `mpi` feature) and, for N > 1
    /// ranks, apply this rank's [`RankOutput`] and print the thread plan's
    /// warning on rank 0.
    fn begin() -> Self {
        let ctx = ferric_core::parallel::ParallelContext::new();
        let finalize = ferric_core::parallel::finalize_mpi;
        if ctx.size <= 1 {
            return Self {
                multi_rank: false,
                finalize,
            };
        }
        let out = RankOutput::of(ctx.rank, ctx.size, ALL_RANKS.toggle());
        let tag = format!("[rank {}] ", ctx.rank);
        if !out.timing {
            ferric_core::timing::silence();
        }
        streams::apply(out, &tag);
        // One unset budget for every rank, agreed here, at a serial point
        // every rank reaches: the smallest rank's share of its free memory
        // (and of a budget variable set per rank), so a budget-driven choice
        // (a tensor's precision or tier, a block size) is one choice.
        ferric_core::memory::agree_unset_budget(&ctx);
        if ctx.is_root() {
            for w in THREAD_WARNINGS.get().into_iter().flatten() {
                eprintln!("{w}");
            }
        }
        Self {
            multi_rank: true,
            finalize,
        }
    }

    /// The run's outcome, as [`run_launched`] describes.
    fn finish(self, outcome: std::thread::Result<Result<(), CliError>>) -> Result<(), CliError> {
        match outcome {
            Ok(Ok(())) => {
                (self.finalize)();
                streams::restore();
                Ok(())
            }
            Ok(Err(e)) if self.multi_rank => {
                e.eprint();
                streams::restore();
                ferric_core::parallel::abort_mpi(e.exit_code())
            }
            Ok(Err(e)) => {
                (self.finalize)();
                Err(e)
            }
            Err(_) if self.multi_rank => {
                streams::restore();
                ferric_core::parallel::abort_mpi(101)
            }
            Err(payload) => {
                (self.finalize)();
                std::panic::resume_unwind(payload)
            }
        }
    }
}

/// The file-descriptor plumbing behind [`RankOutput`]: `/dev/null` for a
/// silenced stdout, and a pipe plus a forwarding thread for a prefixed
/// stream. Unix only; elsewhere (no MPI support) a no-op.
#[cfg(unix)]
mod streams {
    use super::RankOutput;
    use std::io::{BufRead, Write};
    use std::os::unix::io::FromRawFd;
    use std::sync::Mutex;

    /// One redirected descriptor: the original it replaced and, for a
    /// prefixed stream, the thread draining the pipe into that original.
    struct Redirect {
        fd: i32,
        saved: i32,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    static REDIRECTS: Mutex<Vec<Redirect>> = Mutex::new(Vec::new());

    /// Apply `out`: silence or prefix stdout, prefix stderr.
    pub(super) fn apply(out: RankOutput, tag: &str) {
        let _ = std::io::stdout().flush();
        let mut held = REDIRECTS.lock().unwrap_or_else(|e| e.into_inner());
        if !out.stdout {
            held.extend(to_dev_null(1));
        } else if out.prefix_stdout {
            held.extend(prefixed(1, tag));
        }
        if out.prefix_stderr {
            held.extend(prefixed(2, tag));
        }
    }

    /// Put every redirected descriptor back and wait for its forwarder to
    /// write what is still in the pipe. Idempotent. From the panic hook the
    /// lock may be held by the thread that panicked; then it does nothing.
    pub(super) fn restore() {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        let Ok(mut held) = REDIRECTS.try_lock() else {
            return;
        };
        let me = std::thread::current().id();
        for r in held.drain(..).rev() {
            // SAFETY: `saved` is a descriptor this module dup'ed and owns;
            // dup2 onto `fd` closes the pipe's write end there, which is
            // its only one, so the forwarder sees end of file.
            unsafe {
                libc::dup2(r.saved, r.fd);
                libc::close(r.saved);
            }
            if let Some(t) = r.thread {
                if t.thread().id() != me {
                    let _ = t.join();
                }
            }
        }
    }

    /// Point `fd` at `/dev/null`, keeping the original for [`restore`].
    fn to_dev_null(fd: i32) -> Option<Redirect> {
        // SAFETY: plain descriptor calls on a path literal and owned fds.
        unsafe {
            let saved = libc::dup(fd);
            let null = libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY);
            if saved < 0 || null < 0 {
                return None;
            }
            libc::dup2(null, fd);
            libc::close(null);
            Some(Redirect {
                fd,
                saved,
                thread: None,
            })
        }
    }

    /// Point `fd` at a pipe whose lines a thread writes to the original
    /// descriptor, each prefixed with `tag`, one `write` per line (whole
    /// lines from different ranks do not interleave mid-line).
    fn prefixed(fd: i32, tag: &str) -> Option<Redirect> {
        let mut ends = [0i32; 2];
        // SAFETY: plain descriptor calls; every fd created here is either
        // handed to a `File` that owns it or kept in the `Redirect`.
        let (saved, sink, reader) = unsafe {
            let saved = libc::dup(fd);
            if saved < 0 {
                return None;
            }
            let sink = libc::dup(saved);
            if sink < 0 || libc::pipe(ends.as_mut_ptr()) != 0 {
                libc::close(saved);
                return None;
            }
            libc::dup2(ends[1], fd);
            libc::close(ends[1]);
            (
                saved,
                std::fs::File::from_raw_fd(sink),
                std::fs::File::from_raw_fd(ends[0]),
            )
        };
        let tag = tag.as_bytes().to_vec();
        let spawned = std::thread::Builder::new()
            .name(format!("ferric-rank-fd{fd}"))
            .spawn(move || forward_or_untag(fd, reader, sink, &tag));
        match spawned {
            Ok(thread) => Some(Redirect {
                fd,
                saved,
                thread: Some(thread),
            }),
            Err(_) => {
                // No reader for the pipe: put the stream back untagged now.
                // SAFETY: `saved` is the dup taken above, owned here.
                unsafe {
                    libc::dup2(saved, fd);
                    libc::close(saved);
                }
                None
            }
        }
    }

    /// The forwarder thread's body. Nobody joins it until [`restore`], so a
    /// failure here would leave `fd` writing into a pipe without a reader
    /// (every later `eprintln!` would then fail). A read error or a panic in
    /// [`forward`] therefore points `fd` back at the original stream, untagged,
    /// and says so there once. The panic's own message went into the pipe
    /// and is lost; the line below replaces it.
    fn forward_or_untag(fd: i32, reader: std::fs::File, mut sink: std::fs::File, tag: &[u8]) {
        use std::os::unix::io::AsRawFd;
        let sink_fd = sink.as_raw_fd();
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            forward(reader, &mut sink, tag)
        }));
        if matches!(ended, Ok(true)) {
            return;
        }
        // SAFETY: `sink_fd` is the original stream, kept open by `sink`.
        unsafe {
            libc::dup2(sink_fd, fd);
        }
        let mut note = tag.to_vec();
        note.extend_from_slice(b"[ferric] warning: rank tagging of this stream stopped\n");
        let _ = sink.write_all(&note);
    }

    /// Copy `reader` to `sink` line by line, each line prefixed with `tag`.
    /// `true` at end of file, `false` on a read error. Write errors are
    /// dropped: there is nowhere left to report them.
    fn forward(reader: std::fs::File, sink: &mut std::fs::File, tag: &[u8]) -> bool {
        let mut lines = std::io::BufReader::new(reader);
        let mut line = Vec::new();
        let mut out = Vec::new();
        loop {
            line.clear();
            match lines.read_until(b'\n', &mut line) {
                Ok(0) => return true,
                Err(_) => return false,
                Ok(_) => {}
            }
            if !line.ends_with(b"\n") {
                line.push(b'\n');
            }
            out.clear();
            out.extend_from_slice(tag);
            out.extend_from_slice(&line);
            let _ = sink.write_all(&out);
        }
    }
}

#[cfg(not(unix))]
mod streams {
    use super::RankOutput;
    pub(super) fn apply(_out: RankOutput, _tag: &str) {}
    pub(super) fn restore() {}
}

#[cfg(test)]
mod tests {
    use super::RankOutput;

    /// One process keeps everything as it is, whatever the debug toggle.
    #[test]
    fn one_rank_keeps_its_streams() {
        for all in [false, true] {
            let out = RankOutput::of(0, 1, all);
            assert_eq!(
                out,
                RankOutput {
                    stdout: true,
                    prefix_stdout: false,
                    prefix_stderr: false,
                    timing: true,
                }
            );
        }
    }

    /// N > 1: rank 0 alone prints stdout and timing; every rank's stderr is
    /// tagged; the debug toggle gives the other ranks a tagged stdout.
    #[test]
    fn only_rank_zero_prints_by_default() {
        let root = RankOutput::of(0, 3, false);
        assert!(root.stdout && root.timing && !root.prefix_stdout && root.prefix_stderr);
        for rank in [1, 2] {
            let quiet = RankOutput::of(rank, 3, false);
            assert!(
                !quiet.stdout && !quiet.timing && quiet.prefix_stderr,
                "{quiet:?}"
            );
            let loud = RankOutput::of(rank, 3, true);
            assert!(loud.stdout && loud.prefix_stdout && loud.timing, "{loud:?}");
        }
        assert_eq!(RankOutput::of(0, 3, true), root);
    }

    thread_local! {
        /// Finalizations [`record_finalize`] saw on this test's thread.
        static FINALIZED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Stands in for `finalize_mpi`: the real one would end MPI for every
    /// other test in this binary under `--features mpi`, or panic when
    /// another test's thread initialized it.
    fn record_finalize() {
        FINALIZED.with(|f| f.set(f.get() + 1));
    }

    /// One process: an error comes back for the caller to print and exit
    /// with, and a panic that reached the top resumes (its payload intact),
    /// so a plain run ends exactly as it did before the launch wrapper. Each
    /// of the three outcomes finalizes MPI once.
    #[test]
    fn one_rank_returns_errors_and_resumes_panics() {
        use super::{CliError, Launch};
        let one = || Launch {
            multi_rank: false,
            finalize: record_finalize,
        };
        let finalized = || FINALIZED.with(std::cell::Cell::get);
        assert!(one().finish(Ok(Ok(()))).is_ok());
        assert_eq!(finalized(), 1);
        let e = one()
            .finish(Ok(Err(CliError::Msg("bad".into()))))
            .unwrap_err();
        assert_eq!(e.exit_code(), 1);
        assert_eq!(finalized(), 2);
        let payload: Box<dyn std::any::Any + Send> = Box::new("boom");
        let resumed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = one().finish(Err(payload));
        }))
        .unwrap_err();
        assert_eq!(resumed.downcast_ref::<&str>(), Some(&"boom"));
        assert_eq!(finalized(), 3);
    }

    /// The shared entry, without MPI: `--version` succeeds and no arguments
    /// is the usage error (status 2), returned rather than exited on.
    ///
    /// Not built with `--features mpi`: there `run_launched` initializes MPI
    /// and finalizes it on the way out, so its second call (and any later
    /// test in this binary that makes a `ParallelContext`) would panic.
    #[cfg(not(feature = "mpi"))]
    #[test]
    fn run_launched_without_mpi_is_try_run() {
        let ok = super::run_launched(vec!["ferric".into(), "--version".into()]);
        assert!(ok.is_ok());
        let usage = super::run_launched(vec!["ferric".into()]).unwrap_err();
        assert_eq!(usage.exit_code(), 2);
    }
}
