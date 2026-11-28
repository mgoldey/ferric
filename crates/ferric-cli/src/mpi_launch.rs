//! Process entry and exit of the CLI, for `mpirun -np N ferric input.toml`.
//!
//! [`crate::run`] brackets [`crate::try_run`] with this module:
//! [`plan_threads`] before any thread starts, [`Launch::begin`] right after
//! MPI comes up, [`Launch::finish`] once the run returns.
//!
//! One process (a plain run, `mpirun -np 1`, a build without MPI) behaves as
//! it always has; the only addition is `MPI_Finalize` at the end when MPI was
//! initialized, so `mpirun -np 1` exits with the run's own status.
//!
//! With N > 1 ranks:
//!
//! * **Threads.** Without `RAYON_NUM_THREADS`, the global rayon pool takes
//!   `ferric_core::parallel::plan_rank_threads`: the node's physical cores
//!   split among its ranks, capped to the cores the launcher bound this rank
//!   to (rank 0 warns once when the cap bites).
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
//!   it will never join, and `MPI_Finalize` is collective too. A panic prints
//!   (the standard hook) and aborts with status 101 the same way.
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

/// Size the global rayon pool for this rank before it exists: under a
/// multi-rank MPI launch without `RAYON_NUM_THREADS`, set that variable to
/// the planned width, which the pool `init_threading` builds then reads.
/// Returns the plan's warning, for rank 0 to print once MPI says which rank
/// this is. Must run before any thread is spawned (it writes the
/// environment); a no-op for one rank and for a build without MPI.
pub(crate) fn plan_threads() -> Option<String> {
    let plan = ferric_core::parallel::rank_thread_plan();
    if let Some(t) = plan.threads {
        std::env::set_var("RAYON_NUM_THREADS", t.to_string());
    }
    plan.warning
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

/// The running launch: whether there is a multi-rank world to tear down.
pub(crate) struct Launch {
    multi_rank: bool,
}

impl Launch {
    /// Bring MPI up (a no-op without the `mpi` feature) and apply this rank's
    /// [`RankOutput`]. For N > 1 ranks also install the panic hook that
    /// aborts the job, and print `thread_warning` on rank 0.
    pub(crate) fn begin(thread_warning: Option<String>) -> Self {
        let ctx = ferric_core::parallel::ParallelContext::new();
        if ctx.size <= 1 {
            return Self { multi_rank: false };
        }
        let out = RankOutput::of(ctx.rank, ctx.size, ALL_RANKS.toggle());
        let tag = format!("[rank {}] ", ctx.rank);
        if !out.timing {
            ferric_core::timing::silence();
        }
        streams::apply(out, &tag);
        install_abort_on_panic();
        if ctx.is_root() {
            if let Some(w) = thread_warning {
                eprintln!("{w}");
            }
        }
        Self { multi_rank: true }
    }

    /// End the process with the run's outcome. Success: finalize MPI (every
    /// rank reaches this, after its last collective) and return, so the
    /// process exits 0. Error: print it, then abort the job (N > 1 ranks) or
    /// finalize and exit (one rank) with [`CliError::exit_code`].
    pub(crate) fn finish(self, result: Result<(), CliError>) {
        match result {
            Ok(()) => {
                ferric_core::parallel::finalize_mpi();
                streams::restore();
            }
            Err(e) => {
                e.eprint();
                if self.multi_rank {
                    streams::restore();
                    ferric_core::parallel::abort_mpi(e.exit_code());
                }
                ferric_core::parallel::finalize_mpi();
                std::process::exit(e.exit_code());
            }
        }
    }
}

/// Under N > 1 ranks a panic on any thread of any rank ends the job: the
/// standard hook prints the message (through the rank-prefixed stderr), the
/// buffered output is drained, and `MPI_Abort(101)` stops every rank, where
/// an unwinding rank would otherwise leave its peers in a collective.
fn install_abort_on_panic() {
    let standard = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        standard(info);
        streams::restore();
        ferric_core::parallel::abort_mpi(101);
    }));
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
        let thread = std::thread::Builder::new()
            .name(format!("ferric-rank-fd{fd}"))
            .spawn(move || forward(reader, sink, &tag))
            .ok();
        Some(Redirect { fd, saved, thread })
    }

    /// Copy `reader` to `sink` line by line, each line prefixed with `tag`.
    /// Write errors are dropped: there is nowhere left to report them.
    fn forward(reader: std::fs::File, mut sink: std::fs::File, tag: &[u8]) {
        let mut lines = std::io::BufReader::new(reader);
        let mut line = Vec::new();
        let mut out = Vec::new();
        loop {
            line.clear();
            match lines.read_until(b'\n', &mut line) {
                Ok(0) | Err(_) => return,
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
}
