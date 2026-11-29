//! OpenBLAS thread control: the process baseline, the serial-section thread
//! count (a user setting), scoped raises, and the thread stack size that makes
//! threaded LAPACK safe off the main thread.
//!
//! # The model
//!
//! * **Parallel regions** (rayon) run OpenBLAS at the process *baseline*, which
//!   [`init_threading`](crate::blas_threads::init_threading) pins to 1 unless the user set `OPENBLAS_NUM_THREADS`.
//!   rayon owns the cores there; a baseline above 1 multiplies rayon threads by
//!   BLAS threads. That oversubscription is a user configuration choice, not
//!   something ferric designs around.
//! * **Serial sections** (the per-iteration Fock diagonalization, the DIIS
//!   commutator, orthogonalizer and density GEMMs, and the other sites that
//!   wrap their work in `with_blas_threads(opt_in_blas_threads(), ..)`) run
//!   outside any rayon region, where the cores would otherwise sit idle. They
//!   use [`opt_in_blas_threads`](crate::blas_threads::opt_in_blas_threads) threads: by default the size of the global
//!   rayon pool (so `RAYON_NUM_THREADS` is the one thread count a user sets),
//!   overridable by `[parallel] blas_threads` (CLI), `ferric.set_blas_threads`
//!   (Python) or `FERRIC_BLAS_THREADS`. `1` gives results that are
//!   bit-identical across thread counts; any other value lets OpenBLAS split
//!   reductions by thread count, which moves results at the last bit.
//! * **The OpenBLAS worker pool** is sized by OpenBLAS itself when it loads
//!   (before `main`), and a restart after a park spawns all of it. A
//!   multi-rank MPI launch holds it to the rank's serial-section width
//!   ([`hold_blas_pool`](crate::blas_threads::hold_blas_pool)); everything else
//!   keeps OpenBLAS's own size.
//!
//! # Why threaded LAPACK used to crash (resolved 2026-11-08)
//!
//! OpenBLAS's threaded LU (`getrf_parallel`, reached by `.inv()`, `.det()`,
//! `.solve()`) needs more than 2 MiB of C stack from 2 BLAS threads up. Rust
//! gives every spawned thread — rayon workers, `std::thread::spawn`, and the
//! test harness's threads — a 2 MiB stack; only the main thread gets
//! `ulimit -s` (8 MiB). The earlier "LU is not reentrant / crashes even on a
//! plain 8 MB thread" diagnosis was a 2 MiB *test-harness* thread. With
//! [`THREAD_STACK_BYTES`](crate::blas_threads::THREAD_STACK_BYTES) stacks, LU / eigh / Cholesky / GEMM at any BLAS
//! thread count run correctly on any thread, including several threads at
//! once (crash matrix in `wiki/notes/blas-threads-2026-11-08/`).
//! [`init_threading`](crate::blas_threads::init_threading) applies that size to every thread spawned afterwards.
//!
//! Canonical home: this module lives in `ferric-core` (dependency-free, so any
//! crate in the workspace can reach it without a new dependency edge).
//! `ferric_integrals::blas_threads` re-exports everything from here.

use std::cell::Cell;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

// OpenBLAS runtime API. Present in the OpenBLAS we link (verified: `nm -D`
// shows openblas_set_num_threads / openblas_get_num_threads as T). The `#[link]`
// is implicit — the binary already links openblas. NOT weakly linked: a build
// against a reference-LAPACK/BLAS (lacking these symbols) fails at link time
// with an undefined-symbol error, not a runtime no-op.
extern "C" {
    fn openblas_get_num_threads() -> c_int;
    fn openblas_set_num_threads(n: c_int);
    // Present in every OpenBLAS that has the two above (same link contract).
    fn openblas_get_config() -> *const c_char;
}

/// The OpenBLAS build's maximum thread count (`MAX_THREADS=<n>` in
/// `openblas_get_config()`), read once. OpenBLAS fixes it at BUILD time
/// (`NUM_THREADS`; unset, the build machine's core count) and
/// `openblas_set_num_threads` silently clamps every request to it: the
/// 0.1.0rc11 Linux wheel's OpenBLAS was built with `MAX_THREADS=4`, so a
/// 12-thread request ran 4 threads while ferric reported 12.
///
/// `None` when the config string carries no `MAX_THREADS` (an OpenBLAS too
/// old to report it): ferric then cannot tell the cap and reports requested
/// counts as given (the behaviour before the cap was read), and says so once.
pub fn blas_max_threads() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let ptr = unsafe { openblas_get_config() };
        let config = if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        };
        let cap = parse_max_threads(&config);
        if cap.is_none() {
            eprintln!(
                "[ferric] warning: cannot read MAX_THREADS from OpenBLAS's config \
                 ({config:?}); BLAS thread counts are reported as requested, \
                 not checked against the build's limit"
            );
        }
        cap
    })
}

/// `MAX_THREADS=<n>` from an `openblas_get_config()` string.
#[doc(hidden)]
pub fn parse_max_threads(config: &str) -> Option<usize> {
    config
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("MAX_THREADS="))
        .and_then(|n| n.parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// The thread count OpenBLAS will actually run for a request of `requested`:
/// the request clamped to [`blas_max_threads`] (as given when the cap is
/// unknown). Prints a one-time warning the first time a request exceeds the
/// cap.
pub fn effective_blas_threads(requested: usize) -> usize {
    clamp_to_cap(requested.max(1), blas_max_threads())
}

static CAP_WARNED: AtomicBool = AtomicBool::new(false);

fn clamp_to_cap(requested: usize, cap: Option<usize>) -> usize {
    match cap {
        Some(cap) if requested > cap => {
            if !CAP_WARNED.swap(true, Ordering::SeqCst) {
                eprintln!(
                    "[ferric] warning: OpenBLAS was built with MAX_THREADS={cap}; \
                     requested {requested}, using {cap}"
                );
            }
            cap
        }
        _ => requested,
    }
}

/// Stack size for every thread the process spawns (rayon workers,
/// `std::thread` workers), applied by [`init_threading`].
///
/// Measured 2026-11-08 (OpenBLAS 0.3.26 pthread, `MAX_THREADS=64`): each
/// `dgetrf_parallel` frame takes about 527 KiB of stack and the routine
/// recurses (4 frames deep at n = 113), so `.inv()` / `.det()` at 2 or more
/// BLAS threads overflows a 2 MiB or 3 MiB stack and runs clean from 4 MiB up
/// at every size (to n = 2000) and thread count tried. 64 MiB leaves room for
/// deeper recursion at large n and for an OpenBLAS built with a larger
/// `NUM_THREADS` (the frame grows with its square). Stack memory is reserved,
/// not committed, until touched, so idle workers cost address space only.
pub const THREAD_STACK_BYTES: usize = 64 << 20;

/// The OpenBLAS thread count parallel regions run at, as recorded by
/// [`init_threading`] (or, if that never ran, by the first outermost
/// [`with_blas_threads`] scope). `0` = not recorded yet.
static BASELINE: AtomicI32 = AtomicI32::new(0);

/// Serial-section BLAS threads set explicitly by the program (CLI
/// `[parallel] blas_threads`, Python `ferric.set_blas_threads`). `0` = unset.
static EXPLICIT_SERIAL: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// (nesting depth of [`with_blas_threads`] scopes on this thread, the count
    /// the innermost one set) — what a nested scope restores on exit.
    static SCOPE: Cell<(usize, c_int)> = const { Cell::new((0, 0)) };
}

/// Establish ferric's threading model at program startup.
///
/// 1. **Thread stacks.** If `RUST_MIN_STACK` is unset, set it to
///    [`THREAD_STACK_BYTES`], so every `std::thread` and rayon worker spawned
///    afterwards (including pools built with `ThreadPoolBuilder` and no
///    explicit `stack_size`) can run threaded LAPACK; and build the global
///    rayon pool with at least that stack, at `RAYON_NUM_THREADS` threads or
///    rayon's default (every logical CPU the process may run on). A no-op if
///    the pool already exists: rayon's global pool is built once, and
///    whoever builds it first sets its size.
/// 2. **BLAS baseline.** Pin OpenBLAS to 1 thread for parallel regions, unless
///    the user set `OPENBLAS_NUM_THREADS` (respected as given). Serial sections
///    raise above this baseline per [`opt_in_blas_threads`].
///
/// Historically the baseline was set via `.cargo/config.toml [env]`, which only
/// applies to `cargo`-invoked processes — the release binary run directly and
/// the Python extension inherited nothing. Call once, early, from every entry
/// point (CLI `main`, Python module init), before any thread is spawned: Rust
/// reads `RUST_MIN_STACK` once, at the first spawn. Idempotent.
pub fn init_threading() {
    init_threading_with(None);
}

/// [`init_threading`] with a thread count for the global rayon pool
/// (`Some(n)`), used when `RAYON_NUM_THREADS` is unset; `None` means
/// rayon's default. An entry point that sizes the pool itself (an
/// MPI rank sharing its node with other ranks) passes its count here rather
/// than building the pool before this call, so the pool still gets
/// [`THREAD_STACK_BYTES`] stacks. `RAYON_NUM_THREADS` always wins.
pub fn init_threading_with(rayon_threads: Option<usize>) {
    if std::env::var_os("RUST_MIN_STACK").is_none() {
        std::env::set_var("RUST_MIN_STACK", THREAD_STACK_BYTES.to_string());
    }
    let stack = std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(THREAD_STACK_BYTES)
        .max(THREAD_STACK_BYTES);
    let threads = resolve_rayon_threads(
        std::env::var("RAYON_NUM_THREADS").ok().as_deref(),
        rayon_threads,
    );
    // Err = the global pool already exists (an earlier rayon call, or a host
    // that configured it); its size and its workers' stack size are then
    // whatever its builder chose, which is why this function must run first.
    // 0 = rayon's default.
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.unwrap_or(0))
        .stack_size(stack)
        .build_global();

    // Respect an explicit user override (any value, including >1 for a caller
    // who deliberately wants multi-threaded BLAS inside rayon regions).
    if let Ok(v) = std::env::var("OPENBLAS_NUM_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            let n = effective_blas_threads(n) as c_int;
            unsafe { openblas_set_num_threads(n) };
            // What OpenBLAS took (clamped to its MAX_THREADS), not the request.
            BASELINE.store(
                unsafe { openblas_get_num_threads() }.max(1),
                Ordering::SeqCst,
            );
            return;
        }
    }
    // No explicit override → 1 BLAS thread in parallel regions. Mirror it into
    // the env so child processes / late OpenBLAS initialization observe it.
    unsafe { openblas_set_num_threads(1) };
    BASELINE.store(1, Ordering::SeqCst);
    std::env::set_var("OPENBLAS_NUM_THREADS", "1");
}

/// The rule behind the global pool size, free of process state:
/// `RAYON_NUM_THREADS` (a positive integer; anything else is ignored, as
/// rayon does) > `requested` (a positive caller count) > `None`, rayon's own
/// default (the CPUs this process may run on: `available_parallelism`, which
/// follows the affinity mask and the cgroup CPU quota on Linux).
///
/// The default stays rayon's (every logical CPU). Measured 2026-11-28 on a
/// 6-core / 12-thread box against the physical core count, after the
/// OpenBLAS pool parking: 6 threads won on four of six SCF/MP2 benchmarks by
/// 2-6 %, but 12 won on the in-core exact J/K RHF (7.43 vs 7.98 s) and on a
/// PBE SCF (2.90 vs 3.03 s), beyond the 1-3 % spread.
#[doc(hidden)]
pub fn resolve_rayon_threads(env: Option<&str>, requested: Option<usize>) -> Option<usize> {
    env.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .or(requested.filter(|&n| n > 0))
}

/// Set the serial-section BLAS thread count for the rest of the process
/// (`Some(n)`, floored at 1), or return to the env/default resolution
/// (`None`). The CLI calls this from `[parallel] blas_threads`; Python exposes
/// it as `ferric.set_blas_threads`.
pub fn set_serial_blas_threads(n: Option<usize>) {
    EXPLICIT_SERIAL.store(n.map_or(0, |n| n.max(1)), Ordering::SeqCst);
}

/// The value last given to [`set_serial_blas_threads`], if any.
pub fn explicit_serial_blas_threads() -> Option<usize> {
    let n = EXPLICIT_SERIAL.load(Ordering::SeqCst);
    (n > 0).then_some(n)
}

/// BLAS thread count for serial sections — call sites *outside* any rayon
/// parallel region (see the module doc).
///
/// Precedence: [`set_serial_blas_threads`] (TOML / Python) >
/// `FERRIC_BLAS_THREADS` > the size of the global rayon pool. `0` from the env
/// means "the default". Called on a rayon worker it returns 1: a serial
/// section that runs inside a parallel region (the free-atom SCFs of the SAD
/// guess run in a one-thread pool; tests run whole SCFs inside
/// `pool.install`) is one of the pool's tasks and stays on one BLAS thread.
///
/// `FERRIC_LANCZOS_BLAS_THREADS` (Lanczos/Davidson only, kept for back-compat)
/// takes precedence over this in those solvers.
pub fn opt_in_blas_threads() -> usize {
    opt_in_blas_threads_with(|k| std::env::var(k).ok())
}

/// The serial BLAS-thread descriptor (`FERRIC_BLAS_THREADS`), routed through
/// [`ConfigVar`](crate::config::ConfigVar) for the uniform parse/audit.
///
/// A thread count is a performance knob, so a malformed value degrades to the
/// default (`0` = the rayon pool size) rather than aborting a run.
pub(crate) const BLAS_THREADS: crate::config::ConfigVar<usize> = crate::config::ConfigVar {
    env_name: "FERRIC_BLAS_THREADS",
    default: 0,
    parse: |s| Ok(s.trim().parse::<usize>().unwrap_or(0)),
    validate: crate::config::accept_any,
};

/// [`opt_in_blas_threads`] with an injected env lookup — the testable core.
///
/// Injection instead of `set_var` in tests: the env is process-global and the
/// test harness runs tests on parallel threads.
///
/// The result is the count OpenBLAS will actually run: a request above the
/// build's `MAX_THREADS` is clamped ([`effective_blas_threads`], with a
/// one-time warning), so what ferric reports (Python `blas_threads()`, the
/// CLI's `[ferric] threads:` line) is what runs.
#[doc(hidden)]
pub fn opt_in_blas_threads_with(get: impl Fn(&str) -> Option<String>) -> usize {
    if rayon::current_thread_index().is_some() {
        return 1;
    }
    let explicit = EXPLICIT_SERIAL.load(Ordering::SeqCst);
    effective_blas_threads(resolve_serial_blas_threads(
        (explicit > 0).then_some(explicit),
        get,
        rayon::current_num_threads(),
    ))
}

/// The precedence rule behind [`opt_in_blas_threads`], free of process state:
/// `explicit` > env > `auto`; a `0` falls through; the result is at least 1.
#[doc(hidden)]
pub fn resolve_serial_blas_threads(
    explicit: Option<usize>,
    get: impl Fn(&str) -> Option<String>,
    auto: usize,
) -> usize {
    explicit
        .filter(|&n| n > 0)
        .or_else(|| env_serial_blas_threads_with(get))
        .unwrap_or(auto.max(1))
}

/// `FERRIC_BLAS_THREADS` as a positive count; `None` when it is unset, `0` or
/// malformed (all of which mean "the default"). The MPI thread plan reads it
/// through this, so it parses the variable exactly as [`opt_in_blas_threads`]
/// does.
#[doc(hidden)]
pub fn env_serial_blas_threads_with(get: impl Fn(&str) -> Option<String>) -> Option<usize> {
    BLAS_THREADS
        .resolve(None, get)
        .ok()
        .map(|r| r.value)
        .filter(|&n| n > 0)
}

/// OpenBLAS worker-pool size held after every park ([`hold_blas_pool`]);
/// `0` = OpenBLAS's own size, left alone.
static POOL_HOLD: AtomicUsize = AtomicUsize::new(0);

/// Hold OpenBLAS's worker pool to `Some(n)` threads (clamped to its
/// `MAX_THREADS`) from now on, or stop holding it (`None`). The MPI launch
/// calls this with the rank's serial-section width, before any thread starts;
/// nothing else does, so a single-rank run, a non-MPI build and Python keep
/// OpenBLAS's own pool.
///
/// Why: OpenBLAS sizes its pool (`blas_num_threads`) once, when the library
/// loads, from `OPENBLAS_NUM_THREADS`, else `OMP_NUM_THREADS`, else the CPUs
/// the process may run on (12 logical on the 6-core box). Nothing later
/// shrinks it: `openblas_set_num_threads(n)` only sets how many threads a call
/// splits across (and grows the pool when `n` is larger), and
/// [`init_threading`]'s `OPENBLAS_NUM_THREADS=1` comes after the library has
/// read the variable. Every restart after a park (`blas_thread_init`, from
/// the next raised scope) spawns `pool - 1` workers; those without work spin in
/// `sched_yield` for OpenBLAS's thread timeout. A 2-thread serial section of a
/// plain-launched rank thus ran 11 threads (2 working, 9 spinning; measured
/// busy 11.7 on an idle box, 2.0 with the pool held to 2), and three ranks
/// diagonalising at once oversubscribed the node. A launch that exports
/// `OPENBLAS_NUM_THREADS=1` loads OpenBLAS with a 1-thread pool, which grows to
/// the serial width at the first raise: the same pool this holds.
///
/// No result changes: the work split follows the requested count, not the
/// pool size. The size is written into OpenBLAS's `blas_num_threads` while its
/// server is stopped (right after a park), so the restart spawns `n - 1`
/// workers. An OpenBLAS without that symbol (or without a thread server)
/// keeps its own pool: then this is a no-op.
pub fn hold_blas_pool(n: Option<usize>) {
    let n = n.map_or(0, effective_blas_threads);
    POOL_HOLD.store(n, Ordering::SeqCst);
    if n == 0 {
        return;
    }
    // Park now (when no raised scope is open), so the pool OpenBLAS started
    // at load is resized before its first use; the lock keeps a raised scope
    // from opening meanwhile, as in `raised_scope_exit`.
    let open = RAISED_SCOPES.lock().unwrap_or_else(|e| e.into_inner());
    if *open == 0 {
        park_blas_pool();
    }
}

/// The pool size [`hold_blas_pool`] holds OpenBLAS to, if any.
pub fn held_blas_pool() -> Option<usize> {
    let n = POOL_HOLD.load(Ordering::SeqCst);
    (n > 0).then_some(n)
}

/// OpenBLAS's worker-pool size right now (`blas_num_threads`: the threads a
/// restart spawns, plus the caller), when the linked OpenBLAS exports it.
pub fn blas_pool_threads() -> Option<usize> {
    let p = openblas_int(&OB_NUM_THREADS, c"blas_num_threads")?;
    // SAFETY: a plain `int` of the loaded OpenBLAS, read once.
    Some(unsafe { std::ptr::read_volatile(p) }.max(1) as usize)
}

/// The OpenBLAS thread count in effect right now (process-global).
pub fn current_blas_threads() -> usize {
    unsafe { openblas_get_num_threads() }.max(1) as usize
}

/// Run `f` with OpenBLAS at `n` threads (clamped to >= 1), then restore.
///
/// A nested scope restores the count its enclosing scope on the same thread
/// set; the outermost scope restores the process baseline (see
/// [`init_threading`]). Restoring the baseline, not "whatever the count was on
/// entry", matters when two threads open scopes at once (parallel tests, a
/// host calling ferric from several threads): OpenBLAS's count is
/// process-global, and an interleaved save/restore of entry values can leave a
/// raised count behind for every later parallel region.
///
/// `n > 1` must not be requested on a rayon worker (debug-asserted): that is a
/// parallel region, which runs at the baseline. [`opt_in_blas_threads`]
/// already returns 1 there.
///
/// When the last scope with `n > 1` open anywhere in the process closes and
/// the baseline is 1, the OpenBLAS worker threads are stopped (see
/// `park_blas_pool`), so they do not spin through the parallel region that
/// follows. Nested and concurrent scopes park once, at the last exit.
pub fn with_blas_threads<R>(n: usize, f: impl FnOnce() -> R) -> R {
    // Clamped to OpenBLAS's MAX_THREADS (warning once), so the count this scope
    // records, and a nested scope restores, is the one OpenBLAS runs.
    let n = effective_blas_threads(n) as c_int;
    debug_assert!(
        n == 1 || rayon::current_thread_index().is_none(),
        "with_blas_threads({n}) on a rayon worker: serial-section BLAS threads \
         are raised outside parallel regions only"
    );
    /// (count to restore, this thread's scope state to restore, whether this
    /// scope raised the count above 1).
    struct Restore(c_int, (usize, c_int), bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPE.with(|s| s.set(self.1));
            set_count(self.0);
            if self.2 {
                raised_scope_exit(BASELINE.load(Ordering::SeqCst).max(1));
            }
        }
    }
    let outer = SCOPE.with(|s| s.get());
    let restore_to = if outer.0 > 0 {
        outer.1
    } else {
        let now = unsafe { openblas_get_num_threads() }.max(1);
        match BASELINE.compare_exchange(0, now, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => now,
            Err(b) => b,
        }
    };
    let raised = n > 1;
    if raised {
        raised_scope_enter();
    }
    let _restore = Restore(restore_to, outer, raised);
    SCOPE.with(|s| s.set((outer.0 + 1, n)));
    set_count(n);
    f()
}

/// Set OpenBLAS's count to `n` unless it already is `n`.
///
/// Not a shortcut: OpenBLAS 0.3.26's `openblas_set_num_threads` starts the
/// thread server whenever it is not running, whatever `n` is, and every
/// worker it starts spins first. A `with_blas_threads(1, ..)` around a rayon
/// region (the XC digestion's) would otherwise restart a parked pool and
/// leave it spinning through that region (seen in gdb on B3LYP: the restart
/// came from `goto_set_num_threads` under `integrate_closed_exec`).
fn set_count(n: c_int) {
    if unsafe { openblas_get_num_threads() } != n {
        unsafe { openblas_set_num_threads(n) }
    }
}

/// Raised (`n > 1`) [`with_blas_threads`] scopes open in the whole process,
/// on any thread. The pool is parked when the count returns to 0.
static RAISED_SCOPES: Mutex<usize> = Mutex::new(0);

/// How many times the OpenBLAS pool has been parked (read by the tests).
static PARKS: AtomicUsize = AtomicUsize::new(0);

fn raised_scope_enter() {
    *RAISED_SCOPES.lock().unwrap_or_else(|e| e.into_inner()) += 1;
}

/// Close one raised scope; `baseline` is the count just restored. The last
/// raised scope of the process parks the pool when parallel regions run at
/// 1 BLAS thread (a baseline above 1 keeps the pool busy, and parking it
/// would only respawn it). The lock is held across the park, so a scope
/// opening on another thread meanwhile waits for it and its BLAS calls never
/// meet a pool that is being shut down.
fn raised_scope_exit(baseline: c_int) {
    let mut open = RAISED_SCOPES.lock().unwrap_or_else(|e| e.into_inner());
    *open = open.saturating_sub(1);
    if should_park(*open, baseline) {
        park_blas_pool();
        PARKS.fetch_add(1, Ordering::SeqCst);
    }
}

/// The parking rule, free of process state: park when no raised scope is
/// left open and parallel regions run OpenBLAS single-threaded.
#[doc(hidden)]
pub fn should_park(open_raised_scopes: usize, baseline: c_int) -> bool {
    open_raised_scopes == 0 && baseline <= 1
}

/// Stop OpenBLAS's worker threads; the next threaded call starts them again.
///
/// Why: after a threaded call, OpenBLAS 0.3.26 (pthreads server) keeps each
/// worker spinning in `sched_yield` for its `OPENBLAS_THREAD_TIMEOUT` (about
/// 75 ms here) before it sleeps. A serial section is followed at once by a
/// rayon region, so those spinners compete with rayon's workers for the
/// cores and their hyperthread siblings. Measured 2026-11-28 (C12H26 RHF
/// RI-JK def2-SVP, 6 threads): 3.2 s of system time per run. Lowering the
/// count does not stop a spinning worker: after a 6-thread DGEMM the process
/// burned 0.39 CPU s in the next 100 ms idle with nothing done and the same
/// with `openblas_set_num_threads(1)`, 0.000 after `blas_thread_shutdown_`,
/// which joins them; the next threaded DGEMM then pays about 0.5 ms to start
/// them again. No result changes: the pool's size and the work split of
/// every later call are what they would have been.
///
/// `blas_thread_shutdown_` is looked up at run time in the library that
/// provides `openblas_set_num_threads`, not linked: a single-threaded
/// OpenBLAS has no thread server and does not define it (then there is
/// nothing to park and this is a no-op). Every threaded OpenBLAS defines it
/// (its fork handler calls it). Windows: a no-op (no `dladdr`; the OpenBLAS
/// Windows server's export list is not checked here).
///
/// With a [`hold_blas_pool`] size, the stopped server's pool size is set to
/// it, so the restart spawns that many threads, not the size OpenBLAS chose
/// at load.
fn park_blas_pool() {
    if let Some(shutdown) = blas_thread_shutdown() {
        // SAFETY: OpenBLAS's own entry point, no arguments; it takes OpenBLAS's
        // server lock, and no raised scope (the only callers of threaded BLAS
        // at a baseline of 1) is open: `raised_scope_exit` holds the count.
        unsafe { shutdown() };
        resize_stopped_pool(POOL_HOLD.load(Ordering::SeqCst));
    }
}

/// Write `n` (> 0) into OpenBLAS's `blas_num_threads` if its thread server is
/// stopped (`blas_server_avail == 0`) and both symbols exist; else nothing.
///
/// Safe for OpenBLAS's own state (0.3.26 `driver/others/blas_server.c`): with
/// the server stopped, `blas_num_threads` is read only by `blas_thread_init`
/// (spawns `blas_num_threads - 1` workers), `goto_set_num_threads` (grows the
/// pool when asked for more) and the worker-search loops of `exec_blas`,
/// which run after a restart. Nothing restarts it meanwhile: the callers hold
/// `RAISED_SCOPES` with no raised scope open, and at a baseline of 1 no call
/// reaches the server.
fn resize_stopped_pool(n: usize) {
    if n == 0 {
        return;
    }
    let (Some(avail), Some(size)) = (
        openblas_int(&OB_SERVER_AVAIL, c"blas_server_avail"),
        openblas_int(&OB_NUM_THREADS, c"blas_num_threads"),
    ) else {
        return;
    };
    // SAFETY: two plain `int`s of the loaded OpenBLAS, the server stopped (see
    // above).
    unsafe {
        if std::ptr::read_volatile(avail) == 0 {
            std::ptr::write_volatile(size, n as c_int);
        }
    }
}

type ShutdownFn = unsafe extern "C" fn() -> c_int;

/// `blas_thread_shutdown_` of the linked OpenBLAS, if it has one.
fn blas_thread_shutdown() -> Option<ShutdownFn> {
    static F: OnceLock<Option<usize>> = OnceLock::new();
    let addr = (*F.get_or_init(|| openblas_symbol(c"blas_thread_shutdown_")))?;
    // SAFETY: the address of OpenBLAS's `int blas_thread_shutdown_(void)`.
    Some(unsafe { std::mem::transmute::<usize, ShutdownFn>(addr) })
}

/// Cached addresses of OpenBLAS's `blas_server_avail` and `blas_num_threads`.
static OB_SERVER_AVAIL: OnceLock<Option<usize>> = OnceLock::new();
static OB_NUM_THREADS: OnceLock<Option<usize>> = OnceLock::new();

/// The `int` global `name` of the linked OpenBLAS, looked up once into `cell`.
fn openblas_int(cell: &OnceLock<Option<usize>>, name: &CStr) -> Option<*mut c_int> {
    (*cell.get_or_init(|| openblas_symbol(name))).map(|a| a as *mut c_int)
}

/// The address of symbol `name` in the linked OpenBLAS, if it exports it.
#[cfg(unix)]
fn openblas_symbol(name: &CStr) -> Option<usize> {
    // SAFETY: plain libc symbol queries. The handle from dlopen(RTLD_NOLOAD)
    // names a library that is already mapped (it provides the function we
    // ask about) and is never closed, so the symbol stays valid.
    unsafe {
        let mut sym = libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr());
        if sym.is_null() {
            // Not in the global scope (the Python extension is loaded
            // RTLD_LOCAL, and its OpenBLAS with it): ask the library that
            // holds openblas_set_num_threads.
            let mut info: libc::Dl_info = std::mem::zeroed();
            let addr = openblas_set_num_threads as *const libc::c_void;
            if libc::dladdr(addr, &mut info) != 0 && !info.dli_fname.is_null() {
                let h = libc::dlopen(info.dli_fname, libc::RTLD_NOW | libc::RTLD_NOLOAD);
                if !h.is_null() {
                    sym = libc::dlsym(h, name.as_ptr());
                }
            }
        }
        (!sym.is_null()).then_some(sym as usize)
    }
}

#[cfg(not(unix))]
fn openblas_symbol(_name: &CStr) -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // The BLAS thread count and OPENBLAS_NUM_THREADS are process-global, and
    // the default test harness runs tests on parallel threads — serialize
    // every test that touches them.
    static GLOBAL_THREAD_STATE: Mutex<()> = Mutex::new(());

    #[test]
    fn sets_and_restores() {
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let outer = unsafe { openblas_get_num_threads() };
        let inside = with_blas_threads(1, || unsafe { openblas_get_num_threads() });
        assert_eq!(inside, 1, "guard should set BLAS threads to 1 inside");
        let after = unsafe { openblas_get_num_threads() };
        assert_eq!(after, outer, "guard should restore the prior count");
    }

    #[test]
    fn init_threading_pins_to_one_by_default() {
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // No explicit override → baseline pinned to 1.
        std::env::remove_var("OPENBLAS_NUM_THREADS");
        init_threading();
        assert_eq!(unsafe { openblas_get_num_threads() }, 1);
        assert_eq!(std::env::var("OPENBLAS_NUM_THREADS").as_deref(), Ok("1"));
        // Thread stacks: RUST_MIN_STACK is set (or kept) for every later spawn.
        assert!(std::env::var("RUST_MIN_STACK").is_ok());
    }

    #[test]
    fn init_threading_respects_explicit_override() {
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Explicit OPENBLAS_NUM_THREADS is honored, not clobbered to 1.
        std::env::set_var("OPENBLAS_NUM_THREADS", "3");
        init_threading();
        assert_eq!(unsafe { openblas_get_num_threads() }, 3);
        // An outermost scope restores that baseline.
        with_blas_threads(2, || ());
        assert_eq!(unsafe { openblas_get_num_threads() }, 3);
        // Back to the default baseline for the other tests in this binary.
        std::env::remove_var("OPENBLAS_NUM_THREADS");
        init_threading();
        assert_eq!(unsafe { openblas_get_num_threads() }, 1);
    }

    // The resolver tests use the injected-lookup / pure variants so they never
    // mutate the real (process-global) env.

    fn env(v: &'static str) -> impl Fn(&str) -> Option<String> {
        move |k: &str| (k == "FERRIC_BLAS_THREADS").then(|| v.to_string())
    }

    #[test]
    fn serial_blas_threads_default_is_the_rayon_pool_size() {
        assert_eq!(resolve_serial_blas_threads(None, |_| None, 6), 6);
        assert_eq!(resolve_serial_blas_threads(None, |_| None, 0), 1);
        // The live resolver, off any rayon worker, with nothing set, follows
        // the global pool. (EXPLICIT_SERIAL is only written by
        // `explicit_setting_wins_over_env`, which holds the lock.)
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // (clamped to the OpenBLAS build's MAX_THREADS on a bigger host).
        assert_eq!(
            opt_in_blas_threads_with(|_| None),
            effective_blas_threads(rayon::current_num_threads())
        );
    }

    #[test]
    fn parses_max_threads_from_the_openblas_config() {
        // The 0.1.0rc11 Linux wheel's string, verbatim.
        assert_eq!(
            parse_max_threads("OpenBLAS 0.3.27 NO_AFFINITY HASWELL MAX_THREADS=4"),
            Some(4)
        );
        assert_eq!(
            parse_max_threads(
                "OpenBLAS 0.3.26 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64"
            ),
            Some(64)
        );
        assert_eq!(parse_max_threads("OpenBLAS 0.3.27 HASWELL"), None);
        assert_eq!(parse_max_threads(""), None);
        assert_eq!(parse_max_threads("MAX_THREADS=0"), None);
    }

    #[test]
    fn requests_above_the_cap_are_clamped_and_unknown_caps_pass_through() {
        assert_eq!(clamp_to_cap(12, Some(4)), 4);
        assert_eq!(clamp_to_cap(4, Some(4)), 4);
        assert_eq!(clamp_to_cap(3, Some(64)), 3);
        assert_eq!(clamp_to_cap(500, None), 500);
    }

    /// The reported serial-section count IS what OpenBLAS runs. The 0.1.0rc11
    /// wheel reported 12 (`ferric.blas_threads()`) while its OpenBLAS, built
    /// with MAX_THREADS=4, ran 4. A request far above any build's cap must
    /// come back as the count `openblas_get_num_threads()` shows after the
    /// set, which is the linked OpenBLAS's real limit.
    ///
    /// Mutation check (2026-11-11): `opt_in_blas_threads_with` returning the
    /// unclamped request (the pre-fix behaviour) fails here with
    /// `reported 100000, OpenBLAS runs 64` against the system OpenBLAS
    /// (MAX_THREADS=64); so does `with_blas_threads` skipping the clamp, on
    /// the second assertion.
    #[test]
    fn reported_serial_threads_equal_what_openblas_runs() {
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let huge = 100_000;
        set_serial_blas_threads(Some(huge));
        let reported = opt_in_blas_threads_with(|_| None);
        let runs = with_blas_threads(reported, || unsafe { openblas_get_num_threads() } as usize);
        let scope_reports = with_blas_threads(huge, || SCOPE.with(|s| s.get().1) as usize);
        set_serial_blas_threads(None);
        assert_eq!(reported, runs, "reported {reported}, OpenBLAS runs {runs}");
        assert!(reported < huge, "a {huge}-thread request was not clamped");
        assert_eq!(
            scope_reports, runs,
            "with_blas_threads({huge}) recorded {scope_reports}, OpenBLAS runs {runs}"
        );
        if let Some(cap) = blas_max_threads() {
            assert_eq!(runs, cap, "OpenBLAS ran {runs}, its MAX_THREADS is {cap}");
        }
    }

    #[test]
    fn serial_blas_threads_respects_env() {
        assert_eq!(resolve_serial_blas_threads(None, env("3"), 6), 3);
        assert_eq!(resolve_serial_blas_threads(None, env("1"), 6), 1);
    }

    #[test]
    fn serial_blas_threads_zero_or_garbage_env_means_default() {
        assert_eq!(resolve_serial_blas_threads(None, env("0"), 6), 6);
        assert_eq!(resolve_serial_blas_threads(None, env("not-a-number"), 6), 6);
    }

    #[test]
    fn explicit_setting_wins_over_env() {
        assert_eq!(resolve_serial_blas_threads(Some(2), env("5"), 6), 2);
        assert_eq!(resolve_serial_blas_threads(Some(1), env("5"), 6), 1);
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set_serial_blas_threads(Some(1));
        let got = opt_in_blas_threads_with(env("5"));
        set_serial_blas_threads(None);
        assert_eq!(got, 1, "set_serial_blas_threads(Some(1)) must win over env");
        assert_eq!(opt_in_blas_threads_with(env("5")), 5);
    }

    #[test]
    fn opt_in_blas_threads_forces_one_inside_rayon_worker() {
        // Outside rayon: honors the (injected) env var.
        assert_eq!(opt_in_blas_threads_with(env("4")), 4);
        // Inside a rayon worker: 1, whatever is set — a parallel region runs
        // at the baseline (this is how the SAD free-atom SCFs, which run in a
        // one-thread pool, stay single-threaded).
        let inside = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| opt_in_blas_threads_with(env("4")));
        assert_eq!(
            inside, 1,
            "rayon-worker guard must force 1 regardless of env"
        );
    }

    #[test]
    fn nested_compose() {
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        with_blas_threads(4, || {
            let n4 = unsafe { openblas_get_num_threads() };
            assert_eq!(n4, 4);
            with_blas_threads(1, || {
                assert_eq!(unsafe { openblas_get_num_threads() }, 1);
            });
            // restored to 4 after the inner scope
            assert_eq!(unsafe { openblas_get_num_threads() }, 4);
        });
    }

    /// Two threads whose scopes interleave A-enter, B-enter, A-exit, B-exit
    /// must leave the process at the baseline. Restoring "the count on entry"
    /// (the pre-2026-11-08 rule) leaves B's entry value — A's raised 3 —
    /// behind for every later parallel region.
    #[test]
    fn interleaved_scopes_on_two_threads_leave_the_baseline() {
        use std::sync::mpsc::channel;
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let base = unsafe { openblas_get_num_threads() };
        let (a_in_tx, a_in_rx) = channel::<()>();
        let (b_in_tx, b_in_rx) = channel::<()>();
        let (a_out_tx, a_out_rx) = channel::<()>();
        let a = std::thread::spawn(move || {
            with_blas_threads(3, || {
                a_in_tx.send(()).unwrap();
                b_in_rx.recv().unwrap();
            });
            a_out_tx.send(()).unwrap();
        });
        let b = std::thread::spawn(move || {
            a_in_rx.recv().unwrap();
            with_blas_threads(2, || {
                b_in_tx.send(()).unwrap();
                a_out_rx.recv().unwrap();
            });
        });
        a.join().unwrap();
        b.join().unwrap();
        assert_eq!(
            unsafe { openblas_get_num_threads() },
            base,
            "interleaved scopes leaked a raised BLAS count"
        );
    }

    #[test]
    fn rayon_pool_size_precedence() {
        // Nothing set: rayon's default.
        assert_eq!(resolve_rayon_threads(None, None), None);
        // A caller's count (MPI per-rank sizing) beats the default.
        assert_eq!(resolve_rayon_threads(None, Some(3)), Some(3));
        assert_eq!(resolve_rayon_threads(None, Some(0)), None);
        // RAYON_NUM_THREADS beats both; non-positive or garbage is ignored.
        assert_eq!(resolve_rayon_threads(Some("12"), Some(3)), Some(12));
        assert_eq!(resolve_rayon_threads(Some(" 2 "), None), Some(2));
        assert_eq!(resolve_rayon_threads(Some("0"), None), None);
        assert_eq!(resolve_rayon_threads(Some("lots"), Some(4)), Some(4));
    }

    #[test]
    fn parking_rule() {
        assert!(should_park(0, 1));
        assert!(!should_park(1, 1), "a raised scope is still open");
        assert!(
            !should_park(0, 3),
            "parallel regions use the pool at baseline 3"
        );
    }

    /// Parks happen at the outermost raised exit only: a nested raised scope,
    /// a nested 1-thread scope and a 1-thread scope on its own do not park;
    /// two sequential raised scopes park twice. Counted, not timed.
    #[test]
    fn the_pool_is_parked_once_per_outermost_raised_scope() {
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Baseline 1 (no OPENBLAS_NUM_THREADS), the case that parks.
        std::env::remove_var("OPENBLAS_NUM_THREADS");
        init_threading();
        let parks = || PARKS.load(Ordering::SeqCst);
        let p0 = parks();
        with_blas_threads(1, || ());
        assert_eq!(parks(), p0, "a 1-thread scope parks nothing");
        with_blas_threads(4, || {
            with_blas_threads(3, || ());
            with_blas_threads(1, || ());
            assert_eq!(parks(), p0, "inner exits must not park");
        });
        assert_eq!(parks(), p0 + 1, "the outermost exit parks");
        with_blas_threads(2, || ());
        assert_eq!(parks(), p0 + 2);
        // The pool restarts on the next threaded call, and the count is back
        // at the baseline.
        let n = with_blas_threads(2, || unsafe { openblas_get_num_threads() });
        assert_eq!(n, effective_blas_threads(2) as c_int);
        assert_eq!(unsafe { openblas_get_num_threads() }, 1);
    }

    /// Scopes on two threads that overlap (A enters, B enters, A exits,
    /// B exits) park once, when B, the last open one, exits.
    #[test]
    fn overlapping_scopes_on_two_threads_park_once_at_the_last_exit() {
        use std::sync::mpsc::channel;
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::remove_var("OPENBLAS_NUM_THREADS");
        init_threading();
        let p0 = PARKS.load(Ordering::SeqCst);
        let (a_in_tx, a_in_rx) = channel::<()>();
        let (b_in_tx, b_in_rx) = channel::<()>();
        let (a_out_tx, a_out_rx) = channel::<usize>();
        let a = std::thread::spawn(move || {
            with_blas_threads(3, || {
                a_in_tx.send(()).unwrap();
                b_in_rx.recv().unwrap();
            });
            a_out_tx.send(PARKS.load(Ordering::SeqCst)).unwrap();
        });
        let b = std::thread::spawn(move || {
            a_in_rx.recv().unwrap();
            with_blas_threads(2, || {
                b_in_tx.send(()).unwrap();
                let after_a = a_out_rx.recv().unwrap();
                assert_eq!(after_a, p0, "A's exit parked while B's scope was open");
            });
        });
        a.join().unwrap();
        b.join().unwrap();
        assert_eq!(PARKS.load(Ordering::SeqCst), p0 + 1);
    }

    #[test]
    fn serial_blas_threads_from_the_env_alone() {
        assert_eq!(env_serial_blas_threads_with(env("3")), Some(3));
        assert_eq!(env_serial_blas_threads_with(env(" 2 ")), Some(2));
        assert_eq!(env_serial_blas_threads_with(env("0")), None);
        assert_eq!(env_serial_blas_threads_with(env("many")), None);
        assert_eq!(env_serial_blas_threads_with(|_| None), None);
    }

    /// A held pool restarts at the held size after every park: OpenBLAS's
    /// `blas_num_threads` reads the hold inside the next raised scope, a
    /// larger request grows it for that scope, and the park after it brings
    /// it back.
    ///
    /// The pool is first grown to 4, standing in for the load-time size of a
    /// process started without `OPENBLAS_NUM_THREADS` (the logical CPU count,
    /// 12 on the 6-core box; `cargo test` exports `OPENBLAS_NUM_THREADS=1`,
    /// which loads OpenBLAS with a 1-thread pool).
    ///
    /// Mutation check (2026-11-29): `park_blas_pool` without the
    /// `resize_stopped_pool` call fails the first assertion (pool 4).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_held_pool_restarts_at_the_held_size() {
        let _g = GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::remove_var("OPENBLAS_NUM_THREADS");
        init_threading();
        let before = blas_pool_threads().expect("system OpenBLAS exports blas_num_threads");
        with_blas_threads(4, || ());
        assert!(blas_pool_threads() >= Some(effective_blas_threads(4)));
        hold_blas_pool(Some(2));
        assert_eq!(held_blas_pool(), Some(2));
        let in_scope = with_blas_threads(2, blas_pool_threads);
        let grown = with_blas_threads(3, blas_pool_threads);
        let after = blas_pool_threads();
        // Restore what the other tests in this binary started with.
        hold_blas_pool(Some(before));
        hold_blas_pool(None);
        assert_eq!(in_scope, Some(2), "held to 2 after a 4-thread pool");
        assert_eq!(grown, Some(effective_blas_threads(3).max(2)));
        assert_eq!(
            after,
            Some(2),
            "the park after a larger scope restores the hold"
        );
        assert_eq!(held_blas_pool(), None);
        assert_eq!(blas_pool_threads(), Some(effective_blas_threads(before)));
    }

    /// The system OpenBLAS on Linux is threaded, so the shutdown entry point
    /// must resolve there (else parking would be a silent no-op).
    #[cfg(target_os = "linux")]
    #[test]
    fn blas_thread_shutdown_resolves_on_linux() {
        assert!(blas_thread_shutdown().is_some());
    }

    /// The debug assertion: raising BLAS threads on a rayon worker is a bug at
    /// the call site.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "on a rayon worker")]
    fn raising_on_a_rayon_worker_is_a_debug_assertion() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| with_blas_threads(2, || ()));
    }
}
