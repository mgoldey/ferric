//! OpenBLAS thread control: the process baseline, the serial-section thread
//! count (a user setting), scoped raises, and the thread stack size that makes
//! threaded LAPACK safe off the main thread.
//!
//! # The model
//!
//! * **Parallel regions** (rayon) run OpenBLAS at the process *baseline*, which
//!   [`init_threading`] pins to 1 unless the user set `OPENBLAS_NUM_THREADS`.
//!   rayon owns the cores there; a baseline above 1 multiplies rayon threads by
//!   BLAS threads. That oversubscription is a user configuration choice, not
//!   something ferric designs around.
//! * **Serial sections** (the per-iteration Fock diagonalization,
//!   orthogonalizer and density GEMMs, and the other sites that
//!   wrap their work in `with_blas_threads(opt_in_blas_threads(), ..)`) run
//!   outside any rayon region, where the cores would otherwise sit idle. They
//!   use [`opt_in_blas_threads`] threads: by default the smaller of the
//!   physical core count and the size of the global rayon pool (so
//!   `RAYON_NUM_THREADS` can lower it; hyper-threads add nothing to BLAS), at
//!   most OpenBLAS's `MAX_THREADS`, overridable by `[parallel] blas_threads` (CLI), `ferric.set_blas_threads`
//!   (Python) or `FERRIC_BLAS_THREADS`. The width can move the last bits; see
//!   "What is reproducible".
//! * **The OpenBLAS worker pool** is sized by OpenBLAS itself when it loads
//!   (before `main`, one thread per CPU unless `OPENBLAS_NUM_THREADS` is set)
//!   and grows when a scope asks for more. ferric stops and shrinks it once,
//!   in `init_threading`, before any BLAS call (see "Parking the pool"); after
//!   that it never stops or shrinks it. Idle workers are asleep (next section).
//!
//! # Idle workers sleep
//!
//! After a threaded call an OpenBLAS worker polls for more work, in a
//! `sched_yield` loop, for a timeout of 2^28 clock ticks (about 75 ms) before
//! it sleeps. A serial section is followed at once by a rayon region, so the
//! pollers compete with rayon's workers for the cores. At a baseline of 1
//! [`init_threading`] therefore shortens
//! that timeout to 2^[`WORKER_TIMEOUT_LOG2`]
//! ticks, long enough to stay awake between the calls of one factorization. A
//! user's `OPENBLAS_THREAD_TIMEOUT` (that exponent, 4 to 30) is left alone.
//!
//! # Parking the pool
//!
//! At a baseline of 1, `init_threading` stops the workers OpenBLAS started at
//! load (`blas_thread_shutdown_`) and sets the pool's recorded size
//! (`blas_num_threads`) to the serial-section width, if that is smaller. The
//! next threaded call starts a pool of that size; a scope that asks for more
//! grows it through `openblas_set_num_threads` as always. Stopping the pool
//! is only safe while no BLAS call can be running (the next section), so it
//! happens once per process, and only when `init_threading` is the first
//! ferric call to touch BLAS: a second call, or a call after a
//! `with_blas_threads` scope has run, leaves the pool alone, and its timeout
//! (previous section) too. Nothing but the
//! entry points' contract (the start of `main`, `import ferric`) can say that
//! no unscoped BLAS call is running.
//!
//! Growing the shrunken pool relies on `openblas_set_num_threads` starting the
//! stopped server first (OpenBLAS's lazy restart after `fork`, which its
//! `goto_set_num_threads` runs before it grows the pool). Checked with
//! OpenBLAS 0.3.26 by `tests/blas_pool_parking.rs`, which runs on every
//! OpenBLAS the tests run against; an OpenBLAS without that restart would
//! start workers on slots in use, so the test is the guard for a new one.
//!
//! # Several calculations at once
//!
//! Any mix of threads may call BLAS at any time, inside a
//! [`with_blas_threads`] scope or not.
//! OpenBLAS runs concurrent threaded calls safely: each call's jobs are queued
//! as one batch, and the pool holds at least as many workers as any call
//! splits into. ferric keeps that true with two rules.
//!
//! * **The count is changed under one lock.** `openblas_set_num_threads`
//!   compares the request with the pool size before it takes its own lock, so
//!   two threads growing the pool at once can record the smaller size and
//!   later start a second worker on a slot in use, which crashes.
//! * **The pool is not stopped while calls may be running** (only
//!   `init_threading` stops it, once, see above).
//!   `blas_thread_shutdown_` leaves its stop request in each worker's queue
//!   slot, and a worker that is still computing clears the slot when it
//!   finishes. It then sleeps, and the shutdown joins it for ever. No lock of
//!   ours prevents that, because the count is process-global: while one thread
//!   has it raised, a BLAS call of any other thread, in no scope at all, runs
//!   on the workers too.
//!
//! What concurrent calculations share is the count, so a serial section may
//! run at another thread's count, higher or lower. That changes speed, and
//! results at the last bit unless the serial-section count is 1.
//!
//! # Windows: one BLAS thread
//!
//! The rules above are about OpenBLAS's pthread server. On Windows OpenBLAS has
//! another one, and two calculations at once hung or crashed in it (access
//! violation) at every thread setting tried except one BLAS thread (CI,
//! OpenBLAS 0.3.34). It has at least one race of its own: `getrf_parallel` goes
//! on when its jobs raise a flag, while the worker still has to write to the
//! job's record on the caller's stack. No order of our calls prevents that, so
//! ferric runs OpenBLAS at one thread there
//! ([`ONE_BLAS_THREAD_ONLY`]) and
//! rayon does all the threading.
//!
//! # What is reproducible
//!
//! OpenBLAS cuts a GEMM, a Cholesky or an eigensolver among its threads, and
//! makes no promise that two cuts round alike. What follows from that:
//!
//! * **Never affected by the thread count**: whether a job is refused, its
//!   route, precision, block widths and the order of ferric's own sums.
//! * **Serial width 1** (`blas_threads = 1`, `OPENBLAS_NUM_THREADS` unset):
//!   every BLAS and LAPACK call runs on one thread, so no cut depends on the
//!   core count. On one thread the contraction engine's GEMM
//!   (`ferric_tensors::einsum`) skips its row bands. That the bands round like
//!   the whole product is a property of the OpenBLAS kernels it was tested on,
//!   not something OpenBLAS documents; the tests
//!   `every_even_band_width_is_bit_identical` and
//!   `row_banded_gemm_is_thread_count_independent` check it where they run.
//! * **Any other width, the default included**: two thread counts can differ
//!   by rounding in every serial section. The final difference has no fixed
//!   bound: an iterative solver stops within its own threshold, possibly one
//!   iteration sooner or later.
//! * **Another CPU model or OpenBLAS build**: OpenBLAS picks its kernels by
//!   CPU, so last bits can differ at any width, 1 included.
//!
//! # Why threaded LAPACK used to crash (resolved 2026-11-08)
//!
//! OpenBLAS's threaded LU (`getrf_parallel`, reached by `.inv()`, `.det()`,
//! `.solve()`) needs more than 2 MiB of C stack from 2 BLAS threads up. Rust
//! gives every spawned thread — rayon workers, `std::thread::spawn`, and the
//! test harness's threads — a 2 MiB stack; only the main thread gets
//! `ulimit -s` (8 MiB). The earlier "LU is not reentrant / crashes even on a
//! plain 8 MB thread" diagnosis was a 2 MiB *test-harness* thread. With
//! [`THREAD_STACK_BYTES`] stacks, LU / eigh / Cholesky / GEMM at any BLAS
//! thread count run correctly on any thread, including several threads at
//! once (`examples/blas_stack_matrix.rs` measures the matrix of cases).
//! [`init_threading`] applies that size to every thread spawned afterwards.
//!
//! Canonical home: this module lives in `ferric-core` (dependency-free, so any
//! crate in the workspace can reach it without a new dependency edge).
//! `ferric_integrals::blas_threads` re-exports everything from here.

use std::cell::Cell;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};

// OpenBLAS runtime API. Present in the OpenBLAS we link (verified: `nm -D`
// shows openblas_set_num_threads / openblas_get_num_threads as T). The `#[link]`
// is implicit — the binary already links openblas. NOT weakly linked: a build
// against a reference-LAPACK/BLAS (lacking these symbols) fails at link time
// with an undefined-symbol error, not a runtime no-op.
unsafe extern "C" {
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

/// Whether ferric keeps OpenBLAS at one thread whatever is asked for: on
/// Windows, where OpenBLAS's thread server is not safe with several callers
/// (see the module doc).
pub const ONE_BLAS_THREAD_ONLY: bool = cfg!(windows);

/// A BLAS thread count the user asked for, floored at 1. Says once when it is
/// not followed ([`ONE_BLAS_THREAD_ONLY`]); the default, which nobody asked
/// for, does not come through here.
fn user_request(requested: usize) -> usize {
    static WARNED: Once = Once::new();
    if ONE_BLAS_THREAD_ONLY && requested > 1 {
        WARNED.call_once(|| {
            eprintln!(
                "[ferric] warning: {requested} BLAS threads requested, using 1: \
                 OpenBLAS's threads are not safe on Windows"
            );
        });
    }
    requested.max(1)
}

/// The thread count OpenBLAS will actually run for a request of `requested`:
/// the request clamped to [`blas_max_threads`] (as given when the cap is
/// unknown), or 1 under [`ONE_BLAS_THREAD_ONLY`]. Prints a one-time warning
/// the first time a request exceeds the cap.
pub fn effective_blas_threads(requested: usize) -> usize {
    if ONE_BLAS_THREAD_ONLY {
        return 1;
    }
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

/// OpenBLAS runs a GEMM whose `m*n*k` is at or below this on one thread
/// whatever its thread count (`interface/gemm.c`), so raising the count for it
/// gains nothing. Re-exported for callers (e.g. ferric-ci) that gate a raised
/// serial-section BLAS scope on it.
pub const OPENBLAS_GEMM_SINGLE_THREAD_MNK: usize = 65536 * 4;

/// Whether a GEMM of shape `m x k` by `k x n` is large enough that OpenBLAS
/// would actually use more than one thread for it (strict `>=`, saturating
/// multiply).
pub fn should_raise_blas_for_gemm(m: usize, n: usize, k: usize) -> bool {
    m.saturating_mul(n).saturating_mul(k) >= OPENBLAS_GEMM_SINGLE_THREAD_MNK
}

/// The OpenBLAS thread count parallel regions run at, as recorded by
/// [`init_threading`] (or, if that never ran, by the first outermost
/// [`with_blas_threads`] scope). `0` = not recorded yet.
static BASELINE: AtomicI32 = AtomicI32::new(0);

/// Serial-section BLAS threads set explicitly by the program (CLI
/// `[parallel] blas_threads`, Python `ferric.set_blas_threads`). `0` = unset.
static EXPLICIT_SERIAL: AtomicUsize = AtomicUsize::new(0);

/// The OpenBLAS thread count parallel regions run at (the process baseline),
/// as recorded by `init_threading`. At least 1.
pub fn baseline_blas_threads() -> usize {
    BASELINE.load(Ordering::SeqCst).max(1) as usize
}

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
/// 3. **Idle BLAS workers.** At a baseline of 1, make them sleep soon after a
///    serial section (see the module doc). This restarts OpenBLAS's pool, once
///    per process, which is one more reason to call this before any BLAS runs.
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
        // SAFETY: runs before ferric spawns a thread (this function's contract). A
        // host that imports ferric with threads running must not read the environment
        // from them meanwhile.
        unsafe { std::env::set_var("RUST_MIN_STACK", THREAD_STACK_BYTES.to_string()) };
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

    // Whether any ferric BLAS scope or an earlier `init_threading` ran first.
    let first_use = BASELINE.load(Ordering::SeqCst) == 0;
    // Says at startup when the variable is not followed.
    let _ = env_serial_blas_threads_with(|k| std::env::var(k).ok());

    // Respect an explicit user override (any value, including >1 for a caller
    // who deliberately wants multi-threaded BLAS inside rayon regions).
    if let Ok(v) = std::env::var("OPENBLAS_NUM_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            let n = effective_blas_threads(user_request(n)) as c_int;
            set_count(n);
            // What OpenBLAS took (clamped to its MAX_THREADS), not the request.
            let baseline = unsafe { openblas_get_num_threads() }.max(1);
            BASELINE.store(baseline, Ordering::SeqCst);
            if baseline == 1 {
                shorten_worker_timeout(first_use);
            }
            park_idle_pool(baseline, first_use);
            return;
        }
    }
    // No explicit override → 1 BLAS thread in parallel regions. Mirror it into
    // the env so child processes / late OpenBLAS initialization observe it.
    set_count(1);
    BASELINE.store(1, Ordering::SeqCst);
    // SAFETY: runs before ferric spawns a thread (this function's contract). A
    // host that imports ferric with threads running must not read the environment
    // from them meanwhile.
    unsafe { std::env::set_var("OPENBLAS_NUM_THREADS", "1") };
    shorten_worker_timeout(first_use);
    park_idle_pool(1, first_use);
}

/// The rule behind the global pool size, free of process state:
/// `RAYON_NUM_THREADS` (a positive integer; anything else is ignored, as
/// rayon does) > `requested` (a positive caller count) > `None`, rayon's own
/// default (the CPUs this process may run on: `available_parallelism`, which
/// follows the affinity mask and the cgroup CPU quota on Linux).
///
/// The default stays rayon's (every logical CPU). Measured 2026-11-28 on a
/// 6-core / 12-thread box against the physical core count, with no OpenBLAS
/// worker polling in the parallel regions: 6 threads won on four of six
/// SCF/MP2 benchmarks by 2-6 %, but 12 won on the in-core exact J/K RHF (7.43
/// vs 7.98 s) and on a PBE SCF (2.90 vs 3.03 s), beyond the 1-3 % spread.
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
    EXPLICIT_SERIAL.store(n.map_or(0, user_request), Ordering::SeqCst);
}

/// The value last given to [`set_serial_blas_threads`], if any.
pub fn explicit_serial_blas_threads() -> Option<usize> {
    let n = EXPLICIT_SERIAL.load(Ordering::SeqCst);
    (n > 0).then_some(n)
}

/// Whether the user chose the serial-section width: `set_serial_blas_threads`
/// or a positive `FERRIC_BLAS_THREADS`. Not the default.
pub fn serial_blas_threads_is_explicit() -> bool {
    serial_blas_threads_is_explicit_with(|k| std::env::var(k).ok())
}

/// [`serial_blas_threads_is_explicit`] with an injected env lookup.
#[doc(hidden)]
pub fn serial_blas_threads_is_explicit_with(get: impl Fn(&str) -> Option<String>) -> bool {
    explicit_serial_blas_threads().is_some() || env_serial_blas_threads_with(get).is_some()
}

/// BLAS thread count for serial sections — call sites *outside* any rayon
/// parallel region (see the module doc).
///
/// Precedence: [`set_serial_blas_threads`] (TOML / Python) >
/// `FERRIC_BLAS_THREADS` > the smaller of the physical core count and the size
/// of the global rayon pool (explicit settings are not capped by the core
/// count; every result is clamped to OpenBLAS's `MAX_THREADS`). `0` from the
/// env means "the default". Called on a rayon worker it returns 1: a serial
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
/// default (`0` = the physical-core / rayon-pool default) rather than aborting a run.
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
    serial_width_with(get)
}

static PHYSICAL_CORES_CACHE: OnceLock<usize> = OnceLock::new();

/// The physical core count, read once.
fn cached_physical_cores() -> usize {
    *PHYSICAL_CORES_CACHE.get_or_init(crate::parallel::physical_cores)
}

/// The serial-section width of this process (the set value >
/// `FERRIC_BLAS_THREADS` > the smaller of the physical core count and the
/// global rayon pool's width, clamped to OpenBLAS's `MAX_THREADS`), without
/// [`opt_in_blas_threads`]'s rayon-worker rule. Explicit settings are not
/// capped by the core count.
fn serial_width_with(get: impl Fn(&str) -> Option<String>) -> usize {
    let explicit = EXPLICIT_SERIAL.load(Ordering::SeqCst);
    effective_blas_threads(resolve_serial_blas_threads(
        (explicit > 0).then_some(explicit),
        get,
        cached_physical_cores().min(rayon::current_num_threads()),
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
        .map(user_request)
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
/// Safe from any number of threads at once, next to BLAS calls in no scope
/// (see the module doc, "Several calculations at once").
pub fn with_blas_threads<R>(n: usize, f: impl FnOnce() -> R) -> R {
    // Clamped to OpenBLAS's MAX_THREADS (warning once), so the count this scope
    // records, and a nested scope restores, is the one OpenBLAS runs.
    let n = effective_blas_threads(n) as c_int;
    debug_assert!(
        n == 1 || rayon::current_thread_index().is_none(),
        "with_blas_threads({n}) on a rayon worker: serial-section BLAS threads \
         are raised outside parallel regions only"
    );
    /// (count to restore, this thread's scope state to restore).
    struct Restore(c_int, (usize, c_int));
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPE.with(|s| s.set(self.1));
            set_count(self.0);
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
    let _restore = Restore(restore_to, outer);
    SCOPE.with(|s| s.set((outer.0 + 1, n)));
    set_count(n);
    f()
}

/// Set OpenBLAS's count to `n` unless it already is `n`. The only place ferric
/// changes the count: the lock keeps two threads from growing OpenBLAS's pool
/// at once, which corrupts it (see the module doc). Nothing else runs under
/// the lock, so it cannot deadlock.
fn set_count(n: c_int) {
    static LOCK: Mutex<()> = Mutex::new(());
    let _held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if unsafe { openblas_get_num_threads() } != n {
        unsafe { openblas_set_num_threads(n) }
    }
}

/// log2 of the clock ticks an idle OpenBLAS worker polls before it sleeps, set
/// by [`init_threading`] at a baseline of 1.
///
/// 2^18 ticks is about 0.1 ms, against 75 ms by default. Measured 2026-12-22 on
/// a shared 6-core box, eigh and GEMMs alternating with a rayon region at 2 to
/// 12 threads: exponents 16 to 20 cannot be told apart, and at the default 28
/// the run takes up to 1.8 times as long.
pub const WORKER_TIMEOUT_LOG2: u32 = 18;

/// Apply [`WORKER_TIMEOUT_LOG2`] to the loaded OpenBLAS, once per process.
///
/// OpenBLAS reads `OPENBLAS_THREAD_TIMEOUT` when the library loads, before any
/// code of ours, and applies it when it starts its workers. So: set the
/// variable, have OpenBLAS read its environment again (`openblas_read_env`,
/// what its own load-time constructor calls), and stop the workers it started
/// at load; the next threaded call starts them with the new timeout. The
/// variable is removed again, so child processes and other OpenBLAS copies in
/// this process (NumPy's) keep their own setting.
///
/// Like [`park_idle_pool`] this stops the pool, so it too is done only when
/// `init_threading` is the first ferric call to touch BLAS (`first_use`). It is
/// safe because no BLAS call is running yet ([`init_threading`]'s contract: the
/// start of `main`, or `import ferric`).
///
/// Both entry points are looked up at run time: a single-threaded OpenBLAS has
/// no workers and lacks the second. Without them (and on Windows, which has no
/// `dladdr`) workers keep OpenBLAS's default timeout: slower, equally correct.
fn shorten_worker_timeout(first_use: bool) {
    const VAR: &str = "OPENBLAS_THREAD_TIMEOUT";
    TIMEOUT_SHORTENED.get_or_init(|| {
        if !first_use || std::env::var_os(VAR).is_some() {
            return false;
        }
        let (Some(read_env), Some(shutdown)) = (
            openblas_symbol(c"openblas_read_env"),
            openblas_symbol(c"blas_thread_shutdown_"),
        ) else {
            return false;
        };
        // SAFETY: as in `init_threading_with`, the only caller.
        unsafe { std::env::set_var(VAR, WORKER_TIMEOUT_LOG2.to_string()) };
        // SAFETY: the addresses of OpenBLAS's `void openblas_read_env(void)`
        // and `int blas_thread_shutdown_(void)`; no BLAS call is running.
        unsafe {
            std::mem::transmute::<usize, unsafe extern "C" fn()>(read_env)();
            std::mem::transmute::<usize, unsafe extern "C" fn() -> c_int>(shutdown)();
        }
        // SAFETY: as in `init_threading_with`, the only caller.
        unsafe { std::env::remove_var(VAR) };
        true
    });
}

static TIMEOUT_SHORTENED: OnceLock<bool> = OnceLock::new();

/// Whether [`init_threading`] shortened the time idle OpenBLAS workers poll:
/// not when the user set the timeout, raised the baseline, used a BLAS scope
/// before `init_threading`, or runs an OpenBLAS
/// that does not export the two functions it takes.
#[doc(hidden)]
pub fn worker_timeout_shortened() -> bool {
    TIMEOUT_SHORTENED.get().copied().unwrap_or(false)
}

/// The address of `name` in the OpenBLAS this crate calls: the object (shared
/// library, or the executable or extension OpenBLAS is linked into) that holds
/// our `openblas_set_num_threads`. `None` when that object does not export it.
///
/// Never another object's: a process can hold a second OpenBLAS, whose pool is
/// not ours to stop. `dlsym` alone does not ensure that (a handle also searches
/// the library's dependencies), so every result's owner is checked.
#[cfg(unix)]
fn openblas_symbol(name: &CStr) -> Option<usize> {
    let ours = object_of(openblas_set_num_threads as *const libc::c_void)?;
    // SAFETY: plain libc symbol queries. RTLD_NOLOAD only names a library that
    // is already mapped; the handle is never closed, so the symbol stays valid.
    let owned = |handle: *mut libc::c_void| {
        let sym = unsafe { libc::dlsym(handle, name.as_ptr()) };
        let owner = (!sym.is_null()).then(|| object_of(sym)).flatten()?;
        (owner.dli_fbase == ours.dli_fbase).then_some(sym as usize)
    };
    let handle = if ours.dli_fname.is_null() {
        std::ptr::null_mut()
    } else {
        unsafe { libc::dlopen(ours.dli_fname, libc::RTLD_NOW | libc::RTLD_NOLOAD) }
    };
    // The global scope serves an OpenBLAS linked into the executable, which
    // `dlopen` cannot name by its path.
    (!handle.is_null())
        .then(|| owned(handle))
        .flatten()
        .or_else(|| owned(libc::RTLD_DEFAULT))
}

/// The loaded object that contains `addr`.
#[cfg(unix)]
fn object_of(addr: *const libc::c_void) -> Option<libc::Dl_info> {
    // SAFETY: `dladdr` only looks `addr` up and fills the struct.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        (libc::dladdr(addr, &mut info) != 0).then_some(info)
    }
}

#[cfg(not(unix))]
fn openblas_symbol(_name: &CStr) -> Option<usize> {
    None
}

/// Stop OpenBLAS's idle workers and shrink its recorded pool to the serial
/// width, once per process, when `init_threading` runs at a baseline of 1
/// before anything else has used BLAS (see the module doc, "Parking the
/// pool"). No lock could make this safe at any other time: it needs every BLAS
/// call of every thread, scoped or not, to be outside OpenBLAS, and only the
/// entry points' contract says so. So it is not offered as a function:
/// `init_threading` is the only caller, and `BASELINE` still being unrecorded
/// is what says that no `with_blas_threads` scope and no earlier
/// `init_threading` came first.
fn park_idle_pool(baseline: c_int, first_use: bool) {
    static PARKED: Once = Once::new();
    if baseline <= 1 && first_use {
        PARKED.call_once(park_blas_pool);
    }
}

fn park_blas_pool() {
    if let Some(shutdown) = openblas_symbol(c"blas_thread_shutdown_") {
        // SAFETY: the address of OpenBLAS's `int blas_thread_shutdown_(void)`;
        // no BLAS call is running (`park_idle_pool`).
        unsafe {
            let f: unsafe extern "C" fn() -> c_int = std::mem::transmute(shutdown);
            let _ = f();
        }
        resize_stopped_pool(serial_width_with(|k| std::env::var(k).ok()));
    }
}

fn resize_stopped_pool(width: usize) {
    if width == 0 {
        return;
    }
    let Some(size) = openblas_int(&OB_NUM_THREADS, c"blas_num_threads") else {
        return;
    };
    // Only shrink, and only when the server is stopped. OpenBLAS starts the
    // workers again at this size on the next threaded call, and
    // `openblas_set_num_threads` grows the pool from it (checked by
    // tests/blas_pool_parking.rs on the OpenBLAS the tests run against).
    let avail = openblas_int(&OB_SERVER_AVAIL, c"blas_server_avail");
    let stopped = avail
        .map(|p| unsafe { std::ptr::read_volatile(p) } == 0)
        .unwrap_or(true);
    if !stopped {
        return;
    }
    let current = unsafe { std::ptr::read_volatile(size) } as usize;
    if width < current {
        unsafe { std::ptr::write_volatile(size, width as c_int) };
    }
}

static OB_SERVER_AVAIL: OnceLock<Option<usize>> = OnceLock::new();
static OB_NUM_THREADS: OnceLock<Option<usize>> = OnceLock::new();

fn openblas_int(cell: &OnceLock<Option<usize>>, name: &CStr) -> Option<*mut c_int> {
    (*cell.get_or_init(|| openblas_symbol(name))).map(|a| a as *mut c_int)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // The BLAS thread count and OPENBLAS_NUM_THREADS are process-global, and
    // the default test harness runs tests on parallel threads — serialize
    // every test that touches them.
    static GLOBAL_THREAD_STATE: Mutex<()> = Mutex::new(());

    /// Hold this while a test changes or reads process-wide thread settings.
    fn lock_thread_state() -> std::sync::MutexGuard<'static, ()> {
        GLOBAL_THREAD_STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn sets_and_restores() {
        let _g = lock_thread_state();
        let outer = unsafe { openblas_get_num_threads() };
        let inside = with_blas_threads(1, || unsafe { openblas_get_num_threads() });
        assert_eq!(inside, 1, "guard should set BLAS threads to 1 inside");
        let after = unsafe { openblas_get_num_threads() };
        assert_eq!(after, outer, "guard should restore the prior count");
    }

    #[test]
    fn init_threading_pins_to_one_by_default() {
        let _g = lock_thread_state();
        // No explicit override → baseline pinned to 1.
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("OPENBLAS_NUM_THREADS") };
        init_threading();
        assert_eq!(unsafe { openblas_get_num_threads() }, 1);
        assert_eq!(std::env::var("OPENBLAS_NUM_THREADS").as_deref(), Ok("1"));
        // Thread stacks: RUST_MIN_STACK is set (or kept) for every later spawn.
        assert!(std::env::var("RUST_MIN_STACK").is_ok());
    }

    #[test]
    fn init_threading_respects_explicit_override() {
        let _g = lock_thread_state();
        // Explicit OPENBLAS_NUM_THREADS is honored, not clobbered to 1.
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("OPENBLAS_NUM_THREADS", "3") };
        init_threading();
        let three = effective_blas_threads(3) as c_int;
        assert_eq!(unsafe { openblas_get_num_threads() }, three);
        // An outermost scope restores that baseline.
        with_blas_threads(2, || ());
        assert_eq!(unsafe { openblas_get_num_threads() }, three);
        // Back to the default baseline for the other tests in this binary.
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("OPENBLAS_NUM_THREADS") };
        init_threading();
        assert_eq!(unsafe { openblas_get_num_threads() }, 1);
    }

    // The resolver tests use the injected-lookup / pure variants so they never
    // mutate the real (process-global) env.

    fn env(v: &'static str) -> impl Fn(&str) -> Option<String> {
        move |k: &str| (k == "FERRIC_BLAS_THREADS").then(|| v.to_string())
    }

    /// The live resolver with `FERRIC_BLAS_THREADS=v`.
    fn opt_in_at(v: &'static str) -> usize {
        opt_in_blas_threads_with(env(v))
    }

    #[test]
    fn serial_blas_threads_default_is_the_core_capped_rayon_pool_size() {
        assert_eq!(resolve_serial_blas_threads(None, |_| None, 6), 6);
        assert_eq!(resolve_serial_blas_threads(None, |_| None, 0), 1);
        // The live resolver, off any rayon worker, with nothing set, follows
        // the global pool, capped to the physical cores. (EXPLICIT_SERIAL is only written by
        // `explicit_setting_wins_over_env`, which holds the lock.)
        let _g = lock_thread_state();
        // (clamped to the OpenBLAS build's MAX_THREADS on a bigger host).
        assert_eq!(
            opt_in_blas_threads_with(|_| None),
            effective_blas_threads(
                crate::parallel::physical_cores().min(rayon::current_num_threads())
            )
        );
    }

    /// OpenBLAS threads a GEMM from `m*n*k >= 65536*4` on (strict below).
    #[test]
    fn the_gemm_raise_threshold_is_the_openblas_one() {
        let t = OPENBLAS_GEMM_SINGLE_THREAD_MNK;
        assert!(!should_raise_blas_for_gemm(1, 1, t - 1));
        assert!(should_raise_blas_for_gemm(1, 1, t));
        assert!(should_raise_blas_for_gemm(t, 1, 1));
        // The product saturates instead of wrapping to a small number.
        assert!(should_raise_blas_for_gemm(usize::MAX, 2, 2));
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
        let _g = lock_thread_state();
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
        if ONE_BLAS_THREAD_ONLY {
            assert_eq!(runs, 1);
        } else if let Some(cap) = blas_max_threads() {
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
        let _g = lock_thread_state();
        set_serial_blas_threads(Some(1));
        let got = opt_in_blas_threads_with(env("5"));
        set_serial_blas_threads(None);
        assert_eq!(got, 1, "set_serial_blas_threads(Some(1)) must win over env");
        assert_eq!(opt_in_at("5"), effective_blas_threads(5));
    }

    #[test]
    fn opt_in_blas_threads_forces_one_inside_rayon_worker() {
        // `explicit_setting_wins_over_env` writes the setting read here.
        let _g = lock_thread_state();
        // Outside rayon: honors the (injected) env var.
        assert_eq!(opt_in_at("4"), effective_blas_threads(4));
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
        let _g = lock_thread_state();
        let four = effective_blas_threads(4) as c_int;
        with_blas_threads(4, || {
            let n4 = unsafe { openblas_get_num_threads() };
            assert_eq!(n4, four);
            with_blas_threads(1, || {
                assert_eq!(unsafe { openblas_get_num_threads() }, 1);
            });
            // restored to 4 after the inner scope
            assert_eq!(unsafe { openblas_get_num_threads() }, four);
        });
    }

    /// Two threads whose scopes interleave A-enter, B-enter, A-exit, B-exit
    /// must leave the process at the baseline. Restoring "the count on entry"
    /// (the pre-2026-11-08 rule) leaves B's entry value — A's raised 3 —
    /// behind for every later parallel region.
    #[test]
    fn interleaved_scopes_on_two_threads_leave_the_baseline() {
        use std::sync::mpsc::channel;
        let _g = lock_thread_state();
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
    fn the_width_is_explicit_from_the_env_as_well_as_the_setter() {
        let _g = lock_thread_state();
        assert!(!serial_blas_threads_is_explicit_with(|_| None));
        assert!(!serial_blas_threads_is_explicit_with(env("0")));
        assert!(serial_blas_threads_is_explicit_with(env("1")));
        set_serial_blas_threads(Some(1));
        let by_setter = serial_blas_threads_is_explicit_with(|_| None);
        set_serial_blas_threads(None);
        assert!(by_setter);
    }

    #[test]
    fn serial_blas_threads_from_the_env_alone() {
        assert_eq!(env_serial_blas_threads_with(env("3")), Some(3));
        assert_eq!(env_serial_blas_threads_with(env(" 2 ")), Some(2));
        assert_eq!(env_serial_blas_threads_with(env("0")), None);
        assert_eq!(env_serial_blas_threads_with(env("many")), None);
        assert_eq!(env_serial_blas_threads_with(|_| None), None);
    }

    /// The system OpenBLAS on Linux is threaded, so both entry points must
    /// resolve there (else idle workers would silently keep polling).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_timeout_entry_points_resolve_on_linux() {
        assert!(openblas_symbol(c"openblas_read_env").is_some());
        assert!(openblas_symbol(c"blas_thread_shutdown_").is_some());
    }

    /// A symbol that `dlsym` finds, but in another object than our OpenBLAS, is
    /// refused: libc's `getpid` stands in for a second OpenBLAS's entry points.
    /// Both real entry points come from the object we call.
    #[cfg(target_os = "linux")]
    #[test]
    fn symbols_of_another_object_are_refused() {
        let found = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"getpid".as_ptr()) };
        assert!(!found.is_null(), "dlsym itself finds getpid");
        assert_eq!(openblas_symbol(c"getpid"), None);
        let base = |p: *const libc::c_void| object_of(p).unwrap().dli_fbase;
        let ours = base(openblas_set_num_threads as *const libc::c_void);
        for name in [c"openblas_read_env", c"blas_thread_shutdown_"] {
            let sym = openblas_symbol(name).expect("exported by the system OpenBLAS");
            assert_eq!(base(sym as *const libc::c_void), ours, "{name:?}");
        }
    }

    /// The debug assertion: raising BLAS threads on a rayon worker is a bug at
    /// the call site.
    #[cfg(all(debug_assertions, not(windows)))]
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
