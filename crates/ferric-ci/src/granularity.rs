//! Serial path for rayon regions too small to repay a dispatch.
//!
//! A rayon region that splits queues a job for the pool and wakes its idle
//! workers; from outside the pool the caller also blocks on a latch until a
//! worker has run it. When the region's work is a few microseconds the
//! dispatch costs more than the work, and the workers woken by one tiny
//! region spin (`sched_yield`) until the next. A small active space produces
//! hundreds of thousands of such regions: CASSCF(6,6) on water/cc-pVDZ
//! spent 2.2 of 5.8 CPU-seconds in system time and ran no faster on 6
//! threads than on 1 (perf batch 2026-12-05,
//! `scripts/queue/out/perf-2026-12-05/fix-cigran/`).
//!
//! [`run`] gives each region kind ([`Region`]) a minimum estimated work
//! below which the region runs on the calling thread. It caps the split
//! length of the region's indexed iterator at its full length
//! (`with_min_len(len)`), so rayon never splits it: no job is queued and no
//! worker is woken. Above the threshold the iterator is unchanged. The
//! thresholds are measured crossovers (wall time per call, serial against
//! 6 rayon threads, on the batch's i7-6800K) recorded next to each constant;
//! they depend on the region's work only, never on the thread count.
//!
//! Bit-identity: every region gated here writes each output element from one
//! item (or one fixed chunk), and every reduction collects the per-item
//! results and adds them in index order, so the serial and parallel
//! schedules produce identical bits at every thread count
//! (`tests/granularity_bitwise.rs`).
//!
//! [`raise_blas`] is the BLAS counterpart: a raised serial-section BLAS
//! scope (`with_blas_threads`) restarts OpenBLAS's thread server on entry
//! and parks it on exit, which is pure overhead for a GEMM that OpenBLAS
//! runs on one thread whatever the count.

use rayon::iter::{IndexedParallelIterator, MinLen};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// The kinds of gated parallel region, each with its own crossover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Region {
    /// σ1/σ2 same-spin rows ([`crate::sigma`]). Every sigma region is
    /// gated on the determinant count, so one sigma call runs all serial or
    /// all parallel (see [`Region::min_parallel_work`]).
    SigmaSameSpin,
    /// σ3 gather of `C'(Jα, m)` for one β pair.
    SigmaGather,
    /// σ3 contraction for one β pair.
    SigmaAlphaBeta,
    /// Transposes and the σ1 fold-back.
    SigmaTranspose,
    /// Davidson long-vector kernels in fixed 4096-element chunks; work =
    /// vector length.
    DavidsonVector,
    /// 1-/2-RDM block batches; work = block flops `ndet_block · n⁴`.
    Rdm,
    /// NEVPT 3-RDM intermediates `X`, `R` (rows of replacements); work =
    /// determinants · n_exc · row length.
    Rdm3Fill,
    /// NEVPT 3-RDM `L` block batches; work = block flops.
    Rdm3Block,
    /// NEVPT2 einsum elements; work = output elements · summed extent.
    Einsum,
    /// Dense J/K rows over the AO block; work = `n⁴ · n_densities`.
    DenseJk,
    /// Index permutations of the dense transforms; work = elements.
    Permute,
}

impl Region {
    /// Minimum estimated work for a parallel run, from the per-call wall
    /// time of each region serially and on 6 rayon threads (medians of 2-3
    /// runs; i7-6800K, OPENBLAS_NUM_THREADS=1, 2026-12-06; CASSCF and
    /// SC-NEVPT2 on water/cc-pVDZ at CAS(6,6) and CAS(8,8), CAS-CI(10,10)
    /// and Davidson CAS(12,12) on N2/cc-pVDZ). `par/ser` is the 6-thread
    /// over the serial time per call at that work (log2 bucket). Recorded in
    /// `scripts/queue/out/perf-2026-12-05/fix-cigran/REGIONS.md`.
    const fn min_parallel_work(self) -> usize {
        match self {
            // The sigma regions and the Davidson vectors take one threshold
            // on the determinant count. Per region, at the region's own work
            // (rows · replacements · length, elements for the rest), par/ser
            // was: same-spin 2.1 at 2^12, 0.47 at 2^16; σ3 contraction 1.13
            // at 2^14, 0.83 at 2^15; gather 5.2-38 up to 2^11, 1.33 at 2^14,
            // 0.35 at 2^17; transposes 3.0 at 2^12, 0.79 at 2^15; Davidson
            // vectors 1.2-3.3 at 4900 elements (two chunks), 0.54 at 63504.
            // Gating each region on its own work left CAS(8,8) (4900
            // determinants) with its same-spin and largest σ3 regions
            // parallel and the rest serial, and that mix ran slower on one
            // thread than either pure schedule (wall 3.7-4.5 s against 2.9-3.3
            // all parallel and 1.7-1.8 all serial): the pool sleeps through
            // the serial stretches and is woken for each parallel region. So
            // the whole CI solve switches at one size: serial at 4900
            // determinants, parallel at 63504 (CAS-CI(10,10): 0.35 s wall
            // parallel, 0.64 s serial, on 6 threads).
            Region::SigmaSameSpin
            | Region::SigmaGather
            | Region::SigmaAlphaBeta
            | Region::SigmaTranspose
            | Region::DavidsonVector => 1 << 15,
            // Batches of one block at every size measured (0.99 at 2^24, no
            // win seen); larger ones keep the parallel batch.
            Region::Rdm => 1 << 25,
            // 1.06 at 2^13, 0.46 at 2^16, 0.31 at 2^21.
            Region::Rdm3Fill => 1 << 15,
            // 0.94 at 2^25, 0.48 at 2^30.
            Region::Rdm3Block => 1 << 26,
            // 1.5-31 up to 2^11, mixed at 2^12 (0.52 / 1.99), 0.68-0.73 at
            // 2^13, 0.2-0.4 from 2^15.
            Region::Einsum => 1 << 13,
            // 0.50-0.57 at 2^18 (n = 24); smaller blocks were not measured
            // and run serially.
            Region::DenseJk => 1 << 18,
            // 0.91-1.22 at 2^15, 0.45-0.92 at 2^16.
            Region::Permute => 1 << 16,
        }
    }

    const ALL: [Region; 11] = [
        Region::SigmaSameSpin,
        Region::SigmaGather,
        Region::SigmaAlphaBeta,
        Region::SigmaTranspose,
        Region::DavidsonVector,
        Region::Rdm,
        Region::Rdm3Fill,
        Region::Rdm3Block,
        Region::Einsum,
        Region::DenseJk,
        Region::Permute,
    ];

    fn name(self) -> &'static str {
        match self {
            Region::SigmaSameSpin => "sigma_same_spin",
            Region::SigmaGather => "sigma_gather",
            Region::SigmaAlphaBeta => "sigma_alpha_beta",
            Region::SigmaTranspose => "sigma_transpose",
            Region::DavidsonVector => "davidson_vector",
            Region::Rdm => "rdm",
            Region::Rdm3Fill => "rdm3_fill",
            Region::Rdm3Block => "rdm3_block",
            Region::Einsum => "einsum",
            Region::DenseJk => "dense_jk",
            Region::Permute => "permute",
        }
    }
}

/// Schedule override for tests and measurements: every gated region and
/// BLAS raise takes the forced choice instead of its threshold. Results do
/// not depend on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    /// The measured thresholds (the default).
    Auto,
    /// Every gated region serial, no gated BLAS raise.
    Serial,
    /// Every gated region parallel and every gated BLAS raise taken: the
    /// schedule before the gates existed.
    Parallel,
}

static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Per region kind (then the BLAS gate, last): runs taken serially and in
/// parallel, for [`decision_counts`].
static DECISIONS: [[AtomicU64; 2]; Region::ALL.len() + 1] =
    [const { [AtomicU64::new(0), AtomicU64::new(0)] }; Region::ALL.len() + 1];

fn count(slot: usize, serial: bool) {
    DECISIONS[slot][usize::from(!serial)].fetch_add(1, Ordering::Relaxed);
}

/// `(kind, serial runs, parallel runs)` since the process started, for
/// every gated region kind and, as `"blas_raise"`, the BLAS gate (serial =
/// not raised). Lets a test check that it exercised both sides of each
/// threshold.
#[doc(hidden)]
pub fn decision_counts() -> Vec<(&'static str, u64, u64)> {
    let names = Region::ALL.iter().map(|r| r.name()).chain(["blas_raise"]);
    names
        .zip(DECISIONS.iter())
        .map(|(n, [s, p])| (n, s.load(Ordering::Relaxed), p.load(Ordering::Relaxed)))
        .collect()
}

/// Force a [`Schedule`] process-wide (diagnostics and the bit-identity
/// test; results are identical under every schedule).
#[doc(hidden)]
pub fn set_schedule(s: Schedule) {
    OVERRIDE.store(
        match s {
            Schedule::Auto => 0,
            Schedule::Serial => 1,
            Schedule::Parallel => 2,
        },
        Ordering::Relaxed,
    );
}

fn schedule() -> Schedule {
    #[cfg(feature = "granularity-profile")]
    profile::init_from_env();
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => Schedule::Serial,
        2 => Schedule::Parallel,
        _ => Schedule::Auto,
    }
}

/// How one region runs; hand its indexed parallel iterator to
/// [`Split::apply`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Split {
    serial: bool,
}

impl Split {
    /// `it` unchanged for a parallel run; otherwise capped so rayon never
    /// splits it and the whole region folds on the calling thread.
    pub(crate) fn apply<I: IndexedParallelIterator>(self, it: I) -> MinLen<I> {
        let min = if self.serial { it.len().max(1) } else { 1 };
        it.with_min_len(min)
    }
}

/// Run one region of kind `region` with estimated work `work`: `body`
/// receives the [`Split`] to apply to the region's iterator.
pub(crate) fn run<R>(region: Region, work: usize, body: impl FnOnce(Split) -> R) -> R {
    let serial = match schedule() {
        Schedule::Auto => work < region.min_parallel_work(),
        Schedule::Serial => true,
        Schedule::Parallel => false,
    };
    count(region as usize, serial);
    #[cfg(feature = "granularity-profile")]
    {
        let t = std::time::Instant::now();
        let r = body(Split { serial });
        profile::record(region.name(), work, serial, t.elapsed());
        r
    }
    #[cfg(not(feature = "granularity-profile"))]
    body(Split { serial })
}

/// OpenBLAS runs a GEMM with `m·n·k` at or below `SMP_THRESHOLD_MIN ·
/// GEMM_MULTITHREAD_THRESHOLD = 65536 · 4` on one thread whatever its
/// thread count (`interface/gemm.c`), so raising the count for it changes
/// nothing but the thread-server restart. Strict `<` keeps the boundary
/// case on the raised path under either form of the test.
const OPENBLAS_GEMM_SINGLE_THREAD_MNK: usize = 65536 * 4;

/// `f` (one GEMM of shape `m x k` by `k x n`) inside a raised
/// serial-section BLAS scope only when OpenBLAS would thread it: the
/// results are those of the raised scope either way.
pub(crate) fn raise_blas<R>(m: usize, n: usize, k: usize, f: impl FnOnce() -> R) -> R {
    use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
    let mnk = m.saturating_mul(n).saturating_mul(k);
    let raise = match schedule() {
        Schedule::Auto => mnk >= OPENBLAS_GEMM_SINGLE_THREAD_MNK,
        Schedule::Serial => false,
        Schedule::Parallel => true,
    };
    count(Region::ALL.len(), !raise);
    if raise {
        with_blas_threads(opt_in_blas_threads(), f)
    } else {
        f()
    }
}

/// Per-region timing for the crossover measurement (`--features
/// granularity-profile`): `FERRIC_CI_SCHEDULE=serial|parallel|auto` sets
/// the schedule, and `FERRIC_CI_PROFILE=<path>` appends one TSV line per
/// (region, ⌊log2 work⌋, schedule) at process exit: thread count, calls,
/// total work, total nanoseconds.
#[cfg(feature = "granularity-profile")]
mod profile {
    use std::collections::HashMap;
    use std::sync::{Mutex, Once};

    type Key = (&'static str, u32, bool);
    static TABLE: Mutex<Option<HashMap<Key, (u64, u128, u128)>>> = Mutex::new(None);
    static INIT: Once = Once::new();

    extern "C" {
        fn atexit(cb: extern "C" fn()) -> i32;
    }

    pub(super) fn init_from_env() {
        INIT.call_once(|| {
            if let Ok(s) = std::env::var("FERRIC_CI_SCHEDULE") {
                super::set_schedule(match s.as_str() {
                    "serial" => super::Schedule::Serial,
                    "parallel" => super::Schedule::Parallel,
                    "auto" => super::Schedule::Auto,
                    other => panic!("FERRIC_CI_SCHEDULE={other}: serial|parallel|auto"),
                });
            }
            if std::env::var_os("FERRIC_CI_PROFILE").is_some() {
                // SAFETY: registers a plain extern "C" fn with libc.
                unsafe {
                    atexit(dump);
                }
            }
        });
    }

    pub(super) fn record(name: &'static str, work: usize, serial: bool, dt: std::time::Duration) {
        let bucket = usize::BITS - work.max(1).leading_zeros() - 1;
        let mut g = TABLE.lock().expect("profile table");
        let e = g
            .get_or_insert_with(HashMap::new)
            .entry((name, bucket, serial))
            .or_insert((0, 0, 0));
        e.0 += 1;
        e.1 += work as u128;
        e.2 += dt.as_nanos();
    }

    extern "C" fn dump() {
        use std::io::Write;
        let Some(path) = std::env::var_os("FERRIC_CI_PROFILE") else {
            return;
        };
        let Ok(mut g) = TABLE.lock() else { return };
        let Some(t) = g.take() else { return };
        let mut rows: Vec<_> = t.into_iter().collect();
        rows.sort();
        let threads = rayon::current_num_threads();
        let tag = std::env::var("FERRIC_CI_PROFILE_TAG").unwrap_or_default();
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            for ((name, bucket, serial), (calls, work, ns)) in rows {
                let _ = writeln!(
                    f,
                    "{tag}\t{name}\t{bucket}\t{}\t{threads}\t{calls}\t{work}\t{ns}",
                    if serial { "serial" } else { "parallel" }
                );
            }
        }
    }
}
