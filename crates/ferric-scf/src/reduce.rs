//! Bounded, thread-count-independent deterministic accumulation of parallel
//! matrix partials.
//!
//! ## The problem this solves
//!
//! The Fock builders (DF-K, direct-K, direct-JK, LinK) compute the K (and J)
//! matrix as a sum of many `nbf×nbf` partials produced in parallel. Two failure
//! modes must be avoided *simultaneously*:
//!
//! 1. **Non-determinism.** A rayon `reduce`/`try_reduce` combines partials in a
//!    binary tree whose shape depends on the worker count. Floating-point `+` is
//!    non-associative, so the summed matrix — and hence the SCF energy and every
//!    downstream MP2/RPA number — drifts by ~µHa with `RAYON_NUM_THREADS`.
//!    Commit `a8ec76f` fixed DF-K by collecting every per-chunk partial into a
//!    chunk-ordered `Vec` and summing sequentially. That pins the order but…
//! 2. **Unbounded memory.** …holding *all* partials at once is the DF-K scaling
//!    hazard: (naux/chunk)·nbf²·8 ≈ 97 GB at 50-atom/aug-cc-pVTZ. The direct
//!    fold/reduce trees have the same shape (one nbf² partial per work-chunk).
//!
//! ## The fix: two-level deterministic grouped sum
//!
//! Partition the `n_groups` work groups (chunks) into fixed-size **bands** whose
//! width is chosen from a byte budget. Process the groups of one band in parallel
//! — `into_par_iter().map().collect()` preserves index order, so the collected
//! `Vec` is band-local group order regardless of thread count — then fold that
//! band's partials into the running accumulator **in strict group order** before
//! moving to the next band.
//!
//! The total addition order is exactly group `0, 1, 2, …, n_groups-1`, identical
//! to the old collect-*all*-then-serial-sum, so the result is **bit-identical**
//! and **independent of thread count**. Only the live set changes: at most one
//! band of partials (`band_width` matrices) plus the single accumulator, instead
//! of all `n_groups`.
//!
//! This is preferred over a bounded-channel pipeline (single accumulator thread +
//! reorder buffer): it reuses rayon's already-proven index-order-preserving
//! `collect`, adds no accumulator thread, and the fold order is manifestly the
//! ascending group index — trivial to see it cannot depend on thread count.

use ferric_core::FerricError;
use ndarray::Array2;
use rayon::prelude::*;

/// Live-set byte budget for one band of partials. `band_width` is chosen so that
/// `band_width * nbf² * 8 ≲ this`, clamped to at least 1 group. 512 MiB keeps the
/// DF-K path well under the ~97 GB worst case while staying wide enough to
/// saturate the worker pool for typical thread counts. Overridable via
/// `FERRIC_REDUCE_BAND_BYTES` for tuning / testing.
pub(crate) const DEFAULT_BAND_BYTES: usize = 512 * 1024 * 1024;

/// Resolve the live-set byte budget for one band of reduction partials from a
/// FULLY-RESOLVED memory budget (TOML > env > auto — the caller resolves it
/// once, e.g. `rhf::resolve_three_index_budget`, and passes it down; this
/// function never re-reads the budget env vars itself). Precedence:
///
/// 1. An explicit `FERRIC_REDUCE_BAND_BYTES` env override wins verbatim
///    (tuning/testing knob — the reduce tests use it to force narrow bands).
/// 2. Otherwise `min(512 MiB, mem_budget_bytes / 4)` (see
///    [`ferric_core::memory::Share::Quarter`]): the band scratch is
///    ADDITIVE to the allocations the memory budget already governs (the
///    3-index tensor + the accumulator), so it gets a quarter, not the whole.
///
/// Band width affects ONLY the live set and the degree of parallelism, never
/// the fold order (see [`band_width`]), so this cannot perturb any result.
///
/// RI-J pass 2 applies a further cap of [`MAX_FOLD_PARTIALS`] partials to whatever
/// this returns (`df_j::pass2_band`), so for J the env override does not widen the
/// band past that.
pub fn resolve_band_bytes(mem_budget_bytes: usize) -> usize {
    static BAND_BYTES: ferric_core::config::ConfigVar<usize> = ferric_core::config::ConfigVar {
        env_name: "FERRIC_REDUCE_BAND_BYTES",
        default: DEFAULT_BAND_BYTES,
        parse: |s| s.parse::<usize>().map_err(|e| e.to_string()),
        validate: |b| {
            (*b > 0)
                .then_some(())
                .ok_or_else(|| "must be > 0".to_string())
        },
    };
    match BAND_BYTES.get() {
        Ok(r) if r.source == ferric_core::config::ConfigSource::Env => r.value,
        Ok(r) => r.value.min(ferric_core::memory::transient_share(
            mem_budget_bytes,
            ferric_core::memory::Share::Quarter,
        )),
        Err(e) => {
            eprintln!("[config] FERRIC_REDUCE_BAND_BYTES: {e}; using default {DEFAULT_BAND_BYTES}");
            DEFAULT_BAND_BYTES
        }
    }
}

/// Band bytes for callers with NO plumbed memory budget (gradients, RPA
/// helpers, `rhf::build_jk`'s Newton/test path): resolve the unified budget
/// from env / auto-detect (TOML values can't reach here — plumb the resolved
/// budget and use [`resolve_band_bytes`] directly where it matters).
pub fn default_band_bytes() -> usize {
    resolve_band_bytes(ferric_core::memory::resolve_budget_bytes(None))
}

/// Compute a band width (number of `nbf×nbf` partials held live at once) from
/// the byte budget.
///
/// # Why the worker floor was removed
///
/// This used to read `(budget_bytes / per_partial).max(rayon::current_num_threads())`.
/// The `.max(nthreads)` was there for a good reason — a band narrower than the
/// pool leaves workers idle — but it made the byte budget **not a ceiling at
/// all**. On a many-core box with a tight budget the band came out `nthreads`
/// partials wide *regardless of the budget*, so `resolve_band_bytes`'s careful
/// `min(512 MiB, budget/4)` was silently discarded: at nbf = 2000 and 12
/// threads the floor alone pins 12 × 2000² × 8 = 384 MB live, whatever the
/// budget said. A budget that is quietly overridden is worse than no budget,
/// because callers reason as though it held.
///
/// The conflict is now resolved in favour of the budget, by **reducing
/// concurrency to what the budget affords** rather than by exceeding it. This
/// is the safe direction of the two the trade-off allows:
///
/// * It cannot change any result. The fold is always the strict ascending
///   group order `0, 1, …, n_groups-1`, independent of how the groups are
///   partitioned into bands (see [`grouped_deterministic_sum`]), so a narrower
///   band costs parallelism and nothing else. `grouped_sum_matches_flat_serial_sum_and_is_thread_independent`
///   pins that.
/// * It cannot deadlock or stall: the width still floors at **1**, so progress
///   is always possible; the degenerate case is a serial fold, which is slow
///   but correct.
/// * The alternative — keep the floor and warn — leaves the process actually
///   holding memory it was told not to. On this codebase that has meant a
///   46-minute reclaim stall inside a cgroup rather than a clean failure, which
///   is far harder to diagnose than reduced throughput.
///
/// A caller who would rather have the parallelism than the ceiling can raise
/// the ceiling: `FERRIC_REDUCE_BAND_BYTES` overrides it verbatim (see
/// [`resolve_band_bytes`]).
pub fn band_width(nbf: usize, budget_bytes: usize) -> usize {
    let per_partial = nbf.max(1) * nbf.max(1) * std::mem::size_of::<f64>();
    // Floor of 1, NOT of the worker count: a single partial must always be
    // representable (otherwise no progress is possible), but nothing wider is
    // owed to the pool at the budget's expense.
    (budget_bytes / per_partial.max(1)).max(1)
}

/// Band bytes left for the collected partials after the per-worker scratch a
/// `make` closure holds *while producing* one partial is subtracted.
///
/// # Why this exists (defect C)
///
/// [`band_width`] sizes the band from the partials it *collects* — one `nbf²`
/// matrix per group. But a `make` closure is not free: it allocates its own
/// working buffers, and rayon runs one closure per worker concurrently, so that
/// scratch is live `workers` times over at exactly the moment the band is also
/// live. `df_k`'s density path holds `3·c·n²` doubles per worker (the `bswap`,
/// `zt`, and `bt` repack/GEMM buffers) and its occupied path holds `n·c·nocc`;
/// none of it reached the sizing. The 3·c·n² figure was even written down in
/// `build_impl`'s own comment — it simply never made it into a number the
/// budget saw. At n = 2000, c = 4, 12 threads that is ~4.6 GB outside any
/// budget.
///
/// Subtracting it here keeps the ONE knob (`band_bytes`) governing the whole
/// live set: scratch first, because it is not optional, then as many partials
/// as the remainder affords. [`band_width`] still floors at one partial, so a
/// budget entirely consumed by scratch degrades to a serial fold rather than
/// failing — and, as ever, band width cannot change the fold order or the
/// result.
///
/// `per_worker_elems` is the element count (not bytes) one worker's scratch
/// holds; `workers` is the concurrent fan-out (`rayon::current_num_threads()`).
pub fn band_bytes_after_worker_scratch(
    band_bytes: usize,
    per_worker_elems: usize,
    workers: usize,
) -> usize {
    let scratch = per_worker_elems
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_mul(workers.max(1));
    band_bytes.saturating_sub(scratch)
}

/// A reduction band whose live set (the collected partials plus the workers'
/// scratch) is charged to the shared memory pool while the caller holds it.
pub struct ChargedBand {
    /// Bytes for the collected partials: pass to [`grouped_deterministic_sum`].
    pub band_bytes: usize,
    _charge: ferric_core::memory::pool::Reservation,
}

/// Size a reduction band from `band_bytes` (see [`resolve_band_bytes`]) and
/// charge what it holds to the shared pool.
///
/// The band and the per-worker scratch were never charged: up to the 512 MiB
/// band plus every worker's scratch outside the ledger on each K build, so a
/// gate deciding meanwhile saw memory that was in use. The band is first
/// capped at what the pool has free, then the scratch comes off it
/// ([`band_bytes_after_worker_scratch`]); the charge is the live set the width
/// implies. A pool too full for even one partial still runs (width floors at
/// one) with an uncharged band rather than failing, and reports the collapse
/// through [`ferric_core::memory::warn_width_collapsed`] when the uncapped band
/// was wider.
///
/// Neither the pool nor the worker count can change a result: they set only
/// the band width, and the fold order is the ascending group order whatever
/// the width ([`grouped_deterministic_sum`]).
pub fn charge_band(
    label: &'static str,
    band_bytes: usize,
    nbf: usize,
    per_worker_elems: usize,
    workers: usize,
) -> ChargedBand {
    use ferric_core::memory::pool;
    let cap = band_bytes.min(pool::global_available_bytes().unwrap_or(usize::MAX));
    let left = band_bytes_after_worker_scratch(cap, per_worker_elems, workers);
    let width = band_width(nbf, left);
    // A pool too full for the workers' scratch collapses the band to one
    // partial, so the build runs one partial at a time on one core (C12
    // CAM-B3LYP at a 1.24 GiB budget: fock_assembly 10.7 s at busy 2.2 vs
    // 4.6 s at 1.40 GiB). Say so, as every other collapsed width does.
    let full = band_width(
        nbf,
        band_bytes_after_worker_scratch(band_bytes, per_worker_elems, workers),
    );
    if width == 1 && full > 1 {
        ferric_core::memory::warn_width_collapsed(
            label,
            width,
            full,
            cap,
            "the pool's free memory holds one reduction partial at a time, so one core busy",
        );
    }
    let f64s = std::mem::size_of::<f64>();
    let live = width.saturating_mul(nbf * nbf * f64s).saturating_add(
        width
            .min(workers.max(1))
            .saturating_mul(per_worker_elems.saturating_mul(f64s)),
    );
    let charge =
        pool::try_reserve_global(label, live).unwrap_or_else(|| pool::Reservation::inert(label));
    ChargedBand {
        band_bytes: left,
        _charge: charge,
    }
}

/// Fixed target group count for partitioning a work list ahead of
/// [`grouped_deterministic_sum`]. The partition MUST be a pure function of the
/// work list — never of the thread count — because group boundaries determine
/// the floating-point association of the per-group serial folds. 1024 groups
/// keeps rayon well fed at any realistic worker count while amortizing the
/// per-group nbf² partial allocation over many work items.
pub const TARGET_GROUPS: usize = 1024;

thread_local! {
    /// [`with_target_groups`]'s override of [`TARGET_GROUPS`] on this thread.
    static TARGET_GROUPS_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with [`deterministic_group_size`] on THIS thread splitting into at
/// most `target` groups instead of [`TARGET_GROUPS`]: a test knob, so a small
/// molecule's work list gets several work units per reduction group (the
/// production count leaves one bra pair per group below 1024 pairs). The
/// partition stays a pure function of the work list; the builders compute it
/// on the thread that calls them, so set it inside a `pool.install` closure,
/// not around it. Restored when `f` returns or unwinds. Not part of the API.
#[doc(hidden)]
pub fn with_target_groups<R>(target: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TARGET_GROUPS_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TARGET_GROUPS_OVERRIDE.with(|c| c.replace(Some(target.max(1)))));
    f()
}

/// Thread-count-independent group size for `n_items` work items: `n_items`
/// split into at most [`TARGET_GROUPS`] equal groups (each ≥ 1 item), or
/// the count a test set with [`with_target_groups`].
pub fn deterministic_group_size(n_items: usize) -> usize {
    let target = TARGET_GROUPS_OVERRIDE
        .with(|c| c.get())
        .unwrap_or(TARGET_GROUPS);
    n_items.div_ceil(target).max(1)
}

/// Deterministic, memory-bounded parallel accumulation.
///
/// Produces group partials `make(g)` for `g in 0..n_groups` (in parallel within a
/// band), adding each onto `acc` in strict ascending group order. `acc` keeps any
/// prior contents (equivalent to `*acc += total`, as the direct builders need).
/// Live set ≤ one band of partials + `acc`.
///
/// `band_bytes` is the live-set budget for one band of partials — pass
/// [`resolve_band_bytes`]`(mem_budget)` when a resolved memory budget is in
/// hand (the JK builders), or [`default_band_bytes`]`()` otherwise.
///
/// The fold order (0,1,…,n_groups-1) is independent of thread count AND of
/// `band_bytes`, so the result is bit-identical across `RAYON_NUM_THREADS`
/// and across band budgets.
pub fn grouped_deterministic_sum<F>(
    acc: &mut Array2<f64>,
    n_groups: usize,
    nbf: usize,
    band_bytes: usize,
    make: F,
) -> Result<(), FerricError>
where
    F: Fn(usize) -> Result<Array2<f64>, FerricError> + Sync,
{
    let bw = band_width(nbf, band_bytes);
    let mut g0 = 0usize;
    while g0 < n_groups {
        let g1 = (g0 + bw).min(n_groups);
        // Parallel over this band's groups; `collect` preserves ascending index
        // order regardless of worker count.
        let partials: Vec<Array2<f64>> = (g0..g1)
            .into_par_iter()
            .map(&make)
            .collect::<Result<Vec<_>, FerricError>>()?;
        // Serial fold in group order — the determinism anchor.
        //
        // Do NOT "parallelize" this with a pairwise/tree reduction to shorten
        // the O(band_width) serial chain. A tree-fold is deterministic, but it
        // is not bit-identical: FP addition is non-associative, so re-bracketing
        // the sum returns different bits than this linear scan and would shift
        // every SCF energy in the codebase. The guarantee documented above —
        // identical results across RAYON_NUM_THREADS and across band budgets —
        // is that each ELEMENT receives its additions in ascending group order.
        // What must not change is that per-element order, not the seriality:
        // splitting the elements among threads keeps it, as
        // [`grouped_deterministic_fold_columns`] does.
        for p in &partials {
            *acc += p;
        }
        g0 = g1;
    }
    Ok(())
}

/// Most partials [`grouped_deterministic_fold_columns`]'s caller keeps at once.
/// More than this adds memory and no speed at the core counts in use. Never read
/// from the thread count, though here it could not change a result.
pub const MAX_FOLD_PARTIALS: usize = 24;

/// Elements of the accumulator one worker folds at a time.
const FOLD_COLUMN_SLAB: usize = 4096;

/// [`grouped_deterministic_sum`] over flat partials, with the same bits, reusing
/// `scratch` between bands and folding in parallel.
///
/// `fill(g, y)` overwrites `y` with group `g`'s partial, without reading it: the
/// buffers hold the previous band's values. Each band's partials are folded with
/// the accumulator split into disjoint slabs of elements, and within a slab the
/// partials are added in ascending group order. So every element sees exactly the
/// additions of the serial fold, in the same order, whichever thread runs its
/// slab, and neither the thread count, nor `band`, nor the slab width can change a
/// bit. It is a different thing from a tree fold, which adds partials to each
/// other first and so re-brackets each element's sum.
///
/// Live set: `min(band, n_groups)` buffers of `acc.len()`, kept in `scratch`.
pub fn grouped_deterministic_fold_columns<F>(
    acc: &mut [f64],
    n_groups: usize,
    band: usize,
    scratch: &mut Vec<Vec<f64>>,
    fill: F,
) where
    F: Fn(usize, &mut [f64]) + Sync,
{
    let cols = acc.len();
    let band = band.max(1).min(n_groups);
    scratch.truncate(band);
    for y in scratch.iter_mut() {
        y.resize(cols, 0.0);
    }
    scratch.resize_with(band, || vec![0.0; cols]);
    let mut g0 = 0usize;
    while g0 < n_groups {
        let g1 = (g0 + band).min(n_groups);
        let live = &mut scratch[..g1 - g0];
        live.par_iter_mut()
            .enumerate()
            .for_each(|(k, y)| fill(g0 + k, y));
        let live = &*live;
        acc.par_chunks_mut(FOLD_COLUMN_SLAB)
            .enumerate()
            .for_each(|(s, slab)| {
                let c0 = s * FOLD_COLUMN_SLAB;
                let c1 = c0 + slab.len();
                for p in live {
                    for (a, b) in slab.iter_mut().zip(&p[c0..c1]) {
                        *a += *b;
                    }
                }
            });
        g0 = g1;
    }
}

/// Like [`grouped_deterministic_sum`] but each group yields a **pair** of
/// matrices `(J, K)` folded into `(acc0, acc1)` respectively. Used by the
/// combined direct-JK builder. Both accumulators must start zeroed.
pub fn grouped_deterministic_sum_pair<F>(
    acc0: &mut Array2<f64>,
    acc1: &mut Array2<f64>,
    n_groups: usize,
    nbf: usize,
    band_bytes: usize,
    make: F,
) -> Result<(), FerricError>
where
    F: Fn(usize) -> Result<(Array2<f64>, Array2<f64>), FerricError> + Sync,
{
    // Two live matrices per group → halve the byte budget per band so the total
    // live set still respects it (the worker-count floor inside band_width is
    // kept so parallelism is never throttled).
    let bw = band_width(nbf, band_bytes / 2);
    let mut g0 = 0usize;
    while g0 < n_groups {
        let g1 = (g0 + bw).min(n_groups);
        let partials: Vec<(Array2<f64>, Array2<f64>)> = (g0..g1)
            .into_par_iter()
            .map(&make)
            .collect::<Result<Vec<_>, FerricError>>()?;
        for (p0, p1) in &partials {
            *acc0 += p0;
            *acc1 += p1;
        }
        g0 = g1;
    }
    Ok(())
}

/// Wall time of a streamed fold ([`ordered_stream_sum_pair`]).
#[derive(Debug, Default, Clone, Copy)]
pub struct StreamTimes {
    /// The whole call: groups computed and folded.
    pub wall_ns: u64,
    /// Summed time of the in-order folds (they overlap the groups).
    pub fold_ns: u64,
}

/// [`grouped_deterministic_sum_pair`] without band barriers: the same fold,
/// group `0, 1, …, n_groups-1` onto `(acc0, acc1)`, so the result is
/// bit-identical to it (and to itself across thread counts and budgets).
///
/// The banded version runs one band of groups in parallel, then folds the band
/// while every worker waits, so each band ends with the pool idling behind its
/// slowest group. Here each worker claims the next group index, computes it,
/// and parks its partial; whichever worker finds the lowest unfolded group
/// ready folds it, and every following ready one, while the others keep
/// computing. A worker claims group `g` only once `g < folded + window`, with
/// `window` the band width the byte budget affords, so at most `window`
/// partials are ever live (computing or parked), the same bound as a band.
///
/// Progress: the lowest unfolded group was claimed inside the window, so its
/// worker is computing, not waiting, and folding it advances the window.
///
/// `times` (optional) receives the wall time of the whole call as
/// `wall_ns` and the summed fold time as `fold_ns` (folds overlap compute
/// here, so the two are not additive).
pub fn ordered_stream_sum_pair<F>(
    acc0: &mut Array2<f64>,
    acc1: &mut Array2<f64>,
    n_groups: usize,
    nbf: usize,
    band_bytes: usize,
    make: F,
    times: Option<&mut StreamTimes>,
) -> Result<(), FerricError>
where
    F: Fn(usize) -> Result<(Array2<f64>, Array2<f64>), FerricError> + Sync,
{
    let window = band_width(nbf, band_bytes / 2);
    let mut acc = (acc0, acc1);
    ordered_stream_sum(
        &mut acc,
        n_groups,
        window,
        make,
        |a, (p0, p1)| {
            *a.0 += &p0;
            *a.1 += &p1;
        },
        times,
    )
}

/// [`ordered_stream_sum_pair`] for `(J, K_α, K_β)` triples, folded like
/// [`grouped_deterministic_sum_triple`] and bit-identical to it.
#[allow(clippy::type_complexity)]
pub fn ordered_stream_sum_triple<F>(
    acc0: &mut Array2<f64>,
    acc1: &mut Array2<f64>,
    acc2: &mut Array2<f64>,
    n_groups: usize,
    nbf: usize,
    band_bytes: usize,
    make: F,
) -> Result<(), FerricError>
where
    F: Fn(usize) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>), FerricError> + Sync,
{
    let window = band_width(nbf, band_bytes / 3);
    let mut acc = (acc0, acc1, acc2);
    ordered_stream_sum(
        &mut acc,
        n_groups,
        window,
        make,
        |a, (p0, p1, p2)| {
            *a.0 += &p0;
            *a.1 += &p1;
            *a.2 += &p2;
        },
        None,
    )
}

/// [`ordered_stream_sum_pair`] for any number of matrices per group: group
/// `g`'s partials `make(g)[i]` are folded onto `accs[i]` in ascending group
/// order, so the result is bit-identical across thread counts and budgets
/// (the half partials of the pair J/K digest,
/// `quartet_scatter::PairSpec`). `make` must return `accs.len()` matrices.
pub fn ordered_stream_sum_many<F>(
    accs: &mut [Array2<f64>],
    n_groups: usize,
    nbf: usize,
    band_bytes: usize,
    make: F,
    times: Option<&mut StreamTimes>,
) -> Result<(), FerricError>
where
    F: Fn(usize) -> Result<Vec<Array2<f64>>, FerricError> + Sync,
{
    let window = band_width(nbf, band_bytes / accs.len().max(1));
    let mut acc = accs;
    ordered_stream_sum(
        &mut acc,
        n_groups,
        window,
        make,
        |a, parts| {
            debug_assert_eq!(a.len(), parts.len(), "one partial per accumulator");
            for (x, p) in a.iter_mut().zip(&parts) {
                *x += p;
            }
        },
        times,
    )
}

/// The engine of [`ordered_stream_sum_pair`]: `fold(acc, make(g))` for
/// `g = 0, 1, …, n_groups-1` in that order, with the `make` calls run in
/// parallel and at most `window` partials live at once.
pub(crate) fn ordered_stream_sum<A, P, F, G>(
    acc: &mut A,
    n_groups: usize,
    window: usize,
    make: F,
    fold: G,
    times: Option<&mut StreamTimes>,
) -> Result<(), FerricError>
where
    A: Send,
    P: Send,
    F: Fn(usize) -> Result<P, FerricError> + Sync,
    G: Fn(&mut A, P) + Sync,
{
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    struct Fold<'a, A, P> {
        acc: &'a mut A,
        /// Groups `0..folded` are in the accumulator.
        folded: usize,
        /// A worker is folding (and alone touches `acc`).
        folding: bool,
        ready: BTreeMap<usize, P>,
        error: Option<FerricError>,
        fold_ns: u64,
    }

    let window = window.max(1);
    let t0 = std::time::Instant::now();
    let next = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let state = Mutex::new(Fold {
        acc,
        folded: 0,
        folding: false,
        ready: BTreeMap::new(),
        error: None,
        fold_ns: 0,
    });
    let advanced = Condvar::new();
    let lock = || state.lock().unwrap_or_else(|e| e.into_inner());

    // A panic in `make` or `fold` unwinds its worker without folding its
    // group, so peers parked on `advanced` for a window behind that group
    // would wait for ever, and the scope (which re-raises the panic once
    // every worker has returned) would never end. While unwinding, the
    // guard stops them as an `Err` does (under the lock, so no waiter misses
    // the wake-up). A normal exit does nothing: a peer may still hold a
    // claimed group to fold.
    struct WakeOnUnwind<W: Fn()>(W);
    impl<W: Fn()> Drop for WakeOnUnwind<W> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                (self.0)();
            }
        }
    }

    let worker_loop = || loop {
        if abort.load(Ordering::Relaxed) {
            return;
        }
        let g = next.fetch_add(1, Ordering::Relaxed);
        if g >= n_groups {
            return;
        }
        {
            let mut st = lock();
            while g >= st.folded + window && !abort.load(Ordering::Relaxed) {
                st = advanced.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        if abort.load(Ordering::Relaxed) {
            return;
        }
        let part = make(g);
        let mut st = lock();
        match part {
            Ok(p) => {
                st.ready.insert(g, p);
            }
            Err(e) => {
                st.error.get_or_insert(e);
                abort.store(true, Ordering::Relaxed);
                advanced.notify_all();
                return;
            }
        }
        if st.folding {
            continue;
        }
        st.folding = true;
        loop {
            let key = st.folded;
            let Some(p) = st.ready.remove(&key) else {
                break;
            };
            let a: *mut A = &mut *st.acc;
            drop(st);
            let tf = std::time::Instant::now();
            // SAFETY: `folding` is set, so this worker is the only one that
            // dereferences the accumulator until it clears the flag under the
            // lock below; the others only park partials in `ready`.
            fold(unsafe { &mut *a }, p);
            let ns = tf.elapsed().as_nanos() as u64;
            st = lock();
            st.fold_ns += ns;
            st.folded += 1;
            advanced.notify_all();
        }
        st.folding = false;
    };
    let worker = || {
        let _wake = WakeOnUnwind(|| {
            let _st = lock();
            abort.store(true, Ordering::Relaxed);
            advanced.notify_all();
        });
        worker_loop()
    };
    let workers = rayon::current_num_threads().clamp(1, n_groups.max(1));
    rayon::scope(|s| {
        for _ in 0..workers {
            s.spawn(|_| worker());
        }
    });
    let st = state.into_inner().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = st.error {
        return Err(e);
    }
    debug_assert_eq!(st.folded, n_groups, "every group folded exactly once");
    if let Some(t) = times {
        t.wall_ns += t0.elapsed().as_nanos() as u64;
        t.fold_ns += st.fold_ns;
    }
    Ok(())
}

/// Like [`grouped_deterministic_sum_pair`] but each group yields a **triple**
/// `(J, K_α, K_β)` folded into `(acc0, acc1, acc2)` respectively. Used by the
/// combined open-shell direct-JK builder, where one quartet pass produces the
/// Coulomb matrix and both spin exchange matrices.
///
/// The fold is the same strict ascending group order as the pair/single
/// variants, so results are bit-identical across `RAYON_NUM_THREADS` and
/// across band budgets.
pub fn grouped_deterministic_sum_triple<F>(
    acc0: &mut Array2<f64>,
    acc1: &mut Array2<f64>,
    acc2: &mut Array2<f64>,
    n_groups: usize,
    nbf: usize,
    band_bytes: usize,
    make: F,
) -> Result<(), FerricError>
where
    F: Fn(usize) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>), FerricError> + Sync,
{
    // Three live matrices per group → a third of the byte budget per band so
    // the total live set still respects it (same reasoning as the pair variant).
    let bw = band_width(nbf, band_bytes / 3);
    let mut g0 = 0usize;
    while g0 < n_groups {
        let g1 = (g0 + bw).min(n_groups);
        let partials: Vec<(Array2<f64>, Array2<f64>, Array2<f64>)> = (g0..g1)
            .into_par_iter()
            .map(&make)
            .collect::<Result<Vec<_>, FerricError>>()?;
        for (p0, p1, p2) in &partials {
            *acc0 += p0;
            *acc1 += p1;
            *acc2 += p2;
        }
        g0 = g1;
    }
    Ok(())
}

/// Sum a rank-LOCAL matrix partial across the MPI world, settling the
/// rank-local build that made it in the same collective.
///
/// # The contract, and why it is not "Allreduce the output buffer"
///
/// Every exact-ERI Fock builder here computes a rank-local partial (its slice of
/// the rank-striped shell-pair list) and then ACCUMULATES it onto a caller-owned
/// buffer — `*j += &total_j`. That buffer is not always zero on entry: the
/// incremental-Fock path (`DirectJK::build_incremental`, and the `build`/
/// `build_uhf` calls it delegates to) deliberately hands in a buffer that
/// already holds `J(D_last)`/`K(D_last)` and relies on linearity to land on
/// `J(D_new)`.
///
/// That carry-over is IDENTICAL on every rank — it is the previous iteration's
/// already-reduced global matrix. So an `Allreduce` applied to the OUTPUT buffer
/// sums `J(D_last) + ΔJ_local` over N ranks and returns
/// `N·J(D_last) + Σ_r ΔJ_r`: the rank-local contribution reduces correctly, the
/// carry-over is multiplied by the world size, every iteration. Measured on
/// water/STO-3G RHF: `-74.9631468` Ha at `-np 1` vs `+156.3238082` Ha
/// (non-convergent) at `-np 2`.
///
/// The reduction must therefore act on the rank-local CONTRIBUTION, before it
/// touches the caller's buffer. This helper is that operation, and callers must
/// use it as `let total = reduce_partial_across_ranks(ctx, total, dim, what)?;
/// *out += &total;` — never the reverse order.
///
/// `partial` is the rank-local build's `Result`, not its `?`-ed value: a rank
/// whose build failed still enters the reduction (with a zero `dim` matrix
/// that carries the failure, [`reduce_partials_across_ranks`]),
/// so every rank returns the error together and none is left waiting in it.
/// A healthy run reduces exactly the bytes it did before.
///
/// A from-scratch build whose caller zeroed the buffer is accidentally immune
/// (the carry-over is 0, and `N·0 == 0`), but the two orderings are NOT
/// interchangeable in general and the from-scratch entry points share this
/// code with the incremental ones. No-op without the `mpi` feature, and a no-op
/// at a single rank (`ParallelContext::world()` is `None` when `size == 1`).
pub fn reduce_partial_across_ranks(
    ctx: &ferric_core::parallel::ParallelContext,
    partial: Result<Array2<f64>, FerricError>,
    dim: (usize, usize),
    what: &str,
) -> Result<Array2<f64>, FerricError> {
    let [m] = reduce_partials_across_ranks(ctx, partial.map(|m| [m]), dim, what)?;
    Ok(m)
}

/// The error of a build whose rank-local steps failed on this rank before
/// its only collective, the `dim` partial's reduction: the rank still
/// enters that reduction (carrying the failure, as
/// [`reduce_partial_across_ranks`] does), so every rank fails with it.
pub fn fail_reduction(
    ctx: &ferric_core::parallel::ParallelContext,
    e: FerricError,
    dim: (usize, usize),
    what: &str,
) -> FerricError {
    match reduce_partial_across_ranks(ctx, Err(e), dim, what) {
        Err(e) => e,
        Ok(_) => unreachable!("a failed partial is an error"),
    }
}

/// [`reduce_partial_across_ranks`] for the `N` rank-local partials of one
/// build (J and K, or J, K_α and K_β), each `dim`: the first reduction
/// settles the build's outcome
/// ([`ferric_core::rank_agree::settled_sum_array`]), so after it every rank
/// holds the same verdict and the rest are plain reductions. A rank whose
/// build failed enters the first reduction with zero matrices.
pub fn reduce_partials_across_ranks<const N: usize>(
    ctx: &ferric_core::parallel::ParallelContext,
    partials: Result<[Array2<f64>; N], FerricError>,
    dim: (usize, usize),
    what: &str,
) -> Result<[Array2<f64>; N], FerricError> {
    let (mut ms, local) = match partials {
        Ok(ms) => (ms, Ok(())),
        Err(e) => (std::array::from_fn(|_| Array2::zeros(dim)), Err(e)),
    };
    let Some((first, rest)) = ms.split_first_mut() else {
        return crate::rank_agree::agree_ok(ctx, local, what).map(|()| ms);
    };
    crate::rank_agree::settled_sum_array(ctx, local, first, what)?;
    for m in rest {
        ctx.all_reduce_sum_array(m);
    }
    Ok(ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_width_respects_budget_and_floors() {
        // Pin the worker count so any lingering thread-count dependence shows.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            // 100×100 f64 = 80_000 bytes/partial; 800_000 byte budget → 10.
            assert_eq!(band_width(100, 800_000), 10);
            // Budget below one partial floors at ONE, not at the worker count:
            // a single partial must be representable so progress is possible,
            // but the pool is not owed extra width at the budget's expense.
            assert_eq!(band_width(100, 1), 1);
            assert_eq!(band_width(0, 1), 1);
        });
    }

    /// REGRESSION (defect B): the byte budget is a HARD ceiling.
    ///
    /// `band_width` used to end in `.max(rayon::current_num_threads())`, so on
    /// a many-core box with a tight budget the live set was `nthreads` partials
    /// wide no matter what the budget said — `resolve_band_bytes` was not a
    /// ceiling at all. The floor is now 1. The live set must therefore never
    /// exceed the budget except in the single unavoidable case where one
    /// partial alone is already over it.
    #[test]
    fn band_width_never_exceeds_the_byte_budget() {
        let per_partial = 100 * 100 * std::mem::size_of::<f64>(); // 80_000
        for threads in [1usize, 2, 8, 32] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                // A budget affording exactly 3 partials must yield 3 at EVERY
                // thread count — 32 workers must not widen it to 32.
                let budget = 3 * per_partial;
                let bw = band_width(100, budget);
                assert_eq!(bw, 3, "thread count {threads} must not widen the band");
                assert!(
                    bw * per_partial <= budget,
                    "live set {} exceeds budget {budget} at {threads} threads",
                    bw * per_partial
                );
                // Sub-partial budget: floors at 1 (progress), and that single
                // partial is the ONLY sanctioned overshoot.
                assert_eq!(band_width(100, 1), 1, "must floor at 1, not at {threads}");
            });
        }
    }

    /// The other direction: narrowing the band must not change the answer.
    ///
    /// Removing the worker floor makes bands narrower on tight budgets. That is
    /// only acceptable because the fold order is the strict ascending group
    /// index regardless of banding. Pin it: a one-partial-wide band and a
    /// band-everything budget must agree bit-for-bit, at several thread counts.
    #[test]
    fn narrow_bands_are_bit_identical_to_wide_bands() {
        let n = 6;
        let n_groups = 41;
        let make = |g: usize| -> Result<Array2<f64>, FerricError> {
            let mut a = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                for j in 0..n {
                    a[(i, j)] = ((g as f64) + 1.0) * 0.1 * (((i * 3 + j * 5 + g) % 13) as f64)
                        / ((g as f64) + 1.7);
                }
            }
            Ok(a)
        };
        let run = |threads: usize, band_bytes: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut acc = Array2::<f64>::zeros((n, n));
                grouped_deterministic_sum(&mut acc, n_groups, n, band_bytes, make).unwrap();
                acc
            })
        };
        let per_partial = n * n * std::mem::size_of::<f64>();
        // Widest possible band (all groups live) as the reference.
        let wide = run(1, n_groups * per_partial);
        for threads in [1usize, 2, 4, 8] {
            // Narrowest possible band: 1 byte → width 1.
            assert_eq!(
                run(threads, 1),
                wide,
                "a 1-wide band must be bit-identical to a full-width band ({threads} threads)"
            );
        }
    }

    #[test]
    fn group_size_is_thread_count_independent() {
        // Pure function of the item count — identical under any pool.
        let g = deterministic_group_size(1_000_000);
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool8 = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        assert_eq!(pool1.install(|| deterministic_group_size(1_000_000)), g);
        assert_eq!(pool8.install(|| deterministic_group_size(1_000_000)), g);
        assert_eq!(deterministic_group_size(0), 1);
        assert_eq!(deterministic_group_size(5), 1); // < TARGET_GROUPS → 1 item/group
        assert_eq!(deterministic_group_size(2048), 2);
    }

    #[test]
    fn grouped_sum_matches_flat_serial_sum_and_is_thread_independent() {
        let n = 7;
        let n_groups = 37; // spans several bands at a small budget
        let make = |g: usize| -> Result<Array2<f64>, FerricError> {
            // Deterministic per-group partial with irregular magnitudes so the
            // sum is genuinely order-sensitive in floating point.
            let mut a = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                for j in 0..n {
                    a[(i, j)] = ((g as f64) + 1.0) * 0.1 * (((i * 3 + j * 5 + g) % 13) as f64)
                        / ((g as f64) + 1.7);
                }
            }
            Ok(a)
        };

        // Ground truth: strict serial fold in group order.
        let mut expected = Array2::<f64>::zeros((n, n));
        for g in 0..n_groups {
            expected += &make(g).unwrap();
        }

        // Tiny explicit band budget so bands are narrow (band width =
        // worker-count floor) and the two-level path is actually exercised
        // across several bands. Banding must not perturb the fold order.
        let run = |threads: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut acc = Array2::<f64>::zeros((n, n));
                grouped_deterministic_sum(&mut acc, n_groups, n, 800, make).unwrap();
                acc
            })
        };

        let r1 = run(1);
        let r4 = run(4);
        let r8 = run(8);

        // Bit-identical across thread counts AND equal to the flat serial fold.
        assert_eq!(r1, expected, "grouped sum must equal flat serial fold");
        assert_eq!(
            r1, r4,
            "must be bit-identical across thread counts (1 vs 4)"
        );
        assert_eq!(
            r1, r8,
            "must be bit-identical across thread counts (1 vs 8)"
        );
    }

    /// Partials of very different size, so that the sum depends on its order, and
    /// a run of exact cancellations that would show a wrong sign of zero.
    fn order_sensitive_partial(g: usize, cols: usize) -> Vec<f64> {
        (0..cols)
            .map(|c| {
                let x = ((g * 7 + c * 3) % 19) as f64 - 9.0;
                let scale = 10.0_f64.powi(((g * 5 + c) % 17) as i32 - 8);
                if c % 11 == 0 {
                    -0.0
                } else {
                    x * scale / ((g as f64) + 1.7)
                }
            })
            .collect()
    }

    fn serial_reference(n_groups: usize, cols: usize, start: f64) -> Vec<f64> {
        let mut acc = vec![start; cols];
        for g in 0..n_groups {
            for (a, b) in acc.iter_mut().zip(order_sensitive_partial(g, cols)) {
                *a += b;
            }
        }
        acc
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The column fold has the bits of the serial fold at any thread count and
    /// band, over more than one slab, with buffers that start full of garbage.
    #[test]
    fn column_fold_has_the_bits_of_the_serial_fold() {
        let n_groups = 53;
        let cols = FOLD_COLUMN_SLAB * 2 + 123;
        // `-0.0` start: the first `+` decides the sign of an all-zero element.
        for start in [0.0_f64, -0.0, 1.0e3] {
            let expected = bits(&serial_reference(n_groups, cols, start));
            for threads in [1usize, 2, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                for band in [1usize, 2, 7, 24, 53, 500] {
                    let mut acc = vec![start; cols];
                    let mut scratch = vec![vec![f64::NAN; cols]; 3];
                    pool.install(|| {
                        grouped_deterministic_fold_columns(
                            &mut acc,
                            n_groups,
                            band,
                            &mut scratch,
                            |g, y| y.copy_from_slice(&order_sensitive_partial(g, cols)),
                        );
                    });
                    assert_eq!(
                        bits(&acc),
                        expected,
                        "start {start} threads {threads} band {band}"
                    );
                    assert!(scratch.len() <= band, "live set above the band");
                }
            }
        }
    }

    /// This fixture sees the order of the sum: reversing it changes bits. Without
    /// that, the test above would pass whatever the fold did.
    #[test]
    fn column_fold_fixture_is_order_sensitive() {
        let (n_groups, cols) = (53, 400);
        let forward = serial_reference(n_groups, cols, 0.0);
        let mut reversed = vec![0.0; cols];
        for g in (0..n_groups).rev() {
            for (a, b) in reversed.iter_mut().zip(order_sensitive_partial(g, cols)) {
                *a += b;
            }
        }
        let differ = forward
            .iter()
            .zip(&reversed)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(differ > cols / 4, "only {differ} of {cols} elements differ");
    }

    #[test]
    fn column_fold_handles_no_groups_and_short_scratch() {
        let mut acc = vec![2.5; 8];
        let mut scratch = vec![vec![1.0; 3]];
        grouped_deterministic_fold_columns(&mut acc, 0, 4, &mut scratch, |_, _| {
            panic!("no group to make")
        });
        assert_eq!(acc, vec![2.5; 8]);
        grouped_deterministic_fold_columns(&mut acc, 2, 4, &mut scratch, |g, y| {
            y.fill(g as f64 + 1.0)
        });
        assert_eq!(acc, vec![5.5; 8]);
    }

    #[test]
    fn grouped_sum_pair_matches_flat_serial_sum() {
        let n = 5;
        let n_groups = 23;
        let make = |g: usize| -> Result<(Array2<f64>, Array2<f64>), FerricError> {
            let mut j = Array2::<f64>::zeros((n, n));
            let mut k = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                for jj in 0..n {
                    j[(i, jj)] = 0.03 * (((i + jj + g) % 7) as f64);
                    k[(i, jj)] = 0.07 * (((i * 2 + jj + g) % 5) as f64);
                }
            }
            Ok((j, k))
        };
        let mut ej = Array2::<f64>::zeros((n, n));
        let mut ek = Array2::<f64>::zeros((n, n));
        for g in 0..n_groups {
            let (j, k) = make(g).unwrap();
            ej += &j;
            ek += &k;
        }
        let mut aj = Array2::<f64>::zeros((n, n));
        let mut ak = Array2::<f64>::zeros((n, n));
        grouped_deterministic_sum_pair(&mut aj, &mut ak, n_groups, n, 400, make).unwrap();
        assert_eq!(aj, ej);
        assert_eq!(ak, ek);
    }

    /// Order-sensitive partials: group `g` carries values spanning many
    /// binades, so any change to the order in which groups reach an element
    /// changes its bits (checked by the second assertion of the test below).
    fn spread_partial(n: usize, g: usize, salt: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            let e = ((i * 7 + j * 3 + g * 5 + salt) % 41) as i32 - 20;
            (1.0 + 0.1 * ((g * 13 + i + j + salt) % 17) as f64) * 2f64.powi(e)
        })
    }

    /// The streamed fold has the bits of the banded fold, at every window
    /// width (1 = strictly serial; 3 forces workers to wait on the window)
    /// and every thread count, closed-shell pair and open-shell triple; and
    /// the fixture can tell a reordered fold apart.
    #[test]
    fn streamed_fold_has_the_bits_of_the_banded_fold() {
        let (n, n_groups) = (6usize, 37usize);
        let per = n * n * std::mem::size_of::<f64>();
        let make2 = |g: usize| -> Result<(Array2<f64>, Array2<f64>), FerricError> {
            Ok((spread_partial(n, g, 0), spread_partial(n, g, 1)))
        };
        let make3 = |g: usize| -> Result<(Array2<f64>, Array2<f64>, Array2<f64>), FerricError> {
            Ok((
                spread_partial(n, g, 0),
                spread_partial(n, g, 1),
                spread_partial(n, g, 2),
            ))
        };
        let z = || Array2::<f64>::zeros((n, n));
        let (mut bj, mut bk) = (z(), z());
        grouped_deterministic_sum_pair(&mut bj, &mut bk, n_groups, n, usize::MAX / 2, make2)
            .unwrap();
        let (mut tj, mut ta, mut tb) = (z(), z(), z());
        grouped_deterministic_sum_triple(&mut tj, &mut ta, &mut tb, n_groups, n, 4 * per, make3)
            .unwrap();
        for threads in [1usize, 2, 6] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for window in [1usize, 3, 64] {
                pool.install(|| {
                    let (mut sj, mut sk) = (z(), z());
                    ordered_stream_sum_pair(
                        &mut sj,
                        &mut sk,
                        n_groups,
                        n,
                        2 * window * per,
                        make2,
                        None,
                    )
                    .unwrap();
                    assert_eq!(sj, bj, "pair J, {threads} threads, window {window}");
                    assert_eq!(sk, bk, "pair K, {threads} threads, window {window}");
                    let (mut sj, mut sa, mut sb) = (z(), z(), z());
                    ordered_stream_sum_triple(
                        &mut sj,
                        &mut sa,
                        &mut sb,
                        n_groups,
                        n,
                        3 * window * per,
                        make3,
                    )
                    .unwrap();
                    assert_eq!((sj, sa, sb), (tj.clone(), ta.clone(), tb.clone()));
                });
            }
        }
        // The fixture is order-sensitive: folding in reverse moves bits.
        let mut rev = z();
        for g in (0..n_groups).rev() {
            rev += &spread_partial(n, g, 0);
        }
        assert_ne!(rev, bj, "fixture cannot detect a reordered fold");
    }

    /// An error from one group is returned, and no worker is left waiting.
    #[test]
    fn streamed_fold_returns_a_group_error() {
        let n = 3;
        let per = n * n * std::mem::size_of::<f64>();
        let make = |g: usize| -> Result<(Array2<f64>, Array2<f64>), FerricError> {
            if g == 5 {
                Err(FerricError::Libint("group 5".into()))
            } else {
                Ok((Array2::zeros((n, n)), Array2::zeros((n, n))))
            }
        };
        let (mut a, mut b) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        let r = ordered_stream_sum_pair(&mut a, &mut b, 40, n, 2 * 2 * per, make, None);
        assert!(r.is_err());
    }

    /// A panic in a group (`make`) or in a fold reaches the caller and
    /// leaves no worker waiting for the group it stopped: with a window of
    /// one, every other worker parks behind group 0, which panics. Run on a
    /// thread with a deadline, so a regression fails instead of hanging.
    #[test]
    fn streamed_fold_propagates_a_panic_without_hanging() {
        for in_fold in [false, true] {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap();
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    pool.install(|| {
                        let mut acc = 0usize;
                        ordered_stream_sum(
                            &mut acc,
                            16,
                            1,
                            |g| {
                                if g == 0 {
                                    std::thread::sleep(std::time::Duration::from_millis(50));
                                    if !in_fold {
                                        panic!("group 0");
                                    }
                                }
                                Ok(g)
                            },
                            |a, p| {
                                if in_fold && p == 0 {
                                    panic!("fold of group 0");
                                }
                                *a += p;
                            },
                            None,
                        )
                    })
                }));
                let _ = tx.send(r.is_err());
            });
            let panicked = rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .unwrap_or_else(|_| panic!("in_fold = {in_fold}: the streamed fold hung"));
            assert!(panicked, "in_fold = {in_fold}: the panic was swallowed");
        }
    }

    #[test]
    fn resolve_band_bytes_caps_by_quarter_budget_env_wins() {
        // No env override: min(512 MiB default, budget/4).
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_REDUCE_BAND_BYTES") };
        let gib = 1024 * 1024 * 1024;
        // Large budget → the 512 MiB default is the binding cap.
        assert_eq!(resolve_band_bytes(4 * gib), DEFAULT_BAND_BYTES);
        // Small budget → budget/4 binds.
        assert_eq!(resolve_band_bytes(gib), gib / 4);
        // Degenerate zero budget → floors at 1 (band_width still floors at the
        // worker count, so this never serializes the reduction).
        assert_eq!(resolve_band_bytes(0), 1);
        // Explicit env override wins verbatim over both. (Env is process-global;
        // a transient value here can only alter another test's band width, which
        // never changes results — see the band_width doc.)
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_REDUCE_BAND_BYTES", "12345") };
        assert_eq!(resolve_band_bytes(gib), 12345);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_REDUCE_BAND_BYTES") };
    }
}
