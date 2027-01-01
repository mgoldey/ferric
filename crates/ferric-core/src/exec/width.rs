//! Admission and worker width for a fan-out whose workers each hold scratch.
//!
//! A per-worker transient (the RI-MP2 `g_i` pair block, the FNO pair
//! scratch) is the one term of a memory peak that scales with the number of
//! concurrent workers. Charging it at `rayon::current_num_threads()` in a HARD
//! gate made admission depend on `RAYON_NUM_THREADS`: the same job was
//! admitted at one thread and refused at six. Project rule: a width or a
//! verdict derived from the budget never reads the thread count.
//!
//! `WorkerWidth::admit` instead charges the resident planes plus ONE
//! worker's scratch as the hard minimum, and derives from what the budget
//! leaves the widest fan-out it can hold. Both are functions of the problem
//! size and the budget only. The run then executes at
//! `min(width, pool size)` workers through `ordered_waves`, whose results are
//! consumed in ascending index order, so the answer has the same bits at any
//! width and any pool size.

use crate::memory::plan::MemoryPlan;
use crate::memory::pool::{self, Reservation};
use crate::FerricError;
use rayon::prelude::*;

/// The admitted width of a fan-out of workers that each hold
/// `per_worker_bytes` beside `resident_bytes` of planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerWidth {
    /// Workers the budget can hold at once, at least 1 (`usize::MAX` when a
    /// worker holds nothing). A function of the problem and the budget only.
    pub width: usize,
    /// Resident planes plus one worker's scratch: the hard minimum.
    pub floor_bytes: usize,
    /// One worker's scratch.
    pub per_worker_bytes: usize,
    /// The budget the width was derived from.
    pub budget_bytes: usize,
}

impl WorkerWidth {
    /// Admit the fan-out, or refuse it when even one worker beside the
    /// resident planes does not fit (`check_alloc`'s message, naming `label`).
    pub fn admit(
        label: &str,
        resident_bytes: usize,
        per_worker_bytes: usize,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        let floor_bytes = resident_bytes.saturating_add(per_worker_bytes);
        crate::memory::check_alloc(&floor_label(label), floor_bytes, budget_bytes)?;
        let width = (budget_bytes - floor_bytes)
            .checked_div(per_worker_bytes)
            .map_or(usize::MAX, |extra| extra.saturating_add(1));
        Ok(Self {
            width,
            floor_bytes,
            per_worker_bytes,
            budget_bytes,
        })
    }

    /// [`WorkerWidth::admit`] against the smaller of `budget_bytes` and what
    /// the process pool has free: for a caller that then charges the pool
    /// ([`WorkerWidth::charge`]).
    pub fn admit_in_pool(
        label: &str,
        resident_bytes: usize,
        per_worker_bytes: usize,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        let free = pool::global_available_bytes().unwrap_or(usize::MAX);
        Self::admit(
            label,
            resident_bytes,
            per_worker_bytes,
            budget_bytes.min(free),
        )
    }

    /// The fan-out whose FIRST worker's `per_worker_bytes` are already
    /// reserved on `plan`: refuses exactly when `plan` does.
    pub fn of_plan(plan: &MemoryPlan, per_worker_bytes: usize) -> Result<Self, FerricError> {
        plan.check()?;
        Self::admit(
            plan.label(),
            plan.peak_bytes().saturating_sub(per_worker_bytes),
            per_worker_bytes,
            plan.budget_bytes(),
        )
    }

    /// The width narrowed to the scratch `free_bytes` hold, at least one
    /// worker: for scratch beside a pool that must not refuse the run.
    pub fn within(self, free_bytes: usize) -> Self {
        let fit = free_bytes
            .checked_div(self.per_worker_bytes)
            .map_or(usize::MAX, |w| w.max(1));
        Self {
            width: self.width.min(fit),
            ..self
        }
    }

    /// The fan-out of a loop that must run whatever is left: as many workers as
    /// the budget resolved from `explicit` and the process pool leave beside
    /// `resident_bytes` still to be allocated, at least one. It reads live
    /// memory, so it may set only how many workers run: hand it to
    /// [`WorkerWidth::for_each_tile`], [`WorkerWidth::wave_len`] or a wave
    /// runner, never to a block length.
    pub fn beside_live(
        per_worker_bytes: usize,
        resident_bytes: usize,
        explicit: Option<usize>,
    ) -> Self {
        let free = crate::memory::budget_left_now(explicit)
            .min(pool::global_available_bytes().unwrap_or(usize::MAX));
        Self::beside(per_worker_bytes, resident_bytes, free)
    }

    /// The arithmetic of [`WorkerWidth::beside_live`] at `free_bytes`.
    #[must_use]
    pub fn beside(per_worker_bytes: usize, resident_bytes: usize, free_bytes: usize) -> Self {
        Self {
            width: usize::MAX,
            floor_bytes: resident_bytes.saturating_add(per_worker_bytes),
            per_worker_bytes,
            budget_bytes: free_bytes,
        }
        .within(free_bytes.saturating_sub(resident_bytes))
    }

    /// [`WorkerWidth::charge`] that records what fits and never refuses: for
    /// the width of [`WorkerWidth::beside_live`].
    pub fn charge_soft(&self, what: &'static str, n: usize) -> Reservation {
        pool::try_reserve_global(what, self.bytes_at(self.live_workers(what, n)))
            .unwrap_or_else(|| Reservation::inert(what))
    }

    /// Charge what `workers` hold beyond the first, for a loop whose caller has
    /// charged one worker already (with its plan, say). Records what fits and
    /// never refuses, like [`WorkerWidth::charge_soft`].
    pub fn charge_others(&self, what: &'static str, workers: usize) -> Reservation {
        pool::try_reserve_global(what, self.bytes_at(workers) - self.bytes_at(1))
            .unwrap_or_else(|| Reservation::inert(what))
    }

    /// [`WorkerWidth::charge_others`] for `n` tasks, narrowed to the widest
    /// fan-out whose extra workers the pool takes. The pool may have been
    /// drawn on since the width was derived, and a worker must not start
    /// without its scratch on record. Run at the returned width: the first
    /// worker is the caller's, so it is at least one.
    pub fn charged_others(self, what: &'static str, n: usize) -> (Self, Reservation) {
        let mut workers = self.live_workers(what, n);
        while workers > 1 {
            let extra = (workers - 1).saturating_mul(self.per_worker_bytes);
            if let Some(charge) = pool::try_reserve_global(what, extra) {
                return (
                    Self {
                        width: workers,
                        ..self
                    },
                    charge,
                );
            }
            workers -= 1;
        }
        (Self { width: 1, ..self }, Reservation::inert(what))
    }

    /// Run `body(tile)` over owned `tiles` at this width ([`tile_waves`] of
    /// [`WorkerWidth::wave_len`]). Each tile owns its piece of the output, so
    /// the result does not depend on the width.
    pub fn for_each_tile<I: Send>(
        &self,
        what: &'static str,
        tiles: Vec<I>,
        body: impl Fn(I) + Sync + Send,
    ) {
        let wave = self.wave_len(what, tiles.len());
        let done: Result<(), std::convert::Infallible> = tile_waves(
            tiles,
            wave,
            || (),
            |_, tile| {
                body(tile);
                Ok(())
            },
        );
        match done {
            Ok(()) => (),
            Err(never) => match never {},
        }
    }

    /// The workers whose scratch is live at once while `n` tasks run in waves
    /// of [`WorkerWidth::wave_len`].
    pub fn live_workers(&self, what: &'static str, n: usize) -> usize {
        if n <= 1 {
            1
        } else {
            self.run_width(what).min(n)
        }
    }

    /// Charge the process pool with what `n` tasks hold at the width they run
    /// at ([`WorkerWidth::live_workers`]).
    pub fn charge(
        &self,
        label: &str,
        what: &'static str,
        n: usize,
    ) -> Result<Reservation, FerricError> {
        pool::reserve_global(label, self.bytes_at(self.live_workers(what, n)))
    }

    /// No budget-derived narrowing: every worker of the pool runs. The width
    /// of a caller that was not admitted through [`WorkerWidth::admit`] (an
    /// energy kernel called on intermediates someone else charged).
    pub const UNBOUNDED: Self = Self {
        width: usize::MAX,
        floor_bytes: 0,
        per_worker_bytes: 0,
        budget_bytes: usize::MAX,
    };

    /// The workers that run at once: `min(width, pool size)`. Reports through
    /// [`crate::memory::warn_width_collapsed`] when the budget leaves
    /// room for only one worker of a wider pool. Call it from the code that
    /// runs at the width, never from a pre-flight.
    pub fn run_width(&self, what: &'static str) -> usize {
        let pool = rayon::current_num_threads().max(1);
        let run = self.width.min(pool);
        if run == 1 && pool > 1 && self.width == 1 {
            crate::memory::warn_width_collapsed(
                what,
                1,
                pool,
                self.budget_bytes
                    .saturating_sub(self.floor_bytes)
                    .saturating_add(self.per_worker_bytes),
                "the per-worker loop runs one task at a time (the result is unchanged: the \
                 partials are summed in a fixed order)",
            );
        }
        run
    }

    /// The wave length [`ordered_waves`] should use for `n` tasks: all `n` at
    /// once when the budget holds the whole pool (rayon then balances the
    /// tasks itself), else the narrowed run width.
    pub fn wave_len(&self, what: &'static str, n: usize) -> usize {
        if n <= 1 {
            return 1; // one task: no width to lose
        }
        let pool = rayon::current_num_threads().max(1);
        let run = self.run_width(what);
        if run >= pool {
            n.max(1)
        } else {
            run
        }
    }

    /// The wave length of `n` tasks whose results wait to be consumed in order:
    /// never more than [`WorkerWidth::width`] of them are held, unlike
    /// [`WorkerWidth::wave_len`], which bounds the running tasks only. A wave
    /// longer than the pool is cut to whole rounds of it.
    pub fn held_wave(&self, what: &'static str, n: usize) -> usize {
        if n <= 1 {
            return 1;
        }
        let pool = rayon::current_num_threads().max(1);
        let run = self.run_width(what);
        if self.width >= n {
            n
        } else if run < pool {
            run
        } else {
            self.width - self.width % pool
        }
    }

    /// [`WorkerWidth::charge_soft`] for `n` tasks in waves of
    /// [`WorkerWidth::held_wave`], results included.
    pub fn charge_held(&self, what: &'static str, n: usize) -> Reservation {
        pool::try_reserve_global(what, self.bytes_at(self.held_wave(what, n)))
            .unwrap_or_else(|| Reservation::inert(what))
    }

    /// Run `f`, whose fan-outs take no wave, on at most
    /// [`WorkerWidth::run_width`] threads: in place when the budget holds the
    /// whole pool, else in a pool of the narrower width. Only for work whose
    /// bits do not depend on the pool it runs in (no threaded BLAS in `f`).
    pub fn install<R: Send>(
        &self,
        what: &'static str,
        f: impl FnOnce() -> R + Send,
    ) -> Result<R, FerricError> {
        let run = self.run_width(what);
        if run >= rayon::current_num_threads() {
            return Ok(f());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(run)
            .build()
            .map_err(|e| {
                FerricError::General(format!("{what}: a pool of {run} threads failed: {e}"))
            })?;
        Ok(super::in_pool(&pool, f))
    }

    /// The bytes held at `workers` concurrent workers (resident + scratch).
    pub fn bytes_at(&self, workers: usize) -> usize {
        self.floor_bytes.saturating_add(
            self.per_worker_bytes
                .saturating_mul(workers.max(1).saturating_sub(1)),
        )
    }
}

/// The refusal label of [`WorkerWidth::admit`], for a caller that checks a
/// floor it sized itself (the MPI RI-MP2 stage votes it across ranks) and must
/// refuse with the same message.
pub fn floor_label(label: &str) -> String {
    format!("{label} (resident planes + one worker's scratch)")
}

/// Run `task(i)` for `i` in `0..n` in waves of at most `wave` concurrent
/// tasks (each wave a rayon fan-out, so at most `wave` task scratches are
/// live), and hand the results to `consume(i, result)` in ascending `i`.
///
/// The consumption order does not depend on `wave` or on the pool size, so a
/// caller that folds the results in `consume` gets the same bits at any
/// width. Only one wave's results are held at a time.
pub fn ordered_waves<T, F, C>(n: usize, wave: usize, task: F, consume: C)
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
    C: FnMut(usize, T),
{
    let done: Result<(), std::convert::Infallible> =
        try_ordered_waves(n, wave, || (), |_, i| Ok(task(i)), consume);
    match done {
        Ok(()) => (),
        Err(never) => match never {},
    }
}

/// [`ordered_waves`] of tasks that can fail and that reuse scratch: `init`
/// builds one per rayon task (`map_init`), and the first failing wave ends the
/// run. The scratch must not influence a result's bits.
pub fn try_ordered_waves<S, T, E, I, F, C>(
    n: usize,
    wave: usize,
    init: I,
    task: F,
    mut consume: C,
) -> Result<(), E>
where
    T: Send,
    E: Send,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize) -> Result<T, E> + Sync + Send,
    C: FnMut(usize, T),
{
    let wave = wave.max(1);
    let mut i0 = 0;
    while i0 < n {
        let i1 = i0.saturating_add(wave).min(n);
        let part: Vec<T> = (i0..i1)
            .into_par_iter()
            .map_init(&init, &task)
            .collect::<Result<_, E>>()?;
        for (k, r) in part.into_iter().enumerate() {
            consume(i0 + k, r);
        }
        i0 = i1;
    }
    Ok(())
}

/// Run `body(scratch, tile)` over owned `tiles`, at most `wave` at once
/// (`init` builds one scratch per rayon task): the write-in-place sibling of
/// [`try_ordered_waves`] for tasks that own disjoint pieces of an output.
pub fn tile_waves<I: Send, S, E: Send>(
    tiles: Vec<I>,
    wave: usize,
    init: impl Fn() -> S + Sync + Send,
    body: impl Fn(&mut S, I) -> Result<(), E> + Sync + Send,
) -> Result<(), E> {
    let mut rest = tiles.into_iter();
    loop {
        let part: Vec<I> = rest.by_ref().take(wave.max(1)).collect();
        if part.is_empty() {
            return Ok(());
        }
        part.into_par_iter()
            .map_init(&init, &body)
            .collect::<Result<(), E>>()?;
    }
}

/// Run `body(i, slab_i, slot_i)` over the axis-0 slabs of `t` and the
/// matching `slots`, in waves of at most `wave` concurrent slabs: the
/// write-in-place sibling of [`ordered_waves`] for kernels that fill one slab
/// of an output tensor per task. Each task owns its slab and slot, so the
/// result does not depend on `wave`.
pub fn slab_waves<A, D, S, F>(
    mut t: ndarray::ArrayViewMut<'_, A, D>,
    slots: &mut [S],
    wave: usize,
    body: F,
) where
    A: Send + Sync,
    D: ndarray::RemoveAxis,
    S: Send,
    F: Fn(usize, ndarray::ArrayViewMut<'_, A, D::Smaller>, &mut S) + Sync + Send,
{
    let wave = wave.max(1);
    for (c, (mut t_c, s_c)) in t
        .axis_chunks_iter_mut(ndarray::Axis(0), wave)
        .zip(slots.chunks_mut(wave))
        .enumerate()
    {
        t_c.axis_iter_mut(ndarray::Axis(0))
            .into_par_iter()
            .zip(s_c.par_iter_mut())
            .enumerate()
            .for_each(|(k, (slab, slot))| body(c * wave + k, slab, slot));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admit_refuses_only_below_the_one_worker_floor() {
        let w = WorkerWidth::admit("t", 100, 10, 110).unwrap();
        assert_eq!(w.width, 1);
        assert_eq!(w.floor_bytes, 110);
        assert!(WorkerWidth::admit("t", 100, 10, 109).is_err());
        let w = WorkerWidth::admit("t", 100, 10, 139).unwrap();
        assert_eq!(w.width, 3);
        assert!(w.bytes_at(w.width) <= 139);
        assert!(w.bytes_at(w.width + 1) > 139);
        assert_eq!(WorkerWidth::admit("t", 5, 0, 5).unwrap().width, usize::MAX);
    }

    #[test]
    fn ordered_waves_consumes_in_index_order_at_any_wave() {
        for wave in [1, 2, 3, 7, 100] {
            let mut seen = Vec::new();
            ordered_waves(10, wave, |i| i * i, |i, r| seen.push((i, r)));
            assert_eq!(seen, (0..10).map(|i| (i, i * i)).collect::<Vec<_>>());
        }
    }

    /// `install` narrows the pool `f` sees to the admitted width, with `f` as
    /// its driver, and leaves the caller's pool alone when the budget holds it.
    #[test]
    fn install_runs_in_a_pool_of_the_admitted_width() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let here = || (rayon::current_num_threads(), super::super::on_driver());
        for (budget, threads) in [(10, 1), (30, 3), (80, 8), (1000, 8)] {
            let w = WorkerWidth::admit("t", 0, 10, budget).unwrap();
            let seen = super::super::in_pool(&pool, || w.install("t", here).unwrap());
            assert_eq!(seen, (threads, true), "budget {budget}");
        }
    }

    /// A narrow wave bounds the tasks that are live, not only what is charged,
    /// and a failing task stops the run at its own wave.
    #[test]
    fn a_wave_bounds_the_live_tasks_and_stops_at_a_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let (live, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let run = |fail_at: usize| {
            let mut seen = Vec::new();
            let r = pool.install(|| {
                try_ordered_waves(
                    20,
                    3,
                    || (),
                    |_, i| {
                        most.fetch_max(live.fetch_add(1, SeqCst) + 1, SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        live.fetch_sub(1, SeqCst);
                        if i == fail_at {
                            Err(i)
                        } else {
                            Ok(i)
                        }
                    },
                    |i, _| seen.push(i),
                )
            });
            (r, seen)
        };
        assert_eq!(run(99), (Ok(()), (0..20).collect()));
        assert_eq!(run(7), (Err(7), (0..6).collect()));
        assert!((1..=3).contains(&most.load(SeqCst)), "{most:?}");
    }

    /// A loop that must run is never refused, widens with what is free, and
    /// keeps at most its width of tiles live on a pool of any size.
    #[test]
    fn a_width_beside_live_memory_runs_every_tile_at_no_more_than_its_width() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        for (free, width) in [(0, 1), (109, 1), (110, 1), (129, 2), (139, 3)] {
            assert_eq!(WorkerWidth::beside(10, 100, free).width, width, "{free}");
        }
        assert_eq!(WorkerWidth::beside(0, 100, 0).width, usize::MAX);
        for threads in [1, 4, 64] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for width in [1, 3] {
                let (live, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let mut out = vec![0usize; 20];
                pool.install(|| {
                    WorkerWidth::beside(10, 0, 10 * width).for_each_tile(
                        "t",
                        out.iter_mut().enumerate().collect(),
                        |(i, slot)| {
                            most.fetch_max(live.fetch_add(1, SeqCst) + 1, SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            live.fetch_sub(1, SeqCst);
                            *slot = i * i;
                        },
                    );
                });
                assert_eq!(out, (0..20).map(|i| i * i).collect::<Vec<_>>());
                assert!(most.load(SeqCst) <= width.min(threads), "{most:?}");
            }
        }
    }

    /// The fan-out of a plan is refused exactly when the plan is, and its
    /// verdict and width do not read the pool size.
    #[test]
    fn a_plan_with_one_worker_reserved_widens_into_the_rest() {
        let plan = |budget: usize| {
            let mut p = MemoryPlan::with_budget_bytes(budget, "t");
            p.reserve_sized("fixed", 100, 1, crate::memory::plan::Lifetime::Resident, 1);
            p.reserve_sized("one", 10, 1, crate::memory::plan::Lifetime::PerWorker, 1);
            p
        };
        for threads in [1, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    assert!(WorkerWidth::of_plan(&plan(109), 10).is_err());
                    let w = WorkerWidth::of_plan(&plan(139), 10).unwrap();
                    assert_eq!((w.width, w.floor_bytes), (3, 110));
                });
        }
    }
}
