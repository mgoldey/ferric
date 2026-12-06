//! Admission and worker width for a fan-out whose workers each hold scratch.
//!
//! A per-worker transient (the RI-MP2 `g_i` pair block, the FNO pair
//! scratch) is the one term of a memory peak that scales with the number of
//! concurrent workers. Charging it at `rayon::current_num_threads()` in a HARD
//! gate made admission depend on `RAYON_NUM_THREADS`: the same job was
//! admitted at one thread and refused at six. Project rule: a width or a
//! verdict derived from the budget never reads the thread count.
//!
//! [`WorkerWidth::admit`] instead charges the resident planes plus ONE
//! worker's scratch as the hard minimum, and derives from what the budget
//! leaves the widest fan-out it can hold. Both are functions of the problem
//! size and the budget only. The run then executes at
//! `min(width, pool size)` workers through [`ordered_waves`], whose results are
//! consumed in ascending index order, so the answer has the same bits at any
//! width and any pool size.

use ferric_core::FerricError;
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
        ferric_core::memory::check_alloc(&floor_label(label), floor_bytes, budget_bytes)?;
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
    /// [`ferric_core::memory::warn_width_collapsed`] when the budget leaves
    /// room for only one worker of a wider pool. Call it from the code that
    /// runs at the width, never from a pre-flight.
    pub fn run_width(&self, what: &'static str) -> usize {
        let pool = rayon::current_num_threads().max(1);
        let run = self.width.min(pool);
        if run == 1 && pool > 1 && self.width == 1 {
            ferric_core::memory::warn_width_collapsed(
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
        let pool = rayon::current_num_threads().max(1);
        let run = self.run_width(what);
        if run >= pool {
            n.max(1)
        } else {
            run
        }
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
pub fn ordered_waves<T, F, C>(n: usize, wave: usize, task: F, mut consume: C)
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
    C: FnMut(usize, T),
{
    let wave = wave.max(1);
    let mut i0 = 0;
    while i0 < n {
        let i1 = i0.saturating_add(wave).min(n);
        let part: Vec<T> = (i0..i1).into_par_iter().map(&task).collect();
        for (k, r) in part.into_iter().enumerate() {
            consume(i0 + k, r);
        }
        i0 = i1;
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
}
