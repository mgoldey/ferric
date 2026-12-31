//! Pulay's DIIS: extrapolation of a fixed-point iteration.
//!
//! From the last few values `v_i` and their errors `e_i`, the next value is
//! `Σ c_i v_i` with the coefficients that minimize `‖Σ c_i e_i‖²` under
//! `Σ c_i = 1`. A value can have several parts (two spins, amplitudes of two
//! ranks) that share one set of coefficients.
//!
//! What stays with the caller is policy: what the error is, when to start,
//! restart or stop extrapolating, and what else steers the iteration.
//!
//! The error overlaps are kept from step to step and only the row of the newest
//! entry is formed. Histories are rings addressed by slot, so an eviction
//! moves nothing.

use ferric_core::memory::{choices, pool, pool::Reservation};
use ferric_core::FerricError;
use ferric_tensors::store::{Tier, VecHistory};
use ndarray::Array2;

#[cfg(test)]
mod tests;

/// Relative pivot below which the extrapolation equations count as singular,
/// after both parts of the matrix are scaled to unit size. Far enough above the
/// rounding unit to leave room for the elimination's own error growth.
pub const DIIS_PIVOT_RTOL: f64 = 1e-13;

/// A ring of equal-shape matrices in a [`VecHistory`], which is created at the
/// first push, when the length is known.
struct MatHistory {
    capacity: usize,
    tier: Tier,
    what: &'static str,
    shape: (usize, usize),
    hist: Option<VecHistory>,
    /// The bytes in memory of a history whose scratch disk failed.
    _moved: Option<Reservation>,
}

impl MatHistory {
    fn new(capacity: usize, tier: Tier, what: &'static str) -> Self {
        MatHistory {
            capacity,
            tier,
            what,
            shape: (0, 0),
            hist: None,
            _moved: None,
        }
    }

    fn clear(&mut self) {
        if let Some(h) = &mut self.hist {
            h.clear();
        }
    }

    fn len(&self) -> usize {
        self.hist.as_ref().map_or(0, VecHistory::len)
    }

    fn logical_order(&self) -> Vec<usize> {
        self.hist
            .as_ref()
            .map_or_else(Vec::new, VecHistory::logical_order)
    }

    fn live(&self) -> &VecHistory {
        self.hist.as_ref().expect("a pushed DIIS history")
    }

    /// Store a copy of `m`. Returns its slot. A shape other than the one the
    /// history holds is an error (reset first).
    fn push(&mut self, m: &Array2<f64>) -> Result<usize, FerricError> {
        if self.hist.is_none() || self.len() == 0 {
            if self.hist.as_ref().is_none_or(|h| h.dim() != m.len()) {
                self.hist = Some(self.create(m.len())?);
            }
            self.shape = m.dim();
        } else if m.dim() != self.shape {
            return Err(FerricError::General(format!(
                "{}: a {:?} matrix pushed onto a history of {:?}",
                self.what,
                m.dim(),
                self.shape
            )));
        }
        let m = m.as_standard_layout();
        let v = m.as_slice().expect("standard layout");
        let h = self.hist.as_mut().expect("created above");
        match h.push(v) {
            Err(e) if h.tier() == Tier::Disk && h.move_to_memory().is_ok() => {
                self.note_moved(m.len(), &e);
                self.hist.as_mut().expect("moved above").push(v)
            }
            pushed => pushed,
        }
    }

    /// An empty history for vectors of length `dim`, in memory if the scratch disk
    /// fails.
    fn create(&mut self, dim: usize) -> Result<VecHistory, FerricError> {
        let at = |tier| VecHistory::new(self.capacity, dim, self.what, tier);
        match at(self.tier) {
            Err(e) if self.tier == Tier::Disk => {
                let h = at(Tier::Memory)?;
                self.note_moved(dim, &e);
                Ok(h)
            }
            made => made,
        }
    }

    /// Say that the history is in memory because the scratch disk failed with `e`,
    /// and count its bytes. What it needs over the memory budget is allowed, and
    /// recorded.
    fn note_moved(&mut self, dim: usize, e: &FerricError) {
        let bytes = 8 * VecHistory::capacity_elems(self.capacity, dim);
        self.tier = Tier::Memory;
        eprintln!(
            "ferric WARNING: the {} ({:.3} GB) goes on in memory, with the same bits, because the \
             scratch disk failed: {e}",
            self.what,
            bytes as f64 / 1e9
        );
        if let Some(p) = pool::global() {
            let need = p.outstanding_bytes().saturating_add(bytes);
            if need > p.capacity_bytes() {
                let label = format!(
                    "the {} in memory, because the scratch disk failed,",
                    self.what
                );
                choices::go_on_over_budget(&label, need, p.capacity_bytes());
            }
        }
        self._moved = Some(pool::count_global(self.what, bytes));
    }

    /// `<entry s, m>` for each slot of `slots`, `m` being the newest entry.
    fn dots_with_newest(&self, slots: &[usize], m: &Array2<f64>) -> Result<Vec<f64>, FerricError> {
        let m = m.as_standard_layout();
        self.live()
            .dots_with_newest(slots, m.as_slice().expect("standard layout"))
    }

    /// `Σ_i c_i · entry(slots_i)`, `newest` being the newest entry.
    fn combine(
        &self,
        c: &[f64],
        slots: &[usize],
        newest: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        let mut out = Array2::<f64>::zeros(self.shape);
        let o = out.as_slice_mut().expect("fresh array");
        let m = newest.as_standard_layout();
        self.live()
            .combine_with_newest(c, slots, m.as_slice().expect("standard layout"), o)?;
        Ok(out)
    }
}

/// Inner products among the live entries, addressed by slot: only the row and
/// column of an overwritten slot go stale.
struct GramCache {
    capacity: usize,
    values: Vec<f64>,
}

impl GramCache {
    fn new(capacity: usize) -> Self {
        GramCache {
            capacity,
            values: vec![0.0; capacity * capacity],
        }
    }

    /// Store the row and column of `slot`: `dots[k] = <new, live[k]>`.
    fn set_slot(&mut self, slot: usize, live: &[usize], dots: &[f64]) {
        let cap = self.capacity;
        for (&other, &d) in live.iter().zip(dots) {
            self.values[slot * cap + other] = d;
            self.values[other * cap + slot] = d;
        }
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        self.values[i * self.capacity + j]
    }
}

/// The histories of one part of the value.
struct Part {
    values: MatHistory,
    errors: MatHistory,
    gram: GramCache,
}

impl Part {
    fn new(capacity: usize, tier: Tier) -> Self {
        Part {
            values: MatHistory::new(capacity, tier, "DIIS value history"),
            errors: MatHistory::new(capacity, tier, "DIIS error history"),
            gram: GramCache::new(capacity),
        }
    }

    fn push(&mut self, value: &Array2<f64>, error: &Array2<f64>) -> Result<(), FerricError> {
        self.values.push(value)?;
        let slot = self.errors.push(error)?;
        let live = self.errors.logical_order();
        let dots = self.errors.dots_with_newest(&live, error)?;
        self.gram.set_slot(slot, &live, &dots);
        Ok(())
    }
}

/// DIIS extrapolator with a fixed-size rolling subspace.
///
/// Its histories are [`VecHistory`]s, in memory or on scratch disk. The new
/// overlaps are [`LaneDot`](ferric_tensors::store::LaneDot)s and the
/// extrapolation accumulates each element in slot order, so the result is the
/// same bits on either tier and at any thread count.
pub struct Diis {
    capacity: usize,
    tier: Tier,
    pivot_rtol: f64,
    parts: Vec<Part>,
}

impl std::fmt::Debug for Diis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Diis")
            .field("subspace_len", &self.len())
            .finish_non_exhaustive()
    }
}

impl Diis {
    /// An extrapolator over at most `max_subspace` entries (0 is read as 1,
    /// which never extrapolates), its history in memory.
    pub fn new(max_subspace: usize) -> Self {
        Self::with_tier(max_subspace, Tier::Memory)
    }

    /// [`new`](Self::new) with the history at `tier` (from the caller's
    /// memory plan, via `ferric_tensors::store::decide_all`).
    pub fn with_tier(max_subspace: usize, tier: Tier) -> Self {
        Diis {
            capacity: max_subspace.max(1),
            tier,
            pivot_rtol: DIIS_PIVOT_RTOL,
            parts: Vec::new(),
        }
    }

    /// Use another singularity threshold than [`DIIS_PIVOT_RTOL`]. A larger one
    /// drops old entries sooner, which changes the iterates.
    #[must_use]
    pub fn pivot_rtol(mut self, rtol: f64) -> Self {
        self.pivot_rtol = rtol;
        self
    }

    /// Entries held.
    pub fn len(&self) -> usize {
        self.parts.first().map_or(0, |p| p.errors.len())
    }

    /// Where the history is: in memory also when it was to be on a scratch disk
    /// that failed.
    pub fn tier(&self) -> Tier {
        let mut of = self.parts.iter().flat_map(|p| [&p.values, &p.errors]);
        match of.any(|h| h.tier == Tier::Memory) {
            true => Tier::Memory,
            false => self.tier,
        }
    }

    /// Whether no entry is held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forget every entry.
    pub fn reset(&mut self) {
        for p in &mut self.parts {
            p.values.clear();
            p.errors.clear();
        }
    }

    /// Store a value and its error, and return the extrapolated value: the
    /// value itself while only one entry is held or when even the two newest
    /// errors are linearly dependent.
    ///
    /// # Panics
    ///
    /// On a shape other than that of the entries held, and on a failed read of a
    /// history on scratch disk; such callers use [`try_step`](Self::try_step). A
    /// failed write moves the history to memory, with a warning.
    pub fn step(&mut self, value: &Array2<f64>, error: &Array2<f64>) -> Array2<f64> {
        self.try_step(value, error)
            .unwrap_or_else(|e| panic!("DIIS history: {e}"))
    }

    /// [`step`](Self::step), returning its failures.
    ///
    /// # Errors
    ///
    /// Those `step` panics on.
    pub fn try_step(
        &mut self,
        value: &Array2<f64>,
        error: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        let [v] = self.try_step_parts([value], [error])?;
        Ok(v)
    }

    /// [`step`](Self::step) for a value of two parts, such as the two spins of
    /// an unrestricted SCF.
    ///
    /// # Panics
    ///
    /// As [`step`](Self::step).
    pub fn step_pair(
        &mut self,
        value_a: &Array2<f64>,
        value_b: &Array2<f64>,
        error_a: &Array2<f64>,
        error_b: &Array2<f64>,
    ) -> (Array2<f64>, Array2<f64>) {
        self.try_step_pair(value_a, value_b, error_a, error_b)
            .unwrap_or_else(|e| panic!("DIIS history: {e}"))
    }

    /// [`step_pair`](Self::step_pair), returning its failures.
    ///
    /// # Errors
    ///
    /// Those `step` panics on.
    pub fn try_step_pair(
        &mut self,
        value_a: &Array2<f64>,
        value_b: &Array2<f64>,
        error_a: &Array2<f64>,
        error_b: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let [a, b] = self.try_step_parts([value_a, value_b], [error_a, error_b])?;
        Ok((a, b))
    }

    /// Store a value of `N` parts with its error and extrapolate every part
    /// with one set of coefficients, which minimize the summed squared norms of
    /// the parts' errors.
    ///
    /// # Errors
    ///
    /// Those [`step`](Self::step) panics on, or another `N` than the entries
    /// held have.
    pub fn try_step_parts<const N: usize>(
        &mut self,
        values: [&Array2<f64>; N],
        errors: [&Array2<f64>; N],
    ) -> Result<[Array2<f64>; N], FerricError> {
        let Some((c, kept)) = self.push_and_solve(values, errors)? else {
            return Ok(values.map(Clone::clone));
        };
        let mut out: [Array2<f64>; N] = std::array::from_fn(|_| Array2::zeros((0, 0)));
        for ((o, p), v) in out.iter_mut().zip(&self.parts).zip(values) {
            *o = p.values.combine(&c, &kept, v)?;
        }
        Ok(out)
    }

    /// [`try_step`](Self::try_step) with the extrapolated value written over
    /// `value`, so that a solver of long amplitude columns holds no third one:
    /// the same bits.
    ///
    /// # Errors
    ///
    /// Those [`step`](Self::step) panics on, and a `value` that is not in
    /// standard layout (a column always is).
    pub fn try_step_in_place(
        &mut self,
        value: &mut Array2<f64>,
        error: &Array2<f64>,
    ) -> Result<(), FerricError> {
        let Some((c, kept)) = self.push_and_solve([&*value], [error])? else {
            return Ok(());
        };
        let out = value.as_slice_mut().ok_or_else(|| {
            FerricError::General("DIIS in place needs a standard-layout array".into())
        })?;
        match self.parts.first() {
            Some(p) => p.values.live().combine_over_newest(&c, &kept, out),
            None => Ok(()),
        }
    }

    /// Store a value with its error and return the coefficients and slots of
    /// the extrapolated value; `None` when that is the value itself.
    fn push_and_solve<const N: usize>(
        &mut self,
        values: [&Array2<f64>; N],
        errors: [&Array2<f64>; N],
    ) -> Result<Option<(Vec<f64>, Vec<usize>)>, FerricError> {
        if self.parts.len() != N {
            if !self.is_empty() {
                return Err(FerricError::General(format!(
                    "DIIS: a value of {N} parts pushed onto a history of {}",
                    self.parts.len()
                )));
            }
            self.parts = (0..N)
                .map(|_| Part::new(self.capacity, self.tier))
                .collect();
        }
        for ((p, v), e) in self.parts.iter_mut().zip(values).zip(errors) {
            p.push(v, e)?;
        }
        let live = self
            .parts
            .first()
            .map_or_else(Vec::new, |p| p.errors.logical_order());
        if live.len() < 2 {
            return Ok(None);
        }
        let gram = |i: usize, j: usize| self.parts.iter().map(|p| p.gram.get(i, j)).sum::<f64>();
        Ok(coefficients(&live, gram, self.pivot_rtol))
    }
}

/// Coefficients over the newest entries of `live` (slots, oldest first) and the
/// slots they belong to. `None` if even the two newest errors are linearly
/// dependent.
///
/// The errors of a converging iteration become dependent, each nearly a
/// multiple of the last, so a singular system is met sooner or later. The
/// oldest entry is then dropped and the solve repeated: the newest carry the
/// current direction. Giving up instead leaves the iteration without
/// extrapolation for good, since every later entry joins the same dependent
/// history.
fn coefficients(
    live: &[usize],
    gram: impl Fn(usize, usize) -> f64,
    pivot_rtol: f64,
) -> Option<(Vec<f64>, Vec<usize>)> {
    (2..=live.len()).rev().find_map(|m| {
        let kept = &live[live.len() - m..];
        let block: Vec<f64> = kept
            .iter()
            .flat_map(|&i| kept.iter().map(move |&j| (i, j)))
            .map(|(i, j)| gram(i, j))
            .collect();
        constrained_minimum(&block, m, pivot_rtol).map(|c| (c, kept.to_vec()))
    })
}

/// The `c` that minimizes `cᵀ G c` under `Σ c_i = 1`, `G` symmetric `m × m`;
/// `None` if the bordered system is singular.
///
/// `G` is scaled to unit size on its own, without the border of ones. The
/// coefficients do not depend on that scale, and the pivot test then measures
/// conditioning: `G` shrinks as the square of the error, so an absolute pivot
/// floor, or a scale taken from the border, reports every converged iteration
/// as singular.
fn constrained_minimum(g: &[f64], m: usize, pivot_rtol: f64) -> Option<Vec<f64>> {
    let scale = g.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    if !(scale > 0.0) || !scale.is_finite() {
        return None;
    }
    let inv = 1.0 / scale;
    let dim = m + 1;
    let mut a = vec![0.0; dim * dim];
    for (row, g) in a.chunks_exact_mut(dim).zip(g.chunks_exact(m)) {
        for (a, g) in row.iter_mut().zip(g) {
            *a = g * inv;
        }
        row[m] = 1.0;
    }
    a[m * dim..m * dim + m].fill(1.0);
    let mut rhs = vec![0.0; dim];
    rhs[m] = 1.0;
    let mut x = eliminate(a, rhs, pivot_rtol)?;
    x.truncate(m);
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Solve `A x = b` by Gaussian elimination with partial pivoting. `None` when a
/// pivot falls below `pivot_rtol`: `A` is expected at unit scale.
fn eliminate(mut a: Vec<f64>, mut x: Vec<f64>, pivot_rtol: f64) -> Option<Vec<f64>> {
    let n = x.len();
    for col in 0..n {
        let mut pivot = col;
        for r in (col + 1)..n {
            if a[r * n + col].abs() > a[pivot * n + col].abs() {
                pivot = r;
            }
        }
        if !(a[pivot * n + col].abs() >= pivot_rtol) {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            x.swap(col, pivot);
        }
        for r in (col + 1)..n {
            let factor = a[r * n + col] / a[col * n + col];
            for k in col..n {
                a[r * n + k] -= factor * a[col * n + k];
            }
            x[r] -= factor * x[col];
        }
    }
    for r in (0..n).rev() {
        let mut s = x[r];
        for k in (r + 1)..n {
            s -= a[r * n + k] * x[k];
        }
        x[r] = s / a[r * n + r];
    }
    Some(x)
}
