//! `MemoryPool`, `MemoryPlan`, `WidthRule`, `SumBlocks`, `widest_fitting` and
//! `numeric_budget`: the memory plan every
//! method declares its large tensors in (`ferric_core::memory::plan`), so a
//! Python prototype sizes its panels with the rule the Rust methods use and
//! hands the plan to `decide_all` (`store.rs`).

use super::make_err;
use ferric_core::memory::plan::{
    widest_fitting as core_widest_fitting, Lifetime, MemoryPlan, SumBlocks, WidthRule,
};
use ferric_core::memory::pool::{MemoryPool, Reservation};
use pyo3::prelude::*;

/// A ledger of what is allocated now against one capacity
/// (`ferric_core::memory::pool::MemoryPool`), separate from the pool of a
/// running calculation.
///
/// `reserve` raises when the bytes do not fit, `try_reserve` returns `None`,
/// and `count` debits memory that is held either way: it shows in
/// `peak_bytes`, turns `try_reserve` away, and refuses no `reserve`. Passing
/// the capacity that way prints one warning.
#[pyclass]
#[pyo3(name = "MemoryPool")]
pub(super) struct PyMemoryPool {
    inner: MemoryPool,
}

#[pymethods]
impl PyMemoryPool {
    #[new]
    fn new(capacity_bytes: usize) -> Self {
        Self {
            inner: MemoryPool::with_capacity_bytes(capacity_bytes),
        }
    }
    /// Debit `bytes` or raise `MemoryBudgetError` with the breakdown.
    fn reserve(&self, label: &str, bytes: usize) -> PyResult<PyMemoryCharge> {
        let r = self.inner.reserve(label, bytes).map_err(make_err)?;
        Ok(PyMemoryCharge { inner: r })
    }
    /// Debit `bytes`, or `None` when they do not fit.
    fn try_reserve(&self, label: &str, bytes: usize) -> Option<PyMemoryCharge> {
        let r = self.inner.try_reserve(label, bytes)?;
        Some(PyMemoryCharge { inner: r })
    }
    /// Debit `bytes` whatever is left.
    fn count(&self, label: &str, bytes: usize) -> PyMemoryCharge {
        PyMemoryCharge {
            inner: self.inner.count(label, bytes),
        }
    }
    /// The capacity in bytes.
    #[getter]
    fn capacity_bytes(&self) -> usize {
        self.inner.capacity_bytes()
    }
    /// Bytes nothing has debited.
    #[getter]
    fn available_bytes(&self) -> usize {
        self.inner.available_bytes()
    }
    /// What a `reserve` can still take: `available_bytes` without the counted
    /// bytes held against it.
    #[getter]
    fn reservable_bytes(&self) -> usize {
        self.inner.reservable_bytes()
    }
    /// Bytes debited now.
    #[getter]
    fn outstanding_bytes(&self) -> usize {
        self.inner.outstanding_bytes()
    }
    /// The part of `outstanding_bytes` debited by `count`.
    #[getter]
    fn counted_bytes(&self) -> usize {
        self.inner.counted_bytes()
    }
    /// The most debited at once.
    #[getter]
    fn peak_bytes(&self) -> usize {
        self.inner.peak_bytes()
    }
    /// The most needed when the total passed the capacity, else `None`.
    #[getter]
    fn over_budget_bytes(&self) -> Option<usize> {
        self.inner.over_budget_bytes()
    }
}

/// Bytes debited from a `MemoryPool`, given back by `release()` or when the
/// object goes away.
#[pyclass]
#[pyo3(name = "MemoryCharge")]
pub(super) struct PyMemoryCharge {
    inner: Reservation,
}

#[pymethods]
impl PyMemoryCharge {
    /// The bytes held; 0 after `release()`.
    #[getter]
    fn bytes(&self) -> usize {
        self.inner.bytes()
    }
    /// Give the bytes back now.
    fn release(&mut self) {
        self.inner.release_now();
    }
}

/// `"resident"`, `"transient"` or `"per_worker"`.
fn parse_lifetime(s: &str) -> PyResult<Lifetime> {
    match s {
        "resident" => Ok(Lifetime::Resident),
        "transient" => Ok(Lifetime::Transient),
        "per_worker" => Ok(Lifetime::PerWorker),
        other => Err(crate::errors::input_err(format!(
            "lifetime={other:?}: expected 'resident', 'transient' or 'per_worker'"
        ))),
    }
}

/// A memory budget and everything declared against it
/// (`ferric_core::memory::plan::MemoryPlan`).
///
/// `MemoryPlan(budget_bytes=None, label="python")`: `None` resolves the
/// budget as a driver does (`[memory] budget_gb`, `FERRIC_MEM_BUDGET_GB`,
/// cgroup/RAM). Sizes are in f64 elements, as in Rust. Peak = every
/// resident and per-worker reservation plus the largest transient one.
#[pyclass]
#[pyo3(name = "MemoryPlan")]
pub(super) struct PyMemoryPlan {
    pub(super) inner: MemoryPlan,
}

#[pymethods]
impl PyMemoryPlan {
    #[new]
    #[pyo3(signature = (budget_bytes=None, label="python"))]
    fn new(budget_bytes: Option<usize>, label: &str) -> Self {
        let inner = match budget_bytes {
            Some(b) => MemoryPlan::with_budget_bytes(b, label),
            None => MemoryPlan::resolve(None, label),
        };
        Self { inner }
    }
    /// Declare `elems` f64 under `label` (re-declaring a label replaces it).
    /// `lifetime` is `"resident"`, `"transient"` (only the largest counts) or
    /// `"per_worker"` (counted `workers` times).
    #[pyo3(signature = (label, elems, lifetime="resident", workers=1))]
    fn reserve(
        &mut self,
        label: &str,
        elems: usize,
        lifetime: &str,
        workers: usize,
    ) -> PyResult<()> {
        match parse_lifetime(lifetime)? {
            Lifetime::PerWorker => self.inner.reserve_per_worker(label, elems, workers),
            l => self.inner.reserve(label, elems, l),
        };
        Ok(())
    }
    /// Raise `MemoryError`-class `FerricError` with the per-reservation
    /// breakdown when the peak exceeds the budget.
    fn check(&self) -> PyResult<()> {
        self.inner.check().map_err(make_err)
    }
    /// Whether the peak fits the budget (`check()` without raising).
    fn fits(&self) -> bool {
        self.inner.check().is_ok()
    }
    /// The human-readable breakdown, largest reservation first.
    fn report(&self) -> String {
        self.inner.report()
    }
    /// Budget in bytes.
    #[getter]
    fn budget_bytes(&self) -> usize {
        self.inner.budget_bytes()
    }
    /// Projected peak in bytes.
    #[getter]
    fn peak_bytes(&self) -> usize {
        self.inner.peak_bytes()
    }
    /// Budget minus peak, floored at zero.
    #[getter]
    fn remaining_bytes(&self) -> usize {
        self.inner.remaining()
    }
    /// The plan's label.
    #[getter]
    fn label(&self) -> String {
        self.inner.label().to_string()
    }
    /// The declarations as `(label, bytes, lifetime, workers)` tuples.
    fn reservations(&self) -> Vec<(String, usize, &'static str, usize)> {
        self.inner
            .reservations()
            .iter()
            .map(|r| {
                let l = match r.lifetime {
                    Lifetime::Resident => "resident",
                    Lifetime::Transient => "transient",
                    Lifetime::PerWorker => "per_worker",
                };
                (r.label.clone(), r.bytes(), l, r.workers)
            })
            .collect()
    }
    /// Largest `k >= 1` with `k * per_unit_elems * 8 * workers` within the
    /// remaining bytes.
    #[pyo3(signature = (per_unit_elems, workers=1))]
    fn fit_width(&self, per_unit_elems: usize, workers: usize) -> usize {
        self.inner.fit_width(per_unit_elems, workers)
    }
    /// `fit_width` for one worker under `rule` (a `WidthRule`).
    fn fit_width_aligned(&self, per_unit_elems: usize, rule: PyWidthRule) -> usize {
        self.inner.fit_width_aligned(per_unit_elems, rule.inner)
    }
    fn __repr__(&self) -> String {
        format!(
            "MemoryPlan(label={:?}, peak_bytes={}, budget_bytes={})",
            self.inner.label(),
            self.inner.peak_bytes(),
            self.inner.budget_bytes()
        )
    }
}

/// Admissible widths `min..=max`, rounded down to multiples of `align`
/// (`ferric_core::memory::plan::WidthRule`): the one width rule of every
/// panel, chunk and band helper.
#[pyclass(frozen, eq, from_py_object)]
#[pyo3(name = "WidthRule")]
#[derive(Clone, Copy, PartialEq)]
pub(super) struct PyWidthRule {
    inner: WidthRule,
}

#[pymethods]
impl PyWidthRule {
    #[new]
    #[pyo3(signature = (max, min=1, align=1))]
    fn new(max: usize, min: usize, align: usize) -> Self {
        Self {
            inner: WidthRule { min, max, align },
        }
    }
    /// `WidthRule(max)`: widths `1..=max`, any alignment.
    #[staticmethod]
    fn up_to(max: usize) -> Self {
        Self {
            inner: WidthRule::up_to(max),
        }
    }
    #[getter]
    fn min(&self) -> usize {
        self.inner.min
    }
    #[getter]
    fn max(&self) -> usize {
        self.inner.max
    }
    #[getter]
    fn align(&self) -> usize {
        self.inner.align
    }
    /// Widest admissible `w` with `w * per_unit_bytes <= avail_bytes`, else
    /// `min`.
    fn width_within(&self, avail_bytes: usize, per_unit_bytes: usize) -> usize {
        self.inner.width_within(avail_bytes, per_unit_bytes)
    }
    fn __repr__(&self) -> String {
        format!(
            "WidthRule(max={}, min={}, align={})",
            self.inner.max, self.inner.min, self.inner.align
        )
    }
}

/// The widest `w` in `1..=max` with `fits(w)` true (bisection; 1 when even
/// `fits(1)` is false). `fits` must be monotone: true up to some width,
/// false past it. An exception raised by `fits` propagates.
#[pyfunction]
pub(super) fn widest_fitting(max: usize, fits: Bound<'_, PyAny>) -> PyResult<usize> {
    let err = std::cell::RefCell::new(None::<PyErr>);
    let w = core_widest_fitting(max, |w| {
        if err.borrow().is_some() {
            return false;
        }
        match fits.call1((w,)).and_then(|r| r.is_truthy()) {
            Ok(b) => b,
            Err(e) => {
                *err.borrow_mut() = Some(e);
                false
            }
        }
    });
    match err.into_inner() {
        Some(e) => Err(e),
        None => Ok(w),
    }
}

/// How a sum over `0..n` is cut (`ferric_core::memory::plan::SumBlocks`):
/// blocks of `block` terms at multiples of `block`, added in order, `outer`
/// terms held at a time. `block` decides the bits, `outer` only memory and I/O.
#[pyclass(frozen, eq, from_py_object)]
#[pyo3(name = "SumBlocks")]
#[derive(Clone, Copy, PartialEq)]
pub(super) struct PySumBlocks {
    inner: SumBlocks,
    n: usize,
}

#[pymethods]
impl PySumBlocks {
    #[new]
    #[pyo3(signature = (n, avail_bytes, per_term_bytes, block=ferric_core::memory::plan::SUM_BLOCK))]
    fn new(n: usize, avail_bytes: usize, per_term_bytes: usize, block: usize) -> Self {
        Self {
            inner: SumBlocks::within(n, block, avail_bytes, per_term_bytes),
            n,
        }
    }
    #[getter]
    fn block(&self) -> usize {
        self.inner.block
    }
    #[getter]
    fn outer(&self) -> usize {
        self.inner.outer
    }
    /// The `(p0, p1)` spans of `0..n` held at a time.
    fn spans(&self) -> Vec<(usize, usize)> {
        self.inner.spans(self.n).collect()
    }
    /// The blocks inside `[p0, p1)`, cut at multiples of `block` from zero.
    fn blocks_in(&self, p0: usize, p1: usize) -> Vec<(usize, usize)> {
        self.inner.blocks_in(p0, p1).collect()
    }
    fn __repr__(&self) -> String {
        format!(
            "SumBlocks(n={}, block={}, outer={})",
            self.n, self.inner.block, self.inner.outer
        )
    }
}

/// `(bytes, source)` of the budget every numerical choice is made from
/// (`ferric_core::memory::resolve_numeric_budget`): `budget_bytes`, else the
/// budget set in the environment, else a fixed nominal figure. Never what is
/// free, so a prototype that sizes its blocks from it repeats its last digits.
#[pyfunction]
#[pyo3(signature = (budget_bytes=None))]
pub(super) fn numeric_budget(budget_bytes: Option<usize>) -> (usize, &'static str) {
    let b = ferric_core::memory::resolve_numeric_budget(budget_bytes);
    (b.bytes, b.source.label())
}

fn register_pool(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMemoryPool>()?;
    m.add_class::<PyMemoryCharge>()
}

/// Register this module's classes and functions.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_pool(m)?;
    m.add_class::<PyMemoryPlan>()?;
    m.add_class::<PyWidthRule>()?;
    m.add_class::<PySumBlocks>()?;
    m.add_function(wrap_pyfunction!(numeric_budget, m)?)?;
    m.add_function(wrap_pyfunction!(widest_fitting, m)?)
}
