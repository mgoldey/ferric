//! The tensor store (`ferric_tensors::store`) as prototyping blocks:
//! `Residency` and `StoreWant`, `decide_all` over a `MemoryPlan`, `Panels`
//! (stored or recomputed, from a Python producer or an array), `PanelStore`
//! and `VecHistory`. The storage policy itself is `set_storage` /
//! `storage_policy` (`integrals.rs`).
//!
//! # Copies at the boundary
//!
//! Arrays passed IN are read in place when C-contiguous (`write_rows`,
//! `push`, the vectors of `dots_with`), else copied once. Arrays passed OUT
//! (`read_rows`, `to_numpy`, a panel handed to a callback) are copies: a
//! panel view into the store's memory, or into a disk or recompute buffer
//! that the next panel overwrites, cannot be lent to Python safely.
//!
//! # Python producers and the GIL
//!
//! A producer `producer(r0, panel)` fills the `(n, cols)` numpy `panel` of
//! rows `[r0, r0 + n)` in place (or returns an array of that shape). The
//! store calls it with the GIL held, from the calling thread, so a Python
//! producer serializes: panels are produced one at a time, never in
//! parallel. It must be deterministic (the same panel gives the same bits
//! every call), because a recomputed tensor calls it again on every read. An
//! exception it raises propagates out of the store call that ran it.

use super::make_err;
use super::memory_plan::PyMemoryPlan;
use ferric_core::FerricError;
use ferric_tensors::store::{
    decide_all as store_decide_all, decide_all_with, scratch, storage_policy as current_policy,
    PanelStore, Panels, Residency, StoragePolicy, StoreWant, Tier, VecHistory,
};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;

/// `"memory"`, `"disk"` or `"recompute"` (any case): the one tier parser of
/// the store bindings.
pub(super) fn parse_tier(s: &str) -> PyResult<Tier> {
    match s.to_ascii_lowercase().as_str() {
        "memory" => Ok(Tier::Memory),
        "disk" => Ok(Tier::Disk),
        "recompute" => Ok(Tier::Recompute),
        other => Err(crate::errors::input_err(format!(
            "tier={other:?}: expected 'memory', 'disk' or 'recompute'"
        ))),
    }
}

/// The Python spelling of a tier.
pub(crate) fn tier_name(t: Tier) -> &'static str {
    match t {
        Tier::Memory => "memory",
        Tier::Disk => "disk",
        Tier::Recompute => "recompute",
    }
}

/// A value whose heap address never changes, so a borrow of it can be held
/// (as `'static`) by a store that lives beside it in the same pyclass. The
/// pyclass declares the borrowing store first, so it drops first.
pub(super) struct Leaked<T: 'static>(std::ptr::NonNull<T>);

impl<T: 'static> Leaked<T> {
    pub(super) fn new(v: T) -> Self {
        Leaked(std::ptr::NonNull::from(Box::leak(Box::new(v))))
    }
    /// # Safety
    /// The reference must not outlive `self`, and no `get_mut` borrow may be
    /// live at the same time.
    pub(super) unsafe fn get(&self) -> &'static T {
        &*self.0.as_ptr()
    }
    /// # Safety
    /// The reference must not outlive `self`, and must be the only borrow.
    pub(super) unsafe fn get_mut(&self) -> &'static mut T {
        &mut *self.0.as_ptr()
    }
}

impl<T: 'static> Drop for Leaked<T> {
    fn drop(&mut self) {
        // SAFETY: built by `Box::leak` in `new`, freed exactly once here.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) }
    }
}

/// Where a producer or callback parks a Python exception while the store
/// unwinds with a `FerricError`, so the original exception is re-raised.
pub(super) type ErrSlot = Rc<RefCell<Option<PyErr>>>;

/// The parked exception if there is one, else `e` converted.
pub(super) fn lift(slot: &ErrSlot, e: FerricError) -> PyErr {
    slot.borrow_mut().take().unwrap_or_else(|| make_err(e))
}

/// Park `e` in `slot`; the `FerricError` that carries the store's unwind.
pub(super) fn park(slot: &ErrSlot, e: PyErr) -> FerricError {
    let msg = e.to_string();
    *slot.borrow_mut() = Some(e);
    FerricError::General(format!("Python callback: {msg}"))
}

/// The Rust producer that calls the Python `producer(r0, panel)` (module
/// docs): GIL taken per panel, numpy panel copied into the store's.
pub(super) fn py_producer(
    producer: Py<PyAny>,
    cols: usize,
    slot: ErrSlot,
) -> impl FnMut(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError> + 'static {
    move |r0, mut out| {
        Python::with_gil(|py| -> PyResult<()> {
            let n = out.nrows();
            let arr = PyArray2::<f64>::zeros(py, (n, cols), false);
            let ret = producer.call1(py, (r0, arr.clone()))?;
            let ret = ret.bind(py);
            let src = if ret.is_none() {
                arr.readonly()
            } else {
                ret.extract::<PyReadonlyArray2<f64>>()?
            };
            let v = src.as_array();
            if v.dim() != (n, cols) {
                return Err(crate::errors::input_err(format!(
                    "producer returned shape {:?} for a panel of ({n}, {cols})",
                    v.dim()
                )));
            }
            out.assign(&v);
            Ok(())
        })
        .map_err(|e| park(&slot, e))
    }
}

/// `residency` as given (a `Residency`, or a tier name with `panel_rows`,
/// default 1).
pub(super) fn residency_arg(
    residency: Option<&Bound<'_, PyAny>>,
    panel_rows: Option<usize>,
) -> PyResult<Residency> {
    let Some(obj) = residency else {
        return Ok(Residency::memory(panel_rows.unwrap_or(1)));
    };
    if let Ok(r) = obj.extract::<PyResidency>() {
        if panel_rows.is_some_and(|p| p != r.inner.panel_rows) {
            return Err(crate::errors::input_err(
                "panel_rows given beside a Residency with different panel_rows",
            ));
        }
        return Ok(r.inner);
    }
    let tier: String = obj.extract().map_err(|_| {
        crate::errors::input_err("residency must be a Residency or 'memory' / 'disk' / 'recompute'")
    })?;
    Ok(Residency {
        tier: parse_tier(&tier)?,
        panel_rows: panel_rows.unwrap_or(1).max(1),
    })
}

/// Where one tensor lives (`ferric_tensors::store::Residency`): the tier
/// (`"memory"`, `"disk"` or `"recompute"`) and the rows per panel. Returned
/// by `decide_all`; accepted wherever a store is built.
#[pyclass(frozen, eq)]
#[pyo3(name = "Residency")]
#[derive(Clone, Copy, PartialEq)]
pub(super) struct PyResidency {
    pub(super) inner: Residency,
}

#[pymethods]
impl PyResidency {
    #[new]
    #[pyo3(signature = (tier="memory", panel_rows=1))]
    fn new(tier: &str, panel_rows: usize) -> PyResult<Self> {
        Ok(Self {
            inner: Residency {
                tier: parse_tier(tier)?,
                panel_rows: panel_rows.max(1),
            },
        })
    }
    #[getter]
    fn tier(&self) -> &'static str {
        tier_name(self.inner.tier)
    }
    #[getter]
    fn panel_rows(&self) -> usize {
        self.inner.panel_rows
    }
    fn __repr__(&self) -> String {
        format!(
            "Residency(tier={:?}, panel_rows={})",
            tier_name(self.inner.tier),
            self.inner.panel_rows
        )
    }
}

/// One large tensor of a method (`ferric_tensors::store::StoreWant`):
/// `rows x cols` f64 read in panels of `panel_rows` rows. `movable=False`
/// keeps it in memory; `recomputable=True` lets `decide_all` drop it to the
/// recompute tier (build it with `Panels(..., producer)`).
#[pyclass(frozen)]
#[pyo3(name = "StoreWant")]
#[derive(Clone)]
pub(super) struct PyStoreWant {
    pub(super) inner: StoreWant,
}

#[pymethods]
impl PyStoreWant {
    #[new]
    #[pyo3(signature = (label, rows, cols, panel_rows=1, *, recomputable=false, movable=true))]
    fn new(
        label: &str,
        rows: usize,
        cols: usize,
        panel_rows: usize,
        recomputable: bool,
        movable: bool,
    ) -> Self {
        let mut w = StoreWant::new(label, rows, cols, panel_rows);
        if recomputable {
            w = w.recomputable();
        }
        w.movable = movable;
        Self { inner: w }
    }
    #[getter]
    fn label(&self) -> String {
        self.inner.label.clone()
    }
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }
    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols
    }
    #[getter]
    fn panel_rows(&self) -> usize {
        self.inner.panel_rows
    }
    #[getter]
    fn movable(&self) -> bool {
        self.inner.movable
    }
    #[getter]
    fn recomputable(&self) -> bool {
        self.inner.recomputable
    }
    fn __repr__(&self) -> String {
        format!(
            "StoreWant({:?}, rows={}, cols={}, panel_rows={}, recomputable={}, movable={})",
            self.inner.label,
            self.inner.rows,
            self.inner.cols,
            self.inner.panel_rows,
            self.inner.recomputable,
            self.inner.movable
        )
    }
}

/// Decide every want of a method together (`ferric_tensors::store::decide_all`),
/// declaring each in `plan` at its tier; returns one `Residency` per want.
///
/// `wants` is in the order they leave memory. Under the policy in force
/// (`set_storage`) each want stays in memory while the plan fits, else moves
/// to disk (two panels charged) or, if recomputable, to recompute (one
/// panel). Raises the plan's `check()` error when even that does not fit.
/// `policy` (`"auto"`, `"memory"`, `"disk"`, `"recompute"`) and
/// `disk_free_bytes` override the policy in force and the free scratch
/// space, for a deterministic decision.
#[pyfunction]
#[pyo3(signature = (plan, wants, *, policy=None, disk_free_bytes=None))]
pub(super) fn decide_all(
    plan: &Bound<'_, PyMemoryPlan>,
    wants: Vec<PyStoreWant>,
    policy: Option<&str>,
    disk_free_bytes: Option<u64>,
) -> PyResult<Vec<PyResidency>> {
    let wants: Vec<StoreWant> = wants.into_iter().map(|w| w.inner).collect();
    let mut plan = plan.borrow_mut();
    let rs = if policy.is_none() && disk_free_bytes.is_none() {
        store_decide_all(&mut plan.inner, &wants)
    } else {
        let policy = match policy {
            Some(p) => p
                .parse::<StoragePolicy>()
                .map_err(crate::errors::input_err)?,
            None => current_policy().map_err(make_err)?,
        };
        let free = disk_free_bytes.or_else(|| scratch::free_bytes(&scratch::scratch_dir()));
        decide_all_with(&mut plan.inner, &wants, policy, free, &mut |w, t| {
            eprintln!("[ferric] {} moves to {}", w.label, tier_name(t))
        })
    }
    .map_err(make_err)?;
    Ok(rs.into_iter().map(|inner| PyResidency { inner }).collect())
}

/// A `rows x cols` tensor in memory, on disk, or recomputed per panel
/// (`ferric_tensors::store::Panels`), read in whole panels of
/// `panel_rows` rows.
///
/// `Panels(rows, cols, producer, residency="memory", panel_rows=None,
/// what="panels")`: `producer(r0, panel)` fills the rows `[r0, r0 + n)`
/// (module docs: it runs with the GIL held, so it serializes). In memory and
/// on disk it runs once per panel here; recomputed, again on every read.
/// `Panels.from_array(a, ...)` stores an array instead (copied once).
/// Iterating yields `(r0, panel)` copies in order.
#[pyclass(unsendable)]
#[pyo3(name = "Panels")]
pub(super) struct PyPanels {
    // Drop order is field order: `inner` may borrow what `_keep` owns.
    pub(super) inner: Panels<'static>,
    pub(super) err: ErrSlot,
    pub(super) _keep: Vec<Box<dyn std::any::Any>>,
}

impl PyPanels {
    /// Wrap built panels (and whatever they borrow).
    pub(super) fn wrap(
        inner: Panels<'static>,
        err: ErrSlot,
        keep: Vec<Box<dyn std::any::Any>>,
    ) -> Self {
        Self {
            inner,
            err,
            _keep: keep,
        }
    }

    /// `f(r0, copy of the panel)` for every panel, in order.
    fn each(
        &mut self,
        f: &mut dyn FnMut(usize, ArrayView2<'_, f64>) -> PyResult<()>,
    ) -> PyResult<()> {
        let cb: ErrSlot = Rc::default();
        let r = self
            .inner
            .for_each_panel(|r0, v| f(r0, v).map_err(|e| park(&cb, e)));
        r.map_err(|e| {
            let parked = cb.borrow_mut().take();
            parked.unwrap_or_else(|| lift(&self.err, e))
        })
    }
}

#[pymethods]
impl PyPanels {
    #[new]
    #[pyo3(signature = (rows, cols, producer, residency=None, panel_rows=None, what="panels"))]
    fn new(
        rows: usize,
        cols: usize,
        producer: Py<PyAny>,
        residency: Option<&Bound<'_, PyAny>>,
        panel_rows: Option<usize>,
        what: &str,
    ) -> PyResult<Self> {
        let r = residency_arg(residency, panel_rows)?;
        let err: ErrSlot = Rc::default();
        let p = Panels::build(
            rows,
            cols,
            what,
            &r,
            py_producer(producer, cols, err.clone()),
        )
        .map_err(|e| lift(&err, e))?;
        Ok(Self::wrap(p, err, Vec::new()))
    }
    /// The `(rows, cols)` array `a` as panels at `residency` (copied once;
    /// recomputed panels are copied out of that copy on every read).
    #[staticmethod]
    #[pyo3(signature = (a, residency=None, panel_rows=None, what="panels"))]
    fn from_array(
        a: PyReadonlyArray2<'_, f64>,
        residency: Option<&Bound<'_, PyAny>>,
        panel_rows: Option<usize>,
        what: &str,
    ) -> PyResult<Self> {
        let r = residency_arg(residency, panel_rows)?;
        let a: Array2<f64> = a.as_array().to_owned();
        let (rows, cols) = a.dim();
        let p = Panels::build(rows, cols, what, &r, move |r0, mut out| {
            let rows = out.nrows();
            out.assign(&a.slice(s![r0..r0 + rows, ..]));
            Ok(())
        })
        .map_err(make_err)?;
        Ok(Self::wrap(p, Rc::default(), Vec::new()))
    }
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows()
    }
    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols()
    }
    #[getter]
    fn panel_rows(&self) -> usize {
        self.inner.panel_rows()
    }
    #[getter]
    fn npanels(&self) -> usize {
        self.inner.npanels()
    }
    /// `"memory"`, `"disk"` or `"recompute"`.
    #[getter]
    fn tier(&self) -> &'static str {
        tier_name(self.inner.tier())
    }
    fn __len__(&self) -> usize {
        self.inner.npanels()
    }
    /// `(r0, panel)` of panel `k` (a copy; random access).
    fn panel<'py>(
        &mut self,
        py: Python<'py>,
        k: usize,
    ) -> PyResult<(usize, Bound<'py, PyArray2<f64>>)> {
        let mut buf = Vec::new();
        self.inner
            .with_panel(k, &mut buf, |r0, v| (r0, PyArray2::from_array(py, &v)))
            .map_err(|e| lift(&self.err, e))
    }
    /// `f(r0, panel)` on panel `k`, returning what `f` returns.
    fn with_panel(&mut self, py: Python<'_>, k: usize, f: Bound<'_, PyAny>) -> PyResult<PyObject> {
        let mut buf = Vec::new();
        self.inner
            .with_panel(k, &mut buf, |r0, v| {
                f.call1((r0, PyArray2::from_array(py, &v)))
                    .map(|o| o.unbind())
            })
            .map_err(|e| lift(&self.err, e))?
    }
    /// `f(r0, panel)` for every panel in order: in memory read in place (the
    /// callback gets a copy), on disk with the next panel read ahead,
    /// recomputed by the producer.
    fn for_each_panel(&mut self, py: Python<'_>, f: Bound<'_, PyAny>) -> PyResult<()> {
        self.each(&mut |r0, v| f.call1((r0, PyArray2::from_array(py, &v))).map(|_| ()))
    }
    /// The whole `(rows, cols)` tensor (reads or regenerates every panel).
    // `&mut`: a recomputed panel runs its producer (Python name kept).
    #[allow(clippy::wrong_self_convention)]
    fn to_numpy<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut out = Array2::<f64>::zeros((self.inner.rows(), self.inner.cols()));
        self.each(&mut |r0, v| {
            out.slice_mut(s![r0..r0 + v.nrows(), ..]).assign(&v);
            Ok(())
        })?;
        Ok(PyArray2::from_owned_array(py, out))
    }
    fn __iter__(slf: Bound<'_, Self>) -> PyPanelsIter {
        PyPanelsIter {
            panels: slf.unbind(),
            k: 0,
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "Panels(rows={}, cols={}, panel_rows={}, tier={:?})",
            self.inner.rows(),
            self.inner.cols(),
            self.inner.panel_rows(),
            tier_name(self.inner.tier())
        )
    }
}

/// Iterator over a `Panels`' `(r0, panel)` pairs.
#[pyclass(unsendable)]
#[pyo3(name = "PanelsIter")]
pub(super) struct PyPanelsIter {
    panels: Py<PyPanels>,
    k: usize,
}

#[pymethods]
impl PyPanelsIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(usize, Bound<'py, PyArray2<f64>>)>> {
        let mut p = self.panels.bind(py).borrow_mut();
        if self.k >= p.inner.npanels() {
            return Ok(None);
        }
        let k = self.k;
        self.k += 1;
        p.panel(py, k).map(Some)
    }
}

/// A dense row-major `rows x cols` matrix in memory or in a scratch file
/// (`ferric_tensors::store::PanelStore`), written and read in whole rows.
/// A disk panel is byte-identical to the in-memory one. The recompute tier
/// has no store (use `Panels`).
#[pyclass]
#[pyo3(name = "PanelStore")]
pub(super) struct PyPanelStore {
    pub(super) inner: PanelStore,
}

/// `data` as a row-major slice: in place when C-contiguous, else copied in
/// logical order (`as_slice` alone also accepts Fortran order, whose memory
/// order is not the row order).
fn with_slice<R>(data: &PyReadonlyArrayDyn<'_, f64>, f: impl FnOnce(&[f64]) -> R) -> R {
    match data.as_slice() {
        Ok(s) if data.is_c_contiguous() => f(s),
        _ => {
            let v: Vec<f64> = data.as_array().iter().copied().collect();
            f(&v)
        }
    }
}

#[pymethods]
impl PyPanelStore {
    #[new]
    #[pyo3(signature = (rows, cols, residency=None, panel_rows=None, what="store"))]
    fn new(
        rows: usize,
        cols: usize,
        residency: Option<&Bound<'_, PyAny>>,
        panel_rows: Option<usize>,
        what: &str,
    ) -> PyResult<Self> {
        let r = residency_arg(residency, panel_rows)?;
        Ok(Self {
            inner: PanelStore::new(rows, cols, what, &r).map_err(make_err)?,
        })
    }
    /// An in-memory store holding a copy of `a` `(rows, cols)`.
    #[staticmethod]
    #[pyo3(signature = (a, panel_rows=1, what="store"))]
    fn from_array(a: PyReadonlyArray2<'_, f64>, panel_rows: usize, what: &str) -> PyResult<Self> {
        let (rows, cols) = a.as_array().dim();
        let v: Vec<f64> = a.as_array().iter().copied().collect();
        Ok(Self {
            inner: PanelStore::from_vec(rows, cols, panel_rows, what, v).map_err(make_err)?,
        })
    }
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows()
    }
    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols()
    }
    #[getter]
    fn panel_rows(&self) -> usize {
        self.inner.panel_rows()
    }
    #[getter]
    fn tier(&self) -> &'static str {
        tier_name(self.inner.tier())
    }
    #[getter]
    fn what(&self) -> String {
        self.inner.what().to_string()
    }
    /// Write whole rows starting at `r0`; `data` is `(n, cols)` or flat
    /// `n * cols` (read in place when C-contiguous).
    fn write_rows(&mut self, r0: usize, data: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        with_slice(&data, |s| self.inner.write_rows(r0, s)).map_err(make_err)
    }
    /// End a write phase (flush and drop the page cache on disk).
    fn finish_writes(&mut self) -> PyResult<()> {
        self.inner.finish_writes().map_err(make_err)
    }
    /// Rows `[r0, r0 + n)` as a `(n, cols)` copy.
    fn read_rows<'py>(
        &self,
        py: Python<'py>,
        r0: usize,
        n: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut out = Array2::<f64>::zeros((n, self.inner.cols()));
        let s = out.as_slice_mut().expect("fresh array is contiguous");
        self.inner.read_rows(r0, s).map_err(make_err)?;
        Ok(PyArray2::from_owned_array(py, out))
    }
    /// Read-modify-write of rows `[r0, r0 + n)`: `f(panel)` edits the
    /// `(n, cols)` copy in place or returns a replacement; it is written back.
    fn update_rows(
        &mut self,
        py: Python<'_>,
        r0: usize,
        n: usize,
        f: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mut buf = Vec::new();
        let slot: ErrSlot = Rc::default();
        self.inner
            .update_rows(r0, n, &mut buf, |mut p| {
                let res = (|| -> PyResult<()> {
                    let arr = PyArray2::from_array(py, &p);
                    let ret = f.call1((arr.clone(),))?;
                    let src = if ret.is_none() {
                        arr.readonly()
                    } else {
                        ret.extract::<PyReadonlyArray2<f64>>()?
                    };
                    if src.as_array().dim() != p.dim() {
                        return Err(crate::errors::input_err(format!(
                            "update_rows: got shape {:?} for rows of {:?}",
                            src.as_array().dim(),
                            p.dim()
                        )));
                    }
                    p.assign(&src.as_array());
                    Ok(())
                })();
                if let Err(e) = res {
                    *slot.borrow_mut() = Some(e);
                }
            })
            .map_err(make_err)?;
        let parked = slot.borrow_mut().take();
        match parked {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
    /// `f(r0, panel)` for every panel of `panel_rows` rows in order (copies;
    /// on disk the next panel is read ahead).
    fn for_each_panel(&self, py: Python<'_>, f: Bound<'_, PyAny>) -> PyResult<()> {
        let cb: ErrSlot = Rc::default();
        self.inner
            .for_each_panel(|r0, v| {
                f.call1((r0, PyArray2::from_array(py, &v)))
                    .map(|_| ())
                    .map_err(|e| park(&cb, e))
            })
            .map_err(|e| lift(&cb, e))
    }
    /// The whole matrix, a `(rows, cols)` copy.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let v = self.inner.to_vec().map_err(make_err)?;
        let a =
            Array2::from_shape_vec((self.inner.rows(), self.inner.cols()), v).map_err(make_err)?;
        Ok(PyArray2::from_owned_array(py, a))
    }
    fn __repr__(&self) -> String {
        format!(
            "PanelStore({:?}, rows={}, cols={}, panel_rows={}, tier={:?})",
            self.inner.what(),
            self.inner.rows(),
            self.inner.cols(),
            self.inner.panel_rows(),
            tier_name(self.inner.tier())
        )
    }
}

/// A ring of `cap` vectors of length `dim` in memory or on scratch disk
/// (`ferric_tensors::store::VecHistory`), the subspace of DIIS, GMRES and
/// Davidson. `dots_with` and `combine` stream the history once each and
/// give the same bits on either tier.
#[pyclass]
#[pyo3(name = "VecHistory")]
pub(super) struct PyVecHistory {
    inner: VecHistory,
}

fn vec_of<'a>(v: &'a PyReadonlyArray1<'_, f64>) -> std::borrow::Cow<'a, [f64]> {
    match v.as_slice() {
        Ok(s) => std::borrow::Cow::Borrowed(s),
        Err(_) => std::borrow::Cow::Owned(v.as_array().to_vec()),
    }
}

#[pymethods]
impl PyVecHistory {
    #[new]
    #[pyo3(signature = (cap, dim, tier="memory", what="history"))]
    fn new(cap: usize, dim: usize, tier: &str, what: &str) -> PyResult<Self> {
        Ok(Self {
            inner: VecHistory::new(cap, dim, what, parse_tier(tier)?).map_err(make_err)?,
        })
    }
    /// f64 a history of `cap` vectors of `dim` holds (its plan charge).
    #[staticmethod]
    fn capacity_elems(cap: usize, dim: usize) -> usize {
        VecHistory::capacity_elems(cap, dim)
    }
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }
    #[getter]
    fn tier(&self) -> &'static str {
        tier_name(self.inner.tier())
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    /// Forget every entry (storage is kept).
    fn clear(&mut self) {
        self.inner.clear();
    }
    /// Physical slots of the live entries, oldest first.
    fn logical_order(&self) -> Vec<usize> {
        self.inner.logical_order()
    }
    /// Slot of the newest entry (`IndexError`-class error when empty).
    fn last_slot(&self) -> PyResult<usize> {
        if self.inner.is_empty() {
            return Err(crate::errors::input_err("VecHistory is empty"));
        }
        Ok(self.inner.last_slot())
    }
    /// Store a copy of `v`, evicting the oldest at capacity; returns its slot.
    fn push(&mut self, v: PyReadonlyArray1<'_, f64>) -> PyResult<usize> {
        self.inner.push(&vec_of(&v)).map_err(make_err)
    }
    /// Entry `slot` (a copy).
    fn read<'py>(&self, py: Python<'py>, slot: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.check_slot(slot)?;
        let mut out = vec![0.0; self.inner.dim()];
        self.inner.read(slot, &mut out).map_err(make_err)?;
        Ok(PyArray1::from_vec(py, out))
    }
    /// `<entry slot, v>`.
    fn dot_with(&self, slot: usize, v: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        self.check_slot(slot)?;
        self.inner.dot_with(slot, &vec_of(&v)).map_err(make_err)
    }
    /// `<entry s, v>` for every `s` in `slots`.
    fn dots_with(
        &self,
        py: Python<'_>,
        slots: Vec<usize>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Vec<f64>> {
        for &s in &slots {
            self.check_slot(s)?;
        }
        let v = vec_of(&v);
        let h = &self.inner;
        py.allow_threads(|| h.dots_with(&slots, &v))
            .map_err(make_err)
    }
    /// `sum_i c[i] * entry(slots[i])`, accumulated in slot order from zero.
    fn combine<'py>(
        &self,
        py: Python<'py>,
        c: Vec<f64>,
        slots: Vec<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if c.len() != slots.len() {
            return Err(crate::errors::input_err(format!(
                "combine: {} coefficients for {} slots",
                c.len(),
                slots.len()
            )));
        }
        for &s in &slots {
            self.check_slot(s)?;
        }
        let mut out = vec![0.0; self.inner.dim()];
        let h = &self.inner;
        py.allow_threads(|| h.combine(&c, &slots, &mut out))
            .map_err(make_err)?;
        Ok(PyArray1::from_vec(py, out))
    }
    /// The rows of `x`, each less its projection on the entries:
    /// `x - (x @ V.T) @ V`, one block Gram-Schmidt pass by GEMMs over panels
    /// of `panel` entries.
    fn project_out<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
        panel: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        if x.ncols() != self.inner.dim() {
            return Err(crate::errors::input_err(format!(
                "project_out: rows of {} for a history of {}",
                x.ncols(),
                self.inner.dim()
            )));
        }
        let mut out: Vec<f64> = x.iter().copied().collect();
        let h = &self.inner;
        py.allow_threads(|| h.project_out(panel, &mut out))
            .map_err(make_err)?;
        let out = ndarray::Array2::from_shape_vec(x.dim(), out).expect("the shape of x");
        Ok(PyArray2::from_owned_array(py, out))
    }
    fn __repr__(&self) -> String {
        format!(
            "VecHistory(cap={}, dim={}, len={}, tier={:?})",
            self.inner.capacity(),
            self.inner.dim(),
            self.inner.len(),
            tier_name(self.inner.tier())
        )
    }
}

impl PyVecHistory {
    fn check_slot(&self, slot: usize) -> PyResult<()> {
        if slot >= self.inner.capacity() {
            return Err(crate::errors::input_err(format!(
                "slot {slot} out of range (capacity {})",
                self.inner.capacity()
            )));
        }
        Ok(())
    }
}

/// Register the store classes and `decide_all`.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyResidency>()?;
    m.add_class::<PyStoreWant>()?;
    m.add_class::<PyPanels>()?;
    m.add_class::<PyPanelStore>()?;
    m.add_class::<PyVecHistory>()?;
    m.add_function(wrap_pyfunction!(decide_all, m)?)
}
