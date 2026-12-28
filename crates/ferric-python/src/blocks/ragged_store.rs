//! `RaggedStore`: variable-length f64 rows (pair blocks, per-occupied
//! strips, domain panels) in memory, on scratch disk, or recomputed by a
//! producer, from [`ferric_tensors::store::RaggedStore`]. Every tier returns
//! the same bits for a row.
//!
//! A Python producer is a callable `producer(r) -> 1-D float array` of length
//! `lens[r]`; it must be deterministic. Under `tier="recompute"` it is kept and
//! called on every read (so a row read k times costs k producer calls).

use super::make_err;
use super::store::{parse_tier, tier_name};
use ferric_core::FerricError;
use ferric_tensors::store::RaggedStore;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// Call `producer(r)` and copy its 1-D float result into `out`.
fn call_producer(producer: &Py<PyAny>, r: usize, out: &mut [f64]) -> Result<(), FerricError> {
    Python::attach(|py| {
        let err = |e: PyErr| FerricError::General(format!("RaggedStore producer row {r}: {e}"));
        let obj = producer.call1(py, (r,)).map_err(err)?;
        let arr: PyReadonlyArray1<'_, f64> =
            obj.bind(py).extract().map_err(|e| err(PyErr::from(e)))?;
        let v = arr.as_array();
        if v.len() != out.len() {
            return Err(FerricError::General(format!(
                "RaggedStore producer row {r}: got {} values, the row holds {}",
                v.len(),
                out.len()
            )));
        }
        for (o, x) in out.iter_mut().zip(v.iter()) {
            *o = *x;
        }
        Ok(())
    })
}

/// Variable-length f64 rows in memory, on scratch disk, or recomputed.
///
/// `RaggedStore(lens, tier="memory", panel_rows=1)` is a zeroed, writable
/// store (memory or disk); `RaggedStore.build(lens, producer, ...)` fills it
/// from a producer (or keeps the producer, recomputed). `panels()` walks it in
/// runs of `panel_rows` rows, reading ahead on disk.
#[pyclass]
#[pyo3(name = "RaggedStore")]
pub(super) struct PyRaggedStore {
    inner: RaggedStore<'static>,
}

impl PyRaggedStore {
    fn check_row(&self, r: usize) -> PyResult<()> {
        if r >= self.inner.rows() {
            return Err(crate::errors::input_err(format!(
                "row {r} out of range for {} rows",
                self.inner.rows()
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PyRaggedStore {
    #[new]
    #[pyo3(signature = (lens, tier = "memory", panel_rows = 1))]
    fn new(lens: Vec<usize>, tier: &str, panel_rows: usize) -> PyResult<Self> {
        let tier = parse_tier(tier)?;
        let inner =
            RaggedStore::new(&lens, panel_rows, "python RaggedStore", tier).map_err(make_err)?;
        Ok(Self { inner })
    }

    /// A store whose row `r` is `producer(r)`: produced once now in memory or
    /// on disk, regenerated on every read when `tier="recompute"`.
    #[staticmethod]
    #[pyo3(signature = (lens, producer, tier = "memory", panel_rows = 1))]
    fn build(
        lens: Vec<usize>,
        producer: Py<PyAny>,
        tier: &str,
        panel_rows: usize,
    ) -> PyResult<Self> {
        let tier = parse_tier(tier)?;
        let inner = RaggedStore::build(
            &lens,
            panel_rows,
            "python RaggedStore",
            tier,
            move |r, out| call_producer(&producer, r, out),
        )
        .map_err(make_err)?;
        Ok(Self { inner })
    }

    /// Number of rows.
    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.rows()
    }
    /// Elements in every row.
    #[getter]
    fn total(&self) -> usize {
        self.inner.total()
    }
    /// Rows per panel of `panels()`.
    #[getter]
    fn panel_rows(&self) -> usize {
        self.inner.panel_rows()
    }
    /// `"memory"`, `"disk"` or `"recompute"`.
    #[getter]
    fn tier(&self) -> &'static str {
        tier_name(self.inner.tier())
    }
    /// Length of row `r`.
    fn row_len(&self, r: usize) -> PyResult<usize> {
        self.check_row(r)?;
        Ok(self.inner.row_len(r))
    }
    /// Write row `r` (not on a recomputed store).
    fn write_row(&mut self, r: usize, row: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        self.check_row(r)?;
        let v = row.as_array();
        let data: Vec<f64> = v.iter().copied().collect();
        self.inner.write_row(r, &data).map_err(make_err)
    }
    /// Write rows `[r0, r0 + n)`, packed as `rows` returns them: one write on
    /// disk (not on a recomputed store).
    fn write_rows(&mut self, r0: usize, n: usize, rows: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let data: Vec<f64> = rows.as_array().iter().copied().collect();
        self.inner.write_rows(r0, n, &data).map_err(make_err)
    }
    /// `(reads, writes)` made on the scratch file so far; `(0, 0)` off disk.
    #[getter]
    fn io_calls(&self) -> (u64, u64) {
        let c = self.inner.io_calls();
        (c.reads, c.writes)
    }
    /// Consecutive rows of `lens` packed into panels `(r0, r1)`: as many rows
    /// as fit `max_elems` elements, at least one.
    #[staticmethod]
    fn row_panels(lens: Vec<usize>, max_elems: usize) -> Vec<(usize, usize)> {
        ferric_tensors::store::row_panels(lens, max_elems)
    }
    /// End a write phase (flushes on disk; a no-op otherwise).
    fn finish_writes(&mut self) -> PyResult<()> {
        self.inner.finish_writes().map_err(make_err)
    }
    /// Row `r` as a new 1-D array.
    fn row<'py>(&self, py: Python<'py>, r: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.check_row(r)?;
        let v = self.inner.row_vec(r).map_err(make_err)?;
        Ok(PyArray1::from_vec(py, v))
    }
    /// Rows `[r0, r0 + n)` packed into one 1-D array.
    fn rows<'py>(
        &self,
        py: Python<'py>,
        r0: usize,
        n: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut buf = Vec::new();
        let v = self
            .inner
            .with_rows(r0, n, &mut buf, |v| v.to_vec())
            .map_err(make_err)?;
        Ok(PyArray1::from_vec(py, v))
    }
    /// `[(r0, n, packed rows)]` for every panel, in order.
    fn panels<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<(usize, usize, Bound<'py, PyArray1<f64>>)>> {
        let mut out = Vec::new();
        self.inner
            .for_each_panel(|r0, n, v| {
                out.push((r0, n, v.to_vec()));
                Ok(())
            })
            .map_err(make_err)?;
        Ok(out
            .into_iter()
            .map(|(r0, n, v)| (r0, n, PyArray1::from_vec(py, v)))
            .collect())
    }
    /// The packed rows of every span `(r0, r1)`, in the order asked for: one read
    /// each on disk, the next one ahead. Spans may skip, repeat and overlap.
    fn spans<'py>(
        &self,
        py: Python<'py>,
        spans: Vec<(usize, usize)>,
    ) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
        let mut out = Vec::with_capacity(spans.len());
        self.inner
            .for_each_span(&spans, true, |_, _, v| {
                out.push(v.to_vec());
                Ok(())
            })
            .map_err(make_err)?;
        Ok(out.into_iter().map(|v| PyArray1::from_vec(py, v)).collect())
    }
    /// Every row, packed, as one 1-D array.
    fn to_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(PyArray1::from_vec(
            py,
            self.inner.to_vec().map_err(make_err)?,
        ))
    }
    fn __len__(&self) -> usize {
        self.inner.rows()
    }
    fn __repr__(&self) -> String {
        format!(
            "RaggedStore(rows={}, total={}, tier={:?}, panel_rows={})",
            self.inner.rows(),
            self.inner.total(),
            tier_name(self.inner.tier()),
            self.inner.panel_rows()
        )
    }
}

/// Register `RaggedStore`.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRaggedStore>()
}
