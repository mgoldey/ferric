//! Block sparsity of the tensor store (`ferric_tensors::store`): `Tiling`,
//! `TileMap` and `SparsePanels`, a tensor that stores only its kept tiles in
//! memory, on scratch disk, or recomputed.
//!
//! Tiles are an index, never a criterion: a map is built from element (or tile)
//! bounds with the shell-pair keep rule (`bound > thresh`; `thresh <= 0` keeps
//! all), and a tile goes only when the rule drops everything in it.

use super::make_err;
use super::store::{residency_arg, tier_name, PyStoreWant};
use crate::errors::input_err;
use ferric_core::FerricError;
use ferric_integrals::shell_pairs::PairCut;
use ferric_tensors::store::{
    PanelRuns, PanelRunsMut, RowExtents, SparsePanels, StoreWant, TileMap, Tiling,
};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Contiguous index ranges covering 0..n of one axis.
#[pyclass(frozen, eq, from_py_object)]
#[pyo3(name = "Tiling")]
#[derive(Clone, PartialEq)]
pub(super) struct PyTiling {
    inner: Tiling,
}

#[pymethods]
impl PyTiling {
    /// Tiles of at most `width` indices. `offsets` (the first index of each
    /// shell or atom, ascending from 0) are never split; a unit wider than
    /// `width` is a tile alone.
    #[new]
    #[pyo3(signature = (n, width, offsets=None))]
    fn new(n: usize, width: usize, offsets: Option<Vec<usize>>) -> PyResult<Self> {
        if width == 0 {
            return Err(input_err("Tiling: width must be at least 1"));
        }
        let inner = match offsets {
            None => Tiling::uniform(n, width),
            Some(o) => Tiling::aligned(n, width, &o).map_err(input_err)?,
        };
        Ok(Self { inner })
    }
    /// The tiling of the axis `[i][k]`, `k < inner`, flattened.
    fn scaled(&self, inner: usize) -> Self {
        Self {
            inner: self.inner.scaled(inner),
        }
    }
    /// Length of the axis.
    #[getter]
    fn n(&self) -> usize {
        self.inner.len()
    }
    /// The tile edges, from 0 to `n`.
    #[getter]
    fn edges(&self) -> Vec<usize> {
        self.inner.edges().to_vec()
    }
    /// The tile holding index `i`.
    fn tile_of(&self, i: usize) -> PyResult<usize> {
        if i >= self.inner.len() {
            return Err(input_err(format!(
                "index {i} out of range for an axis of {}",
                self.inner.len()
            )));
        }
        Ok(self.inner.tile_of(i))
    }
    /// Number of tiles.
    fn __len__(&self) -> usize {
        self.inner.ntiles()
    }
}

/// The kept tiles of a two-axis quantity, as column runs per row tile.
#[pyclass(frozen, eq, from_py_object)]
#[pyo3(name = "TileMap")]
#[derive(Clone, PartialEq)]
pub(super) struct PyTileMap {
    inner: Arc<TileMap>,
}

impl PyTileMap {
    fn wrap(map: TileMap) -> Self {
        Self {
            inner: Arc::new(map),
        }
    }

    fn check_row_tile(&self, rt: usize) -> PyResult<()> {
        let n = self.inner.rows().ntiles();
        if rt >= n {
            return Err(input_err(format!(
                "row tile {rt} out of range for {n} row tiles"
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PyTileMap {
    /// Keep the tiles that hold an element bound above `thresh` (`thresh <= 0`
    /// keeps all). `bounds` is `(rows.n, cols.n)`, one bound per element.
    #[new]
    fn new(
        rows: &PyTiling,
        cols: &PyTiling,
        bounds: PyReadonlyArray2<'_, f64>,
        thresh: f64,
    ) -> PyResult<Self> {
        let cut = PairCut::above(thresh, &[]);
        TileMap::from_element_bounds(
            rows.inner.clone(),
            cols.inner.clone(),
            bounds.as_array(),
            |q| cut.keeps(q),
        )
        .map(Self::wrap)
        .map_err(input_err)
    }
    /// The same rule on `bounds` `(len(rows), len(cols))` that already hold the
    /// largest element bound of each tile.
    #[staticmethod]
    fn from_tile_bounds(
        rows: &PyTiling,
        cols: &PyTiling,
        bounds: PyReadonlyArray2<'_, f64>,
        thresh: f64,
    ) -> PyResult<Self> {
        let b = bounds.as_array();
        let want = (rows.inner.ntiles(), cols.inner.ntiles());
        if b.dim() != want {
            return Err(input_err(format!(
                "tile bounds are {:?}, the tilings have {want:?} tiles",
                b.dim()
            )));
        }
        let cut = PairCut::above(thresh, &[]);
        Ok(Self::wrap(TileMap::from_bound(
            rows.inner.clone(),
            cols.inner.clone(),
            |q| cut.keeps(q),
            |rt, ct| b[(rt, ct)],
        )))
    }
    /// Every tile kept.
    #[staticmethod]
    fn dense(rows: &PyTiling, cols: &PyTiling) -> Self {
        Self::wrap(TileMap::dense(rows.inner.clone(), cols.inner.clone()))
    }
    #[getter]
    fn rows(&self) -> PyTiling {
        PyTiling {
            inner: self.inner.rows().clone(),
        }
    }
    #[getter]
    fn cols(&self) -> PyTiling {
        PyTiling {
            inner: self.inner.cols().clone(),
        }
    }
    /// Half-open `(start, end)` column runs of row tile `rt`, ascending.
    fn col_runs(&self, rt: usize) -> PyResult<Vec<(usize, usize)>> {
        self.check_row_tile(rt)?;
        Ok(self
            .inner
            .col_runs(rt)
            .iter()
            .map(|r| (r.cols.start, r.cols.end))
            .collect())
    }
    /// The bound of tile `(rt, ct)`, or None if it is dropped.
    fn bound(&self, rt: usize, ct: usize) -> PyResult<Option<f64>> {
        self.check_row_tile(rt)?;
        Ok(self.inner.bound(rt, ct))
    }
    /// Kept elements.
    #[getter]
    fn kept_elems(&self) -> usize {
        self.inner.kept_elems()
    }
    /// Kept over all elements.
    #[getter]
    fn kept_fraction(&self) -> f64 {
        self.inner.kept_fraction()
    }
}

/// Where a producer parks a Python exception while the store unwinds, so the
/// original is re-raised. `Send + Sync`, as a kept producer must be.
type Parked = Arc<Mutex<Option<PyErr>>>;

/// The parked exception if there is one, else `e` converted.
fn lift(parked: &Parked, e: FerricError) -> PyErr {
    let py = parked.lock().ok().and_then(|mut p| p.take());
    py.unwrap_or_else(|| make_err(e))
}

/// Fill every run of `panel` with `producer(r0, r1, c0, c1)`.
fn fill_runs(producer: &Py<PyAny>, panel: PanelRunsMut<'_>) -> PyResult<()> {
    Python::attach(|py| {
        for mut run in panel.into_runs() {
            let (r, c) = (&run.rows, &run.cols);
            let obj = producer.call1(py, (r.start, r.end, c.start, c.end))?;
            let arr: PyReadonlyArray2<'_, f64> = obj.bind(py).extract()?;
            let v = arr.as_array();
            if v.dim() != run.data.dim() {
                return Err(input_err(format!(
                    "SparsePanels producer returned shape {:?} for rows {r:?}, columns {c:?}: \
                     expected {:?}",
                    v.dim(),
                    run.data.dim()
                )));
            }
            run.data.assign(&v);
        }
        Ok(())
    })
}

/// `(r0, r1, c0, c1, data)` of one run.
type PyRun<'py> = (usize, usize, usize, usize, Bound<'py, PyArray2<f64>>);

fn runs_out<'py>(py: Python<'py>, p: &PanelRuns<'_>) -> Vec<PyRun<'py>> {
    p.runs()
        .into_iter()
        .map(|r| {
            (
                r.rows.start,
                r.rows.end,
                r.cols.start,
                r.cols.end,
                PyArray2::from_array(py, &r.data),
            )
        })
        .collect()
}

/// A tensor `[row][k][column]`, `k < inner`, that stores only the tiles `map`
/// keeps, in memory, on scratch disk, or recomputed per panel of rows.
///
/// `producer(r0, r1, c0, c1)` returns the `((r1 - r0) * inner, c1 - c0)` array
/// of one run. It is never asked for a dropped tile. It must be deterministic.
#[pyclass]
#[pyo3(name = "SparsePanels")]
pub(super) struct PySparsePanels {
    inner: SparsePanels<'static>,
    parked: Parked,
}

#[pymethods]
impl PySparsePanels {
    #[new]
    #[pyo3(signature = (map, producer, inner=1, residency=None, panel_rows=None))]
    fn new(
        map: &PyTileMap,
        producer: Py<PyAny>,
        inner: usize,
        residency: Option<&Bound<'_, PyAny>>,
        panel_rows: Option<usize>,
    ) -> PyResult<Self> {
        let r = residency_arg(residency, panel_rows)?;
        let ext = Arc::new(RowExtents::new(map.inner.clone(), inner));
        let parked = Parked::default();
        let slot = parked.clone();
        let inner = SparsePanels::build(ext, "python SparsePanels", &r, move |panel| {
            fill_runs(&producer, panel).map_err(|e| {
                let msg = format!("SparsePanels producer: {e}");
                if let Ok(mut p) = slot.lock() {
                    *p = Some(e);
                }
                FerricError::General(msg)
            })
        })
        .map_err(|e| lift(&parked, e))?;
        Ok(Self { inner, parked })
    }
    /// The `StoreWant` of such a tensor, for `decide_all`: only the kept tiles
    /// are charged.
    #[staticmethod]
    #[pyo3(signature = (label, map, inner=1, panel_rows=1, *, recomputable=true))]
    fn want(
        label: &str,
        map: &PyTileMap,
        inner: usize,
        panel_rows: usize,
        recomputable: bool,
    ) -> PyStoreWant {
        let ext = Arc::new(RowExtents::new(map.inner.clone(), inner));
        let mut w = StoreWant::sparse(label, ext, panel_rows);
        w.recomputable = recomputable;
        PyStoreWant { inner: w }
    }
    /// Stored elements.
    #[getter]
    fn total(&self) -> usize {
        self.inner.extents().total()
    }
    /// Rows per panel.
    #[getter]
    fn panel_rows(&self) -> usize {
        self.inner.panel_rows()
    }
    /// The panels that keep something: the only ones produced and read.
    #[getter]
    fn kept_panels(&self) -> Vec<usize> {
        self.inner.kept_panels().to_vec()
    }
    /// `"memory"`, `"disk"` or `"recompute"`.
    #[getter]
    fn tier(&self) -> &'static str {
        tier_name(self.inner.tier())
    }
    /// Number of panels, the empty ones included.
    fn __len__(&self) -> usize {
        self.inner.npanels()
    }
    /// The runs `(r0, r1, c0, c1, data)` of panel `k` (copies).
    fn panel<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Vec<PyRun<'py>>> {
        if k >= self.inner.npanels() {
            return Err(input_err(format!(
                "panel {k} out of range for {} panels",
                self.inner.npanels()
            )));
        }
        self.inner
            .with_panel(k, &mut Vec::new(), |p| runs_out(py, &p))
            .map_err(|e| lift(&self.parked, e))
    }
    /// The runs of every kept panel, in order, one list per panel.
    fn panels<'py>(&self, py: Python<'py>) -> PyResult<Vec<Vec<PyRun<'py>>>> {
        let mut out = Vec::new();
        self.inner
            .for_each_panel(|p| {
                out.push(runs_out(py, &p));
                Ok(())
            })
            .map_err(|e| lift(&self.parked, e))?;
        Ok(out)
    }
    /// The dense `(rows, inner * columns)` tensor, dropped tiles zero.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let a = self.inner.to_dense().map_err(|e| lift(&self.parked, e))?;
        Ok(PyArray2::from_owned_array(py, a))
    }
}

/// Register the block-sparsity classes.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTiling>()?;
    m.add_class::<PyTileMap>()?;
    m.add_class::<PySparsePanels>()
}
