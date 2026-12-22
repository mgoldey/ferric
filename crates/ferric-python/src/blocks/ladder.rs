//! The RI particle–particle ladder and the panel GEMMs as prototyping
//! blocks (`ferric_tensors::contract::ladder`, `ferric_tensors::contract::panels`).
//!
//! `ri_ladder` is the bare ladder `Z_ijab = sum_cd (ac|bd) tau_ijcd` on numpy
//! `B_vv` and `tau` (both copied in once: the Rust entry takes owned
//! tensors); `ri_ladder_panels` is the same contraction with `B_vv` read as
//! `Panels` (memory, disk or recomputed), accumulating into `out` in place;
//! `PackedLadder` keeps it packed (in memory or on disk) and unpacks any run
//! of `(i, j)` slabs.
//! `aux_panels_tgemm_acc` and `row_panels_gemm_acc` read a panelled operand
//! and accumulate into a numpy `out` in place (no copy of `out`).

use super::make_err;
use super::store::{lift, parse_tier, py_producer, tier_name, ErrSlot, PyPanelStore, PyPanels};
use ferric_tensors::contract::{ladder as pl, panels as cp};
use ferric_tensors::store::PanelStore;
use ndarray::{Array2, ArrayViewMut2, Ix4};
use numpy::{
    PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

/// `(no, nv)` of a `(no, no, nv, nv)` tau, or a `ValueError`.
pub(super) fn tau_dims(shape: &[usize]) -> PyResult<(usize, usize)> {
    match *shape {
        [no, no2, nv, nv2] if no == no2 && nv == nv2 => Ok((no, nv)),
        _ => Err(crate::errors::input_err(format!(
            "tau has shape {shape:?}, expected (no, no, nv, nv)"
        ))),
    }
}

/// The packed `(tau+, tau-)` of a `(no, no, nv, nv)` tau.
pub(super) fn packed_taus(
    tau: &PyReadonlyArray4<'_, f64>,
    (no, nv): (usize, usize),
) -> PyResult<(Array2<f64>, Array2<f64>)> {
    let t: Vec<f64> = tau.as_array().iter().copied().collect();
    let store =
        PanelStore::from_vec(no * no, nv * nv, (no * no).max(1), "tau", t).map_err(make_err)?;
    pl::pack_tau_store(&store, no, nv).map_err(make_err)
}

/// The bare RI particle–particle ladder `Z_ijab = sum_cd (ac|bd) tau_ijcd`,
/// `(ac|bd) = sum_P B[P,a,c] B[P,b,d]`, from `b_vv` `(naux, nv, nv)` and
/// `tau` `(no, no, nv, nv)` (`ferric_tensors::contract::ladder::ri_ladder_contract_bare`).
///
/// `tau` must have the pair symmetry `tau_ijcd = tau_jidc`: only `i <= j`
/// is read, so the result is the ladder of the pair-symmetrized tau. `W`
/// is rebuilt in pair-packed `a` blocks of width `blk` (scratch about
/// `blk * nv^3` f64; see `ri_ladder_scratch_elems`).
#[pyfunction]
#[pyo3(signature = (b_vv, tau, blk=16))]
pub(super) fn ri_ladder<'py>(
    py: Python<'py>,
    b_vv: PyReadonlyArray3<'py, f64>,
    tau: PyReadonlyArray4<'py, f64>,
    blk: usize,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let (no, nv) = tau_dims(tau.shape())?;
    let bs = b_vv.shape();
    if bs[1] != nv || bs[2] != nv {
        return Err(crate::errors::input_err(format!(
            "b_vv has shape {bs:?}, expected (naux, {nv}, {nv})"
        )));
    }
    let b = b_vv.as_array().to_owned().into_dyn();
    let t = tau.as_array().to_owned().into_dyn();
    let z = py
        .allow_threads(|| pl::ri_ladder_contract_bare(&b, &t, blk.max(1)))
        .map_err(make_err)?;
    let z = z.into_dimensionality::<Ix4>().map_err(make_err)?;
    debug_assert_eq!(z.dim(), (no, no, nv, nv));
    Ok(PyArray4::from_owned_array(py, z))
}

/// `ri_ladder` with `b_vv` as `Panels` of shape `(naux, nv*nv)` (rows `P`,
/// columns `c*nv + d`), read one aux panel at a time per `a` block
/// (`ferric_tensors::contract::ladder::ri_ladder_bare_store_into`). The ladder is
/// ADDED into `out` (`(no, no, nv, nv)`, C-contiguous, updated in place),
/// or into a new zero array; returns `out`. With one aux panel every element
/// is the sum `ri_ladder` forms, to roundoff; narrower panels k-block the
/// sum over P. The bits are the same on every tier. A Python producer behind
/// `b_vv` runs once per panel per block.
///
/// `rows` gives the block as packed pairs `(a, b >= a)` instead of an `a`
/// width (`ferric_tensors::contract::ladder::ri_ladder_store_rows_into`; `blk` is
/// then ignored): `b_vv` is read `ceil(nv*(nv+1)/2 / rows)` times.
#[pyfunction]
#[pyo3(signature = (b_vv, tau, blk=16, out=None, rows=None))]
pub(super) fn ri_ladder_panels<'py>(
    py: Python<'py>,
    mut b_vv: PyRefMut<'py, PyPanels>,
    tau: PyReadonlyArray4<'py, f64>,
    blk: usize,
    out: Option<Bound<'py, PyArray4<f64>>>,
    rows: Option<usize>,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let (no, nv) = tau_dims(tau.shape())?;
    let (tp, tm) = packed_taus(&tau, (no, nv))?;
    let out = match out {
        Some(o) => {
            if o.shape() != [no, no, nv, nv] {
                return Err(crate::errors::input_err(format!(
                    "out has shape {:?}, expected ({no}, {no}, {nv}, {nv})",
                    o.shape()
                )));
            }
            o
        }
        None => PyArray4::<f64>::zeros(py, [no, no, nv, nv], false),
    };
    if !out.is_c_contiguous() {
        return Err(crate::errors::input_err("out must be C-contiguous"));
    }
    {
        let mut rw = out.readwrite();
        let slice = rw
            .as_slice_mut()
            .map_err(|_| crate::errors::input_err("out must be C-contiguous"))?;
        let p = &mut *b_vv;
        let (dims, taus) = ((no, nv), (&tp, &tm));
        match rows {
            Some(n) => pl::ri_ladder_store_rows_into(&mut p.inner, dims, taus, n.max(1), slice),
            None => pl::ri_ladder_bare_store_into(&mut p.inner, dims, taus, blk.max(1), slice),
        }
        .map_err(|e| lift(&p.err, e))?;
    }
    Ok(out)
}

/// f64 of scratch `ri_ladder_panels` holds at `a`-block width `blk`: the
/// `W` panel, the per-block `Z+ | Z-` rows, the per-job packing rows
/// (`ladder_block_elems`) and the packed `tau+ / tau-` (beside `b_vv`'s panels and `out`). For sizing `blk` under a
/// `MemoryPlan` (e.g. with `widest_fitting`).
#[pyfunction]
pub(super) fn ri_ladder_scratch_elems(no: usize, nv: usize, blk: usize) -> usize {
    let rows = pl::ri_panel_elems(nv, blk) / (nv * nv).max(1);
    pl::ladder_block_elems((no, nv), rows).saturating_add(pl::packed_tau_elems(no, nv))
}

/// The bare RI ladder of closed-shell CCSD, `sum_cd (ac|bd) tau_ijcd`
/// (`ferric_tensors::contract::ladder::ri_ladder_undressed_into`): `b_vv` is a `PanelStore`
/// `(naux, nv*nv)`, `blk` the `a`-block width. Returns
/// `start` (`(no, no, nv, nv)`, default zero, not modified) plus the ladder.
/// The t1 terms of the CCSD ladder are not in it.
#[pyfunction]
#[pyo3(signature = (b_vv, tau, blk=16, start=None))]
pub(super) fn ri_ladder_undressed<'py>(
    py: Python<'py>,
    b_vv: PyRef<'py, PyPanelStore>,
    tau: PyReadonlyArray4<'py, f64>,
    blk: usize,
    start: Option<PyReadonlyArray4<'py, f64>>,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let (no, nv) = tau_dims(tau.shape())?;
    let owned = |a: ndarray::ArrayView4<'_, f64>| a.as_standard_layout().into_owned().into_dyn();
    let t = owned(tau.as_array());
    let mut z = match &start {
        Some(o) if o.shape() != [no, no, nv, nv] => {
            return Err(crate::errors::input_err(format!(
                "start has shape {:?}, expected ({no}, {no}, {nv}, {nv})",
                o.shape()
            )))
        }
        Some(o) => owned(o.as_array()),
        None => ndarray::ArrayD::zeros(ndarray::IxDyn(&[no, no, nv, nv])),
    };
    let store = &b_vv.inner;
    py.allow_threads(|| {
        ferric_tensors::contract::ladder::ri_ladder_undressed_into(store, &t, blk.max(1), &mut z)
    })
    .map_err(make_err)?;
    let z = z.into_dimensionality::<Ix4>().map_err(make_err)?;
    Ok(PyArray4::from_owned_array(py, z))
}

/// f64 `ri_ladder_undressed` holds at `a`-block width `blk`, its `tau` copy
/// included (`ferric_tensors::contract::ladder::ri_ladder_undressed_scratch_elems`).
#[pyfunction]
pub(super) fn ri_ladder_undressed_scratch_elems(no: usize, nv: usize, blk: usize) -> usize {
    ferric_tensors::contract::ladder::ri_ladder_undressed_scratch_elems(no, nv, blk)
}

/// f64 of the scratch one store-ladder block of `rows` packed pairs
/// `(a, b >= a)` holds: the `W` panel, its `Z+ | Z-` rows and the per-job
/// packing rows (`ferric_tensors::contract::ladder::ladder_block_elems`). The packed
/// `tau` is not in it.
#[pyfunction]
pub(super) fn ladder_block_elems(no: usize, nv: usize, rows: usize) -> usize {
    pl::ladder_block_elems((no, nv), rows)
}

/// The bare RI particle-particle ladder of `ri_ladder_panels` kept packed
/// (`ferric_tensors::contract::ladder::PackedLadder`): `Z+` and `Z-` over the pairs
/// `(a, b >= a)`, `nv*(nv+1)/2 * no^2` f64, half of what it unpacks to, in
/// memory or on scratch disk. `add_into` adds any run of `(i, j)` slabs, so a
/// residual formed a panel at a time needs no second `no^2 nv^2` tensor.
#[pyclass(frozen)]
#[pyo3(name = "PackedLadder")]
pub(super) struct PyPackedLadder {
    inner: pl::PackedLadder,
    dims: (usize, usize),
    tier: &'static str,
}

#[pymethods]
impl PyPackedLadder {
    /// Build from `b_vv` `Panels` `(naux, nv*nv)` and `tau`
    /// `(no, no, nv, nv)` in blocks of `rows` packed pairs (default: all),
    /// stored at `tier` (`"memory"` or `"disk"`).
    #[new]
    #[pyo3(signature = (b_vv, tau, rows=None, tier="memory", what="pp ladder"))]
    fn new(
        mut b_vv: PyRefMut<'_, PyPanels>,
        tau: PyReadonlyArray4<'_, f64>,
        rows: Option<usize>,
        tier: &str,
        what: &str,
    ) -> PyResult<Self> {
        let dims = tau_dims(tau.shape())?;
        let taus = packed_taus(&tau, dims)?;
        let tier = parse_tier(tier)?;
        let rows = rows.unwrap_or(usize::MAX).max(1);
        let p = &mut *b_vv;
        let inner =
            pl::PackedLadder::build(&mut p.inner, dims, (&taus.0, &taus.1), rows, (tier, what))
                .map_err(|e| lift(&p.err, e))?;
        Ok(Self {
            inner,
            dims,
            tier: tier_name(tier),
        })
    }
    #[getter]
    fn no(&self) -> usize {
        self.dims.0
    }
    #[getter]
    fn nv(&self) -> usize {
        self.dims.1
    }
    /// `"memory"` or `"disk"`.
    #[getter]
    fn tier(&self) -> &'static str {
        self.tier
    }
    /// Rows of `Z+-` per panel read back at `nv` virtuals.
    #[staticmethod]
    fn panel_rows(nv: usize) -> usize {
        pl::PackedLadder::panel_rows(nv)
    }
    /// Add the `(a, b)` slabs of the pairs `ij = i*no + j` from `ij0` on into
    /// `out` `(n, nv, nv)` (C-contiguous, updated in place).
    #[pyo3(signature = (out, ij0=0))]
    fn add_into(&self, py: Python<'_>, out: Bound<'_, PyArray3<f64>>, ij0: usize) -> PyResult<()> {
        let nv = self.dims.1;
        if out.shape()[1..] != [nv, nv] || !out.is_c_contiguous() {
            return Err(crate::errors::input_err(format!(
                "out has shape {:?}, expected a C-contiguous (n, {nv}, {nv})",
                out.shape()
            )));
        }
        let mut rw = out.readwrite();
        let slice = rw
            .as_slice_mut()
            .map_err(|_| crate::errors::input_err("out must be C-contiguous"))?;
        py.allow_threads(|| self.inner.add_into(ij0, slice))
            .map_err(make_err)
    }
    fn __repr__(&self) -> String {
        let (no, nv) = self.dims;
        format!("PackedLadder(no={no}, nv={nv}, tier={:?})", self.tier)
    }
}

/// `out += lhs^T @ B` with `lhs` `(naux, m)` and `B` `Panels` `(naux, n)`
/// read one aux panel at a time and summed in blocks of 128 rows, so panels of
/// whole blocks give the same bits at any width
/// (`ferric_tensors::contract::panels::aux_panels_tgemm_acc`). `out` `(m, n)` is
/// updated in place.
#[pyfunction]
pub(super) fn aux_panels_tgemm_acc(
    lhs: PyReadonlyArray2<'_, f64>,
    mut b: PyRefMut<'_, PyPanels>,
    mut out: PyReadwriteArray2<'_, f64>,
) -> PyResult<()> {
    let p = &mut *b;
    let mut o = out.as_array_mut();
    cp::aux_panels_tgemm_acc(lhs.as_array(), &mut p.inner, &mut o).map_err(|e| lift(&p.err, e))
}

/// `out += W @ T` with `W` `(m, rows)` and `T` a `PanelStore` `(rows, n)`
/// read in its panels and summed as in `aux_panels_tgemm_acc`
/// (`ferric_tensors::contract::panels::row_panels_gemm_acc`).
/// `out` `(m, n)` is updated in place; the GIL is released.
#[pyfunction]
pub(super) fn row_panels_gemm_acc(
    py: Python<'_>,
    w: PyReadonlyArray2<'_, f64>,
    t: PyRef<'_, PyPanelStore>,
    mut out: PyReadwriteArray2<'_, f64>,
) -> PyResult<()> {
    let w = w.as_array();
    let mut o = out.as_array_mut();
    let store = &t.inner;
    py.allow_threads(|| cp::row_panels_gemm_acc(w, store, &mut o))
        .map_err(make_err)
}

/// Form the rows `r0 .. r0 + n` of a `PanelStore` that is still zero there
/// (`ferric_tensors::contract::panels::form_rows`): `producer(r0, panel)` gets the
/// `(n, cols)` panel zeroed and fills it in place (or returns an array of
/// that shape); the rows are then written, and flushed on disk. Nothing is
/// read back.
#[pyfunction]
pub(super) fn form_rows(
    mut store: PyRefMut<'_, PyPanelStore>,
    r0: usize,
    n: usize,
    producer: Py<PyAny>,
) -> PyResult<()> {
    let t = &mut store.inner;
    if n > t.rows() || r0 > t.rows() - n {
        return Err(crate::errors::input_err(format!(
            "rows {r0}..{r0}+{n} are not inside a store of {} rows",
            t.rows()
        )));
    }
    let cols = t.cols();
    let slot = ErrSlot::default();
    let mut produce = py_producer(producer, cols, slot.clone());
    cp::form_rows(t, (r0, n), &mut Vec::new(), |rows| {
        let panel = ArrayViewMut2::from_shape((n, cols), rows).expect("n whole rows");
        produce(r0, panel)
    })
    .map_err(|e| lift(&slot, e))
}

/// Register the ladder and panel-GEMM functions.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ri_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ladder_panels, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ladder_scratch_elems, m)?)?;
    m.add_function(wrap_pyfunction!(ladder_block_elems, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ladder_undressed, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ladder_undressed_scratch_elems, m)?)?;
    m.add_class::<PyPackedLadder>()?;
    m.add_function(wrap_pyfunction!(form_rows, m)?)?;
    m.add_function(wrap_pyfunction!(aux_panels_tgemm_acc, m)?)?;
    m.add_function(wrap_pyfunction!(row_panels_gemm_acc, m)?)
}
