//! The RI particle–particle ladder and the panel GEMMs as prototyping
//! blocks (`ferric_mp2::packed_ladder`, `ferric_mp2::panel_contract`).
//!
//! `ri_ladder` is the bare ladder `Z_ijab = sum_cd (ac|bd) tau_ijcd` on numpy
//! `B_vv` and `tau` (both copied in once: the Rust entry takes owned
//! tensors); `ri_ladder_panels` is the same contraction with `B_vv` read as
//! `Panels` (memory, disk or recomputed), accumulating into `out` in place.
//! `aux_panels_tgemm_acc` and `row_panels_gemm_acc` read a panelled operand
//! and accumulate into a numpy `out` in place (no copy of `out`).

use super::make_err;
use super::store::{lift, PyPanelStore, PyPanels};
use ferric_mp2::packed_ladder as pl;
use ferric_mp2::panel_contract as pc;
use ferric_tensors::store::PanelStore;
use ndarray::Ix4;
use numpy::{
    PyArray4, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

/// `(no, nv)` of a `(no, no, nv, nv)` tau, or a `ValueError`.
fn tau_dims(shape: &[usize]) -> PyResult<(usize, usize)> {
    match *shape {
        [no, no2, nv, nv2] if no == no2 && nv == nv2 => Ok((no, nv)),
        _ => Err(crate::errors::input_err(format!(
            "tau has shape {shape:?}, expected (no, no, nv, nv)"
        ))),
    }
}

/// The bare RI particle–particle ladder `Z_ijab = sum_cd (ac|bd) tau_ijcd`,
/// `(ac|bd) = sum_P B[P,a,c] B[P,b,d]`, from `b_vv` `(naux, nv, nv)` and
/// `tau` `(no, no, nv, nv)` (`ferric_mp2::packed_ladder::ri_ladder_contract_bare`).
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
/// (`ferric_mp2::packed_ladder::ri_ladder_bare_store_into`). The ladder is
/// ADDED into `out` (`(no, no, nv, nv)`, C-contiguous, updated in place),
/// or into a new zero array; returns `out`. One aux panel gives the bits of
/// `ri_ladder`; narrower panels k-block the sum over P, the same on every
/// tier. A Python producer behind `b_vv` runs once per panel per block.
#[pyfunction]
#[pyo3(signature = (b_vv, tau, blk=16, out=None))]
pub(super) fn ri_ladder_panels<'py>(
    py: Python<'py>,
    mut b_vv: PyRefMut<'py, PyPanels>,
    tau: PyReadonlyArray4<'py, f64>,
    blk: usize,
    out: Option<Bound<'py, PyArray4<f64>>>,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let (no, nv) = tau_dims(tau.shape())?;
    let t: Vec<f64> = tau.as_array().iter().copied().collect();
    let store =
        PanelStore::from_vec(no * no, nv * nv, (no * no).max(1), "tau", t).map_err(make_err)?;
    let (tp, tm) = pl::pack_tau_store(&store, no, nv).map_err(make_err)?;
    drop(store);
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
        pl::ri_ladder_bare_store_into(&mut p.inner, (no, nv), (&tp, &tm), blk.max(1), slice)
            .map_err(|e| lift(&p.err, e))?;
    }
    Ok(out)
}

/// f64 of scratch `ri_ladder_panels` holds at `a`-block width `blk`: the
/// `W` panel, the per-block `Z+ | Z-` rows and the packed `tau+ / tau-`
/// (beside `b_vv`'s panels and `out`). For sizing `blk` under a
/// `MemoryPlan` (e.g. with `widest_fitting`).
#[pyfunction]
pub(super) fn ri_ladder_scratch_elems(no: usize, nv: usize, blk: usize) -> usize {
    pl::ri_panel_elems(nv, blk)
        .saturating_add(pl::ri_panel_z_elems(no, nv, blk))
        .saturating_add(pl::packed_tau_elems(no, nv))
}

/// `out += lhs^T @ B` with `lhs` `(naux, m)` and `B` `Panels` `(naux, n)`
/// read one aux panel at a time, in order
/// (`ferric_mp2::panel_contract::aux_panels_tgemm_acc`). `out` `(m, n)` is
/// updated in place.
#[pyfunction]
pub(super) fn aux_panels_tgemm_acc(
    lhs: PyReadonlyArray2<'_, f64>,
    mut b: PyRefMut<'_, PyPanels>,
    mut out: PyReadwriteArray2<'_, f64>,
) -> PyResult<()> {
    let p = &mut *b;
    let mut o = out.as_array_mut();
    pc::aux_panels_tgemm_acc(lhs.as_array(), &mut p.inner, &mut o).map_err(|e| lift(&p.err, e))
}

/// `out += W @ T` with `W` `(m, rows)` and `T` a `PanelStore` `(rows, n)`
/// read in its panels, in order (`ferric_mp2::panel_contract::row_panels_gemm_acc`).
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
    py.allow_threads(|| pc::row_panels_gemm_acc(w, store, &mut o))
        .map_err(make_err)
}

/// Register the ladder and panel-GEMM functions.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ri_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ladder_panels, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ladder_scratch_elems, m)?)?;
    m.add_function(wrap_pyfunction!(aux_panels_tgemm_acc, m)?)?;
    m.add_function(wrap_pyfunction!(row_panels_gemm_acc, m)?)
}
