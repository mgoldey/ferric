//! Four-index tensors in pair rows as prototyping blocks
//! (`ferric_tensors::contract::{pair_ladder, pair_rows}`): the row builders,
//! which serve as `Panels` producers, the pair-row ladder and the one-pass
//! sweep.

use super::make_err;
use super::store::{lift, PyPanelStore, PyPanels};
use crate::errors::input_err;
use ferric_core::FerricError;
use ferric_tensors::contract::{ladder::npair_strict, pair_ladder as pl, pair_rows as pr};
use ndarray::{Array2, ArrayD, ArrayViewMut2, IxDyn};
use numpy::{PyArray2, PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::prelude::*;

fn owned(a: &PyReadonlyArrayDyn<'_, f64>) -> ArrayD<f64> {
    a.as_array().as_standard_layout().into_owned()
}

/// A `(rows, cols)` array filled by `form` with the GIL released.
fn formed<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    form: impl FnOnce(ArrayViewMut2<'_, f64>) -> Result<(), FerricError> + Send,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut out = Array2::<f64>::zeros((rows, cols));
    py.allow_threads(|| form(out.view_mut()))
        .map_err(input_err)?;
    Ok(PyArray2::from_owned_array(py, out))
}

/// The count of a run of rows inside `total`, or a `ValueError`.
fn check_rows(r0: usize, rows: usize, total: usize) -> PyResult<()> {
    if rows > total || r0 > total - rows {
        return Err(input_err(format!(
            "rows {r0}..{r0}+{rows} are not inside {total} pair rows"
        )));
    }
    Ok(())
}

/// Rows `r0 .. r0 + rows` of `C[a<b][c<d] = (ac|bd) - (ad|bc)`, with
/// `(pq|rs) = sum_P b[P, p*n + q] b[P, r*n + s]` and `b` a `PanelStore`
/// `(naux, n*n)` (`ferric_tensors::contract::pair_ladder::antisym_rows_into`).
#[pyfunction]
fn antisym_pair_rows<'py>(
    py: Python<'py>,
    b: PyRef<'py, PyPanelStore>,
    n: usize,
    r0: usize,
    rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cols = npair_strict(n);
    check_rows(r0, rows, cols)?;
    let b = &b.inner;
    formed(py, rows, cols, |out| pl::antisym_rows_into(b, n, r0, out))
}

/// Rows `r0 .. r0 + rows` of `C[(a,b)][(d,c)] = sum_P x[P, a*nx + c]
/// y[P, b*ny + d]`, `x` and `y` `PanelStore`s `(naux, nx*nx)` and
/// `(naux, ny*ny)` (`ferric_tensors::contract::pair_ladder::mixed_rows_into`).
#[pyfunction]
fn mixed_pair_rows<'py>(
    py: Python<'py>,
    x: PyRef<'py, PyPanelStore>,
    nx: usize,
    y: PyRef<'py, PyPanelStore>,
    ny: usize,
    r0: usize,
    rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    check_rows(r0, rows, nx * ny)?;
    let (x, y) = (&x.inner, &y.inner);
    formed(py, rows, nx * ny, |out| {
        pl::mixed_rows_into((x, nx), (y, ny), r0, out)
    })
}

/// The ladder `Z[i,j,a,b] = sum_cd (ac|bd) tau[i,j,c,d]` from `Panels` of pair
/// rows: those of `antisym_pair_rows` when `same_set` (`tau` antisymmetric in
/// each pair, only `i<j`, `c<d` is read), else those of `mixed_pair_rows`
/// (`ferric_tensors::contract::pair_ladder::contract_rows`).
#[pyfunction]
fn pair_rows_ladder<'py>(
    py: Python<'py>,
    mut c: PyRefMut<'py, PyPanels>,
    tau: PyReadonlyArrayDyn<'py, f64>,
    same_set: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let tau = owned(&tau);
    let packed = if same_set {
        pl::pack_antisym(&tau)
    } else {
        pl::pack_mixed(&tau)
    }
    .map_err(input_err)?;
    if packed.ncols() != c.inner.cols() {
        return Err(input_err(format!(
            "tau has {} pairs (c, d), the pair rows {}",
            packed.ncols(),
            c.inner.cols()
        )));
    }
    let p = &mut *c;
    let z = pl::contract_rows(&mut p.inner, packed.view()).map_err(|e| lift(&p.err, e))?;
    let mut out = ArrayD::<f64>::zeros(IxDyn(tau.shape()));
    if same_set {
        pl::add_antisym(&z, &mut out)
    } else {
        pl::add_mixed(&z, &mut out)
    }
    .map_err(make_err)?;
    Ok(PyArrayDyn::from_owned_array(py, out))
}

/// Rows `r0 .. r0 + rows` of `T[r][m][x] = sum_P whole[P, m] split[P, r*ext + x]`
/// as a `(rows, m*ext)` array (`ferric_tensors::contract::pair_rows::factor_rows_into`).
#[pyfunction]
fn factor_pair_rows<'py>(
    py: Python<'py>,
    whole: PyRef<'py, PyPanelStore>,
    split: PyRef<'py, PyPanelStore>,
    ext: usize,
    r0: usize,
    rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    check_rows(r0, rows, split.inner.cols() / ext.max(1))?;
    let (whole, split) = (&whole.inner, &split.inner);
    formed(py, rows, whole.cols() * ext, |out| {
        pr::factor_rows_into(whole, split, ext, r0, out)
    })
}

/// One pass over `s`, `Panels` whose rows `a` are `S[a][k][d][c]` with
/// `dims = (nk, nd, nc)`, for four contractions
/// (`ferric_tensors::contract::pair_rows::sweep`): returns
/// `sum_c S last[i,c]` as `[a,k,d,i]`, `sum_d S third[i,d]` as `[a,k,c,i]`,
/// `sum_dc S pairs[p,q,d,c]` as `[a,k,p,q]` and
/// `sum_kdc S triples[i,k,d,c]` as `[a,i]`.
#[pyfunction]
fn pair_row_sweep<'py>(
    py: Python<'py>,
    mut s: PyRefMut<'py, PyPanels>,
    dims: (usize, usize, usize),
    last: PyReadonlyArrayDyn<'py, f64>,
    third: PyReadonlyArrayDyn<'py, f64>,
    pairs: PyReadonlyArrayDyn<'py, f64>,
    triples: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<[Bound<'py, PyArrayDyn<f64>>; 4]> {
    let [last, third, pairs, triples] = [&last, &third, &pairs, &triples].map(owned);
    let ops = pr::SweepOperands {
        last: &last,
        third: &third,
        pairs: &pairs,
        triples: &triples,
    };
    let (nk, nd, nc) = dims;
    let fits = |x: &ArrayD<f64>, rank: usize, tail: &[usize]| {
        x.ndim() == rank && x.shape().ends_with(tail)
    };
    if s.inner.cols() != nk * nd * nc
        || !fits(&last, 2, &[nc])
        || !fits(&third, 2, &[nd])
        || !fits(&pairs, 4, &[nd, nc])
        || !fits(&triples, 4, &[nk, nd, nc])
    {
        return Err(input_err(format!(
            "operands {:?}, {:?}, {:?}, {:?} do not match {} columns of (nk, nd, nc) = {dims:?}",
            last.shape(),
            third.shape(),
            pairs.shape(),
            triples.shape(),
            s.inner.cols()
        )));
    }
    let p = &mut *s;
    let t = pr::sweep(&mut p.inner, dims, &ops).map_err(|e| lift(&p.err, e))?;
    Ok([t.last, t.third, t.pairs, t.triples].map(|x| PyArrayDyn::from_owned_array(py, x)))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(antisym_pair_rows, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_pair_rows, m)?)?;
    m.add_function(wrap_pyfunction!(pair_rows_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(factor_pair_rows, m)?)?;
    m.add_function(wrap_pyfunction!(pair_row_sweep, m)?)
}
