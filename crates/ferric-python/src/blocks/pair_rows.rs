//! Four-index tensors in pair rows as prototyping blocks
//! (`ferric_tensors::contract::{spin_ladder, pair_rows}`): the row builders,
//! which serve as `Panels` producers, the pair-row ladder and the one-pass
//! sweep.

use super::store::{lift, PyPanelStore, PyPanels};
use crate::errors::input_err;
use ferric_core::FerricError;
use ferric_tensors::contract::ladder::{self, VvSource};
use ferric_tensors::contract::pair_rows as pr;
use ferric_tensors::contract::spin_ladder::{self as sl, SpinPair};
use ferric_tensors::store::Panels;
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
/// `(naux, n*n)` (`ferric_tensors::contract::spin_ladder::spin_rows_into`).
#[pyfunction]
fn antisym_pair_rows<'py>(
    py: Python<'py>,
    b: PyRef<'py, PyPanelStore>,
    n: usize,
    r0: usize,
    rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pair = SpinPair::Same { no: 0, nv: n };
    check_rows(r0, rows, pair.cols())?;
    let b = &b.inner;
    formed(py, rows, pair.cols(), |out| {
        sl::spin_rows_into(VvSource::Same(&mut Panels::view(b)), pair, r0, out)
    })
}

/// Rows `r0 .. r0 + rows` of `C[(b,a)][(c,d)] = sum_P x[P, a*nx + c]
/// y[P, b*ny + d]`, `x` and `y` `PanelStore`s `(naux, nx*nx)` and
/// `(naux, ny*ny)` with the same rows per panel
/// (`ferric_tensors::contract::spin_ladder::spin_rows_into`).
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
    let pair = SpinPair::Mixed {
        no: [0; 2],
        nv: [nx, ny],
    };
    check_rows(r0, rows, pair.cols())?;
    let (x, y) = (&x.inner, &y.inner);
    formed(py, rows, pair.cols(), |out| {
        let vv = VvSource::Mixed {
            outer: &mut Panels::view(y),
            inner: &mut Panels::view(x),
        };
        sl::spin_rows_into(vv, pair, r0, out)
    })
}

/// The ladder `Z[i,j,a,b] = sum_cd (ac|bd) tau[i,j,c,d]` from `Panels` of pair
/// rows: those of `antisym_pair_rows` when `same_set` (`tau` antisymmetric in
/// each pair, only `i<j`, `c<d` is read), else those of `mixed_pair_rows`
/// (`ferric_tensors::contract::spin_ladder::stored_spin_ladder`).
#[pyfunction]
fn pair_rows_ladder<'py>(
    py: Python<'py>,
    mut c: PyRefMut<'py, PyPanels>,
    tau: PyReadonlyArrayDyn<'py, f64>,
    same_set: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let tau = owned(&tau);
    let &[n1, n2, na, nb] = tau.shape() else {
        return Err(input_err("tau must have four axes"));
    };
    let strict = same_set.then(|| sl::pack_strict(&tau)).transpose();
    let strict = strict.map_err(input_err)?;
    let (pair, t) = match &strict {
        Some(t) => (SpinPair::Same { no: n1, nv: na }, t.view()),
        None => {
            let (no, nv) = ([n1, n2], [na, nb]);
            let t = sl::pair_matrix(&tau).map_err(input_err)?;
            (SpinPair::Mixed { no, nv }, t)
        }
    };
    if pair.cols() != c.inner.cols() || pair.cols() != c.inner.rows() {
        return Err(input_err(format!(
            "tau has {} pairs (c, d), the pair rows {}",
            pair.cols(),
            c.inner.cols()
        )));
    }
    let p = &mut *c;
    let z = sl::stored_spin_ladder(&mut p.inner, pair, t).map_err(|e| lift(&p.err, e))?;
    let mut out = ArrayD::<f64>::zeros(IxDyn(tau.shape()));
    if same_set {
        sl::add_strict_ladder(z.view(), &mut out).map_err(input_err)?;
    } else {
        let out = out.as_slice_mut().expect("fresh");
        sl::add_ladder_rows(pair, (0, 0), z.view(), out);
    }
    Ok(PyArrayDyn::from_owned_array(py, out))
}

/// Rows `r0 .. r0 + rows` of the pair-packed `(ac|bd)` of the closed-shell
/// ladder, one per pair `(a, b >= a)`: `W_abcd + W_abdc` over `c < d` (`W_abcc`
/// at `c = d`), then `W_abcd - W_abdc` over `c < d`, `nv*nv` in all, from `b_vv`
/// a `PanelStore` `(naux, nv*nv)`
/// (`ferric_tensors::contract::ladder::packed_rows_into`).
#[pyfunction]
fn packed_ladder_rows<'py>(
    py: Python<'py>,
    b_vv: PyRef<'py, PyPanelStore>,
    nv: usize,
    r0: usize,
    rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    check_rows(r0, rows, ladder::npair(nv))?;
    let b = &b_vv.inner;
    formed(py, rows, nv * nv, |out| {
        ladder::packed_rows_into(&mut Panels::view(b), nv, r0, out)
    })
}

/// f64 `packed_ladder_rows` holds beside its output of `rows` rows
/// (`ferric_tensors::contract::ladder::packed_rows_scratch_elems`).
#[pyfunction]
fn packed_ladder_rows_scratch_elems(nv: usize, rows: usize) -> usize {
    ladder::packed_rows_scratch_elems(nv, rows)
}

/// The closed-shell ladder `Z[i,j,a,b] = sum_cd (ac|bd) tau[i,j,c,d]` from
/// `Panels` of the rows of `packed_ladder_rows`; `tau` must have the pair
/// symmetry `tau_ijcd = tau_jidc` (only `i <= j` is read)
/// (`ferric_tensors::contract::ladder::stored_ladder_into`).
#[pyfunction]
fn stored_ladder<'py>(
    py: Python<'py>,
    mut c: PyRefMut<'py, PyPanels>,
    tau: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let tau = owned(&tau);
    let (no, nv) = super::ladder::tau_dims(tau.shape())?;
    if (c.inner.rows(), c.inner.cols()) != (ladder::npair(nv), nv * nv) {
        return Err(input_err(format!(
            "tau has {nv} virtuals, the pair rows are {}x{}",
            c.inner.rows(),
            c.inner.cols()
        )));
    }
    let mut out = ArrayD::<f64>::zeros(IxDyn(tau.shape()));
    let (t, z) = (
        tau.as_slice().expect("standard layout"),
        out.as_slice_mut().expect("fresh"),
    );
    let p = &mut *c;
    ladder::stored_ladder_into(&mut p.inner, (no, nv), t, z).map_err(|e| lift(&p.err, e))?;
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
    m.add_function(wrap_pyfunction!(packed_ladder_rows, m)?)?;
    m.add_function(wrap_pyfunction!(packed_ladder_rows_scratch_elems, m)?)?;
    m.add_function(wrap_pyfunction!(stored_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(factor_pair_rows, m)?)?;
    m.add_function(wrap_pyfunction!(pair_row_sweep, m)?)
}
