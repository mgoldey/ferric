//! Dense pieces every orbital method shares: Löwdin orthonormalization
//! ([`ferric_core::lowdin`]), the Cayley orbital rotation
//! ([`ferric_core::orbital_rotation`]), and the parallel sum whose bits do not
//! depend on the thread count ([`ferric_scf::reduce`]).

use super::make_err;
use super::stored_solvers::remember;
use crate::errors::input_err;
use ferric_scf::reduce::{default_band_bytes, grouped_deterministic_sum as grouped_sum};
use ndarray::Array2;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;
use std::sync::Mutex;

/// `(vectors, (smallest, largest), passes)`: the columns of `c` made orthonormal
/// in the metric `s`, the ends of the spectrum of `c^T s c`, and the
/// orthonormalization passes run.
type PyLowdin<'py> = (Bound<'py, PyArray2<f64>>, (f64, f64), usize);

/// `C (C^T S C)^(-1/2)`, with the conditioning of the input.
#[pyfunction]
fn lowdin_orthonormalize<'py>(
    py: Python<'py>,
    c: PyReadonlyArray2<'py, f64>,
    s: PyReadonlyArray2<'py, f64>,
) -> PyResult<PyLowdin<'py>> {
    let (c, s) = (c.as_array().to_owned(), s.as_array().to_owned());
    if s.dim() != (c.nrows(), c.nrows()) {
        return Err(input_err(format!(
            "s has shape {:?}, expected {1} x {1} for the {1} rows of c",
            s.dim(),
            c.nrows()
        )));
    }
    let who = "lowdin_orthonormalize";
    let out = ferric_core::lowdin::lowdin_orthonormalize(&c, &s, who).map_err(make_err)?;
    Ok((
        PyArray2::from_owned_array(py, out.vectors),
        (out.gram.smallest, out.gram.largest),
        out.passes,
    ))
}

/// The orthogonal `(1 - k/2)^(-1) (1 + k/2)` of an antisymmetric `kappa`.
#[pyfunction]
fn cayley_rotation<'py>(
    py: Python<'py>,
    kappa: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let k = kappa.as_array().as_standard_layout().into_owned();
    if k.nrows() != k.ncols() {
        return Err(input_err(format!(
            "kappa must be square, got shape {:?}",
            k.dim()
        )));
    }
    let largest = k.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let uneven = k.indexed_iter().any(|((i, j), x)| {
        // Written so that a NaN is refused.
        !((x + k[(j, i)]).abs() <= 1e-10 * largest)
    });
    if uneven {
        return Err(input_err("kappa must be antisymmetric"));
    }
    let u = ferric_core::orbital_rotation::cayley_rotation(&k).map_err(make_err)?;
    Ok(PyArray2::from_owned_array(py, u))
}

/// `sum_g make(g)` for `g` in `0..n_groups`, each an `(n, n)` array, added in
/// ascending order whatever the thread count. `band_bytes` bounds the arrays
/// alive at once.
#[pyfunction]
#[pyo3(signature = (make, n_groups, n, band_bytes=None))]
fn grouped_deterministic_sum<'py>(
    make: Bound<'py, PyAny>,
    n_groups: usize,
    n: usize,
    band_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let py = make.py();
    let make = make.unbind();
    let band = band_bytes.unwrap_or_else(default_band_bytes);
    let raised: Mutex<Option<PyErr>> = Mutex::new(None);
    let mut acc = Array2::<f64>::zeros((n, n));
    let group = |g: usize| {
        // The thread that waits for the sum has released the GIL.
        let made = Python::attach(|py| -> PyResult<Array2<f64>> {
            let out = make.bind(py).call1((g,))?;
            let a = out.cast::<PyArray2<f64>>()?.readonly();
            let a = a.as_array().to_owned();
            if a.dim() != (n, n) {
                return Err(input_err(format!(
                    "make({g}) returned shape {:?}, expected ({n}, {n})",
                    a.dim()
                )));
            }
            Ok(a)
        });
        let mut mine = None;
        let made = remember(made, &mut mine);
        if let Some(e) = mine {
            if let Ok(mut first) = raised.lock() {
                first.get_or_insert(e);
            }
        }
        made
    };
    let out = py.detach(|| grouped_sum(&mut acc, n_groups, n, band, group));
    if let Some(e) = raised.into_inner().ok().flatten() {
        return Err(e);
    }
    out.map_err(make_err)?;
    Ok(PyArray2::from_owned_array(py, acc))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lowdin_orthonormalize, m)?)?;
    m.add_function(wrap_pyfunction!(cayley_rotation, m)?)?;
    m.add_function(wrap_pyfunction!(grouped_deterministic_sum, m)?)
}
