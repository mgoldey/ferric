//! `subspace_union(spaces)`: orthonormal basis of the span of several
//! orthonormal subspaces (`ferric_mp2::local_pno::subspace_union`), the step
//! that turns pair-specific virtuals (PNOs) into one basis for an orbital, a
//! triple or the whole molecule.

use super::make_err;
use crate::errors::input_err;
use ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

/// Orthonormal `(n, k)` basis of the union of `spaces`, each an orthonormal
/// `(n, k_s)` array: the eigenvectors of `sum P P^T` with eigenvalue above
/// 1e-8, ascending. ValueError without a subspace or on unequal `n`.
#[pyfunction]
fn subspace_union<'py>(
    py: Python<'py>,
    spaces: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let spaces: Vec<Array2<f64>> = spaces.iter().map(|p| p.as_array().to_owned()).collect();
    let n = match spaces.first() {
        Some(p) => p.nrows(),
        None => return Err(input_err("subspace_union: no subspace given".to_string())),
    };
    if let Some(p) = spaces.iter().find(|p| p.nrows() != n) {
        return Err(input_err(format!(
            "subspace_union: a subspace has {} rows, the first has {n}",
            p.nrows()
        )));
    }
    let q = py
        .allow_threads(|| ferric_mp2::local_pno::subspace_union("subspace_union", n, &spaces))
        .map_err(make_err)?;
    Ok(PyArray2::from_owned_array(py, q))
}

/// Register the function of this file on the `ferric` module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(subspace_union, m)?)
}
