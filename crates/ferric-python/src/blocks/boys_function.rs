//! The Boys function of the Rust integral kernels
//! ([`ferric_integrals::boys_function`]).

use crate::errors::input_err;
use ferric_integrals::boys_function::{boys, boys_reference, MAX_ORDER, REFERENCE_MAX_T};
use ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;

/// `F_0 .. F_nmax` at every `t`, shape `(len(t), nmax + 1)`.
#[pyfunction]
#[pyo3(signature = (t, nmax, reference=false))]
fn boys_function<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    nmax: usize,
    reference: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let t = t.as_array();
    let largest = if reference { REFERENCE_MAX_T } else { f64::MAX };
    if nmax > MAX_ORDER {
        return Err(input_err(format!(
            "boys_function: nmax is at most {MAX_ORDER}, got {nmax}"
        )));
    }
    if let Some(bad) = t.iter().find(|&&x| !(0.0..=largest).contains(&x)) {
        return Err(input_err(format!(
            "boys_function: t must be between 0 and {largest:e}, got {bad}"
        )));
    }
    let mut out = Array2::<f64>::zeros((t.len(), nmax + 1));
    let mut f = [0.0; MAX_ORDER + 1];
    for (&x, mut row) in t.iter().zip(out.rows_mut()) {
        if reference {
            boys_reference(nmax, x, &mut f);
        } else {
            boys(nmax, x, &mut f);
        }
        for (to, from) in row.iter_mut().zip(&f) {
            *to = *from;
        }
    }
    Ok(PyArray2::from_owned_array(py, out))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boys_function, m)?)
}
