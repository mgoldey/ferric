//! `local_fit` and `dress_local_fit`: the local fit of three-index integrals of one operator
//! per occupied orbital (`ferric_mp2::local_fit_factor`), for prototyping the local
//! long-range response in Python.

use crate::errors::input_err;
use ferric_core::FerricError;
use ferric_mp2::local_fit_factor::{dress, LocalFit, LocalIntegrals, OccupiedCoefficients};
use ferric_mp2::robust_fit::{fit_domains, FitWindow};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

/// Fits that are held as `(functions, coefficients)` of each occupied.
struct Held {
    fits: Vec<(Vec<usize>, Array2<f64>)>,
    nv: usize,
}

impl OccupiedCoefficients for Held {
    fn occupieds(&self) -> usize {
        self.fits.len()
    }

    fn virtuals(&self) -> usize {
        self.nv
    }

    fn functions(&self, k: usize) -> &[usize] {
        &self.fits[k].0
    }

    fn coefficients(&self, k: usize) -> Result<Array2<f64>, FerricError> {
        Ok(self.fits[k].1.clone())
    }
}

/// The penalty fit of every occupied on the aux shells within a window of its centre.
///
/// `b` is `(naux, nocc * nv)` with the column `i * nv + a`, `v` the `(naux, naux)` metric, `shell_dims` the
/// functions of each aux shell, `shell_points` and `centres` the positions (Bohr) of the shells
/// and of the occupieds, `window = (inner, outer)` in Bohr: shells whole within `inner`,
/// absent beyond `outer`. Returns, per occupied, the aux functions of its domain and their
/// coefficients `(len(functions), nv)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn local_fit<'py>(
    py: Python<'py>,
    b: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    shell_dims: Vec<usize>,
    shell_points: Vec<[f64; 3]>,
    centres: Vec<[f64; 3]>,
    window: (f64, f64),
) -> PyResult<Vec<(Vec<usize>, Bound<'py, PyArray2<f64>>)>> {
    let (b, v) = (b.as_array(), v.as_array());
    let naux: usize = shell_dims.iter().sum();
    let no = centres.len();
    if v.dim() != (naux, naux) || b.nrows() != naux || shell_points.len() != shell_dims.len() {
        return Err(input_err(format!(
            "local_fit: {naux} aux functions in {} shells, metric {:?}, b {:?}, {} points",
            shell_dims.len(),
            v.dim(),
            b.dim(),
            shell_points.len()
        )));
    }
    if no == 0 || b.ncols() == 0 || b.ncols() % no != 0 {
        return Err(input_err(format!(
            "local_fit: {} columns of b for {no} occupieds",
            b.ncols()
        )));
    }
    let (inner, outer) = window;
    if !(inner.is_finite() && outer.is_finite() && 0.0 < inner && inner < outer) {
        return Err(input_err(format!(
            "local_fit: window ({inner}, {outer}) needs 0 < inner < outer"
        )));
    }
    let nv = b.ncols() / no;
    let domains = fit_domains(&centres, &shell_points, FitWindow { inner, outer });
    let mut inputs = LocalIntegrals::new(&shell_dims, v.to_owned(), domains.clone(), nv);
    inputs.fill(0, b);
    let fits = LocalFit::new(inputs, domains, nv, 1 << 30).map_err(|e| input_err(e.to_string()))?;
    let mut out = Vec::with_capacity(no);
    for k in 0..no {
        let c = fits.coefficients(k).map_err(|e| input_err(e.to_string()))?;
        out.push((fits.functions(k).to_vec(), c.into_pyarray(py)));
    }
    Ok(out)
}

/// `W c_i` of every occupied, the columns `i * nv + a`: with `w = F V` the factor of the fit.
#[pyfunction]
fn dress_local_fit<'py>(
    py: Python<'py>,
    fits: Vec<(Vec<usize>, PyReadonlyArray2<'py, f64>)>,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nv = fits.first().map_or(0, |f| f.1.as_array().ncols());
    let w = w.as_array();
    let held = Held {
        fits: fits
            .into_iter()
            .map(|(f, c)| (f, c.as_array().to_owned()))
            .collect(),
        nv,
    };
    for (k, (rows, c)) in held.fits.iter().enumerate() {
        let bad = rows.iter().any(|&p| p >= w.ncols()) || c.dim() != (rows.len(), nv);
        if bad {
            return Err(input_err(format!(
                "dress_local_fit: the fit of occupied {k} does not fit w with {} columns",
                w.ncols()
            )));
        }
    }
    let out = dress(&held, w).map_err(|e| input_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Register the functions of this file on the `ferric` module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(local_fit, m)?)?;
    m.add_function(wrap_pyfunction!(dress_local_fit, m)?)
}
