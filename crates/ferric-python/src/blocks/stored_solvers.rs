//! The Rust iterative-solver pieces whose histories live in the tensor store
//! (`ferric_tensors::store::VecHistory`), in memory or on scratch disk:
//!
//! * `StoreDiis` -- [`ferric_solve::diis::Diis`], the Pulay extrapolation the
//!   SCF and coupled-cluster drivers use, with its value and error histories
//!   at a chosen storage tier;
//! * `davidson_nonsymmetric` -- [`ferric_solve`]'s block Davidson
//!   for the lowest right eigenpairs of a real non-symmetric operator (the
//!   EOM-CCSD solver), with its subspace and products at a chosen tier;
//! * `davidson_symmetric` -- [`ferric_solve`]'s block Davidson for the lowest
//!   eigenpairs of a real symmetric operator (the TDA, BSE and ADC(2) solver),
//!   likewise.
//!
//! All give the same bits in memory and on disk. The numpy equivalents in
//! `ferric.solvers` stay the place to prototype a loop; these are the Rust
//! loops the drivers run, for checking a prototype against them or running
//! one whose history does not fit in memory.

use super::make_err;
use crate::IntoPyResult;
use ferric_core::davidson::DavidsonSettings;
use ferric_solve::{response::lowest_from_diagonal, MatrixOperator, RitzPairs};
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2};
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// `"memory"` or `"disk"`: where a history lives (it is never recomputable).
pub(super) fn history_tier(storage: &str) -> PyResult<Tier> {
    match super::store::parse_tier(storage) {
        Ok(t @ (Tier::Memory | Tier::Disk)) => Ok(t),
        _ => Err(crate::errors::input_err(format!(
            "storage must be \"memory\" or \"disk\" (a history cannot be recomputed), got {storage:?}"
        ))),
    }
}

/// Pulay DIIS on 2-D float64 arrays with its histories in memory or on
/// scratch disk: `step(value, error)` stores both and returns the
/// extrapolated value. The arithmetic is the drivers' (SCF, CCSD, LinLCCD).
#[pyclass(name = "StoreDiis", unsendable)]
pub(super) struct PyStoreDiis {
    inner: ferric_solve::diis::Diis,
    max_subspace: usize,
    storage: String,
}

#[pymethods]
impl PyStoreDiis {
    #[new]
    #[pyo3(signature = (max_subspace, storage="memory"))]
    fn new(max_subspace: usize, storage: &str) -> PyResult<Self> {
        if max_subspace == 0 {
            return Err(crate::errors::input_err("max_subspace must be at least 1"));
        }
        Ok(Self {
            inner: ferric_solve::diis::Diis::with_tier(max_subspace, history_tier(storage)?),
            max_subspace,
            storage: storage.to_string(),
        })
    }

    /// Store `value` and `error` (same shape every call) and return the
    /// extrapolated value (`value` itself until two entries are held).
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        value: PyReadonlyArray2<'py, f64>,
        error: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (v, e) = (value.as_array().to_owned(), error.as_array().to_owned());
        if v.dim() != e.dim() {
            return Err(crate::errors::input_err(format!(
                "value {:?} and error {:?} differ in shape",
                v.dim(),
                e.dim()
            )));
        }
        let d = &mut self.inner;
        let out = py.allow_threads(|| d.try_step(&v, &e)).py()?;
        Ok(PyArray2::from_owned_array(py, out))
    }

    /// Forget every stored entry.
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn __repr__(&self) -> String {
        format!(
            "StoreDiis(max_subspace={}, storage={:?})",
            self.max_subspace, self.storage
        )
    }
}

/// `n_roots` within `1..=n`, or an input error.
pub(super) fn check_n_roots(n_roots: usize, n: usize) -> PyResult<()> {
    if n_roots == 0 || n_roots > n {
        return Err(crate::errors::input_err(format!(
            "n_roots must be in 1..={n}, got {n_roots}"
        )));
    }
    Ok(())
}

/// One call of a Python `matvec` on a block of columns. A Python exception is
/// left in `raised`, for the caller to re-raise once the solver has returned.
pub(super) fn call_matvec(
    matvec: &Bound<'_, PyAny>,
    x: &Array2<f64>,
    raised: &mut Option<PyErr>,
) -> Result<Array2<f64>, ferric_core::FerricError> {
    let call = || -> PyResult<Array2<f64>> {
        let a = call_array(matvec, x)?;
        if a.dim() != x.dim() {
            return Err(crate::errors::input_err(format!(
                "matvec returned shape {:?} for input {:?}",
                a.dim(),
                x.dim()
            )));
        }
        Ok(a)
    };
    remember(call(), raised)
}

/// `f(x)` for a Python `f` from one array to another.
pub(super) fn call_array(f: &Bound<'_, PyAny>, x: &Array2<f64>) -> PyResult<Array2<f64>> {
    let out = f.call1((PyArray2::from_array(f.py(), x),))?;
    let a = out.downcast::<PyArray2<f64>>()?.readonly();
    Ok(a.as_array().to_owned())
}

/// `result` as a solver takes it, its exception kept in `raised`.
pub(super) fn remember<T>(
    result: PyResult<T>,
    raised: &mut Option<PyErr>,
) -> Result<T, ferric_core::FerricError> {
    result.map_err(|e| {
        let msg = e.to_string();
        *raised = Some(e);
        ferric_core::FerricError::General(format!("the Python callback raised: {msg}"))
    })
}

/// `(eigenvalues, vectors (n, k), residuals, iterations)` of a solve.
pub(super) type PyPairs<'py> = (Vec<f64>, Bound<'py, PyArray2<f64>>, Vec<f64>, usize);

/// `pairs` of dimension `n` for Python, or the exception a callback raised.
pub(super) fn py_pairs(
    py: Python<'_>,
    n: usize,
    pairs: Result<RitzPairs, ferric_core::FerricError>,
    raised: Option<PyErr>,
) -> PyResult<PyPairs<'_>> {
    if let Some(e) = raised {
        return Err(e);
    }
    let p = pairs.map_err(make_err)?;
    Ok((
        p.eigenvalues.clone(),
        PyArray2::from_owned_array(py, p.columns(n)),
        p.residuals,
        p.iterations,
    ))
}

/// The lowest `n_roots` right eigenpairs (by real part, above 1e-10) of the
/// real non-symmetric operator `matvec` (an `(n, k)` block of columns to the
/// `(n, k)` block of products), preconditioned by its diagonal `diag`.
/// Returns `(eigenvalues, vectors (n, n_roots), residuals, iterations)`.
#[pyfunction]
#[pyo3(signature = (matvec, diag, n_roots, conv_tol=1e-6, max_iter=100, max_space=None, storage="memory"))]
pub(super) fn davidson_nonsymmetric<'py>(
    matvec: Bound<'py, PyAny>,
    diag: PyReadonlyArray1<'py, f64>,
    n_roots: usize,
    conv_tol: f64,
    max_iter: usize,
    max_space: Option<usize>,
    storage: &str,
) -> PyResult<PyPairs<'py>> {
    let diag: Array1<f64> = diag.as_array().to_owned();
    check_n_roots(n_roots, diag.len())?;
    let settings = DavidsonSettings {
        conv_tol,
        max_iter,
        max_space,
    };
    let tier = history_tier(storage)?;
    let mut raised: Option<PyErr> = None;
    let out = {
        let mut op = MatrixOperator::new(|x: &Array2<f64>| call_matvec(&matvec, x, &mut raised));
        ferric_solve::davidson_nonsymmetric(&mut op, &diag, n_roots, &settings, tier)
    };
    let pairs = out.and_then(|o| o.converged("non-symmetric"));
    py_pairs(matvec.py(), diag.len(), pairs, raised)
}

/// The lowest `n_roots` eigenpairs of the real symmetric operator `matvec` (an
/// `(n, k)` block of columns to the `(n, k)` block of products), started from
/// the lowest elements of its diagonal `diag` and preconditioned by it.
/// Returns `(eigenvalues, vectors (n, n_roots), residuals, iterations)`.
#[pyfunction]
#[pyo3(signature = (matvec, diag, n_roots, conv_tol=1e-6, max_iter=100, max_space=None, storage="memory"))]
pub(super) fn davidson_symmetric<'py>(
    matvec: Bound<'py, PyAny>,
    diag: PyReadonlyArray1<'py, f64>,
    n_roots: usize,
    conv_tol: f64,
    max_iter: usize,
    max_space: Option<usize>,
    storage: &str,
) -> PyResult<PyPairs<'py>> {
    let diag: Array1<f64> = diag.as_array().to_owned();
    check_n_roots(n_roots, diag.len())?;
    let settings = DavidsonSettings {
        conv_tol,
        max_iter,
        max_space,
    };
    let tier = history_tier(storage)?;
    let mut raised: Option<PyErr> = None;
    let out = {
        let mut op = MatrixOperator::new(|x: &Array2<f64>| call_matvec(&matvec, x, &mut raised));
        lowest_from_diagonal(&mut op, &diag, n_roots, &settings, None, tier)
    };
    let pairs = out.and_then(|o| o.converged("symmetric"));
    py_pairs(matvec.py(), diag.len(), pairs, raised)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStoreDiis>()?;
    m.add_function(wrap_pyfunction!(davidson_symmetric, m)?)?;
    m.add_function(wrap_pyfunction!(davidson_nonsymmetric, m)?)
}
