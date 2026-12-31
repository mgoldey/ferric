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
//!   likewise;
//! * `davidson_symmetric_extended` and `davidson_nonsymmetric_from` -- the same
//!   two from the caller's start vectors, returning a dict that says how the
//!   solve ended instead of raising: what `ferric.solvers` is written on. Their
//!   limits come in one `DavidsonSettings`.
//!
//! All give the same bits in memory and on disk.

use super::make_err;
use crate::IntoPyResult;
use ferric_core::davidson::DavidsonSettings;
use ferric_solve::{
    davidson_nonsymmetric_from as nonsymmetric_from, davidson_symmetric as symmetric,
    davidson_symmetric_extended as symmetric_extended, response::lowest_from_diagonal, Expand,
    Extension, Jacobi, MatrixOperator, NonsymmetricOptions, NullDirection, Outcome, Restart,
    RitzPairs, Stall, SymmetricOptions,
};
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2};
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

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

    /// Store `value` and `error` (each of one shape for every call) and return
    /// the extrapolated value (`value` itself until two entries are held).
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        value: PyReadonlyArray2<'py, f64>,
        error: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (v, e) = (value.as_array().to_owned(), error.as_array().to_owned());
        let d = &mut self.inner;
        let out = py.detach(|| d.try_step(&v, &e)).py()?;
        Ok(PyArray2::from_owned_array(py, out))
    }

    /// Entries held.
    fn __len__(&self) -> usize {
        self.inner.len()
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
    let a = out.cast::<PyArray2<f64>>()?.readonly();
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

/// Where a Davidson solve from start vectors stops and where its subspace lives:
/// the argument `settings` of `davidson_symmetric_extended`,
/// `davidson_nonsymmetric_from` and `davidson_casida_from`.
#[pyclass(name = "DavidsonSettings", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub(super) struct PyDavidsonSettings {
    pub(super) limits: DavidsonSettings,
    pub(super) tier: Tier,
}

impl Default for PyDavidsonSettings {
    fn default() -> Self {
        Self {
            limits: DavidsonSettings::default(),
            tier: Tier::Memory,
        }
    }
}

#[pymethods]
impl PyDavidsonSettings {
    #[new]
    #[pyo3(signature = (conv_tol=1e-6, max_iter=100, max_space=None, storage="memory"))]
    fn new(
        conv_tol: f64,
        max_iter: usize,
        max_space: Option<usize>,
        storage: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            limits: DavidsonSettings {
                conv_tol,
                max_iter,
                max_space,
            },
            tier: history_tier(storage)?,
        })
    }

    #[getter]
    fn conv_tol(&self) -> f64 {
        self.limits.conv_tol
    }

    #[getter]
    fn max_iter(&self) -> usize {
        self.limits.max_iter
    }

    #[getter]
    fn max_space(&self) -> Option<usize> {
        self.limits.max_space
    }

    /// `"memory"` or `"disk"`.
    #[getter]
    fn storage(&self) -> &'static str {
        match self.tier {
            Tier::Disk => "disk",
            _ => "memory",
        }
    }

    fn __repr__(&self) -> String {
        let space = self.max_space().map_or("None".into(), |m| m.to_string());
        format!(
            "DavidsonSettings(conv_tol={:?}, max_iter={}, max_space={space}, storage={:?})",
            self.conv_tol(),
            self.max_iter(),
            self.storage()
        )
    }
}

impl PyDavidsonSettings {
    /// The cap on the subspace of a solve for `n_roots`.
    pub(super) fn space(&self, n_roots: usize) -> usize {
        let twenty_more = n_roots.saturating_mul(2).saturating_add(20);
        self.limits
            .max_space
            .unwrap_or_else(|| n_roots.saturating_mul(6).max(twenty_more))
    }
}

/// The columns of `start`, or an error unless it has `n` rows and a column.
pub(super) fn start_columns(
    start: &PyReadonlyArray2<'_, f64>,
    n: usize,
) -> PyResult<Vec<Vec<f64>>> {
    let start = start.as_array();
    if start.nrows() != n || start.ncols() == 0 {
        return Err(crate::errors::input_err(format!(
            "start has shape {:?}, expected {n} rows and at least one column",
            start.dim()
        )));
    }
    Ok(start.columns().into_iter().map(|c| c.to_vec()).collect())
}

/// What a solve of dimension `n` ended with, converged or not, as a dict.
pub(super) fn report(py: Python<'_>, n: usize, outcome: Outcome) -> PyResult<Bound<'_, PyDict>> {
    let (pairs, stopped) = match outcome {
        Outcome::Converged(pairs, _) => (pairs, None),
        Outcome::Unconverged(u) => {
            let why = match u.reason {
                Stall::MaxIterations => "max_iterations",
                Stall::NoNewDirection { .. } => "no_new_direction",
                Stall::TooFewRoots { .. } => "too_few_roots",
            };
            (u.best, Some(why))
        }
    };
    let d = PyDict::new(py);
    d.set_item("vectors", PyArray2::from_owned_array(py, pairs.columns(n)))?;
    d.set_item("eigenvalues", pairs.eigenvalues)?;
    d.set_item("residuals", pairs.residuals)?;
    d.set_item("iterations", pairs.iterations)?;
    d.set_item("products", pairs.products)?;
    d.set_item("restarts", pairs.restarts)?;
    d.set_item("extended", pairs.extended)?;
    d.set_item("stopped", stopped)?;
    Ok(d)
}

/// The lowest `n_roots` eigenpairs of the real symmetric operator `matvec`, from
/// the span of the columns of `start` and preconditioned by the diagonal
/// `diag`. With `extended_max_iter`, a solve that reaches the `max_iter` of
/// `settings` goes on once, in a subspace of `extended_max_space`. Returns a
/// dict, whose `stopped` is `None` when the roots converged.
#[pyfunction]
#[pyo3(signature = (matvec, diag, start, n_roots, settings=None, extended_max_iter=None, extended_max_space=None))]
pub(super) fn davidson_symmetric_extended<'py>(
    matvec: Bound<'py, PyAny>,
    diag: PyReadonlyArray1<'py, f64>,
    start: PyReadonlyArray2<'py, f64>,
    n_roots: usize,
    settings: Option<&PyDavidsonSettings>,
    extended_max_iter: Option<usize>,
    extended_max_space: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let diag = diag.as_array().to_vec();
    let n = diag.len();
    check_n_roots(n_roots, n)?;
    let start = start_columns(&start, n)?;
    let settings = settings.copied().unwrap_or_default();
    let max_space = settings.space(n_roots);
    let extension = match (extended_max_iter, extended_max_space) {
        (Some(max_iter), space) => Some(Extension {
            max_iter,
            max_space: space.unwrap_or(max_space),
        }),
        (None, None) => None,
        (None, Some(_)) => {
            return Err(crate::errors::input_err(
                "extended_max_space needs extended_max_iter",
            ));
        }
    };
    let opts = SymmetricOptions {
        n_roots,
        n_track: n_roots,
        conv_tol: settings.limits.conv_tol,
        guard_tol: None,
        max_iter: settings.limits.max_iter,
        max_space,
        keep: n_roots,
        restart: Restart::CollapseThenExpand,
        expand: Expand::Unconverged,
        null_direction: NullDirection::Relative(1e-10),
        root_floor: None,
        accept_full_space: false,
        tier: settings.tier,
    };
    let mut raised: Option<PyErr> = None;
    let out = {
        let mut op = MatrixOperator::new(|x: &Array2<f64>| call_matvec(&matvec, x, &mut raised));
        let precond = Jacobi(&diag);
        match extension {
            Some(more) => symmetric_extended(&mut op, &precond, start, &opts, more),
            None => symmetric(&mut op, &precond, start, &opts),
        }
    };
    if let Some(e) = raised {
        return Err(e);
    }
    report(matvec.py(), n, out.map_err(make_err)?)
}

/// The lowest `n_roots` right eigenpairs, by real part, of the real
/// non-symmetric operator `matvec`, from the span of the columns of `start` and
/// preconditioned by the diagonal `diag`. Only values above `root_floor` are
/// roots (`None`: all). Returns the dict of `davidson_symmetric_extended`.
#[pyfunction]
#[pyo3(signature = (matvec, diag, start, n_roots, settings=None, root_floor=None))]
pub(super) fn davidson_nonsymmetric_from<'py>(
    matvec: Bound<'py, PyAny>,
    diag: PyReadonlyArray1<'py, f64>,
    start: PyReadonlyArray2<'py, f64>,
    n_roots: usize,
    settings: Option<&PyDavidsonSettings>,
    root_floor: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let diag = diag.as_array().to_vec();
    let n = diag.len();
    check_n_roots(n_roots, n)?;
    let start = start_columns(&start, n)?;
    let settings = settings.copied().unwrap_or_default();
    let opts = NonsymmetricOptions {
        n_roots,
        conv_tol: settings.limits.conv_tol,
        max_iter: settings.limits.max_iter,
        max_space: settings.space(n_roots),
        keep: n_roots,
        root_floor,
        tier: settings.tier,
    };
    let mut raised: Option<PyErr> = None;
    let out = {
        let mut op = MatrixOperator::new(|x: &Array2<f64>| call_matvec(&matvec, x, &mut raised));
        nonsymmetric_from(&mut op, &Jacobi(&diag), start, &opts)
    };
    if let Some(e) = raised {
        return Err(e);
    }
    report(matvec.py(), n, out.map_err(make_err)?)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(davidson_symmetric, m)?)?;
    m.add_function(wrap_pyfunction!(davidson_nonsymmetric, m)?)?;
    register_from_start(m)
}

/// The solvers that take start vectors, with their settings and the DIIS history.
fn register_from_start(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStoreDiis>()?;
    m.add_class::<PyDavidsonSettings>()?;
    m.add_function(wrap_pyfunction!(davidson_symmetric_extended, m)?)?;
    m.add_function(wrap_pyfunction!(davidson_nonsymmetric_from, m)?)
}
