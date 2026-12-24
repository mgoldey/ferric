//! The eigensolvers of [`ferric_solve`] beside the two Davidsons of
//! `stored_solvers`: the Casida pair (TDDFT, BSE), the augmented-Hessian step
//! (CASSCF), block Lanczos, the dense and projected solves of PDEP-RPA, and the
//! power bound of LMP2. Operators are Python callables on blocks of columns.

use super::make_err;
use super::stored_solvers::{call_array, call_matvec, check_n_roots, history_tier};
use super::stored_solvers::{py_pairs, remember, PyPairs};
use super::stored_solvers::{report, start_columns, PyDavidsonSettings};
use crate::errors::{raise, Kind};
use ferric_core::davidson::DavidsonSettings;
use ferric_core::FerricError;
use ferric_solve::casida::{casida_roots_from, CasidaOptions};
use ferric_solve::{
    LanczosOptions, MatrixOperator, Outcome, Projected, StepEnd, DEFAULT_PANEL_BYTES,
};
use ndarray::{Array1, Array2, Axis};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Which pairs: an `int` counts them, a `float` is a distance from the centre.
#[derive(FromPyObject)]
enum Wanted {
    Count(usize),
    Beyond(f64),
}

impl Wanted {
    fn about(self, centre: f64) -> ferric_solve::Wanted {
        match self {
            Wanted::Count(count) => ferric_solve::Wanted::Farthest { centre, count },
            Wanted::Beyond(distance) => ferric_solve::Wanted::Beyond { centre, distance },
        }
    }
}

/// One call of a Python `apply_pm`: both products of a block of columns.
fn call_pair(apply_pm: &Bound<'_, PyAny>, x: &Array2<f64>) -> PyResult<(Array2<f64>, Array2<f64>)> {
    let out = apply_pm.call1((PyArray2::from_array(apply_pm.py(), x),))?;
    let (p, m): (PyReadonlyArray2<'_, f64>, PyReadonlyArray2<'_, f64>) = out.extract()?;
    let (p, m) = (p.as_array().to_owned(), m.as_array().to_owned());
    if p.dim() != x.dim() || m.dim() != x.dim() {
        return Err(crate::errors::input_err(format!(
            "apply_pm returned shapes {:?} and {:?} for input {:?}",
            p.dim(),
            m.dim(),
            x.dim()
        )));
    }
    Ok((p, m))
}

/// The lowest `n_roots` positive roots of the Casida pair `apply_pm` from the
/// span of the columns of `start`, in a subspace that never exceeds the
/// `max_space` of `settings`. Returns the dict of `davidson_symmetric_extended` with
/// `vectors` holding `X+Y` and `partners` `X-Y`. An unstable reference is a
/// `NumericalError`.
#[pyfunction]
#[pyo3(signature = (apply_pm, diag, start, n_roots, settings=None))]
fn davidson_casida_from<'py>(
    apply_pm: Bound<'py, PyAny>,
    diag: PyReadonlyArray1<'py, f64>,
    start: PyReadonlyArray2<'py, f64>,
    n_roots: usize,
    settings: Option<&PyDavidsonSettings>,
) -> PyResult<Bound<'py, PyDict>> {
    let diag = diag.as_array().to_vec();
    let n = diag.len();
    check_n_roots(n_roots, n)?;
    let start = start_columns(&start, n)?;
    let settings = settings.copied().unwrap_or_default();
    let opts = CasidaOptions {
        n_roots,
        conv_tol: settings.limits.conv_tol,
        max_iter: settings.limits.max_iter,
        max_space: settings.space(n_roots),
        tier: settings.tier,
    };
    let mut raised: Option<PyErr> = None;
    let apply = |x: &Array2<f64>| remember(call_pair(&apply_pm, x), &mut raised);
    let out = casida_roots_from(apply, &diag, start, &opts);
    if let Some(e) = raised {
        return Err(e);
    }
    let solve = out.map_err(|e| match e {
        // A - B or A + B is not positive definite, or a product is not finite.
        FerricError::General(msg) => raise(Kind::Numerical, msg),
        e => make_err(e),
    })?;
    let py = apply_pm.py();
    let d = report(py, n, solve.outcome)?;
    let partners = Array2::from_shape_fn((n, solve.differences.len()), |(i, k)| {
        solve.differences[k][i]
    });
    d.set_item("partners", PyArray2::from_owned_array(py, partners))?;
    Ok(d)
}

/// The eigenpairs of the symmetric matrix `a` (its upper triangle is read)
/// farthest from `centre`.
#[pyfunction]
#[pyo3(signature = (a, wanted, centre=0.0))]
fn dense_symmetric<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    wanted: Wanted,
    centre: f64,
) -> PyResult<(Vec<f64>, Bound<'py, PyArray2<f64>>)> {
    // Standard layout: LAPACK's "upper" is of the array as laid out.
    let a = a.as_array().as_standard_layout().into_owned();
    if a.nrows() != a.ncols() {
        return Err(crate::errors::input_err(format!(
            "a must be square, got shape {:?}",
            a.dim()
        )));
    }
    let p = ferric_solve::dense_symmetric(a, wanted.about(centre)).map_err(make_err)?;
    Ok((p.eigenvalues, PyArray2::from_owned_array(py, p.vectors)))
}

/// The lowest `n_roots` positive roots of the Casida pair `apply_pm`
/// (`x -> ((A+B) x, (A-B) x)`). Returns `(omega, X+Y, residuals, iterations)`.
#[pyfunction]
#[pyo3(signature = (apply_pm, diag, n_roots, conv_tol=1e-6, max_iter=100, max_space=None, storage="memory"))]
fn davidson_casida<'py>(
    apply_pm: Bound<'py, PyAny>,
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
    let apply = |x: &Array2<f64>| remember(call_pair(&apply_pm, x), &mut raised);
    let out = ferric_solve::casida::casida_roots(apply, &diag, n_roots, &settings, tier);
    let pairs = out.and_then(|o| o.converged("Casida"));
    py_pairs(apply_pm.py(), diag.len(), pairs, raised)
}

/// `(s, H s, residual, products, end)`.
type PyStep<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
    &'static str,
);

/// The augmented-Hessian step for `gradient` and the Hessian `matvec`.
#[pyfunction]
#[pyo3(signature = (matvec, gradient, diag, tol=1e-8, max_iter=40))]
fn augmented_hessian_step<'py>(
    matvec: Bound<'py, PyAny>,
    gradient: PyReadonlyArray1<'py, f64>,
    diag: PyReadonlyArray1<'py, f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyStep<'py>> {
    let (g, d) = (gradient.as_array().to_vec(), diag.as_array().to_vec());
    if g.len() != d.len() || !d.iter().all(|&x| x > 0.0) {
        return Err(crate::errors::input_err(
            "diag must be positive and as long as gradient",
        ));
    }
    let mut raised: Option<PyErr> = None;
    let out = {
        let mut op = MatrixOperator::new(|x: &Array2<f64>| call_matvec(&matvec, x, &mut raised));
        ferric_solve::augmented_hessian_step(&mut op, &g, &d, tol, max_iter)
    };
    if let Some(e) = raised {
        return Err(e);
    }
    let r = out.map_err(make_err)?;
    let end = match r.end {
        StepEnd::Converged => "converged",
        StepEnd::MaxIterations => "max_iterations",
        StepEnd::NoNewDirection => "no_new_direction",
        StepEnd::Uncoupled => "uncoupled",
    };
    let py = matvec.py();
    Ok((
        PyArray1::from_vec(py, r.step),
        PyArray1::from_vec(py, r.h_step),
        r.residual,
        r.products,
        end,
    ))
}

/// The eigenpairs of `matvec` farthest from `centre`, by block Lanczos.
#[pyfunction]
#[pyo3(signature = (matvec, start, wanted, centre=0.0, conv_tol=1e-8, max_iter=100, storage="memory"))]
fn lanczos<'py>(
    matvec: Bound<'py, PyAny>,
    start: PyReadonlyArray2<'py, f64>,
    wanted: Wanted,
    centre: f64,
    conv_tol: f64,
    max_iter: usize,
    storage: &str,
) -> PyResult<PyPairs<'py>> {
    let start = start.as_array();
    let n = start.nrows();
    let block: Vec<Vec<f64>> = start.columns().into_iter().map(|c| c.to_vec()).collect();
    let opts = LanczosOptions {
        wanted: wanted.about(centre),
        conv_tol,
        max_iter,
        tier: history_tier(storage)?,
        panel_bytes: DEFAULT_PANEL_BYTES,
    };
    let mut raised: Option<PyErr> = None;
    let out = {
        let mut op = MatrixOperator::new(|x: &Array2<f64>| call_matvec(&matvec, x, &mut raised));
        ferric_solve::lanczos(&mut op, block, &opts)
    };
    let pairs = out.and_then(|o| match o {
        Outcome::Converged(p, _) => Ok(p),
        Outcome::Unconverged(u) => Err(opts.error(&u)),
    });
    py_pairs(matvec.py(), n, pairs, raised)
}

/// The eigenpairs of `matvec` farthest from `centre`, from one dense `eigh`.
#[pyfunction]
#[pyo3(signature = (matvec, dim, wanted, centre=0.0, panel=256))]
fn dense_from_operator<'py>(
    matvec: Bound<'py, PyAny>,
    dim: usize,
    wanted: Wanted,
    centre: f64,
    panel: usize,
) -> PyResult<(Vec<f64>, Bound<'py, PyArray2<f64>>)> {
    let mut raised: Option<PyErr> = None;
    let out = ferric_solve::dense_from_operator(dim, panel, wanted.about(centre), |x| {
        call_matvec(&matvec, x, &mut raised)
    });
    if let Some(e) = raised {
        return Err(e);
    }
    let p = out.map_err(make_err)?;
    let vectors = PyArray2::from_owned_array(matvec.py(), p.vectors);
    Ok((p.eigenvalues, vectors))
}

/// Ritz pairs of an operator known by its projections `project`, and whether
/// the subspace was the whole space.
#[pyfunction]
#[pyo3(signature = (project, dim, space, wanted, centre=0.0, start=None))]
fn rayleigh_ritz<'py>(
    project: Bound<'py, PyAny>,
    dim: usize,
    space: usize,
    wanted: Wanted,
    centre: f64,
    start: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<(Vec<f64>, Bound<'py, PyArray2<f64>>, bool)> {
    let start = start.map_or_else(|| Array2::zeros((dim, 0)), |s| s.as_array().to_owned());
    let mut raised: Option<PyErr> = None;
    let out = ferric_solve::rayleigh_ritz(
        dim,
        space,
        wanted.about(centre),
        || Ok(start),
        |v| remember(call_array(&project, v), &mut raised),
    );
    if let Some(e) = raised {
        return Err(e);
    }
    let (p, whole) = match out.map_err(make_err)? {
        Projected::Whole(p) => (p, true),
        Projected::Truncated { pairs, .. } => (pairs, false),
    };
    let vectors = PyArray2::from_owned_array(project.py(), p.vectors);
    Ok((p.eigenvalues, vectors, whole))
}

/// A lower bound on the largest eigenvalue of the positive semidefinite
/// `matvec` after `steps` steps of power iteration.
#[pyfunction]
fn power_lower_bound(
    matvec: Bound<'_, PyAny>,
    start: PyReadonlyArray1<'_, f64>,
    steps: usize,
) -> PyResult<Option<f64>> {
    let mut raised: Option<PyErr> = None;
    let bound = ferric_solve::power_lower_bound(start.as_array().to_owned(), steps, |x| {
        let block = x.clone().insert_axis(Axis(1));
        match call_matvec(&matvec, &block, &mut raised) {
            Ok(y) => y.column(0).to_owned(),
            // Not finite, which ends the iteration; the exception is re-raised.
            Err(_) => Array1::from_elem(x.len(), f64::NAN),
        }
    });
    raised.map_or(Ok(bound), Err)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dense_symmetric, m)?)?;
    m.add_function(wrap_pyfunction!(augmented_hessian_step, m)?)?;
    m.add_function(wrap_pyfunction!(lanczos, m)?)?;
    m.add_function(wrap_pyfunction!(dense_from_operator, m)?)?;
    m.add_function(wrap_pyfunction!(rayleigh_ritz, m)?)?;
    m.add_function(wrap_pyfunction!(power_lower_bound, m)?)?;
    register_casida(m)
}

/// The Casida solvers.
fn register_casida(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(davidson_casida, m)?)?;
    m.add_function(wrap_pyfunction!(davidson_casida_from, m)?)
}
