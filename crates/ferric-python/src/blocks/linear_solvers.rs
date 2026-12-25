//! The Rust linear solvers ([`ferric_solve`]) on a Python `matvec`: `pcg`, the
//! conjugate gradients behind the CPHF, Z-vector, Newton and local-correlation
//! solves, and `gmres`, the solver of the non-symmetric ones. `pcg_block`
//! reports how each system ended instead of raising (`ferric.solvers` is
//! written on it), and `pcg_with` runs the recurrence on vectors a Python object
//! keeps itself.

use super::make_err;
use super::stored_solvers::{call_array, call_matvec, history_tier, remember};
use ferric_core::FerricError;
use ferric_solve::space::{max_abs, Dense, VectorSpace};
use ferric_solve::{
    pcg_block as block_cg, positive, CgVectors, GmresOptions, Halt, LinearOutcome, Residual, Rules,
    System,
};
use ndarray::{Array2, ArrayView2, Axis};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Check a preconditioner diagonal (nonzero, finite, length `n`) and a
/// relative tolerance.
fn checked_diag(diag: &PyReadonlyArray1<'_, f64>, n: usize, rtol: f64) -> PyResult<Vec<f64>> {
    let diag = diag.as_array().to_vec();
    if diag.len() != n {
        return Err(crate::errors::input_err(format!(
            "diag has length {}, the right-hand side {n} rows",
            diag.len()
        )));
    }
    if !diag.iter().all(|d| d.is_finite() && *d != 0.0) {
        return Err(crate::errors::input_err("diag must be finite and nonzero"));
    }
    if !(rtol.is_finite() && rtol > 0.0) {
        return Err(crate::errors::input_err(format!(
            "rtol must be positive and finite, got {rtol}"
        )));
    }
    Ok(diag)
}

/// The columns of a matrix.
fn columns(a: ArrayView2<'_, f64>) -> Vec<Vec<f64>> {
    a.axis_iter(Axis(1)).map(|c| c.to_vec()).collect()
}

/// The matrix with the given columns of length `n`.
fn from_columns(n: usize, cols: &[&Vec<f64>]) -> Array2<f64> {
    Array2::from_shape_fn((n, cols.len()), |(i, k)| cols[k][i])
}

/// Solve `A X = rhs` for a symmetric positive definite `A` by preconditioned
/// conjugate gradients, every column of `rhs` `(n, k)` its own recurrence.
/// `matvec` maps the `(n, m)` search directions of the columns still running
/// to their products; `diag` is the preconditioner diagonal. A column stops at
/// `max|residual| <= rtol * max|rhs column|`. Returns
/// `(X (n, k), iterations, max|residual|)`, the last two per column.
#[pyfunction]
#[pyo3(signature = (matvec, diag, rhs, rtol=1e-10, max_iter=200, x0=None))]
pub(super) fn pcg<'py>(
    matvec: Bound<'py, PyAny>,
    diag: PyReadonlyArray1<'py, f64>,
    rhs: PyReadonlyArray2<'py, f64>,
    rtol: f64,
    max_iter: usize,
    x0: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<usize>, Vec<f64>)> {
    let rhs = rhs.as_array();
    let (n, k) = rhs.dim();
    let diag = checked_diag(&diag, n, rtol)?;
    let starts: Vec<Option<Vec<f64>>> = match &x0 {
        None => vec![None; k],
        Some(x0) if x0.as_array().dim() == (n, k) => {
            columns(x0.as_array()).into_iter().map(Some).collect()
        }
        Some(x0) => {
            return Err(crate::errors::input_err(format!(
                "x0 has shape {:?}, rhs {:?}",
                x0.as_array().dim(),
                (n, k)
            )));
        }
    };
    let systems: Vec<System<Vec<f64>>> = columns(rhs)
        .into_iter()
        .zip(starts)
        .map(|(rhs, start)| System { rhs, start })
        .collect();
    let targets: Vec<f64> = systems.iter().map(|s| rtol * max_abs(&s.rhs)).collect();

    let mut raised: Option<PyErr> = None;
    let out = block_cg(
        &Dense,
        |_: &[usize], ps: &[&Vec<f64>]| {
            let ax = call_matvec(&matvec, &from_columns(n, ps), &mut raised)?;
            Ok(columns(ax.view()))
        },
        |_, r: &Vec<f64>, z: &mut Vec<f64>| {
            for ((z, r), d) in z.iter_mut().zip(r).zip(&diag) {
                *z = r / d;
            }
        },
        systems,
        |i| {
            let target = targets[i];
            Rules {
                max_iter,
                stop: move |r: &Vec<f64>, _| Residual::at_most(max_abs(r), target),
                curvature: positive,
            }
        },
    );
    if let Some(e) = raised {
        return Err(e);
    }
    let solved = out
        .and_then(|all| {
            all.into_iter()
                .enumerate()
                .map(|(i, o)| o.converged(&format!("pcg, column {i}")))
                .collect::<Result<Vec<_>, FerricError>>()
        })
        .map_err(make_err)?;
    let x = from_columns(n, &solved.iter().map(|s| &s.x).collect::<Vec<_>>());
    Ok((
        PyArray2::from_owned_array(matvec.py(), x),
        solved.iter().map(|s| s.iterations).collect(),
        solved.iter().map(|s| s.residual).collect(),
    ))
}

/// How a solve ended, and `p.A p` of a direction that ended it (else NaN).
fn ending<V>(outcome: LinearOutcome<V>) -> (ferric_solve::Solution<V>, &'static str, f64) {
    match outcome {
        LinearOutcome::Converged(s) => (s, "converged", f64::NAN),
        LinearOutcome::Stopped(s, why) => match why {
            Halt::Curvature { pap, .. } => (s, "curvature", pap),
            Halt::Breakdown { pap, .. } => (s, "breakdown", pap),
            Halt::MaxIterations => (s, "max_iterations", f64::NAN),
        },
    }
}

/// Solve `A X = rhs` from zero for a symmetric positive definite `A`, the
/// columns in lockstep: column `k` stops at `|residual|_2 <= targets[k]` or
/// after `max_iter[k]` steps. The preconditioner is `1/diag`, a callable
/// `precond` on `(n, 1)` columns, or none. Returns a dict with `x` and, per
/// column, `iterations`, `products`, `residuals`, `ends` and `curvatures`.
#[pyfunction]
#[pyo3(signature = (matvec, rhs, targets, max_iter, diag=None, precond=None))]
pub(super) fn pcg_block<'py>(
    matvec: Bound<'py, PyAny>,
    rhs: PyReadonlyArray2<'py, f64>,
    targets: Vec<f64>,
    max_iter: Vec<usize>,
    diag: Option<PyReadonlyArray1<'py, f64>>,
    precond: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let rhs = rhs.as_array();
    let (n, k) = rhs.dim();
    if targets.len() != k || max_iter.len() != k {
        return Err(crate::errors::input_err(format!(
            "{} targets and {} max_iter for {k} right-hand sides",
            targets.len(),
            max_iter.len()
        )));
    }
    if diag.is_some() && precond.is_some() {
        return Err(crate::errors::input_err("give diag or precond, not both"));
    }
    let diag = diag.map(|d| checked_diag(&d, n, 1.0)).transpose()?;
    let systems: Vec<System<Vec<f64>>> = columns(rhs)
        .into_iter()
        .map(|rhs| System { rhs, start: None })
        .collect();

    // Both callbacks can raise. After the first exception no other is made, and
    // the next product ends the solve.
    let raised: RefCell<Option<PyErr>> = RefCell::new(None);
    let precondition = |r: &Vec<f64>, z: &mut Vec<f64>| {
        z.copy_from_slice(r);
        if let Some(d) = &diag {
            z.iter_mut().zip(d).for_each(|(z, d)| *z /= d);
        } else if let Some(f) = precond.as_ref().filter(|_| raised.borrow().is_none()) {
            let column = from_columns(n, &[r]);
            match call_array(f, &column) {
                Ok(out) if out.dim() == (n, 1) => z.iter_mut().zip(&out).for_each(|(z, o)| *z = *o),
                Ok(out) => {
                    *raised.borrow_mut() = Some(crate::errors::input_err(format!(
                        "precond returned shape {:?} for ({n}, 1)",
                        out.dim()
                    )));
                }
                Err(e) => *raised.borrow_mut() = Some(e),
            }
        }
    };
    let out = block_cg(
        &Dense,
        |_: &[usize], ps: &[&Vec<f64>]| {
            if raised.borrow().is_some() {
                return Err(FerricError::General("the preconditioner raised".into()));
            }
            let mut mine = None;
            let ax = call_matvec(&matvec, &from_columns(n, ps), &mut mine);
            if mine.is_some() {
                *raised.borrow_mut() = mine;
            }
            Ok(columns(ax?.view()))
        },
        |_, r: &Vec<f64>, z: &mut Vec<f64>| precondition(r, z),
        systems,
        |i| {
            let target = targets[i];
            Rules {
                max_iter: max_iter[i],
                stop: move |r: &Vec<f64>, _| Residual::at_most(Dense.dot(r, r).sqrt(), target),
                curvature: positive,
            }
        },
    );
    if let Some(e) = raised.borrow_mut().take() {
        return Err(e);
    }
    let solved: Vec<_> = out.map_err(make_err)?.into_iter().map(ending).collect();
    let py = matvec.py();
    let x = from_columns(n, &solved.iter().map(|s| &s.0.x).collect::<Vec<_>>());
    let counts = |f: fn(&ferric_solve::Solution<Vec<f64>>) -> usize| -> Vec<usize> {
        solved.iter().map(|s| f(&s.0)).collect()
    };
    let d = PyDict::new(py);
    d.set_item("x", PyArray2::from_owned_array(py, x))?;
    d.set_item("iterations", counts(|s| s.iterations))?;
    d.set_item("products", counts(|s| s.products))?;
    let residuals: Vec<f64> = solved.iter().map(|s| s.0.residual).collect();
    d.set_item("residuals", residuals)?;
    d.set_item("ends", solved.iter().map(|s| s.1).collect::<Vec<_>>())?;
    d.set_item("curvatures", solved.iter().map(|s| s.2).collect::<Vec<_>>())?;
    Ok(d)
}

/// The vectors of one conjugate-gradient solve, kept by a Python object.
struct PyVectors<'a, 'py> {
    object: &'a Bound<'py, PyAny>,
    tol: f64,
    raised: Option<PyErr>,
}

impl PyVectors<'_, '_> {
    /// The number `call` returns.
    fn number(&mut self, call: PyResult<Bound<'_, PyAny>>) -> Result<f64, FerricError> {
        remember(call.and_then(|v| v.extract::<f64>()), &mut self.raised)
    }
}

impl CgVectors for PyVectors<'_, '_> {
    fn product(&mut self) -> Result<f64, FerricError> {
        let out = self.object.call_method0("product");
        self.number(out)
    }

    fn accepts(&mut self, pap: f64) -> bool {
        pap > 0.0
    }

    fn step(&mut self, alpha: f64, iterations: usize) -> Result<Residual, FerricError> {
        let out = self.object.call_method1("step", (alpha, iterations));
        let size = self.number(out)?;
        Ok(Residual::at_most(size, self.tol))
    }

    fn rz(&mut self) -> Result<f64, FerricError> {
        let out = self.object.call_method0("rz");
        self.number(out)
    }

    fn turn(&mut self, beta: f64) -> Result<(), FerricError> {
        let out = self.object.call_method1("turn", (beta,)).map(|_| ());
        remember(out, &mut self.raised)
    }
}

/// The conjugate-gradient recurrence on vectors the Python object `vectors`
/// keeps. `residual` is the size of the first residual; the solve converges
/// when a size is at or below `tol`. Returns
/// `(iterations, products, residual, end)`.
#[pyfunction]
#[pyo3(signature = (vectors, residual, tol, max_iter=200))]
pub(super) fn pcg_with(
    vectors: Bound<'_, PyAny>,
    residual: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<(usize, usize, f64, &'static str)> {
    let mut held = PyVectors {
        object: &vectors,
        tol,
        raised: None,
    };
    let out = ferric_solve::pcg_with(&mut held, Residual::at_most(residual, tol), max_iter);
    if let Some(e) = held.raised {
        return Err(e);
    }
    let (s, end, _) = ending(out.map_err(make_err)?);
    Ok((s.iterations, s.products, s.residual, end))
}

/// Solve `A x = b` for a general real `A` by restarted GMRES, preconditioned
/// from the right by the diagonal `diag`. `matvec` maps an `(n, 1)` column to
/// its product. Converged when `|b - A x| < rtol |b|`, tested on the residual
/// formed from `A x`. The Krylov basis of `restart + 1` vectors lives in memory
/// or on scratch disk. Returns `(x (n,), iterations, |b - A x| / |b|)`.
#[pyfunction]
#[pyo3(signature = (matvec, diag, b, rtol=1e-10, max_iter=300, restart=30, storage="memory"))]
pub(super) fn gmres<'py>(
    matvec: Bound<'py, PyAny>,
    diag: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    rtol: f64,
    max_iter: usize,
    restart: usize,
    storage: &str,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, f64)> {
    let b = b.as_array().to_vec();
    let n = b.len();
    let diag = checked_diag(&diag, n, rtol)?;
    let opts = GmresOptions {
        rtol,
        restart,
        max_iter,
        tier: history_tier(storage)?,
    };
    let mut raised: Option<PyErr> = None;
    let out = ferric_solve::gmres(
        |y| {
            let y = Array2::from_shape_vec((n, 1), y).expect("one column");
            Ok(call_matvec(&matvec, &y, &mut raised)?.into_iter().collect())
        },
        |y| y.iter_mut().zip(&diag).for_each(|(y, d)| *y /= d),
        &b,
        &opts,
    );
    if let Some(e) = raised {
        return Err(e);
    }
    let s = out.and_then(|o| o.converged("gmres")).map_err(make_err)?;
    Ok((
        PyArray1::from_vec(matvec.py(), s.x),
        s.iterations,
        s.residual,
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gmres, m)?)?;
    register_pcg(m)
}

/// The conjugate-gradient solvers.
fn register_pcg(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pcg, m)?)?;
    m.add_function(wrap_pyfunction!(pcg_block, m)?)?;
    m.add_function(wrap_pyfunction!(pcg_with, m)?)
}
