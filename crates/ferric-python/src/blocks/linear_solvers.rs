//! The Rust linear solvers ([`ferric_solve`]) on a Python `matvec`: `pcg`, the
//! conjugate gradients behind the CPHF, Z-vector, Newton and local-correlation
//! solves, and `gmres`, the solver of the non-symmetric ones. For checking a
//! prototype against the loops the drivers run; `ferric.solvers` stays the
//! place to write one.

use super::make_err;
use super::stored_solvers::{call_matvec, history_tier};
use ferric_core::FerricError;
use ferric_solve::space::{max_abs, Dense};
use ferric_solve::{pcg_block, positive, GmresOptions, Residual, Rules, System};
use ndarray::{Array2, ArrayView2, Axis};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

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
    let out = pcg_block(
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
    m.add_function(wrap_pyfunction!(pcg, m)?)?;
    m.add_function(wrap_pyfunction!(gmres, m)?)
}
