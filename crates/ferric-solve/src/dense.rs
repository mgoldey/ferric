//! Eigenpairs of a symmetric operator from one dense `eigh`. When most of the
//! spectrum is wanted this beats a subspace solver, which would have to grow
//! its subspace to nearly the whole space with every vector orthogonalized.

use crate::Wanted;
use ferric_core::FerricError;
use ndarray::{s, Array2};
use ndarray_linalg::{EighInto, UPLO};

/// Eigenpairs of a dense matrix, exact to LAPACK's backward error, so there is
/// no convergence to report.
#[derive(Debug, Clone)]
pub struct DensePairs {
    /// In the order of the [`Wanted`] they were asked for with.
    pub eigenvalues: Vec<f64>,
    /// Column `k` belongs to `eigenvalues[k]`.
    pub vectors: Array2<f64>,
}

/// The `wanted` eigenpairs of the symmetric `a` (the upper triangle is read).
///
/// Memory: `a` is overwritten; beside it live the eigenvectors and the
/// returned columns.
///
/// # Errors
///
/// A failed LAPACK call.
pub fn dense_symmetric(a: Array2<f64>, wanted: Wanted) -> Result<DensePairs, FerricError> {
    if a.is_empty() {
        return Ok(DensePairs {
            eigenvalues: Vec::new(),
            vectors: Array2::zeros((a.nrows(), 0)),
        });
    }
    let (theta, y) = a
        .eigh_into(UPLO::Upper)
        .map_err(|e| FerricError::Lapack(format!("dense symmetric eigensolve: {e}")))?;
    let picks = wanted.pick(&theta.to_vec());
    let mut vectors = Array2::zeros((y.nrows(), picks.len()));
    for (mut out, &k) in vectors.columns_mut().into_iter().zip(&picks) {
        out.assign(&y.column(k));
    }
    Ok(DensePairs {
        eigenvalues: picks.iter().map(|&k| theta[k]).collect(),
        vectors,
    })
}

/// [`dense_symmetric`] of the `dim`-dimensional symmetric operator `apply`
/// (columns of the argument to columns of the product), assembled by applying
/// it to the identity `panel` columns at a time and averaging the two
/// triangles. `panel` bounds the operator's scratch; take it from the shape and
/// the budget.
///
/// # Errors
///
/// A failed product or one of the wrong shape; a failed LAPACK call.
pub fn dense_from_operator<F>(
    dim: usize,
    panel: usize,
    wanted: Wanted,
    mut apply: F,
) -> Result<DensePairs, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    let mut a = Array2::<f64>::zeros((dim, dim));
    for first in (0..dim).step_by(panel.max(1)) {
        let width = panel.max(1).min(dim - first);
        let mut unit = Array2::<f64>::zeros((dim, width));
        for j in 0..width {
            unit[(first + j, j)] = 1.0;
        }
        let image = apply(&unit)?;
        if image.dim() != unit.dim() {
            return Err(FerricError::General(format!(
                "dense eigensolve: the operator returned {:?} for {:?}",
                image.dim(),
                unit.dim()
            )));
        }
        a.slice_mut(s![.., first..first + width]).assign(&image);
    }
    // In place: `0.5 * (&a + &a.t())` would hold a second matrix.
    for i in 0..dim {
        for j in i + 1..dim {
            let mean = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = mean;
            a[(j, i)] = mean;
        }
    }
    dense_symmetric(a, wanted)
}
