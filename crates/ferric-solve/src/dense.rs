//! Eigenpairs of a symmetric operator from one dense `eigh`. When most of the
//! spectrum is wanted this beats a subspace solver, which would have to grow
//! its subspace to nearly the whole space with every vector orthogonalized.
//!
//! The iterative solvers come here on their own only when *every* pair is asked
//! for. Below that the choice is the caller's: a request for a
//! large fraction of the spectrum is usually cheaper dense too, but where the
//! two cross depends on the operator's cost per product and on the spectrum, so
//! no fraction is built in.

use crate::basis::{apply, not_finite};
use crate::operator::{columns_to_vecs, to_columns, BlockOperator};
use crate::{RitzPairs, Wanted};
use ferric_core::linalg::par_gemm;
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
    let (theta, y) = eigh(a)?;
    let picks = wanted.pick(&theta);
    let mut vectors = Array2::zeros((y.nrows(), picks.len()));
    for (mut out, &k) in vectors.columns_mut().into_iter().zip(&picks) {
        out.assign(&y.column(k));
    }
    Ok(DensePairs {
        eigenvalues: picks.iter().map(|&k| theta[k]).collect(),
        vectors,
    })
}

/// Eigenvalues ascending, eigenvectors in the columns.
///
/// LAPACK `dsyev`, which works inside `a`, and not
/// [`ferric_core::linalg::eigh_dc`], whose divide and conquer is faster but
/// needs four more matrices of this size: [`whole_space_peak_elems`] plans for
/// a workspace of a few vectors, and a job that fits today has to keep fitting.
fn eigh(mut a: Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    mirror_upper(&mut a);
    let (theta, y) = a
        .eigh_into(UPLO::Upper)
        .map_err(|e| FerricError::Lapack(format!("dense symmetric eigensolve: {e}")))?;
    Ok((theta.to_vec(), y))
}

/// Copy the upper triangle of a square `a` onto the lower one. Which triangle
/// LAPACK's `UPLO::Upper` means depends on the memory order of `a`
/// (`ndarray-linalg` swaps the axes of a row-major array), so both hold it.
fn mirror_upper(a: &mut Array2<f64>) {
    if a.is_square() {
        for i in 0..a.nrows() {
            for j in 0..i {
                a[[i, j]] = a[[j, i]];
            }
        }
    }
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
    apply: F,
) -> Result<DensePairs, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    let mut a = assemble(dim, panel, apply)?;
    average_triangles(&mut a);
    dense_symmetric(a, wanted)
}

/// The matrix of `apply`, from its products with `panel` identity columns at a
/// time.
fn assemble<F>(dim: usize, panel: usize, mut apply: F) -> Result<Array2<f64>, FerricError>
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
    Ok(a)
}

/// `(A + Aᵀ) / 2`, in place: `0.5 * (&a + &a.t())` would hold a second matrix.
fn average_triangles(a: &mut Array2<f64>) {
    for i in 0..a.nrows() {
        for j in i + 1..a.nrows() {
            let mean = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = mean;
            a[(j, i)] = mean;
        }
    }
}

/// f64 a solver holds at most, in memory whatever its tier, when it is asked for
/// every eigenpair of a problem of `dim` from `block` start vectors: the matrix
/// beside its eigenvectors and their images, or beside three blocks while it is
/// assembled. The operator's own scratch and LAPACK's (a few vectors) come on
/// top.
///
/// A solve whose basis is in memory held about as much at a full subspace; one
/// that planned for a basis on disk did not, and checks this instead.
pub fn whole_space_peak_elems(dim: usize, block: usize) -> usize {
    let square = dim.saturating_mul(dim);
    let blocks = dim.saturating_mul(3 * block.clamp(1, dim.max(1)));
    square.saturating_add(blocks.max(square.saturating_mul(2)))
}

/// Every eigenpair of a symmetric operator: what an iterative solver does
/// instead of iterating when all of them are asked for, since its subspace would
/// have to fill the space. One product per dimension, whatever the start
/// vectors, and no direction can be missed.
pub(crate) struct WholeSpace {
    /// Ascending.
    pub values: Vec<f64>,
    y: Array2<f64>,
    /// As the operator gave it, before the two triangles were averaged.
    a: Array2<f64>,
}

impl WholeSpace {
    /// Solve for `who` (named in the errors), applying `op` to at most `block`
    /// vectors at once: the width the caller started with.
    pub fn solve<O: BlockOperator + ?Sized>(
        who: &str,
        op: &mut O,
        dim: usize,
        block: usize,
    ) -> Result<Self, FerricError> {
        let a = assemble(dim, block, |unit| {
            Ok(to_columns(dim, &apply(who, op, &columns_to_vecs(unit))?))
        })?;
        if a.iter().any(|x| !x.is_finite()) {
            return Err(not_finite(who));
        }
        let mut mean = a.clone();
        average_triangles(&mut mean);
        let (values, y) = eigh(mean)?;
        Ok(Self { values, y, a })
    }

    /// The pairs `picks`, with `norm(θ, A x − θ x)` as their residuals: true
    /// ones, for the operator's own `A`, so they show its asymmetry. One step,
    /// `dim` products.
    pub fn into_pairs(self, picks: &[usize], norm: impl Fn(f64, &[f64]) -> f64) -> RitzPairs {
        let Self { values, y, a } = self;
        let mut ay = Array2::zeros(a.raw_dim());
        par_gemm(1.0, &a.view(), &y.view(), 0.0, &mut ay);
        drop(a);
        let residuals = picks
            .iter()
            .map(|&k| {
                let r = &ay.column(k) - &(values[k] * &y.column(k));
                norm(values[k], &r.to_vec())
            })
            .collect();
        drop(ay);
        RitzPairs {
            eigenvalues: picks.iter().map(|&k| values[k]).collect(),
            below_floor: Vec::new(),
            vectors: picks.iter().map(|&k| y.column(k).to_vec()).collect(),
            residuals,
            iterations: 1,
            products: y.nrows(),
            restarts: 0,
            extended: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_peak_counts_whole_matrices_or_the_assembly() {
        // Three matrices of 100; or one and three blocks of 9 x 10.
        assert_eq!(whole_space_peak_elems(10, 1), 300);
        assert_eq!(whole_space_peak_elems(10, 9), 370);
        assert_eq!(whole_space_peak_elems(10, 99), 400);
        assert_eq!(whole_space_peak_elems(0, 3), 0);
    }
}
