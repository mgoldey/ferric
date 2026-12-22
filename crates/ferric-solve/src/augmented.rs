//! The augmented-Hessian step: the lowest eigenpair of `[[0, gᵀ], [g, H]]` for a
//! gradient `g` and a symmetric Hessian `H` known by its products.
//!
//! With the eigenvector scaled to a leading 1, `(1, s)`, the second row reads
//! `(H − λ) s = −g`: a Newton step with a level shift that makes the shifted
//! Hessian positive semidefinite, so `s` goes downhill whatever the signature of
//! `H`. Davidson on `s` alone, the leading component being carried exactly.

use crate::basis::{apply, Basis};
use crate::davidson::NullDirection;
use crate::operator::BlockOperator;
use crate::precond::{Jacobi, Preconditioner};
use crate::vecops::{norm, zip_apply};
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::FerricError;
use ferric_tensors::store::Tier;
use ndarray::{s, Array2, Axis};

const WHO: &str = "augmented-Hessian Davidson";

/// A leading component below this in the unit eigenvector of the projected
/// problem means the root is a Hessian mode the gradient does not couple to.
const LEADING_FLOOR: f64 = 1e-8;

/// Why [`augmented_hessian_step`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepEnd {
    /// The residual met the tolerance.
    Converged,
    /// The iteration cap; the step is the last one formed.
    MaxIterations,
    /// The next correction was already spanned; the step is the last one formed.
    NoNewDirection,
    /// The lowest root is orthogonal to the gradient: the step is the
    /// preconditioned steepest descent `−g/D`, not an eigenvector.
    Uncoupled,
}

/// The step `s`, its image, and how it was reached.
#[derive(Debug, Clone)]
pub struct AugmentedStep {
    /// `s`.
    pub step: Vec<f64>,
    /// `H s`.
    pub h_step: Vec<f64>,
    /// Hessian products taken.
    pub products: usize,
    /// `‖(H − λ) s + g‖`; infinite for [`StepEnd::Uncoupled`].
    pub residual: f64,
    /// Why it stopped. Only [`StepEnd::Converged`] met the tolerance; the other
    /// steps are still usable by a caller that controls the step itself.
    pub end: StepEnd,
}

/// The step for gradient `g` and Hessian `op`, to a residual of at most `tol`,
/// in at most `max_iter` products. `diag` is a positive approximation of the
/// Hessian's diagonal: `−g/diag` is the start, `diag − λ` the preconditioner.
/// A zero gradient gives the zero step without a product.
///
/// Memory: twice `max_iter` vectors.
///
/// # Errors
///
/// A failed or non-finite product; a failed LAPACK call.
pub fn augmented_hessian_step<O: BlockOperator + ?Sized>(
    op: &mut O,
    g: &[f64],
    diag: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<AugmentedStep, FerricError> {
    let dim = g.len();
    let mut step = AugmentedStep {
        step: vec![0.0; dim],
        h_step: vec![0.0; dim],
        products: 0,
        residual: 0.0,
        end: StepEnd::Converged,
    };
    let mut descent = g.to_vec();
    zip_apply(&mut descent, diag, |a, p| *a = -*a / p);
    if norm(&descent) == 0.0 {
        return Ok(step);
    }
    let max_iter = max_iter.max(1);
    let mut basis = Basis::new(WHO, max_iter.min(dim), dim, 1, Tier::Memory)?;
    let mut next = descent.clone();
    loop {
        let null = NullDirection::Absolute(1e-14);
        let new = basis.orthonormalize([next], null, basis.room())?;
        if new.is_empty() {
            step.end = StepEnd::NoNewDirection;
            return Ok(step);
        }
        let image = apply(WHO, op, &new)?;
        basis.extend(&new, &[image])?;
        step.products += 1;

        let (lambda, z) = lowest_bordered(&basis.dots_from(0, g)?, basis.projected(0))?;
        if z[0].abs() < LEADING_FLOOR {
            let start = [descent];
            step.h_step = apply(WHO, op, &start)?.swap_remove(0);
            [step.step] = start;
            step.products += 1;
            step.residual = f64::INFINITY;
            step.end = StepEnd::Uncoupled;
            return Ok(step);
        }
        let y = Array2::from_shape_fn((basis.len(), 1), |(i, _)| z[i + 1] / z[0]);
        step.step = basis.combine(y.view())?.swap_remove(0);
        step.h_step = basis.combine_image(0, y.view())?.swap_remove(0);
        let mut r = step.h_step.clone();
        zip_apply(&mut r, &step.step, |r, s| *r -= lambda * s);
        zip_apply(&mut r, g, |r, g| *r += g);
        step.residual = norm(&r);
        if step.residual <= tol {
            step.end = StepEnd::Converged;
            return Ok(step);
        }
        if step.products >= max_iter {
            step.end = StepEnd::MaxIterations;
            return Ok(step);
        }
        Jacobi(diag).correct(lambda, &step.step, &mut r);
        next = r;
    }
}

/// The lowest eigenpair of `[[0, bᵀ], [b, G]]`, `G` taken by its symmetric part.
fn lowest_bordered(b: &[f64], g: &Array2<f64>) -> Result<(f64, Vec<f64>), FerricError> {
    let m = b.len();
    let mut a = Array2::<f64>::zeros((m + 1, m + 1));
    for (i, &x) in b.iter().enumerate() {
        a[(0, i + 1)] = x;
        a[(i + 1, 0)] = x;
    }
    a.slice_mut(s![1.., 1..]).assign(&(0.5 * (g + &g.t())));
    let (w, z) = eigh_dc(&a, Uplo::Upper)
        .map_err(|e| FerricError::Lapack(format!("{WHO}: subspace diagonalization failed: {e}")))?;
    Ok((w[0], z.index_axis(Axis(1), 0).to_vec()))
}
