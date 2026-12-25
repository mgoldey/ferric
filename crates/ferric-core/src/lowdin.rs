//! Symmetric (Löwdin) orthonormalization: the one routine every method calls.
//!
//! # The rule for nearly dependent columns
//!
//! `C (Cᵀ S C)^{-1/2}` divides by the square roots of the eigenvalues of the
//! Gram matrix `M = Cᵀ S C`. Rounding perturbs those eigenvalues by about
//! `ε λ_max` (`ε = 2⁻⁵²`), so one pass leaves columns that miss orthonormality
//! by about `ε κ`, `κ = λ_max/λ_min`.
//!
//! * `λ_min <= 8 ε λ_max` is refused: the eigenvalue cannot be told from zero,
//!   so the columns are linearly dependent in double precision and the
//!   direction it scales up is rounding noise.
//! * Otherwise, while `ε κ > 1e-10`, the result is orthonormalized again. The
//!   second pass starts from columns that are already nearly orthonormal, so
//!   it ends at rounding error whatever `κ` was.
//!
//! The bound is relative, so it does not depend on the scale of `C`, and no
//! caller has its own. It cannot see that a *whole* set is rounding noise: the
//! Gram matrix of one vector has `κ = 1` at any length. A caller whose columns
//! are what is left of longer ones (a projection) knows that length and tests
//! [`SpectrumEnds::resolved_at`] it.

use crate::error::FerricError;
use crate::linalg::{eigh_dc, Uplo};
use ndarray::{Array2, Axis};

/// A smallest eigenvalue at or below this many `ε λ_max` is zero to rounding.
const ZERO_EIGENVALUE_ULPS: f64 = 8.0;

/// Largest `ε κ`, the size of the orthonormality error of one pass, that is not
/// orthonormalized again.
const ONE_PASS_ERROR: f64 = 1e-10;

/// Two passes are enough for every set the rule accepts; more means the input
/// was not what `eigh` can resolve.
const MAX_PASSES: usize = 4;

/// Extreme eigenvalues of a symmetric positive definite matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectrumEnds {
    /// Smallest eigenvalue.
    pub smallest: f64,
    /// Largest eigenvalue.
    pub largest: f64,
}

impl SpectrumEnds {
    /// `λ_max/λ_min`, 1 for an empty matrix.
    pub fn condition(&self) -> f64 {
        self.largest / self.smallest
    }

    /// Whether the smallest eigenvalue can be told from zero beside the largest
    /// one and beside `scale`, the squared length the columns had before
    /// something was subtracted from them (0 if nothing was). False for NaN.
    pub fn resolved_at(&self, scale: f64) -> bool {
        let zero = ZERO_EIGENVALUE_ULPS * f64::EPSILON;
        self.smallest > 0.0 && self.smallest > zero * self.largest && self.smallest > zero * scale
    }

    /// Whether one pass of Löwdin orthonormalization at this conditioning is
    /// off by more than rounding a method would tolerate.
    pub fn nearly_dependent(&self) -> bool {
        f64::EPSILON * self.condition() > ONE_PASS_ERROR
    }
}

/// Orthonormal columns and how well conditioned the set they came from was.
#[derive(Debug, Clone)]
pub struct Lowdin {
    /// `C (Cᵀ S C)^{-1/2}`.
    pub vectors: Array2<f64>,
    /// Extreme eigenvalues of the Gram matrix `Cᵀ S C` of the input.
    pub gram: SpectrumEnds,
    /// Orthonormalization passes run: 1 for a well-conditioned set.
    pub passes: usize,
}

impl Lowdin {
    /// The columns, after printing a warning that names `who` when the input
    /// was so nearly dependent that one pass was not enough.
    pub fn into_vectors_warning(self, who: &str) -> Array2<f64> {
        if self.passes > 1 {
            eprintln!(
                "WARNING: {who}: the vectors to orthonormalize are nearly linearly dependent \
                 (eigenvalues of C^T S C from {:.3e} to {:.3e}, condition number {:.1e}); \
                 orthonormalized in {} passes",
                self.gram.smallest,
                self.gram.largest,
                self.gram.condition(),
                self.passes
            );
        }
        self.vectors
    }
}

/// `A^{-1/2} = U diag(λ^{-1/2}) Uᵀ` of a symmetric positive definite `A` (its
/// two triangles are averaged) and the ends of its spectrum. A symmetric matrix
/// function, so the eigensolver's choice of vectors in a degenerate subspace
/// does not reach the result.
///
/// # Errors
///
/// An eigenvalue that is zero to rounding, negative or NaN (see the module
/// documentation).
pub fn symmetric_inverse_sqrt(a: &Array2<f64>) -> Result<(Array2<f64>, SpectrumEnds), FerricError> {
    if a.is_empty() {
        let ends = SpectrumEnds {
            smallest: 1.0,
            largest: 1.0,
        };
        return Ok((a.clone(), ends));
    }
    let (evals, evecs) = eigh_dc(&(0.5 * (a + &a.t())), Uplo::Upper)?;
    let ends = SpectrumEnds {
        smallest: evals[0],
        largest: evals[evals.len() - 1],
    };
    if !ends.resolved_at(0.0) {
        return Err(FerricError::Lapack(format!(
            "inverse square root: the matrix is near-singular, not positive definite to double \
             precision (eigenvalues from {:.3e} to {:.3e})",
            ends.smallest, ends.largest
        )));
    }
    let mut scaled = evecs.clone();
    for (mut col, &l) in scaled.axis_iter_mut(Axis(1)).zip(&evals) {
        col *= 1.0 / l.sqrt();
    }
    Ok((scaled.dot(&evecs.t()), ends))
}

/// Löwdin-orthonormalize the columns of `c` in the metric `s`:
/// `C (Cᵀ S C)^{-1/2}`, the orthonormal set closest to `C`.
///
/// Two (or, for a nearly dependent set, four) products with `s` and an
/// eigensolve of the number of columns.
///
/// # Errors
///
/// Columns that are linearly dependent in double precision; `who` names the
/// caller in the message. See the module documentation for the rule.
pub fn lowdin_orthonormalize(
    c: &Array2<f64>,
    s: &Array2<f64>,
    who: &str,
) -> Result<Lowdin, FerricError> {
    let pass = |c: &Array2<f64>| -> Result<(Array2<f64>, SpectrumEnds), FerricError> {
        let (m, ends) = symmetric_inverse_sqrt(&c.t().dot(&s.dot(c))).map_err(|e| {
            FerricError::General(format!(
                "{who}: cannot orthonormalize a near-singular set of {} vectors: they are \
                 linearly dependent ({e})",
                c.ncols()
            ))
        })?;
        Ok((c.dot(&m), ends))
    };
    let (mut vectors, gram) = pass(c)?;
    let (mut ends, mut passes) = (gram, 1);
    while ends.nearly_dependent() {
        if passes == MAX_PASSES {
            return Err(FerricError::General(format!(
                "{who}: Löwdin orthonormalization did not settle in {MAX_PASSES} passes \
                 (condition number {:.1e})",
                gram.condition()
            )));
        }
        (vectors, ends) = pass(&vectors)?;
        passes += 1;
    }
    Ok(Lowdin {
        vectors,
        gram,
        passes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::max_abs_or_nan;
    use ndarray::array;

    fn metric(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| 0.3_f64.powi((i as i32 - j as i32).abs()))
    }

    /// Two columns at an angle that makes the smaller Gram eigenvalue `~ d²/2`,
    /// beside an independent third one.
    fn columns(n: usize, d: f64) -> Array2<f64> {
        let mut c = Array2::zeros((n, 3));
        c[(0, 0)] = 1.0;
        c[(0, 1)] = 1.0;
        c[(1, 1)] = d;
        c[(3, 2)] = 1.0;
        c
    }

    fn defect(u: &Array2<f64>, s: &Array2<f64>) -> f64 {
        let g = u.t().dot(s).dot(u) - Array2::<f64>::eye(u.ncols());
        max_abs_or_nan(g.iter())
    }

    /// The result is orthonormal to rounding from well conditioned to the edge
    /// of what is accepted; one pass alone would miss by about `ε κ`.
    #[test]
    fn orthonormal_at_every_accepted_conditioning() {
        let s = metric(6);
        for (d, passes) in [(1.0, 1), (1e-2, 1), (1e-4, 2), (1e-5, 2), (1e-6, 2)] {
            let r = lowdin_orthonormalize(&columns(6, d), &s, "test").unwrap();
            assert_eq!(r.passes, passes, "d = {d}: {:?}", r.gram);
            let bound = if passes == 1 { 1e-10 } else { 1e-13 };
            assert!(defect(&r.vectors, &s) < bound, "d = {d}");
            assert!(r.gram.condition() >= 1.0);
        }
    }

    /// The smaller eigenvalue of two unit vectors with overlap `o` is `1 − o`.
    #[test]
    fn the_spectrum_is_the_one_of_the_input() {
        let c = array![[1.0, 0.6], [0.0, 0.8]];
        let r = lowdin_orthonormalize(&c, &Array2::eye(2), "test").unwrap();
        assert!((r.gram.smallest - 0.4).abs() < 1e-15);
        assert!((r.gram.largest - 1.6).abs() < 1e-15);
        assert!((r.gram.condition() - 4.0).abs() < 1e-14);
    }

    #[test]
    fn dependent_and_nan_columns_are_refused_at_any_scale() {
        let s = metric(6);
        for scale in [1e-6, 1.0, 1e6] {
            let c = scale * columns(6, 1e-9);
            let e = lowdin_orthonormalize(&c, &s, "a caller").unwrap_err();
            let e = e.to_string();
            assert!(e.contains("a caller") && e.contains("near-singular"), "{e}");
            assert!(lowdin_orthonormalize(&(scale * columns(6, 0.5)), &s, "t").is_ok());
        }
        let mut c = columns(6, 0.5);
        c[(2, 2)] = f64::NAN;
        assert!(lowdin_orthonormalize(&c, &s, "t").is_err());
        assert!(symmetric_inverse_sqrt(&array![[1.0, 0.0], [0.0, -1.0]]).is_err());
        assert!(symmetric_inverse_sqrt(&Array2::zeros((2, 2))).is_err());
    }

    #[test]
    fn no_columns_are_returned_as_they_are() {
        let r = lowdin_orthonormalize(&Array2::zeros((4, 0)), &metric(4), "t").unwrap();
        assert_eq!((r.vectors.dim(), r.passes), ((4, 0), 1));
    }
}
