//! Power iteration, for a cheap estimate of the largest eigenvalue.

use ndarray::Array1;

/// The Rayleigh quotient `xᵀ A x / xᵀ x` after `steps` steps of power iteration
/// with the symmetric positive semidefinite `apply` from `start`: a lower bound
/// on the largest eigenvalue up to rounding, however few the steps, and close
/// to it when the start has a component there. Not a converged eigenvalue.
///
/// `None` for no steps, or when an iterate vanishes or is not finite.
pub fn power_lower_bound(
    start: Array1<f64>,
    steps: usize,
    mut apply: impl FnMut(&Array1<f64>) -> Array1<f64>,
) -> Option<f64> {
    let mut x = start;
    let mut quotient = None;
    for _ in 0..steps {
        let y = apply(&x);
        let length = y.dot(&y).sqrt();
        if !(length.is_finite() && length > 0.0) {
            return None;
        }
        quotient = Some(x.dot(&y) / x.dot(&x));
        x = y / length;
    }
    quotient
}
