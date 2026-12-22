//! Preconditioners: from a residual to the next search direction.

use crate::vecops::zip_apply;
use ferric_tensors::store::LaneDot;

/// Smallest `|D − θ|` a diagonal preconditioner divides by.
pub const PRECOND_FLOOR: f64 = 1e-8;

/// Turns the residual `r` of the pair `(θ, x)` into a correction, in place.
pub trait Preconditioner {
    /// `r` holds `A x − θ x` on entry and the correction on return. Its overall
    /// sign and length do not matter.
    fn correct(&self, theta: f64, x: &[f64], r: &mut [f64]);
}

/// `d` moved away from zero to magnitude [`PRECOND_FLOOR`], keeping its sign.
fn floored(d: f64) -> f64 {
    if d.abs() < PRECOND_FLOOR {
        PRECOND_FLOOR.copysign(d)
    } else {
        d
    }
}

/// Davidson's diagonal correction `t = (D − θ)⁻¹ r`.
pub struct Jacobi<'a>(pub &'a [f64]);

impl Preconditioner for Jacobi<'_> {
    fn correct(&self, theta: f64, _x: &[f64], r: &mut [f64]) {
        zip_apply(r, self.0, |t, d| *t /= floored(d - theta));
    }
}

/// Olsen's diagonal correction `t = P r − ε P x`, `P = (θ − D)⁻¹`, with
/// `ε = xᵀ P r / xᵀ P x` so that `xᵀ t = 0`.
///
/// The plain `P r` stalls when the root's eigenvector lives on a block of
/// equal orbital differences whose value is the eigenvalue itself
/// (`A u = D u = λ u`, e.g. a coupling-free combination of a degenerate
/// π → π* set): there `P r ≈ −x` plus the leakage amplified by
/// `1/(θ − λ)` on that same block, so almost every new direction is
/// already spanned. Removing the `x` part first keeps the step in the
/// complement. `ε` is skipped when `xᵀ P x` is not finite or vanishes.
pub struct Olsen<'a>(pub &'a [f64]);

impl Preconditioner for Olsen<'_> {
    fn correct(&self, theta: f64, x: &[f64], r: &mut [f64]) {
        olsen_correction(theta, self.0, x, r);
    }
}

/// [`Olsen`]'s `t`, in place of `r`.
fn olsen_correction(theta: f64, diag: &[f64], x: &[f64], r: &mut [f64]) {
    let mut px = x.to_vec();
    zip_apply(r, diag, |t, d| *t /= floored(theta - d));
    zip_apply(&mut px, diag, |t, d| *t /= floored(theta - d));
    let den = LaneDot::dot(x, &px);
    let eps = LaneDot::dot(x, r) / den;
    if den.is_finite() && den != 0.0 && eps.is_finite() {
        zip_apply(r, &px, |t, p| *t -= eps * p);
    }
}
