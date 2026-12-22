//! What an iterative solve of `A x = b` ends with.

use ferric_core::FerricError;

/// The iterate a linear solve stopped at.
#[derive(Debug, Clone)]
pub struct Solution<V> {
    /// The iterate.
    pub x: V,
    /// Updates of `x`.
    pub iterations: usize,
    /// Search or Krylov directions the operator was applied to. One more than
    /// `iterations` when the last direction was refused.
    pub products: usize,
    /// Size of the last residual, in the norm of the caller's stopping rule.
    pub residual: f64,
    /// The coefficients of a conjugate-gradient solve (empty for the others).
    pub trace: CgTrace,
}

/// The step coefficients of a conjugate-gradient solve: `alphas[k]` is the step
/// length of iteration `k`, `betas[k]` the direction update that followed it
/// (absent after the last step). They are the Lanczos coefficients of the
/// preconditioned operator, so they give its Ritz spectrum for free.
#[derive(Debug, Clone, Default)]
pub struct CgTrace {
    /// Step length of each iteration, in order.
    pub alphas: Vec<f64>,
    /// Direction-update coefficient applied after each iteration but the last.
    pub betas: Vec<f64>,
}

/// Why a linear solve stopped without converging.
#[derive(Debug, Clone)]
pub enum Halt<V> {
    /// The curvature rule refused the search direction `p`; no step was taken
    /// along it.
    Curvature {
        /// The direction.
        p: V,
        /// `pᵀ A p`.
        pap: f64,
    },
    /// A scalar of the recurrence is not finite. The iterate is the last one
    /// reached with finite coefficients.
    Breakdown {
        /// `pᵀ A p` of the last direction.
        pap: f64,
        /// `rᵀ M⁻¹ r` when it stopped.
        rz: f64,
    },
    /// The iteration cap.
    MaxIterations,
}

/// What a linear solve ended with. An iterate that is not converged can only be
/// reached through [`Stopped`](LinearOutcome::Stopped), with the reason.
#[derive(Debug, Clone)]
#[must_use = "an unconverged solve is reported here, not as an error"]
pub enum LinearOutcome<V> {
    /// The stopping rule was met.
    Converged(Solution<V>),
    /// It was not.
    Stopped(Solution<V>, Halt<V>),
}

impl<V> LinearOutcome<V> {
    /// The converged solution, or the reason it is missing as an error naming
    /// the solve as `what`.
    ///
    /// # Errors
    ///
    /// The solve did not converge.
    pub fn converged(self, what: &str) -> Result<Solution<V>, FerricError> {
        let (s, why) = match self {
            LinearOutcome::Converged(s) => return Ok(s),
            LinearOutcome::Stopped(s, why) => (s, why),
        };
        let (it, res) = (s.iterations, s.residual);
        Err(FerricError::Convergence(match why {
            Halt::Curvature { pap, .. } => format!(
                "{what}: curvature p·Ap = {pap:.3e} after {it} iterations (residual {res:.3e}); \
                 the operator is not positive definite"
            ),
            Halt::Breakdown { pap, rz } => format!(
                "{what}: not finite after {it} iterations (p·Ap = {pap:.3e}, r·z = {rz:.3e}, \
                 residual {res:.3e})"
            ),
            Halt::MaxIterations => {
                format!("{what}: did not converge in {it} iterations (residual {res:.3e})")
            }
        }))
    }
}
