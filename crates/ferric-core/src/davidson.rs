//! What the response eigensolves share outside the solvers themselves: start
//! vectors, settings, outcome, workspace size and error texts. The solvers are
//! in `ferric_solve` (`response` for the symmetric problems, `casida` for the
//! general Casida one), which this crate cannot depend on.
//!
//! # Start vectors
//!
//! They sit on the lowest diagonal elements, at least
//! `max(2·n_roots, n_roots + 8)` of them and every diagonal element tied with
//! the last one taken (a degenerate pair of orbital differences is never
//! split). Each also carries a small deterministic dense part, so the subspace
//! reaches every symmetry block (see [`guess_vectors`]).

use crate::FerricError;
use ndarray::{Array1, Array2};

/// Ritz values at or below this are not roots (the dense path's cut).
pub const POSITIVE_ROOT: f64 = 1e-10;

/// An `Ω²` below `−NEGATIVE_OMEGA_SQ` (Ha²) is an instability of the
/// reference in the run's spin channel, refused rather than dropped from the
/// root list. The dense path's positive-root cut, mirrored.
pub const NEGATIVE_OMEGA_SQ: f64 = POSITIVE_ROOT;

/// What the roots a `method` run finds at or below zero mean, for its output
/// and its certificate; `None` when there are none. `left_out`: the run's
/// excitation energies do not hold them.
pub fn nonpositive_text(method: &str, roots: &[f64], left_out: bool) -> Option<String> {
    let lowest = roots.first()?;
    let left_out = if left_out {
        ", left out of the excitation energies"
    } else {
        ""
    };
    Some(format!(
        "{method} has {} root(s) at or below zero (lowest {lowest:.6} Ha){left_out}: a negative \
         one means the reference is not the lowest SCF solution (check it with the SCF stability \
         analysis)",
        roots.len()
    ))
}

/// Print [`nonpositive_text`] on stderr (rank 0).
pub fn warn_nonpositive(method: &str, roots: &[f64], left_out: bool) {
    if let Some(text) = nonpositive_text(method, roots, left_out) {
        if crate::parallel::ParallelContext::default().is_root() {
            eprintln!("[ferric] warning: {text}");
        }
    }
}

/// The error for a Casida `Ω² < 0` (`book/src/19-tddft/05-triplets.md#triplets-spin-blocks`).
pub fn negative_omega_sq_error(w2: f64) -> FerricError {
    FerricError::General(format!(
        "TDDFT: Casida has an imaginary root (Omega^2 = {w2:.6e} Ha^2): A+B is not \
         positive definite, so the reference is unstable in this spin channel (for \
         spin = triplet, a triplet instability). Refused rather than dropped from the \
         roots; TDA has no such failure."
    ))
}

/// A correction whose norm after two Gram–Schmidt passes is below this
/// fraction of its norm before is treated as already spanned (two passes
/// leave a spanned vector at ~1e-16·√m relative size).
const NULL_DIRECTION_REL: f64 = 1e-10;

/// Iteration controls of a Davidson solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DavidsonSettings {
    /// Converged when every target root's residual norm is at or below this
    /// (Hartree; see `ferric_solve::casida` for the Casida residual). The energy
    /// error of a converged root is second order, `≲ ‖r‖² / gap`.
    pub conv_tol: f64,
    /// Iteration cap; reaching it with an unconverged root is an error.
    pub max_iter: usize,
    /// Largest subspace before a collapse onto the current Ritz vectors.
    /// `None`: `max(n_guess + 10·n_roots, 50)`. Capped at the dimension.
    pub max_space: Option<usize>,
}

impl Default for DavidsonSettings {
    fn default() -> Self {
        Self {
            conv_tol: 1e-6,
            max_iter: 100,
            max_space: None,
        }
    }
}

/// Converged roots of a Davidson solve.
#[derive(Debug, Clone)]
pub struct DavidsonOutcome {
    /// The lowest `n_roots` positive eigenvalues (ω for TDA, Ω for Casida),
    /// ascending.
    pub eigenvalues: Array1<f64>,
    /// Ritz values at or below [`POSITIVE_ROOT`] in the last subspace, ascending
    /// (TDA and ADC(2) only; a negative Casida `Ω²` is an error): not converged,
    /// each an upper bound on an eigenvalue.
    pub nonpositive: Vec<f64>,
    /// Column n: TDA `X_n` (unit norm); Casida `(X+Y)_n` with
    /// `(X+Y)·(X−Y) = 1`.
    pub vectors: Array2<f64>,
    /// Final residual norm of each root.
    pub residuals: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
    /// Vectors the product was applied to, in total.
    pub products: usize,
}

/// Guess vectors for `n_roots` roots in `dim` dimensions before ties of the
/// diagonal at the cut are taken in: `max(2 n_roots, n_roots + 8)`, at most
/// `dim`.
pub fn guess_floor(n_roots: usize, dim: usize) -> usize {
    n_roots
        .saturating_mul(2)
        .max(n_roots.saturating_add(8))
        .min(dim)
}

/// Number of guess vectors for `n_roots` roots in `dim` dimensions with
/// diagonal `diag`, and their indices (lowest diagonal first, ties at the
/// cut included).
pub fn guess_indices(diag: &Array1<f64>, n_roots: usize) -> Vec<usize> {
    let dim = diag.len();
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]).then(a.cmp(&b)));
    let mut n = guess_floor(n_roots, dim);
    while n < dim && (diag[order[n]] - diag[order[n - 1]]).abs() <= 1e-8 {
        n += 1;
    }
    order.truncate(n);
    order
}

/// Relative size of the dense part of each guess vector (see [`guess_vectors`]).
const GUESS_SPREAD: f64 = 0.1;

/// Orthonormalized unit vectors on `idx`, each first given a deterministic
/// dense part (elements uniform in `±GUESS_SPREAD/√dim`, norm about
/// `GUESS_SPREAD/√3`).
///
/// Neither the products nor the diagonal preconditioner mix point-group
/// irreps, so a subspace grown from pure unit vectors never reaches an irrep
/// none of them belongs to, and a low root there is skipped while every
/// returned root converges. The dense part gives each guess a component in
/// every irrep.
pub fn guess_vectors(dim: usize, idx: &[usize]) -> Array2<f64> {
    let amp = GUESS_SPREAD / (dim as f64).sqrt();
    let mut v = Array2::from_shape_fn((dim, idx.len()), |(i, k)| {
        amp * splitmix_unit(((k as u64) << 32) | i as u64)
    });
    for (k, &i) in idx.iter().enumerate() {
        v[(i, k)] += 1.0;
    }
    orthonormalize_against(&Array2::zeros((dim, 0)), v)
}

/// A deterministic value in [−1, 1) from `seed` (one SplitMix64 step).
fn splitmix_unit(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// Columns of each subspace block (`B`, `A B`, ...) a solve for `n_roots`
/// roots in `dim` dimensions allocates at most: the lower bound of the guess
/// count (ties at the cut can add a few, see [`guess_count`]), the subspace
/// cap, and the `2 * n_roots` columns a restart can append beyond it (the
/// collapse keeps the target directions and the corrections are then appended
/// without a second width check: one per unconverged root for the
/// Tamm-Dancoff solver, two (`X+Y` and `X-Y`) for the Casida one, so the
/// larger bound covers both), sized by the same rules as the solvers in
/// `ferric_solve` so a caller's memory charge cannot be smaller than the
/// solver's workspace. `n_roots` is clamped to `dim` first, so a huge request
/// cannot overflow.
pub fn workspace_columns(settings: &DavidsonSettings, n_roots: usize, dim: usize) -> usize {
    let n_roots = n_roots.min(dim);
    resolve_space(settings, guess_floor(n_roots, dim), n_roots, dim)
        .saturating_add(n_roots.saturating_mul(2))
        .min(dim)
}

/// The number of guess vectors a solve for `n_roots` roots with diagonal
/// `diag` starts from: [`workspace_columns`] assumes the lower bound, and a
/// tied diagonal (equal entries at the cut) raises it. A caller that reserves
/// memory for the lower bound reserves the difference once the diagonal is
/// known.
pub fn guess_count(diag: &Array1<f64>, n_roots: usize) -> usize {
    guess_indices(diag, n_roots.min(diag.len())).len()
}

/// The subspace cap of a solve started from `n_guess` vectors: the request or
/// its default, at least one block of corrections above the guess, at most `dim`.
pub fn resolve_space(s: &DavidsonSettings, n_guess: usize, n_roots: usize, dim: usize) -> usize {
    s.max_space
        .unwrap_or_else(|| n_guess.saturating_add(n_roots.saturating_mul(10)).max(50))
        .max(n_guess.saturating_add(n_roots))
        .min(dim)
}

/// Orthonormalize the columns of `t` against the orthonormal columns of `v`
/// and among themselves (two classical Gram–Schmidt passes); columns that are
/// already spanned are dropped. Returns the surviving columns.
fn orthonormalize_against(v: &Array2<f64>, t: Array2<f64>) -> Array2<f64> {
    let mut kept: Vec<Array1<f64>> = Vec::new();
    for col in t.columns() {
        let mut c = col.to_owned();
        let n0 = c.dot(&c).sqrt();
        if n0 == 0.0 || !n0.is_finite() {
            continue;
        }
        c /= n0;
        for _ in 0..2 {
            if v.ncols() > 0 {
                let proj = v.t().dot(&c);
                c -= &v.dot(&proj);
            }
            for k in &kept {
                let p = k.dot(&c);
                c.scaled_add(-p, k);
            }
        }
        let n1 = c.dot(&c).sqrt();
        if n1 > NULL_DIRECTION_REL {
            c /= n1;
            kept.push(c);
        }
    }
    drop(t);
    let dim = v.nrows();
    let mut out = Array2::<f64>::zeros((dim, kept.len()));
    for (k, c) in kept.into_iter().enumerate() {
        out.column_mut(k).assign(&c);
    }
    out
}

fn residual_list(residuals: &[f64]) -> String {
    let listed: Vec<String> = residuals.iter().map(|r| format!("{r:.2e}")).collect();
    listed.join(", ")
}

/// The error of a subspace that can grow no further with a root unconverged.
pub fn stalled_error(kind: &str, m: usize, dim: usize, residuals: &[f64], tol: f64) -> FerricError {
    FerricError::General(format!(
        "{kind} Davidson: the subspace ({m} of {dim} dimensions) cannot grow, with root \
         residuals [{}] above conv_tol {tol:e}",
        residual_list(residuals)
    ))
}

/// The error of a solve that ran out of iterations.
pub fn unconverged_error(kind: &str, iters: usize, residuals: &[f64], tol: f64) -> FerricError {
    FerricError::General(format!(
        "{kind} Davidson did not converge in {iters} iterations: root residuals [{}] \
         against conv_tol {tol:e}. Raise the iteration cap, or use the dense solver",
        residual_list(residuals)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches: the workspace bound counting one restart correction per root
    /// where the Casida solver appends two (`X+Y` and `X-Y`): with a tight
    /// `max_space` the collapse keeps `resolve_space` columns and the appended
    /// corrections then reach `retained + 2 * n_roots`.
    #[test]
    fn workspace_bound_covers_two_casida_corrections_per_root() {
        let settings = DavidsonSettings {
            max_space: Some(1),
            ..DavidsonSettings::default()
        };
        // 5 roots: 13 guesses, retained space max(1, 13 + 5) = 18, plus 2 * 5.
        assert_eq!(workspace_columns(&settings, 5, 80), 28);
        // Never above the dimension, and a huge request cannot overflow.
        assert_eq!(workspace_columns(&settings, 5, 20), 20);
        assert_eq!(workspace_columns(&settings, usize::MAX, 30), 30);
    }
}
