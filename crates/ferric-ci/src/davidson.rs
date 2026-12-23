//! The lowest CAS-CI root: the workspace's symmetric Davidson
//! ([`ferric_solve::davidson_symmetric`]) with one tracked root, the CI
//! diagonal as preconditioner `t = r / (H_ii - lambda)`, and a caller-supplied
//! CI matvec (`sigma = H c`; the driver passes
//! [`crate::sigma::DirectSigma::apply`]).

use ferric_core::FerricError;
use ferric_solve::{
    davidson_symmetric, Expand, FnOperator, Jacobi, NullDirection, Outcome, Restart,
    SymmetricOptions,
};
use ferric_tensors::store::Tier;

/// Result of the CI Davidson solve for the lowest root.
#[derive(Debug, Clone, PartialEq)]
pub struct CiDavidsonResult {
    /// Lowest eigenvalue (total active-space energy incl. e_core, since e_core
    /// is folded into the Hamiltonian diagonal).
    pub eigenvalue: f64,
    /// Corresponding normalized CI eigenvector, length n_det.
    pub eigenvector: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
    /// Whether the residual norm fell below `conv_thresh`.
    pub converged: bool,
}

/// Find the lowest eigenpair of the CI Hamiltonian defined implicitly by the
/// `matvec` closure (`sigma = H c`) and the diagonal `diag` (H_ii, used for
/// preconditioning and the initial guess).
///
/// * `ndet` — dimension of the CI space.
/// * `matvec` — computes `H c` for a coefficient vector `c` (length ndet).
/// * `diag` — the Hamiltonian diagonal, length ndet.
/// * `conv_thresh` — residual-norm convergence threshold.
/// * `max_subspace` — maximum subspace size before a collapse/restart.
/// * `max_iter` — hard iteration cap.
///
/// Per iteration this costs one sigma call plus `O(m · N_det)` vector work at
/// subspace size `m`; a restart costs no sigma call. The result is the same for
/// every rayon thread count.
pub fn davidson_lowest<F>(
    ndet: usize,
    matvec: F,
    diag: &[f64],
    conv_thresh: f64,
    max_subspace: usize,
    max_iter: usize,
) -> Result<CiDavidsonResult, FerricError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    davidson_lowest_from(
        ndet,
        matvec,
        diag,
        None,
        conv_thresh,
        max_subspace,
        max_iter,
    )
}

/// [`davidson_lowest`] started from `guess` (length `ndet`, need not be
/// normalized) instead of the unit vector on the lowest diagonal element.
/// `None` is exactly [`davidson_lowest`]. A selected-CI loop that grows its
/// space by a few determinants per macro-iteration passes the previous root
/// padded with first-order amplitudes, which saves most of the matvecs. A
/// zero, non-finite or wrong-length guess falls back to the default start.
pub fn davidson_lowest_from<F>(
    ndet: usize,
    matvec: F,
    diag: &[f64],
    guess: Option<&[f64]>,
    conv_thresh: f64,
    max_subspace: usize,
    max_iter: usize,
) -> Result<CiDavidsonResult, FerricError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    if ndet == 0 {
        return Err(FerricError::General(
            "CI Davidson: empty determinant space".to_string(),
        ));
    }
    // Trivial 1x1 space.
    if ndet == 1 {
        let e = diag[0];
        return Ok(CiDavidsonResult {
            eigenvalue: e,
            eigenvector: vec![1.0],
            iterations: 0,
            converged: true,
        });
    }

    let opts = SymmetricOptions {
        n_roots: 1,
        n_track: 1,
        conv_tol: conv_thresh,
        max_iter,
        max_space: max_subspace.max(2).min(ndet),
        keep: 1,
        restart: Restart::ExpandThenCollapse,
        expand: Expand::Unconverged,
        // Relative: the correction's size follows the residual, so an absolute
        // cut would stop the solve once the residual itself reached it.
        null_direction: NullDirection::Relative(1e-10),
        root_floor: None,
        accept_full_space: false,
        tier: Tier::Memory,
    };
    let start = match guess {
        Some(g)
            if g.len() == ndet
                && g.iter().all(|x| x.is_finite())
                && g.iter().any(|&x| x != 0.0) =>
        {
            g.to_vec()
        }
        _ => {
            // The determinant with the lowest diagonal element.
            let mut lowest = 0usize;
            for (i, &d) in diag.iter().enumerate() {
                if d < diag[lowest] {
                    lowest = i;
                }
            }
            let mut v = vec![0.0f64; ndet];
            v[lowest] = 1.0;
            v
        }
    };
    let mut op = FnOperator::new(|x: &[&[f64]]| Ok(x.iter().map(|c| matvec(c)).collect()));
    let (pairs, converged) = match davidson_symmetric(&mut op, &Jacobi(diag), vec![start], &opts)? {
        Outcome::Converged(pairs, _) => (pairs, true),
        // The caller gets the best pair, marked, and may solve densely instead.
        Outcome::Unconverged(u) => (u.best, false),
    };
    let mut vectors = pairs.vectors;
    Ok(CiDavidsonResult {
        eigenvalue: pairs.eigenvalues[0],
        eigenvector: vectors.swap_remove(0),
        iterations: pairs.iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2};
    use ndarray_linalg::{Eigh, UPLO};

    /// Diagonal 0..n plus a small symmetric coupling: the correction
    /// r/(H_ii − θ) is about as small as the residual, so a solve asked for a
    /// residual below 1e-10 must keep going once the residual reaches it.
    fn spread_matrix(n: usize) -> Array2<f64> {
        let mut h = Array2::<f64>::zeros((n, n));
        let mut st = 0x2545_f491_4f6c_dd1du64;
        for i in 0..n {
            h[(i, i)] = i as f64;
            for j in 0..i {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = 1e-2 * (((st >> 11) as f64) / (1u64 << 53) as f64 - 0.5);
                h[(i, j)] = x;
                h[(j, i)] = x;
            }
        }
        h
    }

    /// `‖Hx − θx‖` of a returned eigenpair.
    fn residual(h: &Array2<f64>, r: &CiDavidsonResult) -> f64 {
        let x = Array1::from(r.eigenvector.clone());
        let res = &h.dot(&x) - &(r.eigenvalue * &x);
        res.dot(&res).sqrt()
    }

    /// The null-direction exit (the correction is already spanned, so the
    /// subspace cannot grow) stops an unconverged solve. The operator is
    /// `H + E` with `E` antisymmetric of size 1e-6, so no Ritz pair has a
    /// residual near round-off: a solve asked for 1e-300 grows the subspace
    /// to the full space and leaves through that exit at a floor `r0` of the
    /// order of `E`. Thresholds from `r0/5` to `r0/2` are below that floor
    /// and must not be reported met.
    #[test]
    fn null_direction_exit_is_not_converged() {
        let n = 16;
        let h = spread_matrix(n);
        let mut a = h.clone();
        for i in 0..n {
            for j in 0..i {
                let e = 1e-6 * (((i * 7 + j * 3) % 11) as f64 - 5.0) / 5.0;
                a[(i, j)] += e;
                a[(j, i)] -= e;
            }
        }
        let diag: Vec<f64> = (0..n).map(|i| a[(i, i)]).collect();
        let mv = |c: &[f64]| a.dot(&Array1::from(c.to_vec())).to_vec();
        let floor = davidson_lowest(n, mv, &diag, 1e-300, n, 100).unwrap();
        assert!(!floor.converged, "1e-300 reported met");
        let r0 = residual(&a, &floor);
        assert!(r0 > 1e-9, "floor residual {r0:e} is not above round-off");
        for f in [0.2, 0.3, 0.5] {
            let thresh = f * r0;
            let r = davidson_lowest(n, mv, &diag, thresh, n, 100).unwrap();
            assert!(
                !r.converged,
                "converged at threshold {thresh:e}, residual {:e} (floor {r0:e})",
                residual(&a, &r)
            );
        }
    }

    #[test]
    fn reaches_a_residual_below_the_correction_size() {
        let n = 16;
        let h = spread_matrix(n);
        let diag: Vec<f64> = (0..n).map(|i| h[(i, i)]).collect();
        let mv = |c: &[f64]| h.dot(&Array1::from(c.to_vec())).to_vec();
        let thresh = 1e-13;
        let r = davidson_lowest(n, mv, &diag, thresh, n, 100).unwrap();
        assert!(
            r.converged,
            "not converged after {} iterations",
            r.iterations
        );
        let x = Array1::from(r.eigenvector.clone());
        let res = &h.dot(&x) - &(r.eigenvalue * &x);
        assert!(res.dot(&res).sqrt() < thresh);
        let (evals, _) = h.eigh(UPLO::Upper).unwrap();
        assert!((r.eigenvalue - evals[0]).abs() < 1e-12);
    }
}
