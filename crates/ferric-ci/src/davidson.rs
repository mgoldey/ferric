//! The lowest CAS-CI root: the workspace's symmetric Davidson
//! ([`ferric_solve::davidson_symmetric`]) with the CI diagonal as
//! preconditioner `t = r / (H_ii - lambda)`, and a caller-supplied CI matvec
//! (`sigma = H c`; the driver passes [`crate::sigma::DirectSigma::apply`]).
//!
//! `H` and its diagonal keep every symmetry of the active space: the point
//! group and, at equal numbers of alpha and beta electrons, the exchange of the
//! two spins, which separates singlets from triplets. The iteration from one
//! start vector stays in that vector's symmetry, and at orbitals where the
//! lowest determinant has no part of the lowest root it converges to a higher
//! one with nothing in the residual to show it. [`lowest_root`] therefore also
//! solves from a block that reaches every symmetry, and returns the lower of
//! the two. CASSCF and selected CI check in that way at their first solve and
//! at their final state, and follow the root in between (CASSCF with
//! `followed_root`, selected CI from its last vector). Only the lowest root of a sector is offered in this crate; a caller
//! after another root must not use the checked solve, which returns the lowest.

use ferric_core::FerricError;
use ferric_solve::{
    davidson_symmetric, dense_start, Expand, FnOperator, Jacobi, NullDirection, Outcome, Restart,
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

/// Residual norm (Ha) the second root of [`lowest_root`] has to reach.
///
/// Measured on 15 CAS Hamiltonians of symmetric molecules (16 to 784
/// determinants, 40 dense start vectors each): the lowest root is found every
/// time at 1e-1, 1e-2 and 1e-3, at 30, 34 and 38 products a solve. The dense
/// vector finds it; the second root is there for a dense vector that happens to
/// hold little of it. With that part cut a hundredfold and more, one tracked
/// root misses 11 to 13 solves of 39, and two miss 8 or 9 at 1e-1, 7 or 8 at
/// 1e-2 and 3 to 5 at 1e-3.
pub const GUARD_THRESH: f64 = 1e-3;

/// Vectors a restart of [`lowest_root`] keeps, and roots it follows.
const N_TRACK: usize = 2;

/// Vectors of a Davidson basis at least: the kept ones and one correction.
pub(crate) const LEAST_SUBSPACE: usize = N_TRACK + 1;

/// The lowest eigenpair of the CI Hamiltonian, whatever symmetry it has
/// (module documentation). Arguments as [`davidson_lowest_from`].
///
/// Two solves:
///
/// 1. [`davidson_lowest_from`], from `guess` or the determinant with the lowest
///    diagonal element.
/// 2. A block solve from that determinant, whatever `guess` is, and a fixed
///    dense vector with weight on every determinant, damped as `1 / (H_ii - min H + 1)`. It converges its
///    lowest root to `conv_thresh` and follows a second one to [`GUARD_THRESH`].
///
/// The first solve's state is returned unless the second is lower by more than
/// `conv_thresh`. A residual of at most `conv_thresh` puts an eigenvalue that
/// close to the first solve's energy, so a larger drop is another, lower root.
/// The state returned therefore has the symmetry of its start to rounding, and
/// of a degenerate lowest level it is the state that belongs to the lowest
/// determinant or to the guess.
///
/// Converged means that both solves converged: a lowest root the second could
/// not confirm is returned as not converged. `iterations` are those of the solve
/// whose state is returned. A step of the block costs one sigma call for each
/// of the two roots still above its tolerance.
pub fn lowest_root<F>(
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
    if ndet <= 1 {
        return davidson_lowest_from(
            ndet,
            matvec,
            diag,
            guess,
            conv_thresh,
            max_subspace,
            max_iter,
        );
    }
    let own = davidson_lowest_from(
        ndet,
        &matvec,
        diag,
        guess,
        conv_thresh,
        max_subspace,
        max_iter,
    )?;
    let block = block_from_every_symmetry(ndet, matvec, diag, conv_thresh, max_subspace, max_iter)?;
    let lower = own.eigenvalue - block.eigenvalue > conv_thresh;
    if lower || (block.converged && !own.converged) {
        return Ok(block);
    }
    Ok(CiDavidsonResult {
        converged: own.converged && block.converged,
        ..own
    })
}

/// Overlap of the CI vectors of two nearby Hamiltonians below which they are
/// different states. One state followed through a step keeps an overlap near 1
/// and two states have one near 0.
const SAME_ROOT_OVERLAP: f64 = 0.5;

/// Whether two CI vectors over the same determinants are one state.
pub(crate) fn same_root(a: &[f64], b: &[f64]) -> bool {
    let overlap: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    overlap.abs() >= SAME_ROOT_OVERLAP
}

/// The root that `previous`, the vector of a nearby Hamiltonian over the same
/// determinants, belongs to.
///
/// The solve starts from the lowest determinant, not from `previous`: a start
/// from the last vector carries its rounding errors into every later step, and
/// they leave a symmetric state after enough of them (water CAS(6,6)/cc-pVDZ
/// left its saddle, after 51 steps on one route and 58 on another). Only where
/// that solve ends in another state, or does not converge, is `previous` the
/// start of a second one, and the lower of the two is returned.
pub(crate) fn followed_root<F>(
    ndet: usize,
    matvec: F,
    diag: &[f64],
    previous: &[f64],
    conv_thresh: f64,
    max_subspace: usize,
    max_iter: usize,
) -> Result<CiDavidsonResult, FerricError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let solve = |start| {
        davidson_lowest_from(
            ndet,
            &matvec,
            diag,
            start,
            conv_thresh,
            max_subspace,
            max_iter,
        )
    };
    let own = solve(None)?;
    if own.converged && same_root(&own.eigenvector, previous) {
        return Ok(own);
    }
    let other = solve(Some(previous))?;
    let lower = own.eigenvalue - other.eigenvalue > conv_thresh;
    let better = other.converged && !own.converged;
    Ok(if lower || better { other } else { own })
}

/// The second solve of [`lowest_root`] by itself: the check a caller that
/// follows one root through many Hamiltonians makes at the last of them.
///
/// It never starts from a converged root: the second vector then settles on
/// some higher state more often and the check misses (1 of 70 solves of the
/// cases of [`GUARD_THRESH`] at the same tolerances, against none).
pub(crate) fn block_from_every_symmetry<F>(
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
    let floor = diag.iter().copied().fold(f64::INFINITY, f64::min);
    let mut dense = dense_start(ndet);
    for (x, d) in dense.iter_mut().zip(diag) {
        *x /= d - floor + 1.0;
    }
    let opts = SymmetricOptions {
        n_track: N_TRACK,
        guard_tol: Some(GUARD_THRESH),
        keep: N_TRACK,
        max_space: max_subspace.max(LEAST_SUBSPACE).min(ndet),
        ..one_root(ndet, conv_thresh, max_subspace, max_iter)
    };
    let start = vec![first_vector(diag, None), dense];
    let mut op = FnOperator::new(|x: &[&[f64]]| Ok(x.iter().map(|c| matvec(c)).collect()));
    Ok(result(davidson_symmetric(
        &mut op,
        &Jacobi(diag),
        start,
        &opts,
    )?))
}

/// The lowest eigenpair the unit vector on the lowest diagonal element can
/// reach: the lowest root of that determinant's symmetry, which need not be
/// the lowest of the space ([`lowest_root`]). `H` is defined implicitly by the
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

    let opts = one_root(ndet, conv_thresh, max_subspace, max_iter);
    let start = vec![first_vector(diag, guess)];
    let mut op = FnOperator::new(|x: &[&[f64]]| Ok(x.iter().map(|c| matvec(c)).collect()));
    Ok(result(davidson_symmetric(
        &mut op,
        &Jacobi(diag),
        start,
        &opts,
    )?))
}

/// The settings of a solve that follows one root.
fn one_root(
    ndet: usize,
    conv_thresh: f64,
    max_subspace: usize,
    max_iter: usize,
) -> SymmetricOptions {
    SymmetricOptions {
        n_roots: 1,
        n_track: 1,
        conv_tol: conv_thresh,
        guard_tol: None,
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
    }
}

/// `guess` when usable, else the unit vector on the determinant with the
/// lowest diagonal element.
fn first_vector(diag: &[f64], guess: Option<&[f64]>) -> Vec<f64> {
    if let Some(g) = guess {
        if g.len() == diag.len() && g.iter().all(|x| x.is_finite()) && g.iter().any(|&x| x != 0.0) {
            return g.to_vec();
        }
    }
    let mut lowest = 0usize;
    for (i, &d) in diag.iter().enumerate() {
        if d < diag[lowest] {
            lowest = i;
        }
    }
    let mut v = vec![0.0f64; diag.len()];
    v[lowest] = 1.0;
    v
}

/// The lowest pair, marked when it did not converge: the caller may solve
/// densely instead.
fn result(outcome: Outcome) -> CiDavidsonResult {
    let (pairs, converged) = match outcome {
        Outcome::Converged(pairs, _) => (pairs, true),
        Outcome::Unconverged(u) => (u.best, false),
    };
    let mut vectors = pairs.vectors;
    CiDavidsonResult {
        eigenvalue: pairs.eigenvalues[0],
        eigenvector: vectors.swap_remove(0),
        iterations: pairs.iterations,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_testkit::matrices::hidden_lowest_root;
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

    /// The lowest root lies in a symmetry block that does not hold the lowest
    /// diagonal element ([`hidden_lowest_root`]), as at the orbitals of square
    /// cyclobutadiene where the lowest determinant has no singlet part.
    ///
    /// MUTATION: dropping the dense vector from the start block: RED, the
    /// first block's root comes back marked converged, as it does from
    /// `davidson_lowest`.
    #[test]
    fn the_lowest_root_is_found_in_another_symmetry_block() {
        let (h, exact) = hidden_lowest_root();
        let n = h.nrows();
        let diag = h.diag().to_vec();
        let mv = |c: &[f64]| h.dot(&Array1::from(c.to_vec())).to_vec();
        let blind = davidson_lowest(n, mv, &diag, 1e-10, 24, 200).unwrap();
        assert!(
            blind.converged && blind.eigenvalue - exact > 0.1,
            "the matrix does not test it"
        );
        let mut in_block = vec![0.0; n];
        in_block[0] = 1.0;
        in_block[3] = 0.2;
        for guess in [None, Some(in_block.as_slice())] {
            for max_subspace in [crate::MIN_DAVIDSON_SUBSPACE, 24] {
                let r = lowest_root(n, mv, &diag, guess, 1e-10, max_subspace, 400).unwrap();
                assert!(r.converged, "subspace {max_subspace}: not converged");
                assert!(
                    (r.eigenvalue - exact).abs() < 1e-12,
                    "subspace {max_subspace}: {} vs {exact}",
                    r.eigenvalue
                );
                assert!(residual(&h, &r) < 1e-9);
            }
        }
    }

    /// Two equal blocks: every root is doubly degenerate and the one returned
    /// is the one the lowest determinant (or the guess) belongs to.
    /// MUTATION: returning the block solve's vector: RED, it mixes the two
    /// blocks.
    #[test]
    fn a_degenerate_root_keeps_the_symmetry_of_the_start() {
        let n = 10;
        let one = spread_matrix(n);
        let mut h = Array2::<f64>::zeros((2 * n, 2 * n));
        for b in [0, n] {
            for i in 0..n {
                for j in 0..n {
                    h[(b + i, b + j)] = one[(i, j)];
                }
            }
        }
        let diag = h.diag().to_vec();
        let mv = |c: &[f64]| h.dot(&Array1::from(c.to_vec())).to_vec();
        let mut second = vec![0.0; 2 * n];
        second[n] = 1.0;
        for (guess, other) in [(None, n..2 * n), (Some(second.as_slice()), 0..n)] {
            let r = lowest_root(2 * n, mv, &diag, guess, 1e-10, 20, 200).unwrap();
            assert!(r.converged);
            let leak: f64 = r.eigenvector[other].iter().map(|x| x * x).sum();
            assert!(leak < 1e-20, "weight {leak:e} in the other block");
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
