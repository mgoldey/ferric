//! CI-specific block(=1)-Davidson eigensolver for the lowest CAS-CI root.
//!
//! Structurally modeled on `ferric_rpa::davidson` (subspace expansion,
//! Rayleigh–Ritz on the small projected matrix, residual/convergence check,
//! restart), but with a caller-supplied CI matvec (`sigma = H c`; the driver
//! passes [`crate::sigma::DirectSigma::apply`]) and the standard CI diagonal
//! preconditioner `t = r / (H_ii - lambda)`.
//!
//! The driver targets a single lowest root, so this is a plain (block size 1)
//! Davidson. Multiple roots (block Davidson) are a later phase.

use crate::granularity::{self, Region};
use ferric_core::FerricError;
use ndarray::Array2;
use ndarray_linalg::{Eigh, UPLO};
use rayon::prelude::*;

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

/// A correction whose norm after orthogonalization is below this fraction of
/// its norm before is treated as already spanned by the subspace. Two
/// Gram–Schmidt passes leave a spanned vector at round-off relative size
/// (~1e-16·√m), so 1e-10 separates it from a genuine new direction with a
/// wide margin on both sides.
const NULL_DIRECTION_REL: f64 = 1e-10;

/// Elements per task of the long-vector kernels below. The chunk boundaries
/// are fixed, and every reduction adds the per-chunk partials in chunk order,
/// so the results do not depend on the rayon thread count.
const CHUNK: usize = 4096;

/// `x /= s` elementwise (every element on its own, so any schedule).
fn scale_down(x: &mut [f64], s: f64) {
    granularity::run(Region::DavidsonVector, x.len(), |split| {
        split.apply(x.par_iter_mut()).for_each(|e| *e /= s)
    });
}

/// `a · b`: per-chunk partial sums in parallel, added in chunk order.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let partials: Vec<f64> = granularity::run(Region::DavidsonVector, a.len(), |split| {
        split
            .apply(a.par_chunks(CHUNK).zip(b.par_chunks(CHUNK)))
            .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>())
            .collect()
    });
    partials.iter().sum()
}

/// `y += alpha · x`, elementwise.
fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    granularity::run(Region::DavidsonVector, y.len(), |split| {
        split
            .apply(y.par_chunks_mut(CHUNK).zip(x.par_chunks(CHUNK)))
            .for_each(|(yc, xc)| {
                for (a, b) in yc.iter_mut().zip(xc) {
                    *a += alpha * b;
                }
            })
    });
}

/// `x = Σ_i y_i v_i` and `hx = Σ_i y_i (H v_i)`, each element accumulated in
/// basis order.
fn ritz(y: &[f64], v: &[Vec<f64>], hv: &[Vec<f64>], x: &mut [f64], hx: &mut [f64]) {
    // Gated on the vector length: parallelism is over its chunks.
    let work = x.len();
    granularity::run(Region::DavidsonVector, work, |split| {
        split
            .apply(
                x.par_chunks_mut(CHUNK)
                    .zip(hx.par_chunks_mut(CHUNK))
                    .enumerate(),
            )
            .for_each(|(c, (xc, hxc))| {
                let lo = c * CHUNK;
                for (i, &yi) in y.iter().enumerate() {
                    let vi = &v[i][lo..lo + xc.len()];
                    let hvi = &hv[i][lo..lo + xc.len()];
                    for (a, b) in xc.iter_mut().zip(vi) {
                        *a += yi * b;
                    }
                    for (a, b) in hxc.iter_mut().zip(hvi) {
                        *a += yi * b;
                    }
                }
            })
    });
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
/// Per iteration this costs one sigma call plus `O(m · N_det)` vector work
/// at subspace size `m`: the projected matrix `G = VᵀHV` gains one column
/// when a vector joins the basis instead of being rebuilt, and a collapse
/// takes the Ritz vector's H-image from the Ritz combination (`Hx = Σ y_i
/// Hv_i`) instead of a sigma call. The long-vector kernels run in parallel
/// over fixed chunks with ordered reductions, so the result is the same for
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

    let max_sub = max_subspace.max(2).min(ndet);

    // Initial guess: unit vector on the lowest-diagonal determinant.
    let mut lowest = 0usize;
    for (i, &d) in diag.iter().enumerate() {
        if d < diag[lowest] {
            lowest = i;
        }
    }

    // Subspace of orthonormal trial vectors and their H-images, and the
    // projected matrix G[i][j] = v_i · Hv_j (i <= j, mirrored), filled one
    // column per new H-image.
    let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(max_sub);
    let mut hv_basis: Vec<Vec<f64>> = Vec::with_capacity(max_sub);
    let mut g = Array2::<f64>::zeros((max_sub, max_sub));
    let push_column = |g: &mut Array2<f64>, v_basis: &[Vec<f64>], hv_j: &[f64]| {
        let j = v_basis.len() - 1;
        for (i, v) in v_basis.iter().enumerate() {
            let val = dot(v, hv_j);
            g[(i, j)] = val;
            g[(j, i)] = val;
        }
    };

    let start: Vec<f64> = match guess {
        Some(g)
            if g.len() == ndet
                && g.iter().all(|x| x.is_finite())
                && g.iter().any(|&x| x != 0.0) =>
        {
            let nrm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
            g.iter().map(|x| x / nrm).collect()
        }
        _ => {
            let mut v = vec![0.0f64; ndet];
            v[lowest] = 1.0;
            v
        }
    };
    v_basis.push(start.clone());

    let mut theta = diag[lowest];
    let mut best_vec = start;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        // H-images (and G columns) for the basis vectors that lack them.
        while hv_basis.len() < v_basis.len() {
            let idx = hv_basis.len();
            let hv = matvec(&v_basis[idx]);
            push_column(&mut g, &v_basis[..=idx], &hv);
            hv_basis.push(hv);
        }

        let m = v_basis.len();
        // A fresh standard-layout copy: ndarray-linalg rejects the strides
        // of a sliced view, and of `to_owned()` on a 1x1 one.
        let (evals, evecs) = Array2::from_shape_fn((m, m), |(i, j)| g[(i, j)])
            .eigh(UPLO::Upper)
            .map_err(|e| FerricError::General(format!("CI Davidson eigh failed: {e}")))?;
        // Lowest Ritz pair (eigh returns ascending).
        theta = evals[0];
        let y: Vec<f64> = evecs.column(0).to_vec();

        // Ritz vector x = sum_i y_i v_i ; Hx = sum_i y_i (H v_i).
        let mut x = vec![0.0f64; ndet];
        let mut hx = vec![0.0f64; ndet];
        ritz(&y, &v_basis, &hv_basis, &mut x, &mut hx);
        best_vec.copy_from_slice(&x);

        // Residual r = Hx - theta x, built in the correction's buffer.
        let mut t = vec![0.0f64; ndet];
        granularity::run(Region::DavidsonVector, ndet, |split| {
            split
                .apply(
                    t.par_chunks_mut(CHUNK)
                        .zip(x.par_chunks(CHUNK).zip(hx.par_chunks(CHUNK))),
                )
                .for_each(|(tc, (xc, hc))| {
                    for ((r, a), h) in tc.iter_mut().zip(xc).zip(hc) {
                        *r = h - theta * a;
                    }
                })
        });
        let resid_norm = dot(&t, &t).sqrt();

        if resid_norm < conv_thresh {
            converged = true;
            break;
        }

        // Diagonal (Davidson) preconditioner: t_i = r_i / (H_ii - theta),
        // guarded away from zero denominators.
        granularity::run(Region::DavidsonVector, ndet, |split| {
            split
                .apply(t.par_chunks_mut(CHUNK).zip(diag.par_chunks(CHUNK)))
                .for_each(|(tc, dc)| {
                    for (r, &d) in tc.iter_mut().zip(dc) {
                        let denom = d - theta;
                        let denom = if denom.abs() < 1e-8 {
                            if denom < 0.0 {
                                -1e-8
                            } else {
                                1e-8
                            }
                        } else {
                            denom
                        };
                        *r /= denom;
                    }
                })
        });

        // Orthogonalize t against the current subspace (modified Gram–Schmidt,
        // two passes). The correction's size follows the residual, so "already
        // spanned" is judged relative to its norm before orthogonalization: an
        // absolute cut would stop the solve once the residual itself reached it.
        let t0norm = dot(&t, &t).sqrt();
        for _ in 0..2 {
            for v in &v_basis {
                let overlap = dot(&t, v);
                axpy(-overlap, v, &mut t);
            }
        }
        let tnorm = dot(&t, &t).sqrt();
        if !(tnorm > NULL_DIRECTION_REL * t0norm) {
            // New direction is null (already spanned): no further progress.
            // The residual was checked against `conv_thresh` above and missed
            // it, so the solve stops unconverged.
            break;
        }
        scale_down(&mut t, tnorm);

        // Restart/collapse if the subspace is full: rebuild from the current
        // Ritz vector plus the new correction. The Ritz vector's H-image is
        // Hx / ‖x‖, already formed above, so the collapse costs no sigma call.
        if m + 1 > max_sub {
            let xnorm = dot(&x, &x).sqrt();
            scale_down(&mut x, xnorm);
            scale_down(&mut hx, xnorm);
            v_basis.clear();
            hv_basis.clear();
            v_basis.push(x);
            push_column(&mut g, &v_basis, &hx);
            hv_basis.push(hx);
        }
        v_basis.push(t);
    }

    // Normalize the returned eigenvector.
    let nrm = dot(&best_vec, &best_vec).sqrt();
    if nrm > 0.0 {
        scale_down(&mut best_vec, nrm);
    }

    Ok(CiDavidsonResult {
        eigenvalue: theta,
        eigenvector: best_vec,
        iterations: iters,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use ndarray_linalg::Eigh;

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
