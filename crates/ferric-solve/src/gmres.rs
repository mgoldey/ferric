//! Restarted GMRES for `A x = b` with a non-symmetric `A`.
//!
//! Conjugate gradients and MINRES have no convergence theory for such an
//! operator and can settle on a wrong answer without a sign of it.

use crate::linear::{CgTrace, Halt, LinearOutcome, Solution};
use crate::vecops::{axpy, divide, norm};
use ferric_core::FerricError;
use ferric_tensors::store::{LaneDot, Tier, VecHistory};

/// An Arnoldi vector left with less than this fraction of the length of
/// `A M⁻¹ v` is spanned: the Krylov space holds the solution.
const SPANNED: f64 = 1e-14;

/// Settings of [`gmres`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GmresOptions {
    /// Converged when the true residual is below this fraction of `‖b‖`.
    pub rtol: f64,
    /// Krylov vectors between restarts (0 is read as 1).
    pub restart: usize,
    /// Krylov vectors in total.
    pub max_iter: usize,
    /// Where the Krylov basis lives; the same bits either way.
    pub tier: Tier,
}

/// Solve `A x = b` from zero by GMRES(`restart`), right-preconditioned, so that
/// the residual it minimizes is the true one.
///
/// `apply` returns `A y` for its argument, which it takes by value so that a
/// caller can reshape it without a copy; `precond` overwrites its argument with
/// `M⁻¹ y`. Every converged solve has had its residual formed from `A x`, not
/// only from the recurrence. [`Solution::residual`] is relative to `‖b‖`.
///
/// Memory: `restart + 1` vectors at `tier`
/// ([`VecHistory::capacity_elems`]), and two vectors.
///
/// # Errors
///
/// What `apply` or the scratch disk fails with. A solve that does not converge
/// is a [`LinearOutcome::Stopped`].
pub fn gmres(
    mut apply: impl FnMut(Vec<f64>) -> Result<Vec<f64>, FerricError>,
    precond: impl Fn(&mut [f64]),
    b: &[f64],
    opts: &GmresOptions,
) -> Result<LinearOutcome<Vec<f64>>, FerricError> {
    let n = b.len();
    let bnorm = norm(b);
    let solution = |x, iterations, residual| Solution {
        x,
        iterations,
        products: iterations,
        residual,
        trace: CgTrace::default(),
    };
    if bnorm == 0.0 {
        return Ok(LinearOutcome::Converged(solution(vec![0.0; n], 0, 0.0)));
    }
    let m = opts.restart.max(1);
    let mut v = VecHistory::new(m + 1, n, "GMRES Krylov basis", opts.tier)?;
    // Read buffer for one basis vector on disk (unused in memory).
    let mut buf = Vec::new();
    let mut x = vec![0.0; n];
    let mut total = 0;
    loop {
        let mut r = apply(x.clone())?;
        for (r, b) in r.iter_mut().zip(b) {
            *r = b - *r;
        }
        let beta = norm(&r);
        let relres = beta / bnorm;
        if relres < opts.rtol {
            return Ok(LinearOutcome::Converged(solution(x, total, relres)));
        }
        if !relres.is_finite() {
            let why = Halt::Breakdown {
                pap: f64::NAN,
                rz: beta,
            };
            return Ok(LinearOutcome::Stopped(solution(x, total, relres), why));
        }
        if total >= opts.max_iter {
            let s = solution(x, total, relres);
            return Ok(LinearOutcome::Stopped(s, Halt::MaxIterations));
        }

        v.clear();
        divide(&mut r, beta);
        v.push(&r)?;
        drop(r);
        let mut ls = LeastSquares::new(m, beta);
        while ls.k < m && total < opts.max_iter {
            total += 1;
            let k = ls.k;
            let z = v.with_entry(k, &mut buf, |vk| {
                let mut z = vk.to_vec();
                precond(&mut z);
                z
            })?;
            let mut w = apply(z)?;
            let before = norm(&w);
            // Modified Gram-Schmidt.
            let mut h = Vec::with_capacity(k + 2);
            for i in 0..=k {
                h.push(v.with_entry(i, &mut buf, |vi| {
                    let hik = LaneDot::dot(&w, vi);
                    axpy(-hik, vi, &mut w);
                    hik
                })?);
            }
            let after = norm(&w);
            h.push(after);
            let spanned = !(after > SPANNED * before);
            if !spanned {
                divide(&mut w, after);
                v.push(&w)?;
            }
            let estimate = ls.push(h);
            if estimate / bnorm < opts.rtol || spanned {
                break;
            }
        }

        // x += M⁻¹ V y
        let y = ls.solve();
        let slots: Vec<usize> = (0..y.len()).collect();
        let mut dx = vec![0.0; n];
        v.combine(&y, &slots, &mut dx)?;
        precond(&mut dx);
        axpy(1.0, &dx, &mut x);
    }
}

/// `min ‖β e₀ − H y‖` over the Hessenberg matrix `H`, updated by Givens
/// rotations one column at a time.
struct LeastSquares {
    /// Columns so far.
    k: usize,
    /// The triangular factor, by columns.
    cols: Vec<Vec<f64>>,
    rotations: Vec<(f64, f64)>,
    g: Vec<f64>,
}

impl LeastSquares {
    fn new(m: usize, beta: f64) -> Self {
        let mut g = Vec::with_capacity(m + 1);
        g.push(beta);
        Self {
            k: 0,
            cols: Vec::with_capacity(m),
            rotations: Vec::with_capacity(m),
            g,
        }
    }

    /// Add column `k`, of length `k + 2`. Returns the residual norm.
    fn push(&mut self, mut h: Vec<f64>) -> f64 {
        let k = self.k;
        for (i, &(c, s)) in self.rotations.iter().enumerate() {
            let t = c * h[i] + s * h[i + 1];
            h[i + 1] = -s * h[i] + c * h[i + 1];
            h[i] = t;
        }
        let d = (h[k] * h[k] + h[k + 1] * h[k + 1]).sqrt();
        let (c, s) = if d > 0.0 {
            (h[k] / d, h[k + 1] / d)
        } else {
            (1.0, 0.0)
        };
        h[k] = d;
        h.truncate(k + 1);
        let gk = self.g[k];
        self.g[k] = c * gk;
        self.g.push(-s * gk);
        self.rotations.push((c, s));
        self.cols.push(h);
        self.k += 1;
        self.g[k + 1].abs()
    }

    /// The minimizer. A zero pivot contributes nothing.
    fn solve(&self) -> Vec<f64> {
        let mut y = vec![0.0; self.k];
        for i in (0..self.k).rev() {
            let mut s = self.g[i];
            for j in i + 1..self.k {
                s -= self.cols[j][i] * y[j];
            }
            let d = self.cols[i][i];
            y[i] = if d != 0.0 { s / d } else { 0.0 };
        }
        y
    }
}
