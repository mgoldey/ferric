//! The augmented-Hessian Davidson `ferric_ci::casscf_newton` had before
//! `ferric_solve`, kept only as the reference of `tests/augmented.rs`.

use ferric_core::FerricError;
use ndarray::Array2;
use ndarray_linalg::{Eigh, UPLO};

#[derive(Debug, Clone)]
pub struct AhStep {
    pub step: Vec<f64>,
    pub h_step: Vec<f64>,
    pub products: usize,
    pub residual: f64,
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// Lowest eigenpair of the augmented Hessian `[[0, gᵀ], [g, H]]` by Davidson
/// with the diagonal preconditioner `pre − λ` (`pre > 0`): returns the step
/// `s = v/v_0`, which solves `(H − λ) s = −g`, stopped when that residual is
/// at most `tol`. A vanishing leading component (a Hessian mode orthogonal
/// to `g` below the gradient-coupled root) gives the preconditioned steepest
/// descent step `−g/pre` instead, flagged unconverged.
pub fn ah_davidson(
    mut hop: impl FnMut(&[f64]) -> Result<Vec<f64>, FerricError>,
    g: &[f64],
    pre: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<AhStep, FerricError> {
    let n = g.len();
    let mut vs: Vec<Vec<f64>> = Vec::new();
    let mut hvs: Vec<Vec<f64>> = Vec::new();
    let mut v: Vec<f64> = g.iter().zip(pre).map(|(a, p)| -a / p).collect();
    let mut last: Option<AhStep> = None;
    for it in 1..=max_iter.max(1) {
        for _ in 0..2 {
            for u in &vs {
                let o = dot(u, &v);
                v.iter_mut().zip(u).for_each(|(a, b)| *a -= o * b);
            }
        }
        let nv = norm(&v);
        if !(nv > 1e-14) {
            break;
        }
        v.iter_mut().for_each(|a| *a /= nv);
        hvs.push(hop(&v)?);
        vs.push(std::mem::take(&mut v));
        let m = vs.len();
        let mut aug = Array2::<f64>::zeros((m + 1, m + 1));
        for i in 0..m {
            aug[(0, i + 1)] = dot(&vs[i], g);
            aug[(i + 1, 0)] = aug[(0, i + 1)];
            for j in 0..=i {
                let hij = 0.5 * (dot(&vs[i], &hvs[j]) + dot(&vs[j], &hvs[i]));
                aug[(i + 1, j + 1)] = hij;
                aug[(j + 1, i + 1)] = hij;
            }
        }
        let (w, z) = aug
            .eigh(UPLO::Lower)
            .map_err(|e| FerricError::General(format!("CASSCF AH: subspace eigh: {e}")))?;
        let lam = w[0];
        let z0 = z[(0, 0)];
        if z0.abs() < 1e-8 {
            let step: Vec<f64> = g.iter().zip(pre).map(|(a, p)| -a / p).collect();
            let h_step = hop(&step)?;
            return Ok(AhStep {
                step,
                h_step,
                products: it + 1,
                residual: f64::INFINITY,
                converged: false,
            });
        }
        let mut step = vec![0.0; n];
        let mut h_step = vec![0.0; n];
        for i in 0..m {
            let y = z[(i + 1, 0)] / z0;
            step.iter_mut().zip(&vs[i]).for_each(|(a, b)| *a += y * b);
            h_step
                .iter_mut()
                .zip(&hvs[i])
                .for_each(|(a, b)| *a += y * b);
        }
        let r: Vec<f64> = (0..n).map(|k| h_step[k] - lam * step[k] + g[k]).collect();
        let rn = norm(&r);
        let done = rn <= tol;
        last = Some(AhStep {
            step,
            h_step,
            products: it,
            residual: rn,
            converged: done,
        });
        if done {
            break;
        }
        v = r
            .iter()
            .zip(pre)
            .map(|(a, p)| {
                let d = p - lam;
                -a / if d.abs() < 1e-8 { 1e-8 } else { d }
            })
            .collect();
    }
    // A vanishing first vector (g = 0) gives the zero step.
    Ok(last.unwrap_or(AhStep {
        step: vec![0.0; n],
        h_step: vec![0.0; n],
        products: 0,
        residual: 0.0,
        converged: true,
    }))
}
