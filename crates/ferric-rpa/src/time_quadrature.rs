//! Imaginary-time grid for the dRPA kernel: `d / (d² + ω²) ≈ Σ_k g_k(ω) exp(-d τ_k)` for the
//! excitation energies `d` between the lowest and the highest of the reference.
//!
//! The times `τ_k` are found by least squares on the relative error `|Δ| d` over `d`
//! (geometrically spaced) and over the frequencies of the run, the weights `g_k(ω)` by a linear
//! least squares for each frequency (variable projection). The grid depends on the energy range
//! and the frequencies alone. [`time_grid`] starts at [`DEFAULT_TIMES`] and adds two times at a time
//! until the largest relative error is below [`KERNEL_BOUND`], so a small gap never loses accuracy
//! without the error being printed by the caller. The equations are in book section 13.8.

use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::FerricError;
use ndarray::{Array1, Array2};

/// Times a grid starts with.
pub const DEFAULT_TIMES: usize = 12;
/// Most times a grid may need before it is refused.
pub const MAX_TIMES: usize = 30;
/// Largest relative error `|Δ(d/(d²+ω²))| · d` the grid may have.
pub const KERNEL_BOUND: f64 = 5e-5;
/// Points of the `d` grid the error is measured on.
const POINTS: usize = 400;
/// Relative cut of the eigenvalues of the normal matrix (a truncated pseudo-inverse).
const RCOND: f64 = 1e-14;
/// Iterations of the Levenberg-Marquardt search for the times.
const ITERATIONS: usize = 40;

/// The times, the weights of each frequency and the error of the fit.
#[derive(Debug, Clone)]
pub struct TimeGrid {
    /// `τ_k`, Eₕ⁻¹.
    pub times: Vec<f64>,
    /// `g_k(ω_m)`, rows `k`, columns `m`.
    pub weights: Array2<f64>,
    /// Largest `|Δ| d` over the `d` grid and the frequencies.
    pub kernel_error: f64,
}

/// `d` points, the scaled target and the weights of the linear fit for times `exp(x)`.
struct Fit {
    d: Array1<f64>,
    target: Array2<f64>,
}

impl Fit {
    fn new((lo, hi): (f64, f64), freqs: &[f64]) -> Self {
        let ratio = (hi / lo).powf(1.0 / (POINTS - 1) as f64);
        let d: Array1<f64> = (0..POINTS).map(|i| lo * ratio.powi(i as i32)).collect();
        // the target is scaled by `d`: relative to the kernel at ω → 0
        let target = Array2::from_shape_fn((POINTS, freqs.len()), |(i, m)| {
            d[i] * d[i] / (d[i] * d[i] + freqs[m] * freqs[m])
        });
        Self { d, target }
    }

    /// `A = d exp(-d τ)` of the times `exp(x)`.
    fn matrix(&self, x: &[f64]) -> Array2<f64> {
        Array2::from_shape_fn((POINTS, x.len()), |(i, k)| {
            self.d[i] * (-self.d[i] * x[k].exp()).exp()
        })
    }

    /// The weights `g` of the least squares `A g ≈ target` and the residual `A g − target`.
    fn solve(&self, x: &[f64]) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let a = self.matrix(x);
        let normal = a.t().dot(&a);
        let (l, z) = eigh_dc(&normal, Uplo::Upper)?;
        let top = l.iter().copied().fold(0.0, f64::max);
        let rhs = z.t().dot(&a.t().dot(&self.target));
        let mut scaled = rhs;
        for (k, &lk) in l.iter().enumerate() {
            let s = if lk > RCOND * top { 1.0 / lk } else { 0.0 };
            scaled.row_mut(k).mapv_inplace(|v| v * s);
        }
        let g = z.dot(&scaled);
        let r = a.dot(&g) - &self.target;
        Ok((g, r))
    }
}

/// The times of `n` exponentials for the energy range and frequencies, by Levenberg-Marquardt on
/// the projected residual from a geometric start.
fn fit_times(fit: &Fit, n: usize, (lo, hi): (f64, f64)) -> Result<Vec<f64>, FerricError> {
    let start = (0.02 / hi).ln();
    let stop = (6.0 / lo).ln();
    let mut x: Vec<f64> = (0..n)
        .map(|k| start + (stop - start) * k as f64 / (n - 1) as f64)
        .collect();
    let cost = |r: &Array2<f64>| 0.5 * r.iter().map(|v| v * v).sum::<f64>();
    let mut r = fit.solve(&x)?.1;
    let mut damping = 1e-3;
    for _ in 0..ITERATIONS {
        let step = 1e-6;
        let mut jac = Array2::<f64>::zeros((r.len(), n));
        for k in 0..n {
            let mut shifted = x.clone();
            shifted[k] += step;
            let rk = fit.solve(&shifted)?.1;
            for (j, (a, b)) in rk.iter().zip(r.iter()).enumerate() {
                jac[(j, k)] = (a - b) / step;
            }
        }
        let flat = Array1::from_iter(r.iter().copied());
        let hessian = jac.t().dot(&jac);
        let gradient = jac.t().dot(&flat);
        let mut improved = false;
        for _ in 0..10 {
            let mut damped = hessian.clone();
            for k in 0..n {
                damped[(k, k)] += damping * hessian[(k, k)].max(1e-12);
            }
            let (l, z) = eigh_dc(&damped, Uplo::Upper)?;
            let delta = z.dot(
                &Array1::from_iter(
                    z.t()
                        .dot(&gradient)
                        .iter()
                        .zip(&l)
                        .map(|(g, lk)| -g / lk.max(1e-300)),
                ),
            );
            let trial: Vec<f64> = x.iter().zip(&delta).map(|(a, b)| a + b).collect();
            let rt = fit.solve(&trial)?.1;
            if cost(&rt) < cost(&r) {
                x = trial;
                r = rt;
                damping = (damping * 0.3).max(1e-12);
                improved = true;
                break;
            }
            damping *= 10.0;
        }
        if !improved {
            break;
        }
    }
    Ok(x)
}

/// The grid of `n` times for `range = (lowest, highest)` excitation energy and `freqs`.
pub fn fixed_time_grid(
    (lo, hi): (f64, f64),
    freqs: &[f64],
    n: usize,
) -> Result<TimeGrid, FerricError> {
    if !(lo > 0.0 && hi > lo) || freqs.is_empty() || n < 2 {
        return Err(FerricError::General(format!(
            "time grid: need 0 < lowest < highest excitation energy, frequencies and two times \
             (got {lo}, {hi}, {} frequencies, {n} times)",
            freqs.len()
        )));
    }
    let (lo, hi) = (lo * 0.98, hi * 1.02);
    let fit = Fit::new((lo, hi), freqs);
    let x = fit_times(&fit, n, (lo, hi))?;
    let (g, r) = fit.solve(&x)?;
    let kernel_error = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    Ok(TimeGrid {
        times: x.iter().map(|v| v.exp()).collect(),
        weights: g,
        kernel_error,
    })
}

/// [`fixed_time_grid`] of [`DEFAULT_TIMES`] times, with two more added until the error is below
/// [`KERNEL_BOUND`]; an error above it at [`MAX_TIMES`] is refused.
pub fn time_grid(range: (f64, f64), freqs: &[f64]) -> Result<TimeGrid, FerricError> {
    let mut n = DEFAULT_TIMES;
    loop {
        let grid = fixed_time_grid(range, freqs, n)?;
        if grid.kernel_error < KERNEL_BOUND {
            return Ok(grid);
        }
        if n + 2 > MAX_TIMES {
            return Err(FerricError::General(format!(
                "time grid: {n} times reach a kernel error {:.1e} for the excitation energies \
                 {} to {} Eh, above the bound {KERNEL_BOUND:.0e}",
                grid.kernel_error, range.0, range.1
            )));
        }
        n += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn freqs() -> Vec<f64> {
        (0..20).map(|k| 0.02 * 1.45_f64.powi(k)).collect()
    }

    #[test]
    fn twelve_times_hold_the_kernel_of_an_alkane_range() {
        let g = time_grid((0.57, 4.6), &freqs()).unwrap();
        assert!(g.kernel_error < KERNEL_BOUND, "{}", g.kernel_error);
        let d = 1.3_f64;
        for (m, &w) in freqs().iter().enumerate() {
            let sum: f64 = g
                .times
                .iter()
                .zip(g.weights.column(m))
                .map(|(t, c)| c * (-d * t).exp())
                .sum();
            assert!((sum - d / (d * d + w * w)).abs() * d < 2.0 * KERNEL_BOUND);
        }
    }

    #[test]
    fn a_small_gap_adds_times_and_a_bad_range_is_refused() {
        let wide = time_grid((0.57, 4.6), &freqs()).unwrap();
        let narrow_gap = time_grid((0.05, 4.6), &freqs()).unwrap();
        assert!(narrow_gap.times.len() >= wide.times.len());
        assert!(narrow_gap.kernel_error < KERNEL_BOUND);
        assert!(time_grid((1.0, 0.5), &freqs()).is_err());
    }
}
