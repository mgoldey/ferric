//! Imaginary-time grid for the dRPA kernel: `d / (d² + ω²) ≈ Σ_k g_k(ω) exp(-d τ_k)` for the
//! excitation energies `d` between the lowest and the highest of the reference.
//!
//! The times `τ_k` are found by least squares on the relative error `|Δ| d` over `d`
//! (geometrically spaced) and over the frequencies of the run, the weights `g_k(ω)` by a linear
//! least squares for each frequency (variable projection). The grid depends on the energy range
//! and the frequencies alone. [`time_grid`] starts at [`DEFAULT_TIMES`] and adds two times at a time
//! until the largest weighted relative error ([`TimeGrid::kernel_error`]) is below [`KERNEL_BOUND`], so a small gap never loses accuracy
//! without the error being printed by the caller. The equations are in `book/src/26-rs-mp2-rpa/10-imaginary-time.md`.

use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::FerricError;
use ndarray::{Array1, Array2};

/// Times a grid starts with.
pub const DEFAULT_TIMES: usize = 12;
/// Most times a grid may need before it is refused.
pub const MAX_TIMES: usize = 30;
/// Largest weighted relative error `|Δ(d/(d²+ω²))| · d` the grid may have (the error of each
/// frequency scaled by its weight in the energy, see [`TimeGrid::kernel_error`]).
pub const KERNEL_BOUND: f64 = 3e-5;
/// The target of the full-range dRPA, whose energy is ten times that of a long-range ring.
pub const FULL_RANGE_TARGET: f64 = 1e-6;
/// Points of the `d` grid the error is measured on.
const POINTS: usize = 400;
/// Relative size below which a column counts as dependent on the earlier ones.
const RCOND: f64 = 1e-12;
/// Ridge of the weights (relative to the scaled kernel, whose size is 1).
const RIDGE: f64 = 1e-7;
/// Iterations of the Levenberg-Marquardt search for the times.
const ITERATIONS: usize = 60;

/// The times, the weights of each frequency and the error of the fit.
#[derive(Debug, Clone)]
pub struct TimeGrid {
    /// `τ_k`, Eₕ⁻¹.
    pub times: Vec<f64>,
    /// `g_k(ω_m)`, rows `k`, columns `m`.
    pub weights: Array2<f64>,
    /// Largest `|Δ| d` over the `d` grid and the frequencies, where the error of each
    /// frequency is multiplied by `s_m / max s`, `s_m = w_m · max_d d/(d² + ω_m²)` (the weight of
    /// the node times the largest kernel there): the error as it enters the energy. A frequency
    /// of little weight can have a relative error larger than this number; at the heaviest it
    /// is this number.
    pub kernel_error: f64,
}

/// `d` points, the scaled target and the weights of the linear fit for times `exp(x)`.
struct Fit {
    d: Array1<f64>,
    target: Array2<f64>,
    /// The factor of each frequency in the target.
    scale: Vec<f64>,
}

impl Fit {
    /// The `d` grid and the target `d · d/(d² + ω²)` of every frequency, scaled by the
    /// sensitivity of the energy to the kernel at that frequency, `w_m · max_d d/(d² + ω²)`,
    /// relative to its largest: an error at a node of a large weight and a small kernel (the
    /// last nodes) counts as it enters the energy.
    fn new((lo, hi): (f64, f64), (freqs, weights): (&[f64], &[f64])) -> Self {
        let ratio = (hi / lo).powf(1.0 / (POINTS - 1) as f64);
        let d: Array1<f64> = (0..POINTS).map(|i| lo * ratio.powi(i as i32)).collect();
        let kernel = |dd: f64, w: f64| dd / (dd * dd + w * w);
        let sensitivity: Vec<f64> = freqs
            .iter()
            .zip(weights)
            .map(|(&w, &q)| q * d.iter().map(|&dd| kernel(dd, w)).fold(0.0, f64::max))
            .collect();
        let top = sensitivity.iter().copied().fold(0.0, f64::max);
        let scale: Vec<f64> = sensitivity.iter().map(|s| s / top).collect();
        let target = Array2::from_shape_fn((POINTS, freqs.len()), |(i, m)| {
            scale[m] * d[i] * kernel(d[i], freqs[m])
        });
        Self { d, target, scale }
    }

    fn sensitivity(&self, m: usize) -> f64 {
        self.scale[m]
    }

    /// `A = d exp(-d τ)` of the times `exp(x)`.
    fn matrix(&self, x: &[f64]) -> Array2<f64> {
        Array2::from_shape_fn((POINTS, x.len()), |(i, k)| {
            self.d[i] * (-self.d[i] * x[k].exp()).exp()
        })
    }

    /// The weights `g` of the least squares `A g ≈ target` and the residual `A g − target`, by
    /// Gram-Schmidt with reorthogonalization (columns that are dependent on the earlier ones to
    /// [`RCOND`] get weight zero): the exponentials are far too ill-conditioned for the normal
    /// equations.
    fn solve(&self, x: &[f64]) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let a_data = self.matrix(x);
        let n = a_data.ncols();
        // the ridge rows `RIDGE · I` keep the weights small: the sum of a time-sum with weights
        // of 1e8 cancels to 1e-8 of its terms
        let mut a = Array2::<f64>::zeros((POINTS + n, n));
        a.slice_mut(ndarray::s![..POINTS, ..]).assign(&a_data);
        for k in 0..n {
            a[(POINTS + k, k)] = RIDGE;
        }
        let mut q = Array2::<f64>::zeros(a.dim());
        let mut r = Array2::<f64>::zeros((n, n));
        let mut kept = vec![false; n];
        for k in 0..n {
            let mut v = a.column(k).to_owned();
            let norm = v.dot(&v).sqrt();
            for _ in 0..2 {
                for j in (0..k).filter(|&j| kept[j]) {
                    let c = q.column(j).dot(&v);
                    r[(j, k)] += c;
                    v.scaled_add(-c, &q.column(j));
                }
            }
            let rest = v.dot(&v).sqrt();
            if rest > RCOND * norm {
                r[(k, k)] = rest;
                q.column_mut(k).assign(&(&v / rest));
                kept[k] = true;
            }
        }
        let mut padded = Array2::<f64>::zeros((POINTS + n, self.target.ncols()));
        padded
            .slice_mut(ndarray::s![..POINTS, ..])
            .assign(&self.target);
        let rhs = q.t().dot(&padded);
        let mut g = Array2::<f64>::zeros((n, self.target.ncols()));
        for k in (0..n).rev().filter(|&k| kept[k]) {
            let mut row = rhs.row(k).to_owned();
            for j in (k + 1..n).filter(|&j| kept[j]) {
                row.scaled_add(-r[(k, j)], &g.row(j));
            }
            g.row_mut(k).assign(&(row / r[(k, k)]));
        }
        let res = a_data.dot(&g) - &self.target;
        Ok((g, res))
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
        // the columns are independent solves: one tile each, filled in place
        Exec::driver().try_tiles(
            "time grid: one column of the Jacobian",
            n,
            WorkerWidth::UNBOUNDED,
            || (),
            |_, k| {
                let mut shifted = x.clone();
                shifted[k] += step;
                Ok::<_, FerricError>(fit.solve(&shifted)?.1)
            },
            |k, rk| {
                for (j, (a, b)) in rk.iter().zip(r.iter()).enumerate() {
                    jac[(j, k)] = (a - b) / step;
                }
            },
        )?;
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
            let delta = z.dot(&Array1::from_iter(
                z.t()
                    .dot(&gradient)
                    .iter()
                    .zip(&l)
                    .map(|(g, lk)| -g / lk.max(1e-300)),
            ));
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

/// The grid of `n` times for `range = (lowest, highest)` excitation energy and `freqs`. The two
/// are equal for one occupied and one virtual orbital; the range is widened by 2 % on each side.
pub fn fixed_time_grid(
    (lo, hi): (f64, f64),
    (freqs, weights): (&[f64], &[f64]),
    n: usize,
) -> Result<TimeGrid, FerricError> {
    if !(lo > 0.0 && hi >= lo) || freqs.is_empty() || n < 2 {
        return Err(FerricError::General(format!(
            "time grid: need 0 < lowest <= highest excitation energy, frequencies and two times \
             (got {lo}, {hi}, {} frequencies, {n} times)",
            freqs.len()
        )));
    }
    let (lo, hi) = (lo * 0.98, hi * 1.02);
    let fit = Fit::new((lo, hi), (freqs, weights));
    let x = fit_times(&fit, n, (lo, hi))?;
    let (mut g, r) = fit.solve(&x)?;
    // the weights of the kernel itself: undo the scale of the target
    for m in 0..freqs.len() {
        let scale = fit.sensitivity(m);
        g.column_mut(m).mapv_inplace(|v| v / scale);
    }
    let kernel_error = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    Ok(TimeGrid {
        times: x.iter().map(|v| v.exp()).collect(),
        weights: g,
        kernel_error,
    })
}

/// [`time_grid_to`] with the target [`KERNEL_BOUND`]. An error above it at [`MAX_TIMES`] is refused.
pub fn time_grid(range: (f64, f64), nodes: (&[f64], &[f64])) -> Result<TimeGrid, FerricError> {
    time_grid_to(range, nodes, KERNEL_BOUND)
}

/// The grid of the fewest times, from [`DEFAULT_TIMES`] in steps of two, whose kernel error is
/// below `target`. A range that does not reach it with [`MAX_TIMES`] gets the best grid below
/// [`KERNEL_BOUND`], and is refused without one.
pub fn time_grid_to(
    range: (f64, f64),
    nodes: (&[f64], &[f64]),
    target: f64,
) -> Result<TimeGrid, FerricError> {
    let mut best = fixed_time_grid(range, nodes, DEFAULT_TIMES)?;
    for n in (DEFAULT_TIMES + 2..=MAX_TIMES).step_by(2) {
        if best.kernel_error < target {
            break;
        }
        let grid = fixed_time_grid(range, nodes, n)?;
        if grid.kernel_error < best.kernel_error {
            best = grid;
        }
    }
    if best.kernel_error < target.max(KERNEL_BOUND) {
        return Ok(best);
    }
    Err(FerricError::General(format!(
        "time grid: up to {MAX_TIMES} times reach a kernel error {:.1e} for the excitation \
         energies {} to {} Eh, above the bound {KERNEL_BOUND:.0e}",
        best.kernel_error, range.0, range.1
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The nodes and weights of the elliptic rule of the run (20 points).
    fn nodes(range: (f64, f64)) -> (Vec<f64>, Vec<f64>) {
        let rule = ferric_quadrature::elliptic::EllipticRule::new(20, range.0, range.1).unwrap();
        (rule.nodes, rule.weights)
    }

    #[test]
    fn the_grid_holds_the_kernel_of_an_alkane_range() {
        let (f, w) = nodes((0.57, 4.6));
        let g = time_grid((0.57, 4.6), (&f, &w)).unwrap();
        assert!(g.kernel_error < KERNEL_BOUND, "{}", g.kernel_error);
        let d = 1.3_f64;
        for (m, &om) in f.iter().enumerate() {
            let sum: f64 = g
                .times
                .iter()
                .zip(g.weights.column(m))
                .map(|(t, c)| c * (-d * t).exp())
                .sum();
            let kernel = d / (d * d + om * om);
            assert!((sum - kernel).abs() * w[m] < 1e-3 * KERNEL_BOUND.sqrt() * w[0].max(1.0));
        }
    }

    #[test]
    fn a_small_gap_adds_times_and_a_bad_range_is_refused() {
        let (f, w) = nodes((0.57, 4.6));
        let wide = time_grid((0.57, 4.6), (&f, &w)).unwrap();
        let (f, w) = nodes((0.05, 4.6));
        let narrow_gap = time_grid((0.05, 4.6), (&f, &w)).unwrap();
        assert!(narrow_gap.times.len() > wide.times.len());
        assert!(narrow_gap.kernel_error < KERNEL_BOUND);
        assert!(time_grid((1.0, 0.5), (&f, &w)).is_err());
    }

    /// A tighter target adds times where it can be met; a range too wide for it keeps the best
    /// grid within the bound instead of being refused.
    #[test]
    fn a_target_is_met_or_the_best_grid_is_kept() {
        let (f, w) = nodes((0.7, 45.0));
        let loose = time_grid((0.7, 45.0), (&f, &w)).unwrap();
        let tight = time_grid_to((0.7, 45.0), (&f, &w), FULL_RANGE_TARGET).unwrap();
        assert!(loose.kernel_error > FULL_RANGE_TARGET);
        assert!(tight.kernel_error < FULL_RANGE_TARGET && tight.times.len() > loose.times.len());
        let (f, w) = nodes((0.3, 500.0));
        let wide = time_grid_to((0.3, 500.0), (&f, &w), FULL_RANGE_TARGET).unwrap();
        assert!((FULL_RANGE_TARGET..KERNEL_BOUND).contains(&wide.kernel_error));
    }

    /// One occupied and one virtual orbital have one gap: a range of equal ends gives a grid
    /// within the bound. A range the other way round, or from zero, does not.
    #[test]
    fn a_range_of_one_gap_has_a_grid() {
        let (f, w) = nodes((1.2, 1.2));
        let g = time_grid((1.2, 1.2), (&f, &w)).unwrap();
        assert!(g.kernel_error <= 3e-5, "{}", g.kernel_error);
        for bad in [(1.3, 1.2), (0.0, 1.2), (0.0, 0.0)] {
            assert!(time_grid(bad, (&f, &w)).is_err(), "{bad:?}");
        }
    }
}
