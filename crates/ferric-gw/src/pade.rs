//! Vidberg–Serene Padé continued-fraction analytic continuation
//! (J. Low Temp. Phys. 29, 179, 1977).
//!
//! Given function values f(z_k) at N support points {z_k} (typically on the
//! imaginary axis, z_k = iω_k), construct a continued-fraction
//! representation
//!
//!   C_N(z) = a_1 / (1 + a_2 (z − z_1) / (1 + a_3 (z − z_2) / (... )))
//!
//! and evaluate at arbitrary complex z. The {a_k} are computed by the
//! Thiele recursion on a doubly-indexed g table:
//!
//!   g_1(z_k)     = f(z_k)
//!   g_p(z_k)     = (g_{p-1}(z_{p-1}) − g_{p-1}(z_k)) /
//!                  ((z_k − z_{p-1}) · g_{p-1}(z_k))
//!   a_p          = g_p(z_p)

use ferric_core::FerricError;
use num_complex::Complex64;

/// Padé continued-fraction model.
#[derive(Debug, Clone)]
pub struct PadeCF {
    /// Support nodes (must equal length of `coeffs`).
    pub z: Vec<Complex64>,
    /// Thiele coefficients a_k, length N.
    pub coeffs: Vec<Complex64>,
}

impl PadeCF {
    /// Construct from N support pairs (z_k, f(z_k)).
    ///
    /// The Thiele recursion divides by `(z_k - z_{p-1}) * g_prev[k]`. A
    /// degenerate/repeated support point (`z_k == z_{p-1}`) or a sample that
    /// has converged onto a pole of the running continued fraction
    /// (`g_prev[k] == 0`) drives that denominator to zero, and the quotient
    /// silently becomes NaN/Inf — which would otherwise flow uncaught into
    /// downstream GW quasiparticle energies. Fail loudly instead.
    ///
    /// The one zero denominator that is not an error is `0/0`
    /// (`g_prev[p-1] == g_prev[k]` and `g_prev[k] == 0`): the fraction has
    /// terminated exactly, the coefficient is 0, and an all-zero `f` fits the
    /// model `C == 0`. A non-zero numerator over a zero denominator is still a
    /// pole and still an error.
    pub fn fit(z: Vec<Complex64>, f: &[Complex64]) -> Result<Self, FerricError> {
        let n = z.len();
        assert_eq!(f.len(), n, "Padé fit: z and f length mismatch");
        // g[p][k] for p,k in 0..n. We only need the diagonal g[p][p] as a_p
        // and the previous row to advance. Use rolling buffers.
        let mut g_prev: Vec<Complex64> = f.to_vec();
        let mut coeffs = vec![Complex64::new(0.0, 0.0); n];
        coeffs[0] = g_prev[0];
        for p in 1..n {
            let mut g_curr = vec![Complex64::new(0.0, 0.0); n];
            for k in p..n {
                let num = g_prev[p - 1] - g_prev[k];
                let den = (z[k] - z[p - 1]) * g_prev[k];
                if den == Complex64::new(0.0, 0.0) && num == Complex64::new(0.0, 0.0) {
                    // 0/0: the continued fraction has terminated exactly (every
                    // sample from `k` on equals the running fraction's value),
                    // so this and every later Thiele coefficient is 0. The case
                    // that matters in practice is a state whose Σc vanishes at
                    // every node (all `f == 0`): the model is then exactly 0,
                    // not an error.
                    g_curr[k] = Complex64::new(0.0, 0.0);
                    continue;
                }
                if den == Complex64::new(0.0, 0.0) {
                    return Err(FerricError::Convergence(format!(
                        "Padé fit: degenerate Thiele recursion at order p={p}, sample k={k} \
                         (den=0 — repeated support point z[{k}]==z[{}], or g_prev[{k}] hit a \
                         continued-fraction pole); cannot continue analytic continuation \
                         [|num| = {:.3e}, |g_prev[{k}]| = {:.3e}, |f[0]| = {:.3e}, \
                         |f[{k}]| = {:.3e}, |z[{k}] - z[{}]| = {:.3e}]",
                        p - 1,
                        num.norm(),
                        g_prev[k].norm(),
                        f[0].norm(),
                        f[k].norm(),
                        p - 1,
                        (z[k] - z[p - 1]).norm()
                    )));
                }
                let quotient = num / den;
                if !quotient.is_finite() {
                    return Err(FerricError::Convergence(format!(
                        "Padé fit: non-finite Thiele coefficient at order p={p}, sample k={k} \
                         (got {quotient:?}); refusing to propagate NaN/Inf into GW self-energy"
                    )));
                }
                g_curr[k] = quotient;
            }
            coeffs[p] = g_curr[p];
            g_prev = g_curr;
        }
        Ok(Self { z, coeffs })
    }

    /// Evaluate C_N(z) using the bottom-up recursion.
    pub fn eval(&self, z: Complex64) -> Complex64 {
        let n = self.coeffs.len();
        // Start from the innermost: A = 1.
        let mut acc = Complex64::new(1.0, 0.0);
        for p in (1..n).rev() {
            // acc <- 1 + a_p (z - z_{p-1}) / acc
            acc = Complex64::new(1.0, 0.0) + self.coeffs[p] * (z - self.z[p - 1]) / acc;
        }
        self.coeffs[0] / acc
    }

    /// `g_k = ∂C_N(x)/∂f_k`: how the continued fraction through `(z, f)`
    /// at `x` responds to each node value. Forward-mode differentiation of
    /// the recursion of [`PadeCF::fit`] and of the bottom-up [`PadeCF::eval`]
    /// (`C_N` is holomorphic in every `f_k`), `O(N³)` for all `k`. A port of
    /// `thiele_sensitivity` in `scripts/prototypes/gw_continuation_proto.py`;
    /// claim CD5 of `scripts/gw_contour_deformation_sympy.py` checks it
    /// against an 80-digit central difference. Non-finite entries mean the
    /// recursion broke down (the fit itself refuses that case).
    pub fn node_sensitivity(z: &[Complex64], f: &[Complex64], x: Complex64) -> Vec<Complex64> {
        let n = z.len();
        assert_eq!(f.len(), n, "Padé sensitivity: z and f length mismatch");
        let zero = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        // g[j] and dg[j][k] = ∂g[j]/∂f_k, advanced in place order by order:
        // row p reads only g[p − 1] (final since order p − 1) and g[j].
        let mut g = f.to_vec();
        let mut dg: Vec<Vec<Complex64>> = (0..n)
            .map(|j| (0..n).map(|k| if j == k { one } else { zero }).collect())
            .collect();
        let mut a = Vec::with_capacity(n);
        let mut da: Vec<Vec<Complex64>> = Vec::with_capacity(n);
        if n == 0 {
            return Vec::new();
        }
        a.push(g[0]);
        da.push(dg[0].clone());
        for p in 1..n {
            let (gp, dgp) = (g[p - 1], dg[p - 1].clone());
            for j in p..n {
                let num = gp - g[j];
                let dz = z[j] - z[p - 1];
                let den = dz * g[j];
                let gnew = num / den;
                let den2 = den * den;
                for k in 0..n {
                    let dnum = dgp[k] - dg[j][k];
                    let dden = dz * dg[j][k];
                    dg[j][k] = (dnum * den - num * dden) / den2;
                }
                g[j] = gnew;
            }
            a.push(g[p]);
            da.push(dg[p].clone());
        }
        let mut acc = one;
        let mut dacc = vec![zero; n];
        for p in (1..n).rev() {
            let t = x - z[p - 1];
            let acc2 = acc * acc;
            for k in 0..n {
                dacc[k] = t * (da[p][k] * acc - a[p] * dacc[k]) / acc2;
            }
            acc = one + a[p] * t / acc;
        }
        let acc2 = acc * acc;
        (0..n)
            .map(|k| (da[0][k] * acc - a[0] * dacc[k]) / acc2)
            .collect()
    }

    /// Numerical derivative dC/dz via 4-point central differences on the
    /// imaginary axis (real z evaluations near a small offset). For Σ_c
    /// we evaluate at real ω, so use real-axis central differences.
    pub fn deriv_real(&self, omega: f64, h: f64) -> Complex64 {
        let fp1 = self.eval(Complex64::new(omega + h, 0.0));
        let fm1 = self.eval(Complex64::new(omega - h, 0.0));
        let fp2 = self.eval(Complex64::new(omega + 2.0 * h, 0.0));
        let fm2 = self.eval(Complex64::new(omega - 2.0 * h, 0.0));
        (Complex64::new(-1.0, 0.0) * fp2 + Complex64::new(8.0, 0.0) * fp1
            - Complex64::new(8.0, 0.0) * fm1
            + Complex64::new(1.0, 0.0) * fm2)
            / (12.0 * h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Padé must interpolate exactly at the support points.
    #[test]
    fn interpolation_identity() {
        // Test function: f(z) = 1 / (z² + 1) -- has poles at ±i, real on
        // the imaginary axis above |z| > 1.
        let omegas = [0.1_f64, 0.3, 0.7, 1.5, 3.0, 8.0];
        let z: Vec<Complex64> = omegas.iter().map(|&w| Complex64::new(0.0, w)).collect();
        let f: Vec<Complex64> = z
            .iter()
            .map(|&zi| Complex64::new(1.0, 0.0) / (zi * zi + Complex64::new(1.0, 0.0)))
            .collect();
        let pade = PadeCF::fit(z.clone(), &f).expect("well-conditioned Padé fit must not error");
        for (zi, fi) in z.iter().zip(f.iter()) {
            let pi = pade.eval(*zi);
            let err = (pi - *fi).norm();
            assert!(err < 1e-8, "interpolation err at z={zi:?}: {err}");
        }
    }

    /// `node_sensitivity` against a central difference of fit+eval in each
    /// node value (`C_N` is holomorphic in `f_k`, so a real step gives
    /// `g_k`), on a GW-like setup: 8 ef-shifted nodes, evaluation on the
    /// real axis between them and the nearest poles. Measured worst relative error ~1e-9 (the
    /// difference's own O(h²) + rounding/h); bar 1e-6.
    #[test]
    fn node_sensitivity_matches_finite_differences() {
        // 30 poles: more than the nodes, so the recursion does not terminate
        // (fewer would make its later coefficients 0/0 noise).
        let f = |z: Complex64| -> Complex64 {
            (0..30)
                .map(|j| {
                    let t = j as f64;
                    let p = if j % 2 == 0 {
                        -0.5 - 0.1 * t
                    } else {
                        0.3 + 0.12 * t
                    };
                    Complex64::new(0.03 + 0.002 * t, 0.0) / (z - Complex64::new(p, 0.0))
                })
                .sum()
        };
        let ef = -0.1_f64;
        let n = 8usize;
        let z: Vec<Complex64> = (0..n)
            .map(|k| Complex64::new(ef, 0.05 * 1.8_f64.powi(k as i32)))
            .collect();
        let fv: Vec<Complex64> = z.iter().map(|&zi| f(zi)).collect();
        let x = Complex64::new(-0.4, 0.0);
        let g = PadeCF::node_sensitivity(&z, &fv, x);
        let h = 1e-6;
        let mut worst = 0.0f64;
        for k in 0..n {
            let mut fp = fv.clone();
            let mut fm = fv.clone();
            fp[k] += Complex64::new(h * fv[k].norm(), 0.0);
            fm[k] -= Complex64::new(h * fv[k].norm(), 0.0);
            let cp = PadeCF::fit(z.clone(), &fp).unwrap().eval(x);
            let cm = PadeCF::fit(z.clone(), &fm).unwrap().eval(x);
            let fd = (cp - cm) / (2.0 * h * fv[k].norm());
            worst = worst.max((g[k] - fd).norm() / g[k].norm().max(1e-12));
        }
        assert!(
            worst < 1e-6,
            "node sensitivity vs FD: worst rel {worst:.2e}"
        );
    }

    /// GW-realistic regime: ef-shifted nodes (Re = ef ≠ 0), evaluate far away on
    /// the real axis. f(z) = 1/(z−0.5) + 0.3/(z+1.2); 18 geometric nodes at
    /// ef + iω; eval at −0.17. PySCF pade_thiele gives −1.2012751775 (= exact).
    #[test]
    fn shifted_nodes_far_eval_matches_exact() {
        let f = |z: Complex64| {
            Complex64::new(1.0, 0.0) / (z - Complex64::new(0.5, 0.0))
                + Complex64::new(0.3, 0.0) / (z + Complex64::new(1.2, 0.0))
        };
        let ef = -0.0954_f64;
        let n = 18;
        let z: Vec<Complex64> = (0..n)
            .map(|k| {
                let t = k as f64 / (n as f64 - 1.0);
                let w = (0.01_f64.ln() + t * (5.0_f64.ln() - 0.01_f64.ln())).exp();
                Complex64::new(ef, w)
            })
            .collect();
        let fv: Vec<Complex64> = z.iter().map(|&zi| f(zi)).collect();
        let pade = PadeCF::fit(z, &fv).expect("well-conditioned Padé fit must not error");
        let val = pade.eval(Complex64::new(-0.17, 0.0));
        let exact = f(Complex64::new(-0.17, 0.0)).re; // −1.2012751775
        assert!(
            (val.re - exact).abs() < 1e-6,
            "shifted-node far-eval Padé: got {:.10}, exact {:.10}",
            val.re,
            exact
        );
    }

    /// On the real axis, f(ω) = 1/(1−ω²) → diverges at ω = ±1. Padé from
    /// imag-axis data should reproduce the simple pole structure.
    #[test]
    fn pole_reproduction() {
        let omegas = [0.2_f64, 0.5, 1.0, 2.0, 4.0, 10.0];
        let z: Vec<Complex64> = omegas.iter().map(|&w| Complex64::new(0.0, w)).collect();
        // f(z) = 1 / (1 - z²)  (so f(iω) = 1/(1+ω²) is real)
        let f: Vec<Complex64> = z
            .iter()
            .map(|&zi| Complex64::new(1.0, 0.0) / (Complex64::new(1.0, 0.0) - zi * zi))
            .collect();
        let pade = PadeCF::fit(z, &f).expect("well-conditioned Padé fit must not error");
        // Evaluate at real ω = 0.5 → exact = 1/(1−0.25) = 4/3.
        let val = pade.eval(Complex64::new(0.5, 0.0));
        let exact = 1.0 / (1.0 - 0.25);
        assert!(
            (val.re - exact).abs() < 1e-6 && val.im.abs() < 1e-6,
            "Padé real-axis eval failed: got {val:?}, exact {exact}"
        );
    }

    /// A state whose Σc is exactly zero at every node is the model C == 0,
    /// not a breakdown (0/0 in the Thiele recursion).
    #[test]
    fn fit_of_an_identically_zero_function_is_the_zero_model() {
        let z: Vec<Complex64> = [0.0_f64, 0.05, 0.2, 0.9]
            .iter()
            .map(|&w| Complex64::new(-0.3, w))
            .collect();
        let f = vec![Complex64::new(0.0, 0.0); z.len()];
        let pade = PadeCF::fit(z, &f).expect("a zero self-energy must fit, not error");
        for x in [-1.0_f64, -0.3, 0.0, 0.7] {
            let v = pade.eval(Complex64::new(x, 0.0));
            assert_eq!(v, Complex64::new(0.0, 0.0), "C({x}) = {v:?}");
            assert_eq!(pade.deriv_real(x, 0.05), Complex64::new(0.0, 0.0));
        }
    }

    /// A fraction that terminates before the last node (f is a degree-1
    /// rational) must still reproduce every sample.
    #[test]
    fn fit_of_an_exactly_terminating_fraction_reproduces_the_samples() {
        let z: Vec<Complex64> = [0.1_f64, 0.4, 0.9, 1.7, 3.0]
            .iter()
            .map(|&w| Complex64::new(0.0, w))
            .collect();
        let f: Vec<Complex64> = z
            .iter()
            .map(|&zi| Complex64::new(2.0, 0.0) / (zi + Complex64::new(1.5, 0.0)))
            .collect();
        let pade = PadeCF::fit(z.clone(), &f).expect("terminating fraction fits");
        for (zi, fi) in z.iter().zip(&f) {
            assert!((pade.eval(*zi) - fi).norm() < 1e-10, "sample at {zi:?}");
        }
    }

    /// A non-zero numerator over a zero denominator is a real pole and stays
    /// an error (here f[1] == 0 while f[0] != 0).
    #[test]
    fn fit_still_errors_on_a_zero_sample_beside_a_nonzero_one() {
        let z: Vec<Complex64> = [0.1_f64, 0.4, 0.9]
            .iter()
            .map(|&w| Complex64::new(0.0, w))
            .collect();
        let f = vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.5, 0.0),
        ];
        assert!(PadeCF::fit(z, &f).is_err());
    }

    /// A repeated support node (z_1 == z_0) drives the Thiele recursion's
    /// first denominator, (z_1 − z_0) · g_prev[1], to zero. Before the
    /// guard this silently produced NaN/Inf coefficients that would flow
    /// uncaught into `eval`/`deriv_real`; now `fit` must return `Err`.
    #[test]
    fn fit_errors_on_repeated_support_node() {
        let z = vec![
            Complex64::new(0.0, 0.5),
            Complex64::new(0.0, 0.5), // duplicate of z[0]
            Complex64::new(0.0, 1.0),
        ];
        let f: Vec<Complex64> = z
            .iter()
            .map(|&zi| Complex64::new(1.0, 0.0) / (zi * zi + Complex64::new(1.0, 0.0)))
            .collect();
        let result = PadeCF::fit(z, &f);
        assert!(
            result.is_err(),
            "repeated support node must return Err, not silently propagate NaN/Inf coefficients"
        );
    }
}
