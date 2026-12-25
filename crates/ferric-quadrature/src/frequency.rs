//! Imaginary-frequency grids on `[0, ∞)` that need no knowledge of the
//! integrand: a rule on `[−1, 1]` and a map with one scale, `u₀`.
//! [`crate::elliptic`] is the rule for a known range of excitation energies.

use crate::gauss_legendre::gauss_legendre;

/// Recommended u₀ for ChebyshevTan when paired with Laplace χ₀: smaller
/// u₀ pushes more quadrature points into the Laplace-safe regime (ω·t_max
/// < π/2). On H2O/cc-pVDZ with t_max ≈ 1.5, u₀ = 0.2 keeps 16/20 points on
/// the cheap Laplace path; u₀ = 0.5 keeps only 13/20 (Gauss-Legendre: 15 and
/// 12). Calibrated for the Laplace backend only. Smaller still means
/// the high-ω tail is undersampled, so 0.2 balances safe-fraction vs
/// integrand coverage.
pub const CHEBYSHEV_TAN_RECOMMENDED_U0: f64 = 0.2;

/// Modified Gauss-Chebyshev nodes on `[0,∞)` via the tan-map of
/// Eshuis-Yarkony-Furche (JCP 132, 234114, 2010 §III).
///
/// Transform: ω = u₀ · tan(π(1+x)/4) with x ∈ (−1, 1).
/// Chebyshev-2 weight: w_k^cheb = π/(n+1) · sin²(π·k/(n+1)) on x_k = cos(π·k/(n+1)).
/// Final weight absorbs Jacobian and 1/√(1−x²): w_k = π/(n+1) · sin(θ_k) · (u₀ π/4) · sec²(arg).
///
/// In θ this is the trapezoid rule, so on smooth integrands the error falls
/// as O(n⁻²). The largest node is ω_max = u₀·cot((π/2)·sin²(π/(2(n+1)))):
/// finite at every n, growing as n², and about 0.4 of the Gauss-Legendre
/// map's largest node at equal (n, u₀) (57 vs 145 at n = 20, u₀ = 0.5).
/// The Laplace χ₀ backend falls back to the dense kernel at any node with
/// ω·t_max > π/2. At equal (n, u₀) this grid sends about as many nodes to that
/// fallback as Gauss-Legendre, one fewer or one more depending on t_max (n = 20,
/// u₀ = 0.5: 13 safe nodes to Gauss-Legendre's 12 at t_max ≈ 1.5, but 13 dense
/// nodes to its 12 at t_max = 2π).
/// Lowering u₀ moves more nodes onto the Laplace path than the scheme choice does.
pub fn chebyshev_tan_nodes(n: usize, u0: f64) -> (Vec<f64>, Vec<f64>) {
    let mut freqs = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let np1 = (n + 1) as f64;
    let pi = std::f64::consts::PI;
    for k in 1..=n {
        let theta_k = pi * (k as f64) / np1;
        let x_k = theta_k.cos();
        let arg = pi * (1.0 + x_k) / 4.0;
        let omega_k = u0 * arg.tan();
        let sec2 = 1.0 / arg.cos().powi(2);
        // w_k^cheb-2 · Jacobian · 1/sqrt(1-x²)
        //   = π/(n+1) · sin²(θ) · (u₀π/4)·sec²(arg) / sin(θ)
        //   = π/(n+1) · sin(θ) · (u₀π/4) · sec²(arg)
        let w_k = (pi / np1) * theta_k.sin() * (u0 * pi / 4.0) * sec2;
        freqs.push(omega_k);
        weights.push(w_k);
    }
    (freqs, weights)
}

/// Mapped Gauss-Legendre nodes on [0,∞).
///
/// Transform: ω = u₀(1+x)/(1−x), where x_k are standard GL nodes on (−1,1).
/// Jacobian: dω/dx = 2u₀/(1−x)².
/// Transformed weight: w̃_k = w_k · 2u₀ / (1−x_k)².
pub fn gauss_legendre_nodes(n: usize, u0: f64) -> (Vec<f64>, Vec<f64>) {
    let (x, w) = gauss_legendre(n);
    let freqs: Vec<f64> = x.iter().map(|&xi| u0 * (1.0 + xi) / (1.0 - xi)).collect();
    let weights: Vec<f64> = x
        .iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| wi * 2.0 * u0 / (1.0 - xi).powi(2))
        .collect();
    (freqs, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gl_weights_sum_to_pi_over_2() {
        // For f(ω) = 1/(1+ω²), ∫₀^∞ dω = π/2.
        let (freqs, weights) = gauss_legendre_nodes(20, 0.5);
        let sum: f64 = freqs
            .iter()
            .zip(weights.iter())
            .map(|(w, wt)| wt / (1.0 + w * w))
            .sum();
        assert!(
            (sum - std::f64::consts::FRAC_PI_2).abs() < 1e-4,
            "GL quadrature error: |sum - π/2| = {}",
            (sum - std::f64::consts::FRAC_PI_2).abs()
        );
    }

    #[test]
    fn chebyshev_tan_weights_sum_to_pi_over_2() {
        // Same target as GL — must integrate 1/(1+ω²) to π/2 on [0,∞).
        let (freqs, weights) = chebyshev_tan_nodes(20, 0.5);
        let sum: f64 = freqs
            .iter()
            .zip(weights.iter())
            .map(|(w, wt)| wt / (1.0 + w * w))
            .sum();
        // Cheb-2 + tan-map converges as O(n⁻²) (error 3.7e-3 here); see
        // chebyshev_tan_lorentzian_error_falls_as_n_to_the_minus_two.
        assert!(
            (sum - std::f64::consts::FRAC_PI_2).abs() < 1e-2,
            "Cheb-tan: |sum - π/2| = {}",
            (sum - std::f64::consts::FRAC_PI_2).abs()
        );
    }

    #[test]
    fn chebyshev_tan_omega_max_finite() {
        // GL n=20, u₀=0.5 gives max ω ≈ 145; Cheb-tan with the same
        // parameters gives ≈ 57. The exact value is pinned by
        // chebyshev_tan_largest_node_matches_closed_form.
        let (freqs, _) = chebyshev_tan_nodes(20, 0.5);
        let omega_max = freqs.iter().cloned().fold(0.0_f64, f64::max);
        assert!(
            omega_max < 100.0,
            "Cheb-tan max ω = {}, should be tighter than GL (~145)",
            omega_max
        );
    }

    /// Exactness anchor for the Chebyshev-Tan weight. For the Lorentzian
    /// f(ω) = u₀/(u₀² + ω²), the tan-map Jacobian cancels f exactly:
    /// f(ω(x))·dω/dx = π/4 for every x. The rule therefore reduces to
    /// (π/4)·(π/(n+1))·Σ_k sin θ_k = (π/4)·(π/(n+1))·cot(π/(2(n+1))), a closed
    /// form that holds to round-off at every n. Any change to the sin θ
    /// factor, the 1/(n+1) step, the u₀π/4 factor or the sec² Jacobian
    /// breaks it.
    #[test]
    fn chebyshev_tan_lorentzian_at_a_equals_u0_matches_closed_form() {
        let pi = std::f64::consts::PI;
        for &u0 in &[0.2, 0.5, 1.3] {
            for &n in &[1usize, 4, 14, 20, 64] {
                let (freqs, weights) = chebyshev_tan_nodes(n, u0);
                let sum: f64 = freqs
                    .iter()
                    .zip(&weights)
                    .map(|(w, wt)| wt * u0 / (u0 * u0 + w * w))
                    .sum();
                let np1 = (n + 1) as f64;
                let exact = (pi / 4.0) * (pi / np1) / (pi / (2.0 * np1)).tan();
                assert!(
                    (sum - exact).abs() < 1e-13,
                    "u0={u0} n={n}: rule {sum} vs closed form {exact}"
                );
            }
        }
    }

    /// Convergence of the Chebyshev-Tan rule on ∫₀^∞ a/(a²+ω²) dω = π/2 with
    /// a ≠ u₀. The rule is the trapezoid rule in θ on an integrand that
    /// vanishes like sin θ at both ends, so the error is O(n⁻²): doubling n
    /// divides it by about 4.
    #[test]
    fn chebyshev_tan_lorentzian_error_falls_as_n_to_the_minus_two() {
        let half_pi = std::f64::consts::FRAC_PI_2;
        let u0 = 0.5;
        for &a in &[0.3, 3.0] {
            let err = |n: usize| {
                let (freqs, weights) = chebyshev_tan_nodes(n, u0);
                let sum: f64 = freqs
                    .iter()
                    .zip(&weights)
                    .map(|(w, wt)| wt * a / (a * a + w * w))
                    .sum();
                (sum - half_pi).abs()
            };
            let (e20, e40, e80) = (err(20), err(40), err(80));
            assert!(e80 < 1e-3, "a={a}: error at n=80 is {e80}");
            for (lo, hi) in [(e20, e40), (e40, e80)] {
                let ratio = lo / hi;
                assert!(
                    (3.5..4.5).contains(&ratio),
                    "a={a}: error ratio on doubling n is {ratio} (expected ~4)"
                );
            }
        }
    }

    /// The largest Chebyshev-Tan node is at k = 1:
    /// ω_max = u₀·cot((π/2)·sin²(π/(2(n+1)))). It is finite at every n and
    /// grows as n², like the Gauss-Legendre map's largest node; at equal
    /// (n, u₀) it is about 0.4 of the Gauss-Legendre one.
    #[test]
    fn chebyshev_tan_largest_node_matches_closed_form() {
        let pi = std::f64::consts::PI;
        for &(n, u0) in &[(10usize, 0.5), (20, 0.5), (20, 0.2), (40, 1.0)] {
            let (freqs, _) = chebyshev_tan_nodes(n, u0);
            let omega_max = freqs.iter().cloned().fold(0.0_f64, f64::max);
            let s = (pi / (2.0 * (n + 1) as f64)).sin();
            let exact = u0 / (0.5 * pi * s * s).tan();
            assert!(
                ((omega_max - exact) / exact).abs() < 1e-12,
                "n={n} u0={u0}: largest node {omega_max} vs closed form {exact}"
            );
            let (gl_freqs, _) = gauss_legendre_nodes(n, u0);
            let gl_max = gl_freqs.iter().cloned().fold(0.0_f64, f64::max);
            let ratio = omega_max / gl_max;
            assert!(
                (0.3..0.5).contains(&ratio),
                "n={n} u0={u0}: CT/GL largest-node ratio {ratio}"
            );
        }
    }

    #[test]
    fn nodes_are_positive() {
        let (freqs, weights) = gauss_legendre_nodes(12, 0.5);
        assert_eq!(freqs.len(), 12);
        assert_eq!(weights.len(), 12);
        for (&f, &w) in freqs.iter().zip(weights.iter()) {
            assert!(f > 0.0, "freq must be positive, got {}", f);
            assert!(w > 0.0, "weight must be positive, got {}", w);
        }
    }
}
