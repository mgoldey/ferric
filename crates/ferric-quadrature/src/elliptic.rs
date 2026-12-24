//! Elliptic midpoint rule on `[0, ∞)` for sums of Lorentzians whose poles are
//! known to lie in an interval.
//!
//! For every `e` in `[a, b]` the rule integrates `(2/π) e/(ω² + e²)` to 1 with
//! a relative error that has a closed form, so `n` points come with a bound
//! ([`EllipticRule::error_bound`]) before anything is evaluated. The nodes are
//! `ω = a·sc(u|k')`, `k = a/b`, at the midpoints of `n` equal steps of `u` on
//! `[0, K']`: the substitution of N. Hale, N. J. Higham and
//! L. N. Trefethen, "Computing A^α, log(A), and Related Matrix Functions by
//! Contour Integrals", SIAM J. Numer. Anal. 46, 2505-2523 (2008). In `u` the integrand has period `2K'` and its
//! nearest poles sit on `Im u = ±K` whatever `e`, so the midpoint rule
//! converges as `exp(−2πnK/K')`: `n` grows with the logarithm of `b/a` only.
//!
//! Derivation: `book/src/18-rpa/02-quadratures.md#quadratures-elliptic`.

use ferric_core::FerricError;

/// Nodes, weights and the a priori error bound of the rule on one interval.
#[derive(Debug, Clone, PartialEq)]
pub struct EllipticRule {
    /// Nodes `ω_j`, ascending, with `ω_j ω_{n+1−j} = a b`.
    pub nodes: Vec<f64>,
    /// Weights, the Jacobian included: `∫₀^∞ f dω ≈ Σ_j weights[j] f(nodes[j])`.
    pub weights: Vec<f64>,
    /// Bound on the relative error of `∫₀^∞ e/(ω² + e²) dω` for every
    /// `e ∈ [a, b]`: [`error_bound`].
    pub error_bound: f64,
}

impl EllipticRule {
    /// The `n`-point rule for poles in `[a, b]`, `0 < a <= b`.
    pub fn new(n: usize, a: f64, b: f64) -> Result<Self, FerricError> {
        let bound = error_bound(n, a, b)?;
        let k = a / b;
        let step = quarter_period(k) / n as f64;
        let mut nodes = vec![0.0; n];
        let mut weights = vec![0.0; n];
        // The upper half is the mirror image of the lower one (ω → ab/ω),
        // which keeps every elliptic function away from its pole at u = K'.
        for i in 0..n.div_ceil(2) {
            let (sc, slope) = sc_and_slope((i as f64 + 0.5) * step, k);
            let (w, dw) = (a * sc, a * slope * step);
            nodes[i] = w;
            weights[i] = dw;
            let j = n - 1 - i;
            if j != i {
                nodes[j] = a * (b / w);
                weights[j] = dw * (a / w) * (b / w);
            }
        }
        Ok(Self {
            nodes,
            weights,
            error_bound: bound,
        })
    }
}

/// `4/(e^X − 1)`, `X = 2πnK(k)/K'(k)`, `k = a/b`: the largest relative error
/// of the `n`-point rule over `∫₀^∞ e/(ω² + e²) dω`, `e ∈ [a, b]`.
pub fn error_bound(n: usize, a: f64, b: f64) -> Result<f64, FerricError> {
    if n == 0 || !(a > 0.0 && b >= a && b.is_finite()) {
        return Err(FerricError::General(format!(
            "elliptic quadrature: need n > 0 and 0 < a <= b < inf, got n = {n}, [{a}, {b}]"
        )));
    }
    let k = a / b;
    // K' = K(k') = π/(2 agm(1, k)); K = K(k) = π/(2 agm(1, k')).
    let comp = ((1.0 - k) * (1.0 + k)).sqrt();
    if comp == 0.0 {
        return Ok(0.0);
    }
    let ratio = agm(1.0, k) / agm(1.0, comp);
    Ok(4.0 / (2.0 * std::f64::consts::PI * n as f64 * ratio).exp_m1())
}

/// Arithmetic-geometric mean of two positive numbers.
fn agm(mut x: f64, mut y: f64) -> f64 {
    for _ in 0..64 {
        if (x - y).abs() <= 1e-15 * x.abs() {
            break;
        }
        (x, y) = (0.5 * (x + y), (x * y).sqrt());
    }
    0.5 * (x + y)
}

/// `K(k')`, the complete elliptic integral at the complementary modulus of `k`.
fn quarter_period(k: f64) -> f64 {
    std::f64::consts::FRAC_PI_2 / agm(1.0, k)
}

/// `sc(u|k')` and `d sc/du = dn/cn²` for `0 <= u <= K'/2`, by descending
/// Landen steps (Abramowitz and Stegun 16.4), with `k` the complementary
/// modulus of `k'`.
fn sc_and_slope(u: f64, k: f64) -> (f64, f64) {
    let mut a = vec![1.0f64];
    let mut c = vec![((1.0 - k) * (1.0 + k)).sqrt()];
    let (mut last_a, mut b) = (1.0f64, k);
    while c[c.len() - 1] > 1e-16 * last_a && a.len() < 40 {
        let next = 0.5 * (last_a + b);
        c.push(0.5 * (last_a - b));
        b = (last_a * b).sqrt();
        a.push(next);
        last_a = next;
    }
    let steps = a.len() - 1;
    let mut phi = 2f64.powi(steps as i32) * last_a * u;
    for i in (1..=steps).rev() {
        phi = 0.5 * (phi + (c[i] / a[i] * phi.sin()).asin());
    }
    let (s, co) = phi.sin_cos();
    let dn = (co * co + k * k * s * s).sqrt();
    (s / co, dn / (co * co))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relative error of `(2/π) Σ w e/(ω² + e²)` against its exact value 1.
    fn miss(rule: &EllipticRule, e: f64) -> f64 {
        let s: f64 = rule
            .nodes
            .iter()
            .zip(&rule.weights)
            .map(|(w, dw)| dw * e / (w * w + e * e))
            .sum();
        (s * std::f64::consts::FRAC_2_PI - 1.0).abs()
    }

    /// The closed-form bound holds on the whole interval, ends included, and
    /// is reached there: a rule with a wrong period, Jacobian or mirror image
    /// misses it by orders of magnitude.
    #[test]
    fn the_error_bound_holds_and_is_attained() {
        for r in [1.5, 5.0, 30.0, 1e2, 1e3, 1e4, 1e5] {
            for n in [1usize, 5, 8, 12, 20, 21] {
                let (a, b) = (0.3, 0.3 * r);
                let rule = EllipticRule::new(n, a, b).unwrap();
                let worst = (0..=400)
                    .map(|i| miss(&rule, a * (b / a).powf(i as f64 / 400.0)))
                    .fold(0.0, f64::max);
                let bound = rule.error_bound;
                let rounding = 1e-13;
                assert!(
                    worst <= bound * (1.0 + 1e-4) + rounding,
                    "R = {r}, n = {n}: error {worst:e} > bound {bound:e}"
                );
                // 4/(e^X − 1) bounds 4 Σ_l 1/(2 cosh lX) to O(e^-X).
                if bound > 1e-10 && bound < 1e-2 {
                    assert!(
                        worst > 0.9 * bound,
                        "R = {r}, n = {n}: error {worst:e} far below bound {bound:e}"
                    );
                }
            }
        }
    }

    /// Nodes ascend, mirror as `ω_j ω_{n+1−j} = ab`, and weights are positive.
    #[test]
    fn nodes_ascend_and_mirror() {
        for n in [1usize, 2, 7, 20] {
            let r = EllipticRule::new(n, 0.4, 250.0).unwrap();
            assert!(r.nodes.windows(2).all(|w| w[0] < w[1]));
            assert!(r.weights.iter().all(|&w| w > 0.0));
            for j in 0..n {
                let p = r.nodes[j] * r.nodes[n - 1 - j];
                assert!((p / 100.0 - 1.0).abs() < 1e-12, "n = {n}, j = {j}: {p}");
            }
        }
    }

    /// One energy (`a == b`): the rule is the trapezoid rule of the arctangent
    /// map, exact for the Lorentzian at that energy for every `n`.
    #[test]
    fn a_single_energy_is_exact() {
        let r = EllipticRule::new(3, 0.7, 0.7).unwrap();
        assert_eq!(r.error_bound, 0.0);
        assert!(miss(&r, 0.7) < 1e-14);
    }

    #[test]
    fn bad_input_is_an_error() {
        for (n, a, b) in [
            (0, 1.0, 2.0),
            (5, 0.0, 2.0),
            (5, -1.0, 2.0),
            (5, 2.0, 1.0),
            (5, 1.0, f64::INFINITY),
            (5, f64::NAN, 1.0),
        ] {
            assert!(EllipticRule::new(n, a, b).is_err(), "{n} {a} {b}");
        }
    }
}
