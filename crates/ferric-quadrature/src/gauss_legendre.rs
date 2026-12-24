//! Gauss-Legendre nodes and weights: the one routine every crate calls.
//!
//! Newton's method on the three-term recurrence of `P_n` finds a root to about
//! one unit in the last place, but the weight then inherits the rounding of the
//! recurrence, amplified by `1/(1 − x²)`: hundreds of units at 50 points. So the
//! root gets two more steps in double-double arithmetic, and the weight comes
//! from the same recurrence there. The nodes are the correctly rounded ones and
//! the weights are good to a few units in the last place (measured against 40
//! digits for n up to 256).

/// An unevaluated sum of two `f64`, the second below the rounding of the first.
type Dd = (f64, f64);

/// `a + b` exactly (Knuth).
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

/// `a · b` exactly (Dekker). Not `mul_add`, which is a library call where the
/// target has no such instruction.
fn two_prod(a: f64, b: f64) -> Dd {
    let split = |x: f64| {
        let c = 134_217_729.0 * x; // 2^27 + 1
        let hi = c - (c - x);
        (hi, x - hi)
    };
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

fn add(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.0, b.0);
    two_sum(s, e + (a.1 + b.1))
}

fn mul(a: Dd, b: Dd) -> Dd {
    let (p, e) = two_prod(a.0, b.0);
    two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

fn div(a: Dd, k: f64) -> Dd {
    let q = a.0 / k;
    let (p, e) = two_prod(q, k);
    two_sum(q, ((a.0 - p) - e + a.1) / k)
}

/// `(P_n(x), P_n'(x))`, `n >= 2`.
fn legendre_and_deriv(n: usize, x: f64) -> (f64, f64) {
    let (mut p_prev, mut p) = (1.0, x);
    for k in 2..=n {
        let next = ((2 * k - 1) as f64 * x * p - (k - 1) as f64 * p_prev) / k as f64;
        p_prev = p;
        p = next;
    }
    (p, n as f64 * (x * p - p_prev) / (x * x - 1.0))
}

/// `(P_n(x), P_{n−1}(x))`, `n >= 1`, in double-double.
fn legendre_pair(n: usize, x: Dd) -> (Dd, Dd) {
    let (mut p_prev, mut p) = ((1.0, 0.0), x);
    for k in 2..=n {
        let up = mul(mul(x, p), ((2 * k - 1) as f64, 0.0));
        let down = mul(p_prev, (-((k - 1) as f64), 0.0));
        p_prev = p;
        p = div(add(up, down), k as f64);
    }
    (p, p_prev)
}

/// `1 − x²`.
fn one_minus_square(x: Dd) -> f64 {
    let (hi, lo) = mul(x, x);
    add((1.0, 0.0), (-hi, -lo)).0
}

/// The `i`-th largest root of `P_n` (`i < n/2`, so it is positive) and its
/// weight.
fn root_and_weight(n: usize, i: usize) -> (f64, f64) {
    let mut start = (std::f64::consts::PI * (4 * i + 3) as f64 / (4 * n + 2) as f64).cos();
    for _ in 0..100 {
        let (p, dp) = legendre_and_deriv(n, start);
        let step = p / dp;
        start -= step;
        if step.abs() < 1e-15 {
            break;
        }
    }
    let mut x: Dd = (start, 0.0);
    for _ in 0..2 {
        let (p, p_prev) = legendre_pair(n, x);
        let dp = n as f64 * (p_prev.0 - x.0 * p.0) / one_minus_square(x);
        x = add(x, (-p.0 / dp, 0.0));
    }
    // With P_n(x) = 0, 2/((1 − x²) P_n'(x)²) = 2 (1 − x²)/(n P_{n−1}(x))².
    let slope = n as f64 * legendre_pair(n, x).1 .0;
    (x.0, 2.0 * one_minus_square(x) / (slope * slope))
}

/// The `n`-point Gauss-Legendre rule on `[−1, 1]`, `(nodes, weights)`, nodes
/// ascending: exact for polynomials of degree `2n − 1`. Nodes and weights are
/// symmetric to the last bit, and the middle node of an odd rule is 0.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n / 2 {
        let (node, weight) = root_and_weight(n, i);
        (x[i], x[n - 1 - i]) = (-node, node);
        (w[i], w[n - 1 - i]) = (weight, weight);
    }
    if n % 2 == 1 {
        let slope = n as f64 * legendre_pair(n, (0.0, 0.0)).1 .0;
        w[n / 2] = 2.0 / (slope * slope);
    }
    (x, w)
}

/// [`gauss_legendre`] moved to `[0, 1]`.
pub fn gauss_legendre_unit(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (x, w) = gauss_legendre(n);
    (
        x.iter().map(|x| 0.5 * (x + 1.0)).collect(),
        w.iter().map(|w| 0.5 * w).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(n, i, x_i, w_i)` from mpmath at 40 digits. The nodes agree to the last
    /// bit, the weights to 6 units of 2^-53; the plain recurrence missed the
    /// 48-point weights by 350 or more.
    #[test]
    fn nodes_and_weights_match_forty_digit_values() {
        let reference = [
            (2, 1, 0.577_350_269_189_625_764_51, 1.0),
            (5, 2, 0.0, 0.568_888_888_888_888_888_89),
            (
                5,
                3,
                0.538_469_310_105_683_091_04,
                0.478_628_670_499_366_468_04,
            ),
            (
                5,
                4,
                0.906_179_845_938_663_992_8,
                0.236_926_885_056_189_087_51,
            ),
            (
                20,
                10,
                0.076_526_521_133_497_333_755,
                0.152_753_387_130_725_850_7,
            ),
            (
                20,
                15,
                0.746_331_906_460_150_792_61,
                0.101_930_119_817_240_435_04,
            ),
            (
                20,
                19,
                0.993_128_599_185_094_924_79,
                0.017_614_007_139_152_118_312,
            ),
            (
                48,
                24,
                0.032_380_170_962_869_362_033,
                0.064_737_696_812_683_922_503,
            ),
            (
                48,
                36,
                0.724_034_130_923_814_654_67,
                0.044_674_560_856_694_280_419,
            ),
            (
                48,
                47,
                0.998_771_007_252_426_118_6,
                0.003_153_346_052_305_838_632_7,
            ),
        ];
        for (n, i, node, weight) in reference {
            let (x, w) = gauss_legendre(n);
            assert_eq!(x[i], node, "n = {n}, node {i}");
            assert_eq!((x[n - 1 - i], w[n - 1 - i]), (-x[i], w[i]));
            let off = (w[i] - weight).abs() / weight;
            assert!(off <= 3.0 * f64::EPSILON, "n = {n}, weight {i}: {off:e}");
        }
    }

    /// Moments up to the highest degree the rule is exact for, and not one more.
    #[test]
    fn exact_to_degree_two_n_minus_one() {
        for n in 1..=64usize {
            let (x, w) = gauss_legendre(n);
            assert!(x.windows(2).all(|p| p[0] < p[1]), "n = {n}: not ascending");
            let moment = |k: usize| -> f64 {
                x.iter()
                    .zip(&w)
                    .map(|(x, w)| w * x.powi(k as i32))
                    .sum::<f64>()
            };
            for k in (0..2 * n).step_by(2) {
                let exact = 2.0 / (k + 1) as f64;
                assert!((moment(k) - exact).abs() < 1e-14, "n = {n}, x^{k}");
            }
            if n <= 12 {
                let exact = 2.0 / (2 * n + 1) as f64;
                assert!((moment(2 * n) - exact).abs() > 1e-9, "n = {n}");
            }
        }
        assert_eq!(gauss_legendre(0), (vec![], vec![]));
    }

    #[test]
    fn the_unit_interval_rule_integrates_powers() {
        let (x, w) = gauss_legendre_unit(16);
        assert!(x.iter().all(|x| (0.0..1.0).contains(x)));
        for k in 0..32 {
            let got: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(k)).sum();
            assert!((got - 1.0 / f64::from(k + 1)).abs() < 1e-15 * 4.0, "x^{k}");
        }
    }
}
