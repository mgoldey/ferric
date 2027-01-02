//! The one Jacobi kernel of the iterative localization schemes.
//!
//! Every one of them maximizes `F(U) = Σ_k w_k Σ_i (Q^k_ii)^p` over
//! orthogonal rotations `U` of a set of orbitals, for symmetric operators
//! `Q^k` in that orbital basis. The schemes differ only in the operators:
//! dipoles (Foster-Boys), dipoles and the Fock block (λ-Boys), Resta
//! phases (periodic Berghold), atomic populations (Pipek-Mezey, IBO) and
//! three-index RI factors (Edmiston-Ruedenberg). Derivation: book section
//! `orbital-localization`.
//!
//! One plane rotation of orbitals `i < j` is `i' = c i + s j`,
//! `j' = −s i + c j`, with `θ = atan2(b, a)/4`. Pairs are visited in the
//! fixed order `i < j`, row by row, on one thread, so the result does not
//! depend on the thread count.

use ndarray::{s, Array2};
use std::borrow::Borrow;

/// The power `p` of the diagonal elements in the functional.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Power {
    /// `p = 2`: the pair angle is the exact maximum in the plane.
    #[default]
    Two,
    /// `p = 4` (Knizia 2013, for IBOs): the pair angle zeroes the gradient
    /// at convergence but is not the exact in-plane maximum on the way.
    Four,
}

/// Which pairs a sweep rotates, and how it computes their angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepRules {
    /// The power of the functional.
    pub power: Power,
    /// Rotations with `|θ|` below this are not applied.
    pub skip_angle: f64,
    /// Pairs with `hypot(a, b) <= flat` have no preferred angle and are left
    /// alone.
    pub flat: f64,
    /// `> 0`: skip a pair whose coupling `Σ_k Q_ij²` is below
    /// `screen_tau² Σ_k (Q_ii − Q_jj)²` (every skipped rotation then has
    /// `|θ| ≤ screen_tau`).
    pub screen_tau: f64,
    /// `> 0`: a pair with `Σ_k |w_k| (d_k² + Q_ij²) <= noise²`,
    /// `d_k = (Q_ii − Q_jj)/2`, has no preferred angle (rotating it changes no
    /// operator beyond `noise`) and is neither rotated nor counted. Symmetric
    /// molecules have such pairs, the two π bonds of N2 for one, and their
    /// angle would be rounding noise.
    pub noise: f64,
}

/// What one sweep did.
#[derive(Debug, Clone, Copy, Default)]
pub struct SweepStats {
    /// Largest `|θ|` of the evaluated pairs.
    pub max_angle: f64,
    /// Pairs whose angle was computed.
    pub evaluated: u64,
    /// Pairs skipped by the screen.
    pub screened: u64,
}

/// One operator's share of the `(a, b)` of [`pair_ab`].
///
/// At `p = 4` the difference `Q_ii − Q_jj` is factored out of `a` and `b`.
/// Expanded, they are differences of terms of order one: for two cores on one
/// atom, both populations 1 to 1e-8, the rest is rounding and so is the angle.
pub(crate) fn pair_terms(qii: f64, qjj: f64, qij: f64, power: Power) -> (f64, f64) {
    match power {
        Power::Two => {
            let d = 0.5 * (qii - qjj);
            (d * d - qij * qij, 2.0 * d * qij)
        }
        Power::Four => {
            let (i2, j2) = (qii * qii, qjj * qjj);
            let d = qii - qjj;
            let s = i2 + qii * qjj + j2;
            (d * d * s - 6.0 * (i2 + j2) * (qij * qij), 4.0 * qij * d * s)
        }
    }
}

/// The `(a, b)` of one pair: the functional in the `(i, j)` plane is
/// stationary at `tan 4θ = b / a`.
pub(crate) fn pair_ab(
    ops: &[&mut Array2<f64>],
    weights: &[f64],
    i: usize,
    j: usize,
    power: Power,
) -> (f64, f64) {
    ops.iter().zip(weights).fold((0.0, 0.0), |(a, b), (m, &w)| {
        let (da, db) = pair_terms(m[(i, i)], m[(j, j)], m[(i, j)], power);
        (a + w * da, b + w * db)
    })
}

/// Whether the pair is at the floor of [`SweepRules::noise`].
fn invariant(ops: &[&mut Array2<f64>], weights: &[f64], i: usize, j: usize, noise: f64) -> bool {
    let spread: f64 = ops
        .iter()
        .zip(weights)
        .map(|(m, w)| {
            let d = 0.5 * (m[(i, i)] - m[(j, j)]);
            w.abs() * (d * d + m[(i, j)] * m[(i, j)])
        })
        .sum();
    spread <= noise * noise
}

/// Whether a pair with `a = b = 0` at `p = 4` sits on a minimum, which the
/// angle formula cannot leave: `Q = [[0, x], [x, 0]]` is one, and `π/4`
/// takes it to the maximum.
fn quartic_minimum(ops: &[&mut Array2<f64>], weights: &[f64], i: usize, j: usize) -> bool {
    let gain: f64 = ops
        .iter()
        .zip(weights)
        .map(|(m, w)| {
            let (qii, qjj, qij) = (m[(i, i)], m[(j, j)], m[(i, j)]);
            let mean = 0.5 * (qii + qjj);
            w * ((mean + qij).powi(4) + (mean - qij).powi(4) - qii.powi(4) - qjj.powi(4))
        })
        .sum();
    gain > 0.0
}

/// `M ← Rᵀ M R` for the plane rotation of orbitals `i`, `j`.
pub fn rotate_sym_pair(m: &mut Array2<f64>, i: usize, j: usize, c: f64, s: f64) {
    let n = m.nrows();
    for k in 0..n {
        let (a, b) = (m[(k, i)], m[(k, j)]);
        m[(k, i)] = c * a + s * b;
        m[(k, j)] = -s * a + c * b;
    }
    for k in 0..n {
        let (a, b) = (m[(i, k)], m[(j, k)]);
        m[(i, k)] = c * a + s * b;
        m[(j, k)] = -s * a + c * b;
    }
}

/// Rotate rows `i` and `j` of `rows`, one orbital per row.
fn rotate_rows(rows: &mut Array2<f64>, i: usize, j: usize, c: f64, sn: f64) {
    let (mut ri, mut rj) = rows.multi_slice_mut((s![i, ..], s![j, ..]));
    for (x, y) in ri.iter_mut().zip(rj.iter_mut()) {
        let (a, b) = (*x, *y);
        *x = c * a + sn * b;
        *y = -sn * a + c * b;
    }
}

/// Whether the screen of [`SweepRules::screen_tau`] skips the pair.
fn screened(ops: &[&mut Array2<f64>], i: usize, j: usize, tau: f64) -> bool {
    let (mut q2, mut r2) = (0.0, 0.0);
    for m in ops {
        q2 += m[(i, j)] * m[(i, j)];
        r2 += (m[(i, i)] - m[(j, j)]).powi(2);
    }
    q2 < tau * tau * r2
}

/// One sweep over all pairs. `ops` are the operators in the current orbital
/// basis and `rows` the orbitals themselves, one per row (the transpose of a
/// coefficient matrix, or of the accumulated rotation); both are rotated in
/// place.
pub fn sweep(
    ops: &mut [&mut Array2<f64>],
    weights: &[f64],
    rows: &mut Array2<f64>,
    rules: &SweepRules,
) -> SweepStats {
    assert_eq!(ops.len(), weights.len(), "one weight per operator");
    let n = rows.nrows();
    let mut stats = SweepStats::default();
    for i in 0..n {
        for j in (i + 1)..n {
            if rules.screen_tau > 0.0 && screened(ops, i, j, rules.screen_tau) {
                stats.screened += 1;
                continue;
            }
            stats.evaluated += 1;
            if rules.noise > 0.0 && invariant(ops, weights, i, j, rules.noise) {
                continue;
            }
            let (a, b) = pair_ab(ops, weights, i, j, rules.power);
            if !(a.is_finite() && b.is_finite()) {
                // no angle: NaN stays the largest, so the caller cannot
                // mistake this sweep for a converged one
                stats.max_angle = f64::NAN;
                continue;
            }
            if rules.flat > 0.0 && a.hypot(b) <= rules.flat {
                continue;
            }
            let theta = if rules.power == Power::Four
                && a == 0.0
                && b == 0.0
                && quartic_minimum(ops, weights, i, j)
            {
                std::f64::consts::FRAC_PI_4
            } else {
                b.atan2(a) / 4.0
            };
            if theta.abs() > stats.max_angle {
                stats.max_angle = theta.abs();
            }
            if theta == 0.0 || theta.abs() < rules.skip_angle {
                continue;
            }
            let (c, s) = (theta.cos(), theta.sin());
            rotate_rows(rows, i, j, c, s);
            for m in ops.iter_mut() {
                rotate_sym_pair(m, i, j, c, s);
            }
        }
    }
    stats
}

/// `Σ_k w_k Σ_i (Q^k_ii)^p`.
pub fn objective<M: Borrow<Array2<f64>>>(ops: &[M], weights: &[f64], power: Power) -> f64 {
    ops.iter()
        .zip(weights)
        .map(|(m, w)| {
            let p = |x: f64| match power {
                Power::Two => x * x,
                Power::Four => (x * x) * (x * x),
            };
            w * m.borrow().diag().iter().map(|&x| p(x)).sum::<f64>()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symmetric(n: usize, seed: f64) -> Array2<f64> {
        let a = Array2::from_shape_fn((n, n), |(i, j)| (seed + (3 * i + 7 * j) as f64).sin());
        &a + &a.t()
    }

    /// Sweeps at p = 2 never lower the functional, end stationary, and the
    /// rotated operators are the congruence of the input by the rotation.
    #[test]
    fn sweeps_climb_and_stay_consistent() {
        let start: Vec<_> = (0..3).map(|k| symmetric(5, k as f64)).collect();
        let mut ops = start.clone();
        let mut refs: Vec<&mut Array2<f64>> = ops.iter_mut().collect();
        let mut rows = Array2::<f64>::eye(5);
        let weights = [1.0, 0.5, 2.0];
        let rules = SweepRules {
            power: Power::Two,
            skip_angle: 0.0,
            flat: 0.0,
            screen_tau: 0.0,
            noise: 0.0,
        };
        let mut last = objective(&refs, &weights, Power::Two);
        let mut angle = 1.0;
        for _ in 0..200 {
            angle = sweep(&mut refs, &weights, &mut rows, &rules).max_angle;
            let now = objective(&refs, &weights, Power::Two);
            assert!(now >= last - 1e-10 * last.abs(), "{now} < {last}");
            last = now;
        }
        assert!(angle < 1e-8, "{angle}");
        for (m, m0) in ops.iter().zip(&start) {
            let again = rows.dot(m0).dot(&rows.t());
            assert!((&again - m).iter().all(|d| d.abs() < 1e-10));
        }
    }

    /// For one operator the sweeps diagonalize it, at p = 4 too.
    #[test]
    fn one_operator_is_diagonalized() {
        for power in [Power::Two, Power::Four] {
            let mut m = symmetric(4, 0.3);
            let mut refs = [&mut m];
            let mut rows = Array2::<f64>::eye(4);
            let rules = SweepRules {
                power,
                skip_angle: 0.0,
                flat: 0.0,
                screen_tau: 0.0,
                noise: 0.0,
            };
            for _ in 0..200 {
                sweep(&mut refs, &[1.0], &mut rows, &rules);
            }
            let off = m
                .indexed_iter()
                .filter(|((i, j), _)| i != j)
                .fold(0.0f64, |a, (_, v)| a.max(v.abs()));
            assert!(off < 1e-8, "{power:?}: {off}");
        }
    }

    /// A pair that rotation cannot change, here up to rounding, is left alone
    /// at either power; with its angle counted the sweeps never converge.
    #[test]
    fn rotation_invariant_pairs_do_not_stall_the_sweeps() {
        let e = 1.6653345369377348e-16;
        let q0 = ndarray::array![[0.5, -e], [-e, 0.49999999999999994]];
        let q1 = ndarray::array![[0.5, e], [e, 0.5]];
        for power in [Power::Two, Power::Four] {
            let (mut a, mut b) = (q0.clone(), q1.clone());
            let mut refs = [&mut a, &mut b];
            let mut rows = Array2::<f64>::eye(2);
            let rules = SweepRules {
                power,
                skip_angle: 0.0,
                flat: 0.0,
                screen_tau: 0.0,
                noise: 1e-12,
            };
            let stats = sweep(&mut refs, &[1.0, 1.0], &mut rows, &rules);
            assert_eq!(stats.max_angle, 0.0, "{power:?}");
            assert_eq!(rows, Array2::<f64>::eye(2), "{power:?}");
        }
    }

    /// Two nearly equal populations at p = 4 keep the digits of their angle:
    /// `a ≈ 3 (d² − 4x²)` and `b ≈ 12 x d` for `d = Q_ii − Q_jj`, `x = Q_ij`.
    #[test]
    fn nearly_equal_populations_keep_their_angle() {
        for e in [1e-4, 1e-7, 1e-10] {
            let (qii, qjj) = (1.0, 1.0 - e);
            let d = qii - qjj;
            let x = 0.3 * d;
            let (a, b) = pair_terms(qii, qjj, x, Power::Four);
            let angle = b.atan2(a) / 4.0;
            let limit = (12.0 * x * d).atan2(3.0 * (d * d - 4.0 * x * x)) / 4.0;
            assert!((angle - limit).abs() < e, "{e}: {angle} {limit}");
        }
    }

    /// Zero coefficients at p = 4 can be a minimum; the sweep leaves it.
    #[test]
    fn a_quartic_minimum_is_left() {
        let mut q = ndarray::array![[0.0, 1.0], [1.0, 0.0]];
        let mut refs = [&mut q];
        let mut rows = Array2::<f64>::eye(2);
        let rules = SweepRules {
            power: Power::Four,
            skip_angle: 1e-12,
            flat: 0.0,
            screen_tau: 0.0,
            noise: 1e-12,
        };
        sweep(&mut refs, &[1.0], &mut rows, &rules);
        assert!((objective(&refs, &[1.0], Power::Four) - 2.0).abs() < 1e-14);
        assert!(sweep(&mut refs, &[1.0], &mut rows, &rules).max_angle < 1e-14);
    }
}
