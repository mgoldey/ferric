//! The amplitude threshold ε as a smooth cutoff.
//!
//! A sharp mask keeps an element `(i, j, a, b)` or drops it, so the energy
//! jumps where an integral crosses ε as the atoms move. Here an element has a
//! weight `w` that falls smoothly from 1 at ε to 0 at `ε / ratio`
//! ([`Cutoff::weight`]), and the amplitude equations carry it as a level shift
//! on the diagonal,
//!
//! `(A + C) t = −J`,  `C = D (1/w² − 1)`,
//!
//! with `D` the denominators. `C = 0` where `w = 1`. As `w → 0` the shift grows
//! without bound and the amplitude goes to 0, so an element leaves the pattern
//! without a step. With `t = w y` this is `(w A w + (1 − w²) D) y = −w J`.
//! `C ≥ 0`, so the second-order energy stays an upper bound of the energy on
//! the whole amplitude space. Derivation:
//! `book/src/13-local-mp2/07-smooth-cutoff.md`.

use crate::ragged::Denominators;
use ferric_core::FerricError;
use ndarray::Array2;
use std::sync::Arc;

/// The default of [`Cutoff::ratio`] in every local method.
pub const SWITCH_RATIO_DEFAULT: f64 = 2.0;

/// An element whose weight is not above this is dropped. Its energy is below
/// `w² J²/D`, 24 orders below that of a kept element, so dropping it is no step
/// in f64.
pub const WEIGHT_FLOOR: f64 = 1e-12;

/// The switch ratio must be finite and at least 1 (1: the sharp mask). `what`
/// names the setting in the message.
pub fn check_switch_ratio(what: &str, ratio: f64) -> Result<(), String> {
    if ratio >= 1.0 && ratio.is_finite() {
        Ok(())
    } else {
        Err(format!(
            "{what} must be finite and >= 1 (1 is the sharp mask), got {ratio}"
        ))
    }
}

/// A threshold and the width of its switch. A bare `f64` converts to the sharp
/// mask at that threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cutoff {
    /// ε: an element with a gate `≥ eps` is whole. 0 keeps all.
    pub eps: f64,
    /// An element whose gates are all `≤ eps / ratio` ([`Self::floor`]) is
    /// dropped. 1 is the sharp mask.
    pub ratio: f64,
}

impl From<f64> for Cutoff {
    fn from(eps: f64) -> Self {
        Self { eps, ratio: 1.0 }
    }
}

/// `u³(10 − 15u + 6u²)` with `u` clamped to `[0, 1]`: 0, 1 and two zero
/// derivatives at the ends.
pub fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    // rounding must not carry it past 1
    (u * u * u * (10.0 + u * (6.0 * u - 15.0))).min(1.0)
}

/// The switch of one size `x ≥ 0`, for the locality maps: 0 up to `at`, 1 from
/// `ratio · at` on, and between the two the smoothstep of `ln(x / at) / ln(ratio)`.
/// A map puts `at` below its key, so that everything from the key on is whole.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Switch {
    /// Up to here nothing is left.
    pub at: f64,
    /// Above 1: everything is whole from `ratio · at` on.
    pub ratio: f64,
}

impl Switch {
    /// The factor of a piece of size `x`.
    pub fn weight(&self, x: f64) -> f64 {
        // The logarithms round, and what is whole has the factor 1 exactly. The key
        // `ratio · at` rounds too, so a size within 4 units in the last place of it
        // counts as at the key.
        let u = match x * (1.0 + 4.0 * f64::EPSILON) >= self.ratio * self.at {
            true => 1.0,
            false => (x / self.at).ln() / self.ratio.ln(),
        };
        smoothstep(u)
    }
}

impl Cutoff {
    /// Whether elements are weighted (never at ε = 0, which keeps all whole).
    pub fn is_smooth(&self) -> bool {
        self.eps > 0.0 && self.ratio > 1.0
    }

    /// `eps / ratio`: elements at or below it are dropped. Whatever finds, skips or
    /// fits elements, and whatever must stay small beside the truncation error
    /// (the auxiliary tail, the dRPA stop, the certificate's near set), is
    /// measured against this and not against `eps`. Equal to `eps` for a sharp
    /// mask.
    pub fn floor(&self) -> f64 {
        self.eps / self.ratio
    }

    /// Finite `eps ≥ 0` and a finite `ratio ≥ 1`. `who` names the method.
    pub fn validate(&self, who: &str) -> Result<(), FerricError> {
        crate::lmp2_amplitude::check_eps(&format!("{who}: eps"), self.eps)
            .and_then(|()| check_switch_ratio(&format!("{who}: switch_ratio"), self.ratio))
            .map_err(FerricError::General)
    }

    /// The weight of an element `x` whose virtual swap is `y`: 1 where either is
    /// `≥ eps` in size, 0 where both are `≤ eps / ratio`, and the smoothstep
    /// `u³(10 − 15u + 6u²)` between, with two continuous derivatives. So every
    /// element the sharp mask at `eps` keeps is whole.
    ///
    /// `u` is linear in the logarithm of the power mean `m = [(|x|ᵖ + |y|ᵖ)/2]^(1/p)`,
    /// a larger-of-two without a kink: `max/2^(1/p) ≤ m ≤ max`. It runs from
    /// `m = eps / ratio` to `m = eps / 2^(1/p)`. `p` is 8, and grows for a ratio
    /// below 2 so that the correction stays an eighth of the window.
    pub fn weight(&self, x: f64, y: f64) -> f64 {
        let (x, y) = (x.abs(), y.abs());
        let larger = x.max(y);
        if larger <= self.floor() {
            return 0.0;
        }
        let width = self.ratio.ln();
        let p = 8.0 * (std::f64::consts::LN_2 / width).max(1.0);
        let below_larger = (0.5 * (1.0 + (x.min(y) / larger).powf(p))).ln() / p;
        let u =
            ((larger / self.floor()).ln() + below_larger) / (width - std::f64::consts::LN_2 / p);
        smoothstep(u)
    }

    /// The weights of a square block under several gates, `1 − Π_k (1 − w_k)`:
    /// 0 where every gate drops the element, 1 where any keeps it whole, and as
    /// smooth as each of them.
    pub(crate) fn weights(&self, gates: &[&Array2<f64>]) -> Array2<f64> {
        let dim = gates.first().map_or((0, 0), |g| g.dim());
        Array2::from_shape_fn(dim, |(r, c)| {
            let of = |g: &&Array2<f64>| self.weight(g[(r, c)], g[(c, r)]);
            match gates {
                [g] => of(g),
                _ => gates
                    .iter()
                    .fold(0.0, |w, g| (w + of(g) * (1.0 - w)).min(1.0)),
            }
        })
    }
}

/// The level shift `D (1/w² − 1)` of the elements with `w < 1`, as
/// `(row-major index, value)` in ascending order. The weights are symmetric in
/// the two virtuals, so only the elements with row ≤ column are listed, each for
/// both. Empty for a sharp mask.
pub type LevelShift = Arc<[(u32, f64)]>;

/// The level shift `d (1/w² − 1)` of an amplitude of weight `w` and denominator
/// `d`.
pub fn shift_of(w: f64, d: f64) -> f64 {
    d * ((1.0 - w) * (1.0 + w) / (w * w))
}

/// The shift of the kept elements (`w > `[`WEIGHT_FLOOR`]) of one block.
pub(crate) fn level_shift(w: &Array2<f64>, d: &Denominators) -> LevelShift {
    let nb = w.ncols();
    let index = |r, c| u32::try_from(r * nb + c).expect("pair block larger than 2^32 elements");
    w.indexed_iter()
        .filter(|&((ref r, ref c), &w)| r <= c && w > WEIGHT_FLOOR && w < 1.0)
        .map(|((r, c), &w)| (index(r, c), shift_of(w, d.at(r, c))))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every element the sharp mask at ε keeps is whole, and none is left at
    /// `ε / ratio`, whichever of the two integrals is the large one.
    #[test]
    fn the_window_lies_below_eps() {
        for ratio in [1.0001, 1.05, 1.5, 2.0, 3.0, 20.0] {
            let cut = Cutoff { eps: 1e-4, ratio };
            for share in [0.0, 1e-30, 0.3, 0.999, 1.0] {
                for (x, y) in [(1.0, share), (-share, 1.0)] {
                    let at = |g: f64| cut.weight(g * x, g * y);
                    assert_eq!(at(1e-4), 1.0, "{ratio} {share}");
                    assert_eq!(at(1.0), 1.0);
                    assert_eq!(at(1e-4 / ratio), 0.0, "{ratio} {share}");
                    let inside = at(1e-4 * ratio.powf(-0.5));
                    assert!(inside > 0.0 && inside < 1.0, "{ratio} {share} {inside}");
                }
            }
            assert_eq!(cut.weight(0.0, 0.0), 0.0);
        }
    }

    /// A map keeps nothing up to its threshold and everything from `ratio` times
    /// that on.
    #[test]
    fn the_switch_of_a_map_lies_above_its_threshold() {
        for ratio in [2.0, 3.0] {
            let w = |x: f64| Switch { at: 1e-5, ratio }.weight(1e-5 * x);
            assert_eq!([w(0.0), w(0.5), w(1.0)], [0.0; 3]);
            assert_eq!([w(ratio * (1.0 + 1e-12)), w(1e3)], [1.0; 2]);
            assert!((w(ratio.sqrt()) - 0.5).abs() < 1e-12);
        }
    }

    /// The two ends are exact for every key, whichever way it was rounded.
    #[test]
    fn the_switch_of_a_map_is_whole_at_its_key() {
        for k in 1..2000 {
            let key = 1e-9 * f64::from(k).powf(2.5);
            for ratio in [2.0, 3.0, 7.3] {
                let below = Switch {
                    at: key / ratio,
                    ratio,
                };
                assert_eq!([below.weight(key), below.weight(below.at)], [1.0, 0.0]);
                let above = Switch { at: key, ratio };
                assert_eq!([above.weight(ratio * key), above.weight(key)], [1.0, 0.0]);
            }
        }
        let decimal = Switch {
            at: 1e-4,
            ratio: 3.0,
        };
        assert_eq!(decimal.weight(3e-4), 1.0);
        assert!(decimal.weight(2.9e-4) < 1.0);
    }

    /// The weight has no kink where the two integrals are equal in size, nor at
    /// the ends of the window: third differences fall with the step.
    #[test]
    fn the_weight_is_smooth_in_both_integrals() {
        let cut = Cutoff {
            eps: 1.0,
            ratio: SWITCH_RATIO_DEFAULT,
        };
        let largest = |h: f64| {
            let jump = |f: &dyn Fn(f64) -> f64| {
                let n = (1.0 / h) as usize;
                (0..n)
                    .map(|k| {
                        let e = [0, 1, 2, 3].map(|m| f(0.2 + h * (k + m) as f64));
                        (e[3] - 3.0 * e[2] + 3.0 * e[1] - e[0]).abs()
                    })
                    .fold(0.0, f64::max)
            };
            let y = 0.7;
            jump(&|x| cut.weight(x, y)).max(jump(&|x| cut.weight(x, 0.0)))
        };
        let (a, b) = (largest(1e-2), largest(1e-3));
        assert!(b < 2e-3 * a, "{a:e} {b:e}");
    }
}
