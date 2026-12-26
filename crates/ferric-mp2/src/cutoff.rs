//! The amplitude threshold ε as a smooth cutoff.
//!
//! A sharp mask keeps an element `(i, j, a, b)` or drops it, so the energy
//! jumps where an integral crosses ε as the atoms move. Here an element has a
//! weight `w` that falls smoothly from 1 at `ratio · ε` to 0 at ε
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
pub(crate) const WEIGHT_FLOOR: f64 = 1e-12;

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
    /// ε: an element whose gates are all `≤ eps` is dropped. 0 keeps all.
    pub eps: f64,
    /// Elements are whole from `ratio · eps` on. 1 is the sharp mask.
    pub ratio: f64,
}

impl From<f64> for Cutoff {
    fn from(eps: f64) -> Self {
        Self { eps, ratio: 1.0 }
    }
}

/// `u³(10 − 15u + 6u²)` with `u` clamped to `[0, 1]`: 0, 1 and two zero
/// derivatives at the ends.
pub(crate) fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    // rounding must not carry it past 1
    (u * u * u * (10.0 + u * (6.0 * u - 15.0))).min(1.0)
}

impl Cutoff {
    /// Whether elements are weighted (never at ε = 0, which keeps all whole).
    pub fn is_smooth(&self) -> bool {
        self.eps > 0.0 && self.ratio > 1.0
    }

    /// Finite `eps ≥ 0` and a finite `ratio ≥ 1`. `who` names the method.
    pub fn validate(&self, who: &str) -> Result<(), FerricError> {
        crate::lmp2_amplitude::check_eps(&format!("{who}: eps"), self.eps)
            .and_then(|()| check_switch_ratio(&format!("{who}: switch_ratio"), self.ratio))
            .map_err(FerricError::General)
    }

    /// `s(ln(g/eps) / ln(ratio))` for a smooth cutoff, `g` the root mean square
    /// of an element `x` and its virtual swap `y`, `s` the smoothstep
    /// `u³(10 − 15u + 6u²)` on `[0, 1]`: 0 where `g ≤ eps`, 1 where
    /// `g ≥ ratio · eps`, two continuous derivatives.
    pub fn weight(&self, x: f64, y: f64) -> f64 {
        let g = (0.5 * (x * x + y * y)).sqrt();
        smoothstep((g / self.eps).ln() / self.ratio.ln())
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

/// The shift of the kept elements (`w > `[`WEIGHT_FLOOR`]) of one block.
pub(crate) fn level_shift(w: &Array2<f64>, d: &Denominators) -> LevelShift {
    let nb = w.ncols();
    let index = |r, c| u32::try_from(r * nb + c).expect("pair block larger than 2^32 elements");
    w.indexed_iter()
        .filter(|((r, c), &w)| r <= c && w > WEIGHT_FLOOR && w < 1.0)
        .map(|((r, c), &w)| (index(r, c), d.at(r, c) * ((1.0 - w) * (1.0 + w) / (w * w))))
        .collect()
}
