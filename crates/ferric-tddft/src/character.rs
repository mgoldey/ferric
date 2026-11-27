//! State character of the roots: the particle-hole amplitudes `X` and `Y`
//! and the dominant `i → a` pairs of each root.
//!
//! The weight of the pair `(i, a)` in root `n` is `X_ia² − Y_ia²`, with the
//! Casida normalization `|X|² − |Y|² = 1` (TDA: `Y = 0`, `|X| = 1`), so the
//! weights of a root sum to 1. On a restricted reference the amplitudes are
//! the spin-adapted ones (singlet or triplet); on an unrestricted reference
//! the space is the α pairs followed by the β pairs and each pair carries its
//! spin.

use ndarray::{Array2, Axis};

/// The spin of a particle-hole pair on an unrestricted reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairSpin {
    /// An α → α excitation.
    Alpha,
    /// A β → β excitation.
    Beta,
}

impl PairSpin {
    /// `"alpha"` or `"beta"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Beta => "beta",
        }
    }
}

/// One `i → a` pair of a root.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Excitation {
    /// `None` on a restricted reference.
    pub spin: Option<PairSpin>,
    /// Occupied MO index (0-based, in the reference's MO order).
    pub occ: usize,
    /// Virtual MO index (0-based, absolute: `nocc + a`).
    pub vir: usize,
    /// `X_ia² − Y_ia²`.
    pub weight: f64,
}

/// The amplitudes of the returned roots.
#[derive(Debug, Clone)]
pub struct RootAmplitudes {
    /// `(nocc, nvir)` of each spin block: one block on a restricted
    /// reference, `[α, β]` on an unrestricted one.
    pub spaces: Vec<(usize, usize)>,
    /// `X`, `(dim, n_roots)`, rows `ia = i·nvir + a` per spin block in turn.
    pub x: Array2<f64>,
    /// `Y`, same layout; `None` for TDA.
    pub y: Option<Array2<f64>>,
}

impl RootAmplitudes {
    /// From the solver's `X+Y` columns and, for Casida, `X−Y`.
    pub(crate) fn from_solver(
        spaces: Vec<(usize, usize)>,
        xpy: &Array2<f64>,
        xmy: Option<&Array2<f64>>,
    ) -> Self {
        match xmy {
            None => Self {
                spaces,
                x: xpy.clone(),
                y: None,
            },
            Some(m) => Self {
                spaces,
                x: 0.5 * (xpy + m),
                y: Some(0.5 * (xpy - m)),
            },
        }
    }

    /// `X_ia² − Y_ia²` of root `n`, in the row layout of [`Self::x`].
    pub fn weights(&self, n: usize) -> Vec<f64> {
        let x = self.x.index_axis(Axis(1), n);
        match &self.y {
            None => x.iter().map(|v| v * v).collect(),
            Some(y) => x
                .iter()
                .zip(y.index_axis(Axis(1), n))
                .map(|(a, b)| a * a - b * b)
                .collect(),
        }
    }

    /// The pairs of root `n` with weight above `min_weight`, largest first,
    /// at most `max_pairs` of them.
    pub fn dominant_pairs(&self, n: usize, max_pairs: usize, min_weight: f64) -> Vec<Excitation> {
        let w = self.weights(n);
        let unrestricted = self.spaces.len() > 1;
        let mut out = Vec::new();
        let mut off = 0;
        for (s, &(nocc, nvir)) in self.spaces.iter().enumerate() {
            for ia in 0..nocc * nvir {
                let weight = w[off + ia];
                if weight > min_weight {
                    out.push(Excitation {
                        spin: unrestricted.then_some(if s == 0 {
                            PairSpin::Alpha
                        } else {
                            PairSpin::Beta
                        }),
                        occ: ia / nvir,
                        vir: nocc + ia % nvir,
                        weight,
                    });
                }
            }
            off += nocc * nvir;
        }
        out.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        out.truncate(max_pairs);
        out
    }
}

/// Divide column `n` of `apb_xpy = (A+B)(X+Y)` by `Ω_n`: `X − Y`.
pub(crate) fn x_minus_y(apb_xpy: &Array2<f64>, omega: &[f64]) -> Array2<f64> {
    let mut m = apb_xpy.clone();
    for (mut col, &w) in m.columns_mut().into_iter().zip(omega) {
        col /= w;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn weights_sum_to_one_and_pairs_are_labelled() {
        // TDA: one unit column over a (2 occ, 2 vir) space.
        let x = array![[0.8], [0.0], [0.0], [0.6]];
        let r = RootAmplitudes::from_solver(vec![(2, 2)], &x, None);
        let p = r.dominant_pairs(0, 3, 0.1);
        assert_eq!(p.len(), 2);
        assert_eq!((p[0].occ, p[0].vir, p[0].spin), (0, 2, None));
        assert!((p[0].weight - 0.64).abs() < 1e-15);
        assert_eq!((p[1].occ, p[1].vir), (1, 3));
        assert!((r.weights(0).iter().sum::<f64>() - 1.0).abs() < 1e-15);
        // Unrestricted (1 occ, 2 vir) alpha then (1, 1) beta; Casida X, Y.
        let xpy = array![[0.9], [0.1], [0.5]];
        let xmy = array![[1.1], [0.1], [0.3]];
        let r = RootAmplitudes::from_solver(vec![(1, 2), (1, 1)], &xpy, Some(&xmy));
        let p = r.dominant_pairs(0, 3, 0.1);
        assert_eq!(p[0].spin, Some(PairSpin::Alpha));
        assert_eq!((p[0].occ, p[0].vir), (0, 1));
        assert!((p[0].weight - 0.99).abs() < 1e-12, "{}", p[0].weight);
        assert_eq!(p[1].spin, Some(PairSpin::Beta));
        assert_eq!((p[1].occ, p[1].vir), (0, 1));
    }
}
