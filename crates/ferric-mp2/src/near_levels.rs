//! Hard virtuals of one atom that lie close in energy share their cutoff.
//!
//! The hard virtuals of an atom are the eigenvectors of its Fock block. Where
//! two eigenvalues are equal, any rotation of the two orbitals is as good, and
//! near such a point the eigenvectors turn by up to 90 degrees while the atoms
//! move by almost nothing. The integrals of each single orbital turn with them,
//! and so would the choice of the elements a cutoff keeps. Here the cutoff
//! reads the mean square over the orbitals close in energy instead,
//!
//! `ḡ_ab² = Σ_{a'b'} K_aa' K_bb' g_a'b'²`,  `K_aa' = k_aa' / Σ_c k_ac`,
//! `k_aa' = 1 − s(|ε_a − ε_a'| / δ)`,
//!
//! with `s` the smoothstep of [`crate::cutoff`]. Inside a set of equal energies
//! `K` is constant, so `ḡ` is a norm over the set and does not see a rotation of
//! it; at `|ε_a − ε_a'| ≥ δ` the two orbitals are on their own; and in between
//! `K` is as smooth as the energies. Valence virtuals and hard virtuals of
//! different atoms never mix. Derivation:
//! `book/src/13-local-mp2/07-smooth-cutoff.md`.

use crate::cutoff::smoothstep;
use ndarray::Array2;

/// Energy distance δ (Hartree) from which two hard virtuals of one atom have
/// separate cutoffs.
pub const NEAR_LEVEL_WINDOW_HA: f64 = 0.1;

/// The averaging matrix `K` over the virtual orbitals. The default averages
/// nothing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NearLevels {
    /// For each virtual with partners, itself and them with their weights,
    /// ascending; empty for an orbital on its own. No rows: nobody has any.
    rows: Vec<Vec<(usize, f64)>>,
}

impl NearLevels {
    /// The matrix for the hard virtuals of the atoms `hard_atom`, which are the
    /// last `hard_atom.len()` orbitals of the energies `e`.
    pub fn new(hard_atom: &[usize], e: &[f64]) -> Self {
        let first = e.len().saturating_sub(hard_atom.len());
        let mut rows = vec![Vec::new(); e.len()];
        let mut any = false;
        for (p, &atom) in hard_atom.iter().enumerate() {
            let a = first + p;
            let mut row: Vec<(usize, f64)> = hard_atom
                .iter()
                .enumerate()
                .filter(|&(_, &other)| other == atom)
                .map(|(q, _)| first + q)
                .map(|b| {
                    (
                        b,
                        1.0 - smoothstep((e[a] - e[b]).abs() / NEAR_LEVEL_WINDOW_HA),
                    )
                })
                .filter(|&(_, k)| k > 0.0)
                .collect();
            if row.len() > 1 {
                let sum: f64 = row.iter().map(|x| x.1).sum();
                row.iter_mut().for_each(|x| x.1 /= sum);
                rows[a] = row;
                any = true;
            }
        }
        match any {
            true => Self { rows },
            false => Self::default(),
        }
    }

    /// Whether no orbital has a partner.
    pub fn is_trivial(&self) -> bool {
        self.rows.is_empty()
    }

    /// `K v`.
    fn mean(&self, v: &[f64]) -> Vec<f64> {
        let of = |(a, row): (usize, &Vec<(usize, f64)>)| match row.is_empty() {
            true => v[a],
            false => row.iter().map(|&(b, k)| k * v[b]).sum(),
        };
        self.rows.iter().enumerate().map(of).collect()
    }

    /// `√(K q²)` of each occupied's row of `q` (`no × nv`, row-major): with
    /// `|g_ab| ≤ q_a p_b`, `ḡ_ab` is at most the product of the two averages.
    pub(crate) fn bound(&self, q: &[f64], nv: usize) -> Vec<f64> {
        if self.is_trivial() {
            return q.to_vec();
        }
        q.chunks(nv)
            .flat_map(|row| {
                let square: Vec<f64> = row.iter().map(|x| x * x).collect();
                self.mean(&square).into_iter().map(f64::sqrt)
            })
            .collect()
    }

    /// The candidates `cand` (ascending) and their partners, whose integrals
    /// `ḡ` of the candidates reads.
    pub(crate) fn close(&self, cand: Vec<usize>) -> Vec<usize> {
        if self.is_trivial() {
            return cand;
        }
        let mut of: Vec<usize> = cand
            .iter()
            .flat_map(|&a| self.rows[a].iter().map(|x| x.0))
            .collect();
        of.extend(cand);
        of.sort_unstable();
        of.dedup();
        of
    }

    /// `ḡ` of the square block `g` over the virtuals `cand`. A partner that is
    /// not in `cand` counts as zero.
    pub fn average(&self, g: &Array2<f64>, cand: &[usize]) -> Array2<f64> {
        self.average_block(g, (cand, cand))
    }

    /// [`NearLevels::average`] of a block over the virtuals `rows` × `cols` (each
    /// ascending). It is that part of the average of the whole square when both
    /// lists hold whole [`NearLevels::groups`].
    pub(crate) fn average_block(
        &self,
        g: &Array2<f64>,
        (rows, cols): (&[usize], &[usize]),
    ) -> Array2<f64> {
        if self.is_trivial() {
            return g.clone();
        }
        // K x, transposed: applied twice it is K x Kᵀ. At most two blocks are
        // held beside `g`.
        let half = |x: Array2<f64>, of: &[usize]| {
            let mut out = Array2::<f64>::zeros((x.ncols(), x.nrows()));
            for (r, row) in self.partners_in(of).iter().enumerate() {
                let mut col = out.column_mut(r);
                for &(b, k) in row {
                    col.scaled_add(k, &x.row(b));
                }
            }
            out
        };
        let square = half(g.mapv(|x| x * x), rows);
        let mut mean = half(square, cols);
        mean.mapv_inplace(f64::sqrt);
        mean
    }

    /// For each virtual of `of` (ascending) the positions in `of` of its partners
    /// and their weights.
    fn partners_in(&self, of: &[usize]) -> Vec<Vec<(usize, f64)>> {
        let at = |b: usize| of.binary_search(&b).ok();
        of.iter()
            .enumerate()
            .map(|(r, &a)| match self.rows[a].is_empty() {
                true => vec![(r, 1.0)],
                false => self.rows[a]
                    .iter()
                    .filter_map(|&(b, k)| Some((at(b)?, k)))
                    .collect(),
            })
            .collect()
    }

    /// The `nv` virtuals cut into the smallest sets that no average crosses, each
    /// ascending, by their first member.
    pub(crate) fn groups(&self, nv: usize) -> Vec<Vec<usize>> {
        let mut seen = vec![false; nv];
        let mut groups = Vec::new();
        for first in 0..nv {
            if std::mem::replace(&mut seen[first], true) {
                continue;
            }
            let mut group = vec![first];
            let mut next = 0;
            while next < group.len() {
                let partners = self.rows.get(group[next]).into_iter().flatten();
                for &(b, _) in partners {
                    if !std::mem::replace(&mut seen[b], true) {
                        group.push(b);
                    }
                }
                next += 1;
            }
            group.sort_unstable();
            groups.push(group);
        }
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two valence orbitals, a degenerate pair, a single, and a pair on the
    /// other atom with one energy equal to the first pair's.
    const ATOMS: [usize; 5] = [0, 0, 0, 1, 1];
    const E: [f64; 7] = [0.5, 0.6, 1.0, 1.0, 1.5, 1.0, 1.04];

    fn block() -> Array2<f64> {
        Array2::from_shape_fn((7, 7), |(a, b)| ((3 * a + 5 * b) as f64 * 0.7).sin())
    }

    #[test]
    fn a_rotation_inside_a_degenerate_set_is_not_seen() {
        let near = NearLevels::new(&ATOMS, &E);
        let all: Vec<usize> = (0..7).collect();
        let g = block();
        let (s, c) = 0.4f64.sin_cos();
        let mut u = Array2::<f64>::eye(7);
        for (at, x) in [((2, 2), c), ((2, 3), s), ((3, 2), -s), ((3, 3), c)] {
            u[at] = x;
        }
        let turned = u.t().dot(&g).dot(&u);
        let (a, b) = (near.average(&g, &all), near.average(&turned, &all));
        let worst = |x: &Array2<f64>, y: &Array2<f64>| {
            (x - y).mapv(f64::abs).into_iter().fold(0.0, f64::max)
        };
        assert!(worst(&a, &b) < 1e-14, "{:.1e}", worst(&a, &b));
        // the plain values do move
        assert!(worst(&g.mapv(f64::abs), &turned.mapv(f64::abs)) > 0.1);
    }

    #[test]
    fn partners_are_the_hard_orbitals_of_one_atom_within_the_window() {
        let near = NearLevels::new(&ATOMS, &E);
        let ids = |a: usize| near.rows[a].iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(ids(2), [2, 3]);
        assert_eq!(ids(5), [5, 6]);
        for alone in [0, 1, 4] {
            assert!(near.rows[alone].is_empty(), "{alone}");
        }
        assert_eq!(near.rows[2][1].1, 0.5);
        assert!(near.rows[5][1].1 < 0.5);
        assert_eq!(near.close(vec![0, 3, 4]), [0, 2, 3, 4]);
        assert!(NearLevels::new(&[0, 1], &[1.0, 1.0]).is_trivial());
    }

    /// A block over whole groups has the elements of the average of the square, and
    /// one that cuts a group does not.
    #[test]
    fn blocks_of_whole_groups_average_like_the_square() {
        let near = NearLevels::new(&ATOMS, &E);
        assert_eq!(
            near.groups(7),
            [vec![0], vec![1], vec![2, 3], vec![4], vec![5, 6]]
        );
        assert_eq!(NearLevels::default().groups(2), [vec![0], vec![1]]);
        let (g, all) = (block(), (0..7).collect::<Vec<_>>());
        let whole = near.average(&g, &all);
        let part = |x: &Array2<f64>, rows: &[usize], cols: &[usize]| {
            x.select(ndarray::Axis(0), rows)
                .select(ndarray::Axis(1), cols)
        };
        let off = |rows: &[usize], cols: &[usize]| {
            let of = near.average_block(&part(&g, rows, cols), (rows, cols));
            (of - part(&whole, rows, cols))
                .iter()
                .fold(0.0f64, |m, d| m.max(d.abs()))
        };
        assert!(off(&[1, 2, 3], &[0, 4, 5, 6]) < 1e-15);
        assert!(off(&[1, 2], &[0, 4]) > 1e-3);
    }

    /// A partner comes in without a step, and the bound holds.
    #[test]
    fn the_average_is_continuous_in_the_energies_and_bounded() {
        let all: Vec<usize> = (0..7).collect();
        let g = block();
        let at = |gap: f64| {
            let mut e = E;
            e[4] = 1.0 + gap;
            NearLevels::new(&ATOMS, &e).average(&g, &all)[(4, 2)]
        };
        let w = NEAR_LEVEL_WINDOW_HA;
        assert_eq!(at(1.01 * w), at(2.0 * w));
        // 1 - s(0.999) = 1e-8
        assert!((at(0.999 * w) - at(1.01 * w)).abs() < 1e-7);
        assert!((at(0.5 * w) - at(1.01 * w)).abs() > 1e-3);
        let near = NearLevels::new(&ATOMS, &E);
        let q: Vec<f64> = (0..7).map(|a| 0.3 + 0.1 * a as f64).collect();
        let outer = Array2::from_shape_fn((7, 7), |(a, b)| q[a] * q[b]);
        let (mean, bound) = (near.average(&outer, &all), near.bound(&q, 7));
        for ((a, b), m) in mean.indexed_iter() {
            assert!((m - bound[a] * bound[b]).abs() < 1e-14);
        }
    }
}
