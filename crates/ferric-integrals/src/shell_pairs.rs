//! Shell-pair lists: the one enumeration, keep rule and packed index.
//!
//! A [`ShellPairSet`] is the kept subset of a basis's shell pairs, built once
//! from a bound table (a [`crate::schwarz::ShellBounds`] table, or any square
//! table of pair factors) under a [`PairCut`], or from a caller predicate. It
//! replaces the per-module `for s1 { for s2 in 0..=s1 }` list builders of the
//! RI-J and DF-K pair screens, split-RI-J, the direct-JK bra lists, the
//! derivative quartet walk, the LinK significant pairs, PCM, the Python bra
//! pairs and the grid long-range pairs.
//!
//! # Orders
//!
//! * [`PairOrder::RowMajor`]: `s1` ascending, then `s2` ascending — the order
//!   every list above was built in, so a port keeps its summation order.
//! * [`PairOrder::BoundDescending`]: the same pairs stably sorted by their
//!   table value, largest first; ties keep row-major order. A pure function
//!   of the table, never of the thread count.
//!
//! # Packed index
//!
//! [`packed_index`] / [`packed_len`] are the one lower-triangle index
//! `p (p + 1) / 2 + q`, `p ≥ q`, shared by shell-pair tables and AO-pair
//! stores.

use ndarray::ArrayView2;

/// Which shell pairs a set enumerates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangle {
    /// `s2 ≤ s1`: each unordered pair once.
    Lower,
    /// Every ordered pair `(s1, s2)` (the LinK and pair-major DF-K lists).
    Full,
}

/// The order of the kept pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairOrder {
    /// `s1` ascending, then `s2` ascending.
    RowMajor,
    /// Table value descending, ties in row-major order (a stable sort).
    BoundDescending,
}

/// What a pair whose scaled bound equals the threshold does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ties {
    /// Strict `>`: a pair exactly at the threshold is dropped.
    Drop,
    /// `>=`: a pair exactly at the threshold is kept.
    Keep,
}

/// The keep rule of a [`ShellPairSet`]: keep `(s1, s2)` iff
/// `((q[s1, s2] · f₀) · f₁) · … > thresh` (`>=` under [`Ties::Keep`]), with
/// the factors multiplied left to right so a port reproduces its caller's
/// product bit for bit. With [`Self::keep_all_at_nonpositive`], a threshold
/// `≤ 0` keeps every pair without reading the table.
#[derive(Clone, Copy, Debug)]
pub struct PairCut<'a> {
    factors: &'a [f64],
    thresh: f64,
    ties: Ties,
    all_at_nonpositive: bool,
}

impl<'a> PairCut<'a> {
    /// Keep a pair iff `q · factors… > thresh` (strict; a threshold `≤ 0`
    /// still reads the table, so at `0` a zero bound is dropped).
    pub fn above(thresh: f64, factors: &'a [f64]) -> Self {
        Self {
            factors,
            thresh,
            ties: Ties::Drop,
            all_at_nonpositive: false,
        }
    }

    /// The same cut with the tie rule `ties`.
    pub fn with_ties(self, ties: Ties) -> Self {
        Self { ties, ..self }
    }

    /// The same cut, keeping every pair when the threshold is `≤ 0`.
    pub fn keep_all_at_nonpositive(self) -> Self {
        Self {
            all_at_nonpositive: true,
            ..self
        }
    }

    /// The threshold.
    pub fn thresh(&self) -> f64 {
        self.thresh
    }

    /// Whether a pair with table value `q` is kept.
    #[inline]
    pub fn keeps(&self, q: f64) -> bool {
        if self.all_at_nonpositive && self.thresh <= 0.0 {
            return true;
        }
        let x = self.factors.iter().fold(q, |a, &f| a * f);
        match self.ties {
            Ties::Drop => x > self.thresh,
            Ties::Keep => x >= self.thresh,
        }
    }
}

/// A kept subset of a basis's shell pairs, in one [`PairOrder`].
///
/// Held as parallel `u32` columns (8 bytes per pair, plus 8 per pair for the
/// table values when built from a table). A row-major set also indexes its
/// rows, so [`Self::partners`] is a slice.
#[derive(Clone, Debug)]
pub struct ShellPairSet {
    nsh: usize,
    tri: Triangle,
    order: PairOrder,
    s1: Vec<u32>,
    s2: Vec<u32>,
    /// The table value of each kept pair (unscaled); empty unless
    /// `has_bound`.
    bound: Vec<f64>,
    /// Whether the set was built from a table.
    has_bound: bool,
    /// Row-major sets: pairs of row `s` are `row_start[s]..row_start[s + 1]`.
    /// Empty for bound-descending sets.
    row_start: Vec<usize>,
}

impl ShellPairSet {
    /// The pairs of `tri` over the `nsh × nsh` table `q` that `cut` keeps,
    /// in `order`. A [`Triangle::Full`] set reads `q[s1, s2]` for each
    /// ordered pair, so it is symmetric exactly when the table is.
    ///
    /// # Panics
    /// If `q` is not square.
    pub fn build(
        q: ArrayView2<'_, f64>,
        cut: &PairCut<'_>,
        tri: Triangle,
        order: PairOrder,
    ) -> Self {
        assert_eq!(
            q.nrows(),
            q.ncols(),
            "ShellPairSet: the table must be square"
        );
        let mut bound = Vec::new();
        let set = Self::enumerate(q.nrows(), tri, |s1, s2| {
            let v = q[(s1, s2)];
            let keep = cut.keeps(v);
            if keep {
                bound.push(v);
            }
            keep
        });
        Self {
            bound,
            has_bound: true,
            ..set
        }
        .into_order(order)
    }

    /// Every pair of `tri` over `nsh` shells, row-major, without bounds.
    pub fn all(nsh: usize, tri: Triangle) -> Self {
        Self::enumerate(nsh, tri, |_, _| true)
    }

    /// The pairs of `tri` over `nsh` shells for which `keep(s1, s2)` holds,
    /// row-major, without bounds; `keep` is called once per pair, in
    /// row-major order.
    pub fn from_fn(nsh: usize, tri: Triangle, keep: impl FnMut(usize, usize) -> bool) -> Self {
        Self::enumerate(nsh, tri, keep)
    }

    fn enumerate(nsh: usize, tri: Triangle, mut keep: impl FnMut(usize, usize) -> bool) -> Self {
        let mut s1v = Vec::new();
        let mut s2v = Vec::new();
        let mut row_start = Vec::with_capacity(nsh + 1);
        row_start.push(0);
        for s1 in 0..nsh {
            let end = match tri {
                Triangle::Lower => s1 + 1,
                Triangle::Full => nsh,
            };
            for s2 in 0..end {
                if keep(s1, s2) {
                    s1v.push(s1 as u32);
                    s2v.push(s2 as u32);
                }
            }
            row_start.push(s1v.len());
        }
        Self {
            nsh,
            tri,
            order: PairOrder::RowMajor,
            s1: s1v,
            s2: s2v,
            bound: Vec::new(),
            has_bound: false,
            row_start,
        }
    }

    /// The same pairs in `order`. Bound-descending needs a set built from a
    /// table ([`Self::build`]).
    ///
    /// # Panics
    /// If `order` is [`PairOrder::BoundDescending`] and the set has no bounds.
    pub fn into_order(self, order: PairOrder) -> Self {
        if order == self.order {
            return self;
        }
        match order {
            PairOrder::BoundDescending => {
                assert!(
                    self.has_bound,
                    "ShellPairSet: a bound-descending order needs a set built from a table"
                );
                let mut idx: Vec<usize> = (0..self.s1.len()).collect();
                // Stable: equal bounds keep their row-major order.
                idx.sort_by(|&a, &b| self.bound[b].total_cmp(&self.bound[a]));
                Self {
                    nsh: self.nsh,
                    tri: self.tri,
                    order,
                    s1: idx.iter().map(|&k| self.s1[k]).collect(),
                    s2: idx.iter().map(|&k| self.s2[k]).collect(),
                    bound: idx.iter().map(|&k| self.bound[k]).collect(),
                    has_bound: true,
                    row_start: Vec::new(),
                }
            }
            PairOrder::RowMajor => {
                let mut idx: Vec<usize> = (0..self.s1.len()).collect();
                idx.sort_by_key(|&k| (self.s1[k], self.s2[k]));
                let mut row_start = vec![0usize; self.nsh + 1];
                for &s in &self.s1 {
                    row_start[s as usize + 1] += 1;
                }
                for s in 0..self.nsh {
                    row_start[s + 1] += row_start[s];
                }
                Self {
                    nsh: self.nsh,
                    tri: self.tri,
                    order,
                    s1: idx.iter().map(|&k| self.s1[k]).collect(),
                    s2: idx.iter().map(|&k| self.s2[k]).collect(),
                    bound: idx
                        .iter()
                        .filter_map(|&k| self.bound.get(k).copied())
                        .collect(),
                    has_bound: self.has_bound,
                    row_start,
                }
            }
        }
    }

    /// Number of kept pairs.
    pub fn len(&self) -> usize {
        self.s1.len()
    }

    /// Whether no pair is kept.
    pub fn is_empty(&self) -> bool {
        self.s1.is_empty()
    }

    /// Number of shells the set is over.
    pub fn nshells(&self) -> usize {
        self.nsh
    }

    /// The triangle enumerated.
    pub fn triangle(&self) -> Triangle {
        self.tri
    }

    /// The order of the pairs.
    pub fn order(&self) -> PairOrder {
        self.order
    }

    /// Pair `k`.
    #[inline]
    pub fn get(&self, k: usize) -> (usize, usize) {
        (self.s1[k] as usize, self.s2[k] as usize)
    }

    /// The pairs, in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        self.s1
            .iter()
            .zip(&self.s2)
            .map(|(&a, &b)| (a as usize, b as usize))
    }

    /// The pairs, in order, as a vector.
    pub fn to_vec(&self) -> Vec<(usize, usize)> {
        self.iter().collect()
    }

    /// The first shells of the pairs, in order.
    pub fn first(&self) -> &[u32] {
        &self.s1
    }

    /// The second shells of the pairs, in order.
    pub fn second(&self) -> &[u32] {
        &self.s2
    }

    /// The table value of each pair (unscaled), when built by [`Self::build`].
    pub fn bounds(&self) -> Option<&[f64]> {
        self.has_bound.then_some(self.bound.as_slice())
    }

    /// The partners `s2` of row `s1`, ascending (a row-major set).
    ///
    /// # Panics
    /// If the set is not row-major.
    pub fn partners(&self, s1: usize) -> &[u32] {
        &self.s2[self.row(s1)]
    }

    /// The positions of row `s1`'s pairs (a row-major set).
    ///
    /// # Panics
    /// If the set is not row-major.
    pub fn row(&self, s1: usize) -> std::ops::Range<usize> {
        assert_eq!(
            self.order,
            PairOrder::RowMajor,
            "ShellPairSet: rows exist only in row-major order"
        );
        self.row_start[s1]..self.row_start[s1 + 1]
    }

    /// Of a bound-descending set: how many leading pairs have a table value
    /// `> cut` (they are exactly the pairs above `cut`).
    ///
    /// # Panics
    /// If the set is not bound-descending.
    pub fn count_above(&self, cut: f64) -> usize {
        assert_eq!(
            self.order,
            PairOrder::BoundDescending,
            "ShellPairSet: count_above needs a bound-descending set"
        );
        self.bound.partition_point(|&b| b > cut)
    }

    /// Bytes held by the set's vectors.
    pub fn heap_bytes(&self) -> usize {
        self.s1.capacity() * 4
            + self.s2.capacity() * 4
            + self.bound.capacity() * 8
            + self.row_start.capacity() * std::mem::size_of::<usize>()
    }
}

/// The packed lower-triangle index of `(p, q)`, `p ≥ q`: `p (p + 1) / 2 + q`.
#[inline(always)]
pub fn packed_index(p: usize, q: usize) -> usize {
    debug_assert!(
        p >= q,
        "packed_index: ({p}, {q}) is not in the lower triangle"
    );
    p * (p + 1) / 2 + q
}

/// The length of a packed lower triangle over `n` indices: `n (n + 1) / 2`.
#[inline(always)]
pub fn packed_len(n: usize) -> usize {
    n * (n + 1) / 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn table(n: usize) -> Array2<f64> {
        // Symmetric, with ties and a zero.
        Array2::from_shape_fn((n, n), |(i, j)| {
            let (a, b) = (i.max(j), i.min(j));
            if a == 3 && b == 0 {
                0.0
            } else {
                1.0 / (1.0 + (a - b) as f64) * if a % 2 == 0 { 2.0 } else { 1.0 }
            }
        })
    }

    #[test]
    fn all_lower_is_the_canonical_triangle() {
        let s = ShellPairSet::all(5, Triangle::Lower);
        let want: Vec<_> = (0..5).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
        assert_eq!(s.to_vec(), want);
        assert_eq!(s.len(), packed_len(5));
        for (k, (a, b)) in s.iter().enumerate() {
            assert_eq!(packed_index(a, b), k);
        }
        assert!(s.bounds().is_none());
    }

    #[test]
    fn the_cut_matches_the_rule_and_the_ties() {
        let q = table(6);
        let f = [0.5];
        let strict = ShellPairSet::build(
            q.view(),
            &PairCut::above(0.25, &f),
            Triangle::Lower,
            PairOrder::RowMajor,
        );
        let ties = ShellPairSet::build(
            q.view(),
            &PairCut::above(0.25, &f).with_ties(Ties::Keep),
            Triangle::Lower,
            PairOrder::RowMajor,
        );
        for (a, b) in ShellPairSet::all(6, Triangle::Lower).iter() {
            let x = q[(a, b)] * 0.5;
            assert_eq!(strict.to_vec().contains(&(a, b)), x > 0.25);
            assert_eq!(ties.to_vec().contains(&(a, b)), x >= 0.25);
        }
        assert!(
            ties.len() > strict.len(),
            "the table has pairs exactly at the cut"
        );
        // Threshold 0: strict drops the zero bound, keep-all keeps it.
        let zero = ShellPairSet::build(
            q.view(),
            &PairCut::above(0.0, &[]),
            Triangle::Lower,
            PairOrder::RowMajor,
        );
        assert!(!zero.to_vec().contains(&(3, 0)));
        let all = ShellPairSet::build(
            q.view(),
            &PairCut::above(0.0, &[]).keep_all_at_nonpositive(),
            Triangle::Lower,
            PairOrder::RowMajor,
        );
        assert_eq!(all.len(), packed_len(6));
    }

    #[test]
    fn full_rows_are_ascending_partner_lists() {
        let q = table(5);
        let s = ShellPairSet::build(
            q.view(),
            &PairCut::above(0.3, &[]),
            Triangle::Full,
            PairOrder::RowMajor,
        );
        for a in 0..5 {
            let want: Vec<u32> = (0..5)
                .filter(|&b| q[(a, b)] > 0.3)
                .map(|b| b as u32)
                .collect();
            assert_eq!(s.partners(a), &want[..]);
        }
    }

    #[test]
    fn bound_descending_is_a_stable_sort_and_round_trips() {
        let q = table(7);
        let rm = ShellPairSet::build(
            q.view(),
            &PairCut::above(0.1, &[]),
            Triangle::Lower,
            PairOrder::RowMajor,
        );
        let bd = rm.clone().into_order(PairOrder::BoundDescending);
        let b = bd.bounds().unwrap();
        assert!(b.windows(2).all(|w| w[0] >= w[1]));
        // Ties in row-major order.
        for k in 1..bd.len() {
            if b[k] == b[k - 1] {
                assert!(bd.get(k - 1) < bd.get(k));
            }
        }
        let n = bd.count_above(0.4);
        assert_eq!(n, b.iter().filter(|&&x| x > 0.4).count());
        let back = bd.into_order(PairOrder::RowMajor);
        assert_eq!(back.to_vec(), rm.to_vec());
        assert_eq!(back.bounds(), rm.bounds());
        for s in 0..7 {
            assert_eq!(back.partners(s), rm.partners(s));
        }
    }
}
