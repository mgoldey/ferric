//! [`IndexRuns`]: a sorted index set stored as maximal runs, with the inverse
//! (global → local position) map by binary search.

use ndarray::{s, Array2, ArrayView2};
use std::ops::Range;

/// A set of indices from `0..n`, stored as ascending, disjoint, maximal
/// (merged) runs. Local position `k` is the k-th member in ascending order;
/// [`Self::local_of`] is the inverse map. On spatially sorted axes a domain is
/// a few runs, so this replaces an n-length `usize::MAX` scatter table.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndexRuns {
    runs: Vec<Range<u32>>,
    /// `start_local[r]` = number of members before run `r`; one extra entry = len.
    start_local: Vec<u32>,
    n: usize,
}

impl IndexRuns {
    /// The empty set over `0..n`.
    pub fn empty(n: usize) -> Self {
        Self::from_runs_unchecked(Vec::new(), n)
    }

    /// All of `0..n`.
    pub fn full(n: usize) -> Self {
        let runs = if n == 0 {
            Vec::new()
        } else {
            std::iter::once(0..to_u32(n)).collect()
        };
        Self::from_runs_unchecked(runs, n)
    }

    /// From indices in ascending order (repeats are merged).
    ///
    /// # Panics
    /// If `ids` is not ascending or an index is `>= n`.
    pub fn from_sorted(ids: &[usize], n: usize) -> Self {
        let mut runs: Vec<Range<u32>> = Vec::new();
        let mut prev: Option<usize> = None;
        for &i in ids {
            assert!(
                i < n,
                "IndexRuns::from_sorted: index {i} out of range 0..{n}"
            );
            if let Some(p) = prev {
                assert!(
                    i >= p,
                    "IndexRuns::from_sorted: {i} after {p} is not ascending"
                );
            }
            prev = Some(i);
            let i = to_u32(i);
            match runs.last_mut() {
                Some(r) if i < r.end => {}
                Some(r) if i == r.end => r.end += 1,
                _ => runs.push(i..i + 1),
            }
        }
        Self::from_runs_unchecked(runs, n)
    }

    /// The members of `mask` that are `true`, over `0..mask.len()`.
    pub fn from_mask(mask: &[bool]) -> Self {
        let ids: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| m.then_some(i))
            .collect();
        Self::from_sorted(&ids, mask.len())
    }

    /// The points within `r` of `centre` (`|p - centre|² <= r²`, so the
    /// boundary is a member), as indices over `0..points.len()`. An infinite
    /// `r` keeps every finite point; a negative or NaN `r` keeps none.
    pub fn within(points: &[[f64; 3]], centre: [f64; 3], r: f64) -> Self {
        let r2 = if r >= 0.0 { r * r } else { f64::NAN };
        let mask: Vec<bool> = points
            .iter()
            .map(|p| (0..3).map(|k| (p[k] - centre[k]).powi(2)).sum::<f64>() <= r2)
            .collect();
        Self::from_mask(&mask)
    }

    fn from_runs_unchecked(runs: Vec<Range<u32>>, n: usize) -> Self {
        let mut start_local = Vec::with_capacity(runs.len() + 1);
        let mut acc = 0u32;
        for r in &runs {
            start_local.push(acc);
            acc += r.end - r.start;
        }
        start_local.push(acc);
        Self {
            runs,
            start_local,
            n,
        }
    }

    /// The set union. Both sets must range over the same `0..n`.
    ///
    /// # Panics
    /// If the universes differ.
    pub fn union(&self, o: &Self) -> Self {
        assert_eq!(
            self.n, o.n,
            "IndexRuns::union: universes {} and {} differ",
            self.n, o.n
        );
        let mut all: Vec<&Range<u32>> = self.runs.iter().chain(o.runs.iter()).collect();
        all.sort_by_key(|r| r.start);
        let mut runs: Vec<Range<u32>> = Vec::with_capacity(all.len());
        for r in all {
            match runs.last_mut() {
                Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
                _ => runs.push(r.clone()),
            }
        }
        Self::from_runs_unchecked(runs, self.n)
    }

    /// Number of members.
    pub fn len(&self) -> usize {
        *self.start_local.last().unwrap_or(&0) as usize
    }

    /// Whether the set has no members.
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Size of the universe `0..n`.
    pub fn universe(&self) -> usize {
        self.n
    }

    /// Local position of `global`, or `None` if it is not a member.
    /// O(log runs).
    pub fn local_of(&self, global: usize) -> Option<usize> {
        let g = u32::try_from(global).ok()?;
        let r = self.runs.partition_point(|r| r.end <= g);
        let run = self.runs.get(r)?;
        (run.start <= g).then(|| (self.start_local[r] + (g - run.start)) as usize)
    }

    /// Whether `global` is a member.
    pub fn contains(&self, global: usize) -> bool {
        self.local_of(global).is_some()
    }

    /// Members in ascending order (local position k yields the k-th).
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.runs
            .iter()
            .flat_map(|r| (r.start as usize)..(r.end as usize))
    }

    /// The runs, ascending, disjoint and maximal.
    pub fn runs(&self) -> &[Range<u32>] {
        &self.runs
    }

    /// Each run with the local position of its first member:
    /// `(global range, local start)`. A run's members are contiguous both in
    /// the global axis and in the packed local layout.
    pub fn runs_with_local(&self) -> impl Iterator<Item = (Range<usize>, usize)> + '_ {
        self.runs
            .iter()
            .zip(&self.start_local)
            .map(|(r, &l)| ((r.start as usize)..(r.end as usize), l as usize))
    }
}

/// The dense block `a[rows, cols]`, copied run by run.
///
/// # Panics
/// If a universe differs from the matching dimension of `a`.
pub fn submatrix(a: ArrayView2<f64>, rows: &IndexRuns, cols: &IndexRuns) -> Array2<f64> {
    assert_eq!(
        a.dim(),
        (rows.universe(), cols.universe()),
        "submatrix: array shape and index universes differ"
    );
    let mut out = Array2::zeros((rows.len(), cols.len()));
    for (gr, lr) in rows.runs_with_local() {
        for (gc, lc) in cols.runs_with_local() {
            out.slice_mut(s![lr..lr + gr.len(), lc..lc + gc.len()])
                .assign(&a.slice(s![gr.clone(), gc]));
        }
    }
    out
}

fn to_u32(n: usize) -> u32 {
    u32::try_from(n).expect("IndexRuns index exceeds u32")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_are_merged_and_the_inverse_map_matches_a_dense_table() {
        let ids = [1, 2, 3, 3, 7, 9, 10, 15];
        let s = IndexRuns::from_sorted(&ids, 16);
        assert_eq!(s.runs(), &[1..4, 7..8, 9..11, 15..16]);
        assert_eq!(s.len(), 7);
        let members: Vec<usize> = s.iter().collect();
        assert_eq!(members, vec![1, 2, 3, 7, 9, 10, 15]);
        let mut dense = [usize::MAX; 16];
        for (k, &g) in members.iter().enumerate() {
            dense[g] = k;
        }
        for (g, &want) in dense.iter().enumerate() {
            assert_eq!(s.local_of(g), (want != usize::MAX).then_some(want), "g {g}");
        }
        assert_eq!(s.local_of(99), None);
        let locals: Vec<(Range<usize>, usize)> = s.runs_with_local().collect();
        assert_eq!(locals, vec![(1..4, 0), (7..8, 3), (9..11, 4), (15..16, 6)]);
    }

    #[test]
    fn union_matches_a_set_union() {
        let a = IndexRuns::from_sorted(&[0, 1, 5, 6, 9], 12);
        let b = IndexRuns::from_sorted(&[2, 6, 7, 11], 12);
        let u = a.union(&b);
        assert_eq!(u.runs(), &[0..3, 5..8, 9..10, 11..12]);
        assert_eq!(u, b.union(&a));
        assert_eq!(a.union(&IndexRuns::empty(12)), a);
        assert_eq!(a.union(&IndexRuns::full(12)), IndexRuns::full(12));
        assert!(IndexRuns::empty(3).is_empty());
        assert_eq!(IndexRuns::full(0).len(), 0);
    }

    #[test]
    fn from_mask_matches_from_sorted() {
        let mask = [false, true, true, false, true];
        assert_eq!(
            IndexRuns::from_mask(&mask),
            IndexRuns::from_sorted(&[1, 2, 4], 5)
        );
    }

    #[test]
    fn within_includes_the_boundary_and_handles_extreme_radii() {
        let pts: Vec<[f64; 3]> = [0.0, 3.0, 1.0, 2.0, -2.0]
            .iter()
            .map(|&x| [1.0 + x, 0.0, -1.0])
            .collect();
        let c = [1.0, 0.0, -1.0];
        let of = |r: f64| IndexRuns::within(&pts, c, r).iter().collect::<Vec<_>>();
        assert_eq!(of(2.0), vec![0, 2, 3, 4]);
        assert_eq!(of(0.0), vec![0]);
        assert_eq!(of(f64::INFINITY), vec![0, 1, 2, 3, 4]);
        assert!(of(-1.0).is_empty());
        assert!(of(f64::NAN).is_empty());
        assert_eq!(IndexRuns::within(&pts, c, 1.0).universe(), 5);
    }

    #[test]
    fn submatrix_matches_elementwise_indexing() {
        let a = Array2::from_shape_fn((7, 6), |(i, j)| (10 * i + j) as f64);
        let (r, c) = ([0, 1, 4, 6], [1, 2, 3, 5]);
        let (rows, cols) = (IndexRuns::from_sorted(&r, 7), IndexRuns::from_sorted(&c, 6));
        assert_eq!(
            submatrix(a.view(), &rows, &cols),
            Array2::from_shape_fn((4, 4), |(i, j)| a[(r[i], c[j])])
        );
        assert_eq!(
            submatrix(a.view(), &IndexRuns::empty(7), &cols).dim(),
            (0, 4)
        );
    }

    #[test]
    #[should_panic(expected = "not ascending")]
    fn unsorted_input_panics() {
        IndexRuns::from_sorted(&[3, 1], 4);
    }
}
