//! [`Permutation`]: a bijection of `0..n` held both ways, with block
//! expansion (atom → shell → AO) and gather/scatter along an array axis.

use std::sync::Arc;

use ndarray::{Array, ArrayView, Axis, RemoveAxis};

use crate::FerricError;

/// A permutation of `0..n`, held both ways.
///
/// Convention: `sorted[k] = input[old_of(k)]`. "Old" indices are positions in
/// the input (as produced), "new" indices are positions in the sorted layout.
/// Cloning is cheap (the two index tables are shared).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Permutation {
    /// `fwd[new] = old`.
    fwd: Arc<[u32]>,
    /// `inv[old] = new`.
    inv: Arc<[u32]>,
}

impl Permutation {
    /// The identity on `0..n`.
    pub fn identity(n: usize) -> Self {
        let fwd: Arc<[u32]> = (0..to_u32(n)).collect();
        Self {
            inv: fwd.clone(),
            fwd,
        }
    }

    /// From `order[new] = old`. Fails unless `order` is a bijection of
    /// `0..order.len()`.
    pub fn from_order(order: Vec<usize>) -> Result<Self, FerricError> {
        let n = order.len();
        if u32::try_from(n).is_err() {
            return Err(FerricError::General(format!(
                "Permutation::from_order: length {n} exceeds u32"
            )));
        }
        let mut inv = vec![u32::MAX; n];
        for (new, &old) in order.iter().enumerate() {
            if old >= n {
                return Err(FerricError::General(format!(
                    "Permutation::from_order: index {old} out of range 0..{n}"
                )));
            }
            if inv[old] != u32::MAX {
                return Err(FerricError::General(format!(
                    "Permutation::from_order: index {old} appears twice"
                )));
            }
            inv[old] = new as u32;
        }
        let fwd: Arc<[u32]> = order.into_iter().map(|o| o as u32).collect();
        Ok(Self {
            fwd,
            inv: inv.into(),
        })
    }

    /// Number of permuted items.
    pub fn len(&self) -> usize {
        self.fwd.len()
    }

    /// Whether the permutation acts on zero items.
    pub fn is_empty(&self) -> bool {
        self.fwd.is_empty()
    }

    /// Whether every index maps to itself.
    pub fn is_identity(&self) -> bool {
        self.fwd.iter().enumerate().all(|(k, &o)| k == o as usize)
    }

    /// Input position of sorted position `new`.
    pub fn old_of(&self, new: usize) -> usize {
        self.fwd[new] as usize
    }

    /// Sorted position of input position `old`.
    pub fn new_of(&self, old: usize) -> usize {
        self.inv[old] as usize
    }

    /// `order[new] = old` as a vector (what [`Self::from_order`] takes).
    pub fn order(&self) -> Vec<usize> {
        self.fwd.iter().map(|&o| o as usize).collect()
    }

    /// The inverse permutation (sorted → input becomes input → sorted).
    pub fn inverse(&self) -> Self {
        Self {
            fwd: self.inv.clone(),
            inv: self.fwd.clone(),
        }
    }

    /// Apply `self`, then `next`: the result `r` satisfies
    /// `r.gather(x) == next.gather(self.gather(x))`.
    ///
    /// # Panics
    /// If the lengths differ.
    pub fn then(&self, next: &Permutation) -> Self {
        assert_eq!(
            self.len(),
            next.len(),
            "Permutation::then: lengths {} and {} differ",
            self.len(),
            next.len()
        );
        let fwd: Arc<[u32]> = next.fwd.iter().map(|&k| self.fwd[k as usize]).collect();
        let mut inv = vec![0u32; fwd.len()];
        for (new, &old) in fwd.iter().enumerate() {
            inv[old as usize] = new as u32;
        }
        Self {
            fwd,
            inv: inv.into(),
        }
    }

    /// Block expansion. `self` permutes blocks (e.g. atoms) whose sizes, in
    /// INPUT block order, are `block_sizes`; the result permutes the elements
    /// (shells or AOs), keeping each block contiguous and internally in order.
    ///
    /// # Panics
    /// If `block_sizes.len() != self.len()`.
    pub fn expand(&self, block_sizes: &[usize]) -> Self {
        assert_eq!(
            block_sizes.len(),
            self.len(),
            "Permutation::expand: {} block sizes for {} blocks",
            block_sizes.len(),
            self.len()
        );
        let mut start = Vec::with_capacity(block_sizes.len());
        let mut total = 0usize;
        for &s in block_sizes {
            start.push(total);
            total += s;
        }
        let mut order = Vec::with_capacity(total);
        for &b in self.fwd.iter() {
            let b = b as usize;
            order.extend(start[b]..start[b] + block_sizes[b]);
        }
        Self::from_order(order).expect("block expansion of a permutation is a permutation")
    }

    /// Input layout → sorted layout along `axis`: `out[.., k, ..] = a[.., old_of(k), ..]`.
    ///
    /// # Panics
    /// If the axis length differs from [`Self::len`].
    pub fn gather_axis<A: Clone, D: RemoveAxis>(
        &self,
        a: ArrayView<A, D>,
        axis: Axis,
    ) -> Array<A, D> {
        self.check_axis(a.len_of(axis), "gather_axis");
        a.select(axis, &self.order())
    }

    /// Sorted layout → input layout along `axis`: `out[.., old, ..] = a[.., new_of(old), ..]`.
    /// The inverse of [`Self::gather_axis`].
    ///
    /// # Panics
    /// If the axis length differs from [`Self::len`].
    pub fn scatter_axis<A: Clone, D: RemoveAxis>(
        &self,
        a: ArrayView<A, D>,
        axis: Axis,
    ) -> Array<A, D> {
        self.check_axis(a.len_of(axis), "scatter_axis");
        let inv: Vec<usize> = self.inv.iter().map(|&k| k as usize).collect();
        a.select(axis, &inv)
    }

    /// Input order → sorted order of a slice: `out[k] = v[old_of(k)]`.
    pub fn gather<T: Clone>(&self, v: &[T]) -> Vec<T> {
        self.check_axis(v.len(), "gather");
        self.fwd.iter().map(|&o| v[o as usize].clone()).collect()
    }

    /// Sorted order → input order of a slice: `out[old] = v[new_of(old)]`.
    pub fn scatter<T: Clone>(&self, v: &[T]) -> Vec<T> {
        self.check_axis(v.len(), "scatter");
        self.inv.iter().map(|&k| v[k as usize].clone()).collect()
    }

    fn check_axis(&self, len: usize, who: &str) {
        assert_eq!(
            len,
            self.len(),
            "Permutation::{who}: length {len} != permutation length {}",
            self.len()
        );
    }
}

fn to_u32(n: usize) -> u32 {
    u32::try_from(n).expect("Permutation length exceeds u32")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn p(order: &[usize]) -> Permutation {
        Permutation::from_order(order.to_vec()).unwrap()
    }

    #[test]
    fn from_order_rejects_non_bijections() {
        assert!(Permutation::from_order(vec![0, 0]).is_err());
        assert!(Permutation::from_order(vec![0, 2]).is_err());
        assert!(Permutation::from_order(vec![]).unwrap().is_empty());
    }

    #[test]
    fn inverse_and_identity() {
        let a = p(&[2, 0, 3, 1]);
        assert!(!a.is_identity());
        for k in 0..4 {
            assert_eq!(a.new_of(a.old_of(k)), k);
        }
        assert!(a.then(&a.inverse()).is_identity());
        assert!(a.inverse().then(&a).is_identity());
        assert!(Permutation::identity(5).is_identity());
        assert_eq!(a.inverse().inverse(), a);
    }

    #[test]
    fn then_composes_gathers() {
        let a = p(&[2, 0, 3, 1]);
        let b = p(&[3, 1, 0, 2]);
        let x = vec![10, 11, 12, 13];
        assert_eq!(a.then(&b).gather(&x), b.gather(&a.gather(&x)));
        // Associativity.
        let c = p(&[1, 3, 2, 0]);
        assert_eq!(a.then(&b).then(&c), a.then(&b.then(&c)));
    }

    #[test]
    fn expand_keeps_blocks_contiguous_and_in_order() {
        // Blocks of sizes [2, 1, 3] at [0..2, 2..3, 3..6]; order blocks 2, 0, 1.
        let atoms = p(&[2, 0, 1]);
        let aos = atoms.expand(&[2, 1, 3]);
        assert_eq!(aos.order(), vec![3, 4, 5, 0, 1, 2]);
        // Expansion commutes with composition and inversion.
        let b = p(&[1, 2, 0]);
        let sizes = [2, 1, 3];
        let sizes_after_a = atoms.gather(&sizes);
        assert_eq!(
            atoms.then(&b).expand(&sizes),
            atoms.expand(&sizes).then(&b.expand(&sizes_after_a))
        );
        assert!(atoms
            .expand(&sizes)
            .then(&atoms.inverse().expand(&sizes_after_a))
            .is_identity());
        // Zero-size blocks are fine.
        assert_eq!(p(&[1, 0]).expand(&[0, 2]).order(), vec![0, 1]);
    }

    #[test]
    fn gather_then_scatter_is_identity_on_every_axis() {
        let a = Array2::from_shape_fn((4, 3), |(i, j)| (10 * i + j) as f64);
        let rows = p(&[2, 0, 3, 1]);
        let cols = p(&[1, 2, 0]);
        let g = rows.gather_axis(a.view(), Axis(0));
        assert_eq!(g.row(0), a.row(2));
        assert_eq!(rows.scatter_axis(g.view(), Axis(0)), a);
        let g = cols.gather_axis(a.view(), Axis(1));
        assert_eq!(g.column(0), a.column(1));
        assert_eq!(cols.scatter_axis(g.view(), Axis(1)), a);
        // scatter = gather by the inverse.
        assert_eq!(
            rows.scatter_axis(a.view(), Axis(0)),
            rows.inverse().gather_axis(a.view(), Axis(0))
        );
    }
}
