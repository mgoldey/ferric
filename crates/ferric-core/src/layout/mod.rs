//! Index layout: permutations, the spatial curve and sorted index sets.
//!
//! Design: `docs/design/ordering-sparsity.md` §4.1–4.3. The pieces are generic
//! (no basis or orbital types); methods supply the points and sizes.
//!
//! * [`Permutation`](crate::layout::Permutation): a bijection held both ways, block expansion
//!   (atom → shell → AO) and gather/scatter along an array axis.
//! * [`CurveFrame`](crate::layout::CurveFrame) and
//!   [`spatial_order`](crate::layout::spatial_order): a generalized Hilbert curve on a
//!   rectangular grid of fixed cells; integer keys, ties by input index, so
//!   an order is a pure function of the points and the frame.
//! * [`IndexRuns`](crate::layout::IndexRuns): a sorted index set stored as runs, with its inverse map;
//!   [`submatrix`](crate::layout::submatrix) gathers a block by runs.
//!
//! Bits: none of these do arithmetic on data. A permutation changes downstream
//! results only through summation order.

mod curve;
mod permutation;
mod runs;

pub use curve::{
    curve_cells, rows_as_points, spatial_order, CurveFrame, SpatialOrder, DEFAULT_CELL_BOHR,
};
pub use permutation::Permutation;
pub use runs::{submatrix, IndexRuns};

/// Repeat each block label over its block: element `j` of block `b` gets
/// `labels[b]`, blocks laid out contiguously in order. With shell → atom labels
/// and shell sizes this is the AO → atom map.
///
/// # Panics
/// If the slices differ in length.
pub fn expand_labels(labels: &[usize], sizes: &[usize]) -> Vec<usize> {
    assert_eq!(
        labels.len(),
        sizes.len(),
        "expand_labels: {} labels for {} blocks",
        labels.len(),
        sizes.len()
    );
    let mut out = Vec::with_capacity(sizes.iter().sum());
    for (&l, &n) in labels.iter().zip(sizes) {
        out.extend(std::iter::repeat_n(l, n));
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn expand_labels_repeats_each_label() {
        assert_eq!(
            super::expand_labels(&[0, 0, 1, 2], &[1, 3, 0, 2]),
            vec![0, 0, 0, 0, 2, 2]
        );
    }
}
