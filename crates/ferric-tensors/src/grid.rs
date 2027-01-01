//! The fixed grid of blocks every budget-sized product runs on.
//!
//! A memory budget sets how many rows a panel holds. It must not set which
//! GEMMs run: a BLAS kernel picks its edge code, its small-matrix path and its
//! accumulation order from the extents of the call, so the same element
//! computed in a GEMM of 200 rows and in one of 64 can differ in its last bits.
//! (On one kernel a split at even rows may happen to change nothing; another
//! kernel need not.) The same holds for a sum cut at panel edges.
//!
//! The cure is a [`Grid`]: blocks of one fixed size, counted from the axis's
//! first element, a function of the shape alone. Every GEMM covers one whole
//! block and every sum adds whole blocks in order. A panel then only says how
//! many blocks are held at once:
//!
//! - a panel of whole blocks ([`Grid::whole`]) runs the blocks it holds
//!   ([`Grid::within`]);
//! - a panel that cuts a block computes the whole block in scratch and keeps
//!   its own part ([`Grid::fill_rows`], [`Grid::par_gemm_rows_of`],
//!   [`Grid::gemm_cols_of`]).
//!
//! Same extents are not enough: the block must also be written in the same
//! memory order. `general_mat_mul` picks the BLAS layout from the order of the
//! output, and a column-major output runs as the GEMM of the transposes, with
//! the kernel's two sides exchanged and other last bits. Scratch therefore
//! takes the [`Order`] of the output it stands in for. The caller states it:
//! strides cannot tell for one row or one column.
//!
//! | panel edge cuts | must be on the grid because |
//! |---|---|
//! | the contracted axis | partial sums are grouped by panel |
//! | the output rows or columns | the kernel's edge code depends on the extent |
//! | nothing (whole rows copied) | free: copies carry no rounding |
//!
//! The blocks are wide enough that the extra calls cost little against one
//! GEMM over the axis, and narrow enough to be a workable smallest panel.

use ferric_core::linalg::gemm;
use ferric_core::memory::plan::sum_blocks;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, ShapeBuilder};

/// Rows of an auxiliary-index block: the contraction block of
/// [`einsum`](mod@crate::einsum), so a panel of whole blocks here is also a panel of whole
/// partial sums in the contraction that reads it.
pub const AUX_BLOCK: usize = crate::einsum::GEMM_K_BLOCK;

/// Output rows of one GEMM of a metric dressing `B = M·X`, in memory and spilled,
/// for RI-K and for the MO stream of the correlated methods. At least
/// [`AUX_BLOCK`] (a stored factor is dressed in panels of that height) and a
/// power of two. The result's last digits depend on it.
pub const DRESS_ROWS: usize = AUX_BLOCK;

/// Fewest rows (or columns) of a free-axis block. Below it the packing of the
/// other operand is no longer spread over enough of the product.
pub const MIN_FREE_EXTENT: usize = 128;

/// Memory order of an output, as its caller hands it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The elements of a row are contiguous.
    RowMajor,
    /// The elements of a column are contiguous.
    ColumnMajor,
}

impl Order {
    /// Whether `out` can have this order. A view of one row or one column has
    /// both.
    fn fits(self, out: &ArrayViewMut2<'_, f64>) -> bool {
        let (rows, cols) = out.dim();
        let step = match self {
            Order::RowMajor => out.strides()[1],
            Order::ColumnMajor => out.strides()[0],
        };
        rows <= 1 || cols <= 1 || step == 1
    }

    fn zeros(self, (rows, cols): (usize, usize)) -> Array2<f64> {
        Array2::zeros((rows, cols).set_f(self == Order::ColumnMajor))
    }
}

/// Blocks of `block` elements covering `0..n`, counted from zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    n: usize,
    block: usize,
}

impl Grid {
    /// Blocks of `block` (at least 1) over `0..n`.
    #[must_use]
    pub fn new(n: usize, block: usize) -> Self {
        Self {
            n,
            block: block.max(1),
        }
    }

    /// The grid of an auxiliary index: blocks of [`AUX_BLOCK`].
    #[must_use]
    pub fn aux(naux: usize) -> Self {
        Self::new(naux, AUX_BLOCK)
    }

    /// Blocks of whole items, each `per_item` rows of the GEMM, holding at
    /// least `min_extent` rows (e.g. occupied orbitals of `nvir` columns).
    ///
    /// The items per block are a power of two, so the grids of two item widths
    /// (the two spins of an open shell) or of two extents nest.
    #[must_use]
    pub fn of_items(n: usize, per_item: usize, min_extent: usize) -> Self {
        let items = min_extent.div_ceil(per_item.max(1));
        Self::new(n, items.max(1).next_power_of_two())
    }

    /// Extent of the axis.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Elements per block; the last block may hold fewer.
    #[must_use]
    pub fn block(&self) -> usize {
        self.block
    }

    /// The largest block that occurs: `block`, or `n` when that is fewer.
    #[must_use]
    pub fn widest(&self) -> usize {
        self.block.min(self.n)
    }

    /// Every block `[lo, hi)`.
    pub fn blocks(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        sum_blocks(self.block, 0, self.n)
    }

    /// `[p0, p1)` cut at the block edges. The pieces are whole blocks when
    /// [`is_whole`](Self::is_whole) holds.
    pub fn within(&self, p0: usize, p1: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        sum_blocks(self.block, p0, p1.min(self.n))
    }

    /// Whether `[p0, p1)` starts and ends on block edges (or at `n`).
    #[must_use]
    pub fn is_whole(&self, p0: usize, p1: usize) -> bool {
        p0.is_multiple_of(self.block) && (p1 >= self.n || p1.is_multiple_of(self.block))
    }

    /// The widest panel of whole blocks in `rows`: at least one block, at most
    /// `n` (and at least 1). A panel of this height, stepped from zero, always
    /// covers whole blocks.
    #[must_use]
    pub fn whole(&self, rows: usize) -> usize {
        if rows >= self.n {
            return self.n.max(1);
        }
        // One block may be more than the axis.
        ((rows / self.block).max(1) * self.block).min(self.n)
    }

    /// [`whole`](Self::whole), or `rows` itself (at least 1) when a block does
    /// not fit: for a panel that must run at any budget. A width below one
    /// block cuts the blocks, so its caller records it
    /// ([`ferric_core::memory::choices::record_narrowed`]).
    #[must_use]
    pub fn whole_or_less(&self, rows: usize) -> usize {
        if rows < self.widest() {
            rows.max(1)
        } else {
            self.whole(rows)
        }
    }

    /// The same axis in the next narrower blocks, for a budget that does not
    /// hold a whole one: the largest power of two below [`widest`](Self::widest),
    /// `None` below one element. Take it as the last resort, after panels and
    /// every other width: it moves rounding, so its caller records it
    /// ([`ferric_core::memory::choices::record_narrowed`]).
    #[must_use]
    pub fn halved(&self) -> Option<Self> {
        let below = self.widest().checked_sub(1)?.checked_ilog2()?;
        Some(Self::new(self.n, 1 << below))
    }

    /// This grid, then its [`halved`](Self::halved) ones while a block holds at
    /// least `least` elements: the blocks a panel falls back to when a budget
    /// does not hold a whole one, widest first.
    pub fn down_to(self, least: usize) -> impl Iterator<Item = Self> {
        std::iter::successors(Some(self), move |g| g.halved().filter(|h| h.block >= least))
    }

    /// The whole blocks that contain `[p0, p1)`.
    #[must_use]
    pub fn cover(&self, p0: usize, p1: usize) -> (usize, usize) {
        let hi = p1.div_ceil(self.block).saturating_mul(self.block);
        (p0 / self.block * self.block, hi.min(self.n))
    }

    /// Rows of the widest [`cover`](Self::cover) among panels of `rows` stepped
    /// from zero, or 0 when no panel cuts a block: the scratch of a caller that
    /// forms the cover whole and keeps its own part.
    #[must_use]
    pub fn cut_cover(&self, rows: usize) -> usize {
        let rows = rows.max(1);
        if self.is_whole(0, rows) {
            return 0;
        }
        let covers = (0..self.n).step_by(rows).map(|p0| {
            let (lo, hi) = self.cover(p0, (p0 + rows).min(self.n));
            hi - lo
        });
        covers.max().unwrap_or(0)
    }

    /// Fill `out` with rows `[p0, p0 + out.nrows())`, calling
    /// `fill(lo, hi, block)` once per whole block. A block that `out` holds in
    /// full is filled in place; one that it holds in part is filled in scratch
    /// (one block of `out`'s columns, in `order`, the memory order of `out`) and
    /// its rows copied, so each row has the bits it has in every other panel.
    /// `fill` may overwrite its block or add to it: the scratch arrives with the
    /// values of `out`'s rows, and zeros in the others.
    ///
    /// # Panics
    /// If the rows of `out` run past the axis, or `out` is not in `order`.
    pub fn fill_rows<E>(
        &self,
        p0: usize,
        mut out: ArrayViewMut2<'_, f64>,
        order: Order,
        mut fill: impl FnMut(usize, usize, ArrayViewMut2<'_, f64>) -> Result<(), E>,
    ) -> Result<(), E> {
        let p1 = p0 + out.nrows();
        assert!(p1 <= self.n, "rows {p0}..{p1} of an axis of {}", self.n);
        assert!(
            order.fits(&out),
            "output not {order:?}: {:?}",
            out.strides()
        );
        let mut scratch: Option<Array2<f64>> = None;
        for (lo, hi) in self.within(p0, p1) {
            let mut rows = out.slice_mut(s![lo - p0..hi - p0, ..]);
            let (b0, b1) = self.cover(lo, hi);
            if (b0, b1) == (lo, hi) {
                fill(lo, hi, rows)?;
                continue;
            }
            let shape = (self.widest(), rows.ncols());
            let whole = scratch.get_or_insert_with(|| order.zeros(shape));
            let mut whole = whole.slice_mut(s![..b1 - b0, ..]);
            let own = s![lo - b0..hi - b0, ..];
            whole.fill(0.0);
            whole.slice_mut(own).assign(&rows);
            fill(b0, b1, whole.view_mut())?;
            rows.assign(&whole.slice(own));
        }
        Ok(())
    }

    /// `c = alpha·a·b + beta·c`, one GEMM per block of rows; row 0 of `a` and
    /// `c` is element `p0` of the axis.
    ///
    /// The bits are those of any other panel only where the panel holds the
    /// block in full: hand it whole blocks.
    pub fn gemm_rows(
        &self,
        p0: usize,
        alpha: f64,
        a: &ArrayView2<'_, f64>,
        b: &ArrayView2<'_, f64>,
        beta: f64,
        c: &mut ArrayViewMut2<'_, f64>,
    ) {
        for (lo, hi) in self.within(p0, p0 + a.nrows()) {
            let rows = s![lo - p0..hi - p0, ..];
            gemm(alpha, &a.slice(rows), b, beta, &mut c.slice_mut(rows));
        }
    }

    /// [`gemm_rows`](Self::gemm_rows) over the rayon pool: one task per `cols`
    /// output columns (counted from column 0), BLAS at one thread.
    pub fn par_gemm_rows(
        &self,
        (p0, cols): (usize, usize),
        alpha: f64,
        a: &ArrayView2<'_, f64>,
        b: &ArrayView2<'_, f64>,
        beta: f64,
        c: ArrayViewMut2<'_, f64>,
    ) {
        ferric_core::linalg::par_columns(b, c, cols, |bb, mut cb| {
            self.gemm_rows(p0, alpha, a, &bb, beta, &mut cb);
        });
    }

    /// Rows `[p0, p0 + c.nrows())` of `alpha·a·b + beta·c`, with ALL rows of
    /// the axis in `a`: [`par_gemm_rows`](Self::par_gemm_rows) for a panel that
    /// starts or ends anywhere. A block cut by the panel's edge is computed
    /// whole, in scratch of one block by `cols` per task. `c` is row-major.
    pub fn par_gemm_rows_of(
        &self,
        (p0, cols): (usize, usize),
        alpha: f64,
        a: &ArrayView2<'_, f64>,
        b: &ArrayView2<'_, f64>,
        beta: f64,
        c: ArrayViewMut2<'_, f64>,
    ) {
        assert_eq!(a.nrows(), self.n, "par_gemm_rows_of: `a` holds the axis");
        ferric_core::linalg::par_columns(b, c, cols, |bb, cb| {
            let Ok(()) = self.fill_rows(p0, cb, Order::RowMajor, |lo, hi, mut block| {
                gemm(alpha, &a.slice(s![lo..hi, ..]), &bb, beta, &mut block);
                Ok::<(), std::convert::Infallible>(())
            });
        });
    }

    /// Columns `[p0, p0 + c.ncols())` of `alpha·a·b + beta·c`, with ALL columns
    /// of the axis in `b`: one GEMM per block of columns, whole blocks at the
    /// panel's edges too (scratch of `c`'s rows by one block). `c` is row-major.
    pub fn gemm_cols_of(
        &self,
        p0: usize,
        alpha: f64,
        a: &ArrayView2<'_, f64>,
        b: &ArrayView2<'_, f64>,
        beta: f64,
        c: ArrayViewMut2<'_, f64>,
    ) {
        assert_eq!(b.ncols(), self.n, "gemm_cols_of: `b` holds the axis");
        // The columns are the rows of the transpose, which is column-major.
        let ct = c.reversed_axes();
        let Ok(()) = self.fill_rows(p0, ct, Order::ColumnMajor, |lo, hi, block| {
            let mut block = block.reversed_axes();
            gemm(alpha, a, &b.slice(s![.., lo..hi]), beta, &mut block);
            Ok::<(), std::convert::Infallible>(())
        });
    }

    /// `c = alpha·a·b + beta·c`, summed one GEMM per block of the contracted
    /// axis; column 0 of `a` and row 0 of `b` are element `p0` of it.
    pub fn gemm_sum(
        &self,
        p0: usize,
        alpha: f64,
        a: &ArrayView2<'_, f64>,
        b: &ArrayView2<'_, f64>,
        beta: f64,
        c: &mut ArrayViewMut2<'_, f64>,
    ) {
        let mut beta = beta;
        for (lo, hi) in self.within(p0, p0 + b.nrows()) {
            let (l, h) = (lo - p0, hi - p0);
            gemm(
                alpha,
                &a.slice(s![.., l..h]),
                &b.slice(s![l..h, ..]),
                beta,
                c,
            );
            beta = 1.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::linalg::general_mat_mul;

    fn mat(m: usize, n: usize, seed: f64) -> Array2<f64> {
        Array2::from_shape_fn((m, n), |(i, j)| {
            ((i * 37 + j * 11) as f64 * 0.731 + seed).sin() / (1.0 + (i + j) as f64)
        })
    }

    /// A panel's scratch is the widest cover of any panel that cuts a block.
    #[test]
    fn cut_cover_is_the_widest_cover_of_a_cutting_panel() {
        let g = Grid::new(20, 8);
        assert_eq!([8, 16, 20, 40].map(|r| g.cut_cover(r)), [0; 4]);
        // Panels of 5: 5..10 lies in blocks 0..16.
        assert_eq!(g.cut_cover(5), 16);
        assert_eq!(g.cut_cover(2), 8);
        // One panel of the last, short block alone.
        assert_eq!(Grid::new(3, 8).cut_cover(1), 3);
    }

    #[test]
    fn halved_blocks_go_down_to_one_element() {
        let widths = |n, block| -> Vec<usize> {
            std::iter::successors(Some(Grid::new(n, block)), Grid::halved)
                .map(|g| g.block())
                .collect()
        };
        assert_eq!(widths(15, 128), [128, 8, 4, 2, 1]);
        assert_eq!(widths(200, 128), [128, 64, 32, 16, 8, 4, 2, 1]);
        assert_eq!(widths(16, 128), [128, 8, 4, 2, 1]);
        assert_eq!(widths(100, 24), [24, 16, 8, 4, 2, 1]);
        assert_eq!((widths(1, 8), widths(0, 8)), (vec![8], vec![8]));
    }

    #[test]
    fn panels_of_whole_blocks_cover_the_axis_once() {
        for n in [0, 1, 7, 8, 9, 31] {
            let g = Grid::new(n, 8);
            for want in [0, 1, 7, 8, 15, 16, 40] {
                let w = g.whole(want);
                assert!(w >= 1 && w <= n.max(1));
                let mut got = Vec::new();
                for p0 in (0..n).step_by(w) {
                    let p1 = (p0 + w).min(n);
                    assert!(g.is_whole(p0, p1), "n={n} want={want} {p0}..{p1}");
                    got.extend(g.within(p0, p1));
                }
                assert_eq!(got, g.blocks().collect::<Vec<_>>(), "n={n} want={want}");
            }
        }
    }

    #[test]
    fn cover_is_the_whole_blocks_around_a_range() {
        let g = Grid::new(20, 8);
        assert_eq!(g.cover(3, 4), (0, 8));
        assert_eq!(g.cover(8, 9), (8, 16));
        assert_eq!(g.cover(7, 17), (0, 20));
        assert!(!g.is_whole(3, 8) && g.is_whole(16, 20));
    }

    #[test]
    fn items_are_grouped_to_the_smallest_extent() {
        assert_eq!(Grid::of_items(30, 5, 128).block(), 32);
        assert_eq!(Grid::of_items(30, 400, 128).block(), 1);
        assert_eq!(Grid::of_items(3, 0, 128).widest(), 3);
    }

    /// Every panel height, whole blocks or not, gives the same rows, and
    /// `fill` only ever sees whole blocks.
    #[test]
    fn filled_rows_do_not_depend_on_the_panel() {
        let (n, k, cols) = (53, 41, 29);
        let (a, b) = (mat(n, k, 0.3), mat(k, cols, 1.1));
        let g = Grid::new(n, 16);
        let run = |w: usize, order: Order| {
            let mut c = order.zeros((n, cols));
            for p0 in (0..n).step_by(w) {
                let p1 = (p0 + w).min(n);
                let out = c.slice_mut(s![p0..p1, ..]);
                g.fill_rows(p0, out, order, |lo, hi, mut out| {
                    assert!(g.is_whole(lo, hi) && hi - lo <= g.widest());
                    assert!(order.fits(&out), "{order:?}: a block in the other order");
                    general_mat_mul(1.0, &a.slice(s![lo..hi, ..]), &b, 0.0, &mut out);
                    Ok::<(), ()>(())
                })
                .unwrap();
            }
            c
        };
        for order in [Order::RowMajor, Order::ColumnMajor] {
            let whole = run(n, order);
            for w in [1, 5, 16, 17, 32, 48] {
                assert!(run(w, order) == whole, "{order:?}: panel height {w}");
            }
            let err = (&whole - &a.dot(&b)).mapv(f64::abs).sum();
            assert!(err < 1e-12, "{err}");
        }
    }

    #[test]
    #[should_panic(expected = "output not ColumnMajor")]
    fn an_output_in_another_order_than_stated_is_refused() {
        let mut c = Array2::<f64>::zeros((6, 5));
        let _ = Grid::new(6, 4).fill_rows(0, c.view_mut(), Order::ColumnMajor, |_, _, _| {
            Ok::<(), ()>(())
        });
    }

    /// A panel at any offset, cut by rows or by columns, has the bits of the
    /// whole product, added to what it held.
    #[test]
    fn panels_at_any_offset_have_the_bits_of_the_whole() {
        let (n, k, cols) = (53, 41, 29);
        let (a, b, c0) = (mat(n, k, 0.3), mat(k, cols, 1.1), mat(n, cols, 0.7));
        let (rows, right) = (Grid::new(n, 16), Grid::new(cols, 8));
        let by_rows = |w: usize| {
            let mut c = c0.clone();
            for p0 in (0..n).step_by(w) {
                let c = c.slice_mut(s![p0..(p0 + w).min(n), ..]);
                rows.par_gemm_rows_of((p0, 10), 2.0, &a.view(), &b.view(), 1.0, c);
            }
            c
        };
        let by_cols = |w: usize| {
            let mut c = c0.clone();
            for p0 in (0..cols).step_by(w) {
                let c = c.slice_mut(s![.., p0..(p0 + w).min(cols)]);
                right.gemm_cols_of(p0, 2.0, &a.view(), &b.view(), 1.0, c);
            }
            c
        };
        let plain = &c0 + &(a.dot(&b) * 2.0);
        for (arm, run, n) in [
            ("rows", &by_rows as &dyn Fn(usize) -> Array2<f64>, n),
            ("columns", &by_cols as _, cols),
        ] {
            let run: &dyn Fn(usize) -> Array2<f64> = run;
            let whole = run(n);
            assert!((&whole - &plain).mapv(f64::abs).sum() < 1e-11);
            for w in [1, 3, 8, 16, 21] {
                let off = (&run(w) - &whole)
                    .mapv(f64::abs)
                    .fold(0.0, |m, &x| x.max(m));
                assert!(
                    run(w) == whole,
                    "{arm}: panels of {w}, off by up to {off:e}"
                );
            }
        }
    }

    /// Rows and sums on the grid have the same bits for every panel of whole
    /// blocks.
    #[test]
    fn gemms_on_the_grid_do_not_depend_on_the_panel() {
        let (n, k, cols) = (70, 61, 23);
        let (a, b) = (mat(n, k, 0.3), mat(k, cols, 1.1));
        let (rows, sum) = (Grid::new(n, 16), Grid::new(k, 16));
        let run = |rw: usize, kw: usize| {
            let mut c = Array2::<f64>::zeros((n, cols));
            for p0 in (0..n).step_by(rows.whole(rw)) {
                let p1 = (p0 + rows.whole(rw)).min(n);
                rows.gemm_rows(
                    p0,
                    1.0,
                    &a.slice(s![p0..p1, ..]),
                    &b.view(),
                    1.0,
                    &mut c.slice_mut(s![p0..p1, ..]),
                );
            }
            let mut par = Array2::<f64>::zeros((n, cols));
            rows.par_gemm_rows((0, 7), 1.0, &a.view(), &b.view(), 0.0, par.view_mut());
            let err = (&par - &c).mapv(f64::abs).sum();
            assert!(err < 1e-12, "{err}");
            let mut d = Array2::<f64>::zeros((n, cols));
            for q0 in (0..k).step_by(sum.whole(kw)) {
                let q1 = (q0 + sum.whole(kw)).min(k);
                sum.gemm_sum(
                    q0,
                    1.0,
                    &a.slice(s![.., q0..q1]),
                    &b.slice(s![q0..q1, ..]),
                    1.0,
                    &mut d.view_mut(),
                );
            }
            (c, d)
        };
        let whole = run(n, k);
        for w in [1, 16, 32, 48] {
            assert!(run(w, w) == whole, "panels of {w}");
        }
        let err = (&whole.0 - &whole.1).mapv(f64::abs).sum();
        assert!(err < 1e-12, "{err}");
    }
}
