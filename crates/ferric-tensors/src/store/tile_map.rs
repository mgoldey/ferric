//! Block sparsity of a store: [`Tiling`] (contiguous index ranges of one axis),
//! [`TileMap`] (the kept tiles of a two-axis quantity, as column runs per row
//! tile, with a bound per kept tile) and [`RowExtents`] (the stored length of
//! each row that follows from a map).
//!
//! # Tiles are an index, never a criterion
//!
//! The element rule of the method (a shell pair, a shell triple) defines what
//! is kept. A tile is dropped only when that rule drops every element in it, so
//! a kept tile may hold elements the rule drops; the producer still applies the
//! rule to them and leaves them zero. The result then does not depend on the
//! tile widths beyond summation order. The constructors therefore take the
//! element rule itself (`keeps`), not a threshold of their own.
//!
//! A map is built from bounds before the tier of the store is decided, so it is
//! the same in memory, on disk and recomputed. Tile widths follow the shape and
//! the budget only, never the thread or rank count.

use super::ragged::{max_panel_elems, offsets_of};
use ferric_core::error::FerricError;
use ferric_core::layout::IndexRuns;
use ndarray::{s, ArrayView2};
use std::ops::Range;
use std::sync::Arc;

/// Contiguous, non-empty index ranges covering `0..n` of one axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Tiling {
    /// `0 = edges[0] < edges[1] < … = n`; just `[0]` for an empty axis.
    edges: Vec<usize>,
}

impl Tiling {
    /// Tiles of `width` indices (at least 1), the last one shorter if needed.
    pub fn uniform(n: usize, width: usize) -> Self {
        Self {
            edges: (0..n)
                .step_by(width.max(1))
                .chain(std::iter::once(n))
                .collect(),
        }
    }

    /// Tiles of at most `width` indices that never split a unit (a shell, an
    /// atom). `offsets` holds the first index of each unit, ascending from 0;
    /// the last unit ends at `n`. A unit wider than `width` is a tile alone.
    pub fn aligned(n: usize, width: usize, offsets: &[usize]) -> Result<Self, FerricError> {
        let ok = offsets.windows(2).all(|w| w[0] <= w[1])
            && offsets.last().is_none_or(|&o| o <= n)
            && offsets.first().map_or(n == 0, |&o| o == 0);
        if !ok {
            return Err(FerricError::General(format!(
                "Tiling::aligned: unit offsets must ascend from 0 and stay within 0..={n}"
            )));
        }
        let ends = offsets.iter().skip(1).copied().chain(std::iter::once(n));
        let mut edges = vec![0];
        let mut open = 0;
        for (&start, end) in offsets.iter().zip(ends) {
            if end - open > width && start > open {
                edges.push(start);
                open = start;
            }
        }
        if n > open {
            edges.push(n);
        }
        Ok(Self { edges })
    }

    /// The tiling of the axis `[i][k]`, `k < inner`, flattened: every tile of
    /// `self` times `inner`. For runs over an index with a dense index to its
    /// right, e.g. aux runs of a `[P][a]` row.
    pub fn scaled(&self, inner: usize) -> Self {
        if inner == 0 {
            return Self { edges: vec![0] };
        }
        Self {
            edges: self.edges.iter().map(|e| e * inner).collect(),
        }
    }

    /// Length of the axis.
    pub fn len(&self) -> usize {
        self.edges[self.edges.len() - 1]
    }

    /// Whether the axis has no indices.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of tiles.
    pub fn ntiles(&self) -> usize {
        self.edges.len() - 1
    }

    /// The indices of tile `t`.
    pub fn range(&self, t: usize) -> Range<usize> {
        self.edges[t]..self.edges[t + 1]
    }

    /// The tile holding index `i < len()`.
    pub fn tile_of(&self, i: usize) -> usize {
        self.edges.partition_point(|&e| e <= i) - 1
    }

    /// The tile edges, from 0 to [`len`](Self::len).
    pub fn edges(&self) -> &[usize] {
        &self.edges
    }
}

/// A maximal run of kept columns of one row tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColRun {
    /// The column indices.
    pub cols: Range<usize>,
    /// Position of the first of them among the row tile's kept columns.
    pub start: usize,
}

/// The kept tiles of one row tile.
#[derive(Clone, Debug, PartialEq)]
struct RowTile {
    /// Kept column tiles.
    tiles: IndexRuns,
    /// Bound of each kept tile, in tile order.
    bounds: Vec<f64>,
    /// The same tiles as column index runs.
    runs: Vec<ColRun>,
    /// Kept columns.
    width: usize,
}

/// The kept tiles of a two-axis quantity: per row tile a list of column runs,
/// with a bound per kept tile. In three dimensions a sorted row touches several
/// separate runs, so runs are stored, not one band.
#[derive(Clone, Debug, PartialEq)]
pub struct TileMap {
    rows: Tiling,
    cols: Tiling,
    kept: Vec<RowTile>,
}

impl TileMap {
    /// Every tile kept, with an infinite bound (nothing is known about them).
    pub fn dense(rows: Tiling, cols: Tiling) -> Self {
        Self::from_tiles(rows, cols, |_, _| Some(f64::INFINITY))
    }

    /// Keep tile `(rt, ct)` when `tile(rt, ct)` is `Some(bound)`. `tile` must
    /// return `None` only when the element rule drops every element of the
    /// tile (module notes). Called once per tile, row tiles outermost.
    pub fn from_tiles(
        rows: Tiling,
        cols: Tiling,
        mut tile: impl FnMut(usize, usize) -> Option<f64>,
    ) -> Self {
        let kept = (0..rows.ntiles())
            .map(|rt| {
                let mut ids = Vec::new();
                let mut bounds = Vec::new();
                for ct in 0..cols.ntiles() {
                    if let Some(b) = tile(rt, ct) {
                        ids.push(ct);
                        bounds.push(b);
                    }
                }
                let tiles = IndexRuns::from_sorted(&ids, cols.ntiles());
                let mut width = 0;
                let runs = tiles
                    .runs()
                    .iter()
                    .map(|r| {
                        let first = cols.range(r.start as usize).start;
                        let end = cols.range(r.end as usize - 1).end;
                        let start = width;
                        width += end - first;
                        ColRun {
                            cols: first..end,
                            start,
                        }
                    })
                    .collect();
                RowTile {
                    tiles,
                    bounds,
                    runs,
                    width,
                }
            })
            .collect();
        Self { rows, cols, kept }
    }

    /// Keep a tile iff `keeps(bound(rt, ct))`. `keeps` is the element rule and
    /// `bound` the largest element bound in the tile; `keeps` must be monotone
    /// (true for every value above one it keeps), as `q · f > thresh` is.
    pub fn from_bound(
        rows: Tiling,
        cols: Tiling,
        keeps: impl Fn(f64) -> bool,
        mut bound: impl FnMut(usize, usize) -> f64,
    ) -> Self {
        Self::from_tiles(rows, cols, |rt, ct| {
            let b = bound(rt, ct);
            keeps(b).then_some(b)
        })
    }

    /// Keep a tile iff `keeps` holds for at least one of its element bounds
    /// `b[r, c]`: exactly the tiles the element rule reaches. The tile bound is
    /// the largest element bound it keeps there.
    pub fn from_element_bounds(
        rows: Tiling,
        cols: Tiling,
        b: ArrayView2<'_, f64>,
        keeps: impl Fn(f64) -> bool,
    ) -> Result<Self, FerricError> {
        if b.dim() != (rows.len(), cols.len()) {
            return Err(FerricError::General(format!(
                "TileMap: element bounds are {:?}, the tilings cover ({}, {})",
                b.dim(),
                rows.len(),
                cols.len()
            )));
        }
        let (rt_of, ct_of) = (rows.clone(), cols.clone());
        Ok(Self::from_tiles(rows, cols, |rt, ct| {
            b.slice(s![rt_of.range(rt), ct_of.range(ct)])
                .iter()
                .copied()
                .filter(|&q| keeps(q))
                .reduce(f64::max)
        }))
    }

    /// The row tiling.
    pub fn rows(&self) -> &Tiling {
        &self.rows
    }

    /// The column tiling.
    pub fn cols(&self) -> &Tiling {
        &self.cols
    }

    /// The kept column runs of row tile `rt`, ascending.
    pub fn col_runs(&self, rt: usize) -> &[ColRun] {
        &self.kept[rt].runs
    }

    /// The kept column tiles of row tile `rt`.
    pub fn kept_tiles(&self, rt: usize) -> &IndexRuns {
        &self.kept[rt].tiles
    }

    /// Kept columns of row tile `rt`.
    pub fn kept_cols(&self, rt: usize) -> usize {
        self.kept[rt].width
    }

    /// The bound of tile `(rt, ct)`, or `None` if it is dropped.
    pub fn bound(&self, rt: usize, ct: usize) -> Option<f64> {
        let k = &self.kept[rt];
        k.tiles.local_of(ct).map(|i| k.bounds[i])
    }

    /// Kept elements of the two-axis quantity.
    pub fn kept_elems(&self) -> usize {
        (0..self.rows.ntiles())
            .map(|rt| self.rows.range(rt).len() * self.kept[rt].width)
            .sum()
    }

    /// Kept over all elements (1 for an empty map).
    pub fn kept_fraction(&self) -> f64 {
        match self.rows.len() * self.cols.len() {
            0 => 1.0,
            n => self.kept_elems() as f64 / n as f64,
        }
    }
}

/// The stored length of each row of a tensor `[r][k][c]`, `k < inner` dense and
/// `c` over the kept columns of `r`'s row tile: `inner · kept_cols` f64, laid
/// out `[k][c]`. `[i][P][a ∈ runs(i)]` is `inner = naux`; runs over an index
/// with a dense one to its right use [`Tiling::scaled`] columns.
#[derive(Clone, Debug)]
pub struct RowExtents {
    offsets: Vec<usize>,
    map: Arc<TileMap>,
    inner: usize,
}

/// The rows of one row tile inside a panel (all with the same runs).
#[derive(Clone, Debug)]
pub(super) struct Segment {
    pub(super) tile: usize,
    pub(super) rows: Range<usize>,
    /// Kept columns, never 0.
    pub(super) width: usize,
}

impl RowExtents {
    /// The extents of `map`'s rows with a dense inner axis of `inner`.
    pub fn new(map: Arc<TileMap>, inner: usize) -> Self {
        let lens: Vec<usize> = (0..map.rows.ntiles())
            .flat_map(|rt| {
                std::iter::repeat_n(inner * map.kept[rt].width, map.rows.range(rt).len())
            })
            .collect();
        Self {
            offsets: offsets_of(&lens),
            map,
            inner,
        }
    }

    /// Rows.
    pub fn rows(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Length of the dense inner axis.
    pub fn inner(&self) -> usize {
        self.inner
    }

    /// The map the extents come from.
    pub fn map(&self) -> &Arc<TileMap> {
        &self.map
    }

    /// f64 per row if every tile were kept.
    pub fn dense_cols(&self) -> usize {
        self.inner * self.map.cols.len()
    }

    /// Stored f64 of rows `r`.
    pub fn elems(&self, r: Range<usize>) -> usize {
        self.offsets[r.end] - self.offsets[r.start]
    }

    /// Stored f64 of every row.
    pub fn total(&self) -> usize {
        self.elems(0..self.rows())
    }

    /// Stored f64 of the largest panel, in panels of `panel_rows` rows.
    pub fn max_panel_elems(&self, panel_rows: usize) -> usize {
        max_panel_elems(&self.offsets, panel_rows)
    }

    /// The stored parts of rows `r`, one per row tile that keeps anything.
    pub(super) fn segments(&self, r: Range<usize>) -> Vec<Segment> {
        if r.is_empty() || self.inner == 0 {
            return Vec::new();
        }
        let tiles = &self.map.rows;
        (tiles.tile_of(r.start)..=tiles.tile_of(r.end - 1))
            .filter_map(|tile| {
                let t = tiles.range(tile);
                let width = self.map.kept[tile].width;
                (width > 0).then(|| Segment {
                    tile,
                    rows: t.start.max(r.start)..t.end.min(r.end),
                    width,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    /// Bounds that decay away from two diagonals, so rows have several runs.
    fn bounds(n: usize, m: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, m), |(i, j)| {
            let near = |c: f64| (-(i as f64 - j as f64 + c).abs()).exp();
            near(0.0) + 0.5 * near(-(m as f64) / 2.0)
        })
    }

    #[test]
    fn tilings_cover_the_axis_and_aligned_ones_never_split_a_unit() {
        let t = Tiling::uniform(10, 4);
        assert_eq!(t.edges(), &[0, 4, 8, 10]);
        assert_eq!(
            (0..10).map(|i| t.tile_of(i)).collect::<Vec<_>>()[3..9],
            [0, 1, 1, 1, 1, 2]
        );
        assert_eq!(Tiling::uniform(0, 4).ntiles(), 0);
        // Units of 1, 3, 6, 1, 1; the 6 is wider than the tile.
        let a = Tiling::aligned(12, 4, &[0, 1, 4, 10, 11]).unwrap();
        assert_eq!(a.edges(), &[0, 4, 10, 12]);
        assert_eq!(a.scaled(3).edges(), &[0, 12, 30, 36]);
        assert_eq!(Tiling::aligned(0, 4, &[]).unwrap().ntiles(), 0);
        assert!(Tiling::aligned(5, 4, &[1, 3]).is_err());
        assert!(Tiling::aligned(5, 4, &[0, 3, 2]).is_err());
        assert!(Tiling::aligned(5, 4, &[0, 6]).is_err());
    }

    #[test]
    fn a_tile_is_kept_iff_the_element_rule_keeps_something_in_it() {
        let (n, m) = (37, 29);
        let b = bounds(n, m);
        // A value on the cut is dropped, as the element rule drops it.
        let thresh = b[(5, 9)];
        let keeps = |q: f64| q > thresh;
        for width in [1, 4, 7, 64] {
            let (rows, cols) = (Tiling::uniform(n, width), Tiling::uniform(m, width));
            let map =
                TileMap::from_element_bounds(rows.clone(), cols.clone(), b.view(), keeps).unwrap();
            let mut elems = 0;
            for rt in 0..rows.ntiles() {
                let mut packed = 0;
                for run in map.col_runs(rt) {
                    assert_eq!(run.start, packed);
                    packed += run.cols.len();
                }
                assert_eq!(packed, map.kept_cols(rt));
                for ct in 0..cols.ntiles() {
                    let tile = b.slice(s![rows.range(rt), cols.range(ct)]);
                    let max = tile.iter().copied().fold(f64::MIN, f64::max);
                    assert_eq!(map.bound(rt, ct), keeps(max).then_some(max));
                    if keeps(max) {
                        elems += tile.len();
                    }
                }
            }
            assert_eq!(map.kept_elems(), elems);
            // The max-bound constructor agrees for a monotone rule.
            let by_max = TileMap::from_bound(rows.clone(), cols.clone(), keeps, |rt, ct| {
                b.slice(s![rows.range(rt), cols.range(ct)])
                    .iter()
                    .copied()
                    .fold(f64::MIN, f64::max)
            });
            assert_eq!(by_max, map);
            if width == 1 {
                assert_eq!(elems, b.iter().filter(|&&q| keeps(q)).count());
            }
        }
        let bad = TileMap::from_element_bounds(
            Tiling::uniform(3, 1),
            Tiling::uniform(m, 1),
            b.view(),
            keeps,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn extents_follow_the_runs() {
        let rows = Tiling::uniform(5, 2);
        let cols = Tiling::uniform(7, 3);
        // Row tiles keep column tiles {0, 2}, {}, {1}.
        let keep = [[true, false, true], [false; 3], [false, true, false]];
        let map = TileMap::from_tiles(rows, cols, |r, c| keep[r][c].then_some(1.0));
        assert_eq!(map.kept_tiles(0).runs().len(), 2);
        assert_eq!(map.kept_elems(), 2 * 4 + 3);
        let e = RowExtents::new(Arc::new(map), 10);
        assert_eq!((e.rows(), e.dense_cols(), e.total()), (5, 70, 110));
        assert_eq!((e.elems(1..4), e.max_panel_elems(2)), (40, 80));
        let segs = e.segments(1..5);
        assert_eq!(segs.len(), 2);
        assert_eq!((segs[0].rows.clone(), segs[0].width), (1..2, 4));
        assert_eq!((segs[1].rows.clone(), segs[1].tile), (4..5, 2));
    }
}
