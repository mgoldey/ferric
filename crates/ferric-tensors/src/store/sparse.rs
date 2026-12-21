//! [`SparsePanels`]: a tensor that stores only the tiles a [`TileMap`] keeps,
//! in memory, on scratch disk, or recomputed per panel.
//!
//! The block-sparse sibling of [`super::Panels`]. Rows are the panel axis;
//! [`RowExtents`] gives the stored part of each row. One panel is one record of
//! a [`RaggedStore`], which supplies the three tiers, the offset table and the
//! read-ahead: a panel that keeps nothing has no record, so on every tier it is
//! never produced, stored or read, and [`SparsePanels::for_each_panel`] skips it.
//!
//! # Layout of a panel
//!
//! For each row tile the panel meets, in order, the dense row-major matrix
//! `(rows · inner) × kept columns`, whose columns are the row tile's runs end to
//! end. A consumer can run one product on that whole matrix
//! ([`PanelRuns::tile_rows`]) or one per run ([`PanelRuns::runs`]). With every
//! tile kept this is the row-major panel [`super::Panels`] holds, bit for bit.

use super::residency::{Residency, Tier};
use super::tile_map::RowExtents;
use super::{RaggedStore, TileMap};
use ferric_core::error::FerricError;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, Axis};
use std::ops::Range;
use std::sync::Arc;

/// The rows of one row tile inside a panel, over all its kept columns.
#[derive(Debug)]
pub struct TileRows<V> {
    /// The row tile; its columns are [`TileMap::col_runs`] of it, end to end.
    pub tile: usize,
    /// The rows, global.
    pub rows: Range<usize>,
    /// `(rows · inner) × kept columns`.
    pub data: V,
}

/// One run of kept columns of one row tile inside a panel.
#[derive(Debug)]
pub struct ColumnRun<V> {
    /// The rows, global.
    pub rows: Range<usize>,
    /// The columns, global.
    pub cols: Range<usize>,
    /// `(rows · inner) × cols`.
    pub data: V,
}

/// The stored part of one panel, to read.
#[derive(Clone, Debug)]
pub struct PanelRuns<'a> {
    ext: &'a RowExtents,
    rows: Range<usize>,
    data: &'a [f64],
}

/// The stored part of one panel, to fill. It arrives zeroed.
#[derive(Debug)]
pub struct PanelRunsMut<'a> {
    ext: &'a RowExtents,
    rows: Range<usize>,
    data: &'a mut [f64],
}

const SEGMENT: &str = "a panel record holds exactly its segments";

impl<'a> PanelRuns<'a> {
    /// The panel's rows, global.
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The map that says which columns are stored.
    pub fn map(&self) -> &'a TileMap {
        self.ext.map()
    }

    /// The stored elements in layout order.
    pub fn packed(&self) -> &'a [f64] {
        self.data
    }

    /// The panel by row tile, tiles that keep nothing left out.
    pub fn tile_rows(&self) -> Vec<TileRows<ArrayView2<'a, f64>>> {
        let mut rest = self.data;
        self.ext
            .segments(self.rows.clone())
            .into_iter()
            .map(|g| {
                let n = g.rows.len() * self.ext.inner();
                let (head, tail) = rest.split_at(n * g.width);
                rest = tail;
                TileRows {
                    tile: g.tile,
                    rows: g.rows,
                    data: ArrayView2::from_shape((n, g.width), head).expect(SEGMENT),
                }
            })
            .collect()
    }

    /// The panel by column run, ascending within each row tile.
    pub fn runs(&self) -> Vec<ColumnRun<ArrayView2<'a, f64>>> {
        let map = self.map();
        let mut out = Vec::new();
        for t in self.tile_rows() {
            let mut rest = t.data;
            for run in map.col_runs(t.tile) {
                let (data, tail) = rest.split_at(Axis(1), run.cols.len());
                rest = tail;
                out.push(ColumnRun {
                    rows: t.rows.clone(),
                    cols: run.cols.clone(),
                    data,
                });
            }
        }
        out
    }
}

impl<'a> PanelRunsMut<'a> {
    /// The panel's rows, global.
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The map that says which columns are stored.
    pub fn map(&self) -> &'a TileMap {
        self.ext.map()
    }

    /// The panel by row tile, tiles that keep nothing left out.
    pub fn into_tile_rows(self) -> Vec<TileRows<ArrayViewMut2<'a, f64>>> {
        let inner = self.ext.inner();
        let mut rest = self.data;
        self.ext
            .segments(self.rows)
            .into_iter()
            .map(|g| {
                let n = g.rows.len() * inner;
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(n * g.width);
                rest = tail;
                TileRows {
                    tile: g.tile,
                    rows: g.rows,
                    data: ArrayViewMut2::from_shape((n, g.width), head).expect(SEGMENT),
                }
            })
            .collect()
    }

    /// The panel by column run, ascending within each row tile. The views are
    /// disjoint, so they can be filled in parallel.
    pub fn into_runs(self) -> Vec<ColumnRun<ArrayViewMut2<'a, f64>>> {
        let map = self.map();
        let mut out = Vec::new();
        for t in self.into_tile_rows() {
            let mut rest = t.data;
            for run in map.col_runs(t.tile) {
                let (data, tail) = rest.split_at(Axis(1), run.cols.len());
                rest = tail;
                out.push(ColumnRun {
                    rows: t.rows.clone(),
                    cols: run.cols.clone(),
                    data,
                });
            }
        }
        out
    }
}

/// Which panels have a record, and the rows of each.
#[derive(Clone)]
struct Records {
    ext: Arc<RowExtents>,
    panel_rows: usize,
    /// The panels that keep something, ascending; record `s` is `panels[s]`.
    panels: Vec<usize>,
}

impl Records {
    fn new(ext: Arc<RowExtents>, panel_rows: usize) -> Self {
        let mut r = Self {
            panel_rows: panel_rows.clamp(1, ext.rows().max(1)),
            ext,
            panels: Vec::new(),
        };
        r.panels = (0..r.npanels())
            .filter(|&k| r.ext.elems(r.rows_of(k)) > 0)
            .collect();
        r
    }

    fn npanels(&self) -> usize {
        self.ext.rows().div_ceil(self.panel_rows)
    }

    fn rows_of(&self, panel: usize) -> Range<usize> {
        let r0 = panel * self.panel_rows;
        r0..(r0 + self.panel_rows).min(self.ext.rows())
    }

    fn lens(&self) -> Vec<usize> {
        self.panels
            .iter()
            .map(|&k| self.ext.elems(self.rows_of(k)))
            .collect()
    }

    fn view<'a>(&'a self, panel: usize, data: &'a [f64]) -> PanelRuns<'a> {
        PanelRuns {
            ext: &self.ext,
            rows: self.rows_of(panel),
            data,
        }
    }

    fn view_mut<'a>(&'a self, record: usize, data: &'a mut [f64]) -> PanelRunsMut<'a> {
        PanelRunsMut {
            ext: &self.ext,
            rows: self.rows_of(self.panels[record]),
            data,
        }
    }
}

/// A block-sparse tensor read in panels of rows. Plan it with
/// [`super::StoreWant::sparse`] and build it at the tier
/// [`super::decide_all`] returns.
pub struct SparsePanels<'p> {
    records: Records,
    store: RaggedStore<'p>,
}

impl<'p> SparsePanels<'p> {
    /// The tensor at the decided tier. `produce` fills the runs of one panel: it
    /// is called once per kept panel now in memory or on disk, and on every read
    /// when recomputed. It must be deterministic, and it still applies the
    /// element rule inside a kept tile.
    pub fn build(
        ext: Arc<RowExtents>,
        what: &str,
        r: &Residency,
        produce: impl Fn(PanelRunsMut<'_>) -> Result<(), FerricError> + Send + Sync + 'p,
    ) -> Result<Self, FerricError> {
        let records = Records::new(ext, r.panel_rows);
        let of = records.clone();
        let store = RaggedStore::build(&records.lens(), 1, what, r.tier, move |k, out| {
            produce(of.view_mut(k, out))
        })?;
        Ok(Self { records, store })
    }

    /// [`build`](Self::build) in memory or on disk from a producer that is only
    /// borrowed and may change state (one that walks a streamed source). Refuses
    /// [`Tier::Recompute`], which must keep its producer.
    pub fn fill(
        ext: Arc<RowExtents>,
        what: &str,
        r: &Residency,
        mut produce: impl FnMut(PanelRunsMut<'_>) -> Result<(), FerricError>,
    ) -> Result<Self, FerricError> {
        let records = Records::new(ext, r.panel_rows);
        let store = RaggedStore::fill(&records.lens(), 1, what, r.tier, |k, out| {
            produce(records.view_mut(k, out))
        })?;
        Ok(Self { records, store })
    }

    /// The stored part of each row.
    pub fn extents(&self) -> &Arc<RowExtents> {
        &self.records.ext
    }

    /// Rows per panel.
    pub fn panel_rows(&self) -> usize {
        self.records.panel_rows
    }

    /// Number of panels, the empty ones included.
    pub fn npanels(&self) -> usize {
        self.records.npanels()
    }

    /// The panels that keep something, ascending: the ones produced and read.
    pub fn kept_panels(&self) -> &[usize] {
        &self.records.panels
    }

    /// Where the tensor lives.
    pub fn tier(&self) -> Tier {
        self.store.tier()
    }

    /// `f` on panel `k` (random access). A panel that keeps nothing gives a view
    /// with no runs, without a read. `buf` is reused across calls.
    pub fn with_panel<R>(
        &self,
        k: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(PanelRuns<'_>) -> R,
    ) -> Result<R, FerricError> {
        if k >= self.npanels() {
            return Err(FerricError::General(format!(
                "{}: panel {k} out of range ({} panels)",
                self.store.what(),
                self.npanels()
            )));
        }
        match self.records.panels.binary_search(&k) {
            Ok(s) => self.store.with_row(s, buf, |v| f(self.records.view(k, v))),
            Err(_) => Ok(f(self.records.view(k, &[]))),
        }
    }

    /// `f` on every panel that keeps something, in order: zero-copy in memory,
    /// read ahead on disk, regenerated when recomputed.
    pub fn for_each_panel(
        &self,
        mut f: impl FnMut(PanelRuns<'_>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        self.store
            .for_each_panel(|s, _, v| f(self.records.view(self.records.panels[s], v)))
    }

    /// The whole tensor, `rows × (inner · columns)`, dropped tiles zero (tests
    /// and small prototypes: it allocates the dense size).
    pub fn to_dense(&self) -> Result<Array2<f64>, FerricError> {
        let ext = &self.records.ext;
        let (inner, cols) = (ext.inner(), ext.map().cols().len());
        let mut out = Array2::zeros((ext.rows(), ext.dense_cols()));
        self.for_each_panel(|p| {
            for run in p.runs() {
                for (k, row) in run.data.rows().into_iter().enumerate() {
                    let at = (k % inner) * cols;
                    out.slice_mut(s![
                        run.rows.start + k / inner,
                        at + run.cols.start..at + run.cols.end
                    ])
                    .assign(&row);
                }
            }
            Ok(())
        })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::residency::{decide_all_with, StoragePolicy, StoreWant};
    use crate::store::{Panels, Tiling};
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];
    const ROWS: usize = 23;
    const COLS: usize = 19;
    const INNER: usize = 3;
    const PANEL: usize = 5;

    fn res(tier: Tier) -> Residency {
        Residency {
            tier,
            panel_rows: PANEL,
        }
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Element bound: near the diagonal, plus a far second run; rows 8..16 keep
    /// nothing, so panel 2 (rows 10..15) is empty.
    fn bound(r: usize, c: usize) -> f64 {
        if (8..16).contains(&r) {
            return 0.0;
        }
        let d = |x: usize| (-(r as f64 / 2.0 - x as f64).abs()).exp();
        d(c) + 0.3 * d((c + 9) % COLS)
    }

    fn keeps(q: f64) -> bool {
        q > 0.05
    }

    /// The tensor under the element rule: a dropped element is zero.
    fn value(r: usize, k: usize, c: usize) -> f64 {
        if keeps(bound(r, c)) {
            ((r * 97 + k * 31 + c) as f64 * 0.37).sin()
        } else {
            0.0
        }
    }

    fn fill(p: PanelRunsMut<'_>) -> Result<(), FerricError> {
        for mut run in p.into_runs() {
            for ((i, j), x) in run.data.indexed_iter_mut() {
                assert_eq!(x.to_bits(), 0, "runs arrive zeroed");
                *x = value(run.rows.start + i / INNER, i % INNER, run.cols.start + j);
            }
        }
        Ok(())
    }

    fn sparse_extents(width: usize) -> Arc<RowExtents> {
        let b = Array2::from_shape_fn((ROWS, COLS), |(r, c)| bound(r, c));
        let map = TileMap::from_element_bounds(
            Tiling::uniform(ROWS, width),
            Tiling::uniform(COLS, width),
            b.view(),
            keeps,
        )
        .unwrap();
        Arc::new(RowExtents::new(Arc::new(map), INNER))
    }

    #[test]
    fn a_dense_map_gives_the_layout_and_bits_of_panels() {
        let map = TileMap::dense(Tiling::uniform(ROWS, 4), Tiling::uniform(COLS, 4));
        let ext = Arc::new(RowExtents::new(Arc::new(map), INNER));
        for tier in TIERS {
            let mut plain = Panels::build(ROWS, INNER * COLS, "dense", &res(tier), |r0, mut p| {
                for ((i, j), x) in p.indexed_iter_mut() {
                    *x = value(r0 + i, j / COLS, j % COLS);
                }
                Ok(())
            })
            .unwrap();
            let mut want = Vec::new();
            plain
                .for_each_panel(|r0, p| {
                    want.push((r0, bits(p.as_slice().unwrap())));
                    Ok(())
                })
                .unwrap();
            let sparse = SparsePanels::build(ext.clone(), "tiled", &res(tier), fill).unwrap();
            let mut got = Vec::new();
            sparse
                .for_each_panel(|p| {
                    got.push((p.rows().start, bits(p.packed())));
                    Ok(())
                })
                .unwrap();
            assert_eq!(got, want, "{tier:?}");
        }
    }

    #[test]
    fn every_tier_gives_the_same_bits_and_empty_panels_are_never_touched() {
        let ext = sparse_extents(2);
        let mut seen = Vec::new();
        for tier in TIERS {
            let calls = AtomicUsize::new(0);
            let s = SparsePanels::build(ext.clone(), "tiled", &res(tier), |p| {
                calls.fetch_add(1, Ordering::Relaxed);
                assert_ne!(p.rows().start, 10, "the empty panel is never produced");
                fill(p)
            })
            .unwrap();
            assert_eq!((s.tier(), s.npanels()), (tier, 5));
            assert_eq!(s.kept_panels(), &[0, 1, 3, 4]);
            // The empty panel has no record in the backing store.
            assert_eq!((s.store.rows(), s.store.total()), (4, ext.total()));
            let built = if tier == Tier::Recompute { 0 } else { 4 };
            assert_eq!(calls.load(Ordering::Relaxed), built);
            let mut streamed = Vec::new();
            s.for_each_panel(|p| {
                streamed.push((p.rows(), bits(p.packed())));
                Ok(())
            })
            .unwrap();
            let reads = if tier == Tier::Recompute { 4 } else { 0 };
            assert_eq!(calls.load(Ordering::Relaxed), built + reads);
            let mut buf = Vec::new();
            for (rows, want) in &streamed {
                let k = rows.start / PANEL;
                let got = s.with_panel(k, &mut buf, |p| bits(p.packed())).unwrap();
                assert_eq!(&got, want);
            }
            let before = calls.load(Ordering::Relaxed);
            let empty = s
                .with_panel(2, &mut buf, |p| (p.rows(), p.runs().len()))
                .unwrap();
            assert_eq!(empty, (10..15, 0));
            assert_eq!(calls.load(Ordering::Relaxed), before);
            assert!(s.with_panel(5, &mut buf, |_| ()).is_err());
            seen.push(streamed);
        }
        assert!(seen.iter().all(|x| *x == seen[0]));
    }

    #[test]
    fn the_tensor_does_not_depend_on_the_tile_width() {
        let want =
            Array2::from_shape_fn((ROWS, INNER * COLS), |(r, j)| value(r, j / COLS, j % COLS));
        let mut totals = Vec::new();
        for width in [1, 2, 5, 100] {
            let ext = sparse_extents(width);
            totals.push(ext.total());
            let s = SparsePanels::fill(ext, "tiled", &res(Tier::Memory), fill).unwrap();
            assert_eq!(s.to_dense().unwrap(), want, "width {width}");
        }
        // One tile per element stores exactly what the element rule keeps.
        let kept = (0..ROWS)
            .flat_map(|r| (0..COLS).map(move |c| (r, c)))
            .filter(|&(r, c)| keeps(bound(r, c)))
            .count();
        assert_eq!(totals[0], INNER * kept);
        assert_eq!(totals[3], ROWS * COLS * INNER);
        assert!(totals[0] < totals[3]);
    }

    #[test]
    fn tile_rows_are_the_runs_end_to_end() {
        let s = SparsePanels::fill(sparse_extents(2), "tiled", &res(Tier::Memory), fill).unwrap();
        let mut several = false;
        s.for_each_panel(|p| {
            let runs = p.runs();
            let mut at = 0;
            for t in p.tile_rows() {
                let mine = p.map().col_runs(t.tile);
                several |= mine.len() > 1;
                for (r, run) in mine.iter().zip(&runs[at..]) {
                    assert_eq!((&run.rows, &run.cols), (&t.rows, &r.cols));
                    let part = t.data.slice(s![.., r.start..r.start + r.cols.len()]);
                    assert_eq!(part, run.data);
                }
                at += mine.len();
            }
            assert_eq!(at, runs.len());
            Ok(())
        })
        .unwrap();
        assert!(several, "some row tile must have more than one run");
    }

    #[test]
    fn decide_all_charges_what_is_stored() {
        let ext = sparse_extents(2);
        let (total, panel) = (ext.total(), ext.max_panel_elems(PANEL));
        assert!(2 * panel < total && total < ROWS * COLS * INNER);
        let w = StoreWant::sparse("tiled", ext, PANEL).recomputable();
        for (policy, tier, elems) in [
            (StoragePolicy::Memory, Tier::Memory, total),
            (StoragePolicy::Disk, Tier::Disk, 2 * panel),
            (StoragePolicy::Recompute, Tier::Recompute, panel),
        ] {
            let mut p = MemoryPlan::with_budget_bytes(1 << 30, "test");
            p.reserve("fixed", 10, Lifetime::Resident);
            let r = decide_all_with(
                &mut p,
                std::slice::from_ref(&w),
                policy,
                None,
                &mut |_, _| {},
            )
            .unwrap();
            assert_eq!(r[0], res(tier));
            assert_eq!(p.peak_bytes(), 8 * (10 + elems));
        }
        // A budget the stored part fits and the dense tensor does not.
        let mut p = MemoryPlan::with_budget_bytes(8 * (total + 10), "test");
        let r = decide_all_with(
            &mut p,
            std::slice::from_ref(&w),
            StoragePolicy::Auto,
            None,
            &mut |_, _| panic!("nothing moves"),
        )
        .unwrap();
        assert_eq!(r[0].tier, Tier::Memory);
    }

    #[test]
    fn errors_propagate_and_fill_refuses_recompute() {
        for tier in TIERS {
            let built = SparsePanels::build(sparse_extents(2), "tiled", &res(tier), |p| {
                if p.rows().start >= 15 {
                    Err(FerricError::General("boom".into()))
                } else {
                    fill(p)
                }
            });
            let err = match built {
                Err(e) => e,
                Ok(s) => s.for_each_panel(|_| Ok(())).unwrap_err(),
            };
            assert!(err.to_string().contains("boom"), "{tier:?}: {err}");
        }
        let r = SparsePanels::fill(sparse_extents(2), "tiled", &res(Tier::Recompute), fill);
        assert!(r.is_err());
    }
}
