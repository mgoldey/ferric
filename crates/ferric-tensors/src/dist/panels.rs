//! A matrix cut into one section per rank.

use crate::store::Panels;
use ferric_core::FerricError;
use ndarray::ArrayView2;

/// A rectangle of a matrix: rows `[rows.0, rows.1)` of columns
/// `[cols.0, cols.1)`, in the indices of the whole matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Section {
    /// First row and one past the last.
    pub rows: (usize, usize),
    /// First column and one past the last.
    pub cols: (usize, usize),
}

impl Section {
    /// The rectangle `rows × cols`.
    pub fn new(rows: (usize, usize), cols: (usize, usize)) -> Self {
        Self { rows, cols }
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.rows.1.saturating_sub(self.rows.0)
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.cols.1.saturating_sub(self.cols.0)
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.nrows() * self.ncols()
    }

    /// Whether it holds no element.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The part inside `other` too.
    pub fn meet(&self, other: &Self) -> Self {
        let cut = |a: (usize, usize), b: (usize, usize)| {
            let lo = a.0.max(b.0);
            (lo, a.1.min(b.1).max(lo))
        };
        Self::new(cut(self.rows, other.rows), cut(self.cols, other.cols))
    }

    /// Whether every element of `other` is in this one.
    pub fn contains(&self, other: &Self) -> bool {
        self.meet(other).len() == other.len()
    }
}

/// The section each rank stores, and the panel height they share. The same
/// value on every rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// One section per rank. They may overlap (columns widened to a BLAS
    /// block, for example).
    pub sections: Vec<Section>,
    /// Rows per panel, counted from each section's first row.
    pub panel_rows: usize,
}

impl Layout {
    /// Rows per panel of rank `rank`'s own store.
    pub fn local_panel_rows(&self, rank: usize) -> usize {
        self.panel_rows.clamp(1, self.sections[rank].nrows().max(1))
    }

    /// Number of panels of rank `rank`'s store.
    pub fn npanels(&self, rank: usize) -> usize {
        self.sections[rank]
            .nrows()
            .div_ceil(self.local_panel_rows(rank))
    }

    /// Panel `k` of rank `rank`'s store, in the indices of the whole matrix.
    pub fn panel(&self, rank: usize, k: usize) -> Section {
        let (all, step) = (self.sections[rank], self.local_panel_rows(rank));
        let r0 = all.rows.0 + k * step;
        Section::new((r0, (r0 + step).min(all.rows.1)), all.cols)
    }
}

/// A distributed matrix: the [`Layout`] and this rank's section, whose panels
/// are in memory, on disk or recomputed.
pub struct DistPanels<'p> {
    pub(super) layout: Layout,
    pub(super) rank: usize,
    pub(super) local: Panels<'p>,
}

impl<'p> DistPanels<'p> {
    /// This rank's part `local` of the matrix `layout` describes.
    pub fn new(layout: Layout, rank: usize, local: Panels<'p>) -> Result<Self, FerricError> {
        let Some(here) = layout.sections.get(rank).copied() else {
            return Err(FerricError::General(format!(
                "distributed panels: rank {rank} of a layout for {} ranks",
                layout.sections.len()
            )));
        };
        let want = (here.nrows(), here.ncols(), layout.local_panel_rows(rank));
        let got = (local.rows(), local.cols(), local.panel_rows());
        if want != got {
            return Err(FerricError::General(format!(
                "distributed panels: rank {rank} stores {got:?} (rows, columns, rows per \
                 panel), its section needs {want:?}"
            )));
        }
        Ok(Self {
            layout,
            rank,
            local,
        })
    }

    /// The sections of all ranks.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// This rank's section.
    pub fn section(&self) -> Section {
        self.layout.sections[self.rank]
    }

    /// This rank's panels.
    pub fn local(&mut self) -> &mut Panels<'p> {
        &mut self.local
    }

    /// This rank's whole section, when it is in memory.
    pub fn as_memory(&self) -> Option<ArrayView2<'_, f64>> {
        self.local.store()?.as_memory()
    }
}
