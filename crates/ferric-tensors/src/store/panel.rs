//! [`PanelStore`]: a `rows × cols` row-major f64 matrix held in memory or in a
//! scratch file, read and updated in panels of whole rows.
//!
//! The row axis is the axis the consumer loops over (an occupied index, a virtual
//! index, an (i,j) pair, a history slot, ...); callers lay higher-rank tensors out
//! so that holds. Methods see only panels, so the same consumer code runs on both
//! tiers, and a panel read from disk is byte-identical to the in-memory one.

use super::residency::{Residency, Tier};
use super::slab_file::{Chunk, SlabFile};
use super::stream::{stream_panels, Lane};
use ferric_core::error::FerricError;
use ndarray::{ArrayView2, ArrayViewMut2};

#[derive(Debug)]
enum Backend {
    Memory(Vec<f64>),
    Disk(SlabFile),
}

/// A dense row-major matrix in memory or on scratch disk.
#[derive(Debug)]
pub struct PanelStore {
    rows: usize,
    cols: usize,
    panel_rows: usize,
    what: String,
    backend: Backend,
}

/// Whole rows of a tensor, wherever they came from.
#[derive(Debug)]
pub enum Rows<'s> {
    /// In a store's memory.
    Memory(&'s [f64]),
    /// Read from disk.
    Read(Chunk),
    /// Recomputed.
    Made(Vec<f64>),
}

impl Rows<'_> {
    /// The rows, row-major.
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Rows::Memory(s) => s,
            Rows::Read(c) => c.rows(),
            Rows::Made(v) => v,
        }
    }
}

pub(crate) fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("panel shape: {e}"))
}

impl PanelStore {
    /// A zeroed store at the decided tier.
    pub fn new(rows: usize, cols: usize, what: &str, r: &Residency) -> Result<Self, FerricError> {
        let backend = match r.tier {
            Tier::Memory => Backend::Memory(ferric_core::memory::vec_zeros_huge_paged(rows * cols)),
            Tier::Disk => Backend::Disk(SlabFile::create(rows, cols, what)?),
            Tier::Recompute => {
                return Err(FerricError::General(format!(
                    "{what}: a recomputed tensor has no store; build it with \
                     `store::Panels::build`, which calls its producer per panel"
                )))
            }
        };
        super::trace::note(what, r.tier, rows, r.panel_rows);
        Ok(Self {
            rows,
            cols,
            panel_rows: r.panel_rows.clamp(1, rows.max(1)),
            what: what.to_string(),
            backend,
        })
    }

    /// An in-memory store wrapping `data` (`rows × cols`, row-major).
    pub fn from_vec(
        rows: usize,
        cols: usize,
        panel_rows: usize,
        what: &str,
        data: Vec<f64>,
    ) -> Result<Self, FerricError> {
        if data.len() != rows * cols {
            return Err(FerricError::General(format!(
                "{what}: {} f64 for a {rows}×{cols} store",
                data.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            panel_rows: panel_rows.clamp(1, rows.max(1)),
            what: what.to_string(),
            backend: Backend::Memory(data),
        })
    }

    /// Rows (panel axis).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// f64 per row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Rows per panel in [`for_each_panel`](Self::for_each_panel).
    pub fn panel_rows(&self) -> usize {
        self.panel_rows
    }

    /// Where it lives.
    pub fn tier(&self) -> Tier {
        match self.backend {
            Backend::Memory(_) => Tier::Memory,
            Backend::Disk(_) => Tier::Disk,
        }
    }

    /// The label used in messages and the plan.
    pub fn what(&self) -> &str {
        &self.what
    }

    fn check(&self, r0: usize, n: usize) -> Result<(), FerricError> {
        if r0 + n > self.rows {
            return Err(FerricError::General(format!(
                "{}: rows {r0}..{} of {}",
                self.what,
                r0 + n,
                self.rows
            )));
        }
        Ok(())
    }

    /// The whole matrix, when in memory. A fast path only: a consumer must also
    /// work through the panel API, which is what runs on disk.
    pub fn as_memory(&self) -> Option<ArrayView2<'_, f64>> {
        match &self.backend {
            Backend::Memory(v) => ArrayView2::from_shape((self.rows, self.cols), v).ok(),
            Backend::Disk(_) => None,
        }
    }

    /// [`as_memory`](Self::as_memory), to write in place.
    pub fn as_memory_mut(&mut self) -> Option<ArrayViewMut2<'_, f64>> {
        match &mut self.backend {
            Backend::Memory(v) => ArrayViewMut2::from_shape((self.rows, self.cols), v).ok(),
            Backend::Disk(_) => None,
        }
    }

    /// Rows `[r0, r0+n)` to hold on to: borrowed in memory, read into their own
    /// buffer (and no second one) on disk.
    pub fn load(&self, r0: usize, n: usize) -> Result<Rows<'_>, FerricError> {
        self.check(r0, n)?;
        match &self.backend {
            Backend::Memory(v) => Ok(Rows::Memory(&v[r0 * self.cols..(r0 + n) * self.cols])),
            Backend::Disk(f) => Ok(Rows::Read(f.read_block(r0, n)?)),
        }
    }

    /// The element ranges of the row ranges `panels`.
    fn spans(&self, panels: &[(usize, usize)]) -> Result<Vec<(usize, usize)>, FerricError> {
        let span = |&(r0, r1): &(usize, usize)| {
            self.check(r0, r1.saturating_sub(r0))?;
            Ok((r0 * self.cols, r1.saturating_sub(r0) * self.cols))
        };
        panels.iter().map(span).collect()
    }

    /// The panels of [`for_each_panel`](Self::for_each_panel), `(r0, r1)`.
    fn panels(&self) -> Vec<(usize, usize)> {
        let step = self.panel_rows;
        let r0 = (0..self.rows).step_by(step);
        r0.map(|r0| (r0, (r0 + step).min(self.rows))).collect()
    }

    /// The rows `(r0, r1)` of each of `panels`, to read in a pass
    /// ([`stream_panels`]) beside other tensors.
    pub fn read_lane(&self, panels: &[(usize, usize)]) -> Result<Lane<'_>, FerricError> {
        let spans = self.spans(panels)?;
        Ok(match &self.backend {
            Backend::Memory(v) => Lane::memory(v, spans),
            Backend::Disk(f) => Lane::read(f, spans),
        })
    }

    /// The rows `(r0, r1)` of each of `panels`, which are disjoint, to update in a
    /// pass, or without `keep` to overwrite whole.
    pub fn write_lane(
        &mut self,
        panels: &[(usize, usize)],
        keep: bool,
    ) -> Result<Lane<'_>, FerricError> {
        let spans = self.spans(panels)?;
        Ok(match &mut self.backend {
            Backend::Memory(v) => Lane::memory_mut(v, spans),
            Backend::Disk(f) => Lane::write(f, keep, spans),
        })
    }

    /// Write whole rows starting at `r0`. On disk, rows that fit one of the two
    /// panels the store is charged are written by a helper thread while the
    /// caller goes on ([`SlabFile::write_behind`]); an error may then come from
    /// the next call, at the latest from [`finish_writes`](Self::finish_writes).
    pub fn write_rows(&mut self, r0: usize, data: &[f64]) -> Result<(), FerricError> {
        let n = data.len().checked_div(self.cols).unwrap_or(0);
        if n * self.cols != data.len() {
            return Err(FerricError::General(format!(
                "{}: {} f64 is not whole rows of {}",
                self.what,
                data.len(),
                self.cols
            )));
        }
        self.check(r0, n)?;
        match &mut self.backend {
            Backend::Memory(v) => {
                v[r0 * self.cols..(r0 + n) * self.cols].copy_from_slice(data);
                Ok(())
            }
            Backend::Disk(f) => {
                let spare = (self.panel_rows * self.cols).min(self.rows * self.cols / 2);
                if data.len() <= spare {
                    f.write_behind(r0, data)
                } else {
                    f.write_rows(r0, data)
                }
            }
        }
    }

    /// Mark the end of a write phase (flushes and drops the page cache on disk; a
    /// no-op in memory).
    ///
    /// # Errors
    ///
    /// A write to disk failed, now or before: some of the rows are lost.
    pub fn finish_writes(&mut self) -> Result<(), FerricError> {
        match &mut self.backend {
            Backend::Disk(f) => f.finish_writes(),
            _ => Ok(()),
        }
    }

    /// Copy rows `[r0, r0 + out.len()/cols)` into `out`.
    pub fn read_rows(&self, r0: usize, out: &mut [f64]) -> Result<(), FerricError> {
        let n = out.len().checked_div(self.cols).unwrap_or(0);
        self.check(r0, n)?;
        match &self.backend {
            Backend::Memory(v) => {
                out.copy_from_slice(&v[r0 * self.cols..(r0 + n) * self.cols]);
                Ok(())
            }
            Backend::Disk(f) => f.read_rows(r0, out),
        }
    }

    /// [`read_rows`](Self::read_rows) of rows finished before a write failed
    /// ([`SlabFile::read_finished_rows`]).
    pub(super) fn read_finished_rows(&self, r0: usize, out: &mut [f64]) -> Result<(), FerricError> {
        match &self.backend {
            Backend::Memory(_) => self.read_rows(r0, out),
            Backend::Disk(f) => f.read_finished_rows(r0, out),
        }
    }

    /// `f` on a view of rows `[r0, r0+n)`: zero-copy in memory, read into `buf`
    /// (resized as needed, reusable across calls) on disk.
    pub fn with_rows<R>(
        &self,
        r0: usize,
        n: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(ArrayView2<'_, f64>) -> R,
    ) -> Result<R, FerricError> {
        self.check(r0, n)?;
        match &self.backend {
            Backend::Memory(v) => {
                let s = &v[r0 * self.cols..(r0 + n) * self.cols];
                Ok(f(
                    ArrayView2::from_shape((n, self.cols), s).map_err(shape_err)?
                ))
            }
            Backend::Disk(file) => {
                let rows = file.read_into(r0, n, buf)?;
                Ok(f(
                    ArrayView2::from_shape((n, self.cols), rows).map_err(shape_err)?
                ))
            }
        }
    }

    /// Read-modify-write of rows `[r0, r0+n)`: in place in memory; read into
    /// `buf`, modified, and written back on disk.
    pub fn update_rows(
        &mut self,
        r0: usize,
        n: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(ArrayViewMut2<'_, f64>),
    ) -> Result<(), FerricError> {
        self.check(r0, n)?;
        let cols = self.cols;
        match &mut self.backend {
            Backend::Memory(v) => {
                let s = &mut v[r0 * cols..(r0 + n) * cols];
                f(ArrayViewMut2::from_shape((n, cols), s).map_err(shape_err)?);
                Ok(())
            }
            Backend::Disk(file) => {
                let rows = file.read_into(r0, n, buf)?;
                f(ArrayViewMut2::from_shape((n, cols), &mut *rows).map_err(shape_err)?);
                file.write_rows(r0, rows)
            }
        }
    }

    /// `f(r0, panel)` for every panel of [`panel_rows`](Self::panel_rows) rows, in
    /// order; on disk the next panel is read while `f` works on this one.
    pub fn for_each_panel(
        &self,
        mut f: impl FnMut(usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (cols, panels) = (self.cols, self.panels());
        stream_panels(vec![self.read_lane(&panels)?], true, |k, rows, _| {
            let (r0, r1) = panels[k];
            f(
                r0,
                ArrayView2::from_shape((r1 - r0, cols), rows[0]).map_err(shape_err)?,
            )
        })
    }

    /// `f(r0, panel)` with write-back, for every panel in order: one pass over the
    /// file, the panel before `f`'s being written and the next one read meanwhile.
    pub fn for_each_panel_mut(
        &mut self,
        mut f: impl FnMut(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        self.sweep_mut(true, &mut f)
    }

    /// `f(r0, panel)` fills every panel in order; it finds arbitrary values and
    /// must overwrite them all. On disk a panel is written while `f` fills the
    /// next one.
    pub fn fill_panels(
        &mut self,
        mut f: impl FnMut(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        self.sweep_mut(false, &mut f)
    }

    fn sweep_mut(
        &mut self,
        keep: bool,
        f: &mut dyn FnMut(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (cols, panels) = (self.cols, self.panels());
        stream_panels(vec![self.write_lane(&panels, keep)?], true, |k, _, rows| {
            let (r0, r1) = panels[k];
            let rows = &mut *rows[0];
            f(
                r0,
                ArrayViewMut2::from_shape((r1 - r0, cols), rows).map_err(shape_err)?,
            )
        })
    }

    /// The whole matrix as an owned row-major `Vec` (reads it all from disk).
    pub fn to_vec(&self) -> Result<Vec<f64>, FerricError> {
        match &self.backend {
            Backend::Memory(v) => Ok(v.clone()),
            Backend::Disk(file) => {
                let mut out = vec![0.0; self.rows * self.cols];
                file.read_rows(0, &mut out)?;
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn both(rows: usize, cols: usize, panel: usize) -> [PanelStore; 2] {
        [Tier::Memory, Tier::Disk].map(|tier| {
            PanelStore::new(
                rows,
                cols,
                "test store",
                &Residency {
                    tier,
                    panel_rows: panel,
                },
            )
            .unwrap()
        })
    }

    #[test]
    fn tiers_hold_identical_bits_through_every_access_path() {
        let (rows, cols) = (23, 17);
        let data: Vec<f64> = (0..rows * cols).map(|x| (x as f64 * 0.37).cos()).collect();
        let mut out = Vec::new();
        for mut s in both(rows, cols, 5) {
            s.write_rows(0, &data[..9 * cols]).unwrap();
            s.write_rows(9, &data[9 * cols..]).unwrap();
            s.finish_writes().unwrap();
            // The same operations on the same bits must give the same bits on
            // either tier.
            let mut buf = Vec::new();
            s.update_rows(4, 7, &mut buf, |mut p| p *= 3.0).unwrap();
            s.for_each_panel_mut(|r0, mut p| {
                p += r0 as f64;
                Ok(())
            })
            .unwrap();
            let mut sums = Vec::new();
            s.for_each_panel(|r0, p| {
                sums.push((r0, p.sum().to_bits()));
                Ok(())
            })
            .unwrap();
            let mid = s.with_rows(2, 3, &mut buf, |p| p.to_owned()).unwrap();
            out.push((s.to_vec().unwrap(), sums, mid));
        }
        assert_eq!(out[0], out[1]);
        assert_eq!(out[0].1.len(), 5); // 23 rows in panels of 5
    }

    #[test]
    fn consumer_errors_propagate_on_both_tiers() {
        for mut s in both(6, 2, 2) {
            let e = s.for_each_panel(|r0, _| {
                if r0 == 2 {
                    Err(FerricError::General("halt".into()))
                } else {
                    Ok(())
                }
            });
            assert!(format!("{e:?}").contains("halt"));
            let e = s.for_each_panel_mut(|r0, _| {
                if r0 == 4 {
                    Err(FerricError::General("halt".into()))
                } else {
                    Ok(())
                }
            });
            assert!(format!("{e:?}").contains("halt"));
        }
    }
}
