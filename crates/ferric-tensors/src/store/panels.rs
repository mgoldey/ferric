//! One tensor, four access paths: in memory, on disk, streamed from disk, or
//! streamed recomputed, behind one interface.
//!
//! A consumer gives [`Panels::build`] a producer that fills the rows of one
//! panel, and the [`Residency`] that [`super::decide_all`] chose. At
//! [`Tier::Memory`] and [`Tier::Disk`] the producer runs once per panel at
//! build time and the panels are stored ([`PanelStore`]); at
//! [`Tier::Recompute`] nothing is stored and the producer runs again each
//! time a panel is read. Reads are by whole panels
//! ([`for_each_panel`](Panels::for_each_panel) streams them in order, with
//! read-ahead on disk; [`with_panel`](Panels::with_panel) gives random access
//! to one), so the producer is always called on the same row ranges and the
//! bits are the same on every tier.
//!
//! The producer must be deterministic: the same panel gives the same bits
//! every time it is called (true of integral and transform kernels whose
//! widths follow the shape and budget, never the thread count).

use super::panel::shape_err;
use super::{PanelStore, Residency, Rows, Tier};
use ferric_core::error::FerricError;
use ndarray::{ArrayView2, ArrayViewMut2};

/// Fills rows `[r0, r0 + panel.nrows())` of the tensor into `panel`.
pub type Producer<'p> =
    Box<dyn FnMut(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError> + 'p>;

enum Kind<'p> {
    Stored(PanelStore),
    /// A store owned elsewhere (for example by a struct that also owns what a
    /// recomputing producer would borrow), read through the panel API.
    Borrowed(&'p PanelStore),
    Recompute {
        produce: Producer<'p>,
        buf: Vec<f64>,
    },
}

/// A `rows × cols` tensor stored in memory, on disk, or recomputed per panel.
pub struct Panels<'p> {
    rows: usize,
    cols: usize,
    panel_rows: usize,
    kind: Kind<'p>,
}

impl<'p> Panels<'p> {
    /// The tensor at the decided tier, from `produce` (see the module notes).
    pub fn build(
        rows: usize,
        cols: usize,
        what: &str,
        r: &Residency,
        mut produce: impl FnMut(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError> + 'p,
    ) -> Result<Self, FerricError> {
        let panel_rows = r.panel_rows.clamp(1, rows.max(1));
        let kind = match r.tier {
            Tier::Recompute => {
                super::trace::note(what, r.tier, rows, panel_rows);
                Kind::Recompute {
                    produce: Box::new(produce),
                    buf: Vec::new(),
                }
            }
            Tier::Memory => {
                let mut store = PanelStore::new(rows, cols, what, r)?;
                // In memory the panels are produced in place.
                store.for_each_panel_mut(|r0, p| produce(r0, p))?;
                Kind::Stored(store)
            }
            Tier::Disk => {
                let mut store = PanelStore::new(rows, cols, what, r)?;
                let mut buf = vec![0.0; panel_rows.min(rows) * cols];
                let mut r0 = 0;
                while r0 < rows {
                    let n = panel_rows.min(rows - r0);
                    let s = &mut buf[..n * cols];
                    s.fill(0.0);
                    produce(
                        r0,
                        ArrayViewMut2::from_shape((n, cols), &mut *s).map_err(shape_err)?,
                    )?;
                    store.write_rows(r0, s)?;
                    r0 += n;
                }
                store.finish_writes();
                Kind::Stored(store)
            }
        };
        Ok(Panels {
            rows,
            cols,
            panel_rows,
            kind,
        })
    }

    /// An already-filled store (memory or disk) read through the panel API:
    /// for a producer that fills several tensors in one sweep, or whose
    /// output already is the in-memory store (no copy).
    pub fn stored(store: PanelStore) -> Self {
        Panels {
            rows: store.rows(),
            cols: store.cols(),
            panel_rows: store.panel_rows(),
            kind: Kind::Stored(store),
        }
    }

    /// A store owned elsewhere, read through the panel API (no copy).
    pub fn view(store: &'p PanelStore) -> Self {
        Panels {
            rows: store.rows(),
            cols: store.cols(),
            panel_rows: store.panel_rows(),
            kind: Kind::Borrowed(store),
        }
    }

    /// The owned backing store (memory or disk), to keep beside what a
    /// [`Tier::Recompute`] producer would borrow; `None` when recomputed or
    /// borrowed.
    pub fn into_store(self) -> Option<PanelStore> {
        match self.kind {
            Kind::Stored(s) => Some(s),
            _ => None,
        }
    }

    /// Rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// f64 per row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Rows per panel.
    pub fn panel_rows(&self) -> usize {
        self.panel_rows
    }

    /// Number of panels.
    pub fn npanels(&self) -> usize {
        self.rows.div_ceil(self.panel_rows)
    }

    /// Where the tensor lives.
    pub fn tier(&self) -> Tier {
        match &self.kind {
            Kind::Stored(s) => s.tier(),
            Kind::Borrowed(s) => s.tier(),
            Kind::Recompute { .. } => Tier::Recompute,
        }
    }

    /// The backing store, unless recomputed.
    pub fn store(&self) -> Option<&PanelStore> {
        match &self.kind {
            Kind::Stored(s) => Some(s),
            Kind::Borrowed(s) => Some(s),
            Kind::Recompute { .. } => None,
        }
    }

    fn panel_range(&self, k: usize) -> Result<(usize, usize), FerricError> {
        let r0 = k.saturating_mul(self.panel_rows);
        if r0 >= self.rows {
            return Err(FerricError::General(format!(
                "panel {k} out of range ({} panels)",
                self.npanels()
            )));
        }
        Ok((r0, self.panel_rows.min(self.rows - r0)))
    }

    /// Rows `[r0, r0+n)` to hold on to: [`PanelStore::load`] when stored, else
    /// recomputed into one buffer. They must be whole panels, because that is
    /// what a producer is called on.
    pub fn load(&mut self, r0: usize, n: usize) -> Result<Rows<'_>, FerricError> {
        let (cols, step, end) = (self.cols, self.panel_rows, r0.saturating_add(n));
        if end > self.rows
            || !r0.is_multiple_of(step)
            || (!n.is_multiple_of(step) && end != self.rows)
        {
            return Err(FerricError::General(format!(
                "rows {r0}..{end} of {} are not whole panels of {step}",
                self.rows
            )));
        }
        match &mut self.kind {
            Kind::Stored(s) => s.load(r0, n),
            Kind::Borrowed(s) => s.load(r0, n),
            Kind::Recompute { produce, .. } => {
                let mut v = vec![0.0; n * cols];
                let mut at = 0;
                while at < n {
                    let m = step.min(n - at);
                    let panel = &mut v[at * cols..(at + m) * cols];
                    produce(
                        r0 + at,
                        ArrayViewMut2::from_shape((m, cols), panel).map_err(shape_err)?,
                    )?;
                    at += m;
                }
                Ok(Rows::Made(v))
            }
        }
    }

    /// `f(r0, panel)` on panel `k` (random access). `buf` is reused across
    /// calls for disk reads and recomputation.
    pub fn with_panel<R>(
        &mut self,
        k: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(usize, ArrayView2<'_, f64>) -> R,
    ) -> Result<R, FerricError> {
        let (r0, n) = self.panel_range(k)?;
        let cols = self.cols;
        match &mut self.kind {
            Kind::Stored(s) => s.with_rows(r0, n, buf, |v| f(r0, v)),
            Kind::Borrowed(s) => s.with_rows(r0, n, buf, |v| f(r0, v)),
            Kind::Recompute { produce, .. } => {
                buf.clear();
                buf.resize(n * cols, 0.0);
                produce(
                    r0,
                    ArrayViewMut2::from_shape((n, cols), &mut buf[..]).map_err(shape_err)?,
                )?;
                Ok(f(
                    r0,
                    ArrayView2::from_shape((n, cols), &buf[..]).map_err(shape_err)?,
                ))
            }
        }
    }

    /// `f(r0, panel)` for every panel in order: zero-copy in memory, read
    /// ahead on disk, regenerated when recomputed.
    pub fn for_each_panel(
        &mut self,
        mut f: impl FnMut(usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (rows, cols, step) = (self.rows, self.cols, self.panel_rows);
        match &mut self.kind {
            Kind::Stored(s) => s.for_each_panel(f),
            Kind::Borrowed(s) => s.for_each_panel(f),
            Kind::Recompute { produce, buf } => {
                let mut r0 = 0;
                while r0 < rows {
                    let n = step.min(rows - r0);
                    buf.clear();
                    buf.resize(n * cols, 0.0);
                    produce(
                        r0,
                        ArrayViewMut2::from_shape((n, cols), &mut buf[..]).map_err(shape_err)?,
                    )?;
                    f(
                        r0,
                        ArrayView2::from_shape((n, cols), &buf[..]).map_err(shape_err)?,
                    )?;
                    r0 += n;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A producer whose panel bits depend on the panel's rows only.
    fn fill(r0: usize, mut p: ArrayViewMut2<'_, f64>) -> Result<(), FerricError> {
        let cols = p.ncols();
        for (i, mut row) in p.rows_mut().into_iter().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                let r = (r0 + i) as f64;
                *x = (r * 0.1 + j as f64).sin() / (1.0 + cols as f64);
            }
        }
        Ok(())
    }

    #[test]
    fn every_tier_gives_the_same_bits_by_stream_and_by_panel() {
        let (rows, cols, pr) = (23, 7, 5);
        let mut seen: Vec<(Vec<u64>, Vec<u64>)> = Vec::new();
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            let res = Residency {
                tier,
                panel_rows: pr,
            };
            let mut calls = 0usize;
            let mut p = Panels::build(rows, cols, "test", &res, |r0, v| {
                calls += 1;
                fill(r0, v)
            })
            .unwrap();
            assert_eq!(p.tier(), tier);
            let mut streamed = Vec::new();
            p.for_each_panel(|_, v| {
                streamed.extend(v.iter().map(|x| x.to_bits()));
                Ok(())
            })
            .unwrap();
            let mut by_panel = Vec::new();
            let mut buf = Vec::new();
            for k in (0..p.npanels()).rev() {
                let mut part = p
                    .with_panel(k, &mut buf, |_, v| {
                        v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    })
                    .unwrap();
                part.extend(by_panel);
                by_panel = part;
            }
            assert!(p.with_panel(p.npanels(), &mut buf, |_, _| ()).is_err());
            // Two panels, and the short last one, held as they are streamed.
            for (r0, n) in [(5, 10), (20, 3), (0, 23)] {
                let held = p.load(r0, n).unwrap();
                let held: Vec<u64> = held.as_slice().iter().map(|x| x.to_bits()).collect();
                assert_eq!(held, streamed[r0 * cols..(r0 + n) * cols]);
            }
            for (r0, n) in [(1, 5), (0, 4), (20, 4)] {
                assert!(p.load(r0, n).is_err());
            }
            seen.push((streamed, by_panel));
        }
        assert!(seen.iter().all(|s| s.0 == seen[0].0 && s.1 == seen[0].0));
    }

    #[test]
    fn producer_errors_propagate_on_every_tier() {
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            let res = Residency {
                tier,
                panel_rows: 4,
            };
            let built = Panels::build(10, 3, "test", &res, |r0, _| {
                if r0 >= 4 {
                    Err(FerricError::General("boom".into()))
                } else {
                    Ok(())
                }
            });
            let err = match built {
                Err(e) => e,
                Ok(mut p) => p.for_each_panel(|_, _| Ok(())).unwrap_err(),
            };
            assert!(err.to_string().contains("boom"), "{tier:?}: {err}");
        }
    }

    #[test]
    fn a_filled_store_reads_as_the_built_panels() {
        let (rows, cols, pr) = (9, 4, 4);
        let res = Residency {
            tier: Tier::Memory,
            panel_rows: pr,
        };
        let mut built = Panels::build(rows, cols, "test", &res, fill).unwrap();
        let mut data = vec![0.0; rows * cols];
        built
            .for_each_panel(|r0, v| {
                data[r0 * cols..(r0 + v.nrows()) * cols].copy_from_slice(v.as_slice().unwrap());
                Ok(())
            })
            .unwrap();
        let mut p =
            Panels::stored(PanelStore::from_vec(rows, cols, pr, "test", data.clone()).unwrap());
        assert_eq!(
            (p.tier(), p.npanels(), p.panel_rows()),
            (Tier::Memory, 3, pr)
        );
        let mut back = Vec::new();
        p.for_each_panel(|_, v| {
            back.extend(v.iter().copied());
            Ok(())
        })
        .unwrap();
        assert_eq!(back, data);
        let store = p.into_store().unwrap();
        let mut seen = Panels::view(&store);
        let mut buf = Vec::new();
        let mid = seen
            .with_panel(1, &mut buf, |r0, v| (r0, v.to_owned()))
            .unwrap();
        assert_eq!(mid.0, pr);
        assert_eq!(mid.1.as_slice().unwrap(), &data[pr * cols..2 * pr * cols]);
    }
}
