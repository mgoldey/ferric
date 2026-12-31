//! [`RaggedStore`]: rows of different lengths (local pair blocks, per-occupied
//! strips, pair-pair overlaps) in memory, on scratch disk, or recomputed, read
//! by row or in panels of whole rows.
//!
//! The ragged sibling of [`super::Panels`], with the same three tiers a
//! [`super::decide_all`] [`Residency`](super::Residency) names:
//!
//! * [`Tier::Memory`]: the rows packed end to end in one buffer, located by an
//!   offset table; reads are zero-copy.
//! * [`Tier::Disk`]: the same packing in a [`SlabFile`] of one-f64 records
//!   addressed by element offset, so a row or a run of rows is one positional
//!   read, and [`RaggedStore::for_each_panel`] reads the next panel on a helper
//!   thread while the consumer works on this one ([`super::stream`]).
//! * [`Tier::Recompute`]: nothing stored; the row producer given to
//!   [`RaggedStore::build`] regenerates a row whenever it is read.
//!
//! On every tier a row holds the producer's bits for that row (or the bits
//! written to it), so consumers get the same bits whatever the tier.
//!
//! A ragged store is planned as a [`StoreWant`] of `total` one-element rows whose
//! panel is the largest panel's element count ([`RaggedStore::want`]): resident
//! it charges every element, on disk two of its largest panels (what the panel
//! stream holds), recomputed one.

use super::residency::{StoreWant, Tier};
use super::slab_file::SlabFile;
use super::stream::{stream_panels, Lane};
use super::trace::IoCalls;
use ferric_core::error::FerricError;

/// Fills row `r` (its whole length) of a [`RaggedStore`]. Shared by the
/// threads that read the store, hence `Fn + Send + Sync`; it must be
/// deterministic.
pub type RowProducer<'p> =
    Box<dyn Fn(usize, &mut [f64]) -> Result<(), FerricError> + Send + Sync + 'p>;

enum Backend<'p> {
    Memory(Vec<f64>),
    Disk(SlabFile),
    Recompute(RowProducer<'p>),
}

/// Variable-length f64 rows in memory, on scratch disk, or recomputed.
pub struct RaggedStore<'p> {
    /// `rows + 1` element offsets; row `r` is `[offsets[r], offsets[r+1])`.
    offsets: Vec<usize>,
    panel_rows: usize,
    /// Elements of the largest panel.
    largest_panel: usize,
    what: String,
    backend: Backend<'p>,
}

impl std::fmt::Debug for RaggedStore<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RaggedStore")
            .field("what", &self.what)
            .field("rows", &self.rows())
            .field("total", &self.total())
            .field("tier", &self.tier())
            .finish()
    }
}

pub(super) fn offsets_of(lens: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(lens.len() + 1);
    offsets.push(0usize);
    for &l in lens {
        offsets.push(offsets.last().copied().unwrap_or(0) + l);
    }
    offsets
}

/// Element count of the largest run of `panel_rows` consecutive rows, in the
/// panel partition `[0, p), [p, 2p), …`.
pub(super) fn max_panel_elems(offsets: &[usize], panel_rows: usize) -> usize {
    let rows = offsets.len() - 1;
    let step = panel_rows.max(1);
    (0..rows)
        .step_by(step)
        .map(|r0| offsets[(r0 + step).min(rows)] - offsets[r0])
        .max()
        .unwrap_or(0)
}

/// Consecutive rows of `lens` elements packed into panels `[r0, r1)`: as many
/// rows as fit `cap` elements, at least one. One read or write of a panel
/// replaces one per row.
pub fn row_panels(lens: impl IntoIterator<Item = usize>, cap: usize) -> Vec<(usize, usize)> {
    let (mut out, mut r0, mut held, mut rows) = (Vec::new(), 0, 0, 0);
    for (r, len) in lens.into_iter().enumerate() {
        if r > r0 && held + len > cap {
            out.push((r0, r));
            (r0, held) = (r, 0);
        }
        held += len;
        rows = r + 1;
    }
    if r0 < rows {
        out.push((r0, rows));
    }
    out
}

/// Write every row of a fresh file, `at` the row offsets: panels of `panel_rows`
/// rows, each produced in memory while the one before it is written.
fn fill_disk(
    f: &mut SlabFile,
    at: &[usize],
    panel_rows: usize,
    mut produce: impl FnMut(usize, &mut [f64]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let n = at.len() - 1;
    let panels: Vec<_> = (0..n)
        .step_by(panel_rows)
        .map(|r0| (r0, (r0 + panel_rows).min(n)))
        .collect();
    let spans = panels.iter().map(|&(r0, r1)| (at[r0], at[r1] - at[r0]));
    let lane = Lane::write(f, false, spans.collect());
    stream_panels(vec![lane], true, |k, _, rows| {
        let ((r0, r1), rows) = (panels[k], &mut *rows[0]);
        rows.fill(0.0);
        for r in r0..r1 {
            produce(r, &mut rows[at[r] - at[r0]..at[r + 1] - at[r0]])?;
        }
        Ok(())
    })?;
    f.finish_writes()
}

impl<'p> RaggedStore<'p> {
    /// The plan entry of a ragged store with rows of `lens` f64, read in panels
    /// of `panel_rows` rows. Add `.recomputable()` when the store is built with
    /// a producer whose inputs outlive it. Decide it with the method's other
    /// wants in [`super::decide_all`] and build the store at the returned tier.
    pub fn want(label: impl Into<String>, lens: &[usize], panel_rows: usize) -> StoreWant {
        let offsets = offsets_of(lens);
        let total = offsets.last().copied().unwrap_or(0);
        StoreWant::new(label, total, 1, max_panel_elems(&offsets, panel_rows))
    }

    /// A store at `tier` whose row `r` is `produce(r, row)`: produced once per
    /// row now in memory or on disk, regenerated on every read when
    /// recomputed.
    pub fn build(
        lens: &[usize],
        panel_rows: usize,
        what: &str,
        tier: Tier,
        produce: impl Fn(usize, &mut [f64]) -> Result<(), FerricError> + Send + Sync + 'p,
    ) -> Result<Self, FerricError> {
        if tier == Tier::Recompute {
            super::trace::note(what, tier, lens.len(), panel_rows);
            let offsets = offsets_of(lens);
            return Ok(Self {
                largest_panel: max_panel_elems(&offsets, panel_rows),
                offsets,
                panel_rows: panel_rows.clamp(1, lens.len().max(1)),
                what: what.to_string(),
                backend: Backend::Recompute(Box::new(produce)),
            });
        }
        Self::fill(lens, panel_rows, what, tier, produce)
    }

    /// A store in memory or on disk whose row `r` is `produce(r, row)`, each
    /// produced once now. The producer is only borrowed for the call (it may
    /// borrow anything), and in memory it writes each row in place, with no
    /// staging copy; on disk a panel of `panel_rows` rows is one write. Refuses
    /// [`Tier::Recompute`], which must keep its producer ([`build`](Self::build)).
    pub fn fill(
        lens: &[usize],
        panel_rows: usize,
        what: &str,
        tier: Tier,
        mut produce: impl FnMut(usize, &mut [f64]) -> Result<(), FerricError>,
    ) -> Result<Self, FerricError> {
        let mut s = Self::new(lens, panel_rows, what, tier)?;
        match &mut s.backend {
            Backend::Memory(v) => {
                for r in 0..lens.len() {
                    produce(r, &mut v[s.offsets[r]..s.offsets[r + 1]])?;
                }
            }
            Backend::Disk(f) => fill_disk(f, &s.offsets, s.panel_rows, produce)?,
            Backend::Recompute(_) => unreachable!("new refuses Recompute"),
        }
        Ok(s)
    }

    /// A zeroed, writable store in memory or on disk (a store of values with no
    /// producer, e.g. amplitudes, cannot be recomputed: use
    /// [`build`](Self::build) for that).
    pub fn new(
        lens: &[usize],
        panel_rows: usize,
        what: &str,
        tier: Tier,
    ) -> Result<Self, FerricError> {
        let offsets = offsets_of(lens);
        let total = offsets.last().copied().unwrap_or(0);
        let backend = match tier {
            Tier::Memory => Backend::Memory(ferric_core::memory::vec_zeros_huge_paged(total)),
            Tier::Disk => Backend::Disk(SlabFile::create(total, 1, what)?),
            Tier::Recompute => {
                return Err(FerricError::General(format!(
                    "{what}: a recomputed ragged store needs a row producer (RaggedStore::build)"
                )))
            }
        };
        super::trace::note(what, tier, lens.len(), panel_rows);
        Ok(Self {
            largest_panel: max_panel_elems(&offsets, panel_rows),
            offsets,
            panel_rows: panel_rows.clamp(1, lens.len().max(1)),
            what: what.to_string(),
            backend,
        })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Length of row `r`.
    pub fn row_len(&self, r: usize) -> usize {
        self.offsets[r + 1] - self.offsets[r]
    }

    /// Elements in every row.
    pub fn total(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0)
    }

    /// Rows per panel of [`for_each_panel`](Self::for_each_panel).
    pub fn panel_rows(&self) -> usize {
        self.panel_rows
    }

    /// Where it lives.
    pub fn tier(&self) -> Tier {
        match self.backend {
            Backend::Memory(_) => Tier::Memory,
            Backend::Disk(_) => Tier::Disk,
            Backend::Recompute(_) => Tier::Recompute,
        }
    }

    /// Reads and writes made on the scratch file so far; zero off disk.
    pub fn io_calls(&self) -> IoCalls {
        match &self.backend {
            Backend::Disk(f) => f.io_calls(),
            _ => IoCalls::default(),
        }
    }

    /// The label used in messages.
    pub fn what(&self) -> &str {
        &self.what
    }

    /// Element range of rows `[r0, r0+n)`.
    fn span(&self, r0: usize, n: usize) -> Result<(usize, usize), FerricError> {
        if r0 + n > self.rows() {
            return Err(FerricError::General(format!(
                "{}: rows {r0}..{} of {}",
                self.what,
                r0 + n,
                self.rows()
            )));
        }
        Ok((self.offsets[r0], self.offsets[r0 + n]))
    }

    /// Write rows `[r0, r0+n)` from `data`, which must hold exactly their
    /// elements, packed. Not on a recomputed store. On disk a panel is written by
    /// a helper thread while the caller goes on ([`SlabFile::write_behind`]); an
    /// error may then come from the next call, at the latest from
    /// [`finish_writes`](Self::finish_writes).
    pub fn write_rows(&mut self, r0: usize, n: usize, data: &[f64]) -> Result<(), FerricError> {
        let (e0, e1) = self.span(r0, n)?;
        if data.len() != e1 - e0 {
            return Err(FerricError::General(format!(
                "{}: {} f64 for rows {r0}..{} of {} f64",
                self.what,
                data.len(),
                r0 + n,
                e1 - e0
            )));
        }
        match &mut self.backend {
            Backend::Memory(v) => {
                v[e0..e1].copy_from_slice(data);
                Ok(())
            }
            Backend::Disk(f) => {
                let total = self.offsets.last().copied().unwrap_or(0);
                if data.len() <= self.largest_panel.min(total / 2) {
                    f.write_behind(e0, data)
                } else {
                    f.write_rows(e0, data)
                }
            }
            Backend::Recompute(_) => Err(FerricError::General(format!(
                "{}: a recomputed store is not written",
                self.what
            ))),
        }
    }

    /// Write one row.
    pub fn write_row(&mut self, r: usize, data: &[f64]) -> Result<(), FerricError> {
        self.write_rows(r, 1, data)
    }

    /// `f` changes rows `[r0, r0+n)`, packed as in [`with_rows`](Self::with_rows):
    /// in place in memory, through `buf` with one read and one write on disk.
    /// Without `keep` the rows are not read first: `f` finds arbitrary values
    /// and must overwrite every one. Not on a recomputed store.
    pub fn update_rows<R>(
        &mut self,
        (r0, n): (usize, usize),
        keep: bool,
        buf: &mut Vec<f64>,
        f: impl FnOnce(&mut [f64]) -> R,
    ) -> Result<R, FerricError> {
        let (e0, e1) = self.span(r0, n)?;
        match &mut self.backend {
            Backend::Memory(v) => Ok(f(&mut v[e0..e1])),
            Backend::Disk(file) => {
                let rows = if keep {
                    file.read_into(e0, e1 - e0, buf)?
                } else {
                    if buf.len() < e1 - e0 {
                        *buf = Vec::new();
                        *buf = vec![0.0; e1 - e0];
                    }
                    &mut buf[..e1 - e0]
                };
                let out = f(rows);
                file.write_rows(e0, rows)?;
                Ok(out)
            }
            Backend::Recompute(_) => Err(FerricError::General(format!(
                "{}: a recomputed store is not written",
                self.what
            ))),
        }
    }

    /// Mark the end of a write phase (flushes and drops the page cache on disk; a
    /// no-op otherwise).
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

    fn spans(&self, panels: &[(usize, usize)]) -> Result<Vec<(usize, usize)>, FerricError> {
        let span = |&(r0, r1): &(usize, usize)| {
            let (e0, e1) = self.span(r0, r1.saturating_sub(r0))?;
            Ok((e0, e1 - e0))
        };
        panels.iter().map(span).collect()
    }

    /// The rows `(r0, r1)` of each of `panels`, to read in a pass
    /// ([`stream_panels`]) beside other tensors. Not on a recomputed store.
    pub fn read_lane(&self, panels: &[(usize, usize)]) -> Result<Lane<'_>, FerricError> {
        let spans = self.spans(panels)?;
        match &self.backend {
            Backend::Memory(v) => Ok(Lane::memory(v, spans)),
            Backend::Disk(f) => Ok(Lane::read(f, spans)),
            Backend::Recompute(_) => Err(self.not_stored()),
        }
    }

    /// The rows `(r0, r1)` of each of `panels`, which are disjoint, to update in a
    /// pass, or without `keep` to overwrite whole. Not on a recomputed store.
    pub fn write_lane(
        &mut self,
        panels: &[(usize, usize)],
        keep: bool,
    ) -> Result<Lane<'_>, FerricError> {
        let spans = self.spans(panels)?;
        match &mut self.backend {
            Backend::Memory(v) => Ok(Lane::memory_mut(v, spans)),
            Backend::Disk(f) => Ok(Lane::write(f, keep, spans)),
            Backend::Recompute(_) => Err(FerricError::General(format!(
                "{}: a recomputed store is not written",
                self.what
            ))),
        }
    }

    fn not_stored(&self) -> FerricError {
        FerricError::General(format!(
            "{}: a recomputed store has no rows to stream",
            self.what
        ))
    }

    /// Regenerate rows `[r0, r0+n)` into `out` (packed).
    fn produce_rows(
        &self,
        produce: &RowProducer<'p>,
        r0: usize,
        n: usize,
        out: &mut [f64],
    ) -> Result<(), FerricError> {
        let base = self.offsets[r0];
        for r in r0..r0 + n {
            produce(
                r,
                &mut out[self.offsets[r] - base..self.offsets[r + 1] - base],
            )?;
        }
        Ok(())
    }

    /// `f` on rows `[r0, r0+n)`, packed (row `r0 + k` at
    /// `[offset(r0+k) - offset(r0), …)`): zero-copy in memory, read into `buf`
    /// on disk (one read, no second copy), regenerated into `buf` when
    /// recomputed (`buf` grows as needed and is reusable across calls; its
    /// contents afterwards are unspecified). Takes `&self`, so several threads may
    /// read at once, each with its own `buf`.
    pub fn with_rows<R>(
        &self,
        r0: usize,
        n: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, FerricError> {
        let (e0, e1) = self.span(r0, n)?;
        match &self.backend {
            Backend::Memory(v) => Ok(f(&v[e0..e1])),
            Backend::Disk(file) => Ok(f(file.read_into(e0, e1 - e0, buf)?)),
            Backend::Recompute(produce) => {
                buf.clear();
                buf.resize(e1 - e0, 0.0);
                self.produce_rows(produce, r0, n, buf)?;
                Ok(f(&buf[..e1 - e0]))
            }
        }
    }

    /// `f` on row `r` (see [`with_rows`](Self::with_rows)).
    pub fn with_row<R>(
        &self,
        r: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, FerricError> {
        self.with_rows(r, 1, buf, f)
    }

    /// Row `r` borrowed, when in memory. A fast path only: a consumer must also
    /// work through [`with_row`](Self::with_row), which is what runs on the
    /// other tiers.
    pub fn memory_row(&self, r: usize) -> Option<&[f64]> {
        match &self.backend {
            Backend::Memory(v) => {
                let (e0, e1) = self.span(r, 1).ok()?;
                Some(&v[e0..e1])
            }
            _ => None,
        }
    }

    /// Row `r` as an owned `Vec`.
    pub fn row_vec(&self, r: usize) -> Result<Vec<f64>, FerricError> {
        self.rows_vec(r, 1)
    }

    /// `f(r0, n, rows)` for every panel of [`panel_rows`](Self::panel_rows)
    /// rows, in order, `rows` packed as in [`with_rows`](Self::with_rows):
    /// zero-copy in memory, read ahead on disk, regenerated when recomputed.
    pub fn for_each_panel(
        &self,
        mut f: impl FnMut(usize, usize, &[f64]) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (rows, step) = (self.rows(), self.panel_rows);
        let r0 = (0..rows).step_by(step);
        let panels: Vec<_> = r0.map(|r0| (r0, (r0 + step).min(rows))).collect();
        self.for_each_span(&panels, true, |k, r0, v| f(r0, panels[k].1 - r0, v))
    }

    /// `f(k, r0, rows)` for the rows `(r0, r1)` of every one of `spans`, in their order,
    /// packed as in [`with_rows`](Self::with_rows). Spans may leave rows out, repeat and
    /// overlap. With `ahead` the next span is read while `f` works on this one, and two
    /// are held ([`stream_panels`]).
    pub fn for_each_span(
        &self,
        spans: &[(usize, usize)],
        ahead: bool,
        mut f: impl FnMut(usize, usize, &[f64]) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        if let Backend::Recompute(_) = &self.backend {
            let mut buf = Vec::new();
            for (k, &(r0, r1)) in spans.iter().enumerate() {
                self.with_rows(r0, r1.saturating_sub(r0), &mut buf, |v| f(k, r0, v))??;
            }
            return Ok(());
        }
        stream_panels(vec![self.read_lane(spans)?], ahead, |k, v, _| {
            f(k, spans[k].0, v[0])
        })
    }

    /// The first element of row `r` in the packed store; `r` may be one past the last.
    pub fn row_offset(&self, r: usize) -> usize {
        self.offsets[r]
    }

    /// Every row, packed, as an owned `Vec` (reads or regenerates it all).
    pub fn to_vec(&self) -> Result<Vec<f64>, FerricError> {
        self.rows_vec(0, self.rows())
    }

    /// Rows `[r0, r0+n)` as an owned `Vec`, the only copy made of them.
    fn rows_vec(&self, r0: usize, n: usize) -> Result<Vec<f64>, FerricError> {
        let (e0, e1) = self.span(r0, n)?;
        let mut out = Vec::new();
        match &self.backend {
            Backend::Memory(v) => out.extend_from_slice(&v[e0..e1]),
            Backend::Disk(file) => {
                out.resize(e1 - e0, 0.0);
                file.read_rows(e0, &mut out)?;
            }
            Backend::Recompute(produce) => {
                out.resize(e1 - e0, 0.0);
                self.produce_rows(produce, r0, n, &mut out)?;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::residency::{decide_all_with, StoragePolicy};
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};

    const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

    fn lens() -> Vec<usize> {
        // 1189 elements; empty rows, a row longer than a direct-IO page,
        // unaligned lengths
        vec![3, 0, 17, 600, 1, 0, 0, 44, 9, 513, 2]
    }

    /// Row `r`'s bits depend on `r` and the position only.
    fn fill(r: usize, row: &mut [f64]) -> Result<(), FerricError> {
        for (k, x) in row.iter_mut().enumerate() {
            *x = ((r * 1000 + k) as f64 * 0.731).sin() * 1e2 + 0.25;
        }
        Ok(())
    }

    fn data(lens: &[usize]) -> Vec<Vec<f64>> {
        lens.iter()
            .enumerate()
            .map(|(r, &l)| {
                let mut v = vec![0.0; l];
                fill(r, &mut v).unwrap();
                v
            })
            .collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn every_tier_gives_the_same_bits_by_row_run_and_panel() {
        let lens = lens();
        let data = data(&lens);
        let mut seen = Vec::new();
        for tier in TIERS {
            let s = RaggedStore::build(&lens, 3, "test ragged", tier, fill).unwrap();
            assert_eq!(s.tier(), tier);
            let mut buf = Vec::new();
            for (r, row) in data.iter().enumerate() {
                let got = s.with_row(r, &mut buf, bits).unwrap();
                assert_eq!(got.len(), s.row_len(r));
                assert_eq!(got, bits(row));
            }
            let mid = s.with_rows(2, 4, &mut buf, bits).unwrap();
            assert_eq!(mid, bits(&data[2..6].concat()));
            let mut panels = Vec::new();
            s.for_each_panel(|r0, n, rows| {
                assert_eq!(bits(rows), bits(&data[r0..r0 + n].concat()));
                panels.push((r0, n, bits(rows)));
                Ok(())
            })
            .unwrap();
            seen.push((bits(&s.to_vec().unwrap()), panels));
        }
        assert!(seen.iter().all(|s| *s == seen[0]));
        assert_eq!(seen[0].0, bits(&data.concat()));
        // 11 rows in panels of 3
        assert_eq!(
            seen[0].1.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(),
            vec![(0, 3), (3, 3), (6, 3), (9, 2)]
        );
    }

    #[test]
    fn written_rows_round_trip_in_memory_and_on_disk() {
        let lens = lens();
        let data = data(&lens);
        let mut seen = Vec::new();
        for tier in [Tier::Memory, Tier::Disk] {
            let mut s = RaggedStore::new(&lens, 3, "test ragged", tier).unwrap();
            for (r, row) in data.iter().enumerate() {
                s.write_row(r, row).unwrap();
            }
            s.write_rows(7, 3, &data[7..10].concat()).unwrap();
            s.finish_writes().unwrap();
            seen.push(bits(&s.to_vec().unwrap()));
        }
        assert_eq!(seen[0], seen[1]);
        assert_eq!(seen[0], bits(&data.concat()));
        assert!(RaggedStore::new(&lens, 3, "test ragged", Tier::Recompute).is_err());
    }

    #[test]
    fn row_panels_pack_what_fits_and_at_least_one_row() {
        let lens = lens();
        assert_eq!(row_panels(lens.iter().copied(), usize::MAX), [(0, 11)]);
        let one_by_one: Vec<_> = (0..11).map(|r| (r, r + 1)).collect();
        let ones = row_panels(lens.iter().map(|&l| l.max(1)), 0);
        assert_eq!(ones, one_by_one);
        // a row over the cap has a panel of its own
        assert_eq!(
            row_panels(lens, 60),
            [(0, 3), (3, 4), (4, 9), (9, 10), (10, 11)]
        );
        assert!(row_panels([], 5).is_empty());
    }

    /// Panels of any size updated in place leave the same bits in memory and on
    /// disk, with one read and one write a panel on disk.
    #[test]
    fn updated_panels_agree_on_both_tiers_with_one_call_each() {
        let lens = lens();
        let mut seen = Vec::new();
        for cap in [0, 60, usize::MAX] {
            let panels = row_panels(lens.iter().copied(), cap);
            for tier in [Tier::Memory, Tier::Disk] {
                let (all, files) = super::super::trace::record_io(|| {
                    let mut s = RaggedStore::fill(&lens, 11, "test ragged", tier, fill).unwrap();
                    let mut buf = Vec::new();
                    for &(r0, r1) in &panels {
                        let n = r1 - r0;
                        s.update_rows((r0, n), true, &mut buf, |v| {
                            v.iter_mut().for_each(|x| *x *= 1.5)
                        })
                        .unwrap();
                    }
                    s.finish_writes().unwrap();
                    s.with_rows(0, 11, &mut buf, bits).unwrap()
                });
                seen.push(all);
                if tier == Tier::Disk {
                    let calls = files[0].calls;
                    let full = panels
                        .iter()
                        .filter(|&&(r0, r1)| lens[r0..r1].iter().any(|&l| l > 0))
                        .count() as u64;
                    assert_eq!(calls.reads, full + 1);
                    // the fill is one write
                    assert_eq!(calls.writes, 1 + panels.len() as u64);
                } else {
                    assert!(files.is_empty());
                }
            }
        }
        assert!(seen.iter().all(|s| *s == seen[0]));
        let want: Vec<f64> = data(&lens).concat().iter().map(|x| x * 1.5).collect();
        assert_eq!(seen[0], bits(&want));
        // without `keep` nothing is read
        let mut s = RaggedStore::new(&lens, 1, "test ragged", Tier::Disk).unwrap();
        let ((), files) = super::super::trace::record_io(|| {
            s.update_rows((0, 11), false, &mut Vec::new(), |v| v.fill(2.0))
                .unwrap();
            drop(s);
        });
        assert_eq!((files[0].calls.reads, files[0].calls.writes), (0, 1));
    }

    #[test]
    fn spans_come_in_the_order_asked_for_on_every_tier() {
        let lens = lens();
        let data = data(&lens);
        for tier in TIERS {
            let s = RaggedStore::build(&lens, 3, "test ragged", tier, fill).unwrap();
            // out of order, overlapping, one without a row
            let spans = [(8, 11), (3, 3), (0, 4), (2, 5)];
            for ahead in [false, true] {
                let mut next = 0;
                s.for_each_span(&spans, ahead, |k, r0, rows| {
                    assert_eq!((k, r0), (next, spans[k].0));
                    assert_eq!(bits(rows), bits(&data[r0..spans[k].1].concat()));
                    next += 1;
                    Ok(())
                })
                .unwrap();
                assert_eq!(next, spans.len(), "{tier:?}");
            }
        }
    }

    #[test]
    fn bad_ranges_and_lengths_are_errors_and_errors_propagate() {
        let lens = lens();
        for tier in TIERS {
            let mut s = RaggedStore::build(&lens, 2, "test ragged", tier, fill).unwrap();
            assert!(s.write_row(0, &[0.0; 2]).is_err());
            assert!(s.write_rows(10, 2, &[0.0; 2]).is_err());
            let mut buf = Vec::new();
            assert!(s.with_rows(11, 1, &mut buf, |_| ()).is_err());
            let e = s.for_each_panel(|r0, _, _| {
                if r0 == 4 {
                    Err(FerricError::General("halt".into()))
                } else {
                    Ok(())
                }
            });
            assert!(format!("{e:?}").contains("halt"), "{tier:?}");
        }
        let failing = |r: usize, row: &mut [f64]| {
            if r == 7 {
                Err(FerricError::General("boom".into()))
            } else {
                fill(r, row)
            }
        };
        for tier in TIERS {
            let err = match RaggedStore::build(&lens, 2, "test ragged", tier, failing) {
                Err(e) => e,
                Ok(s) => s.for_each_panel(|_, _, _| Ok(())).unwrap_err(),
            };
            assert!(err.to_string().contains("boom"), "{tier:?}: {err}");
        }
    }

    #[test]
    fn want_charges_every_element_resident_two_largest_panels_on_disk_one_recomputed() {
        let lens = lens();
        let w = RaggedStore::want("ragged", &lens, 3).recomputable();
        assert_eq!(w.rows, 1189);
        assert_eq!(w.cols, 1);
        // panels: [3,0,17]=20, [600,1,0]=601, [0,44,9]=53, [513,2]=515
        assert_eq!(w.panel_rows, 601);
        for (policy, tier, elems) in [
            (StoragePolicy::Memory, Tier::Memory, 1189),
            // two panels, never more than the whole store
            (StoragePolicy::Disk, Tier::Disk, (2 * 601).min(1189)),
            (StoragePolicy::Recompute, Tier::Recompute, 601),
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
            assert_eq!(r[0].tier, tier);
            assert_eq!(p.peak_bytes(), 8 * (10 + elems));
        }
    }

    #[test]
    fn an_empty_store_is_fine_on_every_tier() {
        for tier in TIERS {
            let s = RaggedStore::build(&[], 4, "test ragged", tier, fill).unwrap();
            assert_eq!(s.rows(), 0);
            assert!(s.to_vec().unwrap().is_empty());
            s.for_each_panel(|_, _, _| panic!("no panels")).unwrap();
        }
    }
}
