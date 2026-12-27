//! [`VecHistory`]: the subspace of an iterative solver (DIIS values and errors,
//! GMRES/Krylov bases, Davidson vectors, PCG directions) in memory or on disk.
//!
//! A fixed-capacity ring of equal-length vectors. Each vector is stored as
//! fixed-length chunks, so the solver's two operations — an inner product of a new
//! vector with every live one, and a linear combination of live ones — stream the
//! history chunk by chunk and never need a whole vector in memory besides the
//! caller's own.
//!
//! **Bits.** The chunk length is a multiple of 8 and [`LaneDot`] carries the eight
//! lane accumulators of ndarray's `unrolled_fold` across chunks, so a chunked dot
//! is the same bits as the unchunked one; [`VecHistory::combine`] accumulates each
//! element as `0 + c_0 v_0 + c_1 v_1 + …` in slot order, as the in-memory DIIS
//! extrapolation does. [`VecHistory::project_out`] is the block form of the two
//! together, as matrix products over panels of entries; it rounds differently from
//! them. None depends on the tier or the thread count.

use super::panel::PanelStore;
use super::residency::{Residency, StoreWant, Tier};
use super::stream::stream_panels;
use ferric_core::error::FerricError;
use ferric_core::exec::Exec;
use ferric_core::linalg::gemm;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, Axis};
use rayon::prelude::*;

/// Most elements per stored chunk (8 MB). A multiple of 8 (see [`LaneDot`]).
pub const HISTORY_CHUNK: usize = 1 << 20;

/// Elements per rayon task of the element-wise passes. Each element's arithmetic
/// is independent of it.
const ELEMENTWISE: usize = 1 << 15;

/// Vectors no longer than this are handled on the calling thread: waking the
/// pool costs more than the pass. The bits are the same either way.
const SERIAL_DIM: usize = ELEMENTWISE;

/// Vector elements per task of [`VecHistory::project_out`]: each task is one GEMM
/// over a whole panel of entries, long enough for BLAS's inner blocking, and a
/// vector of 1e5 still occupies a dozen cores. Fixed, because it decides how the
/// inner products are summed.
const PROJECT_TILE: usize = 1 << 13;

/// Chunk length for vectors of `dim`: `dim` cut into as few chunks as
/// [`HISTORY_CHUNK`] allows, all but the last equal, so the padding stays under
/// 8 elements per chunk.
fn chunk_len(dim: usize) -> usize {
    let pieces = dim.div_ceil(HISTORY_CHUNK).max(1);
    (dim.div_ceil(pieces).div_ceil(8) * 8).max(8)
}

/// `Σ_k x_k y_k` with the eight-lane fold of ndarray 0.16's `unrolled_fold`, fed in
/// pieces. Feeding a vector in pieces whose lengths are multiples of 8 (except the
/// last) gives the same bits as one [`LaneDot::dot`] over the whole vector.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaneDot {
    p: [f64; 8],
    tail: Option<f64>,
}

impl LaneDot {
    /// Accumulate `x·y`. Every piece but the last must have a length that is a
    /// multiple of 8.
    pub fn feed(&mut self, x: &[f64], y: &[f64]) {
        debug_assert_eq!(x.len(), y.len());
        debug_assert!(self.tail.is_none(), "LaneDot fed after a ragged piece");
        let (xc, xt) = x.as_chunks::<8>();
        let (yc, yt) = y.as_chunks::<8>();
        for (xs, ys) in xc.iter().zip(yc) {
            for l in 0..8 {
                self.p[l] += xs[l] * ys[l];
            }
        }
        if !xt.is_empty() {
            // The ragged tail is the end of the vector: combine the lanes, then
            // add the tail terms in order, as `unrolled_fold` does.
            let mut acc = self.combined();
            for (a, b) in xt.iter().zip(yt) {
                acc += a * b;
            }
            self.tail = Some(acc);
        }
    }

    fn combined(&self) -> f64 {
        let p = &self.p;
        let mut acc = 0.0f64;
        acc += p[0] + p[4];
        acc += p[1] + p[5];
        acc += p[2] + p[6];
        acc += p[3] + p[7];
        acc
    }

    /// The sum.
    pub fn finish(&self) -> f64 {
        self.tail.unwrap_or_else(|| self.combined())
    }

    /// `x·y` in one piece.
    pub fn dot(x: &[f64], y: &[f64]) -> f64 {
        let mut d = Self::default();
        d.feed(x, y);
        d.finish()
    }
}

/// A ring of `cap` vectors of length `dim`, in memory or on scratch disk.
#[derive(Debug)]
pub struct VecHistory {
    cap: usize,
    dim: usize,
    chunk: usize,
    nchunk: usize,
    store: PanelStore,
    next_slot: usize,
    total_pushed: usize,
}

impl VecHistory {
    /// An empty history at `tier`.
    pub fn new(cap: usize, dim: usize, what: &str, tier: Tier) -> Result<Self, FerricError> {
        let cap = cap.max(1);
        let chunk = chunk_len(dim);
        let nchunk = dim.div_ceil(chunk).max(1);
        let store = PanelStore::new(
            cap * nchunk,
            chunk,
            what,
            &Residency {
                tier,
                panel_rows: 1,
            },
        )?;
        Ok(Self {
            cap,
            dim,
            chunk,
            nchunk,
            store,
            next_slot: 0,
            total_pushed: 0,
        })
    }

    /// f64 the history holds at capacity (its plan charge in memory).
    pub fn capacity_elems(cap: usize, dim: usize) -> usize {
        let chunk = chunk_len(dim);
        let rows = cap.max(1).saturating_mul(dim.div_ceil(chunk).max(1));
        rows.saturating_mul(chunk)
    }

    /// The [`StoreWant`] of `histories` histories of `cap` vectors of length
    /// `dim` (e.g. 2 for DIIS values and errors), for a method's
    /// [`decide_all`](super::decide_all). In memory it charges
    /// [`capacity_elems`](Self::capacity_elems) per history; on disk, two
    /// stored chunks.
    pub fn want(label: impl Into<String>, cap: usize, dim: usize, histories: usize) -> StoreWant {
        let chunk = chunk_len(dim);
        let rows = histories.max(1) * Self::capacity_elems(cap, dim) / chunk;
        StoreWant::new(label, rows, chunk, 1)
    }

    /// The most f64 a history of vectors of length `dim` holds in memory at a time
    /// on disk: two stored chunks.
    pub fn buffer_elems(dim: usize) -> usize {
        2 * chunk_len(dim)
    }

    /// Vector length.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Capacity.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Where it lives.
    pub fn tier(&self) -> Tier {
        self.store.tier()
    }

    /// Live entries.
    pub fn len(&self) -> usize {
        self.total_pushed.min(self.cap)
    }

    /// No live entries.
    pub fn is_empty(&self) -> bool {
        self.total_pushed == 0
    }

    /// Forget every entry (storage is kept).
    pub fn clear(&mut self) {
        self.next_slot = 0;
        self.total_pushed = 0;
    }

    /// Physical slots of the live entries, oldest first.
    pub fn logical_order(&self) -> Vec<usize> {
        let m = self.len();
        if self.total_pushed <= self.cap {
            (0..m).collect()
        } else {
            (0..m).map(|k| (self.next_slot + k) % self.cap).collect()
        }
    }

    /// Slot of the newest entry. Panics when empty.
    pub fn last_slot(&self) -> usize {
        assert!(
            self.total_pushed > 0,
            "VecHistory::last_slot on an empty history"
        );
        (self.next_slot + self.cap - 1) % self.cap
    }

    fn piece(&self, k: usize) -> std::ops::Range<usize> {
        k * self.chunk..((k + 1) * self.chunk).min(self.dim)
    }

    fn check_len(&self, n: usize) -> Result<(), FerricError> {
        if n != self.dim {
            return Err(FerricError::General(format!(
                "{}: vector of {n} for a history of {}",
                self.store.what(),
                self.dim
            )));
        }
        Ok(())
    }

    /// Store a copy of `v`, evicting the oldest entry at capacity. Returns its slot.
    pub fn push(&mut self, v: &[f64]) -> Result<usize, FerricError> {
        self.check_len(v.len())?;
        let slot = self.next_slot;
        let mut padded = Vec::new();
        for k in 0..self.nchunk {
            let r = self.piece(k);
            let row = slot * self.nchunk + k;
            if r.len() == self.chunk {
                self.store.write_rows(row, &v[r])?;
            } else {
                // one chunk: growing it would double it
                padded.clear();
                padded.reserve_exact(self.chunk);
                padded.extend_from_slice(&v[r]);
                padded.resize(self.chunk, 0.0);
                self.store.write_rows(row, &padded)?;
            }
        }
        self.store.finish_writes()?;
        self.next_slot = (self.next_slot + 1) % self.cap;
        self.total_pushed += 1;
        Ok(slot)
    }

    /// Move the history to memory after a [`push`](Self::push) that failed: the
    /// same entries in the same slots, but for the one that push was replacing.
    /// The vector can then be pushed again.
    ///
    /// # Errors
    ///
    /// An entry cannot be read back.
    pub fn move_to_memory(&mut self) -> Result<(), FerricError> {
        let in_memory = Residency {
            tier: Tier::Memory,
            panel_rows: 1,
        };
        let rows = self.cap * self.nchunk;
        let mut store = PanelStore::new(rows, self.chunk, self.store.what(), &in_memory)?;
        let mut buf = vec![0.0; self.chunk];
        let kept = self.logical_order().into_iter();
        for slot in kept.filter(|&s| s != self.next_slot) {
            for row in slot * self.nchunk..(slot + 1) * self.nchunk {
                self.store.read_finished_rows(row, &mut buf)?;
                store.write_rows(row, &buf)?;
            }
        }
        self.store = store;
        Ok(())
    }

    /// `f(n, piece)` on the pieces `(slot, k)` of `at`, in order. The pieces of
    /// the entry `held` names come from the vector beside it; on disk the others
    /// are read, the next one while `f` runs.
    fn for_each_piece(
        &self,
        at: &[(usize, usize)],
        held: Option<(usize, &[f64])>,
        mut f: impl FnMut(usize, &[f64]),
    ) -> Result<(), FerricError> {
        if self.tier() == Tier::Memory {
            let mut buf = Vec::new();
            for (n, &(slot, k)) in at.iter().enumerate() {
                self.with_piece(slot, k, &mut buf, |p| f(n, p))?;
            }
            return Ok(());
        }
        let mine = |n: usize| held.filter(|&(slot, _)| slot == at[n].0).map(|(_, v)| v);
        let (own, read): (Vec<usize>, Vec<usize>) = (0..at.len()).partition(|&n| mine(n).is_some());
        let mut own = own.into_iter().peekable();
        let row = |&n: &usize| at[n].0 * self.nchunk + at[n].1;
        let rows: Vec<_> = read.iter().map(row).map(|r| (r, r + 1)).collect();
        let mut give = |upto: usize, f: &mut dyn FnMut(usize, &[f64])| {
            while let Some(n) = own.next_if(|&n| n < upto) {
                f(n, &mine(n).expect("an own piece")[self.piece(at[n].1)]);
            }
        };
        stream_panels(vec![self.store.read_lane(&rows)?], true, |m, p, _| {
            let n = read[m];
            give(n, &mut f);
            f(n, &p[0][..self.piece(at[n].1).len()]);
            Ok(())
        })?;
        give(at.len(), &mut f);
        Ok(())
    }

    fn with_piece<R>(
        &self,
        slot: usize,
        k: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, FerricError> {
        let n = self.piece(k).len();
        self.store.with_rows(slot * self.nchunk + k, 1, buf, |p| {
            f(&p.as_slice().expect("row")[..n])
        })
    }

    /// `f(entry slot)` on the whole entry as one slice: zero-copy in memory,
    /// read into `buf` (one entry long) on disk.
    pub fn with_entry<R>(
        &self,
        slot: usize,
        buf: &mut Vec<f64>,
        f: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, FerricError> {
        let dim = self.dim;
        self.store
            .with_rows(slot * self.nchunk, self.nchunk, buf, |v| {
                f(&v.as_slice().expect("whole rows are contiguous")[..dim])
            })
    }

    /// Copy entry `slot` into `out`.
    pub fn read(&self, slot: usize, out: &mut [f64]) -> Result<(), FerricError> {
        self.check_len(out.len())?;
        self.with_entry(slot, &mut Vec::new(), |s| out.copy_from_slice(s))
    }

    /// `<entry slot, v>`, the same bits as [`LaneDot::dot`] over whole vectors.
    pub fn dot_with(&self, slot: usize, v: &[f64]) -> Result<f64, FerricError> {
        self.check_len(v.len())?;
        let mut d = LaneDot::default();
        let mut buf = Vec::new();
        for k in 0..self.nchunk {
            let r = self.piece(k);
            self.with_piece(slot, k, &mut buf, |p| d.feed(p, &v[r]))?;
        }
        Ok(d.finish())
    }

    /// `<entry s, v>` for every slot in `slots`: in parallel over slots in memory
    /// (serially for short vectors), one slot after another on disk
    /// (sequential IO). Same bits either way.
    pub fn dots_with(&self, slots: &[usize], v: &[f64]) -> Result<Vec<f64>, FerricError> {
        self.dots(slots, None, v)
    }

    /// [`dots_with`](Self::dots_with) for a `v` that is the newest entry, which
    /// is then not read back: the same bits.
    pub fn dots_with_newest(&self, slots: &[usize], v: &[f64]) -> Result<Vec<f64>, FerricError> {
        self.check_len(v.len())?;
        self.dots(slots, Some((self.last_slot(), v)), v)
    }

    fn dots(
        &self,
        slots: &[usize],
        held: Option<(usize, &[f64])>,
        v: &[f64],
    ) -> Result<Vec<f64>, FerricError> {
        match self.tier() {
            Tier::Memory if self.dim > SERIAL_DIM => {
                slots.par_iter().map(|&s| self.dot_with(s, v)).collect()
            }
            Tier::Memory => slots.iter().map(|&s| self.dot_with(s, v)).collect(),
            // A history is never recomputed (PanelStore refuses it).
            Tier::Disk | Tier::Recompute => {
                self.check_len(v.len())?;
                let mut dots = vec![LaneDot::default(); slots.len()];
                let pieces = |&s| (0..self.nchunk).map(move |k| (s, k));
                let at: Vec<_> = slots.iter().flat_map(pieces).collect();
                self.for_each_piece(&at, held, |n, p| {
                    dots[n / self.nchunk].feed(p, &v[self.piece(at[n].1)]);
                })?;
                Ok(dots.iter().map(LaneDot::finish).collect())
            }
        }
    }

    /// `out = Σ_i c_i · entry(slots_i)`, each element accumulated in slot order
    /// from zero (the in-memory DIIS extrapolation's arithmetic).
    pub fn combine(&self, c: &[f64], slots: &[usize], out: &mut [f64]) -> Result<(), FerricError> {
        debug_assert!(c.len() >= slots.len());
        let c = ArrayView2::from_shape((slots.len(), 1), &c[..slots.len()]).expect("one column");
        self.combine_block(c, slots, &mut [out])
    }

    /// [`combine`](Self::combine) with `newest` the newest entry, which is then
    /// not read back: the same bits.
    pub fn combine_with_newest(
        &self,
        c: &[f64],
        slots: &[usize],
        newest: &[f64],
        out: &mut [f64],
    ) -> Result<(), FerricError> {
        debug_assert!(c.len() >= slots.len());
        self.check_len(newest.len())?;
        let c = ArrayView2::from_shape((slots.len(), 1), &c[..slots.len()]).expect("one column");
        self.combinations(c, slots, Some((self.last_slot(), newest)), &mut [out])
    }

    /// [`combine`](Self::combine) over `newest`, the newest entry: the same bits.
    /// On disk it copies one chunk of it at a time beside the one it reads, so
    /// nothing is read ahead.
    pub fn combine_over_newest(
        &self,
        c: &[f64],
        slots: &[usize],
        newest: &mut [f64],
    ) -> Result<(), FerricError> {
        debug_assert!(c.len() >= slots.len());
        if self.tier() == Tier::Memory {
            return self.combine(c, slots, newest);
        }
        self.check_len(newest.len())?;
        let (own, mut held, mut buf) = (self.last_slot(), Vec::new(), Vec::new());
        for k in 0..self.nchunk {
            let out = &mut newest[self.piece(k)];
            held.clear();
            held.extend_from_slice(out);
            out.fill(0.0);
            for (&s, &ci) in slots.iter().zip(c) {
                if s == own {
                    self.accumulate(&[ci], &held, &mut [&mut *out]);
                } else {
                    self.with_piece(s, k, &mut buf, |p| {
                        self.accumulate(&[ci], p, &mut [&mut *out]);
                    })?;
                }
            }
        }
        Ok(())
    }

    /// `outs[j] += c[j] x`.
    fn accumulate(&self, c: &[f64], x: &[f64], outs: &mut [&mut [f64]]) {
        let add = |ci: f64, x: &[f64], y: &mut [f64]| {
            for (y, &x) in y.iter_mut().zip(x) {
                *y += ci * x;
            }
        };
        if self.dim <= SERIAL_DIM {
            for (o, &cj) in outs.iter_mut().zip(c) {
                add(cj, x, o);
            }
        } else {
            outs.par_iter_mut().zip(c).for_each(|(o, &cj)| {
                o.par_chunks_mut(ELEMENTWISE)
                    .zip(x.par_chunks(ELEMENTWISE))
                    .for_each(|(o, x)| add(cj, x, o));
            });
        }
    }

    /// `outs[j] = Σ_i c[(i, j)] · entry(slots_i)`: [`combine`](Self::combine) for
    /// every column of `c` in one pass over the history, each with the bits it
    /// has on its own.
    pub fn combine_block<O: AsMut<[f64]> + Send>(
        &self,
        c: ArrayView2<'_, f64>,
        slots: &[usize],
        outs: &mut [O],
    ) -> Result<(), FerricError> {
        self.combinations(c, slots, None, outs)
    }

    fn combinations<O: AsMut<[f64]> + Send>(
        &self,
        c: ArrayView2<'_, f64>,
        slots: &[usize],
        held: Option<(usize, &[f64])>,
        outs: &mut [O],
    ) -> Result<(), FerricError> {
        if c.dim() != (slots.len(), outs.len()) {
            return Err(FerricError::General(format!(
                "{}: coefficients {:?} for {} entries and {} combinations",
                self.store.what(),
                c.dim(),
                slots.len(),
                outs.len()
            )));
        }
        for o in outs.iter_mut() {
            self.check_len(o.as_mut().len())?;
        }
        for o in outs.iter_mut() {
            o.as_mut().fill(0.0);
        }
        let pieces = |k| slots.iter().map(move |&s| (s, k));
        let at: Vec<_> = (0..self.nchunk).flat_map(pieces).collect();
        self.for_each_piece(&at, held, |n, p| {
            let r = self.piece(at[n].1);
            let mut rows: Vec<&mut [f64]> = outs
                .iter_mut()
                .map(|o| &mut o.as_mut()[r.clone()])
                .collect();
            let c = c.row(n % slots.len());
            self.accumulate(&c.to_vec(), p, &mut rows);
        })
    }

    /// The most entries that fit in `bytes`, at least one and at most the
    /// capacity: the panel of [`project_out`](Self::project_out). It depends on
    /// nothing else, so neither do the bits.
    pub fn panel_entries(&self, bytes: usize) -> usize {
        (bytes / (8 * self.nchunk * self.chunk)).clamp(1, self.cap)
    }

    /// `x_j -= Σ_s v_s <v_s, x_j>` over the live entries `v`, for the vectors
    /// `x_j` stored one after another in `x`: one block Gram–Schmidt pass.
    ///
    /// Panels of `panel` entries are taken in slot order and each is removed
    /// from all of `x` before the next, by two GEMMs, `C = V Xᵀ` and
    /// `X -= Cᵀ V`. So an entry's inner products are taken with what the panels
    /// before it left, and each panel is read once. A panel is a view in memory
    /// and one buffer on disk.
    ///
    /// **Bits.** Both products are cut along the vectors into tiles of a fixed
    /// length, one single-threaded GEMM each in parallel, and the tiles'
    /// contributions to `C` are added in order. The result depends on the shape
    /// and on `panel`, not on the tier or the thread count. It is not the bits
    /// of [`dots_with`](Self::dots_with) and [`combine`](Self::combine).
    ///
    /// # Errors
    ///
    /// `x` is not whole vectors; a failed read.
    pub fn project_out(&self, panel: usize, x: &mut [f64]) -> Result<(), FerricError> {
        if self.dim == 0 || x.is_empty() {
            return Ok(());
        }
        if !x.len().is_multiple_of(self.dim) {
            return Err(FerricError::General(format!(
                "{}: a block of {} f64 is not whole vectors of {}",
                self.store.what(),
                x.len(),
                self.dim
            )));
        }
        let shape = (x.len() / self.dim, self.dim);
        let mut x = ArrayViewMut2::from_shape(shape, x).expect("whole vectors");
        let mut buf = Vec::new();
        let (m, panel) = (self.len(), panel.max(1));
        for first in (0..m).step_by(panel) {
            let n = panel.min(m - first);
            self.store
                .with_rows(first * self.nchunk, n * self.nchunk, &mut buf, |rows| {
                    // An entry's chunks are consecutive rows, padded at its end.
                    let rows = rows.to_slice().expect("whole rows are contiguous");
                    let v = ArrayView2::from_shape((n, self.nchunk * self.chunk), rows)
                        .expect("whole entries");
                    subtract_projection(v.slice(s![.., ..self.dim]), x.view_mut());
                })?;
        }
        Ok(())
    }
}

/// `X -= (X Vᵀ) V` for vectors stored as rows, tiled as
/// [`VecHistory::project_out`] says.
fn subtract_projection(v: ArrayView2<'_, f64>, mut x: ArrayViewMut2<'_, f64>) {
    let tile = Axis(1);
    let v_tiles: Vec<_> = v.axis_chunks_iter(tile, PROJECT_TILE).collect();
    // Projections are asked for on a driver and in solvers' own rayon loops.
    let exec = Exec::until_migrated();
    let mut parts: Vec<Array2<f64>> = v_tiles
        .iter()
        .map(|_| Array2::zeros((v.nrows(), x.nrows())))
        .collect();
    let x_tiles = x.axis_chunks_iter(tile, PROJECT_TILE);
    let jobs: Vec<_> = parts.iter_mut().zip(&v_tiles).zip(x_tiles).collect();
    exec.tiles_into(jobs, |((c, vt), xt)| gemm(1.0, vt, &xt.t(), 0.0, c));
    let mut c = Array2::<f64>::zeros((v.nrows(), x.nrows()));
    for part in &parts {
        c += part;
    }
    let x_tiles = x.axis_chunks_iter_mut(tile, PROJECT_TILE);
    exec.tiles_into(v_tiles.iter().zip(x_tiles).collect(), |(vt, mut xt)| {
        gemm(-1.0, &c.t(), vt, 1.0, &mut xt)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_dot(x: &[f64], y: &[f64]) -> f64 {
        let a = ndarray::ArrayView1::from(x);
        let b = ndarray::ArrayView1::from(y);
        (&a * &b).sum()
    }

    #[test]
    fn lane_dot_is_the_ndarray_product_sum_in_pieces() {
        for n in [0usize, 1, 7, 8, 9, 63, 64, 1000, 4099] {
            let x: Vec<f64> = (0..n).map(|k| (k as f64 * 0.731).sin()).collect();
            let y: Vec<f64> = (0..n).map(|k| (k as f64 * 1.13).cos() * 1e3).collect();
            let want = reference_dot(&x, &y).to_bits();
            assert_eq!(LaneDot::dot(&x, &y).to_bits(), want, "n={n}");
            for piece in [8usize, 16, 64] {
                let mut d = LaneDot::default();
                for (xs, ys) in x.chunks(piece).zip(y.chunks(piece)) {
                    d.feed(xs, ys);
                }
                assert_eq!(d.finish().to_bits(), want, "n={n} piece={piece}");
            }
        }
    }

    #[test]
    fn tiers_and_chunking_give_identical_bits() {
        // dim spans several chunks only with a small chunk; exercise the ring with
        // the real chunk and a dim that is not a multiple of 8.
        let dim = 1003;
        let vecs: Vec<Vec<f64>> = (0..7)
            .map(|s| {
                (0..dim)
                    .map(|k| ((s * dim + k) as f64 * 0.017).sin())
                    .collect()
            })
            .collect();
        let mut results = Vec::new();
        for tier in [Tier::Memory, Tier::Disk] {
            let mut h = VecHistory::new(4, dim, "test history", tier).unwrap();
            for v in &vecs {
                h.push(v).unwrap();
            }
            let live = h.logical_order();
            assert_eq!(live.len(), 4);
            let dots = h.dots_with(&live, &vecs[6]).unwrap();
            let mut out = vec![0.0; dim];
            h.combine(&[0.5, -1.25, 2.0, 0.125], &live, &mut out)
                .unwrap();
            let mut last = vec![0.0; dim];
            h.read(h.last_slot(), &mut last).unwrap();
            assert_eq!(last, vecs[6]);
            results.push((dots.iter().map(|d| d.to_bits()).collect::<Vec<_>>(), out));
        }
        assert_eq!(results[0], results[1]);
        // The oldest live entry is the 4th pushed; its dot matches the reference.
        assert_eq!(results[0].0[0], reference_dot(&vecs[3], &vecs[6]).to_bits());
    }

    /// A block combination has the bits of its columns combined one by one, on
    /// both tiers and for vectors on both sides of the serial cut; and a history
    /// of vectors just over one chunk is not padded to two.
    #[test]
    fn block_combination_and_chunk_padding() {
        for dim in [37, SERIAL_DIM + 5, HISTORY_CHUNK + 3] {
            assert!(VecHistory::capacity_elems(3, dim) < 3 * (dim + 16), "{dim}");
            let v = |s: usize| -> Vec<f64> {
                (0..dim)
                    .map(|k| ((s * dim + k) as f64 * 0.013).cos())
                    .collect()
            };
            let c = ndarray::array![[0.5, -1.0], [3.0, 0.25], [-0.75, 1e-3]];
            let want: Vec<Vec<f64>> = (0..2)
                .map(|j| {
                    let mut o = vec![0.0; dim];
                    for i in 0..3 {
                        for (o, x) in o.iter_mut().zip(v(i)) {
                            *o += c[(i, j)] * x;
                        }
                    }
                    o
                })
                .collect();
            for tier in [Tier::Memory, Tier::Disk] {
                let mut h = VecHistory::new(3, dim, "test history", tier).unwrap();
                for s in 0..3 {
                    h.push(&v(s)).unwrap();
                }
                let mut outs = vec![vec![1.0; dim]; 2];
                h.combine_block(c.view(), &[0, 1, 2], &mut outs).unwrap();
                assert!(outs == want, "dim {dim} {tier:?}");
                let d = h.dots_with(&[0, 2], &want[0]).unwrap();
                assert_eq!(d[1].to_bits(), LaneDot::dot(&v(2), &want[0]).to_bits());
            }
        }
    }

    /// A block projection against the same arithmetic in plain loops, over one
    /// tile, several, and entries of two chunks; and its bits on both tiers and
    /// on one thread and three.
    #[test]
    fn block_projection_is_its_loops_on_every_tier_and_thread_count() {
        for dim in [37, 2 * PROJECT_TILE + 5, HISTORY_CHUNK + 3] {
            // About unit length, and not orthogonal to each other.
            let unit = (2.0 / dim as f64).sqrt();
            let v = |s: usize| -> Vec<f64> {
                (0..dim)
                    .map(|k| unit * ((s * dim + k) as f64 * 0.013).cos())
                    .collect()
            };
            // Two vectors that overlap every entry.
            let x: Vec<f64> = (0..2)
                .flat_map(|j| {
                    let w = [v(0), v(1), v(2), v(3)];
                    (0..dim).map(move |k| w[j][k] - 0.5 * w[2][k] + 0.25 * w[3][k])
                })
                .collect();
            for panel in [1, 2, 9] {
                let mut want = x.clone();
                for first in (0..3).step_by(panel) {
                    let block: Vec<Vec<f64>> = (first..(first + panel).min(3)).map(v).collect();
                    for xj in want.chunks_mut(dim) {
                        let c: Vec<f64> = block
                            .iter()
                            .map(|v| v.iter().zip(&*xj).map(|(a, b)| a * b).sum())
                            .collect();
                        for (v, c) in block.iter().zip(&c) {
                            for (o, a) in xj.iter_mut().zip(v) {
                                *o -= c * a;
                            }
                        }
                    }
                }
                // An inner product of vectors no longer than 2 rounds to
                // `2 dim ε` in either order of summation, and reaches an element
                // through one of three entries, whose elements are `unit`.
                let bar = 12.0 * dim as f64 * f64::EPSILON * unit;
                let moved = want.iter().zip(&x).map(|(a, b)| (a - b).abs());
                assert!(moved.fold(0.0, f64::max) > 1e3 * bar, "dim {dim}");

                let mut bits: Vec<Vec<u64>> = Vec::new();
                for (tier, threads) in [(Tier::Memory, 1), (Tier::Memory, 3), (Tier::Disk, 3)] {
                    let mut h = VecHistory::new(3, dim, "test history", tier).unwrap();
                    for s in 0..3 {
                        h.push(&v(s)).unwrap();
                    }
                    let mut got = x.clone();
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    pool.install(|| h.project_out(panel, &mut got)).unwrap();
                    for (a, b) in got.iter().zip(&want) {
                        assert!((a - b).abs() <= bar, "dim {dim} panel {panel}: {a} {b}");
                    }
                    bits.push(got.iter().map(|a| a.to_bits()).collect());
                }
                assert!(bits[0] == bits[1] && bits[1] == bits[2], "dim {dim}");
            }
        }
        let mut h = VecHistory::new(4, 1000, "test history", Tier::Memory).unwrap();
        assert_eq!([0, 16_000, 1 << 30].map(|b| h.panel_entries(b)), [1, 2, 4]);
        h.push(&[1.0; 1000]).unwrap();
        assert!(h.project_out(1, &mut [0.0; 999]).is_err());
    }

    /// The passes that are handed the newest entry have the bits of those that
    /// read it, on both tiers, and on disk they leave it unread. Lengths under
    /// and over the size from which the disk works in the background, and over
    /// two chunks.
    #[test]
    fn the_newest_entry_is_not_read_back() {
        use crate::store::trace::record_io;
        for dim in [1000, 50_001, HISTORY_CHUNK + 9] {
            let v = |s: usize| -> Vec<f64> {
                let x = |k| ((s * dim + k) as f64 * 0.013).cos();
                (0..dim).map(x).collect()
            };
            let c = [0.3, -0.7, 1.4];
            let bits = |x: &[f64]| -> Vec<u64> { x.iter().map(|x| x.to_bits()).collect() };
            let mut seen = Vec::new();
            for tier in [Tier::Memory, Tier::Disk] {
                let ((), files) = record_io(|| {
                    let mut h = VecHistory::new(3, dim, "test history", tier).unwrap();
                    for s in 0..4 {
                        h.push(&v(s)).unwrap();
                    }
                    let (slots, new) = (h.logical_order(), v(3));
                    let dots = h.dots_with_newest(&slots, &new).unwrap();
                    let mut out = vec![1.0; dim];
                    h.combine_with_newest(&c, &slots, &new, &mut out).unwrap();
                    let mut over = new;
                    h.combine_over_newest(&c, &slots, &mut over).unwrap();
                    seen.push([bits(&dots), bits(&out), bits(&over)]);
                });
                if tier == Tier::Disk {
                    // three passes over two entries
                    let chunks = dim.div_ceil(HISTORY_CHUNK) as u64;
                    assert_eq!(files[0].calls.reads, 3 * 2 * chunks, "dim {dim}");
                }
                let mut h = VecHistory::new(3, dim, "test history", tier).unwrap();
                for s in 0..4 {
                    h.push(&v(s)).unwrap();
                }
                let slots = h.logical_order();
                let mut out = vec![0.0; dim];
                h.combine(&c, &slots, &mut out).unwrap();
                let dots = h.dots_with(&slots, &v(3)).unwrap();
                seen.push([bits(&dots), bits(&out), bits(&out)]);
            }
            assert!(seen.iter().all(|s| s == &seen[0]), "dim {dim}");
        }
    }
}
