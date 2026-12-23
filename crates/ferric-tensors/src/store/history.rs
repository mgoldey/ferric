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
//! extrapolation does. Neither depends on the tier or the thread count.

use super::panel::PanelStore;
use super::residency::{Residency, StoreWant, Tier};
use ferric_core::error::FerricError;
use rayon::prelude::*;

/// Elements per stored chunk (8 MB). A multiple of 8 (see [`LaneDot`]).
pub const HISTORY_CHUNK: usize = 1 << 20;

/// Elements per rayon task of the element-wise passes. Each element's arithmetic
/// is independent of it.
const ELEMENTWISE: usize = 1 << 15;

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
        let chunk = HISTORY_CHUNK.min(dim.div_ceil(8) * 8).max(8);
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
        let chunk = HISTORY_CHUNK.min(dim.div_ceil(8) * 8).max(8);
        cap.max(1) * dim.div_ceil(chunk).max(1) * chunk
    }

    /// The [`StoreWant`] of `histories` histories of `cap` vectors of length
    /// `dim` (e.g. 2 for DIIS values and errors), for a method's
    /// [`decide_all`](super::decide_all). In memory it charges
    /// [`capacity_elems`](Self::capacity_elems) per history; on disk, two
    /// stored chunks.
    pub fn want(label: impl Into<String>, cap: usize, dim: usize, histories: usize) -> StoreWant {
        let chunk = HISTORY_CHUNK.min(dim.div_ceil(8) * 8).max(8);
        let rows = histories.max(1) * Self::capacity_elems(cap, dim) / chunk;
        StoreWant::new(label, rows, chunk, 1)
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
                padded.clear();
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

    /// `<entry s, v>` for every slot in `slots`: in parallel over slots in memory,
    /// one slot after another on disk (sequential IO). Same bits either way.
    pub fn dots_with(&self, slots: &[usize], v: &[f64]) -> Result<Vec<f64>, FerricError> {
        match self.tier() {
            Tier::Memory => slots.par_iter().map(|&s| self.dot_with(s, v)).collect(),
            // A history is stored, never recomputed (PanelStore refuses Recompute).
            Tier::Disk | Tier::Recompute => slots.iter().map(|&s| self.dot_with(s, v)).collect(),
        }
    }

    /// `out = Σ_i c_i · entry(slots_i)`, each element accumulated in slot order
    /// from zero (the in-memory DIIS extrapolation's arithmetic).
    pub fn combine(&self, c: &[f64], slots: &[usize], out: &mut [f64]) -> Result<(), FerricError> {
        self.check_len(out.len())?;
        debug_assert!(c.len() >= slots.len());
        let mut buf = Vec::new();
        for k in 0..self.nchunk {
            let r = self.piece(k);
            let o = &mut out[r];
            o.iter_mut().for_each(|x| *x = 0.0);
            for (&ci, &s) in c.iter().zip(slots) {
                self.with_piece(s, k, &mut buf, |p| {
                    o.par_chunks_mut(ELEMENTWISE)
                        .zip(p.par_chunks(ELEMENTWISE))
                        .for_each(|(oc, pc)| {
                            for (y, &x) in oc.iter_mut().zip(pc) {
                                *y += ci * x;
                            }
                        })
                })?;
            }
        }
        Ok(())
    }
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
}
