//! One AO→MO pass for every dressed RI factor a method needs.
//!
//! `B^P_pq = Σ_Q M[P,Q] (c_leftᵀ (Q|μν) c_right)[pq]` for several
//! `(c_left, c_right)` pairs at once, from AO rows that arrive in any
//! blocking: a dense in-core tensor (one block), or a
//! [`ThreeIndexSource`] of any tier (in core, packed, recomputed, spilled
//! to disk).
//!
//! # Bits
//!
//! The MO transform of an aux row reads only that row
//! ([`crate::rimp2::mo_transform_rows`]), so its bits do not depend on the
//! blocking. The dressing sums over `Q` and is k-blocked, so its bits depend
//! on the chunk boundaries: [`DressStream`] places them at multiples of
//! `chunk` in the GLOBAL aux index, buffering a chunk that straddles two
//! source blocks. A source's block size (a function of its budget and tier)
//! therefore never changes the result: memory and disk give the same bits,
//! and a dense tensor gives the bits [`crate::mo_transform::DressedRi`]
//! always gave (chunks of `MO_STREAM_CHUNK` from row 0).

use crate::rimp2::{mo_transform_rows, DressRows};
use ferric_core::FerricError;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ndarray::{s, Array2, ArrayView2, ArrayView3};

/// One requested dressed block: `c_leftᵀ (Q|μν) c_right`, flattened to
/// `nleft·nright` columns.
#[derive(Clone, Copy)]
pub struct MoPair<'a> {
    /// Left MO coefficients `(nao, nleft)`.
    pub left: &'a Array2<f64>,
    /// Right MO coefficients `(nao, nright)`.
    pub right: &'a Array2<f64>,
}

impl<'a> MoPair<'a> {
    /// `(left, right)`.
    pub fn new(left: &'a Array2<f64>, right: &'a Array2<f64>) -> Self {
        MoPair { left, right }
    }

    /// Columns of the flattened block.
    pub fn width(&self) -> usize {
        self.left.ncols() * self.right.ncols()
    }
}

/// Dressed blocks accumulated from AO rows fed in increasing aux order.
pub(crate) struct DressStream<'a> {
    m: &'a Array2<f64>,
    dress: DressRows,
    pairs: &'a [MoPair<'a>],
    band: (usize, usize),
    chunk: usize,
    out: Vec<Array2<f64>>,
    /// MO rows of a chunk that straddles two fed blocks, one per pair
    /// (allocated on first use: a dense tensor never needs them).
    pend: Vec<Array2<f64>>,
    /// Global aux index of the next row to arrive (`None` before the first).
    pos: Option<usize>,
    /// Rows held in `pend`, ending at `pos`.
    pend_len: usize,
}

impl<'a> DressStream<'a> {
    /// Output rows `band` of the dressing `m` (`(nout, naux)`, `MᵀM = V⁻¹`
    /// or its signed/eigen analogue), k-blocked in global aux chunks of
    /// `chunk` rows.
    pub(crate) fn new(
        m: &'a Array2<f64>,
        pairs: &'a [MoPair<'a>],
        band: (usize, usize),
        chunk: usize,
    ) -> Self {
        let rows = band.1 - band.0;
        DressStream {
            m,
            dress: DressRows::of(m),
            pairs,
            band,
            chunk: chunk.max(1),
            out: pairs
                .iter()
                .map(|p| ferric_core::memory::zeros_huge_paged((rows, p.width())))
                .collect(),
            pend: Vec::new(),
            pos: None,
            pend_len: 0,
        }
    }

    fn dress_into(&mut self, q0: usize, k: usize, mo: ArrayView2<'_, f64>) {
        let q1 = q0 + mo.nrows();
        self.dress
            .chunk(self.m, self.band, (q0, q1), &mo, &mut self.out[k]);
    }

    fn flush(&mut self) {
        if self.pend_len == 0 {
            return;
        }
        let q0 = self.pos.expect("rows were fed") - self.pend_len;
        let n = self.pend_len;
        let pend = std::mem::take(&mut self.pend);
        for (k, buf) in pend.iter().enumerate() {
            self.dress_into(q0, k, buf.slice(s![..n, ..]));
        }
        self.pend = pend;
        self.pend_len = 0;
    }

    /// Feed the AO rows `(n, nao, nao)` whose first global aux index is `q0`.
    /// Rows must arrive in order without gaps.
    pub(crate) fn feed(&mut self, q0: usize, ao: ArrayView3<'_, f64>) -> Result<(), FerricError> {
        let pos = *self.pos.get_or_insert(q0);
        if q0 != pos {
            return Err(FerricError::General(format!(
                "dressed MO stream: aux rows from {q0} arrived after rows up to {pos}"
            )));
        }
        let n = ao.shape()[0];
        let mut r = 0;
        while r < n {
            let at = q0 + r;
            let take = (self.chunk - at % self.chunk).min(n - r);
            let rows = ao.slice(s![r..r + take, .., ..]);
            let whole = self.pend_len == 0 && (take == self.chunk || r + take == n);
            if whole && (at + take) % self.chunk == 0 {
                // A whole aligned chunk inside this block: dress it directly.
                for k in 0..self.pairs.len() {
                    let p = self.pairs[k];
                    let mo = mo_transform_rows(rows, p.left, p.right);
                    self.dress_into(at, k, mo.view());
                }
            } else {
                if self.pend.is_empty() {
                    self.pend = self
                        .pairs
                        .iter()
                        .map(|p| Array2::zeros((self.chunk, p.width())))
                        .collect();
                }
                for k in 0..self.pairs.len() {
                    let p = self.pairs[k];
                    let mo = mo_transform_rows(rows, p.left, p.right);
                    self.pend[k]
                        .slice_mut(s![self.pend_len..self.pend_len + take, ..])
                        .assign(&mo);
                }
                self.pend_len += take;
            }
            r += take;
            self.pos = Some(at + take);
            if (at + take) % self.chunk == 0 {
                self.flush();
            }
        }
        Ok(())
    }

    /// The dressed blocks `(band rows, width)`, one per pair, in pair order.
    pub(crate) fn finish(mut self) -> Vec<Array2<f64>> {
        self.flush();
        self.out
    }
}

/// Every pair's dressed block from one pass over `src`: `(band rows, width)`
/// each, in pair order. `band` defaults to all of `m`'s output rows.
pub fn dressed_mo_blocks(
    src: &mut ThreeIndexSource,
    m: &Array2<f64>,
    pairs: &[MoPair<'_>],
    band: Option<(usize, usize)>,
    chunk: usize,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let band = band.unwrap_or((0, m.nrows()));
    let mut stream = DressStream::new(m, pairs, band, chunk);
    src.for_each_block(|blk| stream.feed(blk.p0, blk.data))?;
    Ok(stream.finish())
}

/// [`dressed_mo_blocks`] from a dense AO tensor `(naux, nao, nao)` held in core.
pub fn dressed_mo_blocks_dense(
    eri3_ao: ArrayView3<'_, f64>,
    m: &Array2<f64>,
    pairs: &[MoPair<'_>],
    chunk: usize,
) -> Vec<Array2<f64>> {
    let mut stream = DressStream::new(m, pairs, (0, m.nrows()), chunk);
    stream
        .feed(0, eri3_ao)
        .expect("one block from row 0 is in order");
    stream.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    /// Feeding the same rows in ragged blocks gives the bits of one dense
    /// block: the chunk boundaries are global.
    #[test]
    fn blocking_does_not_change_the_bits() {
        let (naux, nao, chunk) = (23, 5, 4);
        let mut seed = 7u64;
        let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
        let mut m = Array2::from_shape_fn((naux, naux), |_| lcg(&mut seed));
        for p in 0..naux {
            for q in p + 1..naux {
                m[[p, q]] = 0.0; // lower triangular, as L^-1
            }
        }
        let cl = Array2::from_shape_fn((nao, 2), |_| lcg(&mut seed));
        let cr = Array2::from_shape_fn((nao, 3), |_| lcg(&mut seed));
        let pairs = [MoPair::new(&cl, &cr), MoPair::new(&cr, &cr)];
        let dense = dressed_mo_blocks_dense(eri.view(), &m, &pairs, chunk);
        for cuts in [vec![0, 3, 9, 10, 23], vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 23], vec![0, 8, 16, 23]] {
            let mut s = DressStream::new(&m, &pairs, (0, naux), chunk);
            for w in cuts.windows(2) {
                s.feed(w[0], eri.slice(s![w[0]..w[1], .., ..])).unwrap();
            }
            let got = s.finish();
            for (a, b) in got.iter().zip(&dense) {
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "cuts {cuts:?}"
                );
            }
        }
        let mut s = DressStream::new(&m, &pairs, (0, naux), chunk);
        s.feed(0, eri.slice(s![0..3, .., ..])).unwrap();
        assert!(s.feed(4, eri.slice(s![4..6, .., ..])).is_err());
    }
}
