//! The kernels of the AO→MO pass over a three-index tensor: one auxiliary
//! row's half-transform, and the metric dressing of a chunk of rows.

use ferric_tensors::grid::{Grid, AUX_BLOCK, DRESS_ROWS};
use ndarray::Array2;

/// Below this per-chunk work size (`qc * nleft * nright`, the number of scalar
/// multiply-adds the per-q GEMM pair touches) the per-q MO-transform loop runs
/// serially — rayon dispatch overhead swamps the win on small jobs. Measured
/// (min-of-5, release, 12-core/loaded box, originally in `oo_rimp2.rs` before
/// this streamer was promoted to a shared module): at qc=116, nao=nmo=24
/// (water/cc-pVDZ scale, work=116*24²=66,816) serial 368µs vs rayon 283µs —
/// a real but noisy ~1.3x win with a long rayon tail under contention. At
/// qc=256, nao=nmo=80 (work=256*80²=1,638,400) serial 19.4ms vs rayon
/// 7.2ms — a clean ~2.7x win. The threshold sits an order of magnitude above
/// the small-noisy point and well below the large-clean-win point.
pub(crate) const PAR_MO_TRANSFORM_WORK_THRESHOLD: usize = 200_000;

/// Aux-row chunk for the streamed MO transform + metric dressing. Caps the
/// MO-transformed transient at `MO_STREAM_CHUNK · width · 8` bytes regardless
/// of the raw source's block size (the in-core backend serves one block
/// spanning all of naux, which would otherwise reintroduce a full-size
/// transient). 256 keeps the dressing GEMM's inner dimension wide (k = 256)
/// while bounding the panel.
///
/// # Why this is a compile-time constant, not a budget-derived width
///
/// The dressing step accumulates each chunk into the same output (`β = 1`), so
/// the chunk is the k-blocking of that sum: another chunk groups the terms
/// differently and moves the last bits. A width that followed the budget would
/// make an RI-MP2 energy depend on the memory it was given. The transient is
/// at most `256 · width · 8` bytes and never larger than the output it fills,
/// so a smaller one would reclaim little.
///
/// A multiple of the auxiliary grid's block
/// ([`ferric_tensors::grid::AUX_BLOCK`]), so a chunk of a triangular factor
/// starts on a block of output rows.
///
/// The MO-transform loop that fills the chunk writes one disjoint output row
/// per `q` and accumulates nothing, so only the dressing constrains this value.
pub const MO_STREAM_CHUNK: usize = 256;

/// Bytes of the `mo_blk` chunk an unbudgeted [`crate::mo_stream::stream_dressed_mo_band`] holds
/// beside its output: at most `MO_STREAM_CHUNK` aux rows of `width` MO pairs
/// (fewer when `naux` is smaller). A memory planner adds it to the source and
/// the output, which are the two large planes of the stream.
pub fn mo_stream_scratch_bytes(naux: usize, width: usize) -> usize {
    MO_STREAM_CHUNK
        .min(naux.max(1))
        .saturating_mul(width)
        .saturating_mul(8)
}

/// The rows of a dressing matrix that can be nonzero, column by column, so
/// the MO stream's `b[P,:] += M[P, Qchunk] · mo[Qchunk,:]` skips the rows that
/// are zero over a whole chunk. For the Cholesky factor `M = L⁻¹` (lower
/// triangular, its upper triangle stored as exact zeros) a chunk starting at
/// `q0` touches only the rows `P ≥ q0`, which halves the dressing GEMM over
/// the stream; a dense `M` (the eigh/erf `V^{-1/2}`, a fitting identity)
/// keeps every row.
///
/// Exact: a skipped row receives `Σ 0·x = 0` in the dense product, so leaving
/// it out changes no value. The rows run in blocks of a fixed height
/// (counted from global aux row 0), one GEMM each, and a block that is only
/// partly zero runs whole, so the GEMMs of a kept row do not depend on which
/// rows are skipped or on the rows the output band holds beyond its block.
pub(crate) struct DressRows {
    /// `first[q]` = the first row with `M[row, q] != 0`, or `nrows` if none.
    first: Vec<usize>,
    /// Output rows per GEMM.
    height: usize,
}

impl DressRows {
    /// GEMMs of [`DRESS_ROWS`] output rows, for an output held whole.
    pub(crate) fn of(m: &Array2<f64>) -> Self {
        Self::of_height(m, DRESS_ROWS)
    }

    /// GEMMs of one auxiliary block, for an output that may be held in panels
    /// of whole auxiliary blocks: the same bits whatever the panel height.
    pub(crate) fn in_aux_panels(m: &Array2<f64>) -> Self {
        Self::of_height(m, AUX_BLOCK)
    }

    fn of_height(m: &Array2<f64>, height: usize) -> Self {
        let first = m
            .columns()
            .into_iter()
            .map(|col| col.iter().position(|&x| x != 0.0).unwrap_or(m.nrows()))
            .collect();
        Self { first, height }
    }

    /// `b[P - band_p0, :] += m[P, q0..q1] · mo` for the output rows `P` in
    /// `[band_p0, band_p1)` that can be nonzero for this chunk: one GEMM per
    /// block of `height` rows and `tile` columns, the column tiles over
    /// the rayon pool.
    pub(crate) fn chunk(
        &self,
        (m, tile): (&Array2<f64>, usize),
        (band_p0, band_p1): (usize, usize),
        (q0, q1): (usize, usize),
        mo: &ndarray::ArrayView2<'_, f64>,
        mut b: ndarray::ArrayViewMut2<'_, f64>,
    ) {
        let row0 = self.first[q0..q1]
            .iter()
            .copied()
            .min()
            .unwrap_or(band_p1)
            .clamp(band_p0, band_p1);
        if row0 == band_p1 {
            return;
        }
        let grid = Grid::new(m.nrows(), self.height);
        let row0 = grid.cover(row0, band_p1).0.max(band_p0);
        let msub = m.slice(ndarray::s![row0..band_p1, q0..q1]);
        let out = b.slice_mut(ndarray::s![row0 - band_p0.., ..]);
        grid.par_gemm_rows((row0, tile), 1.0, &msub, mo, 1.0, out);
    }
}

/// MO-transform raw AO rows: `mo[q, l·nright + r] = (c_leftᵀ (Q|μν) c_right)[l, r]`
/// for each row `q` of `rows` (shape `(qc, nao, nao)`), returned as
/// `(qc, nleft·nright)`.
///
/// The per-row kernel of [`crate::mo_stream::stream_dressed_mo_band`] and of the MPI
/// aux-band fill (`crate::mpi_rimp2`): each row is two BLAS3 products on its
/// own AO slab and writes its own output row, so a row's bits do not depend
/// on which other rows share the call, the chunking, or the thread count.
/// Above [`PAR_MO_TRANSFORM_WORK_THRESHOLD`] the rows fan out over rayon with
/// BLAS pinned to one thread.
pub(crate) fn mo_transform_rows(
    rows: ndarray::ArrayView3<'_, f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
) -> Array2<f64> {
    mo_transform_pair(rows, crate::mo_factors::MoPair::new(c_left, c_right))
}

/// [`mo_transform_rows`] of one pair, on its own grid of left orbitals.
pub(crate) fn mo_transform_pair(
    rows: ndarray::ArrayView3<'_, f64>,
    pair: crate::mo_factors::MoPair<'_>,
) -> Array2<f64> {
    let mut mo = Array2::zeros((rows.shape()[0], pair.width()));
    mo_transform_pairs_into(rows, &[pair], &mut [mo.view_mut()]);
    mo
}

/// [`mo_transform_rows`] for several pairs at once, written over `outs[k]`
/// `(qc, nleft·nright)` for `pairs[k]`. Pairs with the same (one and the same array) `c_left` share the
/// first product of each row, which one worker holds for one row at a time
/// (one block of [`crate::mo_factors::HALF_BLOCK`] left orbitals by `nao`): a
/// row's bits are those of the pair transformed alone. A pair that wants some
/// of its left orbitals runs the whole blocks that hold them, so an orbital's
/// bits do not depend on the others that are wanted.
///
/// Both products run one GEMM per block of left orbitals; a pair with blocks of
/// its own ([`crate::mo_factors::MoPair::on_left_grid`]) runs the wanted
/// orbitals alone.
///
/// Each row of `rows` owns its output rows and reads only its own AO slab.
/// Serial below [`PAR_MO_TRANSFORM_WORK_THRESHOLD`], over rayon with BLAS at
/// one thread above. No plan counts the scratch of a worker, a half-transformed
/// block and one of its products: at most `8 · 64 · (nao + nright)` bytes.
pub(crate) fn mo_transform_pairs_into(
    rows: ndarray::ArrayView3<'_, f64>,
    pairs: &[crate::mo_factors::MoPair<'_>],
    outs: &mut [ndarray::ArrayViewMut2<'_, f64>],
) {
    let qc = rows.shape()[0];
    let width: usize = pairs.iter().map(|p| p.width()).sum();
    assert_eq!(pairs.len(), outs.len(), "one output per pair");
    let mut jobs: Vec<Vec<ndarray::ArrayViewMut1<'_, f64>>> =
        (0..qc).map(|_| Vec::with_capacity(pairs.len())).collect();
    for (p, out) in pairs.iter().zip(outs) {
        assert_eq!(out.dim(), (qc, p.width()), "MO rows of another shape");
        for (job, row) in jobs.iter_mut().zip(out.outer_iter_mut()) {
            job.push(row);
        }
    }
    let lead = crate::mo_factors::shared_left(pairs);
    // Each leading pair's left coefficients per grid block, copied so that a
    // block has one memory layout whatever panel it was sliced from.
    let lefts: Vec<Vec<(usize, usize, Array2<f64>)>> = pairs
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if lead[k] != k {
                return Vec::new();
            }
            p.left_blocks()
                .into_iter()
                .map(|(l0, l1)| (l0, l1, p.left.slice(ndarray::s![.., l0..l1]).to_owned()))
                .collect()
        })
        .collect();
    let transform_row = |q: usize, outs: &mut [ndarray::ArrayViewMut1<'_, f64>]| {
        for (first, p) in pairs.iter().enumerate().filter(|&(k, _)| lead[k] == k) {
            // Contract the SMALLER MO index (c_left, typically nocc) first:
            // half = c_left^T (Q|μν) is (nleft, nao), costing nao^2*nleft;
            // then half·c_right is (nleft, nright), costing nao*nleft*nright.
            // The other order costs nao^2*nright first, nright/nleft times
            // more on the dominant GEMM (~14x at benzene/aug-cc-pVTZ,
            // nocc=15 vs nvir=393). PySCF's ao2mo (nr_ao2mo.c), Psi4's DFMP2
            // form_Aia and NWChem's XF3cI_Step12b also take the occupied index
            // first, as does the SCF DF-K build (df_k.rs, build_from_occ_impl).
            for &(b0, b1, ref left) in &lefts[first] {
                let ao = rows.slice(ndarray::s![q, .., ..]);
                let mut half = Array2::zeros((b1 - b0, ao.ncols()));
                ferric_core::linalg::gemm(1.0, &left.t(), &ao, 0.0, &mut half);
                let (l0, l1) = p.rows();
                let (lo, hi) = (b0.max(l0), b1.min(l1));
                for k in (first..pairs.len()).filter(|&k| lead[k] == first) {
                    let nright = pairs[k].right.ncols();
                    let mo = half.dot(pairs[k].right); // (b1 - b0, nright)
                    let mut out = outs[k]
                        .slice_mut(ndarray::s![(lo - l0) * nright..(hi - l0) * nright])
                        .into_shape_with_order((hi - lo, nright))
                        .expect("an output row is contiguous");
                    out.assign(&mo.slice(ndarray::s![lo - b0..hi - b0, ..]));
                }
            }
        }
    };
    if qc * width < PAR_MO_TRANSFORM_WORK_THRESHOLD {
        for (q, outs) in jobs.iter_mut().enumerate() {
            transform_row(q, outs);
        }
    } else {
        use rayon::prelude::*;
        // Pin BLAS to 1 for the fan-out: a caller may have raised the
        // serial-section count around this whole function (gw mo_b).
        ferric_integrals::blas_threads::with_blas_threads(1, || {
            jobs.par_iter_mut()
                .enumerate()
                .for_each(|(q, outs)| transform_row(q, outs));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random (rows, cols) matrix in [-1, 1).
    fn lcg_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
        let mut s = seed;
        Array2::from_shape_fn((rows, cols), |_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
    }

    /// The row-skipping dressing gives the bits of the dressing that skips
    /// nothing, and a band of whole grid blocks the rows of the full output:
    /// for a lower triangular `M` (the Cholesky `L⁻¹`) and for a dense one,
    /// over chunks that straddle the diagonal. FAILS if a skipped row could be
    /// nonzero (a wrong `first` row) or if a GEMM's rows follow the skip or the
    /// band.
    #[test]
    fn dress_rows_skip_and_band_keep_every_bit() {
        let (n, width, tile) = (300, 70, 32);
        let dense = lcg_matrix(n, n, 1);
        let mut lower = dense.clone();
        for i in 0..n {
            for j in (i + 1)..n {
                lower[[i, j]] = 0.0;
            }
        }
        let mo_all = lcg_matrix(n, width, 2);
        for m in [&lower, &dense] {
            let run = |dress: &DressRows, band: (usize, usize)| {
                let mut out = Array2::<f64>::zeros((band.1 - band.0, width));
                for (q0, q1) in [(0, 64), (64, 91), (91, 256), (256, n)] {
                    let mo = mo_all.slice(ndarray::s![q0..q1, ..]);
                    dress.chunk((m, tile), band, (q0, q1), &mo, out.view_mut());
                }
                out
            };
            let every_row = DressRows {
                first: vec![0; n],
                height: AUX_BLOCK,
            };
            let all = run(&every_row, (0, n));
            let want = m.dot(&mo_all);
            assert!(all.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-11));
            for band in [(0, n), (128, n), (128, 256), (256, n)] {
                let rows = all.slice(ndarray::s![band.0..band.1, ..]);
                assert!(
                    run(&DressRows::in_aux_panels(m), band) == rows,
                    "band {band:?}"
                );
            }
        }
        assert_eq!(DressRows::of(&lower).first[5], 5);
        assert!(DressRows::of(&dense).first.iter().all(|&r| r == 0));
    }
}
