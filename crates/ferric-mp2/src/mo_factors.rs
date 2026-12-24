//! One AO→MO pass for every dressed RI factor a method needs.
//!
//! `B^P_pq = Σ_Q M[P,Q] (c_leftᵀ (Q|μν) c_right)[pq]` for several
//! `(c_left, c_right)` pairs at once, from AO rows that arrive in any
//! blocking: a dense in-core tensor (one block), or a
//! `ThreeIndexSource` of any tier (in core, packed, recomputed, spilled
//! to disk).
//!
//! # Bits
//!
//! Every GEMM runs on a fixed grid ([`ferric_tensors::grid`]), so neither a
//! source's block size, nor a panel height, nor a tier changes a bit:
//!
//! - the MO transform of an aux row reads only that row
//!   (`crate::rimp2::mo_transform_rows`), its left orbitals in blocks of
//!   `HALF_BLOCK`;
//! - the dressing sums over `Q` in chunks at multiples of `chunk` in the
//!   GLOBAL aux index (`DressStream` buffers a chunk that straddles two source
//!   blocks), its output rows in blocks of the auxiliary grid and its columns
//!   in blocks of whole left orbitals ([`MoPair::dress_grid`](crate::mo_factors::MoPair::dress_grid));
//! - the pair loop forms `g_i` in blocks of whole right orbitals
//!   (`pair_grid`); the energy loops fan their pair arithmetic out over the same
//!   blocks (`pair_tiles`), and fold each `i`'s pair values in ascending `j`.
//!
//! A panel that holds part of a block of left orbitals is computed with the
//! rest of its block and keeps its own part, unless the pair has blocks of its
//! own ([`MoPair::on_left_grid`](crate::mo_factors::MoPair::on_left_grid)).

use crate::rimp2::{mo_transform_pairs_into, pair_gemm, pair_grid, DressRows};
use ferric_core::FerricError;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_tensors::grid::{Grid, MIN_FREE_EXTENT};
use ferric_tensors::store::{PanelStore, Panels, Residency, Tier};
use ndarray::{
    s, Array2, ArrayBase, ArrayView2, ArrayView3, ArrayViewMut2, Axis, CowArray, DataMut, Ix2,
    OwnedRepr,
};

/// Left orbitals per GEMM of the MO transform. A half transform packs the
/// whole `nao × nao` row for each GEMM, so blocks are as tall as a molecule's
/// occupied space usually is: one block, one packing.
pub(crate) const HALF_BLOCK: usize = 64;

/// One requested dressed block: `c_leftᵀ (Q|μν) c_right` for the left orbitals
/// `rows`, flattened to `rows·nright` columns.
#[derive(Clone, Copy)]
pub struct MoPair<'a> {
    /// Left MO coefficients `(nao, nleft)`.
    pub left: &'a Array2<f64>,
    /// Right MO coefficients `(nao, nright)`.
    pub right: &'a Array2<f64>,
    /// The left orbitals `[l0, l1)` wanted (all of `left`'s columns from
    /// [`new`](Self::new)).
    rows: (usize, usize),
    /// Left orbitals per block of GEMMs, where the pair has a width of its own
    /// ([`Self::on_left_grid`]).
    grid: Option<usize>,
}

/// Rows per GEMM block of a factor whose panels are cut along a free orbital
/// index ([`MoPair::on_left_grid`]): wide enough for the half-transform's
/// GEMM to outweigh its packing.
pub const ROW_GRID: usize = 16;

impl<'a> MoPair<'a> {
    /// `(left, right)`, every left orbital.
    pub fn new(left: &'a Array2<f64>, right: &'a Array2<f64>) -> Self {
        MoPair {
            left,
            right,
            rows: (0, left.ncols()),
            grid: None,
        }
    }

    /// `(left, right)` with every GEMM of the transform and the dressing run
    /// on blocks of `grid` left orbitals counted from the first. Panels
    /// ([`ov_panels`]) of whole blocks have the bits of the whole factor, with
    /// no scratch beside them. A panel that cuts a block runs on its own rows
    /// alone, which moves rounding, so its caller records it
    /// ([`note_grid_panels`]).
    pub fn on_left_grid(left: &'a Array2<f64>, right: &'a Array2<f64>, grid: usize) -> Self {
        MoPair {
            grid: Some(grid.max(1)),
            ..Self::new(left, right)
        }
    }

    /// The left orbitals `[l0, l1)` of this pair: the same rows, bit for bit,
    /// as in the whole block.
    #[must_use]
    pub fn with_rows(self, l0: usize, l1: usize) -> Self {
        let rows = (l0, l1);
        MoPair { rows, ..self }
    }

    /// The wanted left orbitals `[l0, l1)`.
    #[must_use]
    pub fn rows(&self) -> (usize, usize) {
        self.rows
    }

    /// Columns of the flattened block.
    pub fn width(&self) -> usize {
        (self.rows.1 - self.rows.0) * self.right.ncols()
    }

    /// The blocks of left orbitals the half-transform runs on, over the wanted
    /// ones: whole blocks of [`HALF_BLOCK`] that contain them, or, for a pair
    /// with a width of its own, those blocks cut at the wanted rows.
    pub(crate) fn left_blocks(&self) -> Vec<(usize, usize)> {
        let (l0, l1) = self.rows;
        let grid = Grid::new(self.left.ncols(), self.grid.unwrap_or(HALF_BLOCK));
        let (c0, c1) = match self.grid {
            Some(_) => (l0, l1),
            None => grid.cover(l0, l1),
        };
        grid.within(c0, c1).collect()
    }

    /// The blocks of left orbitals the dressing's columns are cut in: the
    /// pair's own, else those of its shape.
    #[must_use]
    pub fn dress_grid(&self) -> Grid {
        let (nleft, nright) = (self.left.ncols(), self.right.ncols());
        match self.grid {
            Some(own) => Grid::new(nleft, own),
            None => dress_grid(nleft, nright),
        }
    }

    /// The left orbitals to form for a panel of the wanted ones: whole blocks
    /// of the dressing, or the wanted ones alone for a pair with a width of its
    /// own.
    fn formed_rows(&self) -> (usize, usize) {
        let (l0, l1) = self.rows;
        match self.grid {
            Some(_) => (l0, l1),
            None => self.dress_grid().cover(l0, l1),
        }
    }

    /// Columns of one dressing GEMM.
    fn dress_cols(&self) -> usize {
        self.dress_grid().block() * self.right.ncols()
    }
}

/// The blocks of left orbitals (`nright` columns each) the columns of a
/// dressed `(naux, nleft·nright)` factor are cut in: whole orbitals, at least
/// [`MIN_FREE_EXTENT`] columns.
pub fn dress_grid(nleft: usize, nright: usize) -> Grid {
    Grid::of_items(nleft, nright, MIN_FREE_EXTENT)
}

/// Bytes [`ov_panels`] forms beside a panel of `rows` of the `nleft` rows of a
/// pair without blocks of its own: the whole dressing blocks a cut panel lies
/// in, one panel at a time. 0 when the panels are whole blocks.
pub fn cut_panel_bytes(naux: usize, (nleft, nright): (usize, usize), rows: usize) -> usize {
    dress_grid(nleft, nright)
        .cut_cover(rows)
        .saturating_mul(nright)
        .saturating_mul(naux)
        .saturating_mul(8)
}

/// Bytes the pair loop ([`ov_pair_loop_signed`]) gathers a block of right
/// orbitals in when panels of `rows` of the factor's `nocc` cut the blocks of
/// `pair_grid`; one block at a time. 0 for panels of whole blocks.
pub fn gathered_pair_bytes(naux: usize, (nocc, nvir): (usize, usize), rows: usize) -> usize {
    let grid = pair_grid(nocc, nvir);
    if grid.cut_cover(rows) == 0 {
        return 0;
    }
    let cols = grid.widest().saturating_mul(nvir);
    naux.saturating_mul(cols).saturating_mul(8)
}

/// For each pair, the first pair with the same (one and the same array) left
/// coefficients, the same rows of them and the same blocks: pairs that share
/// them (`ov` and `oo` share `c_occ`) share the first half-transform `c_leftᵀ (Q|μν)` of each row
/// ([`crate::rimp2::mo_transform_pairs_into`]).
pub(crate) fn shared_left(pairs: &[MoPair<'_>]) -> Vec<usize> {
    (0..pairs.len())
        .map(|k| {
            (0..k)
                .find(|&j| {
                    std::ptr::eq(pairs[j].left, pairs[k].left)
                        && (pairs[j].rows, pairs[j].grid) == (pairs[k].rows, pairs[k].grid)
                })
                .unwrap_or(k)
        })
        .collect()
}

/// Dressed blocks accumulated from AO rows fed in increasing aux order, into
/// arrays of its own ([`new`](Self::new)) or the caller's
/// ([`over`](Self::over)).
pub(crate) struct DressStream<'a, S: DataMut<Elem = f64> = OwnedRepr<f64>> {
    m: &'a Array2<f64>,
    dress: DressRows,
    /// The pairs [`feed`](Self::feed) transforms AO rows with (empty for a
    /// stream fed MO rows through [`feed_mo`](Self::feed_mo)).
    pairs: &'a [MoPair<'a>],
    /// Columns of each output block.
    widths: Vec<usize>,
    /// Columns of each output block's dressing GEMMs.
    tiles: Vec<usize>,
    band: (usize, usize),
    chunk: usize,
    out: Vec<ArrayBase<S, Ix2>>,
    /// MO rows of a chunk that straddles two fed blocks or whose pairs are
    /// formed together, one per pair (allocated on first use).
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
        let shapes = pairs.iter().map(|p| (p.width(), p.dress_cols())).collect();
        let mut s = Self::of_widths(m, shapes, band, chunk);
        s.pairs = pairs;
        s
    }

    /// A stream fed MO rows already transformed ([`feed_mo`](Self::feed_mo)),
    /// one output block per `(width, columns per dressing GEMM)` of `shapes`.
    pub(crate) fn of_widths(
        m: &'a Array2<f64>,
        shapes: Vec<(usize, usize)>,
        band: (usize, usize),
        chunk: usize,
    ) -> Self {
        let rows = band.1 - band.0;
        let out = shapes.iter().map(|&(w, _)| zeroed(rows, w)).collect();
        let tiles = shapes.iter().map(|&(_, t)| t).collect();
        Self::over(m, out, tiles, band, chunk)
    }
}

/// A zeroed output block.
fn zeroed(rows: usize, width: usize) -> Array2<f64> {
    ferric_core::memory::zeros_huge_paged((rows, width))
}

impl<'a, S: DataMut<Elem = f64>> DressStream<'a, S> {
    /// A stream that adds the dressed rows `band` to the blocks `out`, which
    /// must arrive zeroed, `tiles[k]` columns of block `k` per GEMM; set
    /// `pairs` to [`feed`](Self::feed) it AO rows.
    fn over(
        m: &'a Array2<f64>,
        out: Vec<ArrayBase<S, Ix2>>,
        tiles: Vec<usize>,
        band: (usize, usize),
        chunk: usize,
    ) -> Self {
        DressStream {
            m,
            dress: DressRows::of(m),
            pairs: &[],
            widths: out.iter().map(ArrayBase::ncols).collect(),
            tiles,
            out,
            band,
            chunk: chunk.max(1),
            pend: Vec::new(),
            pos: None,
            pend_len: 0,
        }
    }

    fn dress_into(&mut self, q0: usize, k: usize, mo: ArrayView2<'_, f64>) {
        let (q, tile) = ((q0, q0 + mo.nrows()), self.tiles[k]);
        self.dress
            .chunk((self.m, tile), self.band, q, &mo, self.out[k].view_mut());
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
    /// Rows must arrive in order without gaps. Pairs sharing `c_left` share
    /// its half-transform, so their MO rows are formed together.
    pub(crate) fn feed(&mut self, q0: usize, ao: ArrayView3<'_, f64>) -> Result<(), FerricError> {
        let pairs = self.pairs;
        let whole = |k: usize, r: std::ops::Range<usize>| {
            let rows = ao.slice(s![r, .., ..]);
            let mut mo = Array2::zeros((rows.shape()[0], pairs[k].width()));
            mo_transform_pairs_into(rows, &pairs[k..=k], &mut [mo.view_mut()]);
            CowArray::from(mo)
        };
        let shared = shared_left(pairs).iter().enumerate().any(|(k, &l)| k != l);
        self.feed_with(q0, ao.shape()[0], (!shared).then_some(whole), |r, outs| {
            mo_transform_pairs_into(ao.slice(s![r, .., ..]), pairs, outs)
        })
    }

    /// Feed MO rows already transformed, one `(n, width_k)` block per output
    /// block, whose first global aux index is `q0`: the dressing alone, with
    /// the same global chunk edges as [`feed`](Self::feed).
    pub(crate) fn feed_mo(
        &mut self,
        q0: usize,
        mo: &[ArrayView2<'_, f64>],
    ) -> Result<(), FerricError> {
        if mo.len() != self.widths.len() {
            return Err(FerricError::General(format!(
                "dressed MO stream: {} MO blocks for {} outputs",
                mo.len(),
                self.widths.len()
            )));
        }
        let n = mo.first().map_or(0, |b| b.nrows());
        self.feed_with(
            q0,
            n,
            Some(|k: usize, r: std::ops::Range<usize>| CowArray::from(mo[k].slice(s![r, ..]))),
            |r, outs| {
                for (out, mo) in outs.iter_mut().zip(mo) {
                    out.assign(&mo.slice(s![r.clone(), ..]));
                }
            },
        )
    }

    /// The chunking shared by [`feed`](Self::feed) and
    /// [`feed_mo`](Self::feed_mo): `mo_of(k, rows)` gives output `k`'s MO rows
    /// for the local rows `rows` of the `n` fed, one output at a time, where a
    /// whole chunk lies in this block; `mo_into(rows, outs)` writes those of
    /// every output into the chunk held in `pend`, where it straddles two
    /// blocks or `mo_of` is `None`.
    fn feed_with<'m>(
        &mut self,
        q0: usize,
        n: usize,
        mo_of: Option<impl Fn(usize, std::ops::Range<usize>) -> CowArray<'m, f64, Ix2>>,
        mo_into: impl Fn(std::ops::Range<usize>, &mut [ArrayViewMut2<'_, f64>]),
    ) -> Result<(), FerricError> {
        let pos = *self.pos.get_or_insert(q0);
        if q0 != pos {
            return Err(FerricError::General(format!(
                "dressed MO stream: aux rows from {q0} arrived after rows up to {pos}"
            )));
        }
        let mut r = 0;
        while r < n {
            let at = q0 + r;
            let take = (self.chunk - at % self.chunk).min(n - r);
            let end = at + take;
            let closes = end.is_multiple_of(self.chunk) || end == self.m.ncols();
            // Once a chunk buffer exists it takes every chunk, so a pass
            // holds one chunk, not a second beside it.
            let direct = mo_of.as_ref().filter(|_| self.pend.is_empty() && closes);
            if let Some(mo_of) = direct {
                // The rest of a global chunk (or of the aux basis, whose last
                // chunk is short) lies inside this block: dress it directly.
                for k in 0..self.widths.len() {
                    let mo = mo_of(k, r..r + take);
                    self.dress_into(at, k, mo.view());
                }
            } else {
                if self.pend.is_empty() {
                    // A small aux basis has fewer rows than one chunk.
                    let rows = self.chunk.min(self.m.ncols());
                    self.pend = self
                        .widths
                        .iter()
                        .map(|&w| Array2::zeros((rows, w)))
                        .collect();
                }
                let at = self.pend_len..self.pend_len + take;
                let pend = self.pend.iter_mut();
                let mut outs: Vec<_> = pend.map(|p| p.slice_mut(s![at.clone(), ..])).collect();
                mo_into(r..r + take, &mut outs);
                self.pend_len += take;
            }
            r += take;
            self.pos = Some(at + take);
            if (at + take).is_multiple_of(self.chunk) {
                self.flush();
            }
        }
        Ok(())
    }

    /// The dressed blocks `(band rows, width)`, one per pair, in pair order.
    pub(crate) fn finish(mut self) -> Vec<ArrayBase<S, Ix2>> {
        self.flush();
        self.out
    }
}

/// The budget to build an AO `(P|μν)` source at when `beside` bytes stay
/// allocated next to it and its stream fills MO chunks of `width` pairs
/// ([`crate::rimp2::mo_stream_scratch_bytes`]): what the two leave of
/// `budget`.
///
/// The source takes the largest tier its budget admits, so one built at the
/// whole budget leaves nothing for the MO tensors streamed out of it. They
/// have no smaller tier or a costlier one; the source spills. Reads shapes
/// and the budget only, and the source's tier changes no bit (see "Bits"
/// above).
pub fn ao_source_budget_beside(budget: usize, beside: usize, naux: usize, width: usize) -> usize {
    budget
        .saturating_sub(beside)
        .saturating_sub(crate::rimp2::mo_stream_scratch_bytes(naux, width))
}

/// `source_budget` raised to two blocks of `MIN_SPLIT_SOURCE_ROWS` aux rows
/// (never above `budget`): for a source beside tensors that have no smaller
/// tier, where the exact remainder can be nothing. The run is admitted on
/// those tensors, so a spilled source streams in blocks of a few rows rather
/// than one row at a time.
pub fn usable_source_budget(
    source_budget: usize,
    (naux, nao): (usize, usize),
    budget: usize,
) -> usize {
    source_budget.max(least_source_bytes(naux, nao)).min(budget)
}

/// Two blocks of [`MIN_SPLIT_SOURCE_ROWS`] raw aux rows, or the whole tensor.
pub(crate) fn least_source_bytes(naux: usize, nao: usize) -> usize {
    (2 * MIN_SPLIT_SOURCE_ROWS)
        .min(naux)
        .saturating_mul(nao)
        .saturating_mul(nao)
        .saturating_mul(8)
}

/// The budget to build an AO `(naux, nao, nao)` [`ThreeIndexSource`] at under
/// the storage policy: `budget` itself, or under `storage = "disk"` or
/// `"recompute"` one byte below the packed in-core tensor, so the source
/// leaves memory (its spill tier, blocks on scratch disk) whatever the
/// budget. The AO→MO stream chunks at global aux multiples, so the source's
/// tier never changes the bits of what is read from it.
pub fn ao_source_budget(budget: usize, naux: usize, nao: usize) -> Result<usize, FerricError> {
    use ferric_tensors::store::{storage_policy, StoragePolicy};
    Ok(match storage_policy()? {
        StoragePolicy::Disk | StoragePolicy::Recompute => {
            let packed = naux
                .saturating_mul(nao.saturating_mul(nao + 1) / 2)
                .saturating_mul(8);
            budget.min(packed.saturating_sub(1)).max(1)
        }
        _ => budget,
    })
}

/// The raw AO `(P|μν)` source of `op` under `budget` bytes and the storage
/// policy ([`ao_source_budget`]): in core, or spilled to scratch disk when the
/// budget does not hold it or `[memory] storage` keeps it off memory.
pub fn ao_source(
    op: ferric_integrals::operator::Operator,
    obs: &ferric_integrals::basis_bridge::PreparedBasis,
    dfbs: &ferric_integrals::basis_bridge::PreparedBasis,
    budget: usize,
) -> Result<ThreeIndexSource, FerricError> {
    let budget = ao_source_budget(budget, dfbs.nbasis(), obs.nbasis())?;
    ThreeIndexSource::build(op, obs, dfbs, budget)
}

/// What a tensor streamed out of an AO source holds, in bytes, for
/// [`split_ao_source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamedBytes {
    /// The whole tensor.
    pub whole: usize,
    /// The MO chunk the one pass that fills it whole holds.
    pub chunk: usize,
    /// The narrowest panels it runs in, all that are live at once.
    pub floor: usize,
}

/// A budget divided between an AO source and the tensor streamed out of it
/// ([`split_ao_source`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSplit {
    /// The budget to build the AO source at.
    pub source_budget: usize,
    /// Everything beside the streamed tensor, the source included: the
    /// `resident` of [`rows_residency`].
    pub beside: usize,
}

/// Aux rows of a spilled source's block (two are live) below which
/// [`split_ao_source`] prefers a panelled output to a narrower block.
const MIN_SPLIT_SOURCE_ROWS: usize = 32;

/// Divide `budget` between the AO source `(naux, nao²)` and a tensor `t`
/// streamed out of it, both live beside `resident` bytes.
///
/// * The tensor whole, and the source what is left (in core when that holds
///   it, else spilled), as long as that is a usable source.
/// * Else the tensor in panels: the source in core when it fits beside the
///   narrowest ones (each panel is a pass over it), otherwise spilled in half
///   the room, so the panels get the other half.
///
/// Reads shapes and the budget only, never the pool: panel heights follow
/// from it. The source's own tier changes no bit.
pub fn split_ao_source(
    (naux, nao): (usize, usize),
    t: StreamedBytes,
    resident: usize,
    budget: usize,
) -> SourceSplit {
    let row = nao.saturating_mul(nao).saturating_mul(8);
    let ao = naux.saturating_mul(row);
    let room = budget.saturating_sub(resident);
    let least = least_source_bytes(naux, nao);
    let whole = t.whole.saturating_add(t.chunk);
    if whole.saturating_add(least) <= room {
        let source_budget = room - whole;
        return SourceSplit {
            source_budget,
            beside: resident
                .saturating_add(t.chunk)
                .saturating_add(source_budget.min(ao)),
        };
    }
    let beside_panels = room.saturating_sub(t.floor);
    let source_budget = if ao <= beside_panels {
        ao
    } else {
        beside_panels.min(room / 2)
    };
    let mut beside = resident.saturating_add(source_budget);
    if beside.saturating_add(t.whole) <= budget {
        // The tensor would fit whole, but its one pass also holds the chunk:
        // charge it, up to what the narrowest panels leave.
        beside = beside
            .saturating_add(t.chunk)
            .min(budget.saturating_sub(t.floor))
            .max(beside);
    }
    SourceSplit {
        source_budget,
        beside,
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

/// [`dressed_mo_blocks`] (all output rows) written over `out`, one block
/// `(m rows, width)` per pair: no second copy beside the caller's.
pub fn dressed_mo_blocks_into(
    src: &mut ThreeIndexSource,
    m: &Array2<f64>,
    pairs: &[MoPair<'_>],
    chunk: usize,
    mut out: Vec<ArrayViewMut2<'_, f64>>,
) -> Result<(), FerricError> {
    let shapes = pairs.iter().map(|p| (m.nrows(), p.width()));
    if !shapes.eq(out.iter().map(|b| b.dim())) {
        return Err(FerricError::General(format!(
            "dressed MO blocks: the outputs are not one ({}, width) block per pair",
            m.nrows()
        )));
    }
    out.iter_mut().for_each(|b| b.fill(0.0));
    let tiles = pairs.iter().map(MoPair::dress_cols).collect();
    let mut stream = DressStream::over(m, out, tiles, (0, m.nrows()), chunk);
    stream.pairs = pairs;
    src.for_each_block(|blk| stream.feed(blk.p0, blk.data))?;
    stream.finish();
    Ok(())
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

/// Dress MO rows `(naux, width)` that were transformed elsewhere (the MPI
/// RI-MP2 fill transforms its own aux rows and redistributes them by
/// column): `m · mo`, k-blocked in global aux chunks of `chunk` rows, `tile`
/// columns per GEMM (those of the pair's [`MoPair::dress_grid`], for the bits
/// of [`dressed_mo_blocks`]).
pub(crate) fn dress_mo_rows(
    m: &Array2<f64>,
    mo: ArrayView2<'_, f64>,
    (chunk, tile): (usize, usize),
) -> Array2<f64> {
    let mut stream = DressStream::of_widths(m, vec![(mo.ncols(), tile)], (0, m.nrows()), chunk);
    stream
        .feed_mo(0, &[mo])
        .expect("one block from row 0 is in order");
    stream.finish().pop().expect("one block in, one block out")
}

/// Record how the occupied (or MO) rows of a run's factors are cut
/// ([`ferric_core::memory::choices`]): whole when `need` bytes fit, else in
/// panels of `panel_rows` of `rows`.
///
/// Live memory may decide here, because the cut changes no bit: the GEMMs that
/// make and read the panels run on grids of the shape. A caller whose panels
/// can cut a block of its own says so itself ([`note_grid_panels`]).
pub(crate) fn note_row_panels(need: usize, panel_rows: usize, rows: usize) {
    use ferric_core::memory::choices;
    const SITE: &str = "mo-row-panels";
    let budget = ferric_core::memory::resolve_numeric_budget(None);
    if panel_rows >= rows {
        return choices::record(SITE, "factors in one panel", budget);
    }
    let chosen = format!("factors in panels of {panel_rows} of {rows} rows");
    let whole = format!("the whole needs {:.3} GB", need as f64 / 1e9);
    choices::record(SITE, format!("{chosen}, {whole}"), budget);
}

/// Record at `site` how the `rows` of a factor on a grid of `grid` rows
/// ([`MoPair::on_left_grid`]) were cut. Panels of whole blocks give the same
/// bits at every height; only a run that did not get one block, which with
/// everything beside it takes `need` bytes, can differ in the last digits: a
/// budget too small when `need` is over it, else what
/// [`choices::record_short`](ferric_core::memory::choices::record_short) finds.
pub fn note_grid_panels(
    site: &'static str,
    explicit: Option<usize>,
    (panel_rows, grid, rows): (usize, usize, usize),
    need: usize,
) {
    use ferric_core::memory::choices;
    let budget = ferric_core::memory::resolve_numeric_budget(explicit);
    let block = grid.clamp(1, rows.max(1));
    if panel_rows >= block {
        return choices::record(site, format!("factor rows in blocks of {block}"), budget);
    }
    let chosen = format!("factor in panels of {panel_rows} of {rows} rows");
    let gb = need as f64 / 1e9;
    if need <= budget.bytes {
        let what = format!("the {gb:.3} GB of a block of {block} rows");
        choices::record_short(site, chosen, budget, &what);
    } else {
        let why = format!("a block of {block} rows needs {gb:.3} GB");
        choices::record_narrowed(site, chosen, budget, why);
    }
}

/// The shape and panel policy of a row-panelled f64 tensor, as
/// [`rows_residency`] takes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowPanelShape {
    /// Rows of the tensor.
    pub rows: usize,
    /// Columns of the tensor (f64 elements per row).
    pub cols: usize,
    /// Panel heights are a multiple of this (at least 1).
    pub align: usize,
    /// Panels held live at once (read or produced, being copied, ...).
    pub live: usize,
    /// Whether a panel can be recomputed rather than stored.
    pub recomputable: bool,
}

/// Where a row-panelled tensor of `rows × cols` f64 lives beside `resident`
/// bytes under `budget`, and its panel height.
///
/// Height: every row when the whole tensor fits beside `resident` (one
/// panel, the bits of the unpanelled code); else the widest height, a
/// multiple of `align`, whose `live` panels fit (at least `align` rows, so
/// a consumer that blocks rows in `align`s never straddles two panels).
/// The height follows (shape, budget) alone. `decide_all` then puts the
/// tensor in memory, on disk, or (when `recomputable`) recomputed, so the
/// tier never changes the height.
pub fn rows_residency(
    label: &str,
    shape: RowPanelShape,
    resident: usize,
    budget: usize,
) -> Result<Residency, FerricError> {
    let whole = shape.rows.saturating_mul(shape.row_bytes());
    let panel_rows = if whole <= budget.saturating_sub(resident) {
        shape.rows.max(1)
    } else {
        shape.panel_within(budget.saturating_sub(resident))
    };
    Ok(place_rows(label, shape, panel_rows, resident, budget)?.0)
}

/// [`rows_residency`] with the bytes to charge for it: the whole tensor in
/// memory, else every panel that is live at once.
///
/// A tensor that leaves memory (the storage policy can move one that fits) is
/// read in panels, and its height is then the one whose live panels fit. Only
/// for a tensor on a fixed grid of rows, whose bits do not follow the height.
pub(crate) fn rows_placement(
    label: &str,
    shape: RowPanelShape,
    resident: usize,
    budget: usize,
) -> Result<(Residency, usize), FerricError> {
    let avail = budget.saturating_sub(resident);
    let whole = shape.rows.saturating_mul(shape.row_bytes());
    let narrow = shape.panel_within(avail);
    if whole <= avail {
        let placed = place_rows(label, shape, shape.rows.max(1), resident, budget)?;
        if placed.0.tier == Tier::Memory || narrow >= shape.rows {
            return Ok(placed);
        }
    }
    place_rows(label, shape, narrow, resident, budget)
}

/// `budget` narrowed to what the pool has free beside `charged` bytes of it
/// that this run already holds.
pub(crate) fn budget_in_pool(budget: usize, charged: usize) -> usize {
    match ferric_core::memory::pool::global_available_bytes() {
        Some(free) => budget.min(charged.saturating_add(free)),
        None => budget,
    }
}

impl RowPanelShape {
    fn row_bytes(&self) -> usize {
        self.cols.saturating_mul(8).max(1)
    }

    /// The least bytes [`place_rows`] admits under `policy`: the whole tensor
    /// in memory, else its lowest panels. A recomputed panel has none being read
    /// ahead of it, so one fewer is live than on disk.
    pub(crate) fn least_bytes(&self, policy: ferric_tensors::store::StoragePolicy) -> usize {
        use ferric_tensors::store::StoragePolicy;
        let whole = self.rows.saturating_mul(self.row_bytes());
        let panels = |live: usize| {
            let rows = live.saturating_mul(self.align.clamp(1, self.rows.max(1)));
            rows.saturating_mul(self.row_bytes())
        };
        match policy {
            StoragePolicy::Memory => whole,
            StoragePolicy::Auto | StoragePolicy::Recompute if self.recomputable => {
                whole.min(panels(self.live.saturating_sub(1).max(1)))
            }
            StoragePolicy::Auto => whole.min(panels(self.live)),
            StoragePolicy::Disk | StoragePolicy::Recompute => panels(self.live),
        }
    }

    /// The widest multiple of `align` rows whose `live` panels fit in `avail`
    /// bytes, at least one `align`.
    fn panel_within(&self, avail: usize) -> usize {
        use ferric_core::memory::plan::WidthRule;
        let (rows, align) = (self.rows.max(1), self.align.max(1));
        let per_row = self.live.max(1).saturating_mul(self.row_bytes());
        let w = WidthRule::up_to(rows).width_within(avail, per_row);
        Grid::new(rows, align).whole(w)
    }
}

/// The tier of `shape` in panels of `panel_rows`, and what it holds in bytes.
fn place_rows(
    label: &str,
    shape: RowPanelShape,
    panel_rows: usize,
    resident: usize,
    budget: usize,
) -> Result<(Residency, usize), FerricError> {
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};
    let RowPanelShape { rows, cols, .. } = shape;
    let row_bytes = shape.row_bytes();
    let need = rows.saturating_mul(row_bytes).saturating_add(resident);
    note_row_panels(need, panel_rows, rows.max(1));
    let mut plan = MemoryPlan::with_budget_bytes(budget, label);
    plan.reserve(
        &format!("{label}: resident beside it"),
        resident / 8,
        Lifetime::Resident,
    );
    let held = plan.peak_bytes();
    // `decide_all` counts the two panels a disk store reads.
    let panels = shape.live.saturating_sub(2);
    if panel_rows < rows && panels > 0 {
        plan.reserve(
            &format!("{label}: {panels} panel(s) being produced or copied ({panel_rows} rows)"),
            panels.saturating_mul(panel_rows).saturating_mul(cols),
            Lifetime::Transient,
        );
    }
    let mut want = ferric_tensors::store::StoreWant::new(label, rows, cols, panel_rows);
    if shape.recomputable {
        want = want.recomputable();
    }
    let residency = ferric_tensors::store::decide_all(&mut plan, &[want])?[0];
    Ok((residency, plan.peak_bytes().saturating_sub(held)))
}

/// The block `B[P, l, r]` for `l` in `lrows` and `r` in `rcols` of a
/// factor held as left-orbital panels ([`ov_panels`]: the panel of rows
/// `[l0, l1)` is the aux-major block `(naux, (l1 − l0)·nright)`), as
/// `(naux, |lrows|·|rcols|)` with column `(l − lrows.0)·|rcols| + (r − rcols.0)`.
/// Reads only the panels holding `lrows`, each once; the values are copies,
/// so the tier and the panel height change no bit.
pub fn panel_block(
    b: &mut Panels<'_>,
    nright: usize,
    lrows: (usize, usize),
    rcols: (usize, usize),
) -> Result<Array2<f64>, FerricError> {
    let naux = b.cols().checked_div(nright).unwrap_or(0);
    if b.cols() != naux * nright || lrows.1 > b.rows() || rcols.1 > nright {
        return Err(FerricError::General(format!(
            "panel block: rows {lrows:?} x cols {rcols:?} of {} rows of {} f64 (nright {nright})",
            b.rows(),
            b.cols()
        )));
    }
    let (nl, nc) = (
        lrows.1.saturating_sub(lrows.0),
        rcols.1.saturating_sub(rcols.0),
    );
    let mut out = Array2::<f64>::zeros((naux, nl * nc));
    if nl == 0 || nc == 0 {
        return Ok(out);
    }
    let pr = b.panel_rows().max(1);
    let mut buf = Vec::new();
    for k in lrows.0 / pr..lrows.1.div_ceil(pr) {
        b.with_panel(k, &mut buf, |r0, v| {
            let n = v.nrows();
            let d = v.as_slice().expect("a whole panel is contiguous");
            for p in 0..naux {
                for l in lrows.0.max(r0)..lrows.1.min(r0 + n) {
                    let src = (p * n + l - r0) * nright + rcols.0;
                    let dst = (l - lrows.0) * nc;
                    out.slice_mut(s![p, dst..dst + nc])
                        .as_slice_mut()
                        .expect("a row of a standard-layout array")
                        .copy_from_slice(&d[src..src + nc]);
                }
            }
        })?;
    }
    Ok(out)
}

/// An AO source shared by the producers of several [`ov_panels`]; set it to
/// `None` once no factor is [`Tier::Recompute`] to free it while the factors
/// are read.
pub type SharedSource = std::cell::RefCell<Option<ThreeIndexSource>>;

/// The dressed factors `B_k(P|lr) = Σ_Q m[P,Q] (c_leftᵀ (Q|μν) c_right)[l,r]`
/// of `pairs`, each as occupied panels: [`Panels`] with one row per left
/// orbital `l` (`naux·nright` f64), where the panel of rows `[l0, l1)` holds
/// the aux-major block `(naux, (l1 − l0)·nright)` of those orbitals. A panel
/// of every left orbital is the whole aux-major `B(P|lr)` of
/// [`dressed_mo_blocks`], so in memory the RI pair loop
/// ([`ov_pair_loop`]) runs on exactly the arrays and GEMM shapes of the
/// aux-major code.
///
/// Every factor whose panel is all of its rows and that is stored (memory or
/// disk) comes from ONE pass over `src` with the unsliced coefficients, so
/// its values are those of [`dressed_mo_blocks`]; in memory the pass's output
/// becomes the store, with no copy. A factor in narrower panels is produced a
/// panel at a time (one pass per panel), and a [`Tier::Recompute`] factor
/// again on every read. The GEMMs of a panel are those of the whole factor
/// ([`MoPair::dress_grid`], `HALF_BLOCK`): a panel that starts or ends inside
/// a block of left orbitals forms that block in scratch and keeps its part, so
/// `residencies[k].panel_rows` changes no bit. A pair with blocks of its own
/// ([`MoPair::on_left_grid`]) has no such scratch, and keeps its bits in panels
/// of whole blocks.
pub fn ov_panels<'p>(
    src: &'p SharedSource,
    m: &'p Array2<f64>,
    pairs: &[MoPair<'p>],
    chunk: usize,
    residencies: &[Residency],
    what: &str,
) -> Result<Vec<Panels<'p>>, FerricError> {
    ov_panels_by(
        move |jp: &[MoPair<'_>], out: Vec<ArrayViewMut2<'_, f64>>| {
            let mut guard = src.borrow_mut();
            let ao = guard.as_mut().ok_or_else(released)?;
            dressed_mo_blocks_into(ao, m, jp, chunk, out)
        },
        m.nrows(),
        pairs,
        residencies,
        what,
    )
}

/// [`ov_panels`] with the dressed blocks of a list of pairs written by
/// `blocks(pairs, out)` over `out`, `(naux, width)` each (one pass over
/// whatever source it reads): a panel is dressed in place. A recomputed
/// factor keeps a clone of `blocks`; a stored one does not, so a closure that
/// owns its source (an `Rc`) frees it once every factor is filled.
pub fn ov_panels_by<'p>(
    blocks: impl Fn(&[MoPair<'_>], Vec<ArrayViewMut2<'_, f64>>) -> Result<(), FerricError> + Clone + 'p,
    naux: usize,
    pairs: &[MoPair<'p>],
    residencies: &[Residency],
    what: &str,
) -> Result<Vec<Panels<'p>>, FerricError> {
    let nleft = |p: &MoPair<'_>| p.rows.1 - p.rows.0;
    let whole = |k: usize| {
        residencies[k].tier != Tier::Recompute && residencies[k].panel_rows >= nleft(&pairs[k])
    };
    let joint: Vec<usize> = (0..pairs.len()).filter(|&k| whole(k)).collect();
    let mut out: Vec<Option<Panels<'p>>> = (0..pairs.len()).map(|_| None).collect();
    if !joint.is_empty() {
        let jp: Vec<MoPair<'_>> = joint.iter().map(|&k| pairs[k]).collect();
        let mut whole: Vec<_> = jp.iter().map(|p| zeroed(naux, p.width())).collect();
        blocks(&jp, whole.iter_mut().map(|b| b.view_mut()).collect())?;
        for (&k, b) in joint.iter().zip(whole) {
            let (rows, cols) = (nleft(&pairs[k]), naux * pairs[k].right.ncols());
            let r = &residencies[k];
            let store = whole_store(b, (rows, cols), r.tier, what)?;
            out[k] = Some(Panels::stored(store));
        }
    }
    for (k, slot) in out.iter_mut().enumerate() {
        if slot.is_none() {
            let pair = pairs[k];
            let cols = naux * pair.right.ncols();
            let blocks = blocks.clone();
            *slot = Some(Panels::build(
                nleft(&pair),
                cols,
                what,
                &residencies[k],
                move |l0, view| dress_panel(&blocks, naux, pair, l0, view),
            )?);
        }
    }
    Ok(out
        .into_iter()
        .map(|p| p.expect("every factor built"))
        .collect())
}

/// The store of a factor dressed whole, `(rows, cols)` in one panel: `block`
/// itself in memory, its bytes on disk otherwise.
fn whole_store(
    block: Array2<f64>,
    (rows, cols): (usize, usize),
    tier: Tier,
    what: &str,
) -> Result<PanelStore, FerricError> {
    if tier == Tier::Memory {
        let (v, off) = block.into_raw_vec_and_offset();
        debug_assert_eq!(off.unwrap_or(0), 0);
        return PanelStore::from_vec(rows, cols, rows, what, v);
    }
    let one_panel = Residency {
        tier,
        panel_rows: rows,
    };
    let mut store = PanelStore::new(rows, cols, what, &one_panel)?;
    store.write_rows(0, block.as_slice().expect("a standard-layout block"))?;
    store.finish_writes()?;
    Ok(store)
}

/// Dress the panel of `pair` that starts at its wanted orbital `l0` in place
/// over `view`. A panel that cuts a block of the dressing's GEMMs forms the
/// whole blocks beside it and keeps its own columns.
fn dress_panel(
    blocks: &impl Fn(&[MoPair<'_>], Vec<ArrayViewMut2<'_, f64>>) -> Result<(), FerricError>,
    naux: usize,
    pair: MoPair<'_>,
    l0: usize,
    mut view: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let (n, nr) = (view.nrows(), pair.right.ncols());
    let panel = view.as_slice_mut().expect("a whole panel is contiguous");
    let mut b = ArrayViewMut2::from_shape((naux, n * nr), panel)
        .map_err(|e| FerricError::General(format!("dressed panel: {e}")))?;
    let (l0, l1) = (pair.rows.0 + l0, pair.rows.0 + l0 + n);
    let wanted = pair.with_rows(l0, l1);
    let (c0, c1) = wanted.formed_rows();
    if (c0, c1) == (l0, l1) {
        return blocks(&[wanted], vec![b]);
    }
    let mut whole = zeroed(naux, (c1 - c0) * nr);
    blocks(&[pair.with_rows(c0, c1)], vec![whole.view_mut()])?;
    b.assign(&whole.slice(s![.., (l0 - c0) * nr..(l1 - c0) * nr]));
    Ok(())
}

fn released() -> FerricError {
    FerricError::General(
        "dressed MO panels: the AO source was released before a panel was recomputed".into(),
    )
}

/// Panel `k` of `p` as a flat slice: borrowed in memory, read (disk) or
/// regenerated (recompute) into `buf` otherwise.
fn panel_data<'a>(
    p: &'a mut Panels<'_>,
    k: usize,
    buf: &'a mut Vec<f64>,
) -> Result<&'a [f64], FerricError> {
    if p.store().is_some() {
        return stored_panel(p.store().expect("stored"), k, buf);
    }
    // `with_panel` sizes `buf` to the panel and produces straight into it.
    p.with_panel(k, buf, |_, _| ())?;
    Ok(&buf[..])
}

/// The `i`-outer RI pair loop over occupied panels ([`ov_panels`]) `left`
/// (`B_i`, `nvl` per orbital) and `right` (`B_j`, `nvr`; `None`: `left`
/// itself): for each `i` the wide block
/// `g_i[a, (j − j₀(i))·nvr + b] = Σ_P B_i[P,a] B_j[P,b]` over `j ≥ j₀(i)`
/// (`j₀(i) = i` when `triangular`, else 0), handed to `task(i, g_i)`; the
/// results are consumed in ascending `i`.
///
/// Per panel of `left`, `wave` orbitals at a time, each `g_i` is formed by one
/// GEMM per block of whole right orbitals (`pair_grid`), the
/// GEMMs of the aux-major code (`pair_gemm`). A block inside
/// one `right` panel is read in place; one that spans two panels is gathered
/// first, so the panel height and the tier change no bit. Off memory, each
/// `right` panel is read (disk) or regenerated (recompute) once per wave.
pub fn ov_pair_loop<'p, T: Send>(
    left: &mut Panels<'p>,
    right: Option<&mut Panels<'p>>,
    (nvl, nvr): (usize, usize),
    triangular: bool,
    wave: usize,
    task: impl Fn(usize, ArrayView2<'_, f64>) -> T + Sync + Send,
    consume: impl FnMut(usize, T),
) -> Result<(), FerricError> {
    ov_pair_loop_signed(
        PairFactors { left, right },
        None,
        (nvl, nvr),
        triangular,
        wave,
        task,
        consume,
    )
}

/// The left and right occupied-panel factors of a pair loop (`right: None`:
/// `left` itself).
pub struct PairFactors<'b, 'p> {
    /// `B_i(P|ia)`.
    pub left: &'b mut Panels<'p>,
    /// `B_j(P|jb)`.
    pub right: Option<&'b mut Panels<'p>>,
}

/// [`ov_pair_loop`] over a signed interaction,
/// `g_i = B₊ᵢᵀ B₊ − B₋ᵢᵀ B₋` ([`crate::rimp2::SignedBOv`]); `neg: None` is the
/// one-factor loop. `pos` and `neg` must have the same occupied orbitals and
/// panel heights; their aux dimensions may differ. Two GEMMs per block where
/// one factor needs one, in the order of [`crate::rimp2::signed_pair_block`].
pub fn ov_pair_loop_signed<'p, T: Send>(
    pos: PairFactors<'_, 'p>,
    neg: Option<PairFactors<'_, 'p>>,
    (nvl, nvr): (usize, usize),
    triangular: bool,
    wave: usize,
    task: impl Fn(usize, ArrayView2<'_, f64>) -> T + Sync + Send,
    mut consume: impl FnMut(usize, T),
) -> Result<(), FerricError> {
    use rayon::prelude::*;
    for_each_wave(pos, neg, (nvl, nvr), triangular, wave, |w0, gs| {
        let parts: Vec<T> = gs
            .into_par_iter()
            .enumerate()
            .map(|(k, g)| task(w0 + k, g.view()))
            .collect();
        for (k, r) in parts.into_iter().enumerate() {
            consume(w0 + k, r);
        }
    })
}

/// One tile of a pair loop: occupied `i` against the right orbitals
/// `j0..j1`, which lie inside one block of the [`pair_grid`] (the first block
/// of a triangular loop starts at `i`, not at its edge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairTile {
    /// The left occupied orbital.
    pub i: usize,
    /// First right orbital.
    pub j0: usize,
    /// One past the last right orbital.
    pub j1: usize,
}

/// The tiles of the rows `rows` against `nr` right orbitals of `nvr`
/// virtuals, in ascending `(i, j0)`: each row cut at the blocks of the
/// [`pair_grid`] (from `i` when `triangular`). They are the pieces the pair
/// loop's GEMMs already run in, so they follow the shape only, never the core
/// count, the panel height or the tier.
pub fn pair_tiles(
    rows: std::ops::Range<usize>,
    nr: usize,
    nvr: usize,
    triangular: bool,
) -> Vec<PairTile> {
    let grid = pair_grid(nr, nvr);
    let mut tiles = Vec::new();
    for i in rows {
        let lo = if triangular { i.min(nr) } else { 0 };
        for (j0, j1) in grid.within(lo, nr) {
            tiles.push(PairTile { i, j0, j1 });
        }
    }
    tiles
}

/// [`ov_pair_loop_signed`] with the pair arithmetic fanned out over the
/// [`pair_tiles`] of each wave instead of over its orbitals `i`, so that a
/// molecule with fewer occupied orbitals than cores still has a job per core.
/// `tile(i, js, g)` reads the block `g[a, (j − js.start)·nvr + b] = (ia|jb)`,
/// `j` in `js` (a view into `g_i`), and `consume(i, js, value)` gets the values
/// in ascending `(i, js.start)` whatever `wave` or the pool: a caller that
/// folds them in that order has the bits of a loop over whole `g_i`
/// ([`crate::rimp2::PairSums`]). No block is formed beyond the wave's `g_i`, so
/// the memory plan is the one of [`ov_pair_loop_signed`].
pub fn ov_pair_tile_loop_signed<'p, V: Send>(
    pos: PairFactors<'_, 'p>,
    neg: Option<PairFactors<'_, 'p>>,
    (nvl, nvr): (usize, usize),
    triangular: bool,
    wave: usize,
    tile: impl Fn(usize, std::ops::Range<usize>, ArrayView2<'_, f64>) -> V + Sync + Send,
    mut consume: impl FnMut(usize, std::ops::Range<usize>, V),
) -> Result<(), FerricError> {
    use rayon::prelude::*;
    let nr = pos.right.as_deref().map_or(pos.left.rows(), |r| r.rows());
    for_each_wave(pos, neg, (nvl, nvr), triangular, wave, |w0, gs| {
        let tiles = pair_tiles(w0..w0 + gs.len(), nr, nvr, triangular);
        let values: Vec<V> = tiles
            .par_iter()
            .map(|t| {
                let lo = if triangular { t.i.min(nr) } else { 0 };
                let g = gs[t.i - w0].slice(s![.., (t.j0 - lo) * nvr..(t.j1 - lo) * nvr]);
                tile(t.i, t.j0..t.j1, g)
            })
            .collect();
        for (t, v) in tiles.iter().zip(values) {
            consume(t.i, t.j0..t.j1, v);
        }
    })
}

/// The loop of [`ov_pair_loop_signed`] and [`ov_pair_tile_loop_signed`]: per
/// wave of occupied orbitals `w0..`, the blocks `g_i` formed (`each(w0, gs)`
/// reads them), in ascending order of waves.
fn for_each_wave<'p>(
    pos: PairFactors<'_, 'p>,
    neg: Option<PairFactors<'_, 'p>>,
    (nvl, nvr): (usize, usize),
    triangular: bool,
    wave: usize,
    mut each: impl FnMut(usize, Vec<Array2<f64>>),
) -> Result<(), FerricError> {
    let nl = pos.left.rows();
    let nr = pos.right.as_deref().map_or(nl, |r| r.rows());
    let pl = pos.left.panel_rows().max(1);
    let shape = PairShape {
        nl,
        nr,
        nvl,
        nvr,
        pl,
        triangular,
    };
    let mut pos = HeldPair::new(pos, shape)?;
    let mut neg = neg.map(|f| HeldPair::new(f, shape)).transpose()?;
    let wave = wave.max(1);
    for kl in 0..nl.div_ceil(pl) {
        let i0 = kl * pl;
        let i1 = (i0 + pl).min(nl);
        pos.hold(kl)?;
        if let Some(n) = neg.as_mut() {
            n.hold(kl)?;
        }
        let mut w0 = i0;
        while w0 < i1 {
            let w1 = (w0 + wave).min(i1);
            let mut gs: Vec<Array2<f64>> = (w0..w1)
                .map(|i| Array2::zeros((nvl, (nr - shape.j_lo(i)) * nvr)))
                .collect();
            pos.add_blocks(kl, w0, (1.0, 0.0), &mut gs)?;
            if let Some(n) = neg.as_mut() {
                n.add_blocks(kl, w0, (-1.0, 1.0), &mut gs)?;
            }
            each(w0, gs);
            w0 = w1;
        }
    }
    Ok(())
}

/// The index space of one pair loop: `nl`/`nr` left/right occupied orbitals,
/// `nvl`/`nvr` virtuals, the left panel height `pl`.
#[derive(Clone, Copy)]
struct PairShape {
    nl: usize,
    nr: usize,
    nvl: usize,
    nvr: usize,
    pl: usize,
    triangular: bool,
}

impl PairShape {
    /// First `j` of occupied `i`'s block.
    fn j_lo(&self, i: usize) -> usize {
        if self.triangular {
            i.min(self.nr)
        } else {
            0
        }
    }
}

/// One factor (pair) of [`ov_pair_loop_signed`] with the read buffers of its
/// left and right panels.
struct HeldPair<'b, 'p> {
    f: PairFactors<'b, 'p>,
    shape: PairShape,
    naux: usize,
    pr: usize,
    /// Whether the left factor is in memory (its panel is then borrowed).
    lmem: bool,
    lbuf: Vec<f64>,
    rbuf: Vec<f64>,
}

impl<'b, 'p> HeldPair<'b, 'p> {
    fn new(f: PairFactors<'b, 'p>, shape: PairShape) -> Result<Self, FerricError> {
        let PairShape { nvl, nvr, .. } = shape;
        let (rows, cols, pr) = match f.right.as_deref() {
            Some(r) => (r.rows(), r.cols(), r.panel_rows()),
            None => (f.left.rows(), f.left.cols(), f.left.panel_rows()),
        };
        let naux = f.left.cols().checked_div(nvl).unwrap_or(0);
        if f.left.cols() != naux * nvl || cols != naux * nvr {
            return Err(FerricError::General(format!(
                "RI pair loop: rows of {} and {cols} f64 are not naux x {nvl} and naux x {nvr}",
                f.left.cols(),
            )));
        }
        if (f.left.rows(), rows, f.left.panel_rows().max(1)) != (shape.nl, shape.nr, shape.pl) {
            return Err(FerricError::General(format!(
                "RI pair loop: the two signed factors differ: {} x {rows} occupied orbitals in \
                 left panels of {}, expected {} x {} in panels of {}",
                f.left.rows(),
                f.left.panel_rows(),
                shape.nl,
                shape.nr,
                shape.pl
            )));
        }
        let lmem = f.left.store().and_then(PanelStore::as_memory).is_some();
        Ok(Self {
            f,
            shape,
            naux,
            pr: pr.max(1),
            lmem,
            lbuf: Vec::new(),
            rbuf: Vec::new(),
        })
    }

    /// Hold left panel `kl` through its waves: borrowed in memory, else read
    /// or regenerated once into `lbuf`. When the right factor is the left
    /// one, its panel `kl` is that same data.
    fn hold(&mut self, kl: usize) -> Result<(), FerricError> {
        if !self.lmem {
            panel_data(self.f.left, kl, &mut self.lbuf)?;
        }
        Ok(())
    }

    /// `gs[k] = beta gs[k] + alpha B_iᵀ B_j` for the wave `i = w0 + k` of the
    /// held left panel `kl`, one GEMM per block of right orbitals.
    fn add_blocks(
        &mut self,
        kl: usize,
        w0: usize,
        (alpha, beta): (f64, f64),
        gs: &mut [Array2<f64>],
    ) -> Result<(), FerricError> {
        let (shape, naux, pr) = (self.shape, self.naux, self.pr);
        let PairShape { nr, nvl, nvr, .. } = shape;
        let i0 = kl * shape.pl;
        let i1 = (i0 + shape.pl).min(shape.nl);
        let mut nobuf = Vec::new();
        let grid = pair_grid(nr, nvr);
        // A block of right orbitals that spans panels, gathered as they pass.
        let mut gathered: Option<Array2<f64>> = None;
        for kj in shape.j_lo(w0) / pr..nr.div_ceil(pr) {
            let j0 = kj * pr;
            let j1 = (j0 + pr).min(nr);
            let (ld, rd) = self.panels((kl, kj), &mut nobuf)?;
            let bl = ArrayView2::from_shape((naux, (i1 - i0) * nvl), ld).expect("left panel shape");
            let br =
                ArrayView2::from_shape((naux, (j1 - j0) * nvr), rd).expect("right panel shape");
            let wave = PairWave {
                shape,
                left: (i0, bl),
                w0,
                scale: (alpha, beta),
            };
            // The blocks this panel holds whole run together, one GEMM per
            // `(i, block)`; a block gathered from several panels runs when its
            // last piece arrives. Each GEMM is the same call at any grouping.
            let mut whole = Vec::new();
            for (a, b) in grid.within(j0, j1) {
                let part = br.slice(s![.., (a - j0) * nvr..(b - j0) * nvr]);
                let (b0, b1) = grid.cover(a, b);
                if (b0, b1) == (a, b) {
                    whole.push(((a, b), part));
                    continue;
                }
                let held =
                    gathered.get_or_insert_with(|| Array2::zeros((naux, grid.widest() * nvr)));
                held.slice_mut(s![.., (a - b0) * nvr..(b - b0) * nvr])
                    .assign(&part);
                if b == b1 {
                    // Orbitals before the first panel read are stale, and
                    // below every `j_lo` of this wave.
                    wave.add(&[((b0, b1), held.slice(s![.., ..(b1 - b0) * nvr]))], gs);
                }
            }
            wave.add(&whole, gs);
        }
        Ok(())
    }

    /// The held left panel `kl` and the right panel `kj`; `nobuf` stays empty.
    fn panels<'s>(
        &'s mut self,
        (kl, kj): (usize, usize),
        nobuf: &'s mut Vec<f64>,
    ) -> Result<(&'s [f64], &'s [f64]), FerricError> {
        let (left, rbuf) = (&mut *self.f.left, &mut self.rbuf);
        if self.lmem {
            let st = left.store().expect("in memory");
            let rd = match self.f.right.as_deref_mut() {
                Some(r) => panel_data(r, kj, rbuf)?,
                None => stored_panel(st, kj, rbuf)?,
            };
            return Ok((stored_panel(st, kl, nobuf)?, rd));
        }
        let rd = match self.f.right.as_deref_mut() {
            Some(r) => panel_data(r, kj, rbuf)?,
            None if kj == kl => &self.lbuf[..],
            None => panel_data(left, kj, rbuf)?,
        };
        Ok((&self.lbuf[..], rd))
    }
}

/// A wave of `g_i` over one held left panel.
struct PairWave<'a> {
    shape: PairShape,
    /// The first orbital of the left panel, and the panel.
    left: (usize, ArrayView2<'a, f64>),
    /// The orbital `i` of the first `g_i`.
    w0: usize,
    /// `(alpha, beta)`.
    scale: (f64, f64),
}

impl PairWave<'_> {
    /// Add the right orbitals of each `((a, b), right)`, a run of whole
    /// blocks of the grid (`right` holds the orbitals `[a, b)`, ascending and
    /// apart), to every `g_i`: one GEMM per `(i, block)`, all of them at once.
    /// They write disjoint columns of the `g_i`.
    fn add(&self, blocks: &[((usize, usize), ArrayView2<'_, f64>)], gs: &mut [Array2<f64>]) {
        use rayon::prelude::*;
        let PairShape { nvl, nvr, .. } = self.shape;
        let ((i0, left), (alpha, beta)) = (&self.left, self.scale);
        let mut jobs = Vec::new();
        for (k, g) in gs.iter_mut().enumerate() {
            let i = self.w0 + k;
            let lo = self.shape.j_lo(i);
            let (mut rest, mut at) = (g.view_mut(), 0);
            for (n, &((a, b), _)) in blocks.iter().enumerate() {
                let from = lo.max(a);
                if from >= b {
                    continue;
                }
                let (c0, c1) = ((from - lo) * nvr, (b - lo) * nvr);
                let (_, tail) = rest.split_at(Axis(1), c0 - at);
                let (out, tail) = tail.split_at(Axis(1), c1 - c0);
                (rest, at) = (tail, c1);
                jobs.push((i, n, from, out));
            }
        }
        jobs.into_par_iter().for_each(|(i, n, from, mut out)| {
            let ((a, b), right) = blocks[n];
            let b_i = left.slice(s![.., (i - i0) * nvl..(i - i0 + 1) * nvl]);
            let b_r = right.slice(s![.., (from - a) * nvr..(b - a) * nvr]);
            pair_gemm(alpha, &b_i, &b_r, (from, nvr), beta, &mut out);
        });
    }
}

/// Panel `k` of a store: borrowed in memory, read into `buf` on disk.
fn stored_panel<'a>(
    st: &'a PanelStore,
    k: usize,
    buf: &'a mut Vec<f64>,
) -> Result<&'a [f64], FerricError> {
    let (r0, cols) = (k * st.panel_rows(), st.cols());
    let n = st.panel_rows().min(st.rows() - r0);
    if let Some(v) = st.as_memory() {
        let all = v.to_slice().expect("a memory store is contiguous");
        return Ok(&all[r0 * cols..(r0 + n) * cols]);
    }
    buf.resize(n * cols, 0.0);
    st.read_rows(r0, &mut buf[..n * cols])?;
    Ok(&buf[..n * cols])
}

/// `f(k, l, panel k, panel l)` for every pair of panels `k <= l` of `p`, `k`
/// ascending and `l` within it: borrowed in memory, else panel `k` is read or
/// regenerated once and held while the `l` pass by (two panels live).
pub(crate) fn for_each_panel_pair(
    p: &mut Panels<'_>,
    mut f: impl FnMut(usize, usize, &[f64], &[f64]),
) -> Result<(), FerricError> {
    let (mut kbuf, mut lbuf) = (Vec::new(), Vec::new());
    for k in 0..p.npanels() {
        let in_memory = p.store().and_then(PanelStore::as_memory).is_some();
        if !in_memory {
            panel_data(p, k, &mut kbuf)?;
        }
        for l in k..p.npanels() {
            if in_memory {
                let st = p.store().expect("in memory");
                let left = stored_panel(st, k, &mut kbuf)?;
                f(k, l, left, stored_panel(st, l, &mut lbuf)?);
            } else if k == l {
                f(k, l, &kbuf, &kbuf);
            } else {
                f(k, l, &kbuf, panel_data(p, l, &mut lbuf)?);
            }
        }
    }
    Ok(())
}

/// Undressed MO blocks `c_leftᵀ (Q|μν) c_right` (no metric), fed AO rows in
/// increasing aux order: every row of every pair lands at its global aux row.
///
/// The undressed mode of the one AO→MO pass, on the same row
/// transform as the dressed one. Each output row is the MO transform of its
/// own AO row, with no sum over aux, so the blocking cannot change a bit, and
/// the rows equal [`crate::mo_transform::transform_3center_ov`] and friends
/// (the same two GEMMs per row, occupied side first).
struct MoStream<'a> {
    pairs: &'a [MoPair<'a>],
    out: Vec<Array2<f64>>,
    pos: usize,
}

impl<'a> MoStream<'a> {
    fn new(pairs: &'a [MoPair<'a>], naux: usize) -> Self {
        MoStream {
            pairs,
            out: pairs
                .iter()
                .map(|p| ferric_core::memory::zeros_huge_paged((naux, p.width())))
                .collect(),
            pos: 0,
        }
    }

    fn feed(&mut self, q0: usize, ao: ArrayView3<'_, f64>) -> Result<(), FerricError> {
        if q0 != self.pos {
            return Err(FerricError::General(format!(
                "MO stream: aux rows from {q0} arrived after rows up to {}",
                self.pos
            )));
        }
        let n = ao.shape()[0];
        let out = self.out.iter_mut();
        let mut outs: Vec<_> = out.map(|o| o.slice_mut(s![q0..q0 + n, ..])).collect();
        mo_transform_pairs_into(ao, self.pairs, &mut outs);
        self.pos = q0 + n;
        Ok(())
    }
}

/// Every pair's UNDRESSED MO block `(naux, width)`, in pair order, from AO
/// aux blocks the caller PRODUCES on the fly:
/// `produce(p0, p1)` returns raw rows `[p0, p1)`, shaped `(p1 - p0, nao, nao)`,
/// walked once in `block_naux`-row blocks. At most one AO block plus the MO
/// outputs is live, nothing goes to disk, and each block is produced exactly
/// once (one pass). The rows equal [`mo_blocks_dense`]' for any `block_naux`.
pub fn mo_blocks_produced(
    naux: usize,
    block_naux: usize,
    pairs: &[MoPair<'_>],
    mut produce: impl FnMut(usize, usize) -> Result<ndarray::Array3<f64>, FerricError>,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let block_naux = block_naux.max(1);
    let mut stream = MoStream::new(pairs, naux);
    let mut p0 = 0;
    while p0 < naux {
        let p1 = (p0 + block_naux).min(naux);
        let ao = produce(p0, p1)?;
        if ao.shape()[0] != p1 - p0 {
            return Err(FerricError::General(format!(
                "MO stream: the producer gave {} rows for [{p0}, {p1})",
                ao.shape()[0]
            )));
        }
        stream.feed(p0, ao.view())?;
        p0 = p1;
    }
    Ok(stream.out)
}

/// [`mo_blocks_produced`] from a dense AO-shaped tensor `(naux, nao, nao)` in core
/// (raw, or already dressed in the AO basis).
pub fn mo_blocks_dense(eri3_ao: ArrayView3<'_, f64>, pairs: &[MoPair<'_>]) -> Vec<Array2<f64>> {
    let mut stream = MoStream::new(pairs, eri3_ao.shape()[0]);
    stream
        .feed(0, eri3_ao)
        .expect("one block from row 0 is in order");
    stream.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rimp2::mo_transform_rows;
    use ndarray::Array3;

    /// The source and the streamed tensor fit the budget together at every
    /// budget the floor fits, both are whole when ample, and the tensor is
    /// whole wherever a spilled source fits beside it.
    #[test]
    fn a_split_budget_holds_the_source_and_the_tensor() {
        let (naux, nao, nmo) = (1621usize, 536usize, 517usize);
        let row = naux * nmo * 8;
        let t = StreamedBytes {
            whole: nmo * row,
            chunk: 256 * nmo * nmo * 8,
            floor: 3 * 8 * row,
        };
        let ao = naux * nao * nao * 8;
        let resident = 1_000_000_000;
        let ample = resident + t.whole + t.chunk + ao;
        let s = split_ao_source((naux, nao), t, resident, ample);
        assert_eq!((s.source_budget, s.beside), (ao, resident + t.chunk + ao));
        let mut panelled = 0;
        for gb10 in 11..100 {
            let budget = gb10 * 100_000_000;
            let s = split_ao_source((naux, nao), t, resident, budget);
            let held = s.source_budget.min(ao);
            if resident + t.floor > budget {
                assert_eq!(s.source_budget, 0);
                continue;
            }
            assert!(s.beside >= resident + held, "{budget}");
            assert!(s.beside + t.floor <= budget, "{budget}: {s:?}");
            if s.beside + t.whole > budget {
                panelled += 1;
            } else {
                assert!(resident + t.whole + t.chunk + held <= budget, "{budget}");
            }
        }
        assert!(panelled > 0, "no budget reached the panels");
        // Whole b_full beside a spilled source, where the two do not both fit.
        let budget = ample - ao / 2;
        let s = split_ao_source((naux, nao), t, resident, budget);
        assert!(s.source_budget < ao && s.beside + t.whole <= budget);
    }

    /// A small aux basis, whose MO chunk is as large as the tensor: a budget
    /// that holds the source and the tensor but not the chunk gives panels,
    /// and still holds the narrowest ones.
    #[test]
    fn a_split_budget_charges_the_chunk_of_a_tensor_that_fits_whole() {
        let (naux, n) = (200usize, 100usize);
        let row = n * n * 8;
        let t = StreamedBytes {
            whole: naux * row,
            chunk: naux * row,
            floor: 3 * 8 * naux * n * 8,
        };
        let budget = 430 * row;
        assert!(2 * naux * row <= budget && 3 * naux * row > budget);
        let s = split_ao_source((naux, n), t, 0, budget);
        assert_eq!(s.source_budget, naux * row);
        assert!(s.beside + t.whole > budget, "whole without its chunk");
        assert!(s.beside + t.floor <= budget);
    }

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
        for cuts in [
            vec![0, 3, 9, 10, 23],
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 23],
            vec![0, 8, 16, 23],
        ] {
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

    /// A factor on a left grid has the same bits in panels of any whole number
    /// of blocks, on every tier, as in one pass; the counts and widths here
    /// leave GEMM edges inside and between the panels.
    #[test]
    fn panels_of_whole_grid_blocks_have_the_bits_of_the_whole_factor() {
        let (naux, nao, chunk) = (45, 37, 20);
        let mut seed = 5u64;
        let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
        let m = Array2::from_shape_fn((naux, naux), |_| lcg(&mut seed));
        let cl = Array2::from_shape_fn((nao, 29), |_| lcg(&mut seed));
        let cr = Array2::from_shape_fn((nao, 31), |_| lcg(&mut seed));
        let blocks = |jp: &[MoPair<'_>], out: Vec<ArrayViewMut2<'_, f64>>| {
            let got = dressed_mo_blocks_dense(eri.view(), &m, jp, chunk);
            for (mut o, g) in out.into_iter().zip(&got) {
                o.assign(g);
            }
            Ok(())
        };
        for grid in [1usize, 3, 8] {
            let pair = [MoPair::on_left_grid(&cl, &cr, grid)];
            let whole = dressed_mo_blocks_dense(eri.view(), &m, &pair, chunk).remove(0);
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                for panel_rows in [grid, 2 * grid, 3 * grid, 29] {
                    let at = [Residency { tier, panel_rows }];
                    let mut p = ov_panels_by(blocks, naux, &pair, &at, "test")
                        .unwrap()
                        .remove(0);
                    let got = panel_block(&mut p, 31, (0, 29), (0, 31)).unwrap();
                    assert!(
                        got.iter()
                            .zip(&whole)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "grid {grid}, panels of {panel_rows}, {tier:?}"
                    );
                }
            }
        }
    }

    /// Pairs sharing their left coefficients share the half-transform and
    /// keep the bits of separate one-pair streams, at any block cuts and with
    /// the row fan-out on.
    #[test]
    fn shared_left_half_transform_keeps_the_bits() {
        for (naux, nao) in [(23, 5), (120, 220)] {
            let chunk = 8;
            let mut seed = 11u64;
            let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
            let m = Array2::from_shape_fn((naux, naux), |_| lcg(&mut seed));
            let co = Array2::from_shape_fn((nao, 8), |_| lcg(&mut seed));
            let cv = Array2::from_shape_fn((nao, 6), |_| lcg(&mut seed));
            let co2 = co.clone();
            // ov and oo share `co`; vv and `co2` (equal values, another
            // matrix) do not.
            let pairs = [
                MoPair::new(&co, &cv),
                MoPair::new(&cv, &cv),
                MoPair::new(&co, &co),
                MoPair::new(&co2, &cv),
            ];
            for cuts in [vec![0, naux], vec![0, 3, 9, 10, naux]] {
                let mut s = DressStream::new(&m, &pairs, (0, naux), chunk);
                for w in cuts.windows(2) {
                    s.feed(w[0], eri.slice(s![w[0]..w[1], .., ..])).unwrap();
                }
                for (k, got) in s.finish().iter().enumerate() {
                    let one = [pairs[k]];
                    let mut s1 = DressStream::new(&m, &one, (0, naux), chunk);
                    s1.feed(0, eri.view()).unwrap();
                    let want = s1.finish().pop().unwrap();
                    assert!(
                        got.iter()
                            .zip(&want)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "nao {nao} pair {k} cuts {cuts:?}"
                    );
                }
            }
        }
    }

    /// The pair loop gathers a block only from panels that cut one.
    #[test]
    fn gathered_bytes_are_one_block_of_a_cut_panel() {
        // 19 virtuals: blocks of 16 orbitals. 300 virtuals: of one.
        assert_eq!(pair_grid(40, 19).block(), 16);
        for whole in [16, 32, 40] {
            assert_eq!(gathered_pair_bytes(7, (40, 19), whole), 0);
        }
        for cut in [1, 5, 24] {
            assert_eq!(gathered_pair_bytes(7, (40, 19), cut), 7 * 16 * 19 * 8);
        }
        assert_eq!(gathered_pair_bytes(7, (40, 300), 1), 0);
    }

    /// Row panels run the GEMMs of the whole factor, so the record of a run in
    /// panels holds no departure. A panel below a block of its caller's grid is
    /// a change by live memory only where the numeric budget held the block and
    /// the pool is not that budget, else a narrowed choice. FAILS if every
    /// panelled factor is recorded as changed, or if a pool of the budget itself,
    /// which is short by the same at every run, is.
    #[test]
    fn only_a_cut_block_is_recorded_as_a_departure() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices, pool};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        const BUDGET: usize = 1 << 20;
        let of = |capacity: usize, note: &dyn Fn()| {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
            note();
            let c = choices::snapshot().remove(0);
            pool::clear_global();
            let says = c.describe().contains("CHANGED BY LIVE MEMORY");
            assert_eq!(says, c.changed.is_some(), "{c:?}");
            (c.narrowed.is_some(), c.changed.is_some())
        };
        for capacity in [BUDGET / 2, BUDGET, 2 * BUDGET] {
            for need in [1usize << 10, 1 << 50] {
                let rows = |panel| of(capacity, &|| note_row_panels(need, panel, 40));
                assert_eq!((rows(3), rows(40)), ((false, false), (false, false)));
            }
            let grid = |rows: usize, need: usize| {
                let cut = (rows, 16, 40);
                of(capacity, &|| {
                    note_grid_panels("test-grid", Some(BUDGET), cut, need)
                })
            };
            assert_eq!(grid(16, 1 << 50), (false, false));
            assert_eq!(grid(8, 1 << 50), (true, false));
            let same = capacity == BUDGET;
            assert_eq!(grid(8, 1 << 10), (same, !same), "pool of {capacity}");
        }
    }

    /// A pair with blocks of its own is dressed in them, however many right
    /// orbitals it has.
    #[test]
    fn own_blocks_are_the_dressing_blocks() {
        let c = Array2::zeros((1, 200));
        for own in [1, 8, 24] {
            let pair = MoPair::on_left_grid(&c, &c, own);
            assert_eq!(pair.dress_grid().block(), own);
        }
        assert_eq!(MoPair::new(&c, &c).dress_grid().block(), 1);
    }

    /// A factor in panels of any height, and the pair blocks formed from it,
    /// have the bits of the whole aux-major factor and its pair blocks: the
    /// heights split blocks of the transform, of the dressing and of the pair
    /// loop's columns.
    #[test]
    fn panel_heights_do_not_change_a_factor_or_its_pair_blocks() {
        let (naux, nao, nl, nr) = (37, 21, HALF_BLOCK + 9, 19);
        let mut seed = 5u64;
        let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
        let m = Array2::from_shape_fn((naux, naux), |_| lcg(&mut seed));
        let cl = Array2::from_shape_fn((nao, nl), |_| lcg(&mut seed));
        let cr = Array2::from_shape_fn((nao, nr), |_| lcg(&mut seed));
        let pair = [MoPair::new(&cl, &cr)];
        let (dress, pairs) = (pair[0].dress_grid().block(), pair_grid(nl, nr).block());
        assert!(dress > 1 && dress < pairs && pairs < nl);
        let whole = dressed_mo_blocks_dense(eri.view(), &m, &pair, 8)
            .pop()
            .unwrap();
        let want: Vec<Array2<f64>> = (0..nl)
            .map(|i| {
                let b_i = whole.slice(s![.., i * nr..(i + 1) * nr]);
                crate::rimp2::pair_block(&b_i, &whole.slice(s![.., i * nr..]), (i, nr))
            })
            .collect();
        for panel_rows in [nl, 1, 5, dress, pairs, pairs + 3] {
            for tier in [Tier::Memory, Tier::Recompute] {
                let blocks = |jp: &[MoPair<'_>], mut out: Vec<ArrayViewMut2<'_, f64>>| {
                    let got = dressed_mo_blocks_dense(eri.view(), &m, jp, 8);
                    out.iter_mut().zip(&got).for_each(|(o, g)| o.assign(g));
                    Ok(())
                };
                let r = [Residency { tier, panel_rows }];
                let mut b = ov_panels_by(blocks, naux, &pair, &r, "test")
                    .unwrap()
                    .pop()
                    .unwrap();
                let back = panel_block(&mut b, nr, (0, nl), (0, nr)).unwrap();
                assert!(back == whole, "{tier:?}, panels of {panel_rows}");
                let mut got = Vec::new();
                ov_pair_loop(
                    &mut b,
                    None,
                    (nr, nr),
                    true,
                    3,
                    |_, g| g.to_owned(),
                    |_, g| got.push(g),
                )
                .unwrap();
                assert!(got == want, "{tier:?}, pair loop, panels of {panel_rows}");
            }
        }
    }

    /// The tiles of a pair loop cover each pair once, in ascending order, each
    /// inside one block of the pair grid, whatever the rows asked for; and they
    /// are the blocks of the grid, so they follow the shape only.
    #[test]
    fn pair_tiles_cover_each_pair_once_in_grid_blocks() {
        for (nl, nr, nvr, triangular) in [
            (5, 5, 87, true),
            (7, 7, 130, true),
            (4, 6, 130, false),
            (3, 9, 400, false),
            (1, 1, 5, true),
        ] {
            let block = pair_grid(nr, nvr).block();
            let tiles = pair_tiles(0..nl, nr, nvr, triangular);
            let mut seen = vec![vec![0u8; nr]; nl];
            for t in &tiles {
                assert!(t.j0 < t.j1 && t.j1 <= nr, "{t:?}");
                assert_eq!(t.j0 / block, (t.j1 - 1) / block, "{t:?} crosses a block");
                (t.j0..t.j1).for_each(|j| seen[t.i][j] += 1);
            }
            assert!(tiles
                .windows(2)
                .all(|w| (w[0].i, w[0].j0) < (w[1].i, w[1].j0)));
            for (i, row) in seen.iter().enumerate() {
                for (j, &n) in row.iter().enumerate() {
                    assert_eq!(n, u8::from(!triangular || j >= i), "pair ({i}, {j})");
                }
            }
            // A wave's tiles are the same as the run's, row for row.
            let rows = pair_tiles(1..nl, nr, nvr, triangular);
            assert!(rows.iter().all(|t| tiles.contains(t)));
        }
        // More tiles than orbitals where the grid has several blocks.
        assert!(pair_tiles(0..5, 5, 87, true).len() > 5);
    }

    /// Dressing MO rows transformed elsewhere gives the bits of the AO stream.
    #[test]
    fn dressing_premade_mo_rows_matches_the_ao_stream() {
        let (naux, nao, chunk) = (19, 4, 6);
        let mut seed = 11u64;
        let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
        let m = Array2::from_shape_fn((naux, naux), |_| lcg(&mut seed));
        let cl = Array2::from_shape_fn((nao, 2), |_| lcg(&mut seed));
        let cr = Array2::from_shape_fn((nao, 3), |_| lcg(&mut seed));
        let pair = [MoPair::new(&cl, &cr)];
        let want = dressed_mo_blocks_dense(eri.view(), &m, &pair, chunk)
            .pop()
            .unwrap();
        let mo = mo_transform_rows(eri.view(), &cl, &cr);
        let got = dress_mo_rows(&m, mo.view(), (chunk, pair[0].dress_cols()));
        assert!(got
            .iter()
            .zip(&want)
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    /// Produced blocks of any width give the dense undressed bits; each block
    /// is produced once; a producer with the wrong row count is an error.
    #[test]
    fn produced_blocks_give_the_dense_bits_in_one_pass() {
        let (naux, nao) = (17, 6);
        let mut seed = 11u64;
        let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
        let cl = Array2::from_shape_fn((nao, 2), |_| lcg(&mut seed));
        let cr = Array2::from_shape_fn((nao, 4), |_| lcg(&mut seed));
        let pairs = [MoPair::new(&cl, &cr), MoPair::new(&cr, &cr)];
        let dense = mo_blocks_dense(eri.view(), &pairs);
        for block in [1, 4, 5, 17, 40] {
            let mut calls = 0;
            let got = mo_blocks_produced(naux, block, &pairs, |p0, p1| {
                calls += 1;
                Ok(eri.slice(s![p0..p1, .., ..]).to_owned())
            })
            .unwrap();
            assert_eq!(calls, naux.div_ceil(block.min(naux)), "block {block}");
            for (a, b) in got.iter().zip(&dense) {
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "block {block}"
                );
            }
        }
        let bad = mo_blocks_produced(naux, 4, &pairs, |p0, _| {
            Ok(eri.slice(s![p0..p0 + 1, .., ..]).to_owned())
        });
        assert!(bad.is_err());
    }
}
