//! Particle–particle ladders of spin-blocked doubles amplitudes,
//! `Z_ijab = Σ_cd (ac|bd) T_ijcd`, streamed from RI factors and an amplitude
//! store, and the matching hole–hole matrices.
//!
//! A [`SpinPair`] fixes how one spin block is stored, one occupied pair per
//! row:
//!
//! * [`SpinPair::Same`]: `T` antisymmetric in `ij` and in `ab`, stored as its
//!   strict pairs `(i<j)` × `(a<b)`, a quarter of the full block. Summing
//!   over `c<d` with `C⁻ = (ac|bd) − (ad|bc)` gives the same ladder.
//! * [`SpinPair::Mixed`]: `T[(i,J), (a,B)]`, nothing to pack.
//!
//! `W` is formed in blocks of virtual pairs (the blocks of
//! [`super::ladder`]); each is contracted with the amplitudes a panel of
//! occupied pairs at a time. Those are the columns of the product, so nothing
//! is summed across the amplitude panels, and neither tensor is ever whole in
//! memory unless its store is. That is [`spin_ladder`], for amplitudes on a
//! store and a ladder formed once.
//!
//! A solver that contracts the same `W` every iteration keeps its rows as
//! [`Panels`] ([`spin_rows_into`] is their producer: in memory, on disk, or
//! formed again on every pass) and calls [`stored_spin_ladder`], one large GEMM
//! per panel. Both take the amplitudes in the one order above.

use super::ladder::{
    antisymmetric_row, block_rows, for_w_blocks, npair_strict, pack_antisymmetric_rows, pair_grid,
    strict_start, tri_strict, w_block, PairRows, VvSource, PP_PACK_JOBS,
};
use super::panels::gemm_acc;
use crate::einsum::GEMM_K_BLOCK;
use crate::einsum_dyn_into;
use crate::grid::{Grid, MIN_FREE_EXTENT};
use crate::store::{placed, PanelStore, Panels, Residency, Tier};
use ferric_core::exec::Exec;
use ferric_core::memory::plan::sum_blocks;
use ferric_core::FerricError;
use ndarray::{s, Array2, ArrayD, ArrayView2, ArrayViewMut2, Axis};
use rayon::prelude::*;

/// One spin block of doubles amplitudes and its storage (see the module
/// notes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinPair {
    /// Both electrons of one spin: strict pairs `(i<j)` × `(a<b)`.
    Same {
        /// Occupied orbitals.
        no: usize,
        /// Virtual orbitals.
        nv: usize,
    },
    /// One electron of each spin: `(i,J)` × `(a,B)`.
    Mixed {
        /// Occupied orbitals of the first and the second spin.
        no: [usize; 2],
        /// Virtual orbitals of the first and the second spin.
        nv: [usize; 2],
    },
}

fn bad(what: String) -> FerricError {
    FerricError::General(format!("spin ladder: {what}"))
}

impl SpinPair {
    /// The whole `(i,j)` × `(a,b)` block of one set of orbitals, nothing
    /// assumed about its symmetry: the layout of closed-shell amplitudes, for
    /// their hole–hole ladder. Their particle–particle ladder is the packed
    /// one of [`super::ladder`].
    pub fn whole(no: usize, nv: usize) -> Self {
        SpinPair::Mixed {
            no: [no; 2],
            nv: [nv; 2],
        }
    }

    /// Occupied pairs: rows of the store.
    pub fn rows(self) -> usize {
        match self {
            SpinPair::Same { no, .. } => npair_strict(no),
            SpinPair::Mixed { no, .. } => no[0].saturating_mul(no[1]),
        }
    }

    /// Virtual pairs: f64 per row.
    pub fn cols(self) -> usize {
        match self {
            SpinPair::Same { nv, .. } => npair_strict(nv),
            SpinPair::Mixed { nv, .. } => nv[0].saturating_mul(nv[1]),
        }
    }

    /// f64 in the block.
    pub fn len(self) -> usize {
        self.rows().saturating_mul(self.cols())
    }

    /// Whether the block has no element (a spin with fewer than two electrons).
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// First occupied indices `i`.
    pub fn first(self) -> usize {
        match self {
            SpinPair::Same { no, .. } => no,
            SpinPair::Mixed { no, .. } => no[0],
        }
    }

    /// The store row of the first pair whose first index is `i` (all rows at
    /// `i = first()`).
    pub fn row_start(self, i: usize) -> usize {
        match self {
            SpinPair::Same { no, .. } => strict_start(i, no),
            SpinPair::Mixed { no, .. } => i.min(no[0]) * no[1],
        }
    }

    /// f64 per `W` row: `(d, c)` before any packing.
    fn w_width(self) -> usize {
        let (nd, nc) = self.w_dims();
        nd.saturating_mul(nc)
    }

    /// The widths of `d` and `c` in a `W` row (the inner electron's, then the
    /// outer one's). For a mixed pair the second spin is the outer electron,
    /// so a row is `[c][D]` as the amplitudes are.
    fn w_dims(self) -> (usize, usize) {
        match self {
            SpinPair::Same { nv, .. } => (nv, nv),
            SpinPair::Mixed { nv, .. } => (nv[0], nv[1]),
        }
    }

    fn w_pairs(self) -> PairRows {
        match self {
            SpinPair::Same { nv, .. } => PairRows::Strict(nv),
            SpinPair::Mixed { nv, .. } => PairRows::Rect {
                outer: nv[1],
                inner: nv[0],
            },
        }
    }

    /// The amplitude column of the ladder row `p`.
    fn column_of(self, p: usize) -> usize {
        match self {
            SpinPair::Same { .. } => p,
            SpinPair::Mixed { nv, .. } => (p % nv[0]) * nv[1] + p / nv[0],
        }
    }
}

/// What a ladder does with its rows `Z[p, (ij)]`, `p` the virtual pairs in
/// block order.
pub enum LadderOut<'o> {
    /// Add `Σ_{rows, cols} Z T` over the stored pairs.
    Overlap(&'o mut f64),
    /// Hand over each finished block, `(p0, Z)`.
    Rows(&'o mut dyn FnMut(usize, ArrayView2<'_, f64>) -> Result<(), FerricError>),
}

/// `Σ_{p, q} z[p, q] t[q, col(p0 + p)]`, one row of `z` at a time in order.
fn tile_overlap(pair: SpinPair, p0: usize, z: ArrayView2<'_, f64>, t: ArrayView2<'_, f64>) -> f64 {
    let parts: Vec<f64> = (0..z.nrows())
        .into_par_iter()
        .map(|p| {
            let col = t.column(pair.column_of(p0 + p));
            z.row(p).iter().zip(col).map(|(x, y)| x * y).sum()
        })
        .collect();
    parts.iter().sum()
}

/// Add the overlap of the ladder rows `z` (virtual pairs from `p0`) with the
/// amplitude rows `t` (occupied pairs from `ij0`) to `parts`, one entry per
/// `block` virtual pairs. In the summation blocks of `panels`, so whole-block
/// panels of any width give the same bits; and per block of virtual pairs, so the
/// width of the `W` panel moves none either.
fn add_overlaps(
    pair: SpinPair,
    (p0, z): (usize, ArrayView2<'_, f64>),
    (ij0, t): (usize, ArrayView2<'_, f64>),
    block: usize,
    parts: &mut [f64],
) {
    for (lo, hi) in sum_blocks(GEMM_K_BLOCK, ij0, ij0 + t.nrows()) {
        let rows = t.slice(s![lo - ij0..hi - ij0, ..]);
        let z = z.slice(s![.., lo..hi]);
        let tiles = z.axis_chunks_iter(Axis(0), block);
        for (k, (z, part)) in tiles.zip(&mut *parts).enumerate() {
            *part += tile_overlap(pair, p0 + k * block, z, rows);
        }
    }
}

/// The ladder of the amplitudes `t` (a [`SpinPair`] store) over `vv`, in
/// blocks of [`block_rows`]`(rows)` virtual pairs, so `rows` never moves a bit.
/// The factors are read once and the amplitudes once per block.
pub fn spin_ladder(
    vv: VvSource<'_, '_>,
    pair: SpinPair,
    t: &PanelStore,
    rows: usize,
    mut out: LadderOut<'_>,
) -> Result<(), FerricError> {
    if (t.rows(), t.cols()) != (pair.rows(), pair.cols()) {
        return Err(FerricError::General(format!(
            "spin ladder: a {}×{} amplitude store for {pair:?}",
            t.rows(),
            t.cols()
        )));
    }
    if pair.is_empty() {
        return Ok(());
    }
    let (nij, ncd, width) = (pair.rows(), pair.cols(), pair.w_width());
    let pairs = pair.w_pairs();
    let cap = block_rows(pairs.total(), rows).min(pairs.total());
    let mut z = vec![0.0f64; cap * nij];
    let err = |e| FerricError::General(format!("spin ladder: {e}"));
    let grid = pair_grid(pairs.total());
    for_w_blocks(vv, pairs, pair.w_dims(), rows, |p0, n, w| {
        if let SpinPair::Same { nv, .. } = pair {
            w.par_chunks_mut(width)
                .with_min_len(n.div_ceil(PP_PACK_JOBS))
                .for_each_init(
                    || vec![0.0; width],
                    |tmp, row| pack_antisymmetric_rows(nv, row, tmp),
                );
        }
        let c = ArrayView2::from_shape((n, width), &*w).map_err(err)?;
        let z = &mut z[..n * nij];
        z.fill(0.0);
        // The overlap of each block of virtual pairs.
        let mut parts = vec![0.0; n.div_ceil(grid.block())];
        t.for_each_panel(|ij0, tp| {
            let ij1 = ij0 + tp.nrows();
            // One GEMM per block of virtual pairs and block of occupied pairs.
            let tiles: Vec<_> = z
                .chunks_mut(grid.block() * nij)
                .zip(c.axis_chunks_iter(Axis(0), grid.block()))
                .collect();
            Exec::until_migrated().try_tiles_into(tiles, |(zj, c)| {
                let m = c.nrows();
                let mut zj = ArrayViewMut2::from_shape((m, nij), zj).map_err(err)?;
                for (lo, hi) in Grid::aux(nij).within(ij0, ij1) {
                    let tp = tp.slice(s![lo - ij0..hi - ij0, ..]);
                    let mut zj = zj.slice_mut(s![.., lo..hi]);
                    gemm_acc(1.0, c.slice(s![.., ..ncd]), tp.t(), &mut zj);
                }
                Ok::<(), FerricError>(())
            })?;
            if let LadderOut::Overlap(_) = &out {
                let z = ArrayView2::from_shape((n, nij), &*z).map_err(err)?;
                add_overlaps(pair, (p0, z), (ij0, tp), grid.block(), &mut parts);
            }
            Ok(())
        })?;
        match &mut out {
            LadderOut::Overlap(sum) => {
                parts.iter().for_each(|x| **sum += x);
                Ok(())
            }
            LadderOut::Rows(f) => f(p0, ArrayView2::from_shape((n, nij), &*z).map_err(err)?),
        }
    })
}

/// Add the ladder rows `z[p, (ij)]` (from row `p0`) of the occupied pairs from
/// `ij0` on into `out`, whole amplitude rows of those pairs.
pub fn add_ladder_rows(
    pair: SpinPair,
    (p0, ij0): (usize, usize),
    z: ArrayView2<'_, f64>,
    out: &mut [f64],
) {
    out.par_chunks_mut(pair.cols().max(1))
        .enumerate()
        .for_each(|(r, row)| {
            for (p, &x) in z.column(ij0 + r).iter().enumerate() {
                row[pair.column_of(p0 + p)] += x;
            }
        });
}

/// [`spin_ladder`] ADDED into `out`, the whole block in the amplitudes'
/// layout.
pub fn spin_ladder_into(
    vv: VvSource<'_, '_>,
    pair: SpinPair,
    t: &PanelStore,
    rows: usize,
    out: &mut [f64],
) -> Result<(), FerricError> {
    if out.len() != pair.len() {
        return Err(FerricError::General(format!(
            "spin ladder: out has {} f64, not the {} of {pair:?}",
            out.len(),
            pair.len()
        )));
    }
    let mut add = |p0: usize, z: ArrayView2<'_, f64>| -> Result<(), FerricError> {
        add_ladder_rows(pair, (p0, 0), z, out);
        Ok(())
    };
    spin_ladder(vv, pair, t, rows, LadderOut::Rows(&mut add))
}

/// A ladder kept as a store of its rows (`pair.cols()` virtual pairs of
/// `pair.rows()`), for a residual formed a panel of occupied pairs at a time.
pub struct SpinLadder {
    pair: SpinPair,
    store: PanelStore,
}

impl SpinLadder {
    /// Rows per panel read back. Shape only; it groups element-wise
    /// additions, so it never moves a bit.
    pub fn panel_rows(pair: SpinPair) -> usize {
        match pair {
            SpinPair::Same { nv, .. } => nv.max(1),
            SpinPair::Mixed { nv, .. } => nv[0].max(1),
        }
    }

    /// [`spin_ladder`] stored at `tier` under the label `what`.
    pub fn build(
        vv: VvSource<'_, '_>,
        pair: SpinPair,
        t: &PanelStore,
        rows: usize,
        (tier, what): (Tier, &str),
    ) -> Result<Self, FerricError> {
        let r = Residency {
            tier,
            panel_rows: Self::panel_rows(pair),
        };
        let (n, m) = (pair.cols(), pair.rows());
        let mut store = PanelStore::new(n, m, what, &placed(n, m, r))?;
        let mut write = |p0: usize, z: ArrayView2<'_, f64>| -> Result<(), FerricError> {
            store.write_rows(p0, z.as_slice().expect("whole rows are contiguous"))
        };
        spin_ladder(vv, pair, t, rows, LadderOut::Rows(&mut write))?;
        store.finish_writes()?;
        Ok(SpinLadder { pair, store })
    }

    /// Add the ladder of the occupied pairs from row `ij0` on into `out`
    /// (whole amplitude rows).
    pub fn add_into(&self, ij0: usize, out: &mut [f64]) -> Result<(), FerricError> {
        let cols = self.pair.cols();
        if !out.len().is_multiple_of(cols.max(1)) || ij0 * cols + out.len() > self.pair.len() {
            return Err(FerricError::General(format!(
                "spin ladder: {} f64 from row {ij0} are not rows of {:?}",
                out.len(),
                self.pair
            )));
        }
        if out.is_empty() {
            return Ok(());
        }
        self.store.for_each_panel(|p0, z| {
            add_ladder_rows(self.pair, (p0, ij0), z, out);
            Ok(())
        })
    }
}

/// Elements of the scratch of one block of [`spin_ladder`] when `rows` virtual
/// pairs are asked for: the `W` panel of the [`block_rows`] it takes, its ladder
/// rows and, for a same-spin pair, the packing rows.
pub fn spin_ladder_block_elems(pair: SpinPair, rows: usize) -> usize {
    if pair.is_empty() {
        return 0;
    }
    let rows = block_rows(pair.cols(), rows).min(pair.cols());
    let pack = match pair {
        SpinPair::Same { .. } => rows.min(PP_PACK_JOBS).saturating_mul(pair.w_width()),
        SpinPair::Mixed { .. } => 0,
    };
    rows.saturating_mul(pair.w_width().saturating_add(pair.rows()))
        .saturating_add(pack)
}

/// f64 [`spin_rows_into`] holds beside its output of `rows` rows.
pub fn spin_rows_scratch_elems(pair: SpinPair, rows: usize) -> usize {
    match pair {
        SpinPair::Same { .. } => rows.saturating_mul(pair.w_width()),
        SpinPair::Mixed { .. } => 0,
    }
}

/// The `W` rows of the virtual pairs from `p0` on, written into `out`
/// (`rows × pair.cols()`): the operand of [`stored_spin_ladder`], `pair.cols()`
/// rows in all. Columns are the amplitudes' virtual pairs. Rows `p` are those
/// pairs too for a same-spin pair, where the element is `(ac|bd) − (ad|bc)`;
/// for a mixed one they run over `(B, a)`, the second spin outermost, and the
/// element is `(ac|BD)`.
///
/// A producer for [`Panels`]: a row's bits do not depend on the panel it is formed
/// in when panels are multiples of [`PAIR_BLOCK`](super::ladder::PAIR_BLOCK)
/// rows. Holds [`spin_rows_scratch_elems`] more.
pub fn spin_rows_into(
    mut vv: VvSource<'_, '_>,
    pair: SpinPair,
    p0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let (rows, cols) = out.dim();
    if cols != pair.cols() || p0 + rows > pair.cols() {
        return Err(bad(format!(
            "W rows {p0}..{} by {cols} of {pair:?}",
            p0 + rows
        )));
    }
    if rows * cols == 0 {
        return Ok(());
    }
    let out = out
        .as_slice_mut()
        .ok_or_else(|| bad("output rows not contiguous".into()))?;
    let (pairs, dims) = (pair.w_pairs(), pair.w_dims());
    match pair {
        SpinPair::Same { nv, .. } => {
            let mut w = vec![0.0; spin_rows_scratch_elems(pair, rows)];
            w_block(&mut vv, pairs, dims, (p0, rows), &mut w)?;
            out.par_chunks_mut(cols)
                .zip(w.par_chunks(pair.w_width()))
                .for_each(|(o, w)| antisymmetric_row(nv, w, o));
        }
        // Formed in place.
        SpinPair::Mixed { .. } => {
            w_block(&mut vv, pairs, dims, (p0, rows), out)?;
        }
    }
    Ok(())
}

/// The ladder rows `Z[p, (ij)] = Σ_x W[p, x] T[(ij), x]` over the kept `W`
/// rows of [`spin_rows_into`], one GEMM per
/// [`PAIR_BLOCK`](super::ladder::PAIR_BLOCK) rows of `w`. `t` is the whole
/// amplitude block, one occupied pair per row. [`add_ladder_rows`] adds the
/// result into a block in the amplitudes' layout.
pub fn stored_spin_ladder(
    w: &mut Panels<'_>,
    pair: SpinPair,
    t: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, FerricError> {
    let n = pair.cols();
    if (w.rows(), w.cols()) != (n, n) || t.dim() != (pair.rows(), n) {
        return Err(bad(format!(
            "{}×{} W rows and {:?} amplitudes for {pair:?}",
            w.rows(),
            w.cols(),
            t.dim()
        )));
    }
    let mut z = Array2::<f64>::zeros((n, pair.rows()));
    if z.is_empty() {
        return Ok(z);
    }
    w.for_each_panel(|p0, panel| {
        let rows = p0..p0 + panel.nrows();
        let z = z.slice_mut(s![rows, ..]);
        pair_grid(n).par_gemm_rows((p0, MIN_FREE_EXTENT), 1.0, &panel, &t.t(), 1.0, z);
        Ok(())
    })?;
    Ok(z)
}

/// `out += x · y` under `spec`.
fn product_into(
    spec: &str,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    if out.is_empty() || x.is_empty() || y.is_empty() {
        return Ok(());
    }
    einsum_dyn_into(spec, x.into_dyn(), y.into_dyn(), out.into_dyn(), 1.0, 1.0)
        .map_err(|e| bad(format!("{spec}: {e}")))
}

/// `[i,j,a,b]` antisymmetric in each pair: `(no, nv)`.
fn strict_dims(x: &ArrayD<f64>) -> Result<(usize, usize), FerricError> {
    match *x.shape() {
        [no, no2, nv, nv2] if no == no2 && nv == nv2 => Ok((no, nv)),
        _ => Err(bad(format!(
            "same-spin amplitudes of shape {:?}",
            x.shape()
        ))),
    }
}

/// `T[(i<j), (a<b)]`, the [`SpinPair::Same`] block of `t[i,j,a,b]`
/// antisymmetric in each pair.
pub fn pack_strict(t: &ArrayD<f64>) -> Result<Array2<f64>, FerricError> {
    let (no, nv) = strict_dims(t)?;
    let t = t
        .as_slice()
        .ok_or_else(|| bad("amplitudes not contiguous".into()))?;
    let cols = npair_strict(nv);
    let mut out = Array2::<f64>::zeros((npair_strict(no), cols));
    if cols == 0 {
        return Ok(out);
    }
    let ij: Vec<usize> = (0..no)
        .flat_map(|i| (i + 1..no).map(move |j| i * no + j))
        .collect();
    out.as_slice_mut()
        .expect("fresh array")
        .par_chunks_mut(cols)
        .zip(&ij)
        .for_each(|(o, &ij)| {
            let block = &t[ij * nv * nv..(ij + 1) * nv * nv];
            let mut k = 0;
            for a in 0..nv {
                let row = &block[a * nv + a + 1..(a + 1) * nv];
                o[k..k + row.len()].copy_from_slice(row);
                k += row.len();
            }
        });
    Ok(out)
}

/// `out[i,j,a,b] += Z` from the same-spin ladder rows `z[(a<b), (i<j)]`, with
/// the signs of an antisymmetric tensor on the other three images.
pub fn add_strict_ladder(z: ArrayView2<'_, f64>, out: &mut ArrayD<f64>) -> Result<(), FerricError> {
    let (no, nv) = strict_dims(out)?;
    let nij = npair_strict(no);
    if z.dim() != (npair_strict(nv), nij) {
        return Err(bad(format!(
            "ladder rows {:?} do not match an output of shape {:?}",
            z.dim(),
            out.shape()
        )));
    }
    if z.is_empty() {
        return Ok(());
    }
    let z = z
        .to_slice()
        .ok_or_else(|| bad("ladder rows not contiguous".into()))?;
    out.as_slice_mut()
        .ok_or_else(|| bad("output not contiguous".into()))?
        .par_chunks_mut(nv * nv)
        .enumerate()
        .for_each(|(ij, block)| {
            let (i, j) = (ij / no, ij % no);
            if i == j {
                return;
            }
            let (sign, lo, hi) = if i < j { (1.0, i, j) } else { (-1.0, j, i) };
            let mut k = tri_strict(lo, hi, no);
            for a in 0..nv {
                for b in a + 1..nv {
                    let v = sign * z[k];
                    block[a * nv + b] += v;
                    block[b * nv + a] -= v;
                    k += nij;
                }
            }
        });
    Ok(())
}

/// The hole–hole matrix of a spin block, from the integrals
/// `img[(i,k),(j,l)] = (ik|jl)` a GEMM of two factors leaves, `i, k` in the
/// first occupied space and `j, l` in the second: `V[(i,J),(k,L)] = (ik|JL)`,
/// or `V[(i<j),(k<l)] = (ik|jl) − (il|jk)` for a same-spin pair. The hh ladder
/// is `V T`, over the rows of the block ([`hole_ladder_into`],
/// [`hole_ladder_panel_into`]).
pub fn hole_matrix(pair: SpinPair, img: ArrayView2<'_, f64>) -> Array2<f64> {
    match pair {
        SpinPair::Mixed { no: [n1, n2], .. } => img
            .into_shape_with_order((n1, n1, n2, n2))
            .expect("the GEMM image is (n1², n2²)")
            .permuted_axes([0, 2, 1, 3])
            .as_standard_layout()
            .into_owned()
            .into_shape_with_order((n1 * n2, n1 * n2))
            .expect("fresh copy"),
        SpinPair::Same { no, .. } => {
            let pairs: Vec<(usize, usize)> = (0..no)
                .flat_map(|i| (i + 1..no).map(move |j| (i, j)))
                .collect();
            Array2::from_shape_fn((pairs.len(), pairs.len()), |(p, q)| {
                let ((i, j), (k, l)) = (pairs[p], pairs[q]);
                img[[i * no + k, j * no + l]] - img[[i * no + l, j * no + k]]
            })
        }
    }
}

/// The hh ladder `out[(ij), x] += Σ_kl V[(ij),(kl)] T[(kl), x]` of amplitudes
/// held in memory, `V` from [`hole_matrix`].
pub fn hole_ladder_into(
    v: ArrayView2<'_, f64>,
    t: ArrayView2<'_, f64>,
    out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    product_into("pq,qx->px", v, t, out)
}

/// [`hole_ladder_into`] added into ladder rows `z[x, (ij)]`, the layout
/// [`stored_spin_ladder`] leaves.
pub fn hole_ladder_rows_into(
    v: ArrayView2<'_, f64>,
    t: ArrayView2<'_, f64>,
    z: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    product_into("qx,pq->xp", t, v, z)
}

/// `x[p,q,r,s]` as the matrix `[(p,q), (r,s)]`.
pub fn pair_matrix(x: &ArrayD<f64>) -> Result<ArrayView2<'_, f64>, FerricError> {
    let &[p, q, r, s] = x.shape() else {
        return Err(bad(format!("rank-4 tensor expected, got {:?}", x.shape())));
    };
    x.view()
        .into_shape_with_order((p * q, r * s))
        .map_err(|e| bad(format!("pair matrix: {e}")))
}

/// [`hole_ladder_into`] on whole four-index blocks, with an intermediate in
/// the usual order of the coupled-cluster equations: `out[i,j,a,b] +=
/// Σ_kl w[k,l,i,j] t[k,l,a,b]`. All are in standard layout.
pub fn add_hole_ladder(
    w: &ArrayD<f64>,
    t: &ArrayD<f64>,
    out: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let (w, t) = (pair_matrix(w)?, pair_matrix(t)?);
    let dims = (w.ncols(), t.ncols());
    let out = out
        .view_mut()
        .into_shape_with_order(dims)
        .map_err(|e| bad(format!("hh ladder output: {e}")))?;
    hole_ladder_into(w.t(), t, out)
}

/// The hh ladder of a residual panel, the block's rows from `r0` on (`out`,
/// whole rows), with the amplitudes on a store: one GEMM per block of `t`, of
/// the rows of `v` and of the columns, so neither the residual panel nor the
/// amplitude panel (of whole blocks) moves a bit.
pub fn hole_ladder_panel_into(
    v: ArrayView2<'_, f64>,
    t: &PanelStore,
    r0: usize,
    out: &mut [f64],
) -> Result<(), FerricError> {
    let cols = t.cols();
    if out.is_empty() {
        return Ok(());
    }
    let n = out.len() / cols;
    if r0 + n > v.nrows() || v.ncols() != t.rows() {
        return Err(bad(format!(
            "hh rows {r0}..{} of {:?} with {} amplitude rows",
            r0 + n,
            v.dim(),
            t.rows()
        )));
    }
    let mut out = ArrayViewMut2::from_shape((n, cols), out)
        .map_err(|e| bad(format!("hh ladder panel: {e}")))?;
    let grid = Grid::new(v.nrows(), MIN_FREE_EXTENT);
    t.for_each_panel(|k0, panel| {
        for (lo, hi) in Grid::aux(t.rows()).within(k0, k0 + panel.nrows()) {
            let t = panel.slice(s![lo - k0..hi - k0, ..]);
            let v = v.slice(s![.., lo..hi]);
            let at = (r0, 2 * MIN_FREE_EXTENT);
            grid.par_gemm_rows_of(at, 1.0, &v, &t, 1.0, out.view_mut());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::super::ladder::VvBlocks;
    use super::*;

    fn f(x: usize) -> f64 {
        (x as f64 * 0.731_058_5).sin()
    }

    const NAUX: usize = 11;

    fn factor(seed: usize, n: usize) -> Array2<f64> {
        Array2::from_shape_fn((NAUX, n * n), |(p, x)| {
            let (a, c) = ((x / n).min(x % n), (x / n).max(x % n));
            f(seed + p * 131 + a * 17 + c * 3) / (1.0 + p as f64)
        })
    }

    fn panels(b: &Array2<f64>, tier: Tier, panel_rows: usize) -> Panels<'static> {
        let b = b.clone();
        let r = Residency { tier, panel_rows };
        Panels::build(b.nrows(), b.ncols(), "test B_vv", &r, move |p0, mut out| {
            let p1 = p0 + out.nrows();
            out.assign(&b.slice(s![p0..p1, ..]));
            Ok(())
        })
        .expect("factor panels")
    }

    /// The full `T_ijcd` behind a store row and column.
    fn full(pair: SpinPair, t: &Array2<f64>, ij: (usize, usize), cd: (usize, usize)) -> f64 {
        match pair {
            SpinPair::Mixed { no, nv } => t[[ij.0 * no[1] + ij.1, cd.0 * nv[1] + cd.1]],
            SpinPair::Same { no, nv } => {
                if ij.0 == ij.1 || cd.0 == cd.1 {
                    return 0.0;
                }
                let at = |x: (usize, usize), n: usize| {
                    let (lo, hi) = (x.0.min(x.1), x.0.max(x.1));
                    strict_start(lo, n) + hi - lo - 1
                };
                let sign = if (ij.0 < ij.1) == (cd.0 < cd.1) {
                    1.0
                } else {
                    -1.0
                };
                sign * t[[at(ij, no), at(cd, nv)]]
            }
        }
    }

    /// The occupied (or virtual) pairs of the store rows (or columns).
    fn pairs_of(same: bool, n: [usize; 2]) -> Vec<(usize, usize)> {
        (0..n[0])
            .flat_map(|i| (if same { i + 1 } else { 0 }..n[1]).map(move |j| (i, j)))
            .collect()
    }

    fn spaces(pair: SpinPair) -> (bool, [usize; 2], [usize; 2]) {
        match pair {
            SpinPair::Same { no, nv } => (true, [no; 2], [nv; 2]),
            SpinPair::Mixed { no, nv } => (false, no, nv),
        }
    }

    /// `Σ_cd Σ_P B1[P,ac] B2[P,bd] T_ijcd` by nested sums over the full
    /// (unpacked) tensors.
    fn reference(pair: SpinPair, b: [&Array2<f64>; 2], t: &Array2<f64>) -> Array2<f64> {
        let (same, no, nv) = spaces(pair);
        let (occ, vir) = (pairs_of(same, no), pairs_of(same, nv));
        Array2::from_shape_fn((occ.len(), vir.len()), |(r, k)| {
            let (a, v) = vir[k];
            let mut z = 0.0;
            for c in 0..nv[0] {
                for d in 0..nv[1] {
                    let w: f64 = (0..NAUX)
                        .map(|p| b[0][[p, a * nv[0] + c]] * b[1][[p, v * nv[1] + d]])
                        .sum();
                    z += w * full(pair, t, occ[r], (c, d));
                }
            }
            z
        })
    }

    const PAIRS: [SpinPair; 2] = [
        SpinPair::Same { no: 4, nv: 7 },
        SpinPair::Mixed {
            no: [4, 3],
            nv: [6, 7],
        },
    ];

    /// Same- and mixed-spin ladders equal the nested sum over the unpacked
    /// tensors, whole, as an overlap and through the packed store, with the
    /// same bits on every tier and at 1 and 4 threads.
    #[test]
    fn spin_ladders_match_the_nested_sum_on_every_tier() {
        for pair in PAIRS {
            let (same, _, nv) = spaces(pair);
            let (b1, b2) = (factor(1, nv[0]), factor(if same { 1 } else { 900 }, nv[1]));
            let t =
                Array2::from_shape_fn((pair.rows(), pair.cols()), |(r, c)| f(5 + 97 * r + 7 * c));
            let want = reference(pair, [&b1, &b2], &t);
            assert!(want.iter().any(|x| x.abs() > 1e-2), "vacuous");
            for (rows, pr, tr) in [(1, NAUX, 100), (5, 4, 2), (1000, 3, 5)] {
                let mut seen: Vec<Vec<u64>> = Vec::new();
                for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                    let t_tier = if tier == Tier::Recompute {
                        Tier::Disk
                    } else {
                        tier
                    };
                    let r = Residency {
                        tier: t_tier,
                        panel_rows: tr,
                    };
                    let mut ts = PanelStore::new(pair.rows(), pair.cols(), "test T", &r).unwrap();
                    ts.write_rows(0, t.as_slice().unwrap()).unwrap();
                    ts.finish_writes().unwrap();
                    let (mut p1, mut p2) = (panels(&b1, tier, pr), panels(&b2, tier, pr));
                    let mut run = |out: LadderOut<'_>| {
                        let vv = if same {
                            VvSource::Same(&mut p1)
                        } else {
                            VvSource::Mixed {
                                outer: &mut p2,
                                inner: &mut p1,
                            }
                        };
                        spin_ladder(vv, pair, &ts, rows, out).unwrap();
                    };
                    let mut z = vec![0.0; pair.len()];
                    let mut add = |p0: usize, v: ArrayView2<'_, f64>| -> Result<(), FerricError> {
                        add_ladder_rows(pair, (p0, 0), v, &mut z);
                        Ok(())
                    };
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(if tier == Tier::Disk { 1 } else { 4 })
                        .build()
                        .unwrap();
                    pool.in_place_scope(|_| run(LadderOut::Rows(&mut add)));
                    let mut e = 0.0;
                    run(LadderOut::Overlap(&mut e));
                    let e_want: f64 = want.iter().zip(&t).map(|(x, y)| x * y).sum();
                    assert!((e - e_want).abs() < 1e-11, "{pair:?}: {e} vs {e_want}");
                    for (x, y) in z.iter().zip(&want) {
                        assert!((x - y).abs() < 1e-12, "{pair:?} {tier:?}: {x} vs {y}");
                    }
                    let vv = if same {
                        VvSource::Same(&mut p1)
                    } else {
                        VvSource::Mixed {
                            outer: &mut p2,
                            inner: &mut p1,
                        }
                    };
                    let kept = SpinLadder::build(vv, pair, &ts, rows, (t_tier, "test Z")).unwrap();
                    let mut unpacked = vec![0.0; pair.len()];
                    let step = 2 * pair.cols();
                    for (k, run) in unpacked.chunks_mut(step).enumerate() {
                        kept.add_into(2 * k, run).unwrap();
                    }
                    assert!(unpacked == z, "{pair:?} {tier:?}: packed store");
                    let mut bits: Vec<u64> = z.iter().map(|x| x.to_bits()).collect();
                    bits.push(e.to_bits());
                    seen.push(bits);
                }
                assert!(seen.iter().all(|b| *b == seen[0]), "{pair:?} rows {rows}");
            }
        }
    }

    fn on_threads<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build();
        pool.unwrap().install(f)
    }

    /// Amplitude panels of 128, 256 and all the pair rows (more than 256)
    /// give the same bits at 1 and 4 threads, for the ladder rows and for the
    /// overlap; panels that
    /// cut the blocks move the overlap of one ladder or the other. Fails when
    /// the overlap is added up once per panel.
    #[test]
    fn amplitude_panels_of_whole_blocks_give_the_same_bits() {
        let pairs = [
            SpinPair::Same { no: 26, nv: 7 },
            SpinPair::Mixed {
                no: [18, 17],
                nv: [6, 7],
            },
        ];
        let mut moved = 0;
        for pair in pairs {
            assert!(pair.rows() > 2 * GEMM_K_BLOCK, "too few pair rows");
            let (same, _, nv) = spaces(pair);
            let (b1, b2) = (factor(1, nv[0]), factor(if same { 1 } else { 900 }, nv[1]));
            let t =
                Array2::from_shape_fn((pair.rows(), pair.cols()), |(r, c)| f(5 + 97 * r + 7 * c));
            let at = |panel: usize| {
                let flat = t.iter().copied().collect();
                let ts =
                    PanelStore::from_vec(pair.rows(), pair.cols(), panel, "test T", flat).unwrap();
                let (mut p1, mut p2) = (
                    panels(&b1, Tier::Memory, NAUX),
                    panels(&b2, Tier::Memory, NAUX),
                );
                let mut run = |out: LadderOut<'_>| {
                    let vv = if same {
                        VvSource::Same(&mut p1)
                    } else {
                        VvSource::Mixed {
                            outer: &mut p2,
                            inner: &mut p1,
                        }
                    };
                    spin_ladder(vv, pair, &ts, 1000, out).unwrap();
                };
                let (mut z, mut e) = (vec![0.0; pair.len()], 0.0);
                run(LadderOut::Rows(&mut |p0, v| {
                    add_ladder_rows(pair, (p0, 0), v, &mut z);
                    Ok(())
                }));
                run(LadderOut::Overlap(&mut e));
                let z: Vec<u64> = z.iter().map(|x| x.to_bits()).collect();
                (z, e.to_bits())
            };
            let whole = at(pair.rows());
            for panel in [GEMM_K_BLOCK, 2 * GEMM_K_BLOCK, pair.rows()] {
                for threads in [1, 4] {
                    let got = on_threads(threads, || at(panel));
                    let what = format!("{pair:?}, {panel} at {threads} threads");
                    assert!(got.0 == whole.0, "{what}: ladder rows");
                    assert_eq!(got.1, whole.1, "{what}: overlap");
                }
            }
            moved += [32, 50, 64, 100]
                .iter()
                .filter(|&&p| at(p).1 != whole.1)
                .count();
        }
        assert!(moved > 0, "vacuous: no cut of a block moves the overlap");
    }

    /// The overlap has the same bits at every width of the `W` panel and at 1
    /// and 4 threads, with more than two blocks of virtual pairs and of occupied pairs. Fails when
    /// it is added up once per `W` panel.
    #[test]
    fn w_panels_of_any_width_give_the_same_overlap() {
        let pairs = [
            SpinPair::Same { no: 18, nv: 25 },
            SpinPair::Mixed {
                no: [13, 12],
                nv: [17, 18],
            },
        ];
        for pair in pairs {
            let block = pair_grid(pair.cols()).block();
            assert!(pair.cols() > 2 * block && pair.rows() > GEMM_K_BLOCK);
            let (same, _, nv) = spaces(pair);
            let (b1, b2) = (factor(1, nv[0]), factor(if same { 1 } else { 900 }, nv[1]));
            let t = (0..pair.len()).map(|x| f(5 + 97 * x)).collect();
            let ts = PanelStore::from_vec(pair.rows(), pair.cols(), 1000, "test T", t).unwrap();
            let at = |rows: usize| {
                let (mut p1, mut p2) = (
                    panels(&b1, Tier::Memory, NAUX),
                    panels(&b2, Tier::Memory, NAUX),
                );
                let vv = if same {
                    VvSource::Same(&mut p1)
                } else {
                    VvSource::Mixed {
                        outer: &mut p2,
                        inner: &mut p1,
                    }
                };
                let mut e = 0.0;
                spin_ladder(vv, pair, &ts, rows, LadderOut::Overlap(&mut e)).unwrap();
                e
            };
            let whole = at(pair.cols());
            assert!(whole.abs() > 1e-6, "vacuous");
            for rows in [1, 2 * block, 2 * block + 5, pair.cols()] {
                for threads in [1, 4] {
                    assert_eq!(
                        on_threads(threads, || at(rows)).to_bits(),
                        whole.to_bits(),
                        "{pair:?}, {rows} pairs at {threads} threads"
                    );
                }
            }
        }
    }

    /// Integrals formed in panels of `a` give the ladder their own factors
    /// give, with the same bits in every panel, each panel formed once.
    #[test]
    fn an_integral_source_gives_the_factored_ladder() {
        for pair in PAIRS {
            let (same, _, nv) = spaces(pair);
            let (b1, b2) = (factor(1, nv[0]), factor(if same { 1 } else { 900 }, nv[1]));
            let t = Array2::from_shape_fn((pair.rows(), pair.cols()), |(r, c)| f(r * 31 + c));
            let want = reference(pair, [&b1, &b2], &t);
            let flat = t.iter().copied().collect();
            let ts = PanelStore::from_vec(pair.rows(), pair.cols(), 3, "test T", flat).unwrap();
            let v = b1.t().dot(&b2); // [(b d), (a c)]
            let (nd, nc) = (nv[0], nv[1]);
            let mut seen: Vec<Vec<u64>> = Vec::new();
            for panel in [nc, 1, 3] {
                let mut z = vec![0.0; pair.len()];
                let mut formed = Vec::new();
                let mut blocks = VvBlocks::new(nc, panel, |a0, a1| {
                    formed.push(a0);
                    let block = Array2::from_shape_fn(((a1 - a0) * nd * nd, nc), |(r, c)| {
                        v[[r % (nd * nd), (a0 + r / (nd * nd)) * nc + c]]
                    });
                    Ok(vec![((a0, a1), block.into_raw_vec_and_offset().0)])
                });
                spin_ladder_into(VvSource::Blocks(&mut blocks), pair, &ts, 4, &mut z).unwrap();
                drop(blocks);
                // The last `a` of a strict pair a < b has no row.
                let outer = if same { nc - 1 } else { nc };
                assert_eq!(formed, (0..outer).step_by(panel).collect::<Vec<_>>());
                for (x, y) in z.iter().zip(&want) {
                    assert!((x - y).abs() < 1e-12, "{pair:?}: {x} vs {y}");
                }
                seen.push(z.iter().map(|x| x.to_bits()).collect());
            }
            assert!(seen.iter().all(|z| *z == seen[0]), "{pair:?}");
        }
    }

    /// The hole matrices contract to `Σ_kl (ik|jl) T_kl` over all `k, l`.
    #[test]
    fn hole_matrices_match_the_nested_sum() {
        for pair in PAIRS {
            let (same, no, nv) = spaces(pair);
            let img = Array2::from_shape_fn((no[0] * no[0], no[1] * no[1]), |(x, y)| f(x * 7 + y));
            let t = Array2::from_shape_fn((pair.rows(), pair.cols()), |(r, c)| f(r * 31 + c));
            let v = hole_matrix(pair, img.view());
            let flat = t.iter().copied().collect();
            let ts = PanelStore::from_vec(pair.rows(), pair.cols(), 2, "test T", flat).unwrap();
            let mut got = Array2::<f64>::zeros(t.raw_dim());
            hole_ladder_panel_into(v.view(), &ts, 0, got.as_slice_mut().unwrap()).unwrap();
            let (occ, vir) = (pairs_of(same, no), pairs_of(same, nv));
            for (r, &(i, j)) in occ.iter().enumerate() {
                for (c, &ab) in vir.iter().enumerate() {
                    let mut want = 0.0;
                    for k in 0..no[0] {
                        for l in 0..no[1] {
                            let w = img[[i * no[0] + k, j * no[1] + l]];
                            want += w * full(pair, &t, (k, l), ab);
                        }
                    }
                    assert!((got[[r, c]] - want).abs() < 1e-12);
                }
            }
        }
    }

    /// The ladder has the same bits at every block and amplitude panel width of
    /// whole blocks.
    #[test]
    fn spin_ladder_bits_do_not_depend_on_the_widths() {
        for pair in [
            SpinPair::Same { no: 18, nv: 29 },
            SpinPair::Mixed {
                no: [15, 17],
                nv: [19, 23],
            },
        ] {
            let (same, _, nv) = spaces(pair);
            let (b1, b2) = (factor(1, nv[0]), factor(if same { 1 } else { 900 }, nv[1]));
            let t: Vec<f64> = (0..pair.len()).map(|x| f(3 * x + 1)).collect();
            assert!(pair.rows() > GEMM_K_BLOCK && pair.cols() > 3 * GEMM_K_BLOCK);
            let run = |rows: usize, t_rows: usize| {
                let t = PanelStore::from_vec(pair.rows(), pair.cols(), t_rows, "T", t.clone());
                let (mut p1, mut p2) = (
                    panels(&b1, Tier::Memory, NAUX),
                    panels(&b2, Tier::Memory, NAUX),
                );
                let vv = if same {
                    VvSource::Same(&mut p1)
                } else {
                    VvSource::Mixed {
                        outer: &mut p2,
                        inner: &mut p1,
                    }
                };
                let mut out = vec![0.0; pair.len()];
                spin_ladder_into(vv, pair, &t.unwrap(), rows, &mut out).unwrap();
                out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            let want = run(pair.cols(), pair.rows());
            for (rows, t_rows) in [(1, 128), (256, pair.rows()), (300, 128)] {
                assert!(run(rows, t_rows) == want, "{pair:?}, {rows}, {t_rows}");
            }
        }
    }
}
