//! The pair-packed particle–particle ladder `Z_ijab = Σ_cd W_abcd τ_ijcd` for
//! a `W` with the pair symmetry `W_abcd = W_badc` and a `τ` with
//! `τ_ijcd = τ_jidc` (closed-shell, spin-adapted amplitudes).
//!
//! Two routes share it. The dense route holds the packed `(ac|bd)` rows
//! ([`packed_vacbd`], `nv²·nv(nv+1)/2`) and contracts them
//! ([`packed_dense_ladder`]); the RI route never holds them and rebuilds `W`
//! from RI factors in pair-packed `a` panels of width `blk`
//! ([`ri_ladder_panels`], [`ri_ladder_contract_bare`], panel memory
//! [`ri_panel_elems`]), or from factors on the tensor store in blocks of
//! packed pairs ([`ri_ladder_store_rows_into`], [`PackedLadder`]). Between the
//! two, a solver can keep the packed rows as [`Panels`] ([`packed_rows_into`],
//! [`stored_ladder_into`]): in memory, on disk or formed again per pass. A `W`
//! dressed by singles enters through the `L` and `X` factors of
//! [`ri_ladder_panels`].

use crate::einsum_dyn_into;
use crate::grid::{Grid, MIN_FREE_EXTENT};
use crate::store::{placed, PanelStore, Panels, Residency, Tier};
use ferric_core::exec::Exec;
use ferric_core::FerricError;
use ndarray::{s, Array2, ArrayD, ArrayView2, ArrayViewMut2, Axis, IxDyn};
use rayon::prelude::*;

// ===================== pair-packed ladder (both routes) =====================
//
// The ladder `Z_ijab = Σ_cd W_abcd τ_ijcd` has two symmetries for closed-shell
// amplitudes: `τ_ijcd = τ_jidc` (t2 and t1⊗t1 are symmetric under the pair swap)
// and `W_abcd = W_badc` (`(ac|bd) = (bd|ac)`, and the two t1 dressings map into
// each other). Splitting both factors into parts symmetric and antisymmetric
// under `c↔d`,
//
//   τ±_{ij,cd} = ½(τ_ijcd ± τ_ijdc),   W±_{ab,cd} = ½(W_abcd ± W_abdc),
//
// gives `Z = Z⁺ + Z⁻` with `Z^±_ijab = Σ_cd W^±_abcd τ^±_ijcd` (the cross terms
// vanish: a symmetric times an antisymmetric matrix sums to zero). `Z⁺` is
// symmetric in `(i,j)` and in `(a,b)`, `Z⁻` antisymmetric in both, so each is
// one GEMM over packed pairs `i≤j`, `a≤b`, `c≤d` (`Z⁻`: strict `<`), with the
// off-diagonal `c<d` weight 2 folded into the packed `W` rows:
//
//   C⁺[(a≤b), (c≤d)] = W_abcd + W_abdc  (c<d),  W_abcc  (c=d)
//   C⁻[(a≤b), (c<d)] = W_abcd − W_abdc           (the a=b row is 0)
//   τ⁺[(i≤j), (c≤d)] = ½(τ_ijcd + τ_ijdc)  (c<d),  τ_ijcc  (c=d)
//   τ⁻[(i<j), (c<d)] = ½(τ_ijcd − τ_ijdc)
//   Z⁺ = C⁺ τ⁺ᵀ,  Z⁻ = C⁻ τ⁻ᵀ,
//   Z_ijab = Z⁺[(ab),(ij)] + s_ij s_ab Z⁻[(ab),(ij)]   (s = −1 for a swapped pair;
//                                                     no Z⁻ when i=j or a=b)
//
// That is about a quarter of the `no²·nv⁴` GEMM. Only the `i≤j` half of τ is
// read, so the result is the ladder of the pair-symmetrized τ: identical in
// exact arithmetic, and different from the unpacked ladder at rounding level
// when τ's symmetry holds only to rounding (as it does in the solver).
// Derivation check: scripts/queue/out/perf-2026-12-05/fix-ccladder/
// packed_ladder_check.py (numpy, with the two mutations below shown visible).
//
// The C⁺ and C⁻ rows of one pair `(a,b)` sit side by side in ONE row of
// length `nv²` (`npair(nv) + npair_strict(nv) = nv²`), which is exactly the
// size of the `[d][c]` block of `W_ab··` they are packed from; so the rows of
// all `b ≥ a` for one `a` are packed in place over the GEMM that produced them.

/// Packed index of the pair `(lo, hi)`, `lo ≤ hi < n`: row-major upper
/// triangle including the diagonal.
#[inline]
fn tri(lo: usize, hi: usize, n: usize) -> usize {
    lo * (2 * n - lo + 1) / 2 + (hi - lo)
}

/// Packed index of the pair `(lo, hi)`, `lo < hi < n`: row-major strict upper
/// triangle.
#[inline]
pub(crate) fn tri_strict(lo: usize, hi: usize, n: usize) -> usize {
    lo * (2 * n - lo - 1) / 2 + (hi - lo - 1)
}

/// Pairs `lo ≤ hi < n`.
pub fn npair(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Pairs `lo < hi < n`.
pub fn npair_strict(n: usize) -> usize {
    n * n.saturating_sub(1) / 2
}

/// Packed index of the first pair `(lo, hi)`, `lo < hi < n`, with `lo = i`
/// (all pairs when `i = n`): the strict pairs of the first indices `i0..i1`
/// are the packed rows `strict_start(i0, n)..strict_start(i1, n)`.
pub fn strict_start(i: usize, n: usize) -> usize {
    npair_strict(n) - npair_strict(n - i.min(n))
}

/// Elements of the packed-ladder scratch one ladder call holds besides its
/// `no²·nv²` result: `τ⁺`, `τ⁻`, `Z⁺` and `Z⁻` (whose rows run over all
/// `a ≤ b`, the `a = b` rows being zero).
pub fn packed_ladder_scratch_elems(no: usize, nv: usize) -> usize {
    let (po, pom) = (npair(no), npair_strict(no));
    let (pv, pvm) = (npair(nv), npair_strict(nv));
    po.saturating_mul(pv)
        .saturating_add(pom.saturating_mul(pvm))
        .saturating_add(pv.saturating_mul(po.saturating_add(pom)))
}

/// Elements of the RI ladder's `W` panel at `a`-block width `blk`: slot `a`
/// holds the `(nv − a)·nv²` rows of pairs `(a, b ≥ a)`, and the panel is
/// sized for the first (widest) block, `a = 0..blk`.
pub fn ri_panel_elems(nv: usize, blk: usize) -> usize {
    let blk = blk.min(nv);
    (0..blk)
        .map(|a| (nv - a).saturating_mul(nv.saturating_mul(nv)))
        .fold(0usize, usize::saturating_add)
}

/// Elements of the packed `W` block: `npair(nv)` rows of `nv²`.
pub fn packed_w_elems(nv: usize) -> usize {
    npair(nv).saturating_mul(nv.saturating_mul(nv))
}

/// Elements of the packed `τ⁺` and `τ⁻` alone (the scratch of
/// [`ri_ladder_bare_store_into`], which never forms `Z±` whole).
pub fn packed_tau_elems(no: usize, nv: usize) -> usize {
    npair(no)
        .saturating_mul(npair(nv))
        .saturating_add(npair_strict(no).saturating_mul(npair_strict(nv)))
}

/// Rows of `Z⁺`/`Z⁻` one `a` block of width `blk` produces: the pairs
/// `(a, b ≥ a)` of the first (widest) block.
fn z_block_rows(nv: usize, blk: usize) -> usize {
    (0..blk.min(nv)).map(|a| nv - a).sum()
}

/// `(τ⁺, τ⁻)` from `tau` `(no, no, nv, nv)`; see the module notes above.
fn pack_tau(tau: &ArrayD<f64>, no: usize, nv: usize) -> (Array2<f64>, Array2<f64>) {
    let tau = tau.as_standard_layout();
    let t = tau.as_slice().expect("standard layout");
    let (mut tp, mut tm) = packed_tau_zeros(no, nv);
    pack_tau_rows(&mut tp, &mut tm, no, nv, 0, t);
    (tp, tm)
}

fn packed_tau_zeros(no: usize, nv: usize) -> (Array2<f64>, Array2<f64>) {
    (
        Array2::<f64>::zeros((npair(no), npair(nv))),
        Array2::<f64>::zeros((npair_strict(no), npair_strict(nv))),
    )
}

/// `(τ⁺, τ⁻)` from `τ` held as a `(no², nv²)` store of `(i,j)` slabs, read
/// panel by panel (the same per-row packing as `pack_tau`, so the same
/// bits on either tier and at any panel width).
pub fn pack_tau_store(
    tau: &PanelStore,
    no: usize,
    nv: usize,
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    if tau.rows() != no * no || tau.cols() != nv * nv {
        return Err(FerricError::General(format!(
            "packed tau: a {}×{} store is not (no², nv²) = ({}, {})",
            tau.rows(),
            tau.cols(),
            no * no,
            nv * nv
        )));
    }
    let (mut tp, mut tm) = packed_tau_zeros(no, nv);
    tau.for_each_panel(|r0, p| {
        let s = p
            .as_slice()
            .ok_or_else(|| FerricError::General("packed tau: panel not contiguous".into()))?;
        pack_tau_rows(&mut tp, &mut tm, no, nv, r0, s);
        Ok(())
    })?;
    Ok((tp, tm))
}

/// Pack the `τ±` rows of the `(i,j)` slabs `slabs` (consecutive, from slab
/// `r0` of `[i][j][c][d]`) into `tp`/`tm`.
fn pack_tau_rows(
    tp: &mut Array2<f64>,
    tm: &mut Array2<f64>,
    no: usize,
    nv: usize,
    r0: usize,
    t: &[f64],
) {
    let nvv = nv * nv;
    if nvv == 0 {
        return;
    }
    let held = r0..r0 + t.len() / nvv;
    let slab = |i: usize, j: usize| {
        let o = (i * no + j - r0) * nvv;
        &t[o..o + nvv]
    };
    let (pv, pvm) = (npair(nv), npair_strict(nv));
    let pairs_le: Vec<(usize, usize)> =
        (0..no).flat_map(|i| (i..no).map(move |j| (i, j))).collect();
    let pairs_lt: Vec<(usize, usize)> = (0..no)
        .flat_map(|i| (i + 1..no).map(move |j| (i, j)))
        .collect();
    if pv > 0 {
        tp.as_slice_mut()
            .expect("fresh")
            .par_chunks_mut(pv)
            .zip(pairs_le.par_iter())
            .filter(|&(_, &(i, j))| held.contains(&(i * no + j)))
            .for_each(|(row, &(i, j))| {
                let m = slab(i, j);
                let mut r = 0;
                for c in 0..nv {
                    row[r] = m[c * nv + c];
                    r += 1;
                    for d in c + 1..nv {
                        row[r] = 0.5 * (m[c * nv + d] + m[d * nv + c]);
                        r += 1;
                    }
                }
            });
    }
    if pvm > 0 {
        tm.as_slice_mut()
            .expect("fresh")
            .par_chunks_mut(pvm)
            .zip(pairs_lt.par_iter())
            .filter(|&(_, &(i, j))| held.contains(&(i * no + j)))
            .for_each(|(row, &(i, j))| {
                let m = slab(i, j);
                let mut r = 0;
                for c in 0..nv {
                    for d in c + 1..nv {
                        row[r] = 0.5 * (m[c * nv + d] - m[d * nv + c]);
                        r += 1;
                    }
                }
            });
    }
}

/// Fill the packed `C⁺ | C⁻` rows of the pairs `(a, b)`, `b = a..nv`, into
/// `out` (`(nv−a)·nv²` elements, row `b−a` holding pair `(a,b)`).
///
/// `W_abcd = Σ_P L[P,(a,c)] R[P,(b,d)] + Σ_P R[P,(a,c)] X[P,(b,d)]` with
/// `R = B_vv`, `L = B_vv + Bx` and `X = Bx` (the t1-dressed RI ladder), or
/// `L = R` and no `X` (the bare `(ac|bd)` of the dense route). One GEMM
/// writes `W_abcd` at `[(b,d), c]` straight into `out`; each `nv²` block of
/// it is then packed in place through `tmp` (`nv²` elements).
///
/// Serial (single-thread GEMMs when called from a rayon job), so its bits do
/// not depend on the thread count.
fn fill_packed_w_rows(
    a: usize,
    nv: usize,
    r_flat: &ArrayView2<f64>,
    l_flat: &ArrayView2<f64>,
    x_flat: Option<&ArrayView2<f64>>,
    out: &mut [f64],
    tmp: &mut [f64],
) -> Result<(), FerricError> {
    w_rows_gemm((a, a, nv), (nv, nv), r_flat, l_flat, x_flat, out, 0.0)?;
    pack_w_rows(nv, out, tmp, true);
    Ok(())
}

/// The GEMM half of [`fill_packed_w_rows`]: `out[(b,d), c] = beta·out +
/// Σ_P R[P,(b,d)] L[P,(a,c)] (+ Σ_P X[P,(b,d)] R[P,(a,c)])` for `b = b0..b1`
/// over the rows `P` of the views given, `(nd, nc)` the widths of `d` and
/// `c` (`X` needs them equal). `beta = 1` accumulates one more aux panel.
/// The BLAS may round an element differently in a GEMM of another extent, so
/// callers cut `b` at places fixed by the shape (`block_jobs`).
fn w_rows_gemm(
    (a, b0, b1): RowJob,
    (nd, nc): (usize, usize),
    r_flat: &ArrayView2<f64>,
    l_flat: &ArrayView2<f64>,
    x_flat: Option<&ArrayView2<f64>>,
    out: &mut [f64],
    beta: f64,
) -> Result<(), FerricError> {
    let m = (b1 - b0) * nd;
    let gemm_err = |e| FerricError::General(format!("packed ladder W rows: {e}"));
    let mut o = ArrayViewMut2::from_shape((m, nc), &mut *out)
        .map_err(|e| FerricError::General(format!("packed ladder W rows: {e}")))?;
    let ac = a * nc..(a + 1) * nc;
    // The einsum sums over P in blocks of GEMM_K_BLOCK = 128 rows. On the
    // alpha B_vv of the benzene cation (cc-pVDZ, 420 aux rows, 93 virtuals),
    // against doubly compensated sums, five row ranges: rms error 0.6e-18 to
    // 1.1e-18 in blocks of 128, 1.2e-18 to 1.6e-18 as one GEMM (geometric mean
    // 1.6 times larger), 1.0e-18 to 1.8e-18 in blocks of 256. The blocks cost
    // about 12% more CPU time in a UCCSD that rebuilds its rows every
    // iteration.
    // out[(b,d), c] = Σ_P R[P,(b,d)] L[P,(a,c)]
    einsum_dyn_into(
        "pm,pn->mn",
        r_flat.slice(s![.., b0 * nd..b1 * nd]).into_dyn(),
        l_flat.slice(s![.., ac.clone()]).into_dyn(),
        o.view_mut().into_dyn(),
        1.0,
        beta,
    )
    .map_err(gemm_err)?;
    if let Some(x) = x_flat {
        // += Σ_P X[P,(b,d)] R[P,(a,c)]
        einsum_dyn_into(
            "pm,pn->mn",
            x.slice(s![.., b0 * nd..b1 * nd]).into_dyn(),
            r_flat.slice(s![.., ac]).into_dyn(),
            o.view_mut().into_dyn(),
            1.0,
            1.0,
        )
        .map_err(gemm_err)?;
    }
    Ok(())
}

/// The packing half of [`fill_packed_w_rows`]: each `nv²` block `W_ab··` of
/// `out` (`[d][c]`; the first block is `b = a` when `diag_first`) becomes its
/// `C⁺ | C⁻` row in place, through `tmp` (`nv²` elements).
fn pack_w_rows(nv: usize, out: &mut [f64], tmp: &mut [f64], diag_first: bool) {
    let nvv = nv * nv;
    let pv = npair(nv);
    for (bl, block) in out.chunks_exact_mut(nvv).enumerate() {
        // tmp[d*nv + c] = W_abcd, so W_abdc = tmp[c*nv + d].
        tmp.copy_from_slice(block);
        let (plus, minus) = block.split_at_mut(pv);
        let mut r = 0;
        for c in 0..nv {
            plus[r] = tmp[c * nv + c];
            r += 1;
            for d in c + 1..nv {
                plus[r] = tmp[d * nv + c] + tmp[c * nv + d];
                r += 1;
            }
        }
        if bl == 0 && diag_first {
            // a = b: W_aacd = W_aadc, so the antisymmetric row is zero.
            minus.fill(0.0);
        } else {
            antisymmetric_row(nv, tmp, minus);
        }
    }
}

/// `row[(c<d)] = w[d·nv + c] − w[c·nv + d]`: the `C⁻` row of one pair `(a, b)`
/// from its `[d][c]` block `W_ab··`.
pub(crate) fn antisymmetric_row(nv: usize, w: &[f64], row: &mut [f64]) {
    let mut r = 0;
    for c in 0..nv {
        for d in c + 1..nv {
            row[r] = w[d * nv + c] - w[c * nv + d];
            r += 1;
        }
    }
}

/// The `C⁻` rows of the pairs `(a, b)` whose `[d][c]` blocks fill `out`
/// (`nv²` each), written in place over the first `npair_strict(nv)` elements
/// of each block, through `tmp` (`nv²`).
pub(crate) fn pack_antisymmetric_rows(nv: usize, out: &mut [f64], tmp: &mut [f64]) {
    for block in out.chunks_exact_mut((nv * nv).max(1)) {
        tmp.copy_from_slice(block);
        antisymmetric_row(nv, tmp, &mut block[..npair_strict(nv)]);
    }
}

/// `Z⁺ = C⁺ τ⁺ᵀ` and `Z⁻ = C⁻ τ⁻ᵀ` for the packed rows `c` (`rows × nv²`),
/// written into `zp` (`rows × npair(no)`) and `zm` (`rows × npair_strict(no)`).
fn packed_ladder_gemms(
    c: &ArrayView2<f64>,
    tp: &Array2<f64>,
    tm: &Array2<f64>,
    zp: ArrayViewMut2<f64>,
    zm: ArrayViewMut2<f64>,
) -> Result<(), FerricError> {
    let pv = tp.ncols();
    let err = |e| FerricError::General(format!("packed ladder GEMM: {e}"));
    einsum_dyn_into(
        "pr,qr->pq",
        c.slice(s![.., ..pv]).into_dyn(),
        tp.view().into_dyn(),
        zp.into_dyn(),
        1.0,
        0.0,
    )
    .map_err(err)?;
    einsum_dyn_into(
        "pr,qr->pq",
        c.slice(s![.., pv..]).into_dyn(),
        tm.view().into_dyn(),
        zm.into_dyn(),
        1.0,
        0.0,
    )
    .map_err(err)
}

/// [`packed_ladder_gemms`] in parallel over the [`pair_grid`] blocks of the rows
/// of `c`, whose first row is a block's first.
fn packed_ladder_tiles(
    c: &ArrayView2<f64>,
    (tp, tm): (&Array2<f64>, &Array2<f64>),
    mut zp: ArrayViewMut2<f64>,
    mut zm: ArrayViewMut2<f64>,
) -> Result<(), FerricError> {
    // Every packed virtual pair is a column of `tp`.
    let block = pair_grid(tp.ncols()).block();
    let tiles: Vec<_> = c
        .axis_chunks_iter(Axis(0), block)
        .zip(zp.axis_chunks_iter_mut(Axis(0), block))
        .zip(zm.axis_chunks_iter_mut(Axis(0), block))
        .collect();
    Exec::until_migrated().try_tiles_into(tiles, |((c, zp), zm)| {
        packed_ladder_gemms(&c, tp, tm, zp, zm)
    })
}

/// The occupied pair `(i,j)` of an output slab: its packed `Z⁺` column
/// `q`, its `Z⁻` column `qm` (none for `i = j`) and the sign of the swap.
struct IjPair {
    q: usize,
    qm: Option<usize>,
    s_ij: f64,
}

impl IjPair {
    fn new(i: usize, j: usize, no: usize) -> Self {
        IjPair {
            q: tri(i.min(j), i.max(j), no),
            qm: (i != j).then(|| tri_strict(i.min(j), i.max(j), no)),
            s_ij: if i <= j { 1.0 } else { -1.0 },
        }
    }
}

/// `Z_ijab = Z⁺[p, q] + s_ij s_ab Z⁻[p, qm]` with `p` the packed row of
/// `(min(a,b), max(a,b))` in `zp` (`· × po`) and `zm` (`· × pom`).
#[inline]
fn z_value(
    zp: &[f64],
    zm: &[f64],
    (po, pom): (usize, usize),
    p: usize,
    ij: &IjPair,
    a: usize,
    b: usize,
) -> f64 {
    let mut v = zp[p * po + ij.q];
    if let (Some(qm), true) = (ij.qm, a != b) {
        let s = if a < b { ij.s_ij } else { -ij.s_ij };
        v += s * zm[p * pom + qm];
    }
    v
}

/// Unpack `Z⁺`/`Z⁻` and ADD the `[i,j,a,b]` ladder into `out` (standard
/// layout), minus the optional dense-route singles term `x1[a,i,j,b] +
/// x1[b,j,i,a]` (see [`packed_dense_ladder`]), in one
/// parallel element-wise pass. Into zeros this is the ladder itself, bit for
/// bit.
fn unpack_ladder_into(
    zp: &Array2<f64>,
    zm: &Array2<f64>,
    x1: Option<&ArrayD<f64>>,
    out: &mut ArrayD<f64>,
) {
    let (no, nv) = (out.shape()[0], out.shape()[2]);
    let nvv = nv * nv;
    if nvv == 0 {
        return;
    }
    let zp = zp.as_slice().expect("fresh Z+");
    let zm = zm.as_slice().expect("fresh Z-");
    let (po, pom) = (npair(no), npair_strict(no));
    let x1 = x1.map(|x| x.as_slice().expect("x1 is standard layout"));
    // x1[a,i,j,b] at ((a*no + i)*no + j)*nv + b.
    let xi = |a: usize, i: usize, j: usize, b: usize| ((a * no + i) * no + j) * nv + b;
    out.as_slice_mut()
        .expect("the ladder output is standard layout")
        .par_chunks_mut(nvv)
        .enumerate()
        .for_each(|(ij, slab)| {
            let (i, j) = (ij / no, ij % no);
            let ijp = IjPair::new(i, j, no);
            for a in 0..nv {
                for b in 0..nv {
                    let p = tri(a.min(b), a.max(b), nv);
                    let mut v = z_value(zp, zm, (po, pom), p, &ijp, a, b);
                    if let Some(x) = x1 {
                        v = (v - x[xi(a, i, j, b)]) - x[xi(b, j, i, a)];
                    }
                    slab[a * nv + b] += v;
                }
            }
        });
}

/// `(no, no, nv, nv)` zeros, the ladder output when nothing is accumulated.
fn zero_ladder(no: usize, nv: usize) -> ArrayD<f64> {
    ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]))
}

/// The dense route's resident ladder operand: the packed `C⁺ | C⁻` rows of
/// the bare `W_abcd = (ac|bd)`, built from `b_vv` `(naux, nv, nv)` one `a` at
/// a time (no `nv⁴` buffer is ever formed). Shape `(npair(nv), nv²)`.
pub fn packed_vacbd(b_vv: &ArrayD<f64>) -> Result<Array2<f64>, FerricError> {
    let (naux, nv) = (b_vv.shape()[0], b_vv.shape()[1]);
    let b_std = b_vv.as_standard_layout();
    let b_flat = b_std
        .view()
        .into_shape_with_order((naux, nv * nv))
        .map_err(|e| FerricError::General(format!("packed (ac|bd): b_vv reshape: {e}")))?;
    let mut c = Array2::<f64>::zeros((npair(nv), nv * nv));
    let slots = split_a_rows(c.as_slice_mut().expect("fresh"), 0, nv, nv, nv * nv);
    Exec::until_migrated().try_tiles_into(slots, |(a, slot)| {
        let mut tmp = vec![0.0; nv * nv];
        fill_packed_w_rows(a, nv, &b_flat, &b_flat, None, slot, &mut tmp)
    })?;
    Ok(c)
}

/// Split `buf` into the consecutive per-`a` row groups `a = a0..a1` of a
/// packed-pair matrix whose rows are `width` long (group `a` has `nv − a`
/// rows: the pairs `(a, b ≥ a)`).
fn split_a_rows(
    mut buf: &mut [f64],
    a0: usize,
    a1: usize,
    nv: usize,
    width: usize,
) -> Vec<(usize, &mut [f64])> {
    let mut out = Vec::with_capacity(a1 - a0);
    for a in a0..a1 {
        let (head, tail) = std::mem::take(&mut buf).split_at_mut((nv - a) * width);
        out.push((a, head));
        buf = tail;
    }
    out
}

/// The dense route's packed ladder over the resident [`packed_vacbd`] block:
/// `Z_ijab = Σ_cd (ac|bd) τ_ijcd − x1[a,i,j,b] − x1[b,j,i,a]`, the `x1` term
/// being the singles dressing of `W`, already contracted with `τ`. With
/// `x1 = None` it is the bare ladder `Σ_cd (ac|bd) τ_ijcd`.
pub fn packed_dense_ladder(
    c: &Array2<f64>,
    tau: &ArrayD<f64>,
    x1: Option<&ArrayD<f64>>,
) -> Result<ArrayD<f64>, FerricError> {
    let mut out = zero_ladder(tau.shape()[0], tau.shape()[2]);
    packed_dense_ladder_into(c, tau, x1, &mut out)?;
    Ok(out)
}

/// [`packed_dense_ladder`] ADDED into `out` (`(no, no, nv, nv)`, standard
/// layout), so a residual takes it without a second `no²·nv²` tensor.
pub fn packed_dense_ladder_into(
    c: &Array2<f64>,
    tau: &ArrayD<f64>,
    x1: Option<&ArrayD<f64>>,
    out: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    if out.shape() != tau.shape() || !out.is_standard_layout() {
        return Err(FerricError::General(format!(
            "dense ladder: out {:?} is not a standard-layout {:?}",
            out.shape(),
            tau.shape()
        )));
    }
    let (no, nv) = (tau.shape()[0], tau.shape()[2]);
    let (tp, tm) = pack_tau(tau, no, nv);
    let mut zp = Array2::<f64>::zeros((npair(nv), npair(no)));
    let mut zm = Array2::<f64>::zeros((npair(nv), npair_strict(no)));
    packed_ladder_gemms(&c.view(), &tp, &tm, zp.view_mut(), zm.view_mut())?;
    drop((tp, tm));
    unpack_ladder_into(&zp, &zm, x1, out);
    Ok(())
}

/// The bare RI particle-particle ladder `Z_ijab = Σ_cd (ac|bd) τ_ijcd`,
/// integral-direct: [`ri_ladder_panels`] at `L = R = B_vv` and no `X`, so one
/// GEMM per panel row group and no `2·naux·nv²` dressing scratch.
///
/// `tau` must have the pair symmetry `τ_ijcd = τ_jidc` (only `i ≤ j` is
/// read); `blk` is the `a`-block width.
pub fn ri_ladder_contract_bare(
    b_vv: &ArrayD<f64>,
    tau: &ArrayD<f64>,
    blk: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let (no, nv) = (tau.shape()[0], b_vv.shape()[1]);
    let mut out = zero_ladder(no, nv);
    ri_ladder_bare_into(b_vv, tau, blk, &mut out)?;
    Ok(out)
}

/// [`ri_ladder_contract_bare`] ADDED into `out` (`(no, no, nv, nv)`, standard
/// layout) instead of returned, so a caller that accumulates the ladder into
/// a residual holds no second `no²·nv²` tensor.
pub fn ri_ladder_bare_into(
    b_vv: &ArrayD<f64>,
    tau: &ArrayD<f64>,
    blk: usize,
    out: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let (naux, nv) = (b_vv.shape()[0], b_vv.shape()[1]);
    let no = tau.shape()[0];
    if b_vv.shape() != [naux, nv, nv]
        || tau.shape() != [no, no, nv, nv]
        || out.shape() != tau.shape()
    {
        return Err(FerricError::General(format!(
            "RI ladder: b_vv {:?} / tau {:?} / out {:?} are not (naux, nv, nv) / \
             (no, no, nv, nv) / (no, no, nv, nv)",
            b_vv.shape(),
            tau.shape(),
            out.shape()
        )));
    }
    if blk == 0 {
        return Err(FerricError::General("RI ladder: block width 0".into()));
    }
    let b_vv_std = b_vv.as_standard_layout();
    let b_vv_flat = flat_vv(b_vv_std.view(), naux, nv)?;
    ri_ladder_panels_into(&b_vv_flat, &b_vv_flat, None, tau, blk, out)
}

/// `(naux, nv, nv)` as the `(naux, nv²)` matrix the panel GEMMs read.
pub fn flat_vv(
    x: ndarray::ArrayViewD<'_, f64>,
    naux: usize,
    nv: usize,
) -> Result<ArrayView2<'_, f64>, FerricError> {
    x.into_shape_with_order((naux, nv * nv))
        .map_err(|e| FerricError::General(format!("RI ladder: (naux, nv, nv) reshape: {e}")))
}

/// The panel loop both RI ladders share: `W_abcd = Σ_P L[P,(a,c)] R[P,(b,d)]
/// (+ Σ_P R[P,(a,c)] X[P,(b,d)])` formed in pair-packed `a` panels of width
/// `blk` and contracted with the packed `τ±` (see `fill_packed_w_rows`).
pub fn ri_ladder_panels(
    r_flat: &ArrayView2<f64>,
    l_flat: &ArrayView2<f64>,
    x_flat: Option<&ArrayView2<f64>>,
    tau: &ArrayD<f64>,
    blk: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let mut out = zero_ladder(tau.shape()[0], tau.shape()[2]);
    ri_ladder_panels_into(r_flat, l_flat, x_flat, tau, blk, &mut out)?;
    Ok(out)
}

/// [`ri_ladder_panels`] ADDED into `out` (`(no, no, nv, nv)`, standard layout).
pub fn ri_ladder_panels_into(
    r_flat: &ArrayView2<f64>,
    l_flat: &ArrayView2<f64>,
    x_flat: Option<&ArrayView2<f64>>,
    tau: &ArrayD<f64>,
    blk: usize,
    out: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let (no, nv) = (tau.shape()[0], tau.shape()[2]);
    // The packed τ⁺/τ⁻ and the packed outputs Z⁺/Z⁻ (rows: all pairs a ≤ b).
    let (tp, tm) = pack_tau(tau, no, nv);
    let (po, pom) = (npair(no), npair_strict(no));
    let mut zp = Array2::<f64>::zeros((npair(nv), po));
    let mut zm = Array2::<f64>::zeros((npair(nv), pom));
    let nvv = nv * nv;
    // One `a` block at a time, every `a` of the block a rayon job. Job `a`
    // packs the `C⁺|C⁻` rows of its pairs (a, b ≥ a) (`W_abcd = W_badc`, so
    // the b < a rows are never needed) into its own slot of the panel, then
    // writes the matching rows of Z⁺ and Z⁻. Slots and Z rows are disjoint,
    // so there is no reduction, and each job is the same sequence of serial
    // GEMMs at any thread count.
    //
    // The panel holds at most `blk·nv³` elements (slot `a` is `(nv−a)·nv²`),
    // allocated once and reused by every block.
    let panel_len = ri_panel_elems(nv, blk);
    let mut g_panel = vec![0.0f64; panel_len];
    let mut zp_rows = split_a_rows(zp.as_slice_mut().expect("fresh"), 0, nv, nv, po).into_iter();
    let mut zm_rows = split_a_rows(zm.as_slice_mut().expect("fresh"), 0, nv, nv, pom).into_iter();
    let mut a0 = 0usize;
    while a0 < nv {
        // RAGGED FINAL BLOCK: the last block is `nv - a0` wide whenever `blk`
        // does not divide `nv`; everything is driven by `alen`.
        let alen = blk.min(nv - a0);
        let slots = split_a_rows(&mut g_panel, a0, a0 + alen, nv, nvv);
        let jobs: Vec<_> = slots
            .into_iter()
            .zip(zp_rows.by_ref().take(alen))
            .zip(zm_rows.by_ref().take(alen))
            .map(|(((a, slot), (_, zpr)), (_, zmr))| (a, slot, zpr, zmr))
            .collect();
        Exec::until_migrated().try_tiles_into(jobs, |(a, slot, zpr, zmr)| {
            let rows = nv - a;
            let mut tmp = vec![0.0; nvv];
            fill_packed_w_rows(a, nv, r_flat, l_flat, x_flat, slot, &mut tmp)?;
            let c = ArrayView2::from_shape((rows, nvv), &*slot)
                .map_err(|e| FerricError::General(format!("RI ladder: {e}")))?;
            let zp_a = ArrayViewMut2::from_shape((rows, po), zpr)
                .map_err(|e| FerricError::General(format!("RI ladder: {e}")))?;
            let zm_a = ArrayViewMut2::from_shape((rows, pom), zmr)
                .map_err(|e| FerricError::General(format!("RI ladder: {e}")))?;
            packed_ladder_gemms(&c, &tp, &tm, zp_a, zm_a)
        })?;
        a0 += alen;
    }
    drop((zp_rows, zm_rows, g_panel, tp, tm));
    unpack_ladder_into(&zp, &zm, None, out);
    Ok(())
}

/// The pair `(a, b)`, `a ≤ b < n`, at packed index `p` (the inverse of `tri`).
fn pair_at(mut p: usize, n: usize) -> (usize, usize) {
    let mut a = 0;
    while a < n && p >= n - a {
        p -= n - a;
        a += 1;
    }
    (a, a + p)
}

/// The `Z⁺ | Z⁻` rows of the packed pairs `p0..p0 + n` (`(a, b ≥ a)`, `zp`
/// `n × npair(no)`, `zm` `n × npair_strict(no)`) ADDED into `out`, the
/// `[a][b]` slabs of the pairs `(i, j)` from slab `ij0` on, at both `(a, b)`
/// and `(b, a)`: the elements [`unpack_ladder_into`] gives those pairs, bit
/// for bit, and no element twice across row ranges.
fn unpack_rows_into(
    (p0, n): (usize, usize),
    (no, nv): (usize, usize),
    (zp, zm): (&[f64], &[f64]),
    ij0: usize,
    out: &mut [f64],
) {
    let nvv = nv * nv;
    if nvv == 0 || n == 0 {
        return;
    }
    let dims = (npair(no), npair_strict(no));
    let first = pair_at(p0, nv);
    out.par_chunks_mut(nvv).enumerate().for_each(|(s, slab)| {
        let ij = ij0 + s;
        let ijp = IjPair::new(ij / no, ij % no, no);
        let (mut a, mut b) = first;
        for p in 0..n {
            slab[a * nv + b] += z_value(zp, zm, dims, p, &ijp, a, b);
            if b > a {
                slab[b * nv + a] += z_value(zp, zm, dims, p, &ijp, b, a);
            }
            b += 1;
            if b == nv {
                a += 1;
                b = a;
            }
        }
    });
}

/// A row range `(a, b0, b1)`: the pairs `(a, b0..b1)`.
pub(crate) type RowJob = (usize, usize, usize);

/// The rows of a pair-indexed `W` block: which pairs `(a, b)` there are and
/// their packed order (`a` the outer index).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PairRows {
    /// `a ≤ b < n`.
    Upper(usize),
    /// `a < b < n`.
    Strict(usize),
    /// Every `(a, b)` of `outer × inner`.
    Rect { outer: usize, inner: usize },
}

impl PairRows {
    /// Pairs in all.
    pub(crate) fn total(self) -> usize {
        match self {
            PairRows::Upper(n) => npair(n),
            PairRows::Strict(n) => npair_strict(n),
            PairRows::Rect { outer, inner } => outer.saturating_mul(inner),
        }
    }

    /// The pair at packed index `p` (`p < total`).
    fn at(self, p: usize) -> (usize, usize) {
        match self {
            PairRows::Upper(n) => pair_at(p, n),
            // (a, b) strict in n is (a, b − 1) with a ≤ b − 1 in n − 1.
            PairRows::Strict(n) => {
                let (a, b) = pair_at(p, n.saturating_sub(1));
                (a, b + 1)
            }
            PairRows::Rect { inner, .. } => (p / inner, p % inner),
        }
    }

    /// The range of `b` that pairs with `a`.
    fn inner_of(self, a: usize) -> (usize, usize) {
        match self {
            PairRows::Upper(n) => (a, n),
            PairRows::Strict(n) => (a + 1, n),
            PairRows::Rect { inner, .. } => (0, inner),
        }
    }
}

/// Where the rows of `W[(a,b),(c,d)] = (ac|bd)` come from: the RI factors
/// `B_vv` (`naux × nv²`, rows `P`) read as [`Panels`], or the integrals.
pub enum VvSource<'x, 'p> {
    /// One factor for both electrons.
    Same(&'x mut Panels<'p>),
    /// One factor per electron: `outer[P, (a c)]` and `inner[P, (b d)]`, with
    /// the same rows per panel.
    Mixed {
        /// The factor of the outer index.
        outer: &'x mut Panels<'p>,
        /// The factor of the inner index.
        inner: &'x mut Panels<'p>,
    },
    /// The integrals themselves, a panel of `a` at a time.
    Blocks(&'x mut VvBlocks<'p>),
}

/// `(ac|bd)` for the `a` of a range `[a0, a1)`, as rows `[a, (b d), c]`.
pub type VvBlock = ((usize, usize), Vec<f64>);

/// The integrals `(ac|bd)` formed in panels of the outer index `a`, one panel
/// held at a time. A ladder reads its pairs in order of `a`, so each panel is
/// formed once per ladder whatever its block of pairs.
pub struct VvBlocks<'p> {
    outer: usize,
    panel: usize,
    produce: Box<dyn FnMut(usize, usize) -> Result<Vec<VvBlock>, FerricError> + 'p>,
    held: Vec<VvBlock>,
}

impl<'p> VvBlocks<'p> {
    /// `outer` indices `a` in panels of `panel`; `produce(a0, a1)` gives the
    /// blocks that cover a panel. Its bits must not depend on the panel (or
    /// `panel` must be whole blocks of it).
    pub fn new(
        outer: usize,
        panel: usize,
        produce: impl FnMut(usize, usize) -> Result<Vec<VvBlock>, FerricError> + 'p,
    ) -> Self {
        VvBlocks {
            outer,
            panel: panel.clamp(1, outer.max(1)),
            produce: Box::new(produce),
            held: Vec::new(),
        }
    }

    /// Hold the panel of `a`, and return its end.
    fn hold(&mut self, a: usize) -> Result<usize, FerricError> {
        let a0 = a / self.panel * self.panel;
        let a1 = (a0 + self.panel).min(self.outer);
        if self.block_of(a).is_none() {
            // The old panel goes before the new one is formed.
            self.held = Vec::new();
            self.held = (self.produce)(a0, a1)?;
        }
        Ok(a1)
    }

    fn block_of(&self, a: usize) -> Option<&VvBlock> {
        self.held
            .iter()
            .find(|((lo, hi), _)| (*lo..*hi).contains(&a))
    }

    /// As [`VvSource::fill`].
    fn fill(
        &mut self,
        jobs: &[RowJob],
        (nd, nc): (usize, usize),
        slots: &mut [&mut [f64]],
    ) -> Result<(), FerricError> {
        let mut at = 0;
        while at < jobs.len() {
            let a1 = self.hold(jobs[at].0)?;
            let n = jobs[at..].iter().take_while(|job| job.0 < a1).count();
            // `b` and `d` run over the same orbitals.
            let row = nd * nc;
            let sources: Option<Vec<&[f64]>> = jobs[at..at + n]
                .iter()
                .map(|&(a, b0, b1)| {
                    let ((lo, _), v) = self.block_of(a)?;
                    let first = (a - lo) * nd;
                    v.get((first + b0) * row..(first + b1) * row)
                })
                .collect();
            let sources = sources.ok_or_else(|| {
                FerricError::General(format!("ladder integrals: no block holds a panel to {a1}"))
            })?;
            slots[at..at + n]
                .par_iter_mut()
                .zip(sources)
                .for_each(|(slot, src)| slot.copy_from_slice(src));
            at += n;
        }
        Ok(())
    }
}

impl VvSource<'_, '_> {
    /// Whether the source is of `nd` inner and `nc` outer virtual orbitals.
    fn is_over(&self, (nd, nc): (usize, usize)) -> bool {
        match self {
            VvSource::Same(b) => (b.cols(), b.cols()) == (nd * nd, nc * nc),
            VvSource::Mixed { outer, inner } => (inner.cols(), outer.cols()) == (nd * nd, nc * nc),
            VvSource::Blocks(v) => v.outer == nc,
        }
    }

    /// `f(R, L)` per aux panel, `R` the inner factor and `L` the outer one.
    fn for_each_factor_panel(
        &mut self,
        mut f: impl FnMut(&ArrayView2<'_, f64>, &ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        match self {
            VvSource::Same(b) => b.for_each_panel(|_, p| f(&p, &p)),
            VvSource::Mixed { outer, inner } => {
                if (outer.rows(), outer.panel_rows()) != (inner.rows(), inner.panel_rows()) {
                    return Err(FerricError::General(format!(
                        "RI ladder: the two factors are in {}/{} and {}/{} rows per panel",
                        outer.panel_rows(),
                        outer.rows(),
                        inner.panel_rows(),
                        inner.rows()
                    )));
                }
                let step = outer.panel_rows();
                let mut buf = Vec::new();
                inner.for_each_panel(|p0, r| {
                    outer.with_panel(p0 / step, &mut buf, |_, l| f(&r, &l))?
                })
            }
            VvSource::Blocks(_) => Err(FerricError::General(
                "RI ladder: integrals have no factor panels".into(),
            )),
        }
    }

    /// Fill the job slots of a block: `slot[(b,d), c] = (ac|bd)` for the
    /// job's `(a, b0..b1)`, `(nd, nc)` the widths of `d` and `c`.
    fn fill(
        &mut self,
        jobs: &[RowJob],
        (nd, nc): (usize, usize),
        slots: &mut [&mut [f64]],
    ) -> Result<(), FerricError> {
        if let VvSource::Blocks(v) = self {
            return v.fill(jobs, (nd, nc), slots);
        }
        let mut beta = 0.0;
        self.for_each_factor_panel(|r, l| {
            let tiles: Vec<_> = jobs.iter().zip(slots.iter_mut()).collect();
            Exec::until_migrated().try_tiles_into(tiles, |(&job, slot)| {
                w_rows_gemm(job, (nd, nc), r, l, None, slot, beta)
            })?;
            beta = 1.0;
            Ok(())
        })?;
        if beta == 0.0 {
            // No auxiliary function: an empty sum.
            slots.iter_mut().for_each(|slot| slot.fill(0.0));
        }
        Ok(())
    }
}

/// The bare `W[(a,b),(c,d)] = (ac|bd)` of the `n` consecutive pairs from `p0`,
/// written into `buf` (`n·nd·nc`), each pair's `[d, c]` block after the last. A
/// factor source is read once.
///
/// The rows are accumulated over the aux panels (`beta = 0` on the first) in
/// the GEMM jobs of `block_jobs`, whose cuts are fixed by the shape: a pair's
/// bits do not depend on the block it is formed in when `p0` and `n` are
/// multiples of [`W_PAIRS`] (or end at the last pair), nor on the thread count
/// or the tier.
pub(crate) fn w_block(
    src: &mut VvSource<'_, '_>,
    pairs: PairRows,
    (nd, nc): (usize, usize),
    (p0, n): (usize, usize),
    buf: &mut [f64],
) -> Result<(), FerricError> {
    if !src.is_over((nd, nc)) {
        return Err(FerricError::General(format!(
            "RI ladder: the vv factors are not over nv = {nd}, {nc} virtual orbitals"
        )));
    }
    let jobs = block_jobs(p0, n, pairs);
    let mut slots = split_job_rows(buf, &jobs, nd * nc);
    src.fill(&jobs, (nd, nc), &mut slots)
}

/// Every [`w_block`] of [`block_rows`]`(rows)` pairs (the last one shorter):
/// `sink(p0, n, w)` gets each once, in order. A block ends wherever that cuts
/// the pairs of one `a`, so the panel is full in every block.
pub(crate) fn for_w_blocks(
    mut src: VvSource<'_, '_>,
    pairs: PairRows,
    dims: (usize, usize),
    rows: usize,
    mut sink: impl FnMut(usize, usize, &mut [f64]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    if rows == 0 {
        return Err(FerricError::General("RI ladder: block width 0".into()));
    }
    let total = pairs.total();
    let cap = block_rows(total, rows);
    let width = dims.0 * dims.1;
    let mut w = vec![0.0f64; cap.min(total) * width];
    for p0 in (0..total).step_by(cap) {
        let n = cap.min(total - p0);
        let w = &mut w[..n * width];
        w_block(&mut src, pairs, dims, (p0, n), w)?;
        sink(p0, n, w)?;
    }
    Ok(())
}

/// The `C⁺ | C⁻` rows of the pairs `(a, b ≥ a)` from `p0`, packed in place over
/// their `W` blocks ([`w_block`]). Holds [`packed_rows_scratch_elems`].
fn pack_pair_rows(nv: usize, p0: usize, w: &mut [f64]) {
    let nvv = (nv * nv).max(1);
    let min = (w.len() / nvv).div_ceil(PP_PACK_JOBS);
    w.par_chunks_mut(nvv)
        .enumerate()
        .with_min_len(min)
        .for_each_init(
            || vec![0.0; nvv],
            |tmp, (k, row)| {
                let (a, b) = pair_at(p0 + k, nv);
                pack_w_rows(nv, row, tmp, a == b);
            },
        );
}

/// The bare RI particle–particle ladder `Σ_cd (ac|bd) τ_ijcd` as its packed
/// rows: `sink(p0, zp, zm)` gets the `Z⁺` and `Z⁻` rows of the consecutive
/// packed pairs `(a, b ≥ a)` from `p0`, block by block in order, every row
/// once: the `W` blocks of `for_w_blocks`, packed and contracted with the
/// `τ±` of [`pack_tau_store`]. A block is [`block_rows`] pairs, so `rows` never
/// moves a bit; `B_vv` is read once per block.
pub fn ri_ladder_packed_blocks(
    b_vv: &mut Panels<'_>,
    (no, nv): (usize, usize),
    (tp, tm): (&Array2<f64>, &Array2<f64>),
    rows: usize,
    mut sink: impl FnMut(usize, &[f64], &[f64]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let nvv = nv * nv;
    let cap = block_rows(npair(nv), rows).min(npair(nv));
    let (po, pom) = (npair(no), npair_strict(no));
    let (mut zp, mut zm) = (vec![0.0f64; cap * po], vec![0.0f64; cap * pom]);
    let err = |e| FerricError::General(format!("RI ladder: {e}"));
    let src = VvSource::Same(b_vv);
    for_w_blocks(src, PairRows::Upper(nv), (nv, nv), rows, |p0, n, w| {
        pack_pair_rows(nv, p0, w);
        let c = ArrayView2::from_shape((n, nvv), &*w).map_err(err)?;
        let zp_view = ArrayViewMut2::from_shape((n, po), &mut zp[..n * po]).map_err(err)?;
        let zm_view = ArrayViewMut2::from_shape((n, pom), &mut zm[..n * pom]).map_err(err)?;
        packed_ladder_tiles(&c, (tp, tm), zp_view, zm_view)?;
        sink(p0, &zp[..n * po], &zm[..n * pom])
    })
}

/// The overlap of the packed ladder with the amplitudes it was formed from,
/// split into its symmetric and antisymmetric parts:
/// `(Σ_ijab Z⁺ τ⁺, Σ_ijab Z⁻ τ⁻)` over all `i, j, a, b`. `Σ Z_ijab τ_ijab` is
/// their sum and `Σ Z_ijab τ_ijba` their difference, so no `no²·nv²` ladder is
/// formed. Blocks as in [`ri_ladder_packed_blocks`]; each packed pair is
/// summed on its own and the pairs in order, so the thread count never moves
/// a bit.
pub fn ri_ladder_overlap(
    b_vv: &mut Panels<'_>,
    (no, nv): (usize, usize),
    (tp, tm): (&Array2<f64>, &Array2<f64>),
    rows: usize,
) -> Result<(f64, f64), FerricError> {
    let (po, pom) = (npair(no), npair_strict(no));
    let (mut plus, mut minus) = (0.0, 0.0);
    // The weight of the packed pair (i ≤ j): 1 on the diagonal, else 2.
    let weight: Vec<f64> = (0..no)
        .flat_map(|i| (i..no).map(move |j| if i == j { 1.0 } else { 2.0 }))
        .collect();
    let (tp0, tm0) = (tp.view(), tm.view());
    ri_ladder_packed_blocks(b_vv, (no, nv), (tp, tm), rows, |p0, zp, zm| {
        let n = zp.len().checked_div(po).unwrap_or(0);
        let parts: Vec<(f64, f64)> = (0..n)
            .into_par_iter()
            .map(|r| {
                let (a, b) = pair_at(p0 + r, nv);
                let row = zp[r * po..(r + 1) * po].iter().zip(tp0.column(p0 + r));
                let s: f64 = row.zip(&weight).map(|((z, t), w)| w * z * t).sum();
                if a == b {
                    return (s, 0.0);
                }
                let strict = tm0.column(tri_strict(a, b, nv));
                let row = zm[r * pom..(r + 1) * pom].iter().zip(strict);
                (2.0 * s, 4.0 * row.map(|(z, t)| z * t).sum::<f64>())
            })
            .collect();
        for (s, a) in parts {
            plus += s;
            minus += a;
        }
        Ok(())
    })?;
    Ok((plus, minus))
}

/// The bare RI particle–particle ladder `Σ_cd (ac|bd) τ_ijcd` ADDED into
/// `out` (`[i][j][a][b]`, `no²·nv²`), from `B_vv` read as [`Panels`] and the
/// packed `τ±` of [`pack_tau_store`], in blocks of `rows` packed pairs
/// `(a, b ≥ a)` ([`block_rows`]), for a residual that is held whole; [`PackedLadder`] is the
/// same ladder for one that is not.
///
/// The block's own `Z±` rows are unpacked straight into `out`, so `Z±` is
/// never formed whole. With one aux panel (`panel_rows = naux`) every element
/// is the dot product [`ri_ladder_contract_bare`] forms, to roundoff.
pub fn ri_ladder_store_rows_into(
    b_vv: &mut Panels<'_>,
    (no, nv): (usize, usize),
    taus: (&Array2<f64>, &Array2<f64>),
    rows: usize,
    out: &mut [f64],
) -> Result<(), FerricError> {
    if out.len() != no * no * nv * nv {
        return Err(FerricError::General(format!(
            "RI ladder: out {} is not no²·nv² for no={no}, nv={nv}",
            out.len()
        )));
    }
    let (po, pom) = (npair(no), npair_strict(no));
    ri_ladder_packed_blocks(b_vv, (no, nv), taus, rows, |p0, zp, zm| {
        debug_assert_eq!(zp.len() * pom, zm.len() * po);
        let n = zp.len().checked_div(po).unwrap_or(0);
        unpack_rows_into((p0, n), (no, nv), (zp, zm), 0, out);
        Ok(())
    })
}

/// [`ri_ladder_store_rows_into`] with the block given as an `a` width: as many
/// packed pairs as the first (widest) `blk` values of `a` have
/// ([`ri_panel_elems`] elements of `W`).
pub fn ri_ladder_bare_store_into(
    b_vv: &mut Panels<'_>,
    dims: (usize, usize),
    taus: (&Array2<f64>, &Array2<f64>),
    blk: usize,
    out: &mut [f64],
) -> Result<(), FerricError> {
    if blk == 0 {
        return Err(FerricError::General("RI ladder: block width 0".into()));
    }
    let rows = z_block_rows(dims.1, blk).max(1);
    ri_ladder_store_rows_into(b_vv, dims, taus, rows, out)
}

/// The bare RI particle–particle ladder kept packed: `Z⁺` and `Z⁻` as row
/// stores over the pairs `(a, b ≥ a)` (`npair(nv)` rows of `no²` in all),
/// half the size of the `no²·nv²` it unpacks to. It is written once, block by
/// block, and [`add_into`](Self::add_into) unpacks any run of `(i, j)` slabs
/// from it, so a residual formed a panel of slabs at a time costs no second
/// ladder.
pub struct PackedLadder {
    no: usize,
    nv: usize,
    plus: PanelStore,
    minus: PanelStore,
}

impl PackedLadder {
    /// Rows of `Z±` per panel read back: one `a`'s worth of pairs. Shape
    /// only; it groups element-wise additions, so it never moves a bit.
    pub fn panel_rows(nv: usize) -> usize {
        nv.max(1)
    }

    /// The ladder of `taus` over `b_vv` in blocks of `rows` packed pairs (as
    /// [`ri_ladder_store_rows_into`]), stored at `tier` under the label `what`.
    pub fn build(
        b_vv: &mut Panels<'_>,
        (no, nv): (usize, usize),
        taus: (&Array2<f64>, &Array2<f64>),
        rows: usize,
        (tier, what): (Tier, &str),
    ) -> Result<Self, FerricError> {
        let store = |cols: usize| {
            let r = Residency {
                tier,
                panel_rows: Self::panel_rows(nv),
            };
            PanelStore::new(npair(nv), cols, what, &placed(npair(nv), cols, r))
        };
        let (mut plus, mut minus) = (store(npair(no))?, store(npair_strict(no))?);
        ri_ladder_packed_blocks(b_vv, (no, nv), taus, rows, |p0, zp, zm| {
            plus.write_rows(p0, zp)?;
            minus.write_rows(p0, zm)
        })?;
        plus.finish_writes()?;
        minus.finish_writes()?;
        Ok(PackedLadder {
            no,
            nv,
            plus,
            minus,
        })
    }

    /// Add the ladder's `[a][b]` slabs of the pairs `(i, j)` from slab `ij0`
    /// on into `out` (whole slabs): the values
    /// [`ri_ladder_store_rows_into`] adds there, bit for bit.
    pub fn add_into(&self, ij0: usize, out: &mut [f64]) -> Result<(), FerricError> {
        let (no, nv) = (self.no, self.nv);
        let nvv = nv * nv;
        if !out.len().is_multiple_of(nvv.max(1)) || ij0 * nvv + out.len() > no * no * nvv {
            return Err(FerricError::General(format!(
                "packed ladder: {} f64 from slab {ij0} are not slabs of no={no}, nv={nv}",
                out.len()
            )));
        }
        let (total, step) = (self.plus.rows(), self.plus.panel_rows());
        let (mut pbuf, mut mbuf) = (Vec::new(), Vec::new());
        for p0 in (0..total).step_by(step) {
            let n = step.min(total - p0);
            self.plus.with_rows(p0, n, &mut pbuf, |zp| {
                self.minus.with_rows(p0, n, &mut mbuf, |zm| {
                    let zp = zp.to_slice().expect("whole rows are contiguous");
                    let zm = zm.to_slice().expect("whole rows are contiguous");
                    unpack_rows_into((p0, n), (no, nv), (zp, zm), ij0, out);
                })
            })??;
        }
        Ok(())
    }
}

/// The packed `C⁺ | C⁻` rows of the bare `(ac|bd)` for the pairs `(a, b ≥ a)`
/// from packed pair `p0` on, written into `out` (`rows × nv²`, `npair(nv)` rows
/// in all): the operand of [`stored_ladder_into`], from `b_vv` (`naux × nv²`).
///
/// A producer for [`Panels`], so the rows [`packed_vacbd`] holds whole can live
/// on disk or be formed again on every pass. A row's bits do not depend on the
/// panel it is formed in when panels are multiples of [`PAIR_BLOCK`] rows. Holds
/// [`packed_rows_scratch_elems`].
pub fn packed_rows_into(
    b_vv: &mut Panels<'_>,
    nv: usize,
    p0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let (rows, cols) = out.dim();
    if cols != nv * nv || p0 + rows > npair(nv) {
        return Err(FerricError::General(format!(
            "packed ladder: rows {p0}..{} by {cols} for nv = {nv}",
            p0 + rows
        )));
    }
    if rows * cols == 0 {
        return Ok(());
    }
    let out = out
        .as_slice_mut()
        .ok_or_else(|| FerricError::General("packed ladder: rows not contiguous".into()))?;
    let mut src = VvSource::Same(b_vv);
    w_block(&mut src, PairRows::Upper(nv), (nv, nv), (p0, rows), out)?;
    pack_pair_rows(nv, p0, out);
    Ok(())
}

/// f64 [`packed_rows_into`] holds beside its output of `rows` rows, whatever the
/// thread count: one packing row per piece.
pub fn packed_rows_scratch_elems(nv: usize, rows: usize) -> usize {
    rows.min(PP_PACK_JOBS).saturating_mul(nv.saturating_mul(nv))
}

/// The closed-shell ladder `Σ_cd (ac|bd) τ_ijcd` over the kept rows of
/// [`packed_rows_into`], ADDED into `out`: two GEMMs per [`PAIR_BLOCK`] rows of
/// `c`, whose panels hold whole blocks for bits that do not depend on them. `tau`
/// and `out` are `[i][j][a][b]`, and `tau` must have the pair symmetry
/// `τ_ijcd = τ_jidc` (only `i ≤ j` is read). Holds
/// [`stored_ladder_scratch_elems`].
pub fn stored_ladder_into(
    c: &mut Panels<'_>,
    (no, nv): (usize, usize),
    tau: &[f64],
    out: &mut [f64],
) -> Result<(), FerricError> {
    let len = no * no * nv * nv;
    if (c.rows(), c.cols()) != (npair(nv), nv * nv) || tau.len() != len || out.len() != len {
        return Err(FerricError::General(format!(
            "stored ladder: {}×{} rows, {} amplitudes and {} outputs for no={no}, nv={nv}",
            c.rows(),
            c.cols(),
            tau.len(),
            out.len()
        )));
    }
    if len == 0 {
        return Ok(());
    }
    let (mut tp, mut tm) = packed_tau_zeros(no, nv);
    pack_tau_rows(&mut tp, &mut tm, no, nv, 0, tau);
    c.for_each_panel(|p0, panel| {
        let n = panel.nrows();
        let mut zp = Array2::<f64>::zeros((n, npair(no)));
        let mut zm = Array2::<f64>::zeros((n, npair_strict(no)));
        packed_ladder_tiles(&panel, (&tp, &tm), zp.view_mut(), zm.view_mut())?;
        let z = (
            zp.as_slice().expect("fresh Z+"),
            zm.as_slice().expect("fresh Z-"),
        );
        unpack_rows_into((p0, n), (no, nv), z, 0, out);
        Ok(())
    })
}

/// f64 [`stored_ladder_into`] holds for panels of `rows` pairs: the packed
/// `τ±` and one panel's `Z±` rows.
pub fn stored_ladder_scratch_elems((no, nv): (usize, usize), rows: usize) -> usize {
    packed_tau_elems(no, nv).saturating_add(rows.saturating_mul(no.saturating_mul(no)))
}

/// Packed virtual pairs per `Z` GEMM of the store ladders, for many virtuals
/// ([`pair_grid`]). Blocks and stored panels hold whole blocks of the grid.
pub const PAIR_BLOCK: usize = MIN_FREE_EXTENT;

/// Most packed pairs per `W` GEMM job. Each pair is `nv` rows of the product, so
/// a job is large at few pairs, and the narrowest block still has several to run
/// side by side. Divides [`PAIR_BLOCK`].
pub const W_PAIRS: usize = 16;

/// Most pieces the rows of a block are packed in, each with one `nv²` row of
/// scratch.
pub const PP_PACK_JOBS: usize = 16;

/// The blocks over `pairs` packed virtual pairs: the largest power of two that
/// is at most `√pairs`, within [`W_PAIRS`] and [`PAIR_BLOCK`]. `√pairs` is at
/// most the virtual count, so a block holds no more pairs than there are
/// virtuals (from [`W_PAIRS`] virtuals up), and its `W` rows no more than `nv³`.
#[must_use]
pub fn pair_grid(pairs: usize) -> Grid {
    let most = pairs.isqrt().clamp(W_PAIRS, PAIR_BLOCK);
    Grid::new(pairs, 1 << most.ilog2())
}

/// The packed pairs a ladder block holds when `rows` are asked for: whole
/// [`pair_grid`] blocks, at least one and at most `pairs`. Never 0.
#[must_use]
pub fn block_rows(pairs: usize, rows: usize) -> usize {
    pair_grid(pairs).whole(rows)
}

/// The `(a, b0, b1)` row ranges of the pairs `p0..p0 + n`, in order: cut where
/// `a` changes and at every multiple of [`W_PAIRS`] packed pairs.
fn block_jobs(p0: usize, n: usize, pairs: PairRows) -> Vec<RowJob> {
    let mut jobs = Vec::new();
    for (lo, hi) in Grid::new(pairs.total(), W_PAIRS).within(p0, p0 + n) {
        let (mut a, mut b) = pairs.at(lo);
        let mut left = hi - lo;
        while left > 0 {
            let end = pairs.inner_of(a).1;
            let take = left.min(end - b);
            if take > 0 {
                jobs.push((a, b, b + take));
            }
            left -= take;
            a += 1;
            b = pairs.inner_of(a).0;
        }
    }
    jobs
}

/// `buf` split into the jobs' consecutive row groups (`b1 − b0` rows of
/// `width` each).
pub(crate) fn split_job_rows<'b>(
    mut buf: &'b mut [f64],
    jobs: &[RowJob],
    width: usize,
) -> Vec<&'b mut [f64]> {
    jobs.iter()
        .map(|&(_, b0, b1)| {
            let (head, tail) = std::mem::take(&mut buf).split_at_mut((b1 - b0) * width);
            buf = tail;
            head
        })
        .collect()
}

/// Elements of the scratch of one ladder block when `rows` packed pairs are asked
/// for ([`ri_ladder_store_rows_into`], [`PackedLadder::build`]): the `W` panel of
/// the [`block_rows`] it takes, its `Z±` rows and the packing rows.
pub fn ladder_block_elems((no, nv): (usize, usize), rows: usize) -> usize {
    let rows = block_rows(npair(nv), rows).min(npair(nv));
    rows.saturating_mul(nv.saturating_mul(nv).saturating_add(no.saturating_mul(no)))
        .saturating_add(packed_rows_scratch_elems(nv, rows))
}

/// The packing rows [`ri_ladder_bare_store_into`] may hold at once at `a`-block
/// width `blk`.
pub fn ri_store_pack_elems(nv: usize, blk: usize) -> usize {
    packed_rows_scratch_elems(nv, block_rows(npair(nv), z_block_rows(nv, blk.max(1))))
}

/// The `W` panel [`ri_ladder_bare_store_into`] holds at `a`-block width `blk`.
pub fn ri_store_panel_elems(nv: usize, blk: usize) -> usize {
    block_rows(npair(nv), z_block_rows(nv, blk.max(1)))
        .min(npair(nv))
        .saturating_mul(nv.saturating_mul(nv))
}

/// Elements [`ri_ladder_undressed_into`] holds at `a`-block width `blk`: the
/// packed `tau+-` and one block's `W` panel, `Z+-` rows and packing rows.
pub fn ri_ladder_undressed_scratch_elems(no: usize, nv: usize, blk: usize) -> usize {
    let rows = ri_panel_elems(nv, blk) / nv.saturating_mul(nv).max(1);
    packed_tau_elems(no, nv).saturating_add(ladder_block_elems((no, nv), rows))
}

/// The undressed RI ladder `Sum_cd (ac|bd) tau_ijcd` ADDED into `out`
/// (`(no, no, nv, nv)`, C-contiguous), the packed `(ac|bd)` rows rebuilt from
/// `B_vv` (`naux x nv^2`) in `a` blocks of width `blk` and never held whole.
///
/// `tau` must have the pair symmetry `tau_ijcd = tau_jidc` (only `i <= j` is
/// read). Its bits do not depend on the thread count
/// ([`ri_ladder_bare_store_into`]).
pub fn ri_ladder_undressed_into(
    b_vv: &PanelStore,
    tau: &ArrayD<f64>,
    blk: usize,
    out: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let (no, nv) = (tau.shape()[0], tau.shape()[2]);
    let (tp, tm) = pack_tau(tau, no, nv);
    let out = out
        .as_slice_mut()
        .ok_or_else(|| FerricError::General("RI ladder: output not contiguous".into()))?;
    ri_ladder_bare_store_into(&mut Panels::view(b_vv), (no, nv), (&tp, &tm), blk, out)
}

/// `Bx[P,b,d] = − Σ_k B_ov[P,k,d] · t1[k,b]`, shape `(naux, nv, nv)`.
///
/// Split out so a test can pin it against the defining sum independently of the
/// ladder that consumes it.
pub fn build_bx(
    b_ov: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    naux: usize,
    no: usize,
    nv: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let b_ov_std = b_ov.as_standard_layout();
    let b_ov_flat: ArrayView2<f64> = b_ov_std
        .view()
        .into_shape_with_order((naux, no * nv))
        .map_err(|e| FerricError::General(format!("RI ladder: b_ov reshape: {e}")))?;
    // t1n[b,k] = −t1[k,b]
    let mut t1n = Array2::<f64>::zeros((nv, no));
    for k in 0..no {
        for b in 0..nv {
            t1n[[b, k]] = -t1[[k, b]];
        }
    }
    let mut bx = ArrayD::<f64>::zeros(IxDyn(&[naux, nv, nv]));
    if nv == 0 {
        return Ok(bx);
    }
    // One (nv,no)·(no,nv) product per P, each writing its own contiguous
    // `[b, d]` slab: parallel over P with no reduction, so the bits do not
    // depend on the thread count.
    let slabs = bx.as_slice_mut().expect("fresh").chunks_mut(nv * nv);
    Exec::until_migrated().try_tiles_into(
        slabs.enumerate().collect(),
        |(p, slab): (usize, &mut [f64])| -> Result<(), FerricError> {
            let bp = b_ov_flat
                .slice(ndarray::s![p, ..])
                .into_shape_with_order((no, nv))
                .map_err(|e| FerricError::General(format!("RI ladder: b_ov[P] reshape: {e}")))?;
            let prod = t1n.dot(&bp); // (nv, nv) = (nv,no)·(no,nv)
            for ((b, d), v) in prod.indexed_iter() {
                slab[b * nv + d] = *v;
            }
            Ok(())
        },
    )?;
    Ok(bx)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic `(naux, nv, nv)` with `B[P,a,b] = B[P,b,a]` and a
    /// `τ` with `τ_ijcd = τ_jidc`.
    fn case(naux: usize, no: usize, nv: usize) -> (ArrayD<f64>, ArrayD<f64>) {
        let f = |x: f64| (x * 0.731_058_5).sin();
        let b = ArrayD::from_shape_fn(IxDyn(&[naux, nv, nv]), |ix| {
            let (p, a, c) = (ix[0], ix[1].min(ix[2]), ix[1].max(ix[2]));
            f((p * 131 + a * 17 + c * 3 + 1) as f64) / (1.0 + p as f64)
        });
        let t = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |ix| {
            let (i, j, mut c, mut d) = if ix[0] <= ix[1] {
                (ix[0], ix[1], ix[2], ix[3])
            } else {
                (ix[1], ix[0], ix[3], ix[2])
            };
            if i == j {
                // τ_iicd = τ_iidc follows from the pair symmetry.
                (c, d) = (c.min(d), c.max(d));
            }
            0.1 * f((i * 977 + j * 211 + c * 29 + d * 5 + 7) as f64)
        });
        (b, t)
    }

    /// `b` as `B_vv` panels at `r`.
    fn vv_panels(b: &ArrayD<f64>, r: Residency) -> Panels<'static> {
        let (naux, nvv) = (b.shape()[0], b.shape()[1] * b.shape()[1]);
        let flat = b.as_slice().expect("standard").to_vec();
        Panels::build(naux, nvv, "test B_vv", &r, move |p0, mut out| {
            let n = out.nrows();
            let src = &flat[p0 * nvv..(p0 + n) * nvv];
            out.assign(&ArrayView2::from_shape((n, nvv), src).expect("panel"));
            Ok(())
        })
        .expect("B_vv panels")
    }

    fn taus(t: &ArrayD<f64>) -> (Array2<f64>, Array2<f64>) {
        let (no, nv) = (t.shape()[0], t.shape()[2]);
        let tau = t.as_slice().expect("standard").to_vec();
        let store = PanelStore::from_vec(no * no, nv * nv, no * no, "test tau", tau).expect("tau");
        pack_tau_store(&store, no, nv).expect("packed tau")
    }

    fn bits(x: &[f64]) -> Vec<u64> {
        x.iter().map(|x| x.to_bits()).collect()
    }

    /// The ladder at `rows` packed pairs per block.
    fn store_ladder(b: &ArrayD<f64>, t: &ArrayD<f64>, r: Residency, rows: usize) -> Vec<u64> {
        let (nv, no) = (b.shape()[1], t.shape()[0]);
        let (tp, tm) = taus(t);
        let mut out = vec![0.0; no * no * nv * nv];
        let mut vv = vv_panels(b, r);
        ri_ladder_store_rows_into(&mut vv, (no, nv), (&tp, &tm), rows, &mut out).expect("ladder");
        bits(&out)
    }

    /// The packed overlap is `Σ Z τ` and, exchanged, `Σ Z_ijab τ_ijba` of the
    /// unpacked ladder, with the same bits on every tier.
    #[test]
    fn ladder_overlap_matches_the_unpacked_ladder() {
        let (no, nv) = (4, 7);
        let (b, t) = case(11, no, nv);
        let (tp, tm) = taus(&t);
        for rows in [1, 9, 1000] {
            let mut seen = Vec::new();
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                let r = Residency {
                    tier,
                    panel_rows: 4,
                };
                let mut vv = vv_panels(&b, r);
                let (p, m) = ri_ladder_overlap(&mut vv, (no, nv), (&tp, &tm), rows).unwrap();
                let z = store_ladder(&b, &t, r, rows);
                let (mut direct, mut swapped) = (0.0, 0.0);
                for (k, &x) in z.iter().enumerate() {
                    let (ij, a, c) = (k / (nv * nv), k / nv % nv, k % nv);
                    let (x, i, j) = (f64::from_bits(x), ij / no, ij % no);
                    direct += x * t[[i, j, a, c]];
                    swapped += x * t[[i, j, c, a]];
                }
                assert!(direct.abs() > 1e-6 && m.abs() > 1e-6, "vacuous");
                assert!((p + m - direct).abs() < 1e-13, "{} vs {direct}", p + m);
                assert!((p - m - swapped).abs() < 1e-13, "{} vs {swapped}", p - m);
                seen.push((p.to_bits(), m.to_bits()));
            }
            assert!(seen.iter().all(|x| *x == seen[0]), "rows {rows}: {seen:?}");
        }
    }

    /// Every 3rd `(a, b)` of every `(i, j)` of `z` against the compensated
    /// triple sum, within [`contraction_tolerance`] of the nested sum (`P`,
    /// then `(c, d)`; the ± packing adds two roundings).
    fn within_the_compensated_bound(b: &ArrayD<f64>, t: &ArrayD<f64>, z: &[f64], what: &str) {
        use ferric_core::linalg::{compensated_sum_with_abs, contraction_tolerance};
        let (naux, nv, no) = (b.shape()[0], b.shape()[1], t.shape()[0]);
        let mut worst = 0.0f64;
        for (ij, slab) in z.chunks_exact(nv * nv).enumerate() {
            let (i, j) = (ij / no, ij % no);
            for ab in (0..nv * nv).step_by(3) {
                let (a, bb) = (ab / nv, ab % nv);
                let terms = (0..nv * nv).flat_map(|cd| {
                    let (c, d) = (cd / nv, cd % nv);
                    let tau = t[[i, j, c, d]];
                    (0..naux).map(move |p| b[[p, a, c]] * b[[p, bb, d]] * tau)
                });
                let (exact, abs) = compensated_sum_with_abs(terms);
                let err = (slab[ab] - exact).abs();
                let tol = contraction_tolerance(naux + nv * nv + 2, 4, abs);
                assert!(
                    err <= tol,
                    "{what}: Z[{i},{j},{a},{bb}] off by {err:e} > {tol:e}"
                );
                worst = worst.max(err / tol);
            }
        }
        eprintln!("{what}: worst error / bound {worst:.3}");
    }

    fn in_pool<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("pool")
            .install(f)
    }

    /// The store ladder's bits follow the panel rows only: equal at 1 and 4
    /// threads, on every tier and at every block size (blocks that cut the
    /// pairs of one `a` included). Every element is within the a-priori
    /// error bound of the compensated (Neumaier) sum `Σ_cd Σ_P B_Pac B_Pbd
    /// τ_ijcd`, as is the dense ladder [`ri_ladder_bare_into`].
    #[test]
    fn store_ladder_is_thread_count_and_tier_free() {
        let (naux, no, nv) = (23, 3, 29);
        let (b, t) = case(naux, no, nv);
        let mut dense = ArrayD::zeros(IxDyn(&[no, no, nv, nv]));
        ri_ladder_bare_into(&b, &t, nv, &mut dense).expect("dense ladder");
        within_the_compensated_bound(&b, &t, dense.as_slice().expect("std"), "dense");
        let at = |tier, panel_rows| Residency { tier, panel_rows };
        assert!(npair(nv) > 3 * PAIR_BLOCK, "vacuous");
        for rows in [naux, 7] {
            let want = store_ladder(&b, &t, at(Tier::Memory, rows), npair(nv));
            for blk in [1, 2 * PAIR_BLOCK, 2 * PAIR_BLOCK + 5, npair(nv)] {
                for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                    for threads in [1, 4] {
                        let got = in_pool(threads, || store_ladder(&b, &t, at(tier, rows), blk));
                        assert!(
                            got == want,
                            "blk {blk}, panel {rows}, {tier:?}, {threads} threads"
                        );
                    }
                }
                let got: Vec<f64> = want.iter().map(|x| f64::from_bits(*x)).collect();
                within_the_compensated_bound(&b, &t, &got, &format!("blk {blk}, panel {rows}"));
            }
        }
    }

    /// The packed ladder unpacks, at any run of `(i, j)` slabs and on either
    /// tier, to the bits the direct route adds there; the `a`-width entry is
    /// the row entry at that width's pairs.
    #[test]
    fn packed_ladder_unpacks_to_the_direct_bits_slab_run_by_slab_run() {
        let (naux, no, nv) = (11, 4, 13);
        let (b, t) = case(naux, no, nv);
        let nvv = nv * nv;
        let vv = Residency {
            tier: Tier::Memory,
            panel_rows: 5,
        };
        let (tp, tm) = taus(&t);
        for rows in [1, 9, nv, 3 * nv, npair(nv)] {
            let want = store_ladder(&b, &t, vv, rows);
            assert!(want.iter().any(|&x| x != 0), "vacuous");
            for tier in [Tier::Memory, Tier::Disk] {
                let mut p = vv_panels(&b, vv);
                let what = (tier, "test Z");
                let z = PackedLadder::build(&mut p, (no, nv), (&tp, &tm), rows, what).expect("Z");
                let steps: &[usize] = match tier {
                    Tier::Memory => &[1, 3, 4, 16],
                    _ => &[3, 16], // each run re-reads Z past the page cache
                };
                for &step in steps {
                    let mut out = vec![0.0; no * no * nvv];
                    for (k, run) in out.chunks_mut(step * nvv).enumerate() {
                        z.add_into(k * step, run).expect("unpack");
                    }
                    assert!(bits(&out) == want, "rows {rows}, {tier:?}, step {step}");
                }
                assert!(z.add_into(no * no, &mut vec![0.0; nvv]).is_err());
            }
        }
        let mut out = vec![0.0; no * no * nvv];
        let mut p = vv_panels(&b, vv);
        ri_ladder_bare_store_into(&mut p, (no, nv), (&tp, &tm), 2, &mut out).expect("ladder");
        assert!(bits(&out) == store_ladder(&b, &t, vv, 2 * nv - 1));
    }

    /// Every packed pair is in exactly one job, in order, and the jobs are those
    /// of the whole range whatever the block size.
    #[test]
    fn block_jobs_cover_the_pairs_once_at_fixed_cuts() {
        for nv in [1, 2, 7, 29] {
            let pairs: Vec<(usize, usize)> =
                (0..nv).flat_map(|a| (a..nv).map(move |b| (a, b))).collect();
            assert!((0..pairs.len()).all(|p| pair_at(p, nv) == pairs[p]));
            for of in [
                PairRows::Upper(nv),
                PairRows::Strict(nv),
                PairRows::Rect {
                    outer: nv,
                    inner: 3,
                },
            ] {
                let total = of.total();
                let whole = block_jobs(0, total, of);
                let seen: Vec<_> = (whole.iter())
                    .flat_map(|&(a, b0, b1)| (b0..b1).map(move |b| (a, b)))
                    .collect();
                let all: Vec<_> = (0..total).map(|p| of.at(p)).collect();
                assert_eq!(seen, all, "{of:?}");
                for rows in 1..=total {
                    let rows = block_rows(total, rows);
                    let jobs: Vec<_> = (0..total)
                        .step_by(rows)
                        .flat_map(|p0| block_jobs(p0, rows.min(total - p0), of))
                        .collect();
                    assert_eq!(jobs, whole, "{of:?}, rows {rows}");
                }
            }
        }
    }

    /// Kept rows of whole blocks, on any panel height, give the ladder bits of
    /// one panel.
    #[test]
    fn stored_rows_and_their_ladder_do_not_depend_on_the_panel() {
        let (naux, no, nv) = (17, 3, 29);
        let (b, t) = case(naux, no, nv);
        let b = vv_panels(
            &b,
            Residency {
                tier: Tier::Memory,
                panel_rows: naux,
            },
        );
        let b = std::cell::RefCell::new(b);
        let run = |tier, panel_rows| {
            let at = Residency { tier, panel_rows };
            let mut c = Panels::build(npair(nv), nv * nv, "test C", &at, |p0, o| {
                packed_rows_into(&mut b.borrow_mut(), nv, p0, o)
            })
            .expect("rows");
            let mut out = vec![0.0; no * no * nv * nv];
            let tau = t.as_slice().expect("standard");
            stored_ladder_into(&mut c, (no, nv), tau, &mut out).expect("ladder");
            bits(&out)
        };
        let want = run(Tier::Memory, npair(nv));
        assert!(want.iter().any(|&x| x != 0), "vacuous");
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            for blocks in [1, 2, 3] {
                let got = run(tier, blocks * PAIR_BLOCK);
                assert!(got == want, "{tier:?}, {blocks} blocks per panel");
            }
        }
    }

    /// The pair block follows the shape: no more pairs than virtuals from
    /// `W_PAIRS` virtuals up, whole `W` jobs, and `PAIR_BLOCK` for many.
    #[test]
    fn the_pair_block_follows_the_shape() {
        for nv in 1..400 {
            for pairs in [npair(nv), npair_strict(nv), nv * nv] {
                let g = pair_grid(pairs);
                assert!(
                    g.block() <= nv.max(W_PAIRS) && g.widest() <= pairs,
                    "nv {nv}"
                );
                assert!(g.block().is_multiple_of(W_PAIRS) && PAIR_BLOCK.is_multiple_of(g.block()));
            }
        }
        assert_eq!(
            [19, 94, 182].map(|nv| pair_grid(npair(nv)).block()),
            [16, 64, PAIR_BLOCK]
        );
    }
}
