//! Four-index tensors `S[a][k][d][c] = Σ_P W[P,(k,d)] F[P,(a,c)]` built from
//! three-index factors one row `a` at a time, and the one-pass sweep that
//! contracts such a tensor with several operands.
//!
//! The row index `a` is free in every contraction, so no sum crosses a panel
//! edge, and one read of the tensor (from memory, from disk, or rebuilt) serves
//! every term.
//!
//! # Bits
//!
//! [`factor_rows_into`] runs one GEMM per row and aux panel, so a row's bits
//! do not depend on the panel it is built in; its aux panels are the factors'
//! own, whole blocks of [`GEMM_K_BLOCK`](crate::einsum::GEMM_K_BLOCK) rows.
//! [`sweep`] runs one GEMM per block of [`row_grid`], so panels of whole blocks
//! ([`Grid::whole`]) give the same bits at every width.

use crate::einsum_dyn_into;
use crate::grid::{Grid, MIN_FREE_EXTENT};
use crate::store::{PanelStore, Panels};
use ferric_core::exec::Exec;
use ferric_core::linalg::gemm;
use ferric_core::FerricError;
use ndarray::{s, ArrayD, ArrayView2, ArrayViewD, ArrayViewMut2, Axis, IxDyn, Slice};

fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("pair rows: {e}"))
}

/// Rows `r0..` of `T[r][m][x] = Σ_P whole[P,m] split[P,(r,x)]`, written into
/// `out` (`rows × m·ext`, `ext` the extent of `x`). Both factors have rows `P`
/// and may live in memory or on disk; the sum over `P` is cut at the narrower
/// of their panel widths.
pub fn factor_rows_into(
    whole: &PanelStore,
    split: &PanelStore,
    ext: usize,
    r0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let (naux, m, n) = (whole.rows(), whole.cols(), out.nrows());
    if split.rows() != naux || out.ncols() != m * ext || (r0 + n) * ext > split.cols() {
        return Err(FerricError::General(format!(
            "pair rows: factors {naux}×{m} and {}×{} do not give rows {r0}..{} of {m}·{ext}",
            split.rows(),
            split.cols(),
            r0 + n
        )));
    }
    if naux == 0 || m * ext == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let step = whole.panel_rows().min(split.panel_rows());
    let (mut wbuf, mut sbuf) = (Vec::new(), Vec::new());
    for p0 in (0..naux).step_by(step) {
        let np = step.min(naux - p0);
        let beta = if p0 == 0 { 0.0 } else { 1.0 };
        whole.with_rows(p0, np, &mut wbuf, |w| {
            split.with_rows(p0, np, &mut sbuf, |f| {
                for (r, row) in out.outer_iter_mut().enumerate() {
                    let a = r0 + r;
                    let o = row.into_shape_with_order((m, ext)).map_err(shape_err)?;
                    einsum_dyn_into(
                        "pm,pn->mn",
                        w.into_dyn(),
                        f.slice(s![.., a * ext..(a + 1) * ext]).into_dyn(),
                        o.into_dyn(),
                        1.0,
                        beta,
                    )
                    .map_err(|e| FerricError::General(format!("pair rows: {e}")))?;
                }
                Ok::<(), FerricError>(())
            })
        })???;
    }
    Ok(())
}

/// The blocks of rows `a` (`na` of them, `nk` the extent of `k`) that
/// [`sweep`] forms its GEMMs of.
#[must_use]
pub fn row_grid(na: usize, nk: usize) -> Grid {
    Grid::of_items(na, nk, MIN_FREE_EXTENT)
}

/// What [`sweep`] contracts `S[a][k][d][c]` with, all C-contiguous. An operand
/// with no rows (`i`, or `p` and `q`) skips its contraction.
pub struct SweepOperands<'t> {
    /// `(i, c)`.
    pub last: &'t ArrayD<f64>,
    /// `(i, d)`.
    pub third: &'t ArrayD<f64>,
    /// `(p, q, d, c)`.
    pub pairs: &'t ArrayD<f64>,
    /// `(i, k, d, c)`.
    pub triples: &'t ArrayD<f64>,
}

/// The four contractions of one [`sweep`].
pub struct SweepTerms {
    /// `Σ_c S[a,k,d,c] last[i,c]` at `[a,k,d,i]`.
    pub last: ArrayD<f64>,
    /// `Σ_d S[a,k,d,c] third[i,d]` at `[a,k,c,i]`.
    pub third: ArrayD<f64>,
    /// `Σ_dc S[a,k,d,c] pairs[p,q,d,c]` at `[a,k,p,q]`.
    pub pairs: ArrayD<f64>,
    /// `Σ_kdc S[a,k,d,c] triples[i,k,d,c]` at `[a,i]`.
    pub triples: ArrayD<f64>,
}

/// Rows `a0..` of `out` = `spec(left, right)`; the row count is the panel's.
fn rows_into(
    spec: &str,
    a0: usize,
    left: &ArrayViewD<'_, f64>,
    right: &ArrayD<f64>,
    out: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    if out.is_empty() {
        return Ok(());
    }
    let w = left.shape()[0];
    let rows = out.slice_axis_mut(Axis(0), Slice::from(a0..a0 + w));
    einsum_dyn_into(spec, left.view(), right.view(), rows, 1.0, 0.0)
        .map_err(|e| FerricError::General(format!("pair-row sweep {spec}: {e}")))
}

/// One pass over `s`, whose rows are `S[a][k][d][c]` with extents
/// `(k, d, c) = dims`.
///
/// `third` is one small GEMM per `(a, k)` in rayon jobs, because its contracted
/// index sits between free ones; gathering the panel into another order would
/// need a second panel. The other three are one GEMM per block of [`row_grid`].
pub fn sweep(
    s: &mut Panels<'_>,
    (nk, nd, nc): (usize, usize, usize),
    ops: &SweepOperands<'_>,
) -> Result<SweepTerms, FerricError> {
    let na = s.rows();
    let bad = |what: &str, got: &[usize]| {
        FerricError::General(format!(
            "pair-row sweep: {what} {got:?} does not match rows of ({nk}, {nd}, {nc})"
        ))
    };
    let check = |what: &str, x: &ArrayD<f64>, rank: usize, tail: &[usize]| {
        if x.ndim() == rank && x.shape().ends_with(tail) {
            Ok(())
        } else {
            Err(bad(what, x.shape()))
        }
    };
    if s.cols() != nk * nd * nc {
        return Err(bad("tensor", &[na, s.cols()]));
    }
    check("last", ops.last, 2, &[nc])?;
    check("third", ops.third, 2, &[nd])?;
    check("pairs", ops.pairs, 4, &[nd, nc])?;
    check("triples", ops.triples, 4, &[nk, nd, nc])?;
    let (nl, nt) = (ops.last.shape()[0], ops.third.shape()[0]);
    let (np, nq, ni) = (
        ops.pairs.shape()[0],
        ops.pairs.shape()[1],
        ops.triples.shape()[0],
    );
    let zeros = |shape: &[usize]| ArrayD::<f64>::zeros(IxDyn(shape));
    let mut out = SweepTerms {
        last: zeros(&[na, nk, nd, nl]),
        third: zeros(&[na, nk, nc, nt]),
        pairs: zeros(&[na, nk, np, nq]),
        triples: zeros(&[na, ni]),
    };
    if na * nk * nd * nc == 0 {
        return Ok(out);
    }
    let x3 = ArrayView2::from_shape(
        (nt, nd),
        ops.third
            .as_slice()
            .ok_or_else(|| FerricError::General("pair-row sweep: third not contiguous".into()))?,
    )
    .map_err(shape_err)?;
    let slab = nc * nt;
    s.for_each_panel(|a0, panel| {
        let w = panel.nrows();
        let flat = panel
            .as_slice()
            .ok_or_else(|| FerricError::General("pair-row sweep: panel not contiguous".into()))?;
        let s4 = ArrayViewD::from_shape(IxDyn(&[w, nk, nd, nc]), flat).map_err(shape_err)?;
        for (lo, hi) in row_grid(na, nk).within(a0, a0 + w) {
            let s4 = s4.slice_axis(Axis(0), Slice::from(lo - a0..hi - a0));
            rows_into("akdc,ic->akdi", lo, &s4, ops.last, &mut out.last)?;
            rows_into("akdc,pqdc->akpq", lo, &s4, ops.pairs, &mut out.pairs)?;
            rows_into("akdc,ikdc->ai", lo, &s4, ops.triples, &mut out.triples)?;
        }
        if slab == 0 {
            return Ok(());
        }
        let third = out.third.as_slice_mut().expect("fresh array");
        let tiles: Vec<_> = third[a0 * nk * slab..(a0 + w) * nk * slab]
            .chunks_mut(slab)
            .zip(flat.chunks(nd * nc))
            .collect();
        Exec::until_migrated().try_tiles_into(tiles, |(o, dc)| -> Result<(), FerricError> {
            let dc = ArrayView2::from_shape((nd, nc), dc).map_err(shape_err)?;
            let mut o = ArrayViewMut2::from_shape((nc, nt), o).map_err(shape_err)?;
            gemm(1.0, &dc.t(), &x3.t(), 0.0, &mut o);
            Ok(())
        })
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Residency, Tier};

    fn filler(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
    }

    /// Unequal extents throughout, so a swapped pair of axes cannot pass.
    struct Case {
        naux: usize,
        dims: [usize; 4], // a, k, d, c
        whole: Vec<f64>,
        split: Vec<f64>,
        x: [ArrayD<f64>; 4],
    }

    fn case(naux: usize, [na, nk, nd, nc]: [usize; 4]) -> Case {
        let mut r = filler(0x9e37_79b9_7f4a_7c15);
        let mut arr = |s: &[usize]| ArrayD::from_shape_fn(IxDyn(s), |_| r());
        let x = [
            arr(&[2, nc]),
            arr(&[4, nd]),
            arr(&[3, 2, nd, nc]),
            arr(&[5, nk, nd, nc]),
        ];
        Case {
            naux,
            dims: [na, nk, nd, nc],
            whole: (0..naux * nk * nd).map(|_| r()).collect(),
            split: (0..naux * na * nc).map(|_| r()).collect(),
            x,
        }
    }

    /// The sweep with the tensor at `tier` in panels of `rows`, the factors
    /// in aux panels of `aux` rows, the split one on `split_tier`.
    fn run(c: &Case, tier: Tier, rows: usize, aux: usize, split_tier: Tier) -> SweepTerms {
        let [na, nk, nd, nc] = c.dims;
        let store = |cols: usize, data: &[f64], tier: Tier| {
            let r = Residency {
                tier,
                panel_rows: aux,
            };
            let mut s = PanelStore::new(c.naux, cols, "factor", &r).unwrap();
            s.write_rows(0, data).unwrap();
            s.finish_writes().unwrap();
            s
        };
        let whole = store(nk * nd, &c.whole, Tier::Memory);
        let split = store(na * nc, &c.split, split_tier);
        let at = Residency {
            tier,
            panel_rows: rows,
        };
        let mut p = Panels::build(na, nk * nd * nc, "S", &at, |r0, out| {
            factor_rows_into(&whole, &split, nc, r0, out)
        })
        .unwrap();
        let ops = SweepOperands {
            last: &c.x[0],
            third: &c.x[1],
            pairs: &c.x[2],
            triples: &c.x[3],
        };
        sweep(&mut p, (nk, nd, nc), &ops).unwrap()
    }

    fn parts(t: &SweepTerms) -> [&ArrayD<f64>; 4] {
        [&t.last, &t.third, &t.pairs, &t.triples]
    }

    /// Every output against its defining sum over explicit elements of `S`.
    #[test]
    fn sweep_matches_the_defining_sums() {
        let c = case(7, [6, 3, 4, 5]);
        let [na, nk, nd, nc] = c.dims;
        let s = |a: usize, k: usize, d: usize, e: usize| -> f64 {
            (0..c.naux)
                .map(|p| c.whole[(p * nk + k) * nd + d] * c.split[(p * na + a) * nc + e])
                .sum()
        };
        let t = run(&c, Tier::Memory, 4, 3, Tier::Memory);
        let mut want = parts(&t).map(|x| ArrayD::<f64>::zeros(x.raw_dim()));
        for a in 0..na {
            for k in 0..nk {
                for d in 0..nd {
                    for e in 0..nc {
                        let v = s(a, k, d, e);
                        for i in 0..2 {
                            want[0][[a, k, d, i]] += v * c.x[0][[i, e]];
                        }
                        for i in 0..4 {
                            want[1][[a, k, e, i]] += v * c.x[1][[i, d]];
                        }
                        for p in 0..3 {
                            for q in 0..2 {
                                want[2][[a, k, p, q]] += v * c.x[2][[p, q, d, e]];
                            }
                        }
                        for i in 0..5 {
                            want[3][[a, i]] += v * c.x[3][[i, k, d, e]];
                        }
                    }
                }
            }
        }
        for (got, want) in parts(&t).into_iter().zip(&want) {
            let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(scale > 1e-3, "vacuous");
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-12, "{g} vs {w}");
            }
        }
    }

    /// One bit pattern on every tier of the tensor and of the split factor,
    /// at 1 and 4 threads, ragged last panels included.
    #[test]
    fn sweep_bits_do_not_depend_on_tier_or_threads() {
        let c = case(40, [21, 5, 21, 21]);
        let bits = |t: &SweepTerms| -> Vec<u64> {
            parts(t)
                .iter()
                .flat_map(|x| x.iter().map(|v| v.to_bits()))
                .collect()
        };
        for (rows, aux) in [(2, 40), (4, 16), (21, 7)] {
            let want = bits(&run(&c, Tier::Memory, rows, aux, Tier::Memory));
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                for split in [Tier::Memory, Tier::Disk] {
                    for n in [1, 4] {
                        let got = rayon::ThreadPoolBuilder::new()
                            .num_threads(n)
                            .build()
                            .unwrap()
                            .install(|| bits(&run(&c, tier, rows, aux, split)));
                        assert!(got == want, "{tier:?}/{split:?}, {rows} rows, {n} threads");
                    }
                }
            }
        }
    }

    /// Panels of whole [`row_grid`] blocks give the same bits at every width.
    #[test]
    fn sweep_bits_do_not_depend_on_the_panel_width() {
        let c = case(40, [41, 18, 7, 11]);
        let grid = row_grid(41, 18);
        assert_eq!(grid.block(), 8);
        let bits = |rows: usize| -> Vec<u64> {
            let t = run(&c, Tier::Disk, rows, 40, Tier::Memory);
            parts(&t)
                .iter()
                .flat_map(|x| x.iter().map(|v| v.to_bits()))
                .collect()
        };
        let want = bits(41);
        for ask in [1, 17, 30] {
            assert!(bits(grid.whole(ask)) == want, "{ask} rows asked for");
        }
    }

    #[test]
    fn mismatched_shapes_are_errors() {
        let f = |cols| PanelStore::from_vec(3, cols, 3, "f", vec![0.0; 3 * cols]).unwrap();
        let mut out = ndarray::Array2::<f64>::zeros((2, 8));
        assert!(factor_rows_into(&f(4), &f(6), 2, 0, out.view_mut()).is_ok());
        assert!(factor_rows_into(&f(4), &f(6), 2, 2, out.view_mut()).is_err());
        assert!(factor_rows_into(&f(5), &f(6), 2, 0, out.view_mut()).is_err());
    }
}
