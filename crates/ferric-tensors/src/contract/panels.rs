//! Matrix products and row access on tensors held as [`Panels`] or
//! [`PanelStore`]s: each contraction reads its stored or recomputed operand
//! one panel at a time, so it runs the same on every storage tier.
//!
//! # Bits
//!
//! Every panel loop here sums over the panelled rows in blocks of
//! [`GEMM_K_BLOCK`] at multiples of that size counted from row 0. Panels of a
//! multiple of it (or of all the rows) therefore give the same bits whatever
//! their width; narrower panels cut the blocks too. Any panel width gives the
//! same bits on every tier.

use crate::einsum::GEMM_K_BLOCK;
use crate::store::{PanelStore, Panels, Tier};
use ferric_core::memory::plan::sum_blocks;
use ferric_core::FerricError;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, ArrayView2, ArrayViewMut2};

/// `c += alpha · a · b`, skipping empty products (a zero-width spin channel).
pub fn gemm_acc(alpha: f64, a: ArrayView2<f64>, b: ArrayView2<f64>, c: &mut ArrayViewMut2<f64>) {
    if a.nrows() == 0 || a.ncols() == 0 || b.ncols() == 0 {
        return;
    }
    general_mat_mul(alpha, &a, &b, 1.0, c);
}

/// `out += lhsᵀ B` with `lhs` `(naux, m)` and `B` `(naux, n)` read one aux
/// panel at a time, summed in the blocks of the module notes, in order.
pub fn aux_panels_tgemm_acc(
    lhs: ArrayView2<'_, f64>,
    b: &mut Panels<'_>,
    out: &mut ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    if lhs.nrows() != b.rows() || out.dim() != (lhs.ncols(), b.cols()) {
        return Err(FerricError::General(format!(
            "aux-panel GEMM: lhs {:?}, B {}×{}, out {:?}",
            lhs.dim(),
            b.rows(),
            b.cols(),
            out.dim()
        )));
    }
    b.for_each_panel(|p0, panel| {
        for (lo, hi) in sum_blocks(GEMM_K_BLOCK, p0, p0 + panel.nrows()) {
            let rows = panel.slice(s![lo - p0..hi - p0, ..]);
            gemm_acc(1.0, lhs.slice(s![lo..hi, ..]).t(), rows, out);
        }
        Ok(())
    })
}

/// `out += W T` with `W` `(m, rows)` and `T` a row store `(rows, n)` read
/// in its panels, summed in the blocks of the module notes, in order.
pub fn row_panels_gemm_acc(
    w: ArrayView2<'_, f64>,
    t: &PanelStore,
    out: &mut ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    if w.ncols() != t.rows() || out.dim() != (w.nrows(), t.cols()) {
        return Err(FerricError::General(format!(
            "row-panel GEMM: W {:?}, T {}×{}, out {:?}",
            w.dim(),
            t.rows(),
            t.cols(),
            out.dim()
        )));
    }
    t.for_each_panel(|r0, panel| {
        for (lo, hi) in sum_blocks(GEMM_K_BLOCK, r0, r0 + panel.nrows()) {
            let rows = panel.slice(s![lo - r0..hi - r0, ..]);
            gemm_acc(1.0, w.slice(s![.., lo..hi]), rows, out);
        }
        Ok(())
    })
}

/// `f` on the `(nv, nv)` slab `[a, b]` of the pair `(i, j)` of a
/// `[i][j][a][b]` pair store (`no²` rows of `nv²`): zero-copy in memory,
/// read into `buf` on disk.
pub fn with_pair_slab<R>(
    t: &PanelStore,
    (no, nv): (usize, usize),
    (i, j): (usize, usize),
    buf: &mut Vec<f64>,
    f: impl FnOnce(ArrayView2<'_, f64>) -> R,
) -> Result<R, FerricError> {
    t.with_rows(i * no + j, 1, buf, |row| {
        f(row
            .into_shape_with_order((nv, nv))
            .expect("one row is one slab"))
    })
}

/// Write `col` (`(no, nv²)`, row `j` = slab `(j, k)`) as the column `k` of a
/// `[i][j][a][b]` pair store: the rows `(j, k)` for every `j`.
pub fn write_pair_column(
    t: &mut PanelStore,
    no: usize,
    k: usize,
    col: ArrayView2<'_, f64>,
) -> Result<(), FerricError> {
    if col.ncols() == 0 {
        return Ok(());
    }
    for (j, row) in col.outer_iter().enumerate() {
        match row.as_slice() {
            Some(s) => t.write_rows(j * no + k, s)?,
            None => t.write_rows(j * no + k, &row.to_vec())?,
        }
    }
    Ok(())
}

/// Form the rows `r0..r0 + n` of a store that is still zero there:
/// `f` gets them zeroed, in place in memory, else in `buf`, which is then
/// written out (and flushed, so the page cache never holds the whole store).
/// Nothing is read back.
pub fn form_rows(
    t: &mut PanelStore,
    (r0, n): (usize, usize),
    buf: &mut Vec<f64>,
    f: impl FnOnce(&mut [f64]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    if t.tier() == Tier::Memory {
        let mut res = Ok(());
        t.update_rows(r0, n, buf, |mut rows| {
            res = f(rows.as_slice_mut().expect("whole rows are contiguous"));
        })?;
        return res;
    }
    buf.clear();
    buf.resize(n * t.cols(), 0.0);
    f(&mut buf[..])?;
    t.write_rows(r0, &buf[..])?;
    t.finish_writes()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Residency;
    use ndarray::Array2;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

    fn res(tier: Tier, panel_rows: usize) -> Residency {
        Residency { tier, panel_rows }
    }

    fn bits(a: &Array2<f64>) -> Vec<u64> {
        a.iter().map(|x| x.to_bits()).collect()
    }

    /// Rows formed through `form_rows` arrive zeroed and are the same on
    /// either tier; a producer's error comes back.
    #[test]
    fn formed_rows_are_tier_free_and_errors_propagate() {
        let mut out = Vec::new();
        for tier in [Tier::Memory, Tier::Disk] {
            let mut t = PanelStore::new(5, 3, "test rows", &res(tier, 1)).unwrap();
            let mut buf = vec![7.0; 4];
            for r0 in [0, 2, 4] {
                let n = 2.min(5 - r0);
                form_rows(&mut t, (r0, n), &mut buf, |rows| {
                    assert_eq!(rows.len(), n * 3);
                    for (k, x) in rows.iter_mut().enumerate() {
                        assert_eq!(*x, 0.0);
                        *x += (10 * r0 + k) as f64;
                    }
                    Ok(())
                })
                .unwrap();
            }
            let bad = form_rows(&mut t, (0, 1), &mut buf, |_| {
                Err(FerricError::General("no".into()))
            });
            assert!(bad.is_err());
            out.push(t.to_vec().unwrap());
        }
        assert_eq!(out[0], out[1]);
    }

    /// Both panel GEMMs, fewer rows than a block: one panel is the plain GEMM; narrower panels give
    /// the same bits on every tier and agree to rounding.
    #[test]
    fn panel_gemms_are_the_plain_gemm_at_one_panel_and_tier_free_at_any() {
        let (rows, m, n) = (23, 5, 9);
        let mut seed = 3u64;
        let lhs = Array2::from_shape_fn((rows, m), |_| lcg(&mut seed));
        let b = Array2::from_shape_fn((rows, n), |_| lcg(&mut seed));
        let mut plain = Array2::<f64>::zeros((m, n));
        gemm_acc(1.0, lhs.t(), b.view(), &mut plain.view_mut());
        let w = lhs.t().to_owned();
        let mut plain_w = Array2::<f64>::zeros((m, n));
        gemm_acc(1.0, w.view(), b.view(), &mut plain_w.view_mut());
        for pr in [rows, 4] {
            let mut seen = Vec::new();
            for tier in TIERS {
                let mut p = Panels::build(rows, n, "test B", &res(tier, pr), |r0, mut v| {
                    let r1 = r0 + v.nrows();
                    v.assign(&b.slice(s![r0..r1, ..]));
                    Ok(())
                })
                .unwrap();
                let mut out = Array2::<f64>::zeros((m, n));
                aux_panels_tgemm_acc(lhs.view(), &mut p, &mut out.view_mut()).unwrap();
                seen.push(bits(&out));
                if pr == rows {
                    assert_eq!(bits(&out), bits(&plain), "{tier:?}");
                }
                assert!((&out - &plain).iter().all(|d| d.abs() < 1e-13));
                if tier != Tier::Recompute {
                    let mut t = PanelStore::new(rows, n, "test T", &res(tier, pr)).unwrap();
                    t.write_rows(0, b.as_slice().unwrap()).unwrap();
                    t.finish_writes().unwrap();
                    let mut out = Array2::<f64>::zeros((m, n));
                    row_panels_gemm_acc(w.view(), &t, &mut out.view_mut()).unwrap();
                    seen.push(bits(&out));
                    if pr == rows {
                        assert_eq!(bits(&out), bits(&plain_w), "{tier:?}");
                    }
                }
            }
            // [aux M, row M, aux D, row D, aux R]
            assert_eq!(seen[0], seen[2]);
            assert_eq!(seen[0], seen[4]);
            assert_eq!(seen[1], seen[3]);
        }
    }

    /// Panels of whole summation blocks give the bits of one panel, at three
    /// widths; the unblocked GEMM on the same data does not, so the widths
    /// could have shown.
    #[test]
    fn panel_gemms_have_the_same_bits_at_every_width_of_whole_blocks() {
        let (rows, m, n) = (3 * GEMM_K_BLOCK + 17, 11, 13);
        let mut seed = 11u64;
        let lhs = Array2::from_shape_fn((rows, m), |_| lcg(&mut seed));
        let b = Array2::from_shape_fn((rows, n), |_| lcg(&mut seed));
        let w = lhs.t().to_owned();
        let at = |pr: usize| {
            let mut t = PanelStore::new(rows, n, "test T", &res(Tier::Memory, pr)).unwrap();
            t.write_rows(0, b.as_slice().unwrap()).unwrap();
            t.finish_writes().unwrap();
            let mut by_rows = Array2::<f64>::zeros((m, n));
            row_panels_gemm_acc(w.view(), &t, &mut by_rows.view_mut()).unwrap();
            let mut p = Panels::build(rows, n, "test B", &res(Tier::Disk, pr), |r0, mut v| {
                let r1 = r0 + v.nrows();
                v.assign(&b.slice(s![r0..r1, ..]));
                Ok(())
            })
            .unwrap();
            let mut by_aux = Array2::<f64>::zeros((m, n));
            aux_panels_tgemm_acc(lhs.view(), &mut p, &mut by_aux.view_mut()).unwrap();
            (bits(&by_rows), bits(&by_aux))
        };
        let one = at(rows);
        for blocks in [1, 2] {
            assert!(at(blocks * GEMM_K_BLOCK) == one, "{blocks} blocks a panel");
        }
        let mut plain = Array2::<f64>::zeros((m, n));
        gemm_acc(1.0, w.view(), b.view(), &mut plain.view_mut());
        assert!(bits(&plain) != one.0, "vacuous: the cut moves no bit");
    }

    /// Pair columns written into a store read back as their slabs.
    #[test]
    fn pair_columns_round_trip_through_slabs() {
        let (no, nv) = (3, 2);
        for tier in [Tier::Memory, Tier::Disk] {
            let mut t = PanelStore::new(no * no, nv * nv, "test pairs", &res(tier, 2)).unwrap();
            for k in 0..no {
                let col =
                    Array2::from_shape_fn((no, nv * nv), |(j, x)| (100 * j + 10 * k + x) as f64);
                write_pair_column(&mut t, no, k, col.view()).unwrap();
            }
            t.finish_writes().unwrap();
            let mut buf = Vec::new();
            let v = with_pair_slab(&t, (no, nv), (2, 1), &mut buf, |s| s.to_owned()).unwrap();
            assert_eq!(v[[1, 0]], (200 + 10 + 2) as f64);
        }
    }
}
