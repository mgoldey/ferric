//! Pair-row ladders over one or two index sets:
//!
//! ```text
//! same set      Z[ab][ij] = Σ_{c<d} [(ac|bd) - (ad|bc)] τ[ij][cd]     a<b
//! two sets      Z[aB][iJ] = Σ_{cD}  (ac|BD)             τ[iJ][Dc]
//! (ac|bd) = Σ_P B[P,(a,c)] B'[P,(b,d)]
//! ```
//!
//! The four-index factor is one tensor of pair rows, read as
//! [`Panels`]. Its rows are formed by [`antisym_rows_into`] or
//! [`mixed_rows_into`], so the same ladder holds it in memory, keeps it on
//! disk, or rebuilds it from the three-index factors on every pass, with the
//! same bits: a panel is formed by the same GEMMs on every tier, and its bits
//! depend on the panel width and the factors' aux panel width only.
//!
//! For amplitudes antisymmetric in each pair the same-set form is complete: the
//! `c<d` sum of the antisymmetrized factor equals the full sum of `(ac|bd)`.
//! It holds `(n(n-1)/2)²` elements where the unpacked factor has `n⁴`.

use crate::store::{PanelStore, Panels};
use crate::{einsum_dyn_into, permute_to_owned};
use ferric_core::blas_threads::with_blas_threads;
use ferric_core::FerricError;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayD, ArrayView2, ArrayViewMut2, Axis, IxDyn, Slice};
use rayon::prelude::*;

/// Rows one GEMM job forms: `16 n` rows by `n` columns over the aux panel.
/// Fixed, so the GEMM shapes (and the bits) do not follow the thread count.
const JOB_ROWS: usize = 16;

fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("pair ladder: {e}"))
}

fn bad(what: String) -> FerricError {
    FerricError::General(format!("pair ladder: {what}"))
}

/// Number of pairs `a < b` below `n`.
pub fn strict_pairs(n: usize) -> usize {
    n.saturating_mul(n.saturating_sub(1)) / 2
}

/// Elements [`antisym_rows_into`] holds beside its output of `rows` rows.
pub fn antisym_scratch_elems(n: usize, rows: usize) -> usize {
    rows.saturating_mul(n).saturating_mul(n)
}

/// The jobs `(a, b0, b1)` covering rows `r0..r0+rows` of a pair list in which
/// `a` has the partners `first(a)..n2`.
fn jobs(
    n1: usize,
    n2: usize,
    first: impl Fn(usize) -> usize,
    r0: usize,
    rows: usize,
) -> Vec<(usize, usize, usize)> {
    let (mut out, mut start) = (Vec::new(), 0);
    for a in 0..n1 {
        let f = first(a).min(n2);
        let len = n2 - f;
        let lo = r0.max(start);
        let hi = (r0 + rows).min(start + len);
        let mut r = lo;
        while r < hi {
            let e = (r + JOB_ROWS).min(hi);
            out.push((a, f + r - start, f + e - start));
            r = e;
        }
        start += len;
    }
    out
}

/// `buf` (rows of `width` elements) cut into one mutable slot per job.
fn slots<'b>(
    mut buf: &'b mut [f64],
    jobs: &[(usize, usize, usize)],
    width: usize,
) -> Vec<((usize, usize, usize), &'b mut [f64])> {
    jobs.iter()
        .map(|&(a, b0, b1)| {
            let (slot, rest) = std::mem::take(&mut buf).split_at_mut((b1 - b0) * width);
            buf = rest;
            ((a, b0, b1), slot)
        })
        .collect()
}

/// `W[(b,d)][c] = Σ_P x[P,(a,c)] y[P,(b,d)]` in each job's slot.
fn form_w(
    x: &PanelStore,
    nx: usize,
    y: &PanelStore,
    ny: usize,
    slots: &mut [((usize, usize, usize), &mut [f64])],
) -> Result<(), FerricError> {
    let naux = x.rows();
    let step = x.panel_rows().min(y.panel_rows());
    let (mut xbuf, mut ybuf) = (Vec::new(), Vec::new());
    for p0 in (0..naux).step_by(step.max(1)) {
        let np = step.min(naux - p0);
        let beta = if p0 == 0 { 0.0 } else { 1.0 };
        x.with_rows(p0, np, &mut xbuf, |xp| {
            y.with_rows(p0, np, &mut ybuf, |yp| {
                with_blas_threads(1, || {
                    slots.par_iter_mut().try_for_each(|((a, b0, b1), w)| {
                        let r = xp.slice(s![.., *a * nx..(*a + 1) * nx]);
                        let l = yp.slice(s![.., *b0 * ny..*b1 * ny]);
                        let mut w = ArrayViewMut2::from_shape(((*b1 - *b0) * ny, nx), &mut **w)
                            .map_err(shape_err)?;
                        general_mat_mul(1.0, &l.t(), &r, beta, &mut w);
                        Ok::<(), FerricError>(())
                    })
                })
            })
        })???;
    }
    Ok(())
}

/// Rows `r0..` of `C[a<b][c<d] = (ac|bd) - (ad|bc)`, `(pq|rs) = Σ_P b[P,(p,q)]
/// b[P,(r,s)]`, written into `out` (`rows × strict_pairs(n)`). `b` has rows `P`
/// and `n²` columns. Holds [`antisym_scratch_elems`] more.
pub fn antisym_rows_into(
    b: &PanelStore,
    n: usize,
    r0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let (rows, ncd) = out.dim();
    if b.cols() != n * n || ncd != strict_pairs(n) || r0 + rows > strict_pairs(n) {
        return Err(bad(format!(
            "rows {r0}..{} by {ncd} of a factor with {} columns, n = {n}",
            r0 + rows,
            b.cols()
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    let mut w = vec![0.0; antisym_scratch_elems(n, rows)];
    let jobs = jobs(n, n, |a| a + 1, r0, rows);
    form_w(b, n, b, n, &mut slots(&mut w, &jobs, n * n))?;
    out.as_slice_mut()
        .ok_or_else(|| bad("output rows not contiguous".into()))?
        .par_chunks_mut(ncd)
        .zip(w.par_chunks(n * n))
        .for_each(|(o, w)| {
            let mut k = 0;
            for c in 0..n {
                for d in c + 1..n {
                    o[k] = w[d * n + c] - w[c * n + d];
                    k += 1;
                }
            }
        });
    Ok(())
}

/// Rows `r0..` of `C[(a,b)][(d,c)] = Σ_P x[P,(a,c)] y[P,(b,d)]`, written into
/// `out` (`rows × ny·nx`): `a, c` run over `nx`, `b, d` over `ny`. Formed in
/// place, no scratch.
pub fn mixed_rows_into(
    (x, nx): (&PanelStore, usize),
    (y, ny): (&PanelStore, usize),
    r0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let (rows, cols) = out.dim();
    if x.rows() != y.rows()
        || x.cols() != nx * nx
        || y.cols() != ny * ny
        || cols != nx * ny
        || r0 + rows > nx * ny
    {
        return Err(bad(format!(
            "rows {r0}..{} by {cols} of factors {}×{} and {}×{}, n = {nx}, {ny}",
            r0 + rows,
            x.rows(),
            x.cols(),
            y.rows(),
            y.cols()
        )));
    }
    let jobs = jobs(nx, ny, |_| 0, r0, rows);
    if x.rows() == 0 {
        out.fill(0.0);
    }
    let out = out
        .as_slice_mut()
        .ok_or_else(|| bad("output rows not contiguous".into()))?;
    form_w(x, nx, y, ny, &mut slots(out, &jobs, cols))
}

/// `Z[row][n] = Σ_x C[row][x] amps[n][x]`, one GEMM per panel of `c`.
pub fn contract_rows(c: &mut Panels<'_>, amps: &Array2<f64>) -> Result<ArrayD<f64>, FerricError> {
    if amps.ncols() != c.cols() {
        return Err(bad(format!(
            "amplitudes have {} columns, the pair rows {}",
            amps.ncols(),
            c.cols()
        )));
    }
    let mut z = ArrayD::<f64>::zeros(IxDyn(&[c.rows(), amps.nrows()]));
    if z.is_empty() || c.cols() == 0 {
        return Ok(z);
    }
    c.for_each_panel(|r0, panel| {
        let rows = z.slice_axis_mut(Axis(0), Slice::from(r0..r0 + panel.nrows()));
        einsum_dyn_into(
            "rx,nx->rn",
            panel.into_dyn(),
            amps.view().into_dyn(),
            rows,
            1.0,
            0.0,
        )
        .map_err(|e| bad(e.to_string()))
    })?;
    Ok(z)
}

fn four(x: &ArrayD<f64>) -> Result<[usize; 4], FerricError> {
    x.shape()
        .try_into()
        .map_err(|_| bad(format!("rank-4 tensor expected, got {:?}", x.shape())))
}

/// `τ[ij][cd]` over `i<j`, `c<d` from `τ[i,j,c,d]` antisymmetric in each pair.
pub fn pack_antisym(tau: &ArrayD<f64>) -> Result<Array2<f64>, FerricError> {
    let [no, no2, nv, nv2] = four(tau)?;
    let t = tau
        .as_slice()
        .ok_or_else(|| bad("amplitudes not contiguous".into()))?;
    if no != no2 || nv != nv2 {
        return Err(bad(format!(
            "same-set amplitudes of shape {:?}",
            tau.shape()
        )));
    }
    let ncd = strict_pairs(nv);
    let mut out = Array2::<f64>::zeros((strict_pairs(no), ncd));
    if ncd == 0 {
        return Ok(out);
    }
    let ij: Vec<usize> = (0..no)
        .flat_map(|i| (i + 1..no).map(move |j| i * no + j))
        .collect();
    out.as_slice_mut()
        .expect("fresh array")
        .par_chunks_mut(ncd)
        .zip(&ij)
        .for_each(|(o, &ij)| {
            let block = &t[ij * nv * nv..(ij + 1) * nv * nv];
            let mut k = 0;
            for c in 0..nv {
                let row = &block[c * nv + c + 1..(c + 1) * nv];
                o[k..k + row.len()].copy_from_slice(row);
                k += row.len();
            }
        });
    Ok(out)
}

/// `out[i,j,a,b] += Z` for `Z[ab][ij]` over `a<b`, `i<j`, with the signs of an
/// antisymmetric tensor on the other three images.
pub fn add_antisym(z: &ArrayD<f64>, out: &mut ArrayD<f64>) -> Result<(), FerricError> {
    let [no, no2, nv, nv2] = four(out)?;
    let nij = strict_pairs(no);
    if no != no2 || nv != nv2 || z.shape() != [strict_pairs(nv), nij] {
        return Err(bad(format!(
            "pairs {:?} do not match an output of shape {:?}",
            z.shape(),
            out.shape()
        )));
    }
    if z.is_empty() {
        return Ok(());
    }
    let z = z
        .as_slice()
        .ok_or_else(|| bad("pairs not contiguous".into()))?;
    let start = |i: usize| i * (2 * no - i - 1) / 2;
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
            let mut k = start(lo) + hi - lo - 1;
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

/// `τ[(i,j)][(d,c)]` from `τ[i,j,c,d]`: the column order of [`mixed_rows_into`].
pub fn pack_mixed(tau: &ArrayD<f64>) -> Result<Array2<f64>, FerricError> {
    let [ni, nj, nc, nd] = four(tau)?;
    permute_to_owned(tau.view().permuted_axes(IxDyn(&[0, 1, 3, 2])))
        .into_shape_with_order((ni * nj, nd * nc))
        .map_err(shape_err)
}

/// `out[i,j,a,b] += Z[(a,b)][(i,j)]`.
pub fn add_mixed(z: &ArrayD<f64>, out: &mut ArrayD<f64>) -> Result<(), FerricError> {
    let [ni, nj, na, nb] = four(out)?;
    if z.shape() != [na * nb, ni * nj] {
        return Err(bad(format!(
            "pairs {:?} do not match an output of shape {:?}",
            z.shape(),
            out.shape()
        )));
    }
    if z.is_empty() {
        return Ok(());
    }
    let z = ArrayView2::from_shape(
        (na * nb, ni * nj),
        z.as_slice()
            .ok_or_else(|| bad("pairs not contiguous".into()))?,
    )
    .map_err(shape_err)?;
    out.as_slice_mut()
        .ok_or_else(|| bad("output not contiguous".into()))?
        .par_chunks_mut(na * nb)
        .enumerate()
        .for_each(|(ij, block)| {
            for (o, v) in block.iter_mut().zip(z.column(ij)) {
                *o += v;
            }
        });
    Ok(())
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

    const NAUX: usize = 9;

    /// A symmetric factor `B[P,(p,q)]` in aux panels of `aux`.
    fn factor(n: usize, seed: u64, aux: usize, tier: Tier) -> PanelStore {
        let mut r = filler(seed);
        let mut b = vec![0.0; NAUX * n * n];
        for p in 0..NAUX {
            for a in 0..n {
                for c in 0..=a {
                    let v = r();
                    b[(p * n + a) * n + c] = v;
                    b[(p * n + c) * n + a] = v;
                }
            }
        }
        let at = Residency {
            tier,
            panel_rows: aux,
        };
        let mut s = PanelStore::new(NAUX, n * n, "B", &at).unwrap();
        s.write_rows(0, &b).unwrap();
        s.finish_writes();
        s
    }

    fn eri(x: &[f64], nx: usize, y: &[f64], ny: usize, [a, c, b, d]: [usize; 4]) -> f64 {
        (0..NAUX)
            .map(|p| x[(p * nx + a) * nx + c] * y[(p * ny + b) * ny + d])
            .sum()
    }

    fn same_set(tier: Tier, rows: usize, aux: usize, no: usize, nv: usize) -> ArrayD<f64> {
        let b = factor(nv, 11, aux, Tier::Memory);
        let tau = antisym_amps(no, nv);
        let (n, at) = (
            strict_pairs(nv),
            Residency {
                tier,
                panel_rows: rows,
            },
        );
        let mut c =
            Panels::build(n, n, "C", &at, |r0, o| antisym_rows_into(&b, nv, r0, o)).unwrap();
        let z = contract_rows(&mut c, &pack_antisym(&tau).unwrap()).unwrap();
        let mut out = ArrayD::zeros(IxDyn(&[no, no, nv, nv]));
        add_antisym(&z, &mut out).unwrap();
        out
    }

    fn antisym_amps(no: usize, nv: usize) -> ArrayD<f64> {
        let mut r = filler(5);
        let x = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |_| r());
        ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |k| {
            let (i, j, a, b) = (k[0], k[1], k[2], k[3]);
            x[[i, j, a, b]] - x[[j, i, a, b]] - x[[i, j, b, a]] + x[[j, i, b, a]]
        })
    }

    fn two_sets(
        tier: Tier,
        rows: usize,
        aux: usize,
        [oa, ob, va, vb]: [usize; 4],
    ) -> (ArrayD<f64>, ArrayD<f64>) {
        let (x, y) = (
            factor(va, 21, aux, Tier::Memory),
            factor(vb, 22, aux, Tier::Disk),
        );
        let mut r = filler(6);
        let tau = ArrayD::from_shape_fn(IxDyn(&[oa, ob, va, vb]), |_| r());
        let (n, at) = (
            va * vb,
            Residency {
                tier,
                panel_rows: rows,
            },
        );
        let mut c = Panels::build(n, n, "C", &at, |r0, o| {
            mixed_rows_into((&x, va), (&y, vb), r0, o)
        })
        .unwrap();
        let z = contract_rows(&mut c, &pack_mixed(&tau).unwrap()).unwrap();
        let mut out = ArrayD::zeros(IxDyn(&[oa, ob, va, vb]));
        add_mixed(&z, &mut out).unwrap();
        (out, tau)
    }

    fn compare(got: &ArrayD<f64>, want: impl Fn([usize; 4]) -> f64) {
        let mut scale = 0.0f64;
        for (k, g) in got.indexed_iter() {
            let w = want([k[0], k[1], k[2], k[3]]);
            scale = scale.max(w.abs());
            assert!((g - w).abs() < 1e-12, "{k:?}: {g} vs {w}");
        }
        assert!(scale > 1e-3, "vacuous");
    }

    /// Both ladders against the full `(ac|bd)` sum over every `c, d`.
    #[test]
    fn ladders_match_the_unpacked_sum() {
        let (no, nv) = (3, 7);
        let b = factor(nv, 11, NAUX, Tier::Memory).to_vec().unwrap();
        let tau = antisym_amps(no, nv);
        compare(&same_set(Tier::Memory, 5, 4, no, nv), |[i, j, a, e]| {
            let mut z = 0.0;
            for c in 0..nv {
                for d in 0..nv {
                    z += eri(&b, nv, &b, nv, [a, c, e, d]) * tau[[i, j, c, d]];
                }
            }
            z
        });
        let dims = [2, 3, 4, 6];
        let [_, _, va, vb] = dims;
        let x = factor(va, 21, NAUX, Tier::Memory).to_vec().unwrap();
        let y = factor(vb, 22, NAUX, Tier::Memory).to_vec().unwrap();
        let (got, tau) = two_sets(Tier::Memory, 5, 4, dims);
        compare(&got, |[i, j, a, e]| {
            let mut z = 0.0;
            for c in 0..va {
                for d in 0..vb {
                    z += eri(&x, va, &y, vb, [a, c, e, d]) * tau[[i, j, c, d]];
                }
            }
            z
        });
    }

    /// One bit pattern on every tier and at 1 and 4 threads.
    #[test]
    fn ladder_bits_do_not_depend_on_tier_or_threads() {
        let bits = |x: ArrayD<f64>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (rows, aux) in [(7, 4), (40, 9)] {
            let run = |tier| {
                (
                    bits(same_set(tier, rows, aux, 4, 23)),
                    bits(two_sets(tier, rows, aux, [3, 2, 19, 11]).0),
                )
            };
            let want = run(Tier::Memory);
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                for n in [1, 4] {
                    let got = rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .build()
                        .unwrap()
                        .install(|| run(tier));
                    assert!(got == want, "{tier:?}, {rows} rows, {n} threads");
                }
            }
        }
    }

    #[test]
    fn empty_and_mismatched_shapes() {
        // One virtual: no pair, so no same-set ladder.
        let z = same_set(Tier::Memory, 1, 9, 2, 1);
        assert!(z.iter().all(|&v| v == 0.0));
        let b = factor(4, 1, 9, Tier::Memory);
        let mut o = Array2::<f64>::zeros((2, strict_pairs(4)));
        assert!(antisym_rows_into(&b, 4, 4, o.view_mut()).is_ok());
        assert!(antisym_rows_into(&b, 4, 5, o.view_mut()).is_err());
        assert!(antisym_rows_into(&b, 5, 0, o.view_mut()).is_err());
    }
}
