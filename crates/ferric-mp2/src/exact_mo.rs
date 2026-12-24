//! Blocks of exact MO integrals from the AO tensor read in panels
//! ([`crate::ao_eri`]), one orbital index cut into blocks.
//!
//! [`MoPass`](crate::exact_mo::MoPass) forms `(pq|ra) = Σ C_μp C_νq C_λr C_σa (μν|λσ)` as rows
//! `[a, (q p r)]` for the orbitals `a` of a range, in four quarter transforms:
//!
//! ```text
//! per μ of the pass:  [(ν λ), σ] → [(ν λ), a] → [(λ a), q]
//! after the pass:     [μ, (λ a q)] → [(λ a q), p] → [(a q p), r]
//! ```
//!
//! The first two contract trailing indices of one row `μ`, so an AO panel is
//! only a number of rows and moves no bit: memory, disk and recompute agree at
//! any panel width. Each GEMM covers one block of [`FIRST_BLOCK`](crate::exact_mo::FIRST_BLOCK) orbitals `a`,
//! so neither does a range of whole blocks. What a pass holds grows with its
//! range ([`mo_pass_elems`](crate::exact_mo::mo_pass_elems)): `nbas² · n_a · n_q` between the two halves.

use crate::ao_eri::AoEri;
use crate::third_order::Widths;
use crate::u_mp3_eri::{KOfSpin, SpinIdx, SpinOrbitals};
use ferric_core::linalg::gemm;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::contract::ladder::{VvBlock, VvBlocks, VvSource};
use ferric_tensors::contract::panels::gemm_acc;
use ferric_tensors::contract::rings::last_first;
use ferric_tensors::einsum::GEMM_K_BLOCK;
use ferric_tensors::grid::Grid;
use ferric_tensors::store::{placed, PanelStore, Panels, Residency, Tier};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};

/// Orbitals `a` per GEMM of the quarter transforms. The third-order planner
/// keeps its panels at multiples of the same block
/// ([`crate::third_order::Widths::vv_rows`]).
pub const FIRST_BLOCK: usize = GEMM_K_BLOCK;

/// The indices `(p, r)` of one output of a pass.
type Ends<'c> = (&'c Array2<f64>, &'c Array2<f64>);

/// The integrals `(pq|ra)` to form in one pass over the AO tensor. Every
/// coefficient matrix is `(nbas, orbitals)`.
pub struct MoPass<'c> {
    /// `C_σa`, all of it.
    pub first: &'c Array2<f64>,
    /// The `a` to form.
    pub range: (usize, usize),
    /// `C_νq`, each with the `(C_μp, C_λr)` of its outputs: outputs of one `q`
    /// share the first two quarter transforms.
    pub rest: Vec<(&'c Array2<f64>, Vec<Ends<'c>>)>,
}

/// `xᵀ · c` for `x` viewed as `(n, rest)`: contracts the leading index and
/// moves the new index to the back, `[μ, rest] → [rest, p]`.
fn rotate(x: &[f64], n: usize, c: &Array2<f64>) -> Result<Vec<f64>, FerricError> {
    let rest = x.len() / n.max(1);
    let x = ArrayView2::from_shape((n, rest), x).map_err(shape_err)?;
    let mut y = vec![0.0; rest * c.ncols()];
    let mut out = ArrayViewMut2::from_shape((rest, c.ncols()), &mut y[..]).map_err(shape_err)?;
    gemm_acc(1.0, x.t(), c.view(), &mut out);
    Ok(y)
}

fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("exact MO integrals: {e}"))
}

impl MoPass<'_> {
    /// Read `ao` once and give `sink((lo, hi), (i, e), block)` the integrals
    /// `[a, q, p, r]` of the orbitals `lo..hi`, one block of the range after the
    /// other, `r` and `p` being the pair `e` of `rest[i]`.
    pub fn run(
        &self,
        ao: &mut Panels<'_>,
        mut sink: impl FnMut((usize, usize), (usize, usize), Vec<f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let n = ao.rows();
        let ends = |e: &[Ends<'_>]| e.iter().all(|(p, r)| p.nrows() == n && r.nrows() == n);
        let fits = |(q, e): &(&Array2<f64>, Vec<Ends<'_>>)| q.nrows() == n && ends(e);
        if ao.cols() != n.pow(3) || self.first.nrows() != n || !self.rest.iter().all(fits) {
            return Err(FerricError::General(format!(
                "exact MO integrals: orbitals over another basis than the {n} x {} AO tensor",
                ao.cols()
            )));
        }
        let (a0, a1) = self.range;
        let blocks: Vec<(usize, usize)> = Grid::new(self.first.ncols(), FIRST_BLOCK)
            .within(a0, a1)
            .collect();
        // [μ, (λ a q)] per block of `a` and per `q`.
        let mut half: Vec<Vec<Vec<f64>>> = blocks
            .iter()
            .map(|&(lo, hi)| {
                let len = |q: &Array2<f64>| n * n * (hi - lo) * q.ncols();
                self.rest.iter().map(|(q, _)| vec![0.0; len(q)]).collect()
            })
            .collect();
        let widest = blocks.iter().map(|(lo, hi)| hi - lo).max().unwrap_or(0);
        let mut quarter = vec![0.0; n * n * widest];
        ao.for_each_panel(|mu0, panel| {
            for (i, row) in panel.outer_iter().enumerate() {
                let x = row.into_shape_with_order((n * n, n)).map_err(shape_err)?;
                for (&(lo, hi), half) in blocks.iter().zip(&mut half) {
                    let w = hi - lo;
                    let y = &mut quarter[..n * n * w];
                    let mut y = ArrayViewMut2::from_shape((n * n, w), y).map_err(shape_err)?;
                    gemm(1.0, &x, &self.first.slice(s![.., lo..hi]), 0.0, &mut y);
                    let y = y.into_shape_with_order((n, n * w)).map_err(shape_err)?;
                    for ((q, _), out) in self.rest.iter().zip(half) {
                        let len = n * w * q.ncols();
                        let at = (mu0 + i) * len;
                        let out =
                            ArrayViewMut2::from_shape((n * w, q.ncols()), &mut out[at..at + len]);
                        // Each row of `out` is written once: it is still zero.
                        gemm_acc(1.0, y.t(), q.view(), &mut out.map_err(shape_err)?);
                    }
                }
            }
            Ok(())
        })?;
        drop(quarter);
        for (&range, half) in blocks.iter().zip(half) {
            for (i, (y2, (_, ends))) in half.into_iter().zip(&self.rest).enumerate() {
                let mut y2 = Some(y2);
                for (e, (p, r)) in ends.iter().enumerate() {
                    let y3 = rotate(y2.as_deref().unwrap_or_default(), n, p)?;
                    if e + 1 == ends.len() {
                        y2 = None;
                    }
                    let y4 = rotate(&y3, n, r)?;
                    drop(y3);
                    sink(range, (i, e), y4)?;
                }
            }
        }
        Ok(())
    }
}

/// f64 co-resident at the widest point of a [`MoPass`] over `held` orbitals
/// `a` starting at a block edge, `rest` the counts of its `q` with those of
/// their `(p, r)`. `keep`: the sink holds on to every block. The AO panels are
/// the caller's.
pub fn mo_pass_elems(
    n: usize,
    held: usize,
    rest: &[(usize, &[(usize, usize)])],
    keep: bool,
) -> usize {
    let prod = |d: [usize; 4]| d.iter().fold(1usize, |p, &x| p.saturating_mul(x));
    let grid = Grid::new(held, FIRST_BLOCK);
    let half = |w: usize, q: usize| prod([n, n, w, q]);
    let mut live: usize = rest.iter().map(|r| half(held, r.0)).sum();
    let mut peak = live.saturating_add(prod([n, n, grid.widest(), 1]));
    let mut kept = 0usize;
    for (lo, hi) in grid.blocks() {
        let w = hi - lo;
        for &(q, ends) in rest {
            for (e, &(p, r)) in ends.iter().enumerate() {
                let (y3, y4) = (prod([n, w, q, p]), prod([w, q, p, r]));
                peak = peak.max(live.saturating_add(y3).saturating_add(kept));
                if e + 1 == ends.len() {
                    live = live.saturating_sub(half(w, q));
                }
                let both = y3.saturating_add(y4);
                peak = peak.max(live.saturating_add(both).saturating_add(kept));
                kept = kept.saturating_add(if keep { y4 } else { 0 });
            }
        }
    }
    peak
}

/// Plan labels of the MO stores: `(kc|jb)`, then `(kj|bc)`, of spin `s` of `k`
/// and `t` of the other electron, at `4·kind + 2 s + t`.
pub(crate) const MO_LABELS: [&str; 8] = [
    "(kc|jb) aa, rows k",
    "(kc|jb) ab, rows k",
    "(kc|jb) ba, rows k",
    "(kc|jb) bb, rows k",
    "(kj|bc) aa, rows k",
    "(kj|bc) ab, rows k",
    "(kj|bc) ba, rows k",
    "(kj|bc) bb, rows k",
];

/// `(rows, columns)` of the store at `i` of [`MO_LABELS`] for `no` occupied and
/// `nv` virtual orbitals per spin.
pub(crate) fn mo_store_dims(i: usize, no: [usize; 2], nv: [usize; 2]) -> (usize, usize) {
    let (s, t) = (i / 2 % 2, i % 2);
    let cols = if i < 4 {
        nv[s].saturating_mul(no[t]).saturating_mul(nv[t])
    } else {
        no[s].saturating_mul(nv[t]).saturating_mul(nv[t])
    };
    (no[s], cols)
}

/// f64 the setup pass of the spins `(s, t)` holds ([`ExactIntegrals::new`]).
pub(crate) fn mo_setup_elems(n: usize, no: [usize; 2], nv: [usize; 2]) -> usize {
    let pass = |s: usize, t: usize| {
        let with_occ = [(nv[t], nv[s]), (no[t], no[s])];
        let with_occ = if s <= t {
            &with_occ[..]
        } else {
            &with_occ[..1]
        };
        let with_vir = [(nv[t], no[s])];
        let rest = [(no[t], with_occ), (nv[t], &with_vir[..])];
        mo_pass_elems(n, no[s], &rest, false)
    };
    pass(0, 0).max(pass(0, 1)).max(pass(1, 0)).max(pass(1, 1))
}

/// The exact integrals of a spin-blocked run: the AO tensor, the blocks with at
/// most two virtuals as stores of rows `k`, and `(ac|bd)` formed in panels of
/// `a` whenever a ladder reads it.
pub(crate) struct ExactIntegrals<'a> {
    ao: AoEri,
    obs: &'a PreparedBasis,
    orbs: &'a [SpinOrbitals; 2],
    /// Virtual orbitals `a` per `(ac|bd)` panel.
    vv_rows: usize,
    /// As [`MO_LABELS`].
    mo: Vec<PanelStore>,
    /// `(ik|jl)` as `[(i k), (j l)]` at `2 s + t`, `s <= t`.
    oo_oo: Vec<Array2<f64>>,
}

impl<'a> ExactIntegrals<'a> {
    /// The integrals of `op` over `orbs`, the AO tensor at `ao` and the MO
    /// stores at `mo`: one pass over the AO tensor per pair of spins.
    pub(crate) fn new(
        (obs, op): (&'a PreparedBasis, Operator),
        orbs: &'a [SpinOrbitals; 2],
        w: Widths,
        (ao, mo): (Tier, [Tier; 8]),
    ) -> Result<Self, FerricError> {
        let at = Residency {
            tier: ao,
            panel_rows: w.ao_rows,
        };
        let ao = AoEri::build(obs, op, &at)?;
        let no = [0, 1].map(|s| orbs[s].c_occ.ncols());
        let nv = [0, 1].map(|s| orbs[s].c_vir.ncols());
        let mut stores = Vec::with_capacity(8);
        for (i, tier) in mo.into_iter().enumerate() {
            let (rows, cols) = mo_store_dims(i, no, nv);
            let r = Residency {
                tier,
                panel_rows: 1,
            };
            let r = placed(rows, cols, r);
            stores.push(PanelStore::new(rows, cols, MO_LABELS[i], &r)?);
        }
        let mut oo_oo = Vec::with_capacity(4);
        for st in 0..4 {
            let (s, t) = (st / 2, st % 2);
            let (l, r) = (&orbs[s], &orbs[t]);
            // [k, (j b), c] and [i, (j l), k]; [k, (b c), j].
            let mut with_occ = vec![(&r.c_vir, &l.c_vir)];
            let mut images = Array2::zeros((0, 0));
            if s <= t {
                with_occ.push((&r.c_occ, &l.c_occ));
                images = Array2::zeros((no[s] * no[s], no[t] * no[t]));
            }
            let pass = MoPass {
                first: &l.c_occ,
                range: (0, no[s]),
                rest: vec![(&r.c_occ, with_occ), (&r.c_vir, vec![(&r.c_vir, &l.c_occ)])],
            };
            pass.run(&mut ao.panels(obs)?, |(k0, k1), which, block| {
                // The electron of `k` leads its row: its second index first.
                let dims = match which {
                    (0, 0) => (no[t], nv[t], nv[s]),
                    (0, _) => (no[t], no[t], no[s]),
                    _ => (nv[t], nv[t], no[s]),
                };
                let len = dims.0 * dims.1 * dims.2;
                if len == 0 {
                    return Ok(());
                }
                for (k, row) in (k0..k1).zip(block.chunks_exact(len)) {
                    let row = ArrayView2::from_shape((dims.0, dims.1 * dims.2), row)
                        .map_err(shape_err)?;
                    let row = last_first(row, dims);
                    if which == (0, 1) {
                        let at = s![k * no[s]..(k + 1) * no[s], ..];
                        images.slice_mut(at).assign(&row);
                    } else {
                        let row = row.as_slice().expect("fresh copy");
                        stores[4 * which.0 + st].write_rows(k, row)?;
                    }
                }
                Ok(())
            })?;
            oo_oo.push(images);
        }
        stores.iter_mut().try_for_each(PanelStore::finish_writes)?;
        Ok(ExactIntegrals {
            ao,
            obs,
            orbs,
            vv_rows: w.vv_rows,
            mo: stores,
            oo_oo,
        })
    }

    /// Active occupied and virtual orbitals of spin `s`.
    pub(crate) fn dims(&self, s: SpinIdx) -> (usize, usize) {
        (self.orbs[s].c_occ.ncols(), self.orbs[s].c_vir.ncols())
    }

    /// `(kc|jb)` as `[c, (j b)]`.
    pub(crate) fn ov_ov(&self, (s, k): KOfSpin, t: SpinIdx) -> Result<Array2<f64>, FerricError> {
        let (no, nv) = self.dims(t);
        let mut g = Array2::zeros((self.dims(s).1, no * nv));
        self.mo[2 * s + t].read_rows(k, g.as_slice_mut().expect("fresh"))?;
        Ok(g)
    }

    /// `(kj|bc)` for `k` in `ks` as `[(k j), (b c)]`.
    pub(crate) fn oo_vv(
        &self,
        (s, (k0, k1)): (SpinIdx, (usize, usize)),
        t: SpinIdx,
    ) -> Result<Array2<f64>, FerricError> {
        let nv = self.dims(t).1;
        let mut j = Array2::zeros(((k1 - k0) * self.dims(s).0, nv * nv));
        self.mo[4 + 2 * s + t].read_rows(k0, j.as_slice_mut().expect("fresh"))?;
        Ok(j)
    }

    /// `(ik|jl)` as `[(i k), (j l)]`, `s <= t`.
    pub(crate) fn oo_oo(&self, s: SpinIdx, t: SpinIdx) -> Array2<f64> {
        debug_assert!(s <= t, "only the spin blocks of the amplitudes are kept");
        self.oo_oo[2 * s + t].clone()
    }

    /// `f` on `(ac|bd)`, `b, d` of spin `s` and `a, c` of spin `t`, formed in
    /// panels of `a` as `f` reads them.
    pub(crate) fn with_vv<R>(
        &self,
        s: SpinIdx,
        t: SpinIdx,
        f: impl FnOnce(VvSource<'_, '_>) -> Result<R, FerricError>,
    ) -> Result<R, FerricError> {
        let (l, r) = (&self.orbs[s].c_vir, &self.orbs[t].c_vir);
        let mut ao = self.ao.panels(self.obs)?;
        let mut blocks = VvBlocks::new(r.ncols(), self.vv_rows, |a0, a1| {
            let pass = MoPass {
                first: r,
                range: (a0, a1),
                rest: vec![(l, vec![(l, r)])],
            };
            let mut out: Vec<VvBlock> = Vec::new();
            pass.run(&mut ao, |range, _, v| {
                out.push((range, v));
                Ok(())
            })?;
            Ok(out)
        });
        f(VvSource::Blocks(&mut blocks))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An AO tensor WITHOUT permutation symmetry, so an index contracted with
    /// the wrong orbitals shows.
    fn ao(n: usize) -> Vec<f64> {
        let f = |i: usize| ((i * 7919 % 1009) as f64 * 0.37).sin();
        (0..n.pow(4)).map(f).collect()
    }

    fn orbitals(n: usize, m: usize, seed: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, m), |(i, j)| ((i * 13 + j * 5 + seed) as f64).cos())
    }

    fn panels(n: usize, rows: usize) -> Panels<'static> {
        Panels::stored(PanelStore::from_vec(n, n.pow(3), rows, "test AO", ao(n)).unwrap())
    }

    type Seen = Vec<((usize, usize), (usize, usize), Vec<f64>)>;

    fn run(pass: &MoPass<'_>, n: usize, rows: usize) -> Seen {
        let mut seen = Vec::new();
        pass.run(&mut panels(n, rows), |range, which, v| {
            seen.push((range, which, v));
            Ok(())
        })
        .unwrap();
        seen
    }

    /// Two outputs of one `q` and one of another, over part of `a`, equal the
    /// nested sum; bar: `4^4` terms of order one.
    #[test]
    fn a_pass_is_the_nested_sum_in_any_ao_panels() {
        let n = 4;
        let [a, q1, q2, p, r] =
            [(5, 1), (3, 2), (2, 3), (4, 4), (2, 5)].map(|(m, seed)| orbitals(n, m, seed));
        let pass = MoPass {
            first: &a,
            range: (1, 4),
            rest: vec![(&q1, vec![(&p, &r), (&r, &p)]), (&q2, vec![(&p, &r)])],
        };
        let want = |(a0, a1): (usize, usize), [q, p, r]: [&Array2<f64>; 3]| {
            let x = ao(n);
            let mut out = Vec::new();
            for k in 0..(a1 - a0) * q.ncols() * p.ncols() * r.ncols() {
                let (rest, ir) = (k / r.ncols(), k % r.ncols());
                let (rest, ip) = (rest / p.ncols(), rest % p.ncols());
                let (ia, iq) = (a0 + rest / q.ncols(), rest % q.ncols());
                out.push(
                    (0..n.pow(4))
                        .map(|m| {
                            let [mu, nu, la, si] = [m / 64, m / 16 % 4, m / 4 % 4, m % 4];
                            x[m] * p[[mu, ip]] * q[[nu, iq]] * r[[la, ir]] * a[[si, ia]]
                        })
                        .sum::<f64>(),
                );
            }
            out
        };
        let whole = run(&pass, n, n);
        let outputs = [
            ((0, 0), [&q1, &p, &r]),
            ((0, 1), [&q1, &r, &p]),
            ((1, 0), [&q2, &p, &r]),
        ];
        assert_eq!(whole.len(), outputs.len());
        for ((range, which, got), (at, c)) in whole.iter().zip(outputs) {
            assert_eq!((*range, *which), ((1, 4), at));
            let want = want(*range, c);
            assert_eq!(got.len(), want.len());
            assert!(want.iter().any(|x| x.abs() > 1e-2), "vacuous");
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-12, "{which:?}: {g} vs {w}");
            }
        }
        for rows in [1, 3] {
            assert!(run(&pass, n, rows) == whole, "AO panels of {rows} rows");
        }
        // Orbitals of another basis are refused.
        let wrong = orbitals(n + 1, 2, 0);
        let pass = MoPass {
            first: &wrong,
            range: (0, 2),
            rest: Vec::new(),
        };
        assert!(pass.run(&mut panels(n, n), |_, _, _| Ok(())).is_err());
    }

    /// Ranges of whole blocks give the bits of the whole axis.
    #[test]
    fn ranges_of_whole_blocks_give_the_same_bits() {
        let (n, na) = (3, 2 * FIRST_BLOCK + 9);
        let [a, q, p, r] = [(na, 1), (3, 2), (2, 3), (2, 4)].map(|(m, s)| orbitals(n, m, s));
        let over = |range| {
            let pass = MoPass {
                first: &a,
                range,
                rest: vec![(&q, vec![(&p, &r)])],
            };
            run(&pass, n, n)
        };
        let whole = over((0, na));
        assert_eq!(whole.len(), 3);
        let parts: Seen = [(0, FIRST_BLOCK), (FIRST_BLOCK, na)]
            .into_iter()
            .flat_map(over)
            .collect();
        assert!(parts == whole);
    }
}
