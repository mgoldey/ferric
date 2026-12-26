//! Resolution-of-the-identity (density-fitted) two-electron integrals for
//! CASSCF and SC-NEVPT2.
//!
//! With the Coulomb metric `V_PQ = (P|Q)` of an auxiliary basis and its
//! Cholesky factor `V = L Lᵀ`, the fitted AO tensor is
//!
//! ```text
//!   B[P, mn] = Σ_Q (L⁻¹)_PQ (Q|mn),      (mn|ls) ≈ Σ_P B[P, mn] B[P, ls],
//! ```
//!
//! held once, `naux x nbas²` doubles, in memory or on scratch disk in panels
//! of whole rows `P` (`[memory] storage`). Recomputing a panel would repeat
//! the 3-index integrals of every `Q <= P` for each of the several reads of a
//! macro iteration, so `recompute` keeps it on disk. Every integral class the
//! CASSCF and SC-NEVPT2 drivers read is a GEMM on it, one per panel:
//!
//! * the half transform `(P|ab) = Σ_mn C_l[m,a] C_r[n,b] B[P, mn]`
//!   ([`RiTensor::half`]): one GEMM over `n` for all `P`, then one GEMM over
//!   `m` per `P`;
//! * an MO block `(ab|cd) = Σ_P (P|ab) (P|cd)`: one GEMM over `P`;
//! * `J[D]_mn = Σ_P B[P, mn] Σ_ls B[P, ls] D_ls`: two GEMVs;
//! * `K[D]` for `D = X M Xᵀ` ([`RiTensor::jk_factored`]):
//!   `H[P, m, j] = Σ_n B[P, m, n] X[n, j]`, then
//!   `K_mn = Σ_{P j k} H[P, m, j] M_jk H[P, n, k]`, one GEMM over `(P, j)`.
//!   A general symmetric `D` ([`RiTensor::jk`]) contracts `B D B` per block of
//!   auxiliary functions.
//!
//! Each output element is written by one task and every reduction runs in a
//! fixed order, so the result does not depend on the thread count. The
//! fitted tensor reconstructs an AO block ([`RiTensor::reconstruct_ao_eri`],
//! `BᵀB`), the input on which the dense route reproduces the RI route to
//! rounding (`crates/ferric-ci/tests/casscf_ri.rs`).

use ferric_core::basis;
use ferric_core::linalg::gemm;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::operator::Operator;
use ferric_integrals::threeindex;
use ferric_tensors::grid::{Grid, MIN_FREE_EXTENT};
use ferric_tensors::store::{PanelStore, Panels, Residency, StoreWant};
use ndarray::linalg::general_mat_vec_mul;
use ndarray::{s, Array1, Array2, ArrayView2};
use rayon::prelude::*;

/// Auxiliary functions per block of the general `K[D]` contraction
/// ([`RiTensor::jk`]); the blocks are summed in order.
const K_AUX_BLOCK: usize = 32;

/// Rows of `B` per block of every product over them ([`row_grid`]). Panels
/// narrower than all of `B` are this many rows or a multiple of it, so the
/// width of a panel moves no bit.
pub(crate) const RI_ROW_ALIGN: usize = K_AUX_BLOCK;

/// The blocks of [`RI_ROW_ALIGN`] rows `P`.
fn row_grid(naux: usize) -> Grid {
    Grid::new(naux, RI_ROW_ALIGN)
}

/// 3-index integral rows `(Q|mn)` computed and dressed at a time: the
/// contracted dimension of the dressing GEMM, a constant so that `B` has the
/// same bits at every budget.
const DRESS_BLOCK: usize = 128;

/// Plan and trace label of the fitted tensor.
pub const RI_LABEL: &str = "RI tensor B(P|mn) [P][mn]";

/// The primary name of the set `name` loads ([`basis::primary_name`]): a
/// bundled one, or one generated in this process. Any other name is an error.
pub fn resolve_aux_name(name: &str) -> Result<&'static str, String> {
    basis::primary_name(name).ok_or_else(|| {
        format!(
            "auxbasis {name:?} is not a bundled basis set (known: {})",
            basis::bundled_names().join(", ")
        )
    })
}

/// The auxiliary basis `aux` prepared on `mol`.
pub(crate) fn aux_prepared(mol: &Molecule, aux: &str) -> Result<PreparedBasis, FerricError> {
    let bs = basis::bundled(aux)?;
    PreparedBasis::new(mol, &bs)
}

/// The fitted AO tensor `B[P, mn]` of one orbital and auxiliary basis.
pub struct RiTensor {
    /// `(naux, nbas²)`, row `P`, column `m nbas + n`.
    b: PanelStore,
    nbas: usize,
}

impl RiTensor {
    /// `B` of `naux` functions read `panel_rows` rows at a time, for the
    /// residency decision.
    pub(crate) fn want(naux: usize, nbas: usize, panel_rows: usize) -> StoreWant {
        StoreWant::new(RI_LABEL, naux, nbas.saturating_mul(nbas), panel_rows)
    }

    /// Elements [`Self::build`] holds beside `B`: one block of raw integrals
    /// and the metric factor with its scratch.
    pub(crate) fn build_elems(naux: usize, nbas: usize) -> usize {
        DRESS_BLOCK
            .min(naux)
            .saturating_mul(nbas.saturating_mul(nbas))
            .saturating_add(naux.saturating_mul(naux).saturating_mul(3))
    }

    /// `B = L⁻¹ (Q|mn)` for the orbital basis `prep` and the auxiliary basis
    /// named `aux` on `mol`, in memory in one panel.
    pub fn build(mol: &Molecule, prep: &PreparedBasis, aux: &str) -> Result<Self, FerricError> {
        Self::build_at(mol, prep, aux, &Residency::memory(usize::MAX))
    }

    /// [`Self::build`] at `r`. The 3-index integrals are computed
    /// `DRESS_BLOCK` rows `Q` at a time and never stored; the panel of rows
    /// `P` computes those of every `Q <= P`, so `N` panels cost about `N / 2`
    /// passes over them, once. The GEMMs write `RI_ROW_ALIGN` rows each, on
    /// one grid whatever the panel, so `B` has the same bits at every `r`.
    pub(crate) fn build_at(
        mol: &Molecule,
        prep: &PreparedBasis,
        aux: &str,
        r: &Residency,
    ) -> Result<Self, FerricError> {
        let dfbs = aux_prepared(mol, aux)?;
        let op = Operator::coulomb();
        let v2c = threeindex::coulomb_metric_2c(op, &dfbs)?;
        let linv = ferric_mo::metric::metric_inverse_sqrt(&v2c, op)?;
        drop(v2c);
        let nbas = prep.nbasis();
        let naux = dfbs.nbasis();
        let n2 = nbas * nbas;
        let b = Panels::build(naux, n2, RI_LABEL, r, |p0, mut b| {
            let p1 = p0 + b.nrows();
            // L⁻¹ is lower triangular: rows P < Q get nothing from Q.
            for q0 in (0..p1).step_by(DRESS_BLOCK) {
                let q1 = (q0 + DRESS_BLOCK).min(naux);
                let raw = threeindex::eri3_block(op, prep, &dfbs, q0, q1)?
                    .into_shape_with_order((q1 - q0, n2))
                    .map_err(|e| FerricError::General(format!("RI (Q|mn) block shape: {e}")))?;
                let lo = p0.max(q0);
                let lb = linv.slice(s![lo..p1, q0..q1]);
                let out = b.slice_mut(s![lo - p0.., ..]);
                row_grid(naux).par_gemm_rows(
                    (lo, MIN_FREE_EXTENT),
                    1.0,
                    &lb,
                    &raw.view(),
                    1.0,
                    out,
                );
            }
            Ok(())
        })?
        .into_store()
        .ok_or_else(|| FerricError::General("the RI tensor has no recomputed form".to_string()))?;
        Ok(RiTensor { b, nbas })
    }

    /// Auxiliary functions.
    pub fn naux(&self) -> usize {
        self.b.rows()
    }

    /// Orbital basis functions.
    pub fn nbas(&self) -> usize {
        self.nbas
    }

    /// A copy of `B` as `(naux, nbas²)`.
    pub fn to_dense(&self) -> Result<Array2<f64>, FerricError> {
        Array2::from_shape_vec((self.b.rows(), self.b.cols()), self.b.to_vec()?)
            .map_err(|e| FerricError::General(format!("RI tensor shape: {e}")))
    }

    /// The AO block `(mn|ls) = Σ_P B[P, mn] B[P, ls]`, row-major `nbas⁴`.
    pub fn reconstruct_ao_eri(&self) -> Result<Vec<f64>, FerricError> {
        let n2 = self.b.cols();
        let mut g = Array2::<f64>::zeros((n2, n2));
        let grid = row_grid(self.naux());
        self.b.for_each_panel(|p0, b| {
            for (lo, hi) in grid.within(p0, p0 + b.nrows()) {
                let b = b.slice(s![lo - p0..hi - p0, ..]);
                with_blas_threads(opt_in_blas_threads(), || gemm(1.0, &b.t(), &b, 1.0, &mut g));
            }
            Ok(())
        })?;
        Ok(g.into_raw_vec_and_offset().0)
    }

    /// A panel of `B` as `(rows nbas, nbas)`: row `(P, m)`, column `n`.
    fn rows<'b>(&self, b: ArrayView2<'b, f64>) -> Result<ArrayView2<'b, f64>, FerricError> {
        let shape = (b.nrows() * self.nbas, self.nbas);
        b.into_shape_with_order(shape)
            .map_err(|e| FerricError::General(format!("RI tensor panel shape: {e}")))
    }

    /// The blocks of rows `(P, m)`: those of [`row_grid`].
    fn orbital_rows(&self) -> Grid {
        Grid::new(self.naux() * self.nbas, RI_ROW_ALIGN * self.nbas)
    }

    /// `H[(P, m), b] = Σ_n B[P, m, n] C_r[n, b]`, `(naux nbas, n_r)`.
    pub(crate) fn right(&self, cr: ArrayView2<'_, f64>) -> Result<Array2<f64>, FerricError> {
        let n = self.nbas;
        let mut h = Array2::<f64>::zeros((self.naux() * n, cr.ncols()));
        self.b.for_each_panel(|p0, b| {
            let rows = self.rows(b)?;
            let mut out = h.slice_mut(s![p0 * n..p0 * n + rows.nrows(), ..]);
            with_blas_threads(opt_in_blas_threads(), || {
                self.orbital_rows()
                    .gemm_rows(p0 * n, 1.0, &rows, &cr, 0.0, &mut out)
            });
            Ok(())
        })?;
        Ok(h)
    }

    /// `(P|ab) = Σ_m C_l[m, a] H[(P, m), b]` from `H = `[`Self::right`],
    /// `(naux, n_l n_r)`, column `a n_r + b`. One GEMM per `P`, in parallel.
    pub(crate) fn left(&self, h: &Array2<f64>, cl: ArrayView2<'_, f64>) -> Array2<f64> {
        let (nbas, naux) = (self.nbas, self.naux());
        let nr = h.ncols();
        let nl = cl.ncols();
        let clt = cl.t().as_standard_layout().into_owned();
        let hs = h.as_slice().expect("H is standard layout by construction");
        let mut out = Array2::<f64>::zeros((naux, nl * nr));
        if nl * nr == 0 {
            return out;
        }
        out.as_slice_mut()
            .expect("fresh array is standard layout")
            .par_chunks_mut(nl * nr)
            .zip(hs.par_chunks(nbas * nr))
            .for_each(|(o, hp)| {
                let hp = ArrayView2::from_shape((nbas, nr), hp)
                    .expect("one H_P slab is (nbas, n_r) by construction");
                let r = clt.dot(&hp);
                for (d, s) in o.iter_mut().zip(r.iter()) {
                    *d = *s;
                }
            });
        out
    }

    /// `(P|ab) = Σ_mn C_l[m, a] C_r[n, b] B[P, mn]`, `(naux, n_l n_r)`.
    pub fn half(
        &self,
        cl: ArrayView2<'_, f64>,
        cr: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, FerricError> {
        let h = self.right(cr)?;
        Ok(self.left(&h, cl))
    }

    /// `J[D]_mn = Σ_P B[P, mn] Σ_ls B[P, ls] D_ls`.
    fn coulomb(&self, d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        let mut j = Array1::<f64>::zeros(self.b.cols());
        let dv: Array1<f64> = d.iter().copied().collect();
        self.b.for_each_panel(|p0, b| {
            self.add_coulomb((p0, b), &dv, &mut j);
            Ok(())
        })?;
        self.square(j)
    }

    /// `j += bᵀ (b d)` for the panel `b` of `B` from row `p0` and a flat density
    /// `d`, one block of [`row_grid`] after another.
    fn add_coulomb(
        &self,
        (p0, b): (usize, ArrayView2<'_, f64>),
        d: &Array1<f64>,
        j: &mut Array1<f64>,
    ) {
        for (lo, hi) in row_grid(self.naux()).within(p0, p0 + b.nrows()) {
            let b = b.slice(s![lo - p0..hi - p0, ..]);
            let fit = b.dot(d);
            general_mat_vec_mul(1.0, &b.t(), &fit, 1.0, j);
        }
    }

    fn square(&self, j: Array1<f64>) -> Result<Array2<f64>, FerricError> {
        j.into_shape_with_order((self.nbas, self.nbas))
            .map_err(|e| FerricError::General(format!("RI J shape: {e}")))
    }

    /// `k += Σ_P B_P D B_P` over the panel `b` of `B` from row `p0`, in blocks of
    /// `K_AUX_BLOCK` rows summed in order.
    fn add_exchange(
        &self,
        (p0, b): (usize, ArrayView2<'_, f64>),
        d: &Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<(), FerricError> {
        let n = self.nbas;
        let nrow = b.nrows();
        let rows = self.rows(b)?;
        // T[(P, m), l] = Σ_s B[P, m, s] D[s, l].
        let mut t = Array2::<f64>::zeros((nrow * n, n));
        with_blas_threads(opt_in_blas_threads(), || {
            self.orbital_rows()
                .gemm_rows(p0 * n, 1.0, &rows, &d.view(), 0.0, &mut t.view_mut())
        });
        let blocks: Vec<(usize, usize)> = (0..nrow)
            .step_by(K_AUX_BLOCK)
            .map(|p0| (p0, (p0 + K_AUX_BLOCK).min(nrow)))
            .collect();
        let parts: Vec<Array2<f64>> = blocks
            .par_iter()
            .map(|&(p0, p1)| {
                let mut k = Array2::<f64>::zeros((n, n));
                for p in p0..p1 {
                    let tp = t.slice(s![p * n..(p + 1) * n, ..]);
                    let bp = rows.slice(s![p * n..(p + 1) * n, ..]);
                    gemm(1.0, &tp, &bp, 1.0, &mut k);
                }
                k
            })
            .collect();
        for part in parts {
            *k += &part;
        }
        Ok(())
    }

    /// `J[D]`, `K[D]` for a general symmetric `D`:
    /// `K = Σ_P B_P D B_P` over fixed blocks of `K_AUX_BLOCK` auxiliary
    /// functions, summed in order (the oracle path of the orbital Hessian).
    pub fn jk(&self, d: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let n = self.nbas;
        let dv: Array1<f64> = d.iter().copied().collect();
        let mut j = Array1::<f64>::zeros(self.b.cols());
        let mut k = Array2::<f64>::zeros((n, n));
        // The panels start at multiples of `K_AUX_BLOCK` (`RI_ROW_ALIGN`), so
        // the blocks of K are the same at any panel width.
        self.b.for_each_panel(|p0, b| {
            self.add_coulomb((p0, b), &dv, &mut j);
            self.add_exchange((p0, b), d, &mut k)
        })?;
        Ok((self.square(j)?, k))
    }

    /// `J[D]`, `K[D]` for `D = X M Xᵀ`, `X` `(nbas, k)` and `M` `(k, k)`
    /// symmetric: `K_mn = Σ_{P j} G[P, m, j] H[P, n, j]` with
    /// `H = B X`, `G = H M`, as one GEMM over `(P, j)`.
    pub fn jk_factored(
        &self,
        x: ArrayView2<'_, f64>,
        m: ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let n = self.nbas;
        let kk = x.ncols();
        let d = x.dot(&m).dot(&x.t());
        let j = self.coulomb(&d)?;
        if kk == 0 {
            return Ok((j, Array2::zeros((n, n))));
        }
        let naux = self.naux();
        let h = self.right(x)?;
        let g = with_blas_threads(opt_in_blas_threads(), || h.dot(&m));
        let g = g.as_standard_layout().into_owned();
        // [(P, m), j] -> [m, (P, j)].
        let permute = |a: &Array2<f64>| {
            let a = a.as_slice().expect("standard layout");
            let mut out = Array2::<f64>::zeros((n, naux * kk));
            out.as_slice_mut()
                .expect("standard layout")
                .par_chunks_mut(naux * kk)
                .enumerate()
                .for_each(|(mu, row)| {
                    for p in 0..naux {
                        let src = &a[(p * n + mu) * kk..(p * n + mu + 1) * kk];
                        row[p * kk..(p + 1) * kk].copy_from_slice(src);
                    }
                });
            out
        };
        let gp = permute(&g);
        drop(g);
        let hp = permute(&h);
        drop(h);
        let k = with_blas_threads(opt_in_blas_threads(), || gp.dot(&hp.t()));
        Ok((j, k.as_standard_layout().into_owned()))
    }

    /// `(ab|cd) = Σ_P (P|ab) (P|cd)` from two half transforms, flat
    /// `[(a n_b + b) n_cd + (c n_d + d)]`.
    pub(crate) fn contract(x: &Array2<f64>, y: &Array2<f64>) -> Vec<f64> {
        let out = with_blas_threads(opt_in_blas_threads(), || x.t().dot(y));
        let out = out.as_standard_layout().into_owned();
        let (v, off) = out.into_raw_vec_and_offset();
        debug_assert_eq!(off.unwrap_or(0), 0);
        v
    }

    /// `(pu|vw)`, flat `[((p n_a + u) n_a + v) n_a + w]`, `p` over the
    /// columns of `c1`, `u, v, w` over those of `ca`.
    pub(crate) fn paaa(
        &self,
        c1: ArrayView2<'_, f64>,
        ca: ArrayView2<'_, f64>,
    ) -> Result<Vec<f64>, FerricError> {
        let h = self.right(ca)?;
        let pu = self.left(&h, c1);
        let vw = self.left(&h, ca);
        drop(h);
        Ok(Self::contract(&pu, &vw))
    }

    /// `(pq|vw)` flat `[((p n + q) n_a + v) n_a + w]` and `(pu|qv)` flat
    /// `[((p n_a + u) n + q) n_a + v]`, `p, q` over the `n` columns of `c`,
    /// `u, v, w` over those of `ca`.
    pub(crate) fn ppaa_papa(
        &self,
        c: ArrayView2<'_, f64>,
        ca: ArrayView2<'_, f64>,
    ) -> Result<(Vec<f64>, Vec<f64>), FerricError> {
        let ha = self.right(ca)?;
        let vw = self.left(&ha, ca);
        let pu = self.left(&ha, c);
        drop(ha);
        let papa = Self::contract(&pu, &pu);
        drop(pu);
        let pq = self.half(c, c)?;
        let ppaa = Self::contract(&pq, &vw);
        Ok((ppaa, papa))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_tensors::store::Tier;

    /// The fitted tensor has the same bits in panels of any height, on both
    /// tiers. Catches: one GEMM per panel, whose height follows the memory.
    #[test]
    fn the_fitted_tensor_does_not_follow_the_budget() {
        let mol = Molecule::parse_xyz("3\n\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let prep = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let whole = RiTensor::build(&mol, &prep, "cc-pvdz-ri").unwrap();
        assert!(whole.naux() > 2 * RI_ROW_ALIGN, "vacuous: too few pieces");
        let want = whole.to_dense().unwrap();
        for tier in [Tier::Memory, Tier::Disk] {
            for panel_rows in [RI_ROW_ALIGN, 2 * RI_ROW_ALIGN] {
                let r = Residency { tier, panel_rows };
                let got = RiTensor::build_at(&mol, &prep, "cc-pvdz-ri", &r).unwrap();
                let got = got.to_dense().unwrap();
                let same = got.iter().zip(&want);
                assert!(
                    same.into_iter().all(|(g, w)| g.to_bits() == w.to_bits()),
                    "{tier:?}, {panel_rows} rows: B moved a bit"
                );
            }
        }
    }

    /// A random symmetric-in-(m,n) tensor and orbitals: every GEMM route
    /// equals its explicit loops.
    fn toy(naux: usize, n: usize) -> RiTensor {
        let mut st = 7u64;
        let mut r = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 11) as f64) / (1u64 << 53) as f64 - 0.5
        };
        let mut b = Array2::<f64>::zeros((naux, n * n));
        for p in 0..naux {
            for m in 0..n {
                for k in 0..=m {
                    let v = r();
                    b[(p, m * n + k)] = v;
                    b[(p, k * n + m)] = v;
                }
            }
        }
        stored(&b, n, Residency::memory(naux))
    }

    fn stored(b: &Array2<f64>, nbas: usize, r: Residency) -> RiTensor {
        let mut store = PanelStore::new(b.nrows(), b.ncols(), RI_LABEL, &r).unwrap();
        store.write_rows(0, b.as_slice().unwrap()).unwrap();
        store.finish_writes().unwrap();
        RiTensor { b: store, nbas }
    }

    /// Every contraction in panels of `RI_ROW_ALIGN` rows: the bits do not
    /// depend on where the tensor lives, and are those of one panel.
    #[test]
    fn panelled_contractions_match_one_panel_on_both_tiers() {
        let (naux, n) = (2 * RI_ROW_ALIGN + 11, 7);
        let whole = toy(naux, n);
        let b = whole.to_dense().unwrap();
        let (c, ca, m) = (mat(n, 5, 3), mat(n, 3, 9), mat(3, 3, 1));
        let m = &m + &m.t();
        let all = |t: &RiTensor| {
            let mut v = t.paaa(c.view(), ca.view()).unwrap();
            let (x, y) = t.ppaa_papa(c.view(), ca.view()).unwrap();
            v.extend(x);
            v.extend(y);
            let d = ca.dot(&m).dot(&ca.t());
            for (j, k) in [
                t.jk(&d).unwrap(),
                t.jk_factored(ca.view(), m.view()).unwrap(),
            ] {
                v.extend(j.iter());
                v.extend(k.iter());
            }
            v.extend(t.reconstruct_ao_eri().unwrap());
            v
        };
        let want = all(&whole);
        let panel_rows = RI_ROW_ALIGN;
        let [mem, disk] = [Tier::Memory, Tier::Disk]
            .map(|tier| all(&stored(&b, n, Residency { tier, panel_rows })));
        assert!(mem
            .iter()
            .zip(&disk)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(want.iter().any(|x| x.abs() > 1e-1));
        assert!(mem
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    fn mat(r: usize, c: usize, seed: u64) -> Array2<f64> {
        Array2::from_shape_fn((r, c), |(i, j)| {
            (((i * 31 + j * 17) as u64 ^ seed) as f64 * 0.37).sin()
        })
    }

    fn maxdiff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn half_transforms_and_jk_match_explicit_loops() {
        let (naux, n) = (11, 7);
        let t = toy(naux, n);
        let eri = t.reconstruct_ao_eri().unwrap();
        let g = |m: usize, k: usize, l: usize, s: usize| eri[((m * n + k) * n + l) * n + s];
        let c = mat(n, 5, 3);
        let ca = mat(n, 3, 9);
        let paaa = t.paaa(c.view(), ca.view()).unwrap();
        let mut want = Vec::new();
        for p in 0..5 {
            for u in 0..3 {
                for v in 0..3 {
                    for w in 0..3 {
                        let mut acc = 0.0;
                        for m in 0..n {
                            for k in 0..n {
                                for l in 0..n {
                                    for s in 0..n {
                                        acc += c[(m, p)]
                                            * ca[(k, u)]
                                            * ca[(l, v)]
                                            * ca[(s, w)]
                                            * g(m, k, l, s);
                                    }
                                }
                            }
                        }
                        want.push(acc);
                    }
                }
            }
        }
        assert!(maxdiff(&paaa, &want) < 1e-12, "(pu|vw)");

        let (ppaa, papa) = t.ppaa_papa(c.view(), ca.view()).unwrap();
        let tr = |c4: [&Array2<f64>; 4], idx: [usize; 4]| {
            let mut acc = 0.0;
            for m in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        for s in 0..n {
                            acc += c4[0][(m, idx[0])]
                                * c4[1][(k, idx[1])]
                                * c4[2][(l, idx[2])]
                                * c4[3][(s, idx[3])]
                                * g(m, k, l, s);
                        }
                    }
                }
            }
            acc
        };
        for p in 0..5 {
            for q in 0..5 {
                for v in 0..3 {
                    for w in 0..3 {
                        let got = ppaa[((p * 5 + q) * 3 + v) * 3 + w];
                        let e = tr([&c, &c, &ca, &ca], [p, q, v, w]);
                        assert!((got - e).abs() < 1e-12, "(pq|vw)");
                        let got = papa[((p * 3 + v) * 5 + q) * 3 + w];
                        let e = tr([&c, &ca, &c, &ca], [p, v, q, w]);
                        assert!((got - e).abs() < 1e-12, "(pu|qv)");
                    }
                }
            }
        }

        // General and factored J/K against the reconstructed block.
        let x = mat(n, 3, 5);
        let m = {
            let a = mat(3, 3, 1);
            &a + &a.t()
        };
        let d = x.dot(&m).dot(&x.t());
        let (j, k) = t.jk(&d).unwrap();
        let (jf, kf) = t.jk_factored(x.view(), m.view()).unwrap();
        for a in 0..n {
            for b in 0..n {
                let (mut je, mut ke) = (0.0, 0.0);
                for l in 0..n {
                    for s in 0..n {
                        je += g(a, b, l, s) * d[(l, s)];
                        ke += g(a, l, b, s) * d[(l, s)];
                    }
                }
                for (got, e, what) in [
                    (j[(a, b)], je, "J"),
                    (k[(a, b)], ke, "K"),
                    (jf[(a, b)], je, "J factored"),
                    (kf[(a, b)], ke, "K factored"),
                ] {
                    assert!((got - e).abs() < 1e-12, "{what} {a} {b}: {got} vs {e}");
                }
            }
        }
    }

    #[test]
    fn aux_names_resolve_to_the_registry_primary_name() {
        assert_eq!(
            resolve_aux_name("DEF2-UNIVERSAL-JKFIT"),
            Ok("def2-universal-jkfit")
        );
        let orbital = basis::bundled("6-31g").unwrap();
        let kind = basis::acd::Kind::Accd;
        let set = basis::acd::generate(&orbital, &[1], kind, 1e-3, 7).unwrap();
        let name = basis::register_generated(set);
        assert_eq!(resolve_aux_name(&name), Ok(name.as_str()));
        let e = resolve_aux_name("no-such-aux").unwrap_err();
        assert!(e.contains("not a bundled basis set"), "{e}");
    }
}
