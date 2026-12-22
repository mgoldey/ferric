//! Coulomb matrices of many densities from one pass over the RI-J tensor.
//!
//! The coupled-perturbed solves of the Hessian need `J[D1_x]` for every
//! coordinate `x` of a lockstep block at each iteration. [`DfJ::build`] streams
//! the whole `(P|μν)` tensor twice per density (two GEMVs); [`DfJ::build_many`]
//! streams it twice per BLOCK, with the densities as the columns of GEMMs of [`gemm_group`]:
//!
//! - pass 1: `d_P = Σ_k B_Pk W_k` for the weight columns `W` of all densities,
//! - the metric solve `c = V⁻¹ d` per column (the same Cholesky solve),
//! - pass 2: `J_k = Σ_P B_Pk c_P` for all densities, through the ordered column
//!   fold, so the sum order of every element is fixed by the chunk edges.
//!
//! Every f64 tier takes this path: in core, spilled or recomputed (the packed
//! lower triangle, streamed by block) and pair-screened (the kept pairs). The
//! f32 and device tiers build one density at a time, as does a single density,
//! so a one-density call is [`DfJ::build`] exactly.

use super::{chunk_width, packed_density_weights, pair_density_weights, scatter_pair_cols};
use super::{unpack_symmetric, DfJ};
use crate::fock::JBuilder;
use ferric_core::memory::plan::{sum_blocks, SumBlocks};
use ferric_core::memory::{choices, resolve_numeric_budget};
use ferric_core::FerricError;
use ferric_integrals::shell_pairs::packed_len;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use rayon::prelude::*;

/// Most densities per GEMM. MEASURED against one GEMM per pass (benzene at 114
/// and 264 functions, 36 densities, 4 threads, paired runs): 8 take 17 to 20%
/// longer, 16 8 to 12%, 32 3 to 7%, 48 the same.
const MAX_GROUP: usize = 48;

/// Bytes one density holds in a pass: its weight column, its accumulator row
/// and [`crate::reduce::MAX_FOLD_PARTIALS`] pass-2 partial rows (`cols` each)
/// plus `d_P` and `c_P` (`naux` each).
fn density_bytes(cols: usize, naux: usize) -> usize {
    ((2 + crate::reduce::MAX_FOLD_PARTIALS) * cols + 2 * naux) * std::mem::size_of::<f64>()
}

/// Densities per GEMM: [`MAX_GROUP`], or as many as the default reduction band
/// holds. Shape only. The densities are cut at multiples of this and each group
/// is a GEMM of its own, so a density's J comes from the same calls, bit for
/// bit, however many groups a pass holds.
fn gemm_group(cols: usize, naux: usize) -> usize {
    (crate::reduce::DEFAULT_BAND_BYTES / density_bytes(cols, naux).max(1)).clamp(1, MAX_GROUP)
}

/// How `n` densities are cut, for `cols` stored tensor columns and `naux`
/// auxiliary functions under `band_bytes`: GEMMs of `block` densities
/// ([`gemm_group`]), passes over the tensor of `outer`. A pure function of the
/// sizes and the budget, never of the thread count.
pub(super) fn lockstep_cut(n: usize, cols: usize, naux: usize, band_bytes: usize) -> SumBlocks {
    let group = gemm_group(cols, naux);
    SumBlocks::within(n, group, band_bytes, density_bytes(cols, naux))
}

/// Pass-2 partials held at once for `n` densities of `cols` columns.
fn lockstep_band(n: usize, cols: usize, band_bytes: usize) -> usize {
    let per_partial = (n * cols).max(1) * std::mem::size_of::<f64>();
    (band_bytes / per_partial).clamp(1, crate::reduce::MAX_FOLD_PARTIALS)
}

impl DfJ<'_> {
    /// The Coulomb matrices of every density of `ds`, in order: an f64 tensor
    /// of any tier in lockstep passes cut by [`lockstep_cut`], an f32 or device
    /// one (or a single density) by one [`DfJ::build`] per density. A budget
    /// that holds fewer densities than one GEMM takes narrows the GEMM, printed
    /// and recorded: the last digits then follow the budget.
    pub fn build_many(&mut self, ds: &[&Array2<f64>]) -> Result<Vec<Array2<f64>>, FerricError> {
        if ds.len() < 2 || !self.lockstep_supported() {
            return ds.iter().map(|d| self.build_one(d)).collect();
        }
        let band_bytes = crate::reduce::resolve_band_bytes(self.budget_bytes);
        let (cols, naux) = (self.stored_cols(), self.source.naux());
        let cut = lockstep_cut(ds.len(), cols, naux, band_bytes);
        if let Some(nominal) = cut.narrowed_from(ds.len(), gemm_group(cols, naux)) {
            choices::record_narrowed(
                "ri-j-densities",
                format!("{} densities per product", cut.block),
                resolve_numeric_budget(Some(self.budget_bytes)),
                format!("{nominal} do not fit"),
            );
        }
        self.build_in_passes(ds, cut, band_bytes)
    }

    fn build_in_passes(
        &mut self,
        ds: &[&Array2<f64>],
        cut: SumBlocks,
        band_bytes: usize,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let mut out = Vec::with_capacity(ds.len());
        for pass in ds.chunks(cut.outer.max(1)) {
            out.extend(self.build_lockstep(pass, cut.block.max(1), band_bytes)?);
        }
        Ok(out)
    }

    fn build_one(&mut self, d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        let mut j = Array2::<f64>::zeros(d.dim());
        self.build(d, &mut j)?;
        Ok(j)
    }

    /// Whether the tensor is an f64 tier the lockstep pass reads (the device
    /// path, when compiled in, keeps its one-density builds).
    pub(crate) fn lockstep_supported(&self) -> bool {
        if cfg!(feature = "gpu") || self.source.is_ri_j_f32() {
            return false;
        }
        self.source.pair_screened().is_some() || self.source.supports_packed_stream()
    }

    /// Stored columns per auxiliary row: the kept pairs, or the packed
    /// `n(n+1)/2`.
    fn stored_cols(&self) -> usize {
        let n = self.source.nao();
        match self.source.pair_screened() {
            Some((data, _)) => data.ncols(),
            None => packed_len(n),
        }
    }

    /// The weight columns `(cols, n)` of the densities for the stored columns.
    fn lockstep_weights(&self, ds: &[&Array2<f64>]) -> Array2<f64> {
        let mut w = Array2::<f64>::zeros((self.stored_cols(), ds.len()));
        for (i, d) in ds.iter().enumerate() {
            let col = match self.source.pair_screened() {
                Some((_, screen)) => pair_density_weights(d, screen.cols()),
                None => packed_density_weights(d, self.source.nao()),
            };
            w.column_mut(i).assign(&col);
        }
        w
    }

    /// Write one density's accumulator row into its full symmetric `j`.
    fn lockstep_scatter(&self, acc: &[f64], j: &mut Array2<f64>) {
        match self.source.pair_screened() {
            Some((_, screen)) => scatter_pair_cols(acc, screen.cols(), j),
            None => unpack_symmetric(acc, self.source.nao(), j),
        }
    }

    /// Run `f(p0, rows)` over the stored tensor's blocks of auxiliary rows.
    fn for_each_lockstep_block(
        &mut self,
        chunk: usize,
        mut f: impl FnMut(usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        if let Some((data, _)) = self.source.pair_screened() {
            return f(self.source.band().0, data);
        }
        self.source
            .for_each_packed_block(chunk, |blk| f(blk.p0, blk.data))
    }

    /// One lockstep pass over the densities `ds`, `group` to a GEMM.
    fn build_lockstep(
        &mut self,
        ds: &[&Array2<f64>],
        group: usize,
        band_bytes: usize,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        // No density: no pass and no collective (`ds` is the same on every
        // rank), and no reduction for a failure to ride.
        if ds.is_empty() {
            return Ok(Vec::new());
        }
        let w = self.lockstep_weights(ds);
        let pass1 = self.lockstep_pass1(&w, group);
        let c_p = self.lockstep_metric_solve(pass1, w.ncols())?;
        let cols = w.nrows();
        // Pass 2's outcome rides the first J reduction ([`DfJ::settle_j`]);
        // a rank whose pass 2 failed scatters zeros, and every rank returns
        // that reduction's error.
        let (acc, mut pass2) = match self.lockstep_pass2(&c_p, (cols, group), band_bytes) {
            Ok(acc) => (acc, Ok(())),
            Err(e) => (vec![0.0; ds.len() * cols], Err(e)),
        };
        let nbf = self.source.nao();
        acc.chunks(cols.max(1))
            .take(ds.len())
            .map(|row| {
                let mut j = Array2::<f64>::zeros((nbf, nbf));
                self.lockstep_scatter(row, &mut j);
                self.settle_j(std::mem::replace(&mut pass2, Ok(())), &mut j)?;
                Ok(j)
            })
            .collect()
    }

    /// Pass 1: `d_P = Σ_k B_Pk W_k`, `(naux, n)`, one GEMM per fixed aux chunk
    /// and group (disjoint slices, so no reduction and no thread dependence).
    fn lockstep_pass1(
        &mut self,
        w: &Array2<f64>,
        group: usize,
    ) -> Result<Array2<f64>, FerricError> {
        let chunk = chunk_width(self.source.nao());
        let mut d_p = Array2::<f64>::zeros((self.source.naux(), w.ncols()));
        self.for_each_lockstep_block(chunk, |p0, data| {
            let b = data.nrows();
            let parts: Vec<Array2<f64>> = (0..b.div_ceil(chunk))
                .into_par_iter()
                .map(|ci| {
                    let rows = data.slice(s![ci * chunk..((ci + 1) * chunk).min(b), ..]);
                    let mut part = Array2::zeros((rows.nrows(), w.ncols()));
                    for (lo, hi) in sum_blocks(group, 0, w.ncols()) {
                        let mut out = part.slice_mut(s![.., lo..hi]);
                        general_mat_mul(1.0, &rows, &w.slice(s![.., lo..hi]), 0.0, &mut out);
                    }
                    part
                })
                .collect();
            for (ci, part) in parts.iter().enumerate() {
                let q0 = p0 + ci * chunk;
                d_p.slice_mut(s![q0..q0 + part.nrows(), ..]).assign(part);
            }
            Ok(())
        })?;
        Ok(d_p)
    }

    /// `c = V⁻¹ d_P` per density column, after the cross-rank `d_P` sum.
    /// Pass 1's outcome (`pass1`, `ncols` columns) rides the first column's
    /// reduction ([`DfJ::settle_d_p`]), so every rank fails there with a
    /// rank whose pass 1 failed. The solves read reduced, rank-identical
    /// columns, so a failing solve fails on every rank alike.
    fn lockstep_metric_solve(
        &self,
        pass1: Result<Array2<f64>, FerricError>,
        ncols: usize,
    ) -> Result<Array2<f64>, FerricError> {
        let (mut d_p, mut local) = match pass1 {
            Ok(d_p) => (d_p, Ok(())),
            Err(e) => (Array2::zeros((self.source.naux(), ncols)), Err(e)),
        };
        for mut col in d_p.columns_mut() {
            let d = std::mem::replace(&mut local, Ok(())).map(|()| col.to_owned());
            let d = self.settle_d_p(d)?;
            col.assign(&self.solve_metric(&d)?);
        }
        Ok(d_p)
    }

    /// Pass 2: `acc_ik = Σ_P c_Pi B_Pk`, row-major `(n, cols)`, through the
    /// ordered column fold over the same fixed aux chunks and groups as pass 1.
    fn lockstep_pass2(
        &mut self,
        c_p: &Array2<f64>,
        (cols, group): (usize, usize),
        band_bytes: usize,
    ) -> Result<Vec<f64>, FerricError> {
        let n = c_p.ncols();
        let chunk = chunk_width(self.source.nao());
        let band = lockstep_band(n, cols, band_bytes);
        let mut acc = vec![0.0_f64; n * cols];
        let mut scratch = Vec::new();
        self.for_each_lockstep_block(chunk, |p0, data| {
            let b = data.nrows();
            crate::reduce::grouped_deterministic_fold_columns(
                &mut acc,
                b.div_ceil(chunk),
                band,
                &mut scratch,
                |ci, y| {
                    let (q0, q1) = (ci * chunk, ((ci + 1) * chunk).min(b));
                    let c_sub = c_p.slice(s![p0 + q0..p0 + q1, ..]);
                    let mut y = ArrayViewMut2::from_shape((n, cols), y).expect("n x cols partial");
                    let rows = data.slice(s![q0..q1, ..]);
                    for (lo, hi) in sum_blocks(group, 0, n) {
                        // beta = 0: `y`'s previous contents are not read.
                        let mut out = y.slice_mut(s![lo..hi, ..]);
                        general_mat_mul(
                            1.0,
                            &c_sub.slice(s![.., lo..hi]).t(),
                            &rows,
                            0.0,
                            &mut out,
                        );
                    }
                },
            );
            Ok(())
        })?;
        Ok(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_testkit::compare::max_abs;

    /// The cut reads the sizes and the budget only, takes whole groups within
    /// the budget, and narrows the group where not one fits. The default band
    /// holds a group at every size.
    #[test]
    fn lockstep_cut_is_charged_and_takes_whole_groups() {
        let (cols, naux) = (3403, 600);
        let per = density_bytes(cols, naux);
        assert_eq!(gemm_group(cols, naux), MAX_GROUP);
        let cut = lockstep_cut(2000, cols, naux, 512 << 20);
        assert_eq!(cut.block, MAX_GROUP);
        assert!(cut.outer > MAX_GROUP && cut.outer.is_multiple_of(MAX_GROUP));
        assert!(cut.outer * per <= 512 << 20 && (cut.outer + MAX_GROUP) * per > 512 << 20);
        assert_eq!(lockstep_cut(12, cols, naux, 512 << 20).outer, 12);
        let tight = lockstep_cut(12, cols, naux, 3 * per);
        assert_eq!((tight.block, tight.outer), (3, 3));
        assert_eq!(tight.narrowed_from(12, MAX_GROUP), Some(12));
        assert_eq!(lockstep_cut(12, cols, naux, 1).block, 1);
        for n in [50, 200, 400, 1000, 4000] {
            let (cols, naux) = (packed_len(n), 5 * n);
            let group = gemm_group(cols, naux);
            let cut = lockstep_cut(500, cols, naux, crate::reduce::DEFAULT_BAND_BYTES);
            assert_eq!(cut.block, group, "{n} functions: narrowed by default");
        }
        assert_eq!(
            lockstep_band(40, cols, 512 << 20),
            crate::reduce::MAX_FOLD_PARTIALS
        );
        assert_eq!(lockstep_band(40, cols, 1), 1);
    }

    /// A symmetric, unstructured density for slot `k`.
    fn density(n: usize, k: usize) -> Array2<f64> {
        let x = Array2::from_shape_fn((n, n), |(i, j)| {
            (((i * 7 + j * 3 + k * 11) % 17) as f64 - 8.0) / 9.0
        });
        &x + &x.t()
    }

    /// The groups a pass holds, which the budget sets, move no bit of any J,
    /// whatever number of densities the last group has. Fails when a pass is
    /// one GEMM, on the BLAS kernels whose column bits follow the GEMM's width
    /// (Haswell, which CI pins, is one).
    #[test]
    fn the_pass_width_moves_no_bit() {
        const BLOCK: usize = 8;
        use ferric_integrals::basis_bridge::PreparedBasis;
        use ferric_integrals::operator::Operator;
        let mol = ferric_testkit::molecules::water_xyz();
        let prep =
            |b: &str| PreparedBasis::new(&mol, &ferric_core::basis::bundled(b).unwrap()).unwrap();
        let (obs, aux) = (prep("def2-svp"), prep("def2-universal-jkfit"));
        let n = obs.nbasis();
        // No short mantissas: a density of few bits sums exactly in any order.
        let ds: Vec<Array2<f64>> = (0..3 * BLOCK)
            .map(|k| {
                Array2::from_shape_fn((n, n), |(i, j)| ((i * 7 + j * 3 + k) as f64 * 0.37).sin())
            })
            .collect();
        let refs: Vec<&Array2<f64>> = ds.iter().collect();
        let mut df = DfJ::new(Operator::coulomb(), &obs, &aux, 1 << 30).unwrap();
        let mut at = |count: usize, block: usize, outer: usize| -> Vec<u64> {
            let cut = SumBlocks { block, outer };
            let js = df.build_in_passes(&refs[..count], cut, 1 << 24).unwrap();
            js.iter().flatten().map(|x| x.to_bits()).collect()
        };
        for count in 2 * BLOCK..=3 * BLOCK {
            let whole = at(count, BLOCK, count);
            for groups in [1, 2] {
                let got = at(count, BLOCK, groups * BLOCK);
                assert!(got == whole, "{count} densities, {groups} groups to a pass");
            }
        }
    }

    /// `build_many` equals one `build` per density in core and on disk. The
    /// routes differ only in summation order: pass 1 (`cols` terms per `d_P`,
    /// whose error the metric solve amplifies by up to `cond(V)`, the metric's eigenvalue ratio) and pass 2 (`naux`
    /// terms per element). Bar: `(cols + naux)·ε·cond(V)·max|J|`.
    #[test]
    fn many_densities_equal_one_build_each() {
        use ferric_core::basis;
        use ferric_core::mol::Molecule;
        use ferric_integrals::basis_bridge::PreparedBasis;
        use ferric_integrals::operator::Operator;
        use ndarray_linalg::{EighInto, UPLO};
        let mol = Molecule::load_xyz(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/water.xyz"
        ))
        .unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let aux =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let (n, naux) = (obs.nbasis(), aux.nbasis());
        let op = Operator::coulomb();
        let (eigs, _) = ferric_integrals::threeindex::coulomb_metric_2c(op, &aux)
            .unwrap()
            .eigh_into(UPLO::Lower)
            .unwrap();
        let cond = eigs[naux - 1] / eigs[0];
        let ds: Vec<Array2<f64>> = (0..5).map(|k| density(n, k)).collect();
        let refs: Vec<&Array2<f64>> = ds.iter().collect();
        let mut tiers = Vec::new();
        for budget in [1usize << 30, n * n * 8 * 40] {
            let mut df = DfJ::new(op, &obs, &aux, budget).unwrap();
            assert!(df.lockstep_supported());
            tiers.push(df.source.is_packed_incore_for_test());
            let cols = df.stored_cols();
            let many = df.build_many(&refs).unwrap();
            for (k, d) in ds.iter().enumerate() {
                let one = df.build_one(d).unwrap();
                let diff = max_abs(&(&many[k] - &one));
                let bar = (cols + naux) as f64 * f64::EPSILON * cond * max_abs(&one);
                eprintln!(
                    "in-core {}: density {k}: {diff:.3e} (bar {bar:.3e})",
                    tiers.last().unwrap()
                );
                assert!(diff <= bar, "density {k}: {diff:.3e} > {bar:.3e}");
            }
        }
        assert_eq!(tiers, [true, false], "both tiers must be reached");
    }
}
