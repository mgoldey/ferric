//! The coupling between single and double amplitudes on the ragged pair blocks:
//! the three-external and three-internal integrals of local CCSD-type methods.
//!
//! For each ordered pair `(i, j)`, with the virtual weights `w` of its domain
//! `D` ([`PairBlock::virtual_weights`]) and `U = 2T − T̃`:
//!
//! ```text
//! X_ij[a,b] = Σ_c∈D (ac|jb) w_c t_ic − Σ_k t_ka (ki|jb),   R2 += X + Xᵀ
//! R1[i,c] += w_c Σ_ab (ac|jb) U_ij[a,b]
//! R1[k,a] −= Σ_b (ki|jb) U_ij[a,b]
//! ```
//!
//! The two directions are transposes of each other, so the linear equations
//! stay symmetric. `(ac|jb) = Σ_P B_ac^P B_jb^P` comes from the half factors of
//! the particle-particle ladder ([`PpSource`]) and is never formed; `(ki|jb)` is
//! one block per ordered pair.
//!
//! Derivation: `book/src/16-coupled-cluster/14-local-ccsd.md`.

use ferric_core::error::FerricError;
use ndarray::linalg::{general_mat_mul, general_mat_vec_mul};
use ndarray::{s, Array1, Array2, ArrayView2, ArrayViewMut2, Axis};
use rayon::prelude::*;

use crate::ladders::{HalfFactor, PpSource, PP_AUX_CHUNK};
use crate::lmp2_direct::PpBatch;
use crate::ragged::{PairBlock, Ragged};

/// `(ki|jb)` of a stored pair `(i, j)`, `k` over all occupieds and `b` over the
/// domain of the pair, `(no, n)`.
#[derive(Debug, Clone, Default)]
pub struct InternalBlocks {
    /// `(ki|jb)`.
    pub ij: Array2<f64>,
    /// `(kj|ib)`; empty for a diagonal pair.
    pub ji: Array2<f64>,
}

impl InternalBlocks {
    /// Elements of the blocks of a pair on `n` virtuals.
    pub fn elems(no: usize, n: usize, diagonal: bool) -> usize {
        let blocks = if diagonal { 1 } else { 2 };
        blocks * no.saturating_mul(n)
    }
}

/// The coupling of one system.
#[derive(Clone, Copy)]
pub struct SinglesCoupling<'a> {
    /// The pairs; rows and columns of a block are the same virtuals.
    pub rg: &'a Ragged,
    /// The half factors, which must hold `B_jb` too.
    pub pp: &'a PpSource<'a>,
    /// Per stored pair.
    pub internal: &'a [InternalBlocks],
    /// Virtual weights of each stored pair.
    pub weights: &'a [Vec<f64>],
    /// The run's memory budget (`None` auto-resolves), which the workers stay
    /// within.
    pub memory_budget_bytes: Option<usize>,
}

/// Bytes one worker of [`SinglesCoupling::apply`] holds for a pair of `n`
/// virtuals with `naux` aux functions, and its share of the singles residual.
pub fn singles_apply_bytes(naux: usize, n: usize, (no, nv): (usize, usize)) -> usize {
    let run = naux.min(PP_AUX_CHUNK);
    // B_ac; B_ia, B_jb and the intermediates of the two directions
    let factors = run.saturating_mul(n).saturating_mul(n + 5);
    let blocks = 3usize.saturating_mul(n).saturating_mul(n);
    let singles = 2 * (no + 1).saturating_mul(n.min(nv));
    factors
        .saturating_add(blocks)
        .saturating_add(singles)
        .saturating_mul(8)
}

/// The singles residual of one pair: `Σ_ab (ac|jb) U_ij` for the rows `i` and
/// `j`, and `−Σ_b (ki|jb) U_ij` for every row `k`, over the pair's domain.
struct PairSingles {
    i: Array1<f64>,
    j: Array1<f64>,
    internal: Array2<f64>,
}

impl SinglesCoupling<'_> {
    /// Add the coupling of `t1`, `(no, nv)`, into the stored blocks `r2`, and
    /// that of the stored blocks `t2` into `r1`. `r2` is not projected on the
    /// pattern.
    ///
    /// # Errors
    ///
    /// A source without `B_jb`, or a read of the fitted factors.
    pub fn apply(
        &self,
        (t1, t2): (&Array2<f64>, &[Array2<f64>]),
        r1: &mut Array2<f64>,
        r2: &mut [Array2<f64>],
    ) -> Result<(), FerricError> {
        if !self.pp.has_occupied_virtual() {
            return Err(FerricError::General(
                "singles coupling: the half factors hold no occupied-virtual rows".into(),
            ));
        }
        let (rg, shape) = (self.rg, t1.dim());
        let scratch = (0..rg.pairs.len())
            .map(|p| singles_apply_bytes(self.pp.aux_len(p), rg.pairs[p].da.len(), shape))
            .max()
            .unwrap_or(0);
        let mut singles: Vec<Option<PairSingles>> = rg.pairs.iter().map(|_| None).collect();
        let mut slots: Vec<_> = r2.iter_mut().zip(&mut singles).map(Some).collect();
        self.pp.for_each_batch(0..rg.pairs.len(), |pairs, batch| {
            let jobs: Vec<_> = pairs
                .into_iter()
                .filter_map(|p| Some((p, slots[p].take()?)))
                .collect();
            crate::pair_product::run_within(
                scratch,
                self.memory_budget_bytes,
                jobs,
                |(p, (out, to))| {
                    *to = Some(self.pair(p, batch, (t1, &t2[p]), out));
                },
            );
        })?;
        drop(slots);
        // in pair order, whatever the schedule was
        for (pb, one) in rg.pairs.iter().zip(singles.into_iter().flatten()) {
            for (x, &a) in pb.da.iter().enumerate() {
                r1[(pb.i, a)] += one.i[x];
                if pb.i != pb.j {
                    r1[(pb.j, a)] += one.j[x];
                }
            }
            for (x, &a) in pb.da.iter().enumerate() {
                let mut column = r1.column_mut(a);
                column -= &one.internal.column(x);
            }
        }
        Ok(())
    }

    /// Both directions for stored pair `p`: `X_ij + X_jiᵀ` into `out`.
    fn pair(
        &self,
        p: usize,
        batch: Option<&PpBatch<'_>>,
        (t1, t2): (&Array2<f64>, &Array2<f64>),
        out: &mut Array2<f64>,
    ) -> PairSingles {
        let pb = &self.rg.pairs[p];
        let (diagonal, weights) = (pb.i == pb.j, &self.weights[p]);
        let u = 2.0 * t2 - &t2.t();
        let row = |i: usize| -> Array1<f64> {
            pb.da
                .iter()
                .zip(weights)
                .map(|(&c, w)| w * t1[(i, c)])
                .collect()
        };
        let (t_i, t_j) = (row(pb.i), row(pb.j));
        let n = pb.da.len();
        let mut one = PairSingles {
            i: Array1::zeros(n),
            j: Array1::zeros(n),
            internal: Array2::zeros((t1.nrows(), n)),
        };
        // three external
        let factor = (self.pp.pair_factors(pb, p, batch)).expect("`apply` checked the source");
        let mut buffer = Vec::new();
        for first in (0..factor.naux).step_by(PP_AUX_CHUNK) {
            let width = PP_AUX_CHUNK.min(factor.naux - first);
            let b = factor.row.run((first, width), n, &mut buffer);
            let b = b
                .into_shape_with_order((n * width, n))
                .expect("gathered factors are contiguous");
            let b_i = factor.occupied_virtual(0, (first, width));
            let b_j = factor.occupied_virtual(1, (first, width));
            add_external((&b, &b_j), (&t_i, u.view()), out.view_mut(), &mut one.i);
            add_external(
                (&b, &b_i),
                (&t_j, u.t()),
                out.view_mut().reversed_axes(),
                &mut one.j,
            );
        }
        for (x, &w) in weights.iter().enumerate() {
            one.i[x] *= w;
            one.j[x] *= w;
        }
        // three internal
        let t_k = t1.select(Axis(1), &pb.da);
        let blocks = &self.internal[p];
        let (ij, ji) = match diagonal {
            true => (&blocks.ij, &blocks.ij),
            false => (&blocks.ij, &blocks.ji),
        };
        general_mat_mul(-1.0, &t_k.t(), ij, 1.0, out);
        general_mat_mul(-1.0, &ji.t(), &t_k, 1.0, out);
        general_mat_mul(1.0, ij, &u.t(), 1.0, &mut one.internal);
        if !diagonal {
            general_mat_mul(1.0, ji, &u, 1.0, &mut one.internal);
        }
        one
    }
}

/// One run of aux functions of one ordered pair: `out[a,b] += Σ_cP B_ac t_c
/// B_jb` and `r[c] += Σ_abP B_ac U[a,b] B_jb`. `b` is `B_ac^P`, `(a·P, c)`.
fn add_external(
    (b, b_jb): (&ArrayView2<'_, f64>, &Array2<f64>),
    (t, u): (&Array1<f64>, ArrayView2<'_, f64>),
    mut out: ArrayViewMut2<'_, f64>,
    r: &mut Array1<f64>,
) {
    let (n, width) = b_jb.dim();
    let tau = b
        .dot(t)
        .into_shape_with_order((n, width))
        .expect("n·width values");
    general_mat_mul(1.0, &tau, &b_jb.t(), 1.0, &mut out);
    let z = u.dot(b_jb);
    let z = z.as_standard_layout();
    let flat = z
        .to_shape(n * width)
        .expect("standard layout is contiguous");
    general_mat_vec_mul(1.0, &b.t(), &flat, 1.0, r);
}

/// `(ki|jb)` of every stored pair from whitened global factors: `boo`, `(naux,
/// no²)`, and `bov`, `(naux, no·nv)`.
pub fn internal_blocks_global(
    rg: &Ragged,
    boo: &Array2<f64>,
    bov: &Array2<f64>,
    (no, nv): (usize, usize),
) -> Vec<InternalBlocks> {
    let block = |pb: &PairBlock, i: usize, j: usize| {
        let columns: Vec<usize> = pb.da.iter().map(|&b| j * nv + b).collect();
        // (ki| = (ik|
        let row = boo.slice(s![.., i * no..(i + 1) * no]);
        let mut out = Array2::zeros((no, columns.len()));
        // in runs of aux functions, so the selected columns stay small
        for (row, bov) in row
            .axis_chunks_iter(Axis(0), 64)
            .zip(bov.axis_chunks_iter(Axis(0), 64))
        {
            general_mat_mul(1.0, &row.t(), &bov.select(Axis(1), &columns), 1.0, &mut out);
        }
        out
    };
    let of = |pb: &PairBlock| InternalBlocks {
        ij: block(pb, pb.i, pb.j),
        ji: match pb.i == pb.j {
            true => Array2::zeros((0, 0)),
            false => block(pb, pb.j, pb.i),
        },
    };
    rg.pairs.par_iter().map(of).collect()
}

/// The half factors one pair reads, and where its `B_jb` are.
struct PairFactors<'a> {
    row: HalfFactor<'a>,
    naux: usize,
    occupied: [OccupiedVirtual<'a>; 2],
}

/// `B_ib` of one occupied of a pair, `b` over the pair's domain.
enum OccupiedVirtual<'a> {
    /// Rows of the group's half factor.
    Rows(ArrayView2<'a, f64>, &'a [u32]),
    /// Columns `i·nv + b` of the whitened global factor.
    Columns(&'a Array2<f64>, usize, &'a [usize]),
}

impl PpSource<'_> {
    /// Whether the factors hold `B_ia` of each pair's occupieds.
    pub fn has_occupied_virtual(&self) -> bool {
        match self {
            PpSource::None => false,
            PpSource::GlobalWhitened { bov_t, .. } => bov_t.is_some(),
            PpSource::Fitted(f) => f.has_occupied_virtual(),
        }
    }

    /// The factors of stored pair `p`, `None` when the source does not hold
    /// them all.
    fn pair_factors<'b>(
        &'b self,
        pb: &'b PairBlock,
        p: usize,
        batch: Option<&'b PpBatch<'_>>,
    ) -> Option<PairFactors<'b>> {
        let ((row, _), naux) = self.half_factors(pb, p, batch)?;
        let occupied = match self {
            PpSource::None => return None,
            PpSource::GlobalWhitened { bov_t, nv, .. } => {
                let bov = (*bov_t)?;
                [pb.i, pb.j].map(|i| OccupiedVirtual::Columns(bov, i * nv, &pb.da))
            }
            PpSource::Fitted(f) => {
                let (i, j) = f.occupied_virtual_rows(p);
                let half = f.half_in(batch?, p).0;
                [i, j].map(|rows| OccupiedVirtual::Rows(half, rows))
            }
        };
        Some(PairFactors {
            row,
            naux,
            occupied,
        })
    }
}

impl PairFactors<'_> {
    /// `B_ib^P`, `(b, P)`, of the first or second occupied of the pair.
    fn occupied_virtual(&self, which: usize, (first, width): (usize, usize)) -> Array2<f64> {
        let run = first..first + width;
        match &self.occupied[which] {
            OccupiedVirtual::Rows(half, rows) => {
                let mut out = Array2::zeros((rows.len(), width));
                for (mut to, &r) in out.rows_mut().into_iter().zip(*rows) {
                    to.assign(&half.row(r as usize).slice(s![run.clone()]));
                }
                out
            }
            OccupiedVirtual::Columns(bov, start, domain) => {
                Array2::from_shape_fn((domain.len(), width), |(b, p)| {
                    bov[(first + p, start + domain[b])]
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ladders::test_system::{amplitudes, chain, noise, NO, NV};

    const NAUX: usize = PP_AUX_CHUNK + 9;

    /// The coupling against its definition on dense arrays, more than one run of
    /// aux functions long, and its two directions as transposes of each other.
    #[test]
    fn it_is_the_dense_sum_and_its_own_transpose() {
        let rg = chain();
        let t2 = amplitudes(&rg);
        let t1 = Array2::from_shape_fn((NO, NV), |(i, a)| noise((i * NV + a) as u64 + 5));
        let symmetric = |n: usize, seed: u64| {
            Array2::from_shape_fn((NAUX, n * n), |(p, x)| {
                let (r, c) = ((x / n).min(x % n), (x / n).max(x % n));
                noise(seed + (p * n * n + r * n + c) as u64)
            })
        };
        let (boo, bvv) = (symmetric(NO, 1), symmetric(NV, 1 << 20));
        let bov = Array2::from_shape_fn((NAUX, NO * NV), |(p, x)| {
            noise((1 << 30) + (p * NO * NV + x) as u64)
        });
        let weights: Vec<Vec<f64>> = (rg.pairs.iter().enumerate())
            .map(|(p, pb)| {
                let of = |&a: &usize| 0.5 + 0.5 * noise((p * NV + a) as u64);
                pb.da.iter().map(of).collect()
            })
            .collect();
        let pp = PpSource::GlobalWhitened {
            bvv_t: &bvv,
            nv: NV,
            bov_t: Some(&bov),
        };
        let coupling = SinglesCoupling {
            rg: &rg,
            pp: &pp,
            internal: &internal_blocks_global(&rg, &boo, &bov, (NO, NV)),
            weights: &weights,
            memory_budget_bytes: None,
        };
        let mut r1 = Array2::zeros((NO, NV));
        let mut r2: Vec<_> = t2.iter().map(|t| Array2::<f64>::zeros(t.dim())).collect();
        coupling.apply((&t1, &t2), &mut r1, &mut r2).unwrap();

        let g = |x: &Array2<f64>, r: usize, s: usize| x.column(r).dot(&bov.column(s));
        let mut worst = 0.0f64;
        for (p, pb) in rg.pairs.iter().enumerate() {
            let x = |i: usize, j: usize, a: usize, b: usize| -> f64 {
                let external = pb.da.iter().zip(&weights[p]);
                let external: f64 = external
                    .map(|(&c, w)| g(&bvv, a * NV + c, j * NV + b) * w * t1[(i, c)])
                    .sum();
                let internal = |k| t1[(k, a)] * g(&boo, k * NO + i, j * NV + b);
                external - (0..NO).map(internal).sum::<f64>()
            };
            for (r, &a) in pb.da.iter().enumerate().step_by(5) {
                for (c, &b) in pb.da.iter().enumerate().step_by(3) {
                    let want = x(pb.i, pb.j, a, b) + x(pb.j, pb.i, b, a);
                    worst = worst.max((r2[p][(r, c)] - want).abs());
                }
            }
        }
        assert!(worst < 1e-11, "{worst:e}");

        // <t1, 2 r1> = <2 T - T~, r2> over the ordered pairs
        let u: Vec<Array2<f64>> = t2.iter().map(|t| 2.0 * t - &t.t()).collect();
        let (left, right) = (2.0 * (&t1 * &r1).sum(), rg.dot(&u, &r2));
        assert!(right.abs() > 1.0, "{right}");
        assert!((left - right).abs() < 1e-10 * right.abs(), "{left} {right}");

        // factors without B_jb are refused
        let bare = PpSource::ladder_of(&bvv, NV);
        let refused = SinglesCoupling {
            pp: &bare,
            ..coupling
        };
        assert!(refused.apply((&t1, &t2), &mut r1, &mut r2).is_err());
    }
}
