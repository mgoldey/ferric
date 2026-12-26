//! The local MP2 operator on amplitudes with `T_ji = T_ijᵀ`, at half the
//! operations of the general product in [`crate::ragged`].
//!
//! With symmetric Fock blocks the general operator is a half and its mirror:
//!
//! `Z_ij = T_ij F_vv − Σ_k T_ik F_kj`,  `(A T)_ij = Z_ij + (Z_ji)ᵀ`,
//!
//! because `(Z_ji)ᵀ = F_vv T_jiᵀ − Σ_k F_jk T_kiᵀ = F_vv T_ij − Σ_k F_ik T_kj`
//! uses `T_jiᵀ = T_ij`. One virtual product and one sum over `k` per ordered
//! pair, instead of two of each.
//!
//! The level shift `C` of a smooth cutoff ([`crate::cutoff`]) is on the diagonal:
//! each block adds its `C_ij ∘ T_ij` once, after the two halves.
//!
//! Nothing is assumed: [`MirrorPairs::of`] tests the system and the vectors a
//! solve starts from. The vectors, the pairs, their masks and their level shifts
//! must be symmetric to the last bit. The Fock blocks, products of rounded matrices, must be to 1e-12
//! of their largest element: this product reads `F_vv` and `F_oo` where the
//! general one also reads their transposes, so an asymmetry `D` moves `A T` by at
//! most `2 (|D_vv| + |D_oo|) |T|` and the energy only in second order. A pair and its mirror add the same
//! two numbers, so `A T` is mirror symmetric to the last bit, and with it the
//! iterates of a CG that starts from a symmetric right-hand side.
//!
//! # The sum over `k`
//!
//! As one gather per `(i, k, j)` the sum is short axpys, at a tenth of the speed
//! of the virtual products. Row `a` of `Σ_k T_ik F_kj` has the same operand for
//! every `j`: the rows `a` of the `T_ik`. So they are copied once per `(i, a)`
//! into a panel over the union of the virtuals of the pairs of `i`, and each `j`
//! is one matrix-vector product with column `j` of `F_oo`. Only the column index
//! is padded: a row holds the `k` that have `a`. One product per output row
//! (and no GEMM over all `j`) keeps a block's bits free of which other blocks
//! are made with it.

use crate::ragged::{apply_pattern, matvec_indexed, pair_index_of, PairBlock, Ragged};
use ferric_core::exec::{Exec, WorkerWidth};
use ndarray::linalg::{general_mat_mul, general_mat_vec_mul};
use ndarray::{s, Array2, ArrayView1, ArrayView2, ArrayViewMut1};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// A ragged system whose operator keeps mirror symmetry, and where each pair's
/// mirror is.
#[derive(Debug, Clone)]
pub struct MirrorPairs {
    /// Position of the pair `(j, i)` of each pair `(i, j)`.
    mirror: Box<[usize]>,
}

/// Whether `f` is symmetric to the rounding of the products that made it.
fn symmetric(f: &Array2<f64>) -> bool {
    let scale = f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let ok = |(x, y): (&f64, &f64)| (x - y).abs() <= 1e-12 * scale;
    f.is_square() && f.iter().zip(f.t().iter()).all(ok)
}

/// Whether `x` is, bit for bit, `y` transposed.
fn is_transpose(x: &Array2<f64>, y: &Array2<f64>) -> bool {
    x.dim() == (y.ncols(), y.nrows()) && x.iter().zip(y.t().iter()).all(|(x, y)| x == y)
}

/// Whether the blocks `p` and `q` keep the same elements with the same level
/// shifts, transposed.
fn mirrored(p: &PairBlock, q: &PairBlock) -> bool {
    let (na, nb) = (p.da.len(), p.db.len());
    let pat = || (0..na * nb).all(|k| p.pat[k] == q.pat[(k % nb) * na + k / nb]);
    p.da == q.db && p.db == q.da && pat() && p.denom.shift_is_transpose_of(&q.denom)
}

impl MirrorPairs {
    /// `Some` when the operator on `rg` keeps mirror symmetry and each vector of
    /// `given` has it to the last bit: every pair has its mirror with the
    /// transposed mask and level shift, on the same rank under a share, and `f_oo` and the
    /// virtual Fock blocks are symmetric to rounding.
    ///
    /// Under a share the ranks vote, and all get the same answer: a rank that
    /// halves reads `T_ki` of another rank's pair as `T_ikᵀ`, which only a
    /// symmetric product on that rank keeps true. Every rank must call this, in
    /// the same order, also one that owns no pair.
    pub fn of(rg: &Ragged, f_oo: &Array2<f64>, given: &[&[Array2<f64>]]) -> Option<Self> {
        let here = Self::of_system(rg, f_oo).filter(|m| given.iter().all(|x| m.holds_here(rg, x)));
        let all = rg.on_all_ranks(here.is_some(), "mirror symmetry of a pair solve");
        here.filter(|_| all)
    }

    /// The mirrors of `rg`, if this rank's blocks have the symmetry.
    fn of_system(rg: &Ragged, f_oo: &Array2<f64>) -> Option<Self> {
        if !symmetric(f_oo) {
            return None;
        }
        let index = pair_index_of(rg);
        let at = |pb: &PairBlock| index.get(&(pb.j, pb.i)).copied();
        let mirror: Box<[usize]> = rg.pairs.iter().map(at).collect::<Option<_>>()?;
        let ok = |p: usize| {
            let (q, pb) = (mirror[p], &rg.pairs[p]);
            if !rg.owns(p) || !rg.owns(q) {
                return rg.owns(p) == rg.owns(q);
            }
            q < p
                || mirrored(pb, &rg.pairs[q])
                    && symmetric(&pb.fvv_aa)
                    && (Arc::ptr_eq(&pb.fvv_aa, &pb.fvv_bb) || symmetric(&pb.fvv_bb))
        };
        let all = (0..mirror.len()).into_par_iter().all(ok);
        all.then_some(Self { mirror })
    }

    /// Whether the vector `x` over `rg` is mirror symmetric: `x_ji = x_ijᵀ` bit
    /// for bit, in the owned blocks of every rank (a vote, as in [`Self::of`]).
    pub fn holds(&self, rg: &Ragged, x: &[Array2<f64>]) -> bool {
        rg.on_all_ranks(self.holds_here(rg, x), "mirror symmetry of a pair vector")
    }

    fn holds_here(&self, rg: &Ragged, x: &[Array2<f64>]) -> bool {
        (0..self.mirror.len()).into_par_iter().all(|p| {
            let q = self.mirror[p];
            q < p || !rg.owns(p) || is_transpose(&x[p], &x[q])
        })
    }

    /// [`Self::matvec_from`] over every pair.
    pub fn matvec(
        &self,
        rg: &Ragged,
        product: (&Array2<f64>, &[bool]),
        t: &[Array2<f64>],
        flops: &mut u64,
    ) -> Vec<Array2<f64>> {
        let mut out = vec![Array2::zeros((0, 0)); rg.pairs.len()];
        self.matvec_from(rg, product, t, 0, &mut out, flops);
        out
    }

    /// The blocks `first..first + out.len()` of `P A t` for a mirror-symmetric
    /// `t`, equal to [`crate::ragged::matvec_indexed_from`] to rounding. The
    /// blocks flagged in `sparse` take the sparse virtual product (empty: none).
    ///
    /// A pair whose mirror is outside the range makes the half product of the
    /// mirror too, in one block of scratch, so the bits do not depend on the
    /// range.
    pub fn matvec_from(
        &self,
        rg: &Ragged,
        (f_oo, sparse): (&Array2<f64>, &[bool]),
        t: &[Array2<f64>],
        first: usize,
        out: &mut [Array2<f64>],
        flops: &mut u64,
    ) {
        let half = Half {
            rg,
            f_oo,
            sparse,
            t,
        };
        let done = AtomicU64::new(0);
        let count = |fl: u64| {
            done.fetch_add(fl, Ordering::Relaxed);
        };
        let range = first..first + out.len();
        let mut own: BTreeMap<usize, Vec<(usize, &mut Array2<f64>)>> = BTreeMap::new();
        for (p, z) in range.clone().zip(out.iter_mut()) {
            if rg.owns(p) {
                own.entry(rg.pairs[p].i).or_default().push((p, z));
            } else {
                // another rank's output block
                *z = Array2::zeros((0, 0));
            }
        }
        let blocks: Vec<_> = own.values_mut().flatten().collect();
        Exec::kernel().tiles_into(blocks, |(p, z)| count(half.virtuals(*p, z)));
        let rows: Vec<_> = own.into_iter().collect();
        let one = rows.iter().map(|&(i, _)| half.occupied_bytes(i)).max();
        run(one.unwrap_or(0), rows, |(i, mut z)| {
            count(half.occupied(i, &mut z));
        });
        let close = |p: usize, z: &mut Array2<f64>| {
            let pb = &rg.pairs[p];
            pb.denom.add_shift(&t[p], z);
            apply_pattern(z, &pb.pat, pb.db.len());
        };
        // a mirror outside the range is one more block for its worker
        let parted = |p: &usize| rg.owns(*p) && !range.contains(&self.mirror[*p]);
        let one = range.clone().filter(parted).map(|p| half.mirror_bytes(p));
        let one = one.max().unwrap_or(0);
        run(
            one,
            self.jobs(rg, first, out),
            |(p, z, other)| match other {
                Some(o) => {
                    add_mirror(z, o);
                    close(p, z);
                    o.assign(&z.t());
                }
                None if self.mirror[p] == p => {
                    add_own_mirror(z);
                    close(p, z);
                }
                None => {
                    let (q, mut o) = (self.mirror[p], Array2::zeros((0, 0)));
                    count(half.virtuals(q, &mut o));
                    count(half.occupied(rg.pairs[q].i, &mut [(q, &mut o)]));
                    add_mirror(z, &o);
                    close(p, z);
                }
            },
        );
        *flops += done.into_inner();
    }

    /// Heap bytes this holds.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&*self.mirror)
    }

    /// The owned blocks of the range from `first` on, a pair with its mirror
    /// where the range holds both.
    fn jobs<'a>(&self, rg: &Ragged, first: usize, out: &'a mut [Array2<f64>]) -> Vec<Job<'a>> {
        let range = first..first + out.len();
        let mut slots: Vec<Option<&mut Array2<f64>>> = out.iter_mut().map(Some).collect();
        let mut jobs = Vec::with_capacity(slots.len());
        for p in range.clone().filter(|&p| rg.owns(p)) {
            let Some(z) = slots[p - first].take() else {
                continue; // went with its mirror
            };
            let q = self.mirror[p];
            let other = match q != p && range.contains(&q) {
                true => slots[q - first].take(),
                false => None,
            };
            jobs.push((p, z, other));
        }
        jobs
    }
}

/// `P A t`: the halved product where the system has one (`half`, with the blocks
/// of the sparse virtual product) and `t` is mirror symmetric to the last bit,
/// else [`matvec_indexed`].
pub(crate) fn matvec_of_any(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    half: Option<(&MirrorPairs, &[bool])>,
    t: &[Array2<f64>],
    flops: &mut u64,
) -> Vec<Array2<f64>> {
    match half.filter(|(m, _)| m.holds(rg, t)) {
        Some((half, sparse)) => half.matvec(rg, (f_oo, sparse), t, flops),
        None => matvec_indexed(rg, f_oo, t, flops),
    }
}

/// Run `body` over `jobs` whose workers each hold `scratch` bytes: charged, and
/// on no more workers than the budget holds. Every job owns its output.
fn run<J: Send>(scratch: usize, jobs: Vec<J>, body: impl Fn(J) + Sync + Send) {
    const WHAT: &str = "scratch of a pair product";
    let width = WorkerWidth::beside_live(scratch, 0, None);
    let _charge = width.charge_soft(WHAT, jobs.len());
    width.for_each_tile(WHAT, jobs, body);
}

/// Block `p`, its half product and that of its mirror where it has a slot.
type Job<'a> = (usize, &'a mut Array2<f64>, Option<&'a mut Array2<f64>>);

/// `z += oᵀ`, by tiles that stay in the cache.
fn add_mirror(z: &mut Array2<f64>, o: &Array2<f64>) {
    const TILE: usize = 32;
    let (na, nb) = z.dim();
    for r in (0..na).step_by(TILE) {
        for c in (0..nb).step_by(TILE) {
            let (r1, c1) = ((r + TILE).min(na), (c + TILE).min(nb));
            let mut to = z.slice_mut(s![r..r1, c..c1]);
            to += &o.slice(s![c..c1, r..r1]).t();
        }
    }
}

/// `z += zᵀ` in place.
fn add_own_mirror(z: &mut Array2<f64>) {
    for r in 0..z.nrows() {
        for c in 0..=r {
            let sum = z[(r, c)] + z[(c, r)];
            z[(r, c)] = sum;
            z[(c, r)] = sum;
        }
    }
}

/// The two terms of the half products `Z_ij`, none projected on the pattern.
struct Half<'a> {
    rg: &'a Ragged,
    f_oo: &'a Array2<f64>,
    /// The blocks on the sparse virtual product; empty: none.
    sparse: &'a [bool],
    t: &'a [Array2<f64>],
}

impl Half<'_> {
    /// `z = T_ij F_vv` of block `p`. Returns the multiply-adds.
    fn virtuals(&self, p: usize, z: &mut Array2<f64>) -> u64 {
        let sparse = self.sparse.get(p).is_some_and(|&on| on);
        times_fvv(&self.rg.pairs[p], &self.t[p], sparse, z)
    }

    /// The place of each virtual in the union of the domains of the pairs
    /// `(i, k)`, `usize::MAX` outside it, and the size of the union.
    fn union(&self, i: usize) -> (Vec<usize>, usize) {
        let mut at = vec![usize::MAX; self.f_vv_len(i)];
        for q in self.sources(i) {
            for &b in &self.rg.pairs[q].db {
                at[b] = 0;
            }
        }
        let mut n = 0;
        for x in at.iter_mut().filter(|x| **x == 0) {
            *x = n;
            n += 1;
        }
        (at, n)
    }

    /// The pairs `(i, k)`.
    fn sources(&self, i: usize) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.rg.with_first(i).iter().map(|r| r.p)
    }

    /// Virtual orbitals (0 when `i` has no pair).
    fn f_vv_len(&self, i: usize) -> usize {
        let first = self.sources(i).next();
        first.map_or(0, |q| self.rg.pairs[q].pos_da.len())
    }

    /// Bytes [`Self::occupied`] allocates for `i`.
    fn occupied_bytes(&self, i: usize) -> usize {
        let (at, n) = self.union(i);
        let k = self.sources(i).len();
        8 * (at.len() + (k + 1) * n + 2 * k)
    }

    /// `z −= Σ_k T_ik F_kj` for the blocks `out` of pairs `(i, j)` of one `i` (see
    /// the module docs). Each block's bits are the same whatever else `out`
    /// holds. Returns the multiply-adds.
    fn occupied(&self, i: usize, out: &mut [(usize, &mut Array2<f64>)]) -> u64 {
        let (at, n) = self.union(i);
        let sources: Vec<usize> = self.sources(i).collect();
        let mut panel = vec![0.0; sources.len() * n];
        let mut row = vec![0.0; n];
        let mut coeff = vec![0.0; sources.len()];
        let mut with_a = Vec::with_capacity(sources.len());
        let has = |p: usize, a: usize| self.rg.pairs[p].pos_da[a] != usize::MAX;
        let mut fl = 0;
        for a in 0..at.len() {
            if !out.iter().any(|&(p, _)| has(p, a)) {
                continue;
            }
            with_a.clear();
            with_a.extend(sources.iter().copied().filter(|&q| has(q, a)));
            let nk = with_a.len();
            if nk == 0 {
                continue;
            }
            panel[..nk * n].fill(0.0);
            for (&q, to) in with_a.iter().zip(panel.chunks_exact_mut(n)) {
                let qb = &self.rg.pairs[q];
                for (&b, &x) in qb.db.iter().zip(self.t[q].row(qb.pos_da[a])) {
                    to[at[b]] = x;
                }
            }
            let panel = ArrayView2::from_shape((nk, n), &panel[..nk * n]).expect("the panel");
            for (p, z) in out.iter_mut().filter(|(p, _)| has(*p, a)) {
                let pb = &self.rg.pairs[*p];
                for (c, &q) in coeff.iter_mut().zip(&with_a) {
                    *c = -self.f_oo[(self.rg.pairs[q].j, pb.j)];
                }
                let coeff = ArrayView1::from(&coeff[..nk]);
                let mut sum = ArrayViewMut1::from(&mut row[..]);
                general_mat_vec_mul(1.0, &panel.t(), &coeff, 0.0, &mut sum);
                for (&b, z) in pb.db.iter().zip(z.row_mut(pb.pos_da[a])) {
                    if at[b] != usize::MAX {
                        *z += row[at[b]];
                    }
                }
                fl += (nk * n) as u64;
            }
        }
        fl
    }

    /// Bytes the mirror `(j, i)` of block `p` takes when it is made on its own.
    fn mirror_bytes(&self, p: usize) -> usize {
        let pb = &self.rg.pairs[p];
        8 * pb.da.len() * pb.db.len() + self.occupied_bytes(pb.j)
    }
}

/// `z = t F_vv` of block `pb`: one GEMM, or for a `sparse` block a row of `F_vv`
/// per retained element of `t`. Returns the multiply-adds.
fn times_fvv(pb: &PairBlock, t: &Array2<f64>, sparse: bool, z: &mut Array2<f64>) -> u64 {
    let (na, nb) = (pb.da.len(), pb.db.len());
    if z.dim() != (na, nb) {
        *z = Array2::zeros((na, nb));
    }
    if !sparse {
        general_mat_mul(1.0, t, &*pb.fvv_bb, 0.0, z);
        return (na * nb * nb) as u64;
    }
    z.fill(0.0);
    let mut kept = 0;
    for ((k, _), v) in pb.pat.iter().enumerate().zip(t).filter(|((_, &on), _)| on) {
        z.row_mut(k / nb).scaled_add(*v, &pb.fvv_bb.row(k % nb));
        kept += 1;
    }
    (kept * nb) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
    use crate::ragged::tests::coupled_system_under;
    use crate::ragged::{
        matvec_indexed_from, solve_ragged_into, solve_ragged_rhs, solve_ragged_stored_steered,
        HalvedPlan, MatvecPlan, RaggedShare, SolvePlan,
    };
    use ferric_core::parallel::ParallelContext;
    use ferric_tensors::store::Tier;

    /// 25 pairs in the order (i, j) of two nested loops, so a pair and its
    /// mirror are up to 16 blocks apart, and mirror-symmetric amplitudes.
    /// Under a smooth cutoff some of its elements have a level shift.
    fn system() -> (Ragged, Array2<f64>, Vec<Array2<f64>>) {
        system_under(SWITCH_RATIO_DEFAULT)
    }

    fn system_under(ratio: f64) -> (Ragged, Array2<f64>, Vec<Array2<f64>>) {
        let cut = Cutoff { eps: 1e-3, ratio };
        let (rg, f_oo) = coupled_system_under(&[-1.4, -1.2, -1.0, -0.8, -0.6], cut);
        assert_eq!(in_window(&rg) > 0, cut.is_smooth());
        let t = rg
            .pairs
            .iter()
            .map(|pb| pb.denom.divide(&pb.j_blk))
            .collect();
        (rg, f_oo, t)
    }

    /// Elements with a level shift.
    fn in_window(rg: &Ragged) -> usize {
        rg.pairs.iter().map(|pb| pb.denom.shift.len()).sum()
    }

    fn halved(rg: &Ragged, f_oo: &Array2<f64>, x: &[&[Array2<f64>]]) -> Option<MirrorPairs> {
        MirrorPairs::of(rg, f_oo, x)
    }

    /// Operations of one halved product of `t`.
    fn cost(rg: &Ragged, f_oo: &Array2<f64>, t: &[Array2<f64>]) -> u64 {
        let m = halved(rg, f_oo, &[t]).expect("symmetric amplitudes");
        let mut fl = 0;
        m.matvec_from(rg, (f_oo, &[]), t, 0, &mut blank(rg.pairs.len()), &mut fl);
        fl
    }

    fn bits(x: &[Array2<f64>]) -> Vec<u64> {
        x.iter().flatten().map(|v| v.to_bits()).collect()
    }

    fn worst(x: &[Array2<f64>], y: &[Array2<f64>]) -> f64 {
        assert!(x.iter().zip(y).all(|(x, y)| x.dim() == y.dim()));
        let d = x.iter().flatten().zip(y.iter().flatten());
        d.fold(0.0, |m, (x, y)| m.max((x - y).abs()))
    }

    fn blank(n: usize) -> Vec<Array2<f64>> {
        vec![Array2::zeros((0, 0)); n]
    }

    /// The halved product is the general one to rounding at half its
    /// operations, dense and sparse, its result is mirror symmetric to the bit,
    /// and no range moves a bit: a pair and its mirror in different ranges give
    /// what they give together.
    #[test]
    fn half_and_mirror_is_the_general_product_in_any_range() {
        for ratio in [1.0, SWITCH_RATIO_DEFAULT] {
            half_and_mirror_is_the_general_product_under(ratio);
        }
    }

    fn half_and_mirror_is_the_general_product_under(ratio: f64) {
        let (rg, f_oo, t) = system_under(ratio);
        println!("ratio {ratio}: {} elements in the window", in_window(&rg));
        let n = rg.pairs.len();
        let m = halved(&rg, &f_oo, &[&t]).expect("a symmetric system");
        let mut all = 0;
        let want = matvec_indexed(&rg, &f_oo, &t, &mut all);
        let scale = want.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
        let kept = |pb: &PairBlock| pb.pat.iter().filter(|&&on| on).count();
        let mut rho: Vec<f64> = rg
            .pairs
            .iter()
            .map(|pb| kept(pb) as f64 / pb.pat.len() as f64)
            .collect();
        rho.sort_by(f64::total_cmp);
        let flags = HalvedPlan::new(&rg, m.clone(), rho[n / 2]);
        let sparse = flags.fvv_sparse();
        let ns = sparse.iter().filter(|&&on| on).count();
        assert!(0 < ns && ns < n, "vacuous: {ns} of {n} blocks sparse");
        for flags in [&[][..], sparse] {
            let run = |width: usize| {
                let (mut out, mut fl) = (blank(n), 0);
                for first in (0..n).step_by(width) {
                    let end = (first + width).min(n);
                    m.matvec_from(
                        &rg,
                        (&f_oo, flags),
                        &t,
                        first,
                        &mut out[first..end],
                        &mut fl,
                    );
                }
                (out, fl)
            };
            let (whole, fl) = run(n);
            let off = worst(&whole, &want);
            println!("half and mirror against the general product: {off:.1e} of {scale:.1e}");
            assert!(off < 1e-15 * 8.0 * scale.max(1.0), "{off:.2e}");
            assert!(m
                .mirror
                .iter()
                .enumerate()
                .all(|(p, &q)| whole[p] == whole[q].t()));
            if flags.is_empty() {
                // half, but for the padding of the sum over k
                assert!(10 * fl < 6 * all, "{fl} of {all} operations");
            }
            for width in [1, 3, 7] {
                assert_eq!(
                    bits(&run(width).0),
                    bits(&whole),
                    "{width} blocks at a time"
                );
            }
        }
    }

    /// The solve takes the halved product, and vectors on disk in panels of one
    /// block, which part every pair from its mirror, give the bits of vectors in
    /// memory. The solution is that of the general product.
    #[test]
    fn the_solve_halves_its_product_and_keeps_its_bits_on_disk() {
        let (rg, f_oo, _) = system();
        let run = |budget| {
            let run = solve_ragged_stored_steered(&rg, &f_oo, 1e-12, 200, budget, 0.0, |_| None);
            run.unwrap().solve
        };
        let held = run(usize::MAX);
        assert_eq!(held.flops_per_matvec, cost(&rg, &f_oo, &held.t));
        let moved = run(0);
        assert!(
            moved.flops_per_matvec > held.flops_per_matvec,
            "vacuous: no pair parted"
        );
        assert_eq!(bits(&moved.t), bits(&held.t));
        assert_eq!(moved.trace.alphas, held.trace.alphas);
        let old = solve_ragged_into(&rg, 1e-12, 200, Tier::Memory, |p, k, out, fl| {
            matvec_indexed_from(&rg, &f_oo, p, k, out, fl)
        });
        let off = worst(&old.unwrap().t, &held.t);
        println!("solutions of the two products: {off:.1e}");
        assert!(off < 1e-13, "{off:.2e}");
    }

    /// Without the symmetry the solve is the general one, bit for bit: a
    /// right-hand side that differs from its mirror in the last bit of one
    /// element, or weights that do.
    #[test]
    fn one_unsymmetric_bit_keeps_the_general_product() {
        let (rg, f_oo, _) = system();
        let mut rhs: Vec<_> = rg.pairs.iter().map(|pb| -&pb.j_blk).collect();
        assert!(halved(&rg, &f_oo, &[&rhs]).is_some());
        let p = rg
            .pairs
            .iter()
            .position(|pb| (pb.i, pb.j) == (1, 3))
            .unwrap();
        let x = &mut rhs[p][(0, 1)];
        assert!(*x != 0.0);
        *x = f64::from_bits(x.to_bits() + 1);
        assert!(halved(&rg, &f_oo, &[&rhs]).is_none());
        let one: Vec<_> = rg.pairs.iter().map(|pb| -&pb.j_blk).collect();
        assert!(halved(&rg, &f_oo, &[&one, &rhs]).is_none());
        // far from symmetric: the halved product would be another operator
        rhs[p] *= 3.0;
        let got = solve_ragged_rhs(&rg, &f_oo, &rhs, 1e-12, 200);
        let mut shifted = rg.clone();
        for (pb, b) in shifted.pairs.iter_mut().zip(&rhs) {
            pb.j_blk = -b;
        }
        let want = solve_ragged_into(&shifted, 1e-12, 200, Tier::Memory, |t, k, out, fl| {
            matvec_indexed_from(&shifted, &f_oo, t, k, out, fl)
        });
        assert_eq!(bits(&got.t), bits(&want.unwrap().t));
    }

    /// One product after a halved solve (the Hylleraas energy's, and the Fock
    /// term of dRPA) is halved for symmetric amplitudes, on the blocks' own Fvv
    /// mode, and the general one, bit for bit, for any others.
    #[test]
    fn a_product_after_the_solve_is_halved_for_symmetric_amplitudes_only() {
        let (rg, f_oo, mut t) = system();
        let general = MatvecPlan::General(SolvePlan::with_fvv_threshold(&rg, &f_oo, 1.5));
        for rho in [0.0, 1.5] {
            let m = MirrorPairs::of(&rg, &f_oo, &[]).unwrap();
            let plan = MatvecPlan::Halved(HalvedPlan::new(&rg, m, rho));
            let (mut half, mut all) = (0, 0);
            let got = plan.apply(&rg, &f_oo, &t, &mut half);
            let want = match rho > 1.0 {
                true => general.apply(&rg, &f_oo, &t, &mut all),
                false => matvec_indexed(&rg, &f_oo, &t, &mut all),
            };
            assert!(10 * half < 7 * all, "{half} of {all} operations");
            let off = worst(&got, &want);
            println!("Fvv threshold {rho}: {off:.1e}");
            assert!(off < 1e-14, "{off:.2e}");
        }
        let m = MirrorPairs::of(&rg, &f_oo, &[]).unwrap();
        let x = t[1].iter_mut().find(|x| **x != 0.0).unwrap();
        *x = f64::from_bits(x.to_bits() + 1);
        let want = matvec_indexed(&rg, &f_oo, &t, &mut 0);
        for half in [Some((&m, &[][..])), None] {
            let got = matvec_of_any(&rg, &f_oo, half, &t, &mut 0);
            assert_eq!(bits(&got), bits(&want));
        }
    }

    /// The most the test of the Fock blocks lets through: antisymmetric parts of
    /// 1e-12 of the largest element move the halved product by no more than
    /// `2 (|D_vv| + |D_oo|) |T|`, and the energy at rounding level.
    #[test]
    fn an_admitted_fock_asymmetry_stays_within_its_bound() {
        let (mut rg, mut f_oo, t) = system();
        // an antisymmetric part whose two halves differ by 0.9e-12 of the largest
        let skew = |f: &mut Array2<f64>| -> f64 {
            let d = 0.45e-12 * f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let sign = |r: usize, c: usize| (r < c) as i32 - (r > c) as i32;
            f.indexed_iter_mut()
                .for_each(|((r, c), x)| *x += d * f64::from(sign(r, c)));
            2.0 * d * f.nrows() as f64 // |D| of f - f^T is below this
        };
        let mut bound = skew(&mut f_oo);
        let mut worst_vv = 0.0f64;
        for pb in &mut rg.pairs {
            for f in [&mut pb.fvv_aa, &mut pb.fvv_bb] {
                worst_vv = worst_vv.max(skew(Arc::make_mut(f)));
            }
        }
        bound = 2.0 * (bound + worst_vv);
        let m = MirrorPairs::of(&rg, &f_oo, &[&t]).expect("within the test");
        let half = m.matvec(&rg, (&f_oo, &[]), &t, &mut 0);
        let all = matvec_indexed(&rg, &f_oo, &t, &mut 0);
        let diff: Vec<_> = half.iter().zip(&all).map(|(a, b)| a - b).collect();
        let (off, size) = (rg.dot(&diff, &diff).sqrt(), rg.dot(&t, &t).sqrt());
        let energy = rg.dot(&t, &diff);
        println!(
            "product {:.1e} of {:.1e}, energy {energy:.1e}",
            off / size,
            bound
        );
        assert!(1e-14 * size < off && off < bound * size, "{off:.1e}");
        assert!(energy.abs() < 1e-3 * off * size, "{energy:.1e}");
    }

    /// A system the symmetry does not hold on: an unsymmetric `f_oo`, a pair
    /// without its mirror, a mask that is not the mirror's.
    #[test]
    fn an_unsymmetric_system_is_not_halved() {
        let (rg, f_oo, _) = system();
        let refused = |rg: &Ragged, f: &Array2<f64>| halved(rg, f, &[]).is_none();
        assert!(!refused(&rg, &f_oo));
        let mut skew = f_oo.clone();
        skew[(0, 1)] += 1e-9;
        assert!(refused(&rg, &skew));
        let mut fewer = rg.pairs.clone();
        fewer.retain(|pb| (pb.i, pb.j) != (3, 1));
        assert!(refused(&Ragged::from_pairs(fewer), &f_oo));
        let mut other = rg.clone();
        let hit = other.pairs[1].pat.iter().position(|&k| k).unwrap();
        other.pairs[1].pat[hit] = false;
        assert!(refused(&other, &f_oo));
    }

    /// The level shift must be the mirror's, transposed, to the last bit: one bit
    /// more in one value, or a value the mirror lacks, keeps the general product.
    #[test]
    fn an_unsymmetric_level_shift_is_not_halved() {
        let (rg, f_oo, _) = system();
        let changed = |p: usize, change: &dyn Fn(&mut Vec<(u32, f64)>)| {
            let mut other = rg.clone();
            let mut shift = other.pairs[p].denom.shift.to_vec();
            assert!(!shift.is_empty(), "vacuous: no level shift in block {p}");
            change(&mut shift);
            other.pairs[p].denom.shift = shift.into();
            halved(&other, &f_oo, &[]).is_none()
        };
        let shifted = |diagonal: bool| {
            let mut of = rg.pairs.iter().enumerate();
            of.position(|(_, pb)| (pb.i == pb.j) == diagonal && !pb.denom.shift.is_empty())
                .expect("a block with a level shift")
        };
        let nb = |p: usize| rg.pairs[p].db.len() as u32;
        for p in [shifted(false), shifted(true)] {
            let off = |&(at, _): &(u32, f64)| at / nb(p) != at % nb(p);
            assert!(!changed(p, &|_| ()), "the shift of the system is symmetric");
            assert!(changed(p, &|s| {
                let x = s.iter_mut().find(|x| off(x)).unwrap();
                x.1 = f64::from_bits(x.1.to_bits() + 1);
            }));
            assert!(changed(p, &|s| {
                let at = s.iter().position(off).unwrap();
                s.remove(at);
            }));
        }
    }

    /// Under a share each rank gives its own blocks the bits of the whole
    /// system, and the others stay empty. A share that parts a pair from its
    /// mirror keeps the general product.
    #[test]
    fn a_share_halves_when_it_keeps_mirrors_together() {
        let (rg, f_oo, t) = system();
        let n = rg.pairs.len();
        let whole = halved(&rg, &f_oo, &[&t]).unwrap();
        let mut want = blank(n);
        whole.matvec_from(&rg, (&f_oo, &[]), &t, 0, &mut want, &mut 0);
        let share = |rank: usize, mine: &dyn Fn(&PairBlock) -> bool| {
            let mut part = rg.clone();
            let owned: Vec<bool> = part.pairs.iter().map(mine).collect();
            for (pb, _) in part.pairs.iter_mut().zip(&owned).filter(|(_, &own)| !own) {
                pb.fvv_aa = std::sync::Arc::new(Array2::zeros((0, 0)));
                pb.fvv_bb = pb.fvv_aa.clone();
                pb.j_blk = Array2::zeros((0, 0));
            }
            let ctx = ParallelContext::for_rank(rank, 2);
            part.share = Some(RaggedShare { ctx, owned });
            part
        };
        let mut seen = 0;
        for rank in 0..2 {
            let part = share(rank, &|pb| (pb.i.min(pb.j) + pb.i.max(pb.j)) % 2 == rank);
            let m = halved(&part, &f_oo, &[&t]).expect("mirrors together");
            let mut got = blank(n);
            m.matvec_from(&part, (&f_oo, &[]), &t, 0, &mut got, &mut 0);
            for (p, b) in got.iter().enumerate() {
                if part.owns(p) {
                    assert_eq!(b, &want[p]);
                    seen += 1;
                } else {
                    assert!(b.is_empty());
                }
            }
            let parted = share(rank, &|pb| pb.i % 2 == rank);
            assert!(halved(&parted, &f_oo, &[&t]).is_none());
        }
        assert_eq!(seen, n);
    }
}
