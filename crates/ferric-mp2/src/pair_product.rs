//! The local MP2 operator on vectors that hold each pair once.
//!
//! The amplitudes of the pairs `(i, j)` and `(j, i)` are one matrix and its
//! transpose, so a system stores the block of `i ≤ j` and [`crate::ragged::PairRef`]
//! gives the other. This is the product on such a vector, for either parity
//! `s = ±1` of `t_ji = s t_ijᵀ`. With symmetric Fock blocks `F` (virtual) and `f`
//! (occupied), and one stored block `X = t_ij`,
//!
//! `(A t)_ij = X F + F X − Σ_k t_ik f_kj − Σ_k f_ik t_kj`,  `t_ik = s t_kiᵀ` for `k < i`.
//!
//! The operator keeps the parity, so the stored blocks of `A t` are the whole
//! result. The block of a pair `(i, i)` is its own partner and needs one half:
//!
//! `(A t)_ii = Z + s Zᵀ`,  `Z = X F − Σ_k t_ik f_ki`.
//!
//! The level shift `C` of a smooth cutoff ([`crate::cutoff`]) is on the diagonal
//! and is added last, before the block is cut to its pattern.
//!
//! A vector without a parity is the sum of an even and an odd part ([`split`]),
//! and each has its own product.
//!
//! # The sum over `k`
//!
//! As one gather per `(i, k, j)` the sum is short axpys, at a tenth of the speed
//! of the virtual products. Row `a` of `Σ_k t_ik f_kj` has the same operand for
//! every `j`: the rows `a` of the `t_ik`. So they are copied once per `(i, a)`
//! into a panel over the union of the virtuals of the pairs of `i`, and each `j`
//! is one matrix-vector product with column `j` of `f`. Only the column index
//! is padded: a row holds the `k` that have `a`. The second sum is the first one
//! of the pair `(j, i)`, transposed, so the panel of `j` gives it. One product per
//! output row (and no GEMM over all `j`) keeps a block's bits free of which other
//! blocks are made with it.

use crate::ragged::{fvv_sparse_kept, PairBlock, PairRef, Ragged};
use ferric_core::exec::WorkerWidth;
use ferric_core::FerricError;
use ndarray::linalg::{general_mat_mul, general_mat_vec_mul};
use ndarray::{Array2, ArrayView1, ArrayView2, ArrayViewMut1, Zip};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// How the block of `(j, i)` follows from that of `(i, j)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parity {
    /// `t_ji = t_ijᵀ`: amplitudes, integrals and the residual of a solve.
    Even,
    /// `t_ji = −t_ijᵀ`: the rest of a vector without the symmetry.
    Odd,
}

impl Parity {
    /// `+1` or `−1`.
    pub fn sign(self) -> f64 {
        match self {
            Parity::Even => 1.0,
            Parity::Odd => -1.0,
        }
    }

    /// The factor of the block `of` where a stored block is read for it.
    fn of(self, of: &PairRef) -> f64 {
        match of.transposed {
            true => self.sign(),
            false => 1.0,
        }
    }
}

/// The virtual product of each block of a solve: sparse where few of its elements
/// are retained, dense elsewhere.
#[derive(Debug, Clone)]
pub struct PairPlan {
    sparse: Box<[bool]>,
}

impl PairPlan {
    /// The blocks of `rg` whose retained density is below `rho_star` (0: none)
    /// take the sparse product.
    pub fn new(rg: &Ragged, rho_star: f64) -> Self {
        let sparse = |p| fvv_sparse_kept(rg, p, rho_star).is_some();
        let sparse: Vec<bool> = (0..rg.pairs.len()).into_par_iter().map(sparse).collect();
        Self {
            sparse: sparse.into(),
        }
    }

    /// Bytes the plan holds.
    pub fn heap_bytes(&self) -> usize {
        std::mem::size_of_val(&self.sparse[..])
    }

    /// Whether each block takes the sparse product.
    pub fn fvv_sparse(&self) -> &[bool] {
        &self.sparse
    }

    /// Number of blocks on the sparse product.
    pub fn n_fvv_sparse(&self) -> usize {
        self.sparse.iter().filter(|&&on| on).count()
    }

    /// The product through this plan on `rg`, the system it was made for. Errors
    /// as [`PairProduct::new`].
    pub fn product<'a>(
        &'a self,
        rg: &'a Ragged,
        f_oo: &'a Array2<f64>,
        parity: Parity,
    ) -> Result<PairProduct<'a>, FerricError> {
        PairProduct::new(rg, f_oo, &self.sparse, parity)
    }
}

/// `P A t` on vectors with one block per stored pair.
#[derive(Debug, Clone, Copy)]
pub struct PairProduct<'a> {
    rg: &'a Ragged,
    f_oo: &'a Array2<f64>,
    /// The blocks on the sparse virtual product; empty: none.
    sparse: &'a [bool],
    parity: Parity,
}

impl<'a> PairProduct<'a> {
    /// The product on `rg`, which holds each pair in one order. The blocks
    /// flagged in `sparse` take the sparse virtual product (empty: none).
    ///
    /// # Errors
    ///
    /// If `rg` has a block of its own for both orders of a pair. The Fock blocks
    /// must be symmetric: a solve calls [`check_system`] once, before its products.
    pub fn new(
        rg: &'a Ragged,
        f_oo: &'a Array2<f64>,
        sparse: &'a [bool],
        parity: Parity,
    ) -> Result<Self, FerricError> {
        check_pairs_once(rg)?;
        Ok(Self {
            rg,
            f_oo,
            sparse,
            parity,
        })
    }

    /// Every block of `P A t`.
    pub fn apply(&self, t: &[Array2<f64>], flops: &mut u64) -> Vec<Array2<f64>> {
        let mut out = vec![Array2::zeros((0, 0)); self.rg.pairs.len()];
        self.apply_from(t, 0, &mut out, flops);
        out
    }

    /// The blocks `first..first + out.len()` of `P A t`; those of another rank
    /// are left empty. `t` is whole on every rank. The bits of a block do not
    /// depend on the range or the number of threads.
    pub fn apply_from(
        &self,
        t: &[Array2<f64>],
        first: usize,
        out: &mut [Array2<f64>],
        flops: &mut u64,
    ) {
        let rg = self.rg;
        let done = AtomicU64::new(0);
        let count = |fl: u64| {
            done.fetch_add(fl, Ordering::Relaxed);
        };
        let mut blocks: Vec<(usize, &mut Array2<f64>)> = Vec::with_capacity(out.len());
        for (p, z) in (first..).zip(out.iter_mut()) {
            match rg.owns(p) {
                true => blocks.push((p, z)),
                false => *z = Array2::zeros((0, 0)),
            }
        }
        let one = blocks.iter().map(|(p, _)| rg.fock_copy_bytes(*p)).max();
        let jobs: Vec<_> = blocks.iter_mut().map(|(p, z)| (*p, &mut **z)).collect();
        run(one.unwrap_or(0), jobs, |(p, z)| {
            count(self.virtuals(p, &t[p], z));
        });
        // first the panel of i for (i, j), then that of j for its mirror
        for mirror in [false, true] {
            let mut of: BTreeMap<usize, Vec<Target<'_>>> = BTreeMap::new();
            for (p, z) in blocks.iter_mut() {
                let own = rg.stored(*p);
                let to = if mirror { own.mirror() } else { own };
                if !mirror || own.i != own.j {
                    of.entry(to.i).or_default().push((to, &mut **z));
                }
            }
            let jobs: Vec<_> = of.into_iter().collect();
            let one = jobs.iter().map(|&(i, _)| occupied_bytes(rg, i)).max();
            run(one.unwrap_or(0), jobs, |(i, mut z)| {
                count(self.occupied(i, t, &mut z));
            });
        }
        run(0, blocks, |(p, z)| {
            let pb = &rg.pairs[p];
            if pb.i == pb.j {
                add_partner(z, self.parity.sign());
            }
            pb.denom.add_shift(&t[p], z);
            pb.project(z);
        });
        *flops += done.into_inner();
    }

    /// `z = X F + F X` of block `p`, or `X F` where the pair is `(i, i)`. Returns
    /// the multiply-adds.
    fn virtuals(&self, p: usize, x: &Array2<f64>, z: &mut Array2<f64>) -> u64 {
        let (rg, pb) = (self.rg, &self.rg.pairs[p]);
        let both = pb.i != pb.j;
        let (na, nb) = (pb.da.len(), pb.db.len());
        if z.dim() != (na, nb) || !z.is_standard_layout() {
            *z = Array2::zeros((na, nb));
        }
        let f = rg.fock_on(&pb.db);
        if self.sparse.get(p).is_some_and(|&on| on) {
            z.fill(0.0);
            let kept = add_row_products(pb, x, &f, z);
            if both {
                add_column_products(pb, x, &self.fock_of_rows(pb, f), z);
            }
            return (kept * (nb + if both { na } else { 0 })) as u64;
        }
        general_mat_mul(1.0, x, &*f, 0.0, z);
        if !both {
            return (na * nb * nb) as u64;
        }
        general_mat_mul(1.0, &*self.fock_of_rows(pb, f), x, 1.0, z);
        (na * nb * nb + na * na * nb) as u64
    }

    /// `F` on the rows of `pb`, from `f`, that on its columns: one copy at a time.
    fn fock_of_rows<'b>(&'b self, pb: &PairBlock, f: Cow<'b, Array2<f64>>) -> Cow<'b, Array2<f64>> {
        if pb.da == pb.db {
            return f;
        }
        drop(f);
        self.rg.fock_on(&pb.da)
    }

    /// `z −= Σ_k t_ik f_kj` for the blocks `out` of pairs `(i, j)` of one `i`,
    /// stored or not (see the module docs). Returns the multiply-adds.
    fn occupied(&self, i: usize, t: &[Array2<f64>], out: &mut [Target<'_>]) -> u64 {
        let (rg, f_oo) = (self.rg, self.f_oo);
        let sources = rg.with_first(i);
        let (at, n) = union(rg, sources);
        let mut panel = vec![0.0; sources.len() * n];
        let mut row = vec![0.0; n];
        let mut coeff = vec![0.0; sources.len()];
        let mut with_a: Vec<&PairRef> = Vec::with_capacity(sources.len());
        let has = |of: &PairRef, a: usize| of.row_at(rg)[a] != usize::MAX;
        let mut fl = 0;
        for a in 0..at.len() {
            if !out.iter().any(|(to, _)| has(to, a)) {
                continue;
            }
            with_a.clear();
            with_a.extend(sources.iter().filter(|of| has(of, a)));
            let nk = with_a.len();
            if nk == 0 || n == 0 {
                continue;
            }
            panel[..nk * n].fill(0.0);
            for (of, to) in with_a.iter().zip(panel.chunks_exact_mut(n)) {
                let x = of.of(t);
                for (&b, &x) in of.cols(rg).iter().zip(x.row(of.row_at(rg)[a])) {
                    to[at[b]] = x;
                }
            }
            let panel = ArrayView2::from_shape((nk, n), &panel[..nk * n]).expect("the panel");
            for (to, z) in out.iter_mut().filter(|(to, _)| has(to, a)) {
                let sign = -self.parity.of(to);
                for (c, of) in coeff.iter_mut().zip(&with_a) {
                    *c = sign * self.parity.of(of) * f_oo[(of.j, to.j)];
                }
                let coeff = ArrayView1::from(&coeff[..nk]);
                let mut sum = ArrayViewMut1::from(&mut row[..]);
                general_mat_vec_mul(1.0, &panel.t(), &coeff, 0.0, &mut sum);
                let mut z = match to.transposed {
                    true => z.view_mut().reversed_axes(),
                    false => z.view_mut(),
                };
                for (&b, z) in to.cols(rg).iter().zip(z.row_mut(to.row_at(rg)[a])) {
                    if at[b] != usize::MAX {
                        *z += row[at[b]];
                    }
                }
                fl += (nk * n) as u64;
            }
        }
        fl
    }
}

/// The largest `|F − Fᵀ|` a solve accepts, relative to the largest element (or
/// to 1 Hartree, where that is more). The products that make `F` leave less.
const FOCK_ASYMMETRY: f64 = 1e-9;

/// An error if the square `f` differs from its transpose by more than `most`
/// times its largest element (times 1 where all are smaller), or has a NaN.
pub(crate) fn check_symmetric(f: &Array2<f64>, what: &str, most: f64) -> Result<(), FerricError> {
    let scale = f.iter().fold(1.0f64, |s, x| s.max(x.abs()));
    let pairs = f.iter().zip(f.t());
    let asym = pairs.fold(0.0f64, |s, (x, y)| match (x - y).abs() {
        d if d.is_nan() => f64::INFINITY,
        d => s.max(d),
    });
    if f.is_square() && asym <= most * scale {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "{what} is not symmetric (max |F - F^T| = {asym:.2e}); the solver needs a symmetric \
         positive definite operator"
    )))
}

/// `rg` stores each pair in one order only.
fn check_pairs_once(rg: &Ragged) -> Result<(), FerricError> {
    match rg.holds_pairs_once() {
        true => Ok(()),
        false => Err(FerricError::General(
            "a pair (i, j) of the local system has a stored block for each order; store one, \
             the other is its transpose"
                .into(),
        )),
    }
}

/// A solve on `rg` can run: each pair is stored once, and the Fock blocks are
/// symmetric. [`PairProduct`] reads them
/// so: an antisymmetric part `D` moves its result by up to
/// `2 (|D_vv| + |D_oo|) |t|`. Call it once before a solve. Under a
/// [`crate::ragged::RaggedShare`] every rank must call it, and all get an error
/// if one does.
pub fn check_system(rg: &Ragged, f_oo: &Array2<f64>) -> Result<(), FerricError> {
    let here = check_pairs_once(rg)
        .and_then(|()| check_symmetric(f_oo, "the occupied Fock block", FOCK_ASYMMETRY))
        .and_then(|()| check_symmetric(&rg.f_vv, "the virtual Fock block", FOCK_ASYMMETRY));
    match &rg.share {
        Some(s) if !s.ctx.all_true(here.is_ok(), "the system of the pair solve") => {
            here.and_then(|()| {
                Err(FerricError::General(
                    "another rank refused the system of the pair solve".into(),
                ))
            })
        }
        _ => here,
    }
}

/// An output block, for the pair it is written as.
type Target<'a> = (PairRef, &'a mut Array2<f64>);

/// Bytes one worker of a product on `rg` holds at most: the copy of a Fock block
/// or the panel of one occupied orbital.
pub(crate) fn worker_bytes(rg: &Ragged) -> usize {
    let fock = (0..rg.pairs.len()).map(|p| rg.fock_copy_bytes(p)).max();
    let panel = rg.occupied().map(|i| occupied_bytes(rg, i)).max();
    fock.max(panel).unwrap_or(0)
}

/// Bytes [`PairProduct::occupied`] allocates for `i`.
fn occupied_bytes(rg: &Ragged, i: usize) -> usize {
    let sources = rg.with_first(i);
    let (at, n) = union(rg, sources);
    panel_bytes(at.len(), sources.len(), n)
}

/// Bytes of the panel of one occupied orbital with `k` pairs over `n` of `nv`
/// virtuals, and of what goes with it.
pub(crate) fn panel_bytes(nv: usize, k: usize, n: usize) -> usize {
    let refs = std::mem::size_of::<&PairRef>();
    8 * (nv + (k + 1) * n + k) + refs * k
}

/// The place of each virtual in the union of the columns of `sources`,
/// `usize::MAX` outside it, and the size of the union.
fn union(rg: &Ragged, sources: &[PairRef]) -> (Vec<usize>, usize) {
    let mut at = vec![usize::MAX; rg.f_vv.nrows()];
    for of in sources {
        for &b in of.cols(rg) {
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

/// Run `body` over `jobs` whose workers each hold `scratch` bytes: charged, and
/// on no more workers than the budget holds. Every job owns its output.
pub(crate) fn run<J: Send>(scratch: usize, jobs: Vec<J>, body: impl Fn(J) + Sync + Send) {
    run_within(scratch, None, jobs, body);
}

/// [`run`] with the workers the budget `explicit` (else the resolved one) and
/// the process pool leave room for.
pub(crate) fn run_within<J: Send>(
    scratch: usize,
    explicit: Option<usize>,
    jobs: Vec<J>,
    body: impl Fn(J) + Sync + Send,
) {
    run_at(WorkerWidth::beside_live(scratch, 0, explicit), jobs, body);
}

/// [`run`] at a width the caller derived from its own budget.
pub(crate) fn run_at<J: Send>(width: WorkerWidth, jobs: Vec<J>, body: impl Fn(J) + Sync + Send) {
    const WHAT: &str = "scratch of a pair product";
    let _charge = width.charge_soft(WHAT, jobs.len());
    width.for_each_tile(WHAT, jobs, body);
}

/// [`run_at`] for a caller whose plan holds one worker already: the others are
/// charged, so that each is counted once, and a worker the pool cannot take
/// does not start ([`WorkerWidth::charged_others`]).
pub(crate) fn run_charged<J: Send>(
    width: WorkerWidth,
    jobs: Vec<J>,
    body: impl Fn(J) + Sync + Send,
) {
    const WHAT: &str = "scratch of a pair product";
    let (width, _charge) = width.charged_others(WHAT, jobs.len());
    width.for_each_tile(WHAT, jobs, body);
}

/// `z += x f` by one row of `f` per retained element of `x`. Returns how many
/// there are.
fn add_row_products(
    pb: &PairBlock,
    x: &Array2<f64>,
    f: &Array2<f64>,
    z: &mut Array2<f64>,
) -> usize {
    let nb = pb.db.len();
    let mut kept = 0;
    for ((k, _), v) in pb.pat.iter().enumerate().zip(x).filter(|&((_, &on), _)| on) {
        z.row_mut(k / nb).scaled_add(*v, &f.row(k % nb));
        kept += 1;
    }
    kept
}

/// `z += f x`, as [`add_row_products`]: one row of `f` goes to a column of `z`.
fn add_column_products(pb: &PairBlock, x: &Array2<f64>, f: &Array2<f64>, z: &mut Array2<f64>) {
    let nb = pb.db.len();
    for ((k, _), v) in pb.pat.iter().enumerate().zip(x).filter(|&((_, &on), _)| on) {
        z.column_mut(k % nb).scaled_add(*v, &f.row(k / nb));
    }
}

/// `z += s zᵀ` in place, `s = ±1`.
fn add_partner(z: &mut Array2<f64>, s: f64) {
    for r in 0..z.nrows() {
        for c in 0..=r {
            let sum = z[(r, c)] + s * z[(c, r)];
            z[(r, c)] = sum;
            z[(c, r)] = s * sum;
        }
    }
}

/// The even part of a vector and its odd part, if it has one ([`split`]).
pub type Parts = (Vec<Array2<f64>>, Option<Vec<Array2<f64>>>);

/// The even and the odd part of a vector with one block per ordered pair
/// ([`Ragged::ordered`]), each on the stored blocks: `x_ij = e_ij + o_ij`,
/// `x_ji = (e_ij − o_ij)ᵀ`. The odd part is `None` when it is zero, as for every
/// vector with `x_ji = x_ijᵀ`.
///
/// # Errors
///
/// If `rg` stores both orders of a pair, or `x` has another number of blocks.
pub fn split(rg: &Ragged, x: Vec<Array2<f64>>) -> Result<Parts, FerricError> {
    check_pairs_once(rg)?;
    let n = rg.ordered().len();
    if x.len() != n {
        return Err(FerricError::General(format!(
            "a vector over the pairs has {} blocks for {n} ordered pairs",
            x.len()
        )));
    }
    let mut x = x.into_iter();
    let (mut evens, mut odds) = (Vec::new(), Vec::new());
    for pb in &rg.pairs {
        let mut even = x.next().expect("a block per ordered pair");
        let mut odd = match pb.i == pb.j {
            true => even.t().to_owned(),
            false => x.next().expect("its mirror").reversed_axes(),
        };
        Zip::from(&mut even).and(&mut odd).for_each(|e, o| {
            (*e, *o) = (0.5 * (*e + *o), 0.5 * (*e - *o));
        });
        evens.push(even.as_standard_layout().into_owned());
        odds.push(odd.as_standard_layout().into_owned());
    }
    let zero = odds.iter().flatten().all(|x| *x == 0.0);
    Ok((evens, (!zero).then_some(odds)))
}

/// The vector over the ordered pairs whose parts are `even` and `odd`: the
/// inverse of [`split`].
pub fn join(rg: &Ragged, even: &[Array2<f64>], odd: Option<&[Array2<f64>]>) -> Vec<Array2<f64>> {
    let block = |of: PairRef| joined(&of, &even[of.p], odd.map(|odd| &odd[of.p]));
    rg.ordered().into_iter().map(block).collect()
}

/// The block of the pair `of`, from the two parts of its stored block.
pub(crate) fn joined(of: &PairRef, even: &Array2<f64>, odd: Option<&Array2<f64>>) -> Array2<f64> {
    let mut x = of.owned(even);
    if let Some(odd) = odd {
        x.scaled_add(Parity::Odd.of(of), &of.oriented(odd));
    }
    x
}

/// `P A x` for a vector `x` with one block per ordered pair ([`Ragged::ordered`]),
/// with or without a parity: one product, or one per part. Errors as [`split`].
pub fn ordered_product(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    x: Vec<Array2<f64>>,
    flops: &mut u64,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let (even, odd) = split(rg, x)?;
    let mut of = |x: Vec<Array2<f64>>, parity| {
        PairProduct::new(rg, f_oo, &[], parity).map(|product| product.apply(&x, flops))
    };
    let even = of(even, Parity::Even)?;
    let odd = odd.map(|x| of(x, Parity::Odd)).transpose()?;
    Ok(join(rg, &even, odd.as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
    use crate::ragged::tests::coupled_system_under;
    use crate::ragged::RaggedShare;
    use crate::ragged_transport::position_map;
    use ferric_core::parallel::ParallelContext;
    use ndarray::{s, Array4};

    const FO: [f64; 5] = [-1.4, -1.2, -1.0, -0.8, -0.6];

    /// The stored block without its last column: a pair whose two orders have
    /// different virtuals. Its level shift has none in the last row.
    fn narrower(pb: &PairBlock) -> PairBlock {
        let (na, nb) = (pb.da.len(), pb.db.len());
        let mut pb = pb.clone();
        pb.db.pop();
        pb.denom.col.pop();
        pb.pos_db = position_map(&pb.db, pb.pos_db.len()).unwrap();
        pb.pat = (0..na * nb)
            .filter(|k| k % nb != nb - 1)
            .map(|k| pb.pat[k])
            .collect();
        pb.j_blk = pb.j_blk.slice(s![.., ..nb - 1]).to_owned();
        let keep = |&(k, c): &(u32, f64)| {
            let (r, c0) = (k as usize / nb, k as usize % nb);
            (c0 != nb - 1).then_some(((r * (nb - 1) + c0) as u32, c))
        };
        pb.denom.shift = pb.denom.shift.iter().filter_map(keep).collect();
        pb
    }

    /// Fifteen pairs `i ≤ j` over twelve virtuals, some with a level shift under
    /// a smooth cutoff, and with `uneven` one whose rows and columns differ.
    fn system(ratio: f64, uneven: bool) -> (Ragged, Array2<f64>) {
        let cut = Cutoff { eps: 1e-3, ratio };
        let (rg, f_oo) = coupled_system_under(&FO, cut);
        let mut pairs = rg.pairs;
        if uneven {
            let at = pairs.iter().position(|pb| (pb.i, pb.j) == (1, 2)).unwrap();
            pairs[at] = narrower(&pairs[at]);
        }
        (Ragged::from_pairs(pairs, rg.f_vv), f_oo)
    }

    /// Numbers in `-1..1` on the pattern, one block per ordered pair, of the
    /// parity `parity` or, for `None`, of none.
    fn vector(rg: &Ragged, parity: Option<Parity>) -> Vec<Array2<f64>> {
        let mut seed = 5u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let block = |of: PairRef| {
            let pb = &rg.pairs[of.p];
            let mut x = Array2::from_shape_simple_fn((pb.da.len(), pb.db.len()), &mut next);
            pb.project(&mut x);
            of.owned(&x)
        };
        let x: Vec<_> = rg.ordered().into_iter().map(block).collect();
        let (even, odd) = split(rg, x.clone()).unwrap();
        match parity {
            None => x,
            Some(Parity::Even) => join(rg, &even, None),
            Some(Parity::Odd) => {
                let zero: Vec<_> = even.iter().map(|x| x * 0.0).collect();
                join(rg, &zero, odd.as_deref())
            }
        }
    }

    /// `P A x` over the ordered pairs by the four sums of the definition, every
    /// amplitude in one dense array.
    fn dense(rg: &Ragged, f_oo: &Array2<f64>, x: &[Array2<f64>]) -> Vec<Array2<f64>> {
        let (no, nv) = (f_oo.nrows(), rg.f_vv.nrows());
        let mut t = Array4::<f64>::zeros((no, no, nv, nv));
        for (of, x) in rg.ordered().iter().zip(x) {
            for (r, &a) in of.rows(rg).iter().enumerate() {
                for (c, &b) in of.cols(rg).iter().enumerate() {
                    t[(of.i, of.j, a, b)] = x[(r, c)];
                }
            }
        }
        let element = |of: &PairRef, r: usize, c: usize| {
            let (i, j, a, b) = (of.i, of.j, of.rows(rg)[r], of.cols(rg)[c]);
            let vv =
                |d: usize| rg.f_vv[(a, d)] * t[(i, j, d, b)] + t[(i, j, a, d)] * rg.f_vv[(d, b)];
            let oo = |k: usize| f_oo[(i, k)] * t[(k, j, a, b)] + t[(i, k, a, b)] * f_oo[(k, j)];
            let pb = &rg.pairs[of.p];
            let (r, c) = if of.transposed { (c, r) } else { (r, c) };
            let sum = (0..nv).map(vv).sum::<f64>() - (0..no).map(oo).sum::<f64>();
            let shifted = sum + pb.denom.shift_at(r, c) * t[(i, j, a, b)];
            if pb.pat[r * pb.db.len() + c] {
                shifted
            } else {
                0.0
            }
        };
        let block = |of: PairRef| {
            let n = (of.rows(rg).len(), of.cols(rg).len());
            Array2::from_shape_fn(n, |(r, c)| element(&of, r, c))
        };
        rg.ordered().into_iter().map(block).collect()
    }

    /// The product of the ordered vector `x` through its even and odd parts.
    fn through_parts(
        (rg, f_oo, sparse): (&Ragged, &Array2<f64>, &[bool]),
        x: &[Array2<f64>],
    ) -> Vec<Array2<f64>> {
        let (even, odd) = split(rg, x.to_vec()).unwrap();
        let of = |x: &[_], p| {
            PairProduct::new(rg, f_oo, sparse, p)
                .unwrap()
                .apply(x, &mut 0)
        };
        let odd = odd.map(|x| of(&x, Parity::Odd));
        join(rg, &of(&even, Parity::Even), odd.as_deref())
    }

    fn worst(x: &[Array2<f64>], y: &[Array2<f64>]) -> f64 {
        assert!(x.len() == y.len() && x.iter().zip(y).all(|(x, y)| x.dim() == y.dim()));
        let d = x.iter().flatten().zip(y.iter().flatten());
        d.fold(0.0, |m, (x, y)| m.max((x - y).abs()))
    }

    fn bits(x: &[Array2<f64>]) -> Vec<u64> {
        x.iter().flatten().map(|v| v.to_bits()).collect()
    }

    /// The product is the dense operator for a vector of either parity and of
    /// none, with a sharp and a smooth cutoff, dense and sparse virtual
    /// products, and a pair whose rows and columns have different virtuals.
    #[test]
    fn the_product_is_the_dense_operator() {
        for (ratio, uneven) in [(1.0, false), (SWITCH_RATIO_DEFAULT, false), (3.0, true)] {
            let (rg, f_oo) = system(ratio, uneven);
            assert_eq!(rg.shift_bytes() > 0, ratio > 1.0);
            let off_pattern = |pb: &PairBlock| pb.pat.contains(&false);
            assert!(rg.pairs.iter().any(off_pattern), "vacuous: full patterns");
            assert_eq!(rg.pairs.iter().any(|pb| pb.da != pb.db), uneven);
            let every = vec![true; rg.pairs.len()];
            for parity in [Some(Parity::Even), Some(Parity::Odd), None] {
                let x = vector(&rg, parity);
                let want = dense(&rg, &f_oo, &x);
                let size = want.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
                assert!(size > 1.0, "vacuous");
                for sparse in [&[][..], &every] {
                    let got = through_parts((&rg, &f_oo, sparse), &x);
                    let off = worst(&got, &want);
                    println!("ratio {ratio}, {parity:?}: {off:.1e} of {size:.1e}");
                    assert!(off < 1e-14 * size, "{off:.2e} of {size:.2e}");
                }
            }
        }
    }

    /// The parity decides the product: an odd vector through the even product is
    /// wrong, so [`split`] may not drop a part.
    #[test]
    fn the_parity_decides_the_product() {
        let (rg, f_oo) = system(3.0, false);
        let x = vector(&rg, Some(Parity::Odd));
        let (_, odd) = split(&rg, x).unwrap();
        let odd = odd.expect("an odd vector");
        let of = |p| {
            PairProduct::new(&rg, &f_oo, &[], p)
                .unwrap()
                .apply(&odd, &mut 0)
        };
        assert!(worst(&of(Parity::Even), &of(Parity::Odd)) > 0.1);
    }

    /// A solve refuses a Fock block that is not symmetric, in every build: the
    /// product would read one triangle or the other. Rounding is accepted.
    #[test]
    fn an_unsymmetric_fock_block_is_an_error() {
        let (rg, f_oo) = system(3.0, false);
        let solve = |rg: &Ragged, f_oo: &Array2<f64>| {
            let rhs = rg.pairs.iter().map(|pb| -&pb.j_blk).collect();
            let place = Some(ferric_tensors::store::Tier::Memory);
            let rhs = (rhs, Parity::Even);
            crate::ragged::solve_ragged_rhs_stored(rg, f_oo, rhs, 1e-8, 200, usize::MAX, place)
                .map(|s| s.solve.converged)
        };
        for (by, fine) in [(1e-13, true), (1e-6, false), (f64::NAN, false)] {
            let mut bent = f_oo.clone();
            bent[(0, 1)] += by;
            assert_eq!(solve(&rg, &bent).is_ok(), fine, "f_oo by {by}");
            let mut rg = rg.clone();
            let mut f_vv = (*rg.f_vv).clone();
            f_vv[(2, 5)] += by;
            rg.f_vv = std::sync::Arc::new(f_vv);
            assert_eq!(solve(&rg, &f_oo).is_ok(), fine, "f_vv by {by}");
        }
    }

    /// A system with a block for each order of a pair is an error everywhere, not
    /// a panic.
    #[test]
    fn a_pair_stored_twice_is_an_error() {
        use crate::ragged::{solve_ragged_rhs, solve_ragged_with};
        let (mut rg, f_oo) = system(3.0, false);
        let off = rg.pairs.iter().find(|pb| pb.i != pb.j).unwrap();
        let mut mirror = off.clone();
        (mirror.i, mirror.j) = (off.j, off.i);
        mirror.j_blk = off.j_blk.t().to_owned();
        rg.pairs.push(mirror);
        assert!(!rg.holds_pairs_once());
        let x: Vec<_> = rg.pairs.iter().map(|pb| pb.j_blk.clone()).collect();
        let refused = [
            PairProduct::new(&rg, &f_oo, &[], Parity::Even).err(),
            split(&rg, x.clone()).err(),
            ordered_product(&rg, &f_oo, x.clone(), &mut 0).err(),
            check_system(&rg, &f_oo).err(),
            solve_ragged_with(&rg, &f_oo, 1e-8, 50, 0.0).err(),
            solve_ragged_rhs(&rg, &f_oo, &x, 1e-8, 50).err(),
        ];
        for e in refused {
            let e = e.expect("refused").to_string();
            assert!(e.contains("for each order"), "{e}");
        }
    }

    /// [`join`] undoes [`split`], and a symmetric vector has no odd part.
    #[test]
    fn a_vector_is_the_sum_of_its_parts() {
        let (rg, _) = system(3.0, true);
        let x = vector(&rg, None);
        let (even, odd) = split(&rg, x.clone()).unwrap();
        assert!(worst(&join(&rg, &even, odd.as_deref()), &x) < 1e-15);
        assert!(split(&rg, vector(&rg, Some(Parity::Even)))
            .unwrap()
            .1
            .is_none());
    }

    /// No range moves a bit, and a pair whose mirror is stored has the block of
    /// each order from one product.
    #[test]
    fn no_range_moves_a_bit() {
        let (rg, f_oo) = system(3.0, true);
        let n = rg.pairs.len();
        let some = PairPlan::new(&rg, 0.9);
        let on = some.n_fvv_sparse();
        assert!(0 < on && on < n, "vacuous: {on} of {n} blocks sparse");
        let (x, _) = split(&rg, vector(&rg, None)).unwrap();
        let product = some.product(&rg, &f_oo, Parity::Even).unwrap();
        let run = |width: usize| {
            let (mut out, mut fl) = (vec![Array2::zeros((0, 0)); n], 0);
            for first in (0..n).step_by(width) {
                let end = (first + width).min(n);
                product.apply_from(&x, first, &mut out[first..end], &mut fl);
            }
            (bits(&out), fl)
        };
        for width in [1, 2, 7] {
            assert_eq!(run(width), run(n), "{width} blocks at a time");
        }
    }

    /// Each rank gives its own blocks the bits of the whole system and leaves
    /// the others empty.
    #[test]
    fn ranks_share_the_blocks() {
        let (rg, f_oo) = system(3.0, true);
        let (x, _) = split(&rg, vector(&rg, None)).unwrap();
        let want = PairProduct::new(&rg, &f_oo, &[], Parity::Even)
            .unwrap()
            .apply(&x, &mut 0);
        let mut seen = 0;
        for rank in 0..2 {
            let mut part = rg.clone();
            let owned: Vec<bool> = (0..rg.pairs.len()).map(|p| p % 2 == rank).collect();
            for (pb, _) in part.pairs.iter_mut().zip(&owned).filter(|&(_, &own)| !own) {
                pb.j_blk = Array2::zeros((0, 0));
                pb.denom = Default::default();
            }
            let ctx = ParallelContext::for_rank(rank, 2);
            part.share = Some(RaggedShare { ctx, owned });
            let got = PairProduct::new(&part, &f_oo, &[], Parity::Even)
                .unwrap()
                .apply(&x, &mut 0);
            for (p, got) in got.iter().enumerate() {
                match part.owns(p) {
                    true => assert_eq!(got, &want[p]),
                    false => assert!(got.is_empty()),
                }
                seen += usize::from(part.owns(p));
            }
        }
        assert_eq!(seen, rg.pairs.len());
    }

    /// The charge of a worker is what a product allocates: at a full pattern no
    /// Fock block is copied, else the widest one is.
    #[test]
    fn a_worker_holds_a_fock_block_or_a_panel() {
        let (rg, _) = system(3.0, false);
        let nv = rg.f_vv.nrows();
        let widest = rg.pairs.iter().map(|pb| pb.da.len()).max().unwrap();
        let panel = |n| panel_bytes(nv, FO.len(), n);
        assert!(worker_bytes(&rg) >= panel(widest));
        assert!(worker_bytes(&rg) <= panel(nv).max(8 * nv * nv));
        let of = |p: usize| rg.fock_copy_bytes(p);
        for (p, pb) in rg.pairs.iter().enumerate() {
            let n = pb.da.len();
            assert_eq!(of(p), if n == nv { 0 } else { 8 * n * n });
        }
    }

    /// A caller that holds one worker's charge is charged the others only: the
    /// ledger then has each admitted worker once.
    #[test]
    fn a_caller_charged_worker_is_not_charged_twice() {
        use ferric_core::memory::pool::{global, install_global, reserve_global, MemoryPool};
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        install_global(MemoryPool::with_capacity_bytes(300));
        let _first = reserve_global("one worker", 100).unwrap();
        let width = WorkerWidth::beside(100, 0, 300);
        let live = width.live_workers("test", 3);
        let seen = std::sync::Mutex::new(Vec::new());
        run_charged(width, vec![(); 3], |()| {
            let held = global().map_or(0, |p| p.outstanding_bytes());
            seen.lock().unwrap().push(held);
        });
        assert_eq!(*seen.lock().unwrap(), vec![100 * live; 3]);
    }

    /// Workers whose scratch the pool cannot take do not start.
    #[test]
    fn only_the_workers_the_pool_takes_run() {
        use ferric_core::memory::pool::{install_global, MemoryPool};
        use std::sync::atomic::{AtomicUsize, Ordering};
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let scratch = 1 << 20;
        // derived for eight workers; the pool has since room for two beyond
        // the caller's own
        let width = WorkerWidth::beside(scratch, 0, 8 * scratch);
        let memory = MemoryPool::with_capacity_bytes(2 * scratch);
        install_global(memory.clone());
        let (running, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let threads = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        threads.install(|| {
            run_charged(width, (0..24).collect(), |_: usize| {
                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                assert_eq!(memory.outstanding_bytes(), 2 * scratch);
                std::thread::sleep(std::time::Duration::from_millis(20));
                running.fetch_sub(1, Ordering::SeqCst);
            });
        });
        assert!(most.load(Ordering::SeqCst) <= 3, "{most:?}");
        assert_eq!(memory.outstanding_bytes(), 0);
    }
}
