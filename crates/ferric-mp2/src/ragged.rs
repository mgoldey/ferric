//! Shared ragged pair-block machinery for the amplitude-threshold family
//! (LMP2 linear solve; dRPA ring products; LinLCCD ladders). Extracted from
//! `lmp2_amplitude` when the dRPA/LinLCCD ports moved onto the direct
//! assembly path — the block layout, Eq-8 pattern conventions, and the
//! solver are documented there and in `book/src/13-local-mp2/01-amplitude-lmp2.md`.

use crate::cutoff::{level_shift, Cutoff, LevelShift, WEIGHT_FLOOR};
use crate::near_levels::NearLevels;
use crate::pair_product::{worker_bytes, PairPlan, Parity};
use crate::ragged_transport::position_map;
use ferric_core::memory::pool::{count_global, try_reserve_global};
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_solve::{pcg_with, CgTrace, CgVectors, LinearOutcome, Residual, Solution};
use ferric_tensors::store::stream::STREAM_BUFFER_BYTES;
use ferric_tensors::store::{row_panels, stream_panels, RaggedStore, StoreWant, Tier};
use ndarray::{s, Array2, ArrayBase, ArrayView2, ArrayViewMut2, Data, Ix2};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static SPREAD_CALLS: AtomicU64 = AtomicU64::new(0);
static SPREAD_ELEMS: AtomicU64 = AtomicU64::new(0);
static SPREAD_NANOS: AtomicU64 = AtomicU64::new(0);

/// Process-wide totals of the shared PCG's vector exchange (every
/// `RaggedShare` spread since start): `(calls, f64 elements reduced, wall
/// seconds)`. The exchange is a zero-padded all-reduce over the whole
/// amplitude vector, so each call moves `8 · elements` bytes into the
/// reduction on every rank. Diagnostic only; nothing reads it back.
pub fn spread_totals() -> (u64, u64, f64) {
    (
        SPREAD_CALLS.load(Ordering::Relaxed),
        SPREAD_ELEMS.load(Ordering::Relaxed),
        SPREAD_NANOS.load(Ordering::Relaxed) as f64 * 1e-9,
    )
}

/// The denominators of one pair block: `ε_a + ε_b − ε_i − ε_j`, kept as the
/// energies they are made of and evaluated where they are read, plus the level
/// shift of a smooth cutoff on the elements that have one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Denominators {
    /// `ε_a` of each row.
    pub row: Vec<f64>,
    /// `ε_b` of each column.
    pub col: Vec<f64>,
    /// `ε_i`, `ε_j`.
    pub occ: [f64; 2],
    /// The level shift of the elements in the switch of a smooth cutoff, listed
    /// for row ≤ column ([`crate::cutoff::LevelShift`]); empty for a sharp mask.
    pub shift: LevelShift,
}

impl Denominators {
    /// `ε_a + ε_b − ε_i − ε_j` of row `r` and column `c`, without the shift.
    pub(crate) fn at(&self, r: usize, c: usize) -> f64 {
        let [ei, ej] = self.occ_ascending();
        self.row[r] + self.col[c] - ei - ej
    }

    /// `ε_i`, `ε_j` in ascending order: subtracted so, the pair (j, i) rounds as
    /// (i, j) does.
    fn occ_ascending(&self) -> [f64; 2] {
        let [ei, ej] = self.occ;
        [ei.min(ej), ei.max(ej)]
    }

    /// `f(out[a, b], r[a, b], d)` for every element, `d` its shifted
    /// denominator.
    pub fn zip_with<S: Data<Elem = f64>>(
        &self,
        out: &mut Array2<f64>,
        r: &ArrayBase<S, Ix2>,
        f: impl Fn(&mut f64, f64, f64),
    ) {
        let col = ndarray::ArrayView1::from(&self.col);
        let [ei, ej] = self.occ_ascending();
        let mut shift = ShiftRows::new(self);
        for (k, ((mut o, r), &ea)) in out
            .rows_mut()
            .into_iter()
            .zip(r.rows())
            .zip(&self.row)
            .enumerate()
        {
            if self.shift.is_empty() {
                ndarray::Zip::from(o)
                    .and(r)
                    .and(&col)
                    .for_each(|o, &r, &eb| f(o, r, ea + eb - ei - ej));
                continue;
            }
            let shift = shift.row(k);
            for (c, &eb) in self.col.iter().enumerate() {
                f(&mut o[c], r[c], ea + eb - ei - ej + shift[c]);
            }
        }
    }

    /// The level shift of row `r` and column `c`, 0 where there is none.
    pub(crate) fn shift_at(&self, r: usize, c: usize) -> f64 {
        let (r, c) = (r.min(c), r.max(c));
        if c >= self.col.len() {
            return 0.0;
        }
        let at = r * self.col.len() + c;
        self.shift
            .binary_search_by_key(&at, |s| s.0 as usize)
            .map_or(0.0, |k| self.shift[k].1)
    }

    /// Row, column and level shift of every element that has one.
    fn shifted(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        let nb = self.col.len();
        self.shift.iter().flat_map(move |&(at, s)| {
            let (r, c) = (at as usize / nb, at as usize % nb);
            std::iter::once((r, c, s)).chain((r != c).then_some((c, r, s)))
        })
    }

    /// `out += C t`, the level shift on `t`.
    pub(crate) fn add_shift(&self, t: &Array2<f64>, out: &mut Array2<f64>) {
        for (r, c, s) in self.shifted() {
            out[(r, c)] += s * t[(r, c)];
        }
    }

    /// `x` times the weights of the smooth cutoff, `w = (1 + C/D)^(-1/2)`.
    pub(crate) fn damp(&self, x: &mut Array2<f64>) {
        for (r, c, s) in self.shifted() {
            x[(r, c)] /= (1.0 + s / self.at(r, c)).sqrt();
        }
    }

    /// `f(out[a, b], r[a, b] / d)` for every element, `d` as in
    /// [`Self::zip_with`].
    pub fn zip_quotient<S: Data<Elem = f64>>(
        &self,
        out: &mut Array2<f64>,
        r: &ArrayBase<S, Ix2>,
        f: impl Fn(&mut f64, f64),
    ) {
        self.zip_with(out, r, |o, r, d| f(o, r / d));
    }

    /// `r / d`, `d` as in [`Self::zip_with`].
    pub fn divide<S: Data<Elem = f64>>(&self, r: &ArrayBase<S, Ix2>) -> Array2<f64> {
        let mut z = r.to_owned();
        self.zip_quotient(&mut z, r, |z, q| *z = q);
        z
    }
}

/// The level shift of a block one row after the other, from the elements with
/// row ≤ column.
struct ShiftRows<'a> {
    of: &'a Denominators,
    /// For each row passed, its next listed element right of the current column.
    next: Vec<usize>,
    /// The first listed element of the rows not passed.
    rest: usize,
    row: Vec<f64>,
}

impl<'a> ShiftRows<'a> {
    fn new(of: &'a Denominators) -> Self {
        let n = if of.shift.is_empty() { 0 } else { of.col.len() };
        Self {
            of,
            next: Vec::with_capacity(n),
            rest: 0,
            row: vec![0.0; n],
        }
    }

    /// The shifts of row `k`. Call it for the rows in order.
    fn row(&mut self, k: usize) -> &[f64] {
        let (shift, nb) = (&self.of.shift, self.of.col.len());
        self.row.fill(0.0);
        if k >= nb {
            return &self.row;
        }
        // the elements left of the diagonal, listed in the rows above
        for (r, next) in self.next.iter_mut().enumerate() {
            if let Some(&(at, s)) = shift.get(*next) {
                if at as usize == r * nb + k {
                    self.row[r] = s;
                    *next += 1;
                }
            }
        }
        let first = self.rest;
        while let Some(&(at, s)) = shift.get(self.rest) {
            if at as usize >= (k + 1) * nb {
                break;
            }
            self.row[at as usize - k * nb] = s;
            self.rest += 1;
        }
        // the diagonal element has no partner in a later row
        let diagonal = shift.get(first).is_some_and(|s| s.0 as usize == k * nb + k);
        self.next.push(first + usize::from(diagonal));
        &self.row
    }
}

/// One pair's ragged domain block: indices, sparsity pattern, and local integrals.
#[derive(Debug, Clone)]
pub struct PairBlock {
    /// Occupied index i.
    pub i: usize,
    /// Occupied index j.
    pub j: usize,
    /// Domain-A virtual indices (global, sorted).
    pub da: Vec<usize>,
    /// Domain-B virtual indices (global, sorted).
    pub db: Vec<usize>,
    /// row-major (da.len() × db.len()) pattern
    pub pat: Vec<bool>,
    /// Domain-local exchange integrals (da × db).
    pub j_blk: Array2<f64>,
    /// Orbital-energy denominators (da × db).
    pub denom: Denominators,
    /// Positions of da entries within the full virtual space.
    pub pos_da: Vec<usize>,
    /// Positions of db entries within the full virtual space.
    pub pos_db: Vec<usize>,
}

/// The block of an ordered pair `(i, j)`: a stored one as it is, or that of
/// `(j, i)` transposed. Whoever needs a pair in a given order asks the system
/// for this ([`Ragged::find`], [`Ragged::with_first`], [`Ragged::ordered`]) and
/// does not look at which order is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairRef {
    /// Occupied index i.
    pub i: usize,
    /// Occupied index j.
    pub j: usize,
    /// Position of the stored block in [`Ragged::pairs`].
    pub p: usize,
    /// The stored block is that of `(j, i)`.
    pub transposed: bool,
}

impl PairRef {
    /// The block of `(i, j)` in the vector `x` over the stored blocks.
    pub fn of<'a>(&self, x: &'a [Array2<f64>]) -> ArrayView2<'a, f64> {
        self.oriented(&x[self.p])
    }

    /// The stored block `x` in the order `(i, j)`.
    pub fn oriented<'a>(&self, x: &'a Array2<f64>) -> ArrayView2<'a, f64> {
        match self.transposed {
            true => x.t(),
            false => x.view(),
        }
    }

    /// The integrals of `(i, j)`.
    pub(crate) fn of_pairs<'a>(&self, rg: &'a Ragged) -> ArrayView2<'a, f64> {
        self.oriented(&rg.pairs[self.p].j_blk)
    }

    /// [`Self::oriented`], copied row-major.
    pub fn owned(&self, x: &Array2<f64>) -> Array2<f64> {
        self.oriented(x).as_standard_layout().into_owned()
    }

    /// The virtuals of the rows.
    pub fn rows<'a>(&self, rg: &'a Ragged) -> &'a [usize] {
        let pb = &rg.pairs[self.p];
        match self.transposed {
            true => &pb.db,
            false => &pb.da,
        }
    }

    /// The virtuals of the columns.
    pub fn cols<'a>(&self, rg: &'a Ragged) -> &'a [usize] {
        self.mirror().rows(rg)
    }

    /// The row of each virtual, `usize::MAX` where it has none.
    pub fn row_at<'a>(&self, rg: &'a Ragged) -> &'a [usize] {
        let pb = &rg.pairs[self.p];
        match self.transposed {
            true => &pb.pos_db,
            false => &pb.pos_da,
        }
    }

    /// The column of each virtual, `usize::MAX` where it has none.
    pub fn col_at<'a>(&self, rg: &'a Ragged) -> &'a [usize] {
        self.mirror().row_at(rg)
    }

    /// The same block for `(j, i)`.
    pub fn mirror(&self) -> Self {
        Self {
            i: self.j,
            j: self.i,
            p: self.p,
            transposed: !self.transposed,
        }
    }
}

/// The kept elements of the blocks `x`, `blocks[n]` the pattern of `x[n]`, as
/// one row vector: what a DIIS history stores of an amplitude vector. The rest
/// of a block is 0 in every iterate and error.
pub fn flatten_kept(blocks: &[&PairBlock], x: &[Array2<f64>]) -> Array2<f64> {
    let n = blocks.iter().map(|pb| pb.n_kept()).sum();
    let mut out = Array2::<f64>::zeros((1, n));
    let kept = x.iter().zip(blocks).flat_map(|(x, pb)| {
        let on = x.iter().zip(&pb.pat);
        on.filter_map(|(x, &on)| on.then_some(x))
    });
    for (o, x) in out.iter_mut().zip(kept) {
        *o = *x;
    }
    out
}

/// Inverse of [`flatten_kept`]: the blocks, 0 off the pattern.
pub fn unflatten_kept(blocks: &[&PairBlock], flat: &Array2<f64>) -> Vec<Array2<f64>> {
    let mut next = flat.iter();
    let mut block = |pb: &&PairBlock| {
        let mut b = Array2::<f64>::zeros(pb.j_blk.dim());
        for (x, _) in b.iter_mut().zip(&pb.pat).filter(|&(_, &on)| on) {
            *x = *next.next().expect("one value per kept element");
        }
        b
    };
    blocks.iter().map(&mut block).collect()
}

/// Collection of ragged pair blocks with index maps over both orders of a pair.
#[derive(Debug, Clone)]
pub struct Ragged {
    /// All pair blocks, in construction order.
    pub pairs: Vec<PairBlock>,
    /// The Fock matrix of the whole virtual space, once for every pair and
    /// shared with the localized spaces it comes from. The blocks on the
    /// virtuals of a pair are copied from it where a product needs them.
    pub f_vv: Arc<Array2<f64>>,
    /// The pairs `(i, k)` of each occupied `i`, in the order of `pairs`.
    first: HashMap<usize, Vec<PairRef>>,
    /// `Some` when the system is split over MPI ranks. `None` is the whole
    /// system on this process.
    pub share: Option<RaggedShare>,
}

/// One rank's share of a ragged system split over MPI ranks.
///
/// Every rank lists every block, so the index maps and the masks are whole,
/// but a block this rank does not own is hollow: its `j_blk` and `denom` are
/// empty. The PCG ([`solve_ragged_steered`]
/// and its callers) then keeps its vectors over the owned blocks only,
/// exchanges the search direction each iteration, and sums its dot products
/// over the ranks. The matvec computes the owned output blocks only and reads
/// any block of the (whole) search direction.
#[derive(Debug, Clone)]
pub struct RaggedShare {
    /// The MPI context the ranks reduce over.
    pub ctx: ferric_core::parallel::ParallelContext,
    /// Per block of `pairs`: this rank holds its integrals and solves for it.
    pub owned: Vec<bool>,
}

impl PairBlock {
    /// f64 values this block holds: its integrals and the energies of its
    /// denominators.
    pub fn held_elems(&self) -> usize {
        self.j_blk.len() + self.denom.row.len() + self.denom.col.len()
    }

    /// Zero the elements of `x` off the pattern of this block.
    pub(crate) fn project(&self, x: &mut Array2<f64>) {
        apply_pattern(x, &self.pat, self.db.len());
    }

    /// Kept elements of the block.
    pub fn n_kept(&self) -> usize {
        self.pat.iter().filter(|&&on| on).count()
    }

    /// The weight of each virtual of a square block (`da == db`): the union
    /// `1 − Π (1 − w)` of the weights `w` of the smooth cutoff over the kept
    /// elements it takes part in, 1 on a sharp mask and 0 for a virtual with
    /// none. It is as smooth as the weights are; the largest of them would
    /// have a kink where two cross. A matrix on the pair's
    /// domain that is not itself an amplitude is multiplied by the weights of
    /// its row and its column, so that a virtual enters the domain with no
    /// step.
    pub fn virtual_weights(&self) -> Vec<f64> {
        let mut w = Array2::<f64>::ones((self.da.len(), self.db.len()));
        self.denom.damp(&mut w);
        self.project(&mut w);
        // the product of the complements, per virtual
        let mut out = vec![1.0f64; self.da.len()];
        for ((r, c), &x) in w.indexed_iter() {
            out[r] *= 1.0 - x;
            if let Some(o) = out.get_mut(c) {
                *o *= 1.0 - x;
            }
        }
        out.iter_mut().for_each(|o| *o = 1.0 - *o);
        out
    }

    /// Bytes of the level shift.
    fn shift_bytes(&self) -> usize {
        std::mem::size_of_val(&self.denom.shift[..])
    }

    /// Heap bytes this block holds (Vec capacities, array lengths), the level
    /// shift included; the struct itself is counted by its owner's
    /// `Vec<PairBlock>`.
    pub fn heap_bytes(&self) -> usize {
        let us = std::mem::size_of::<usize>();
        let f = std::mem::size_of::<f64>();
        us * (self.da.capacity()
            + self.db.capacity()
            + self.pos_da.capacity()
            + self.pos_db.capacity())
            + self.pat.capacity()
            + f * self.held_elems()
            + self.shift_bytes()
    }

    /// The most [`PairBlock::heap_bytes`] a block on `nc` candidates of `nv`
    /// virtuals can hold; with a `smooth` cutoff every element may have a shift.
    pub(crate) fn most_heap_bytes(nc: usize, nv: usize, smooth: bool) -> usize {
        let (us, f) = (std::mem::size_of::<usize>(), std::mem::size_of::<f64>());
        let shifts = if smooth { nc * (nc + 1) / 2 } else { 0 };
        nc * nc * (f + 1)
            + shifts * std::mem::size_of::<(u32, f64)>()
            + 2 * nc * (us + f)
            + 2 * nv * us
    }
}

impl Ragged {
    /// The ragged system of `pairs`, in that order, with the Fock matrix `f_vv`
    /// of the whole virtual space. A pair listed in one order only stands for
    /// both: the block of `(j, i)` is that of `(i, j)` transposed.
    pub fn from_pairs(mut pairs: Vec<PairBlock>, f_vv: impl Into<Arc<Array2<f64>>>) -> Self {
        pairs.shrink_to_fit();
        let mut first: HashMap<usize, Vec<PairRef>> = HashMap::new();
        let stored: HashSet<(usize, usize)> = pairs.iter().map(|pb| (pb.i, pb.j)).collect();
        for (p, pb) in pairs.iter().enumerate() {
            let own = PairRef {
                i: pb.i,
                j: pb.j,
                p,
                transposed: false,
            };
            let other = (!stored.contains(&(pb.j, pb.i))).then_some(own.mirror());
            for r in std::iter::once(own).chain(other) {
                first.entry(r.i).or_default().push(r);
            }
        }
        first.values_mut().for_each(Vec::shrink_to_fit);
        Ragged {
            pairs,
            f_vv: f_vv.into(),
            first,
            share: None,
        }
    }

    /// The virtual Fock matrix on the virtuals `dom`: a copy, or the matrix
    /// itself where `dom` is all of them.
    pub(crate) fn fock_on(&self, dom: &[usize]) -> Cow<'_, Array2<f64>> {
        match dom.len() == self.f_vv.nrows() {
            true => Cow::Borrowed(&*self.f_vv),
            false => Cow::Owned(Array2::from_shape_fn((dom.len(), dom.len()), |(r, c)| {
                self.f_vv[(dom[r], dom[c])]
            })),
        }
    }

    /// The pairs `(i, k)`, in the order of `pairs`.
    pub fn with_first(&self, i: usize) -> &[PairRef] {
        self.first.get(&i).map_or(&[], Vec::as_slice)
    }

    /// The most virtuals a pair has.
    pub(crate) fn widest(&self) -> usize {
        let of = |pb: &PairBlock| pb.da.len().max(pb.db.len());
        self.pairs.iter().map(of).max().unwrap_or(0)
    }

    /// The occupied orbitals with a pair.
    pub(crate) fn occupied(&self) -> impl Iterator<Item = usize> + '_ {
        self.first.keys().copied()
    }

    /// Stored block `p`, for the pair it is stored as.
    pub(crate) fn stored(&self, p: usize) -> PairRef {
        PairRef {
            i: self.pairs[p].i,
            j: self.pairs[p].j,
            p,
            transposed: false,
        }
    }

    /// Whether no pair has a block of its own for both orders.
    pub fn holds_pairs_once(&self) -> bool {
        let once = |p| self.orders(p) == 2 || self.pairs[p].i == self.pairs[p].j;
        (0..self.pairs.len()).all(once)
    }

    /// Bytes of the largest copy [`Self::fock_on`] makes for block `p`.
    pub(crate) fn fock_copy_bytes(&self, p: usize) -> usize {
        let copy = |dom: &[usize]| match dom.len() == self.f_vv.nrows() {
            true => 0,
            false => 8 * dom.len() * dom.len(),
        };
        copy(&self.pairs[p].da).max(copy(&self.pairs[p].db))
    }

    /// The block of the ordered pair `(i, j)`.
    pub fn find(&self, i: usize, j: usize) -> Option<PairRef> {
        self.with_first(i).iter().copied().find(|r| r.j == j)
    }

    /// The ordered pairs block `p` stands for: 2, or 1 for a pair `(i, i)` and
    /// where the mirror has a block of its own.
    pub fn orders(&self, p: usize) -> usize {
        let pb = &self.pairs[p];
        let other = self.find(pb.j, pb.i);
        1 + usize::from(other.is_some_and(|r| r.transposed))
    }

    /// The weight of block `p` in a sum over ordered pairs.
    pub fn weight(&self, p: usize) -> f64 {
        self.orders(p) as f64
    }

    /// The part of block `p` in the inner product of two vectors over ordered
    /// pairs, from its blocks `a` and `b` in them.
    fn weighted_dot<S, T>(&self, p: usize, a: &ArrayBase<S, Ix2>, b: &ArrayBase<T, Ix2>) -> f64
    where
        S: Data<Elem = f64>,
        T: Data<Elem = f64>,
    {
        (a * b).sum() * self.weight(p)
    }

    /// Every ordered pair: the stored blocks in order, each followed by its
    /// mirror where that has no block of its own.
    pub fn ordered(&self) -> Vec<PairRef> {
        let mut out = Vec::with_capacity(2 * self.pairs.len());
        for p in 0..self.pairs.len() {
            let own = self.stored(p);
            out.push(own);
            if self.orders(p) == 2 {
                out.push(own.mirror());
            }
        }
        out
    }

    /// The blocks `of` of every ordered pair ([`Self::ordered`]), row-major: the
    /// vectors [`ring_product`] works on.
    pub fn ordered_blocks(&self, of: impl Fn(&PairBlock) -> &Array2<f64>) -> Vec<Array2<f64>> {
        let block = |r: &PairRef| r.owned(of(&self.pairs[r.p]));
        self.ordered().iter().map(block).collect()
    }

    /// Whether this rank holds block `p`'s integrals (always, without a
    /// share).
    pub fn owns(&self, p: usize) -> bool {
        self.share.as_ref().is_none_or(|s| s.owned[p])
    }

    /// A sum this rank took over its owned blocks, summed over the ranks
    /// (itself without a share). Call from the rank's serial point.
    pub fn sum_over_ranks(&self, local: f64) -> f64 {
        match &self.share {
            None => local,
            Some(s) => {
                let mut v = [local];
                s.ctx.all_reduce_sum(&mut v);
                v[0]
            }
        }
    }

    /// `Σ x_ij[a, b] y_ij[a, b]` over the ordered pairs of the whole system: over
    /// the owned blocks, summed over the ranks.
    pub fn dot(&self, x: &[Array2<f64>], y: &[Array2<f64>]) -> f64 {
        match &self.share {
            None => self.weighted(x, y, |_| true).into_iter().sum(),
            Some(s) => {
                let per_block = self.weighted(x, y, |p| s.owned[p]);
                self.sum_over_ranks(per_block.into_iter().sum())
            }
        }
    }

    /// The products of the blocks of `x` and `y` that `mine` names, each with
    /// its [`Self::weight`]: in parallel, returned in block order, so that their
    /// sum is bitwise the serial one.
    fn weighted(
        &self,
        x: &[Array2<f64>],
        y: &[Array2<f64>],
        mine: impl Fn(usize) -> bool + Sync + Send,
    ) -> Vec<f64> {
        x.par_iter()
            .zip(y.par_iter())
            .enumerate()
            .filter(|(p, _)| mine(*p))
            .map(|(p, (a, b))| self.weighted_dot(p, a, b))
            .collect()
    }

    /// A zero amplitude vector over the owned blocks (hollow elsewhere).
    fn owned_zeros(&self) -> Vec<Array2<f64>> {
        self.pairs
            .iter()
            .enumerate()
            .map(|(p, pb)| {
                if self.owns(p) {
                    Array2::zeros((pb.da.len(), pb.db.len()))
                } else {
                    Array2::zeros((0, 0))
                }
            })
            .collect()
    }

    /// Make `v` whole on this rank: give every block it does not own its
    /// full shape and fill it with its owner's values. Nothing without a
    /// share.
    fn spread(&self, v: &mut [Array2<f64>]) {
        let Some(s) = &self.share else { return };
        for ((b, pb), &own) in v.iter_mut().zip(&self.pairs).zip(&s.owned) {
            if !own && b.dim() != (pb.da.len(), pb.db.len()) {
                *b = Array2::zeros((pb.da.len(), pb.db.len()));
            }
        }
        let t0 = std::time::Instant::now();
        crate::ragged_transport::exchange_blocks(&s.ctx, v, &s.owned);
        let elems: usize = v.iter().map(Array2::len).sum();
        SPREAD_CALLS.fetch_add(1, Ordering::Relaxed);
        SPREAD_ELEMS.fetch_add(elems as u64, Ordering::Relaxed);
        SPREAD_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Heap bytes the ragged system holds: every block's storage, the
    /// `pairs` vector, and the two index maps (bucket entries plus their
    /// index vectors; the hash table's control bytes are approximated as
    /// one byte per bucket). The virtual Fock matrix is that of the localized
    /// spaces and is not counted again.
    pub fn heap_bytes(&self) -> usize {
        let map_bytes = |m: &HashMap<usize, Vec<PairRef>>| {
            let entry = std::mem::size_of::<(usize, Vec<PairRef>)>() + 1;
            m.capacity() * entry
                + m.values()
                    .map(|v| v.capacity() * std::mem::size_of::<PairRef>())
                    .sum::<usize>()
        };
        self.pairs.capacity() * std::mem::size_of::<PairBlock>()
            + self.pairs.iter().map(PairBlock::heap_bytes).sum::<usize>()
            + map_bytes(&self.first)
    }
}

impl Ragged {
    /// Bytes of the level shifts of a smooth cutoff, part of
    /// [`Self::heap_bytes`]: 16 for two elements `(a, b)` and `(b, a)` in the
    /// switch.
    pub fn shift_bytes(&self) -> usize {
        self.pairs.iter().map(PairBlock::shift_bytes).sum()
    }
}

/// At most what the complete pattern over `no` occupied orbitals holds beside
/// its elements: the block structs and the index map of
/// [`Ragged::heap_bytes`], and the array headers of one
/// [`amplitude_vector_bytes`]. A vector that grew has up to the next power of two
/// of entries.
pub fn complete_header_bytes(no: usize) -> usize {
    use std::mem::size_of;
    let pairs = no.saturating_mul(no + 1) / 2;
    let buckets = 2 * (no + 1).next_power_of_two();
    let refs = no.saturating_mul(no.next_power_of_two().max(4));
    pairs.next_power_of_two() * size_of::<PairBlock>()
        + pairs * size_of::<Array2<f64>>()
        + buckets * (size_of::<(usize, Vec<PairRef>)>() + 1)
        + refs.saturating_mul(size_of::<PairRef>())
}

/// Bytes of ONE amplitude-shaped block vector over `rg` (one `|Da|×|Db|`
/// f64 block per pair plus the outer `Vec`).
pub fn amplitude_vector_bytes(rg: &Ragged) -> usize {
    rg.pairs.len() * std::mem::size_of::<Array2<f64>>()
        + rg.pairs
            .iter()
            .map(|pb| pb.da.len() * pb.db.len() * std::mem::size_of::<f64>())
            .sum::<usize>()
}

/// The PCG iteration vectors an in-memory solve holds: `t`, `r`, `p`, `ap`.
/// The preconditioned residual `r / denom` is formed where it is read.
pub const PCG_RESIDENT_VECTORS: usize = 4;

/// The amplitude-shaped vectors a solve holds with `t`, `r` and `ap` on
/// scratch disk: the search direction `p`, which the matvec reads at random,
/// and two buffers of one panel (at most a quarter of a vector each, or one
/// block where that is larger); after the loop, `t` and the energy's `A t`.
pub const PCG_OFF_MEMORY_VECTORS: usize = 2;

/// The amplitude-shaped vectors the smallest tier of a solve holds under the
/// storage policy: [`PCG_RESIDENT_VECTORS`] when `[memory] storage` keeps
/// tensors in memory or the system is `shared` over MPI ranks (whose vectors
/// always are), else [`PCG_OFF_MEMORY_VECTORS`]. Call it on the thread that
/// drives the run.
pub fn pcg_least_vectors(shared: bool) -> usize {
    use ferric_tensors::store::StoragePolicy;
    match crate::local_memory::local_storage_policy() {
        Ok(StoragePolicy::Memory) => PCG_RESIDENT_VECTORS,
        _ if shared => PCG_RESIDENT_VECTORS,
        _ => PCG_OFF_MEMORY_VECTORS,
    }
}

/// Bytes a ragged PCG solve holds BESIDES its plan: the ragged system `rg`
/// itself, the [`PCG_RESIDENT_VECTORS`] iteration vectors, what one worker of the
/// matvec holds, and the CG coefficient trace (two f64 per iteration, at most
/// `max_iter`). More workers take what the budget leaves.
///
/// Under a [`RaggedShare`] the vectors cover the owned blocks, and two of
/// them (the search direction during the solve, the amplitudes at its end)
/// also the blocks of the other ranks.
pub fn solve_resident_bytes(rg: &Ragged, max_iter: usize) -> usize {
    beside_vectors(rg) + pcg_vector_bytes(rg) + 2 * std::mem::size_of::<f64>() * max_iter
}

/// What a solve holds beside its vectors: the pair blocks and one worker of the
/// matvec.
fn beside_vectors(rg: &Ragged) -> usize {
    rg.heap_bytes() + worker_bytes(rg)
}

/// Bytes of the PCG iteration vectors: [`PCG_RESIDENT_VECTORS`] whole ones,
/// or under a [`RaggedShare`] that many over the owned blocks plus two over
/// the other ranks' blocks.
fn pcg_vector_bytes(rg: &Ragged) -> usize {
    let whole = amplitude_vector_bytes(rg);
    let Some(s) = &rg.share else {
        return PCG_RESIDENT_VECTORS * whole;
    };
    // a block of another rank is empty, but has its header in every vector
    let elements: usize = rg
        .pairs
        .iter()
        .zip(&s.owned)
        .filter(|&(_, &o)| o)
        .map(|(pb, _)| pb.da.len() * pb.db.len() * std::mem::size_of::<f64>())
        .sum();
    let own = elements + rg.pairs.len() * std::mem::size_of::<Array2<f64>>();
    PCG_RESIDENT_VECTORS * own + 2 * whole.saturating_sub(own)
}

/// [`solve_resident_bytes`] of the smallest tier the storage policy allows
/// ([`pcg_least_vectors`]).
pub fn solve_least_bytes(rg: &Ragged, max_iter: usize) -> usize {
    let tier = match pcg_least_vectors(rg.share.is_some()) {
        PCG_RESIDENT_VECTORS => Tier::Memory,
        _ => Tier::Disk,
    };
    solve_bytes_at(rg, max_iter, tier)
}

/// [`solve_resident_bytes`] with the vectors `t`, `r`, `ap` at `tier`.
pub fn solve_bytes_at(rg: &Ragged, max_iter: usize, tier: Tier) -> usize {
    match tier {
        Tier::Memory => solve_resident_bytes(rg, max_iter),
        _ => {
            beside_vectors(rg)
                + PCG_OFF_MEMORY_VECTORS * amplitude_vector_bytes(rg)
                + 2 * std::mem::size_of::<f64>() * max_iter
        }
    }
}

/// Warn, and record, that a solve over `rg` goes on over `budget_bytes`
/// ([`go_on_over_budget`]). Call it before the solve; it refuses nothing. The
/// need is what the run holds: `beside_bytes` of the caller (its RI factor), and
/// [`solve_bytes_at`] for at most `max_iter` iterations at the tier [`pcg_place`]
/// takes. `who` names the method. Returns the need.
///
/// [`go_on_over_budget`]: ferric_core::memory::choices::go_on_over_budget
pub fn note_solve_over_budget(
    who: &str,
    rg: &Ragged,
    max_iter: usize,
    beside_bytes: usize,
    budget_bytes: usize,
) -> usize {
    let tier = pcg_place(rg, budget_bytes).tier;
    let need = beside_bytes.saturating_add(solve_bytes_at(rg, max_iter, tier));
    if need > budget_bytes {
        let gb = |b: usize| b as f64 / 1e9;
        let what = format!(
            "{who} pair solve (RI factor and metric {:.3} GB, {} pair blocks {:.3} GB, \
             solver vectors of {:.3} GB each)",
            gb(beside_bytes),
            rg.pairs.len(),
            gb(rg.heap_bytes()),
            gb(amplitude_vector_bytes(rg)),
        );
        ferric_core::memory::choices::go_on_over_budget(&what, need, budget_bytes);
    }
    need
}

/// Where a solve keeps its vectors `t`, `r`, `ap`, and the elements one panel of
/// them may hold on disk. The solution is the same bits for every value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcgPlace {
    /// Memory or scratch disk.
    pub tier: Tier,
    /// Most elements of one panel, one read or write of one vector. At least
    /// one block goes in a panel, and at most a quarter of the vector (or one
    /// block).
    pub panel_elems: usize,
}

impl From<Tier> for PcgPlace {
    /// `tier`, with the widest panels.
    fn from(tier: Tier) -> Self {
        Self {
            tier,
            panel_elems: usize::MAX,
        }
    }
}

/// [`pcg_tier`], and panels the budget has room for: two buffers of one panel
/// beside the pair blocks and the search direction. A function of the pattern
/// and `budget_bytes`. A budget of [`solve_least_bytes`] or more gives the
/// widest panels; below it they shrink to one block.
pub fn pcg_place(rg: &Ragged, budget_bytes: usize) -> PcgPlace {
    PcgPlace {
        tier: pcg_tier(rg, budget_bytes),
        panel_elems: pcg_panel_elems(rg, budget_bytes),
    }
}

fn pcg_panel_elems(rg: &Ragged, budget_bytes: usize) -> usize {
    let held = beside_vectors(rg) + amplitude_vector_bytes(rg);
    budget_bytes.saturating_sub(held) / (2 * std::mem::size_of::<f64>())
}

/// The blocks of an off-memory PCG vector in panels: consecutive blocks up to
/// a quarter of the vector, at least one. A function of the pattern alone.
pub(crate) fn pcg_panels(rg: &Ragged) -> Vec<(usize, usize)> {
    pcg_panels_within(rg, usize::MAX)
}

/// [`pcg_panels`] of at most `elems` elements, or one block.
fn pcg_panels_within(rg: &Ragged, elems: usize) -> Vec<(usize, usize)> {
    panels_within(block_lens(&rg.pairs), elems)
}

/// Panels of consecutive blocks of `lens` elements: up to a quarter of all and
/// at most `elems`, or one block.
pub(crate) fn panels_within(lens: Vec<usize>, elems: usize) -> Vec<(usize, usize)> {
    let quarter = lens.iter().sum::<usize>().div_ceil(4);
    row_panels(lens, quarter.min(elems))
}

/// The passes of a solve over the blocks of its vectors ([`stream_panels`]).
pub(crate) struct Passes {
    /// The blocks of each panel, `(first, end)`.
    pub(crate) panels: Vec<(usize, usize)>,
    /// Overlap computing and IO, with two panels of a vector in memory.
    pub(crate) ahead: bool,
}

impl Passes {
    /// Every block at once in memory. On disk the two buffers of
    /// [`pcg_panels_within`] are cut in half, so that each of the two vectors a
    /// pass may walk has one panel in use and one on its way, each of at most
    /// [`STREAM_BUFFER_BYTES`]; when a block does not fit half a buffer, whole
    /// buffers and no overlap.
    pub(crate) fn at(rg: &Ragged, at: PcgPlace) -> Self {
        Self::over(block_lens(&rg.pairs), at)
    }

    /// [`Self::at`] for blocks of `lens` elements.
    pub(crate) fn over(lens: Vec<usize>, at: PcgPlace) -> Self {
        if at.tier == Tier::Memory {
            return Self {
                panels: vec![(0, lens.len())],
                ahead: false,
            };
        }
        let half = lens.iter().sum::<usize>().div_ceil(4).min(at.panel_elems) / 2;
        let largest = lens.iter().copied().max().unwrap_or(0);
        let ahead = largest <= half;
        let width = half.min(largest.max(STREAM_BUFFER_BYTES / 8));
        Self {
            panels: match ahead {
                true => row_panels(lens, width),
                false => panels_within(lens, at.panel_elems),
            },
            ahead,
        }
    }
}

/// Where the PCG vectors `t`, `r`, `ap` of a solve over `rg` live: in memory
/// when `budget_bytes` holds them beside the pair blocks and `p`, else on
/// scratch disk, or as `[memory] storage` says. The iterates are the same
/// bits on either tier. Never refuses: the drivers gate the solve themselves,
/// against [`solve_least_bytes`]. A system split over ranks stays in memory.
pub fn pcg_tier(rg: &Ragged, budget_bytes: usize) -> Tier {
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};
    use ferric_tensors::store::StoragePolicy;
    if rg.share.is_some() {
        return Tier::Memory;
    }
    let vector = amplitude_vector_bytes(rg) / 8;
    let panel = pcg_panels(rg)
        .iter()
        .map(|&(p0, p1)| block_lens(&rg.pairs[p0..p1]).iter().sum::<usize>())
        .max()
        .unwrap_or(0);
    let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, "ragged PCG");
    plan.reserve(
        "pair blocks and one matvec worker",
        beside_vectors(rg) / 8,
        Lifetime::Resident,
    );
    plan.reserve("search direction", vector, Lifetime::Resident);
    // On disk at most two of them have a panel in memory at a time.
    let want = StoreWant::new("PCG vectors t, r, ap", 3 * vector, 1, panel);
    match crate::local_memory::decide_local_stores(&mut plan, &[want]) {
        Ok(d) if d[0].tier == Tier::Memory => Tier::Memory,
        Err(_)
            if matches!(
                crate::local_memory::local_storage_policy(),
                Ok(StoragePolicy::Memory)
            ) =>
        {
            Tier::Memory
        }
        _ => Tier::Disk,
    }
}

/// Elements of each block, in block order.
pub(crate) fn block_lens(pairs: &[PairBlock]) -> Vec<usize> {
    pairs.iter().map(|pb| pb.da.len() * pb.db.len()).collect()
}

/// Rows and columns of each block, in block order.
fn block_dims(pairs: &[PairBlock]) -> Vec<(usize, usize)> {
    pairs.iter().map(|pb| (pb.da.len(), pb.db.len())).collect()
}

/// The blocks of shapes `dims` in `flat`, which holds them packed and row-major.
pub(crate) fn block_views<'a>(
    mut flat: &'a [f64],
    dims: &[(usize, usize)],
) -> Vec<ArrayView2<'a, f64>> {
    let mut out = Vec::with_capacity(dims.len());
    for &dim in dims {
        let (block, rest) = flat.split_at(dim.0 * dim.1);
        out.push(ArrayView2::from_shape(dim, block).expect("the block's length"));
        flat = rest;
    }
    out
}

/// The blocks of the panel `(p0, p1)`, packed in `flat`.
fn panel_views<'f>(
    rg: &Ragged,
    (p0, p1): (usize, usize),
    flat: &'f [f64],
) -> Vec<ArrayView2<'f, f64>> {
    block_views(flat, &block_dims(&rg.pairs[p0..p1]))
}

/// [`block_views`], to write through.
fn block_views_mut<'a>(
    mut flat: &'a mut [f64],
    dims: &[(usize, usize)],
) -> Vec<ArrayViewMut2<'a, f64>> {
    let mut out = Vec::with_capacity(dims.len());
    for &dim in dims {
        let (block, rest) = std::mem::take(&mut flat).split_at_mut(dim.0 * dim.1);
        out.push(ArrayViewMut2::from_shape(dim, block).expect("the block's length"));
        flat = rest;
    }
    out
}

/// Write `blocks` as the consecutive blocks of `st` from `p0` on, row-major:
/// one write on disk, packed in `buf`; in place in memory.
pub(crate) fn write_blocks(
    st: &mut RaggedStore<'static>,
    p0: usize,
    blocks: &[Array2<f64>],
    buf: &mut Vec<f64>,
) -> Result<(), FerricError> {
    let fits = |(k, b): (usize, &Array2<f64>)| b.len() == st.row_len(p0 + k);
    if p0 + blocks.len() > st.rows() || !blocks.iter().enumerate().all(fits) {
        return Err(FerricError::General(format!(
            "{}: blocks {p0}..{} do not have the stored lengths",
            st.what(),
            p0 + blocks.len()
        )));
    }
    st.update_rows((p0, blocks.len()), false, buf, |mut flat| {
        for b in blocks {
            let (dst, rest) = std::mem::take(&mut flat).split_at_mut(b.len());
            let mut dst = ArrayViewMut2::from_shape(b.dim(), dst).expect("the block's length");
            dst.assign(b);
            flat = rest;
        }
    })
}

/// Every block of `st`, whose rows are blocks of shapes `dims`, read a panel at
/// a time.
pub(crate) fn read_all_blocks(
    st: &RaggedStore<'static>,
    dims: &[(usize, usize)],
    passes: &Passes,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let mut out = Vec::with_capacity(dims.len());
    let lanes = vec![st.read_lane(&passes.panels)?];
    stream_panels(lanes, passes.ahead, |k, flat, _| {
        let (p0, p1) = passes.panels[k];
        let views = block_views(flat[0], &dims[p0..p1]);
        out.par_extend(views.par_iter().map(|b| b.to_owned()));
        Ok(())
    })?;
    Ok(out)
}

/// Copy `blocks` into `flat`, packed.
fn pack_blocks(blocks: &[Array2<f64>], flat: &mut [f64], pairs: &[PairBlock]) {
    block_views_mut(flat, &block_dims(pairs))
        .par_iter_mut()
        .zip(blocks)
        .for_each(|(dst, b)| {
            assert_eq!(dst.dim(), b.dim(), "ragged PCG: block shape");
            dst.assign(b);
        });
}

/// A PCG vector the loop walks one panel of blocks at a time, in memory or on
/// scratch disk ([`RaggedStore`]). On disk a panel is one read or one write.
enum PanelVector<'a> {
    Memory(Vec<Array2<f64>>),
    Stored(&'a Ragged, RaggedStore<'static>),
}

impl<'a> PanelVector<'a> {
    fn store(rg: &Ragged, what: &str, tier: Tier) -> Result<RaggedStore<'static>, FerricError> {
        RaggedStore::new(&block_lens(&rg.pairs), rg.pairs.len(), what, tier)
    }

    fn new(
        rg: &'a Ragged,
        blocks: Vec<Array2<f64>>,
        what: &str,
        tier: Tier,
        passes: &Passes,
    ) -> Result<Self, FerricError> {
        if tier == Tier::Memory {
            return Ok(Self::Memory(blocks));
        }
        let mut st = Self::store(rg, what, tier)?;
        let lanes = vec![st.write_lane(&passes.panels, false)?];
        stream_panels(lanes, passes.ahead, |k, _, flat| {
            let (p0, p1) = passes.panels[k];
            pack_blocks(&blocks[p0..p1], flat[0], &rg.pairs[p0..p1]);
            Ok(())
        })?;
        st.finish_writes()?;
        Ok(Self::Stored(rg, st))
    }

    /// Zeros; on disk a new file, which reads as zeros without a write.
    fn zeros(rg: &'a Ragged, what: &str, tier: Tier) -> Result<Self, FerricError> {
        if tier == Tier::Memory {
            return Ok(Self::Memory(rg.owned_zeros()));
        }
        let mut st = Self::store(rg, what, tier)?;
        st.finish_writes()?;
        Ok(Self::Stored(rg, st))
    }

    /// `f(panel, blocks)` for every panel.
    fn read(
        &self,
        passes: &Passes,
        mut f: impl FnMut((usize, usize), &[ArrayView2<'_, f64>]),
    ) -> Result<(), FerricError> {
        match self {
            Self::Memory(v) => {
                for &(p0, p1) in &passes.panels {
                    let views: Vec<_> = v[p0..p1].iter().map(|b| b.view()).collect();
                    f((p0, p1), &views);
                }
                Ok(())
            }
            Self::Stored(rg, st) => {
                let lanes = vec![st.read_lane(&passes.panels)?];
                stream_panels(lanes, passes.ahead, |k, flat, _| {
                    let pan = passes.panels[k];
                    f(pan, &panel_views(rg, pan, flat[0]));
                    Ok(())
                })
            }
        }
    }

    /// `f(panel, blocks, other)` changes the blocks of every panel in place,
    /// beside those of `other` (none without it).
    fn update(
        &mut self,
        other: Option<&Self>,
        passes: &Passes,
        mut f: impl FnMut((usize, usize), &mut [ArrayViewMut2<'_, f64>], &[ArrayView2<'_, f64>]),
    ) -> Result<(), FerricError> {
        match self {
            Self::Memory(v) => {
                for &(p0, p1) in &passes.panels {
                    let mut views: Vec<_> = v[p0..p1].iter_mut().map(|b| b.view_mut()).collect();
                    let beside: Vec<_> = match other {
                        Some(Self::Memory(o)) => o[p0..p1].iter().map(|b| b.view()).collect(),
                        Some(Self::Stored(..)) => return Err(apart()),
                        None => Vec::new(),
                    };
                    f((p0, p1), &mut views, &beside);
                }
                Ok(())
            }
            Self::Stored(rg, st) => {
                let mut lanes = vec![st.write_lane(&passes.panels, true)?];
                match other {
                    Some(Self::Stored(_, o)) => lanes.push(o.read_lane(&passes.panels)?),
                    Some(Self::Memory(_)) => return Err(apart()),
                    None => {}
                }
                stream_panels(lanes, passes.ahead, |k, beside, flat| {
                    let (p0, p1) = passes.panels[k];
                    let dims = block_dims(&rg.pairs[p0..p1]);
                    let beside = beside.first().map(|o| block_views(o, &dims));
                    f(
                        (p0, p1),
                        &mut block_views_mut(flat[0], &dims),
                        &beside.unwrap_or_default(),
                    );
                    Ok(())
                })?;
                st.finish_writes()
            }
        }
    }

    /// `f(panel, blocks)` replaces every block of every panel; it does not see
    /// their old values.
    fn write(
        &mut self,
        passes: &Passes,
        mut f: impl FnMut((usize, usize), &mut [Array2<f64>]),
    ) -> Result<(), FerricError> {
        match self {
            Self::Memory(v) => {
                for &(p0, p1) in &passes.panels {
                    f((p0, p1), &mut v[p0..p1]);
                }
                Ok(())
            }
            Self::Stored(rg, st) => {
                let lanes = vec![st.write_lane(&passes.panels, false)?];
                stream_panels(lanes, passes.ahead, |k, _, flat| {
                    let (p0, p1) = passes.panels[k];
                    let mut blocks = vec![Array2::zeros((0, 0)); p1 - p0];
                    f((p0, p1), &mut blocks);
                    pack_blocks(&blocks, flat[0], &rg.pairs[p0..p1]);
                    Ok(())
                })?;
                st.finish_writes()
            }
        }
    }

    fn into_blocks(self, passes: &Passes) -> Result<Vec<Array2<f64>>, FerricError> {
        match self {
            Self::Memory(v) => Ok(v),
            Self::Stored(rg, st) => read_all_blocks(&st, &block_dims(&rg.pairs), passes),
        }
    }
}

fn apart() -> FerricError {
    FerricError::General("ragged PCG: its vectors are on different tiers".into())
}

/// Build one pair's ragged block over a CANDIDATE index subset: `g` is
/// (cand.len(), cand.len()) with local indices mapping to the global
/// virtual indices `cand[..]`. Every Eq-8-retained element is guaranteed
/// inside the candidate square when `cand` comes from the Schwarz screen
/// (the bound never underestimates), so this is exact, not approximate.
#[allow(clippy::too_many_arguments)]
pub fn pair_block_from_g_cand(
    i: usize,
    j: usize,
    g: &Array2<f64>,
    cand: &[usize],
    nv_full: usize,
    fo: &[f64],
    fv: &[f64],
    eps: f64,
) -> Option<PairBlock> {
    pair_block_from_g_cand_gated(i, j, g, g, cand, nv_full, fo, fv, eps)
}

/// [`pair_block_from_g_cand`] with the Eq-8 test applied to a SEPARATE
/// gate quantity `gate` (same shape as `g`): element (a,b) is retained iff
/// `|gate[a,b]| > eps || |gate[b,a]| > eps` (or `eps == 0`), while the
/// retained integral values still come from `g`. `gate = g` is exactly
/// [`pair_block_from_g_cand`] (it delegates here with the same reads, so
/// every molecular caller is byte-identical — pinned by
/// `gated_with_gate_equal_to_g_is_bitwise_the_original`).
///
/// Seam for ferric-pbc's Gamma LMP2, where the raw integral carries a
/// distance-independent uniform-field term and a future gate may threshold
/// on the integral MINUS that term (prototypes/pbc/FINDINGS.md Iteration 5,
/// recommendation 6). No such gate is implemented here.
#[allow(clippy::too_many_arguments)]
pub fn pair_block_from_g_cand_gated(
    i: usize,
    j: usize,
    g: &Array2<f64>,
    gate: &Array2<f64>,
    cand: &[usize],
    nv_full: usize,
    fo: &[f64],
    fv: &[f64],
    eps: f64,
) -> Option<PairBlock> {
    let _ = nv_full;
    assert_eq!(
        g.dim(),
        gate.dim(),
        "pair_block_from_g_cand_gated: gate shape differs from g"
    );
    pack_kept((i, j), g, &ElementGate { gate, eps }, cand, (fo, fv))
}

/// Which elements of a candidate square stay: those with `|gate| > eps` in either
/// order of the virtuals, all of them at `eps == 0`.
struct ElementGate<'a> {
    gate: &'a Array2<f64>,
    eps: f64,
}

impl ElementGate<'_> {
    fn keeps(&self, a: usize, b: usize) -> bool {
        self.eps == 0.0 || self.gate[(a, b)].abs() > self.eps || self.gate[(b, a)].abs() > self.eps
    }

    /// The rows and the columns of the square with a kept element.
    fn kept_axes(&self) -> (Vec<usize>, Vec<usize>) {
        let nv = self.gate.nrows();
        let mut any_a = vec![false; nv];
        let mut any_b = vec![false; nv];
        for a in 0..nv {
            for b in 0..nv {
                if self.keeps(a, b) {
                    any_a[a] = true;
                    any_b[b] = true;
                }
            }
        }
        let axis = |any: Vec<bool>| -> Vec<usize> { (0..nv).filter(|&k| any[k]).collect() };
        (axis(any_a), axis(any_b))
    }
}

/// The block of pair `(i, j)` with the elements of `g` that `kept` keeps, on the
/// rows and columns that hold one. `None` when nothing is kept.
fn pack_kept(
    (i, j): (usize, usize),
    g: &Array2<f64>,
    kept: &ElementGate<'_>,
    cand: &[usize],
    (fo, fv): (&[f64], &[f64]),
) -> Option<PairBlock> {
    // local (candidate-space) retained axes -> GLOBAL virtual indices
    let (da_loc, db_loc) = kept.kept_axes();
    if da_loc.is_empty() {
        return None;
    }
    let da: Vec<usize> = da_loc.iter().map(|&a| cand[a]).collect();
    let db: Vec<usize> = db_loc.iter().map(|&b| cand[b]).collect();
    let (na, nb) = (da.len(), db.len());
    let mut pat = vec![false; na * nb];
    let mut j_blk = Array2::<f64>::zeros((na, nb));
    for (r, &al) in da_loc.iter().enumerate() {
        for (c, &bl) in db_loc.iter().enumerate() {
            if kept.keeps(al, bl) {
                pat[r * nb + c] = true;
                // (ia|ib) is symmetric, the product that made it to rounding only
                j_blk[(r, c)] = match i == j {
                    true => 0.5 * (g[(al, bl)] + g[(bl, al)]),
                    false => g[(al, bl)],
                };
            }
        }
    }
    let denom = Denominators {
        row: da.iter().map(|&a| fv[a]).collect(),
        col: db.iter().map(|&b| fv[b]).collect(),
        occ: [fo[i], fo[j]],
        shift: LevelShift::default(),
    };
    let nv_glob = fv.len();
    let position = |dom: &[usize]| position_map(dom, nv_glob).expect("domain within the virtuals");
    let (pos_da, pos_db) = (position(&da), position(&db));
    Some(PairBlock {
        i,
        j,
        da,
        db,
        pat,
        j_blk,
        denom,
        pos_da,
        pos_db,
    })
}

/// The Fock-propagated gate of one pair block (the `fock_screen` option of
/// the amplitude-threshold LMP2): over the candidate square of `g = J_ij`,
///
/// `g̃ = g + F' t⁰ + t⁰ F'`,  `t⁰ = −g/Δ`,  `F' = F_vv[cand, cand]` with its
/// diagonal removed, `Δ_ab = f_aa + f_bb − f_ii − f_jj`,
///
/// so `−g̃/Δ` is one Jacobi step of the pair's amplitude equation from the
/// diagonal estimate with the VIRTUAL off-diagonal Fock coupling switched on
/// (crates/ferric-mp2/theory.md §12.6). The returned gate is
/// `max(|g|, |g̃|/κ)` elementwise, for [`pair_block_from_g_cand_gated`] at
/// the same ε: an element is kept when Eq 8 keeps it OR its dressed integral
/// clears κε. The union never drops an Eq-8 element, the gate is symmetric
/// under the pair transpose (`gate(gᵀ) = gate(g)ᵀ`, since `Δ` and the two
/// Fock products swap), and the retained values still come from `g`.
///
/// Pair-local by construction: it reads only this pair's candidate square
/// and the virtual Fock block on it (two `|C|³` GEMMs). The occupied
/// off-diagonal couplings need other pairs' integrals: a smooth cutoff reads
/// them as a gate of their own ([`occupied_gate`]), the sharp mask does not.
pub fn fock_dressed_gate(
    g: &Array2<f64>,
    cand: &[usize],
    f_vv: &Array2<f64>,
    fo_i: f64,
    fo_j: f64,
    fv: &[f64],
    kappa: f64,
) -> Array2<f64> {
    larger(g, &fock_dressed(g, cand, f_vv, (fo_i, fo_j), fv, kappa))
}

/// `max(|g|, |d|)`, element by element.
pub(crate) fn larger(g: &Array2<f64>, d: &Array2<f64>) -> Array2<f64> {
    ndarray::Zip::from(g)
        .and(d)
        .map_collect(|g, d| g.abs().max(d.abs()))
}

/// `g̃/κ` of [`fock_dressed_gate`], with its sign.
pub(crate) fn fock_dressed(
    g: &Array2<f64>,
    cand: &[usize],
    f_vv: &Array2<f64>,
    (fo_i, fo_j): (f64, f64),
    fv: &[f64],
    kappa: f64,
) -> Array2<f64> {
    let nc = cand.len();
    assert_eq!(g.dim(), (nc, nc), "fock_dressed_gate: g is not |cand|²");
    assert!(kappa > 0.0, "fock_dressed_gate: kappa must be positive");
    let mut fsub = Array2::<f64>::zeros((nc, nc));
    for (r, &a) in cand.iter().enumerate() {
        for (c, &b) in cand.iter().enumerate() {
            if r != c {
                fsub[(r, c)] = f_vv[(a, b)];
            }
        }
    }
    let t0 = Array2::from_shape_fn((nc, nc), |(r, c)| {
        -g[(r, c)] / (fv[cand[r]] + fv[cand[c]] - fo_i - fo_j)
    });
    let mut gt = fsub.dot(&t0);
    gt += &t0.dot(&fsub);
    gt += g;
    let inv = 1.0 / kappa;
    gt.mapv_inplace(|x| x * inv);
    gt
}

/// [`fock_dressed_gate`] on the candidate square with the Fock sums over
/// the FULL virtual space: `g_cf = g[cand, :]` (|C| × nv) and
/// `g_fc = g[:, cand]` (nv × |C|) of the same pair, so
///
/// `g̃_rs = g_rs + Σ_{c ≠ a_r} F_{a_r c} t⁰_{c s} + Σ_{c ≠ b_s} t⁰_{r c} F_{c b_s}`
///
/// runs `c` over every virtual, not just the candidates. This is the
/// full-square gate restricted to `cand × cand` (equal to it up to the
/// GEMM summation order), which a candidate pre-filter must reproduce: a
/// virtual can sit outside every retained element and still carry a
/// dressed contribution into one.
#[allow(clippy::too_many_arguments)]
pub fn fock_dressed_gate_rect(
    g_cf: &Array2<f64>,
    g_fc: &Array2<f64>,
    cand: &[usize],
    f_vv: &Array2<f64>,
    fo_i: f64,
    fo_j: f64,
    fv: &[f64],
    kappa: f64,
) -> Array2<f64> {
    let d = fock_dressed_rect((g_cf, g_fc), cand, f_vv, (fo_i, fo_j), fv, kappa);
    larger(&g_cf.select(ndarray::Axis(1), cand), &d)
}

/// `g̃/κ` of [`fock_dressed_gate_rect`], with its sign.
pub(crate) fn fock_dressed_rect(
    (g_cf, g_fc): (&Array2<f64>, &Array2<f64>),
    cand: &[usize],
    f_vv: &Array2<f64>,
    (fo_i, fo_j): (f64, f64),
    fv: &[f64],
    kappa: f64,
) -> Array2<f64> {
    let (nc, nv) = (cand.len(), fv.len());
    assert_eq!(
        g_cf.dim(),
        (nc, nv),
        "fock_dressed_gate_rect: g_cf is not |cand|×nv"
    );
    assert_eq!(
        g_fc.dim(),
        (nv, nc),
        "fock_dressed_gate_rect: g_fc is not nv×|cand|"
    );
    assert!(
        kappa > 0.0,
        "fock_dressed_gate_rect: kappa must be positive"
    );
    let oo = fo_i + fo_j;
    let f_cf = Array2::from_shape_fn((nc, nv), |(r, c)| {
        if c == cand[r] {
            0.0
        } else {
            f_vv[(cand[r], c)]
        }
    });
    let f_fc = Array2::from_shape_fn((nv, nc), |(c, s)| {
        if c == cand[s] {
            0.0
        } else {
            f_vv[(c, cand[s])]
        }
    });
    let t_fc = Array2::from_shape_fn((nv, nc), |(c, s)| {
        -g_fc[(c, s)] / (fv[c] + fv[cand[s]] - oo)
    });
    let t_cf = Array2::from_shape_fn((nc, nv), |(r, c)| {
        -g_cf[(r, c)] / (fv[cand[r]] + fv[c] - oo)
    });
    let g_cc = Array2::from_shape_fn((nc, nc), |(r, s)| g_cf[(r, cand[s])]);
    let mut gt = f_cf.dot(&t_fc);
    gt += &t_cf.dot(&f_fc);
    gt += &g_cc;
    let inv = 1.0 / kappa;
    gt.mapv_inplace(|x| x * inv);
    gt
}

/// The numerator of the occupied gate for pair `(i, j)` from the integral blocks
/// `block(k, l) = J_kl` (any number of virtual rows and columns),
///
/// `n = Σ_{k ≠ i} F_ik J_kj + Σ_{k ≠ j} F_kj J_ik`.
///
/// With `n_ij[a, b] = n_ji[b, a]`, like `J`. See [`occupied_gate`].
pub fn occupied_couplings<'a>(
    f_oo: &Array2<f64>,
    (i, j): (usize, usize),
    block: impl Fn(usize, usize) -> ArrayView2<'a, f64>,
) -> Array2<f64> {
    let mut n = Array2::<f64>::zeros(block(i, j).dim());
    for k in (0..f_oo.nrows()).filter(|&k| k != i) {
        n.scaled_add(f_oo[(i, k)], &block(k, j));
    }
    for k in (0..f_oo.nrows()).filter(|&k| k != j) {
        n.scaled_add(f_oo[(k, j)], &block(i, k));
    }
    n
}

/// `o/κ` from the numerator `n` of [`occupied_couplings`] on the candidate
/// square,
///
/// `o_ij[a, b] = n_ij[a, b] / Δ_ab`,  `Δ_ab = f_aa + f_bb − f_ii − f_jj`:
///
/// what the OCCUPIED off-diagonal Fock couplings add to the residual of the
/// element at `t⁰ = −J/Δ`, with the `Δ` of this pair in the place of those of
/// `(k, j)` and `(i, k)`, so that `n` is a product of factor columns.
/// [`fock_dressed_gate`] has the virtual couplings. An element whose integral and
/// dressed integral are both small can still get its amplitude from the pairs
/// `(k, j)` and `(i, k)`. The smooth cutoff reads `o/κ` as a third gate, so
/// such an element does not leave the pattern while its amplitude is large.
pub fn occupied_gate(
    mut n: Array2<f64>,
    cand: &[usize],
    (fo_i, fo_j): (f64, f64),
    fv: &[f64],
    kappa: f64,
) -> Array2<f64> {
    assert_eq!(
        n.dim(),
        (cand.len(), cand.len()),
        "occupied_gate: not |cand|²"
    );
    assert!(kappa > 0.0, "occupied_gate: kappa must be positive");
    n.indexed_iter_mut().for_each(|((r, c), x)| {
        *x /= (fv[cand[r]] + fv[cand[c]] - fo_i - fo_j) * kappa;
    });
    n
}

/// The floor `D_c` of every denominator with virtual `c`
/// ([`gate_denominator_floor`]), or `None` when some `D_c ≤ 0`.
fn gate_denominators(fo: &[f64], fv: &[f64]) -> Option<Vec<f64>> {
    let fv_min = fv.iter().cloned().fold(f64::INFINITY, f64::min);
    let fo_max = fo.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    fv.iter()
        .map(|&f| gate_denominator_floor(f, fv_min, fo_max))
        .map(|x| (x > 0.0 && x.is_finite()).then_some(x))
        .collect()
}

/// The factors of the bound on the occupied gate,
///
/// `|o_ab| ≤ u_ia q_jb + q_ia u_jb`,  `u_ia = ‖Σ_{k ≠ i} F_ik B_ka‖ / D_a`,
///
/// from the norms `q_dressed` (`no × nv`, row-major) of the dressed factor
/// columns: Cauchy-Schwarz on both products, and `Δ_ab ≥ D_a, D_b`. `None` when
/// some `D_a ≤ 0` (no bound: the caller keeps every virtual).
pub fn occupied_bound_weights(q_dressed: &[f64], fo: &[f64], fv: &[f64]) -> Option<Vec<f64>> {
    let d = gate_denominators(fo, fv)?;
    let over = |row: &[f64]| row.iter().zip(&d).map(|(q, d)| q / d).collect::<Vec<_>>();
    Some(q_dressed.chunks(fv.len().max(1)).flat_map(over).collect())
}

/// Whether virtual `a` can index an element of pair `(i, j)`, in either order,
/// that the occupied gate keeps at `eps`: [`fock_bound_keeps`] for the bound of
/// [`occupied_bound_weights`]. `q` and `u` are `(values, largest per occupied)`.
pub fn occupied_bound_keeps(
    (q, qmax): (&[f64], &[f64]),
    (u, umax): (&[f64], &[f64]),
    nv: usize,
    (i, j, a): (usize, usize, usize),
    (eps, kappa): (f64, f64),
) -> bool {
    let most = |i: usize, j: usize| u[i * nv + a] * qmax[j] + q[i * nv + a] * umax[j];
    most(i, j).max(most(j, i)) / kappa >= eps
}

/// Per-occupied weights of the Fock-aware Schwarz bound on the dressed gate
/// (book ch. 13, §amplitude-lmp2-fock-screen-candidates). With `q` the
/// (no × nv, row-major) Schwarz factors, `|g_ab| ≤ q_ia q_jb`, and
/// `D_c = f_cc + min_b f_bb − 2 max_k f_kk`, a lower bound on every
/// denominator `Δ_cb` and `Δ_ac` of any pair,
///
/// `w_ia = Σ_{c ≠ a} |F_ac| q_ic / D_c`,
///
/// so `|g̃_ab| ≤ q_ia q_jb + q_jb w_ia + q_ia w_jb`. Returns `(w, wmax)`
/// with `wmax_i = max_a w_ia`, or `None` when some `D_c ≤ 0` (no bound:
/// the caller keeps every virtual).
pub fn fock_bound_weights(
    q: &[f64],
    no: usize,
    f_vv: &Array2<f64>,
    fo: &[f64],
    fv: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let nv = fv.len();
    assert_eq!(q.len(), no * nv, "fock_bound_weights: q is not no·nv");
    let d = gate_denominators(fo, fv)?;
    let fabs = Array2::from_shape_fn((nv, nv), |(a, c)| {
        if a == c {
            0.0
        } else {
            // max of the two orientations: valid even if F_vv is not
            // symmetric to the last bit (the second term reads |F_cb|)
            f_vv[(a, c)].abs().max(f_vv[(c, a)].abs())
        }
    });
    // (nv × no) of q_ic / D_c, then |F'| · that
    let qd = Array2::from_shape_fn((nv, no), |(c, i)| q[i * nv + c] / d[c]);
    let wt = fabs.dot(&qd);
    let mut w = vec![0.0f64; no * nv];
    let mut wmax = vec![0.0f64; no];
    for i in 0..no {
        for a in 0..nv {
            let x = wt[(a, i)];
            w[i * nv + a] = x;
            wmax[i] = wmax[i].max(x);
        }
    }
    Some((w, wmax))
}

/// A floor on every COMPUTED denominator the dressed gates divide by, for
/// virtual `c`: the two gates round `f_a + f_c − f_i − f_j` in different
/// orders ([`fock_dressed_gate`]: `((f_a + f_c) − f_i) − f_j`;
/// [`fock_dressed_gate_rect`]: `(f_a + f_c) − (f_i + f_j)`). Rounding to
/// nearest is monotone in each operand, so each order evaluated at
/// `f_a = fv_min` and `f_i = f_j = fo_max` floors that gate's computed
/// value, and the min floors both. The two orders can differ by a factor 2
/// when the gap is at the rounding scale (`f_o = 1 − 2⁻⁵³`, `f_v = 1`:
/// `2⁻⁵³` against `2⁻⁵²`); at any physical gap they agree to an ulp.
fn gate_denominator_floor(fv_c: f64, fv_min: f64, fo_max: f64) -> f64 {
    let vv = fv_c + fv_min;
    ((vv - fo_max) - fo_max).min(vv - (fo_max + fo_max))
}

/// Whether virtual `a` can index a retained element of pair (i, j) under
/// the Fock-dressed gate at threshold `eps` (either orientation, either
/// mirror): the max over `b` of the bound in [`fock_bound_weights`], with
/// the gate's `max(|g|, |g̃|/κ)`. A `false` here is a proof that the full-
/// space gate keeps nothing in row or column `a`.
#[allow(clippy::too_many_arguments)]
pub fn fock_bound_keeps(
    q: &[f64],
    qmax: &[f64],
    w: &[f64],
    wmax: &[f64],
    nv: usize,
    i: usize,
    j: usize,
    a: usize,
    eps: f64,
    kappa: f64,
) -> bool {
    let (qia, qja) = (q[i * nv + a], q[j * nv + a]);
    let plain = (qia * qmax[j]).max(qja * qmax[i]);
    let m1 = qia * qmax[j] + qmax[j] * w[i * nv + a] + qia * wmax[j];
    let m2 = qja * qmax[i] + qmax[i] * w[j * nv + a] + qja * wmax[i];
    plain >= eps || m1.max(m2) / kappa >= eps
}

/// [`pair_block_from_g_cand`] for pair (i, j) AND, when `i ≠ j`, its mirror
/// (j, i) from `gᵀ`, with the optional Fock-propagated gate
/// ([`fock_dressed_gate`], `fock_screen = Some(κ)`). `None` is exactly the
/// two plain calls. Inert at `eps == 0`, where the mask already keeps
/// everything. `eps` is a [`Cutoff`]; a bare number is the sharp mask at that
/// threshold. `occupied` is the numerator of the occupied gate on the candidate
/// square ([`occupied_couplings`] of the scaled integrals); it is read only where
/// [`occupied_kappa`] gives a κ.
#[allow(clippy::too_many_arguments)]
pub fn pair_blocks_screened(
    i: usize,
    j: usize,
    g: &Array2<f64>,
    cand: &[usize],
    nv_full: usize,
    f_vv: &Array2<f64>,
    fo: &[f64],
    fv: &[f64],
    eps: impl Into<Cutoff>,
    fock_screen: Option<f64>,
    near: &NearLevels,
    occupied: Option<Array2<f64>>,
) -> Vec<PairBlock> {
    let _ = nv_full;
    let fock = (f_vv, fo, fv);
    let cut = (eps.into(), near);
    let occupied = occupied.map(OccupiedTerm::Couplings);
    pair_blocks_in_reach((i, j), g, (cand, &[]), fock, cut, fock_screen, occupied)
}

/// The occupied gate of one pair on its candidate square.
pub(crate) enum OccupiedTerm {
    /// The numerator ([`occupied_couplings`]).
    Couplings(Array2<f64>),
    /// Its weights, from the tiles of [`crate::occupied_weights`].
    Weights(Array2<f64>),
}

impl OccupiedTerm {
    /// The gate ([`occupied_gate`]) of a term given by its couplings, or the
    /// weights of one given by those.
    pub(crate) fn split(
        term: Option<(Self, f64)>,
        cand: &[usize],
        e_occ: (f64, f64),
        fv: &[f64],
    ) -> (Option<Array2<f64>>, Option<Array2<f64>>) {
        match term {
            Some((Self::Couplings(n), kappa)) => {
                (Some(occupied_gate(n, cand, e_occ, fv, kappa)), None)
            }
            Some((Self::Weights(w), _)) => (None, Some(w)),
            None => (None, None),
        }
    }
}

/// [`pair_blocks_screened`] with the weight of an element multiplied by
/// `reach[r] · reach[c]`, one factor in `[0, 1]` per candidate virtual (empty:
/// all 1). It works at ε = 0 and under any [`Cutoff`]; elements the product
/// switches carry a level shift.
pub(crate) fn pair_blocks_in_reach(
    (i, j): (usize, usize),
    g: &Array2<f64>,
    (cand, reach): (&[usize], &[f64]),
    fock: (&Array2<f64>, &[f64], &[f64]),
    (cut, near): (Cutoff, &NearLevels),
    fock_screen: Option<f64>,
    occupied: Option<OccupiedTerm>,
) -> Vec<PairBlock> {
    let (f_vv, fo, fv) = fock;
    let e_occ = (fo[i], fo[j]);
    let mut dressed = Vec::with_capacity(2);
    if let Some(kappa) = fock_screen.filter(|_| cut.eps > 0.0) {
        dressed.push(fock_dressed(g, cand, f_vv, e_occ, fv, kappa));
    }
    let occupied = occupied.zip(occupied_kappa(cut, fock_screen));
    let (gate, weights) = OccupiedTerm::split(occupied, cand, e_occ, fv);
    dressed.extend(gate);
    let gates = (dressed.as_slice(), weights.as_ref());
    gated_blocks((i, j), (g, g), gates, cand, (fo, fv), (cut, near), reach)
}

/// κ of the occupied gate ([`occupied_gate`]): the Fock screen's under a smooth
/// cutoff. `None` for the sharp mask, at ε = 0 and without the Fock screen.
pub fn occupied_kappa(cut: Cutoff, fock_screen: Option<f64>) -> Option<f64> {
    fock_screen.filter(|_| cut.is_smooth())
}

/// The weights of a smooth cutoff for one pair's candidate square, from the
/// integrals `gate` and, with the Fock screen, the `dressed` ones (the virtual and
/// the occupied gate), each averaged over the hard virtuals close in energy.
///
/// `w` is the same for `(a, b)` and `(b, a)`, and transposing every gate (the
/// mirror pair) leaves it alone, so the level shift is symmetric under
/// `i ↔ j, a ↔ b`.
pub(crate) fn smooth_weights(
    gate: &Array2<f64>,
    dressed: &[Array2<f64>],
    cand: &[usize],
    (cut, near): (Cutoff, &NearLevels),
) -> Array2<f64> {
    let gates: Vec<Array2<f64>> = std::iter::once(gate)
        .chain(dressed)
        .map(|g| near.average(g, cand))
        .collect();
    cut.weights(&gates.iter().collect::<Vec<_>>())
}

/// The block of pair `(i, j)` under `cut` (none where nothing is kept), which
/// stands for `(j, i)` too: the integrals `g` on `cand × cand`, kept by the values
/// `gate` or, with the Fock screen, by the `dressed` ones ([`fock_dressed_gate`],
/// its `g̃/κ`, and [`occupied_gate`]). A sharp cutoff keeps an
/// element with `|gate|` or `|dressed|` above ε in either order of the
/// virtuals. A smooth one keeps those with a weight ([`Cutoff::weight`]) and
/// gives them the level shift of [`crate::cutoff`]; it reads the gates averaged
/// over the hard virtuals close in energy (`near`).
pub fn pair_blocks_gated(
    (i, j): (usize, usize),
    g: &Array2<f64>,
    gate: &Array2<f64>,
    dressed: &[Array2<f64>],
    cand: &[usize],
    e: (&[f64], &[f64]),
    cut: (Cutoff, &NearLevels),
) -> Vec<PairBlock> {
    gated_blocks((i, j), (g, gate), (dressed, None), cand, e, cut, &[])
}

/// [`pair_blocks_gated`] with the factors of [`pair_blocks_in_reach`]. `weights` are
/// those of a further gate, joined to the others as [`Cutoff::weights`] does; only
/// a smooth cutoff reads them.
pub(crate) fn gated_blocks(
    (i, j): (usize, usize),
    (g, gate): (&Array2<f64>, &Array2<f64>),
    (dressed, weights): (&[Array2<f64>], Option<&Array2<f64>>),
    cand: &[usize],
    (fo, fv): (&[f64], &[f64]),
    (cut, near): (Cutoff, &NearLevels),
    reach: &[f64],
) -> Vec<PairBlock> {
    let sharp = |gate: Option<&Array2<f64>>, eps: f64| {
        pair_blocks_with_gate(i, j, g, gate, cand, fv.len(), fo, fv, eps)
    };
    let any = || {
        let any = dressed.iter().fold(None, |m: Option<Array2<f64>>, d| {
            Some(larger(m.as_ref().unwrap_or(gate), d))
        });
        any.unwrap_or_else(|| gate.clone())
    };
    let whole = reach.iter().all(|&h| h == 1.0);
    if !cut.is_smooth() && whole {
        return sharp(Some(&any()), cut.eps);
    }
    let mut w = match (cut.is_smooth(), cut.eps > 0.0) {
        (true, _) => {
            let mut w = smooth_weights(gate, dressed, cand, (cut, near));
            if let Some(of) = weights {
                w.zip_mut_with(of, |w, &of| *w = (*w + of * (1.0 - *w)).min(1.0));
            }
            w
        }
        (false, true) => {
            let any = any();
            let kept = |x: f64, y: f64| f64::from(x.abs().max(y.abs()) > cut.eps);
            Array2::from_shape_fn(any.dim(), |(r, c)| kept(any[(r, c)], any[(c, r)]))
        }
        (false, false) => Array2::ones(gate.dim()),
    };
    if !whole {
        assert_eq!(reach.len(), cand.len(), "one factor per candidate");
        for ((r, c), w) in w.indexed_iter_mut() {
            *w *= reach[r] * reach[c];
        }
    }
    let mut blocks = sharp(Some(&w), WEIGHT_FLOOR);
    fade(&mut blocks, &w, cand);
    blocks
}

/// Give the kept elements of a pair's block (none: nothing to do) the level shift
/// of their weights `w`, on the candidate square.
fn fade(blocks: &mut [PairBlock], w: &Array2<f64>, cand: &[usize]) {
    let Some(pb) = blocks.first() else {
        return;
    };
    // `w` is symmetric, so the block serves both orders of the pair
    let kept: Vec<usize> = (0..cand.len())
        .filter(|&k| pb.pos_da[cand[k]] != usize::MAX)
        .collect();
    let w = w
        .select(ndarray::Axis(0), &kept)
        .select(ndarray::Axis(1), &kept);
    let shift = level_shift(&w, &pb.denom);
    for pb in blocks {
        pb.denom.shift = Arc::clone(&shift);
    }
}

/// [`pair_blocks_screened`] of a sharp mask with the gate already evaluated
/// (`None`: the plain Eq-8 mask on `g`).
#[allow(clippy::too_many_arguments)]
pub fn pair_blocks_with_gate(
    i: usize,
    j: usize,
    g: &Array2<f64>,
    gate: Option<&Array2<f64>>,
    cand: &[usize],
    nv_full: usize,
    fo: &[f64],
    fv: &[f64],
    eps: f64,
) -> Vec<PairBlock> {
    let gate = gate.unwrap_or(g);
    let block = pair_block_from_g_cand_gated(i, j, g, gate, cand, nv_full, fo, fv, eps);
    Vec::from_iter(block)
}

/// Zero out elements of `x` that lie outside the sparsity pattern `pat`.
pub fn apply_pattern(x: &mut Array2<f64>, pat: &[bool], nb: usize) {
    for (r, mut row) in x.rows_mut().into_iter().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            if !pat[r * nb + c] {
                *v = 0.0;
            }
        }
    }
}

/// Fraction of the full `(no·nv)²` amplitude space the pattern keeps:
/// retained `(ia, jb)` entries over every pair block, divided by `(no·nv)²`.
pub fn kept_fraction(rg: &Ragged, no: usize, nv: usize) -> f64 {
    let kept: u64 = rg
        .pairs
        .iter()
        .enumerate()
        .map(|(p, pb)| (rg.orders(p) * pb.pat.iter().filter(|&&x| x).count()) as u64)
        .sum();
    let total = (no * nv) as u64 * (no * nv) as u64;
    kept as f64 / total as f64
}

/// Element-wise dot product summed over a slice of block matrices: each
/// block's `(a * b).sum()` in parallel, then summed in block order (bitwise
/// the serial loop).
pub fn dot_blocks(x: &[Array2<f64>], y: &[Array2<f64>]) -> f64 {
    let per_block: Vec<f64> = x
        .par_iter()
        .zip(y.par_iter())
        .map(|(a, b)| (a * b).sum())
        .collect();
    per_block.into_iter().sum()
}

/// Ragged PCG on the fixed pattern: solve P A P t = −P J. Errors as
/// [`solve_ragged_with`].
pub fn solve_ragged(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
) -> Result<(Vec<Array2<f64>>, usize, f64, bool, u64), FerricError> {
    let s = solve_ragged_traced(rg, f_oo, rtol, max_iter)?;
    Ok((s.t, s.iterations, s.relres, s.converged, s.flops_per_matvec))
}

/// [`solve_ragged`] with a caller-supplied pattern-projected SPD matvec, the
/// entry point for operators that extend the Fock superoperator (LinLCCD's
/// hh/pp ladders), and with the vectors `t`, `r`, `ap` at `at`
/// ([`pcg_place`], or a bare [`Tier`]). `matvec(p, first, out, flops)` overwrites
/// `out[k]` with block `first + k` of `A p`; it must be symmetric positive
/// definite on the pattern and pattern-project its output.
///
/// # Errors
///
/// Fock blocks that are not symmetric, and IO errors of the disk tier.
pub fn solve_ragged_into<F>(
    rg: &Ragged,
    rtol: f64,
    max_iter: usize,
    at: impl Into<PcgPlace>,
    matvec: F,
) -> Result<RaggedSolve, FerricError>
where
    F: FnMut(&[Array2<f64>], usize, &mut [Array2<f64>], &mut u64),
{
    pcg_steered(rg, neg_j_rhs(rg), rtol, max_iter, at.into(), matvec, |_| {
        None
    })
}

/// Everything one ragged PCG solve returns.
#[derive(Debug, Clone)]
pub struct RaggedSolve {
    /// Amplitude blocks, one `(|Da|, |Db|)` array per pair in `rg.pairs` order,
    /// zero outside the retained pattern.
    pub t: Vec<Array2<f64>>,
    /// PCG iterations (matvecs) performed.
    pub iterations: usize,
    /// Recursive relative residual `‖r‖ / ‖P J‖` at the last iteration
    /// (0 when `‖P J‖ = 0`).
    pub relres: f64,
    /// Whether the final tolerance was reached within `max_iter`.
    pub converged: bool,
    /// Multiply-add count per matvec, averaged over the iterations.
    pub flops_per_matvec: u64,
    /// CG coefficients of the solve.
    pub trace: CgTrace,
}

/// Which matvec a ragged PCG solve ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatvecPath {
    /// The product on one block per pair ([`crate::pair_product`]).
    Halved,
}

impl MatvecPath {
    /// Lower-case label for printouts (`"halved"`).
    pub fn as_str(self) -> &'static str {
        match self {
            MatvecPath::Halved => "halved",
        }
    }
}

/// What one solve ran through: the path, the size of its plan and the footprint
/// resident beside it for the whole solve ([`solve_resident_bytes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanDecision {
    /// The matvec the solve ran.
    pub path: MatvecPath,
    /// Size of the solve plan in bytes.
    pub plan_bytes: usize,
    /// Bytes resident beside the plan for the whole solve (`rg`, the PCG
    /// vectors and one worker of the matvec).
    pub resident_bytes: usize,
}

/// [`solve_ragged`] that also returns the CG coefficient trace: [`solve_ragged_with`]
/// at ρ* = 0.
pub fn solve_ragged_traced(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
) -> Result<RaggedSolve, FerricError> {
    solve_ragged_with(rg, f_oo, rtol, max_iter, 0.0).map(|b| b.solve)
}

/// A budgeted ragged solve together with the operator it ran on, kept so a
/// caller can apply the SAME `A` after the solve (the stationary Hylleraas
/// energy needs one more matvec). Holds the plan's pool reservation for as
/// long as the plan lives.
pub struct BudgetedSolve {
    /// The PCG result.
    pub solve: RaggedSolve,
    /// Which matvec ran and the byte counts behind that choice.
    pub decision: PlanDecision,
    plan: PairPlan,
    _charge: Option<ferric_core::memory::pool::Reservation>,
}

impl BudgetedSolve {
    /// The plan the solve ran through.
    pub fn plan(&self) -> Option<&PairPlan> {
        Some(&self.plan)
    }
}

/// The ragged PCG solve with its vectors in memory. The blocks whose retained
/// density is below ρ* = `fvv_rho_star` take the sparse Fvv product
/// ([`PairPlan`]). The matvec runs as many workers as the process pool holds,
/// and the iterates have the same bits for every number of them.
///
/// # Errors
///
/// Fock blocks that are not symmetric, and a pair stored in both orders
/// ([`crate::pair_product::check_system`]).
pub fn solve_ragged_with(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
    fvv_rho_star: f64,
) -> Result<BudgetedSolve, FerricError> {
    solve_ragged_steered(rg, f_oo, rtol, max_iter, fvv_rho_star, |_| None)
}

/// [`solve_ragged_with`] with a CONTINUATION rule. Each time the PCG
/// reaches its current tolerance, `steer(relres)` may return a tighter one;
/// the SAME Krylov sequence then carries on (no restart, no extra matvec), so
/// the iterates are bitwise those of a straight solve at the final tolerance.
/// `cg_max_iter` bounds the iterations over all the stages together.
pub fn solve_ragged_steered<S>(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
    fvv_rho_star: f64,
    steer: S,
) -> Result<BudgetedSolve, FerricError>
where
    S: FnMut(f64) -> Option<f64>,
{
    steered_rhs(
        rg,
        f_oo,
        (neg_j_rhs(rg), Parity::Even),
        rtol,
        max_iter,
        (Tier::Memory.into(), 0),
        fvv_rho_star,
        steer,
    )
}

/// [`solve_ragged_steered`] with the PCG vectors where
/// [`pcg_place`] puts them under `budget_bytes` and the storage policy: the
/// same bits, and [`PCG_OFF_MEMORY_VECTORS`] instead of
/// [`PCG_RESIDENT_VECTORS`] vectors in memory when they are on disk.
///
/// # Errors
///
/// Fock blocks that are not symmetric, and IO errors of the disk tier.
pub fn solve_ragged_stored_steered<S>(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
    budget_bytes: usize,
    fvv_rho_star: f64,
    steer: S,
) -> Result<BudgetedSolve, FerricError>
where
    S: FnMut(f64) -> Option<f64>,
{
    let place = pcg_place(rg, budget_bytes);
    steered_rhs(
        rg,
        f_oo,
        (neg_j_rhs(rg), Parity::Even),
        rtol,
        max_iter,
        (place, 0),
        fvv_rho_star,
        steer,
    )
}

/// Ragged PCG on the Fock operator with a caller-supplied right-hand side:
/// solves `P A P t = P rhs` (the amplitude equations are `rhs = −J`, which is
/// what [`solve_ragged`] passes). `rhs` holds one `(|Da|, |Db|)` block per
/// stored pair in `rg.pairs` order, for the order `(i, j)` it is stored in: that of
/// `(j, i)` is taken as its transpose. Every Fvv product is dense, as in
/// [`solve_ragged_traced`], so `rhs = −J` reproduces it bit for bit. Errors as
/// [`solve_ragged_with`].
pub fn solve_ragged_rhs(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rhs: &[Array2<f64>],
    rtol: f64,
    max_iter: usize,
) -> Result<RaggedSolve, FerricError> {
    let at = (Tier::Memory.into(), 0);
    let rhs = (rhs.to_vec(), Parity::Even);
    steered_rhs(rg, f_oo, rhs, rtol, max_iter, at, 0.0, |_| None).map(|b| b.solve)
}

/// [`solve_ragged_rhs`] under an explicit budget, with the PCG vectors at
/// `tier` (`None`: where [`pcg_tier`] puts them, as
/// [`solve_ragged_stored_steered`] does). The bits do not depend on the tier.
///
/// The solve needs a symmetric positive definite Fock operator (symmetric
/// `f_oo` and Fvv, a gap between them). Elements of `rhs` off the pattern are
/// projected out. Its parity says what the blocks are in the other order
/// of a pair; a right-hand side without a parity is two solves
/// ([`crate::pair_product::split`]).
///
/// `rg` itself is charged to the memory pool by its owner, a
/// [`crate::local_pairs::PairSystem`]; the solve charges the rest.
///
/// # Errors
///
/// Fock blocks that are not symmetric, and IO errors of the disk tier.
pub fn solve_ragged_rhs_stored(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rhs: (Vec<Array2<f64>>, Parity),
    rtol: f64,
    max_iter: usize,
    budget_bytes: usize,
    tier: Option<Tier>,
) -> Result<BudgetedSolve, FerricError> {
    let at = PcgPlace {
        tier: tier.unwrap_or_else(|| pcg_tier(rg, budget_bytes)),
        panel_elems: pcg_panel_elems(rg, budget_bytes),
    };
    let held = (at, rg.heap_bytes());
    steered_rhs(rg, f_oo, rhs, rtol, max_iter, held, 0.0, |_| None)
}

/// [`solve_ragged_steered`] with an explicit right-hand side, the place of the
/// PCG vectors, and the bytes of the resident footprint the caller has charged
/// to the memory pool.
#[allow(clippy::too_many_arguments)]
fn steered_rhs<S>(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    (rhs, parity): (Vec<Array2<f64>>, Parity),
    rtol: f64,
    max_iter: usize,
    (place, charged_bytes): (PcgPlace, usize),
    fvv_rho_star: f64,
    steer: S,
) -> Result<BudgetedSolve, FerricError>
where
    S: FnMut(f64) -> Option<f64>,
{
    crate::pair_product::check_system(rg, f_oo)?;
    let resident_bytes = solve_bytes_at(rg, max_iter, place.tier);
    let plan = PairPlan::new(rg, fvv_rho_star);
    let decision = PlanDecision {
        path: MatvecPath::Halved,
        plan_bytes: plan.heap_bytes(),
        resident_bytes,
    };
    // The workers of the matvec charge themselves. Where the pool does not hold
    // the rest, the solve runs without the charge: the blocks exist already. A
    // caller that charges `rg` itself has the rest counted in every case.
    const WHAT: &str = "ragged PCG solve";
    let bytes =
        (decision.plan_bytes + resident_bytes).saturating_sub(worker_bytes(rg) + charged_bytes);
    let counted = || (charged_bytes > 0).then(|| count_global(WHAT, bytes));
    let charge = try_reserve_global(WHAT, bytes).or_else(counted);
    crate::lmp2_direct::mem_trace(
        "solve-plan",
        &[("plan", decision.plan_bytes), ("resident", resident_bytes)],
    );
    let product = plan.product(rg, f_oo, parity)?;
    let solve = pcg_steered(
        rg,
        rhs,
        rtol,
        max_iter,
        place,
        |p, first, ap, flops| product.apply_from(p, first, ap, flops),
        steer,
    )?;
    Ok(BudgetedSolve {
        solve,
        decision,
        plan,
        _charge: charge,
    })
}

/// Check that every block's retained pattern is closed under the exchange
/// swap `(a, b) → (b, a)`: the two domains are the same index list and the
/// pattern is symmetric. The stationary Hylleraas energy needs this — its
/// gradient is `2(2 − S)·R` only when the swap `S` commutes with the
/// pattern projection. The Eq-8 test is symmetric in (a, b), so every
/// molecular builder satisfies it by construction; this is the assertion.
pub fn check_swap_closed(rg: &Ragged) -> Result<(), String> {
    for pb in &rg.pairs {
        if pb.da != pb.db {
            return Err(format!(
                "pair ({}, {}): domains differ ({} vs {} virtuals)",
                pb.i,
                pb.j,
                pb.da.len(),
                pb.db.len()
            ));
        }
        let n = pb.da.len();
        for r in 0..n {
            for c in (r + 1)..n {
                if pb.pat[r * n + c] != pb.pat[c * n + r] {
                    return Err(format!(
                        "pair ({}, {}): pattern not swap-closed at ({r}, {c})",
                        pb.i, pb.j
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Condition-number estimate `λmax/λmin` of the diagonally PRECONDITIONED
/// operator from the CG coefficients: the Lanczos tridiagonal
/// `T[k,k] = 1/α_k + β_{k-1}/α_{k-1}`, `T[k,k+1] = √β_k/α_k` has the Ritz
/// values of the Krylov space as eigenvalues. Ritz values lie inside the
/// spectrum, so this is a LOWER bound on the true κ (tight once CG has
/// resolved the extremes). NaN when no iteration ran or when the smallest
/// Ritz value is not positive (a non-SPD operator).
pub fn lanczos_kappa(trace: &CgTrace) -> f64 {
    use ndarray_linalg::Eigh;
    let k = trace.alphas.len();
    if k == 0 || trace.betas.len() + 1 < k {
        return f64::NAN;
    }
    let (a, b) = (&trace.alphas, &trace.betas);
    let mut tri = Array2::<f64>::zeros((k, k));
    for j in 0..k {
        tri[(j, j)] = 1.0 / a[j] + if j > 0 { b[j - 1] / a[j - 1] } else { 0.0 };
        if j + 1 < k {
            let off = b[j].sqrt() / a[j];
            tri[(j, j + 1)] = off;
            tri[(j + 1, j)] = off;
        }
    }
    let Ok((w, _)) = tri.eigh(ndarray_linalg::UPLO::Lower) else {
        return f64::NAN;
    };
    let (lo, hi) = (w[0], w[k - 1]);
    if lo > 0.0 {
        hi / lo
    } else {
        f64::NAN
    }
}

/// The amplitude solve through a caller's allocating `matvec`.
pub fn solve_ragged_with_trace<F>(rg: &Ragged, rtol: f64, max_iter: usize, matvec: F) -> RaggedSolve
where
    F: Fn(&[Array2<f64>], &mut u64) -> Vec<Array2<f64>>,
{
    pcg_core(rg, rtol, max_iter, |p, _, ap, flops| {
        for (slot, v) in ap.iter_mut().zip(matvec(p, flops)) {
            *slot = v;
        }
    })
}

/// The PCG on the fixed pattern in memory, solving `P A P t = −P J` with the
/// diagonal (denominator) preconditioner ([`pcg_steered`] with no steering).
fn pcg_core<F>(rg: &Ragged, rtol: f64, max_iter: usize, matvec_into: F) -> RaggedSolve
where
    F: FnMut(&[Array2<f64>], usize, &mut [Array2<f64>], &mut u64),
{
    let rhs = neg_j_rhs(rg);
    pcg_steered(
        rg,
        rhs,
        rtol,
        max_iter,
        Tier::Memory.into(),
        matvec_into,
        |_| None,
    )
    .expect("symmetric Fock blocks; a solve in memory does no IO")
}

/// The amplitude equations' right-hand side `−J`, one block per pair (not
/// yet pattern-projected; [`pcg_steered`] projects it).
fn neg_j_rhs(rg: &Ragged) -> Vec<Array2<f64>> {
    rg.pairs.iter().map(|pb| -&pb.j_blk).collect()
}

/// `f(block)` of every owned block of `panel`, in block order.
fn owned_blocks<R: Send>(
    rg: &Ragged,
    (p0, p1): (usize, usize),
    f: impl Fn(usize) -> R + Sync + Send,
) -> Vec<R> {
    (p0..p1)
        .into_par_iter()
        .filter(|&k| rg.owns(k))
        .map(f)
        .collect()
}

/// The parts of the owned blocks of `panel` in the inner product of `x`, every
/// block, and `y`, those of the panel.
fn panel_dots(
    rg: &Ragged,
    panel: (usize, usize),
    x: &[Array2<f64>],
    y: &[Array2<f64>],
) -> Vec<f64> {
    owned_blocks(rg, panel, |k| rg.weighted_dot(k, &x[k], &y[k - panel.0]))
}

/// The solve of a zero right-hand side.
fn zero_solve(rg: &Ragged) -> RaggedSolve {
    let mut t = rg.owned_zeros();
    rg.spread(&mut t);
    RaggedSolve {
        t,
        iterations: 0,
        relres: 0.0,
        converged: true,
        flops_per_matvec: 0,
        trace: CgTrace::default(),
    }
}

/// Zero the elements of each owned right-hand-side block outside its pattern.
fn project_blocks(rg: &Ragged, b: &mut [Array2<f64>]) {
    for (p, (b, pb)) in b.iter_mut().zip(&rg.pairs).enumerate() {
        if !rg.owns(p) {
            continue;
        }
        assert_eq!(
            b.dim(),
            (pb.da.len(), pb.db.len()),
            "ragged PCG: rhs block shape"
        );
        pb.project(b);
    }
}

/// The vectors of a ragged solve, for [`pcg_with`].
///
/// The search direction `p` is in memory (the matvec reads it at random);
/// `t`, `r` and `ap` are touched a panel of blocks at a time, all blocks at
/// once in memory. The preconditioned residual `r / denom` is formed where it
/// is read. Every inner product is the sum, in block order, of per-block sums,
/// so neither the tier, the panels nor the schedule changes a bit.
///
/// Under a [`RaggedShare`] the inner products are summed over the ranks, the
/// updates touch the blocks this rank owns, and `p` is the one vector every
/// rank holds whole, since the matvec reads the other ranks' blocks of it.
struct RaggedCg<'a, F, S> {
    rg: &'a Ragged,
    passes: Passes,
    t: PanelVector<'a>,
    r: PanelVector<'a>,
    ap: PanelVector<'a>,
    p: Vec<Array2<f64>>,
    /// `r · r / denom`, formed in the pass that updates `r`.
    rz: f64,
    bnorm: f64,
    target: f64,
    matvec_into: F,
    steer: S,
    flops: u64,
}

impl<'a, F, S> RaggedCg<'a, F, S> {
    fn sum(&self, per_block: &[f64]) -> f64 {
        self.rg.sum_over_ranks(per_block.iter().sum())
    }

    /// The amplitudes and their passes; everything else is freed.
    fn into_amplitudes(self) -> (PanelVector<'a>, Passes) {
        (self.t, self.passes)
    }
}

impl<F, S> CgVectors for RaggedCg<'_, F, S>
where
    F: FnMut(&[Array2<f64>], usize, &mut [Array2<f64>], &mut u64),
    S: FnMut(f64) -> Option<f64>,
{
    fn product(&mut self) -> Result<f64, FerricError> {
        let (rg, p) = (self.rg, &self.p);
        let mut dots = Vec::with_capacity(rg.pairs.len());
        let (matvec_into, flops) = (&mut self.matvec_into, &mut self.flops);
        self.ap.write(&self.passes, |pan, ab| {
            matvec_into(p, pan.0, ab, flops);
            dots.extend(panel_dots(rg, pan, p, ab));
        })?;
        Ok(self.sum(&dots))
    }

    // `accepts` stays at its default: the sign of the curvature is not tested.
    // An operator that is not positive shows in the residual and in
    // `lanczos_kappa` (NaN).

    fn step(&mut self, alpha: f64, _: usize) -> Result<Residual, FerricError> {
        let (rg, p) = (self.rg, &self.p);
        let n = rg.pairs.len();
        let (mut rr, mut rz) = (Vec::with_capacity(n), Vec::with_capacity(n));
        // Two passes, so that no more than two vectors have buffers at a time.
        self.t.update(None, &self.passes, |pan, tb, _| {
            tb.par_iter_mut()
                .enumerate()
                .filter(|(k, _)| rg.owns(pan.0 + *k))
                .for_each(|(k, tk)| tk.scaled_add(alpha, &p[pan.0 + k]));
        })?;
        self.r.update(Some(&self.ap), &self.passes, |pan, rb, ab| {
            rb.par_iter_mut()
                .zip(ab.par_iter())
                .enumerate()
                .filter(|(k, _)| rg.owns(pan.0 + *k))
                .for_each(|(_, (rk, apk))| rk.scaled_add(-alpha, apk));
            for (x, y) in owned_blocks(rg, pan, |k| {
                let rk = &rb[k - pan.0];
                (rg.weighted_dot(k, rk, rk), over_denominator(rg, k, rk))
            }) {
                rr.push(x);
                rz.push(y);
            }
        })?;
        let relres = self.sum(&rr).sqrt() / self.bnorm;
        self.rz = self.sum(&rz);
        let met = relres < self.target
            && match (self.steer)(relres) {
                Some(tighter) if relres >= tighter => {
                    self.target = tighter;
                    false
                }
                _ => true,
            };
        Ok(Residual { size: relres, met })
    }

    fn rz(&mut self) -> Result<f64, FerricError> {
        Ok(self.rz)
    }

    fn turn(&mut self, beta: f64) -> Result<(), FerricError> {
        let (rg, p) = (self.rg, &mut self.p);
        self.r.read(&self.passes, |pan, rb| {
            p[pan.0..pan.1]
                .par_iter_mut()
                .zip(rb.par_iter())
                .zip(rg.pairs[pan.0..pan.1].par_iter())
                .enumerate()
                .filter(|(k, _)| rg.owns(pan.0 + *k))
                .for_each(|(_, ((pk, rk), pb))| {
                    pb.denom.zip_quotient(pk, rk, |p, z| *p = z + beta * *p);
                });
        })?;
        rg.spread(p);
        Ok(())
    }
}

/// `Σ r²/denom` over the ordered pairs of block `k`, whose residual is `rk`.
fn over_denominator<S: Data<Elem = f64>>(rg: &Ragged, k: usize, rk: &ArrayBase<S, Ix2>) -> f64 {
    (rk * &rg.pairs[k].denom.divide(rk)).sum() * rg.weight(k)
}

/// The solve behind every ragged one, with a continuation rule: on reaching
/// the current tolerance, `steer(relres)` may name a tighter one and the solve
/// carries on from the same `t`, `r`, `p`; the direction update is simply the
/// next pass's first step, so stopping and continuing changes no iterate. A
/// tolerance the current residual already meets ends the solve. Exhausting
/// `max_iter` leaves `converged` false.
///
/// `rhs` is the right-hand side `b` of `P A P t = P b`, one block per pair
/// in `rg.pairs` order with that pair's `(|Da|, |Db|)` shape; it is
/// pattern-projected here and becomes the initial residual (taken by value:
/// no second copy). The amplitude equations pass `−J` ([`neg_j_rhs`]).
///
/// The recurrence is the shared one ([`pcg_with`]) on the vectors of
/// [`RaggedCg`], with `t`, `r` and `ap` at `at`.
fn pcg_steered<F, S>(
    rg: &Ragged,
    rhs: Vec<Array2<f64>>,
    rtol: f64,
    max_iter: usize,
    at: PcgPlace,
    matvec_into: F,
    steer: S,
) -> Result<RaggedSolve, FerricError>
where
    F: FnMut(&[Array2<f64>], usize, &mut [Array2<f64>], &mut u64),
    S: FnMut(f64) -> Option<f64>,
{
    let n = rg.pairs.len();
    assert_eq!(rhs.len(), n, "ragged PCG: one rhs block per pair");
    let mut r = rhs;
    project_blocks(rg, &mut r);
    let bnorm = rg.dot(&r, &r).sqrt();
    if bnorm == 0.0 {
        return Ok(zero_solve(rg));
    }
    let rz: Vec<f64> = owned_blocks(rg, (0, n), |k| over_denominator(rg, k, &r[k]));
    let passes = Passes::at(rg, at);
    let mut vectors = RaggedCg {
        rg,
        r: PanelVector::new(rg, r, "ragged PCG residual", at.tier, &passes)?,
        t: PanelVector::zeros(rg, "ragged PCG amplitudes", at.tier)?,
        ap: PanelVector::zeros(rg, "ragged PCG A p", at.tier)?,
        passes,
        p: rg.owned_zeros(),
        rz: rg.sum_over_ranks(rz.iter().sum()),
        bnorm,
        target: rtol,
        matvec_into,
        steer,
        flops: 0,
    };
    let start = Residual {
        size: 1.0,
        met: false,
    };
    let (s, converged) = match pcg_with(&mut vectors, start, max_iter)? {
        LinearOutcome::Converged(s) => (s, true),
        LinearOutcome::Stopped(s, _) => (s, false),
    };
    let Solution {
        iterations,
        products,
        residual: relres,
        trace,
        ..
    } = s;
    let flops_per_matvec = vectors.flops / products.max(1) as u64;
    // The energy's matvec reads every block of the amplitudes.
    let (t, passes) = vectors.into_amplitudes();
    let mut t = t.into_blocks(&passes)?;
    rg.spread(&mut t);
    Ok(RaggedSolve {
        t,
        iterations,
        relres,
        converged,
        flops_per_matvec,
        trace,
    })
}

/// `Some(kept)` when block `p` takes the sparse Fvv product at threshold
/// `rho_star` (retained density `kept / (|Da|·|Db|)` strictly below it);
/// `None` for a block this rank does not own.
pub(crate) fn fvv_sparse_kept(rg: &Ragged, p: usize, rho_star: f64) -> Option<usize> {
    let pat = &rg.pairs[p].pat;
    let kept = pat.iter().filter(|&&x| x).count();
    let rho = kept as f64 / pat.len().max(1) as f64;
    (rg.owns(p) && rho < rho_star).then_some(kept)
}

/// The columns of `dst` that `src` also holds, as maximal runs
/// `(dst column, src column, length)` along which both positions advance by
/// one, in ascending `dst` column order.
fn column_runs(dst: &PairBlock, src: &PairBlock) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (c, &b) in dst.db.iter().enumerate() {
        let sc = src.pos_db[b];
        if sc == usize::MAX {
            continue;
        }
        match runs.last_mut() {
            Some((c0, s0, len)) if *c0 + *len == c && *s0 + *len == sc => *len += 1,
            _ => runs.push((c, sc, 1)),
        }
    }
    runs
}

/// Mean length of the [`column_runs`] between blocks that share an occupied,
/// i.e. of the axpys of a gather.
#[cfg(test)]
pub(crate) fn mean_gather_run(rg: &Ragged) -> f64 {
    let (mut cols, mut runs) = (0usize, 0usize);
    for dst in &rg.pairs {
        for src in rg.pairs.iter().filter(|s| s.j == dst.j) {
            let r = column_runs(dst, src);
            cols += r.iter().map(|&(_, _, len)| len).sum::<usize>();
            runs += r.len();
        }
    }
    cols as f64 / runs as f64
}

/// Gather and accumulate a sub-block of the ring product into `out`:
/// `out[r, c] += coeff · tq[sr, sc]` over every row and column of `dst`
/// that `src` also holds (`sr`, `sc` their positions in `src`).
///
/// The matched columns are resolved once per call, as contiguous runs
/// (`column_runs`), and each matched row adds one slice per run, so the
/// inner loop is an axpy instead of a position lookup per element, contiguous
/// where the rows of `tq` are. `tq` is never copied.
/// Every output element still receives its single `+= coeff · tq[..]` in the
/// same row-then-column order, so the result is bitwise the element loop's.
pub fn gather_into<S: Data<Elem = f64>>(
    out: &mut Array2<f64>,
    src: &PairBlock,
    dst: &PairBlock,
    coeff: f64,
    tq: &ArrayBase<S, Ix2>,
    flops: &mut u64,
) {
    let runs = column_runs(dst, src);
    if runs.is_empty() {
        return;
    }
    let ncols: usize = runs.iter().map(|&(_, _, len)| len).sum();
    if !out.is_standard_layout() {
        *out = out.as_standard_layout().into_owned();
    }
    let nb = out.ncols();
    let o = out.as_slice_mut().expect("standard layout");
    let mut rows = 0usize;
    for (r, &a) in dst.da.iter().enumerate() {
        let sr = src.pos_da[a];
        if sr == usize::MAX {
            continue;
        }
        rows += 1;
        let orow = &mut o[r * nb..(r + 1) * nb];
        let from = tq.row(sr);
        for &(c0, s0, len) in &runs {
            let to = orow[c0..c0 + len].iter_mut();
            // a transposed block has no contiguous rows, and is read in place
            match from.as_slice() {
                Some(row) => to
                    .zip(&row[s0..s0 + len])
                    .for_each(|(x, y)| *x += coeff * y),
                None => to
                    .zip(from.slice(s![s0..s0 + len]))
                    .for_each(|(x, y)| *x += coeff * y),
            }
        }
    }
    *flops += (rows * ncols) as u64;
}

/// One (i,k,j) contributing triple to an output pair's ring-product sum,
/// pre-resolved from the pattern alone (no operand data): the contraction
/// set `Db_ik ∩ Da_kj` and the output row/col intersections, each stored as
/// `(destination_index, source_index)` pairs exactly like the per-call
/// computation in [`ring_product`] — see that function's doc for the
/// definitions. `panel_x` is `x`'s `(rows.len(), cset.len())` sub-block,
/// GATHERED ONCE here because the caller promises `x` is constant across
/// the whole solve (see [`RingPlan::new`]).
#[derive(Debug)]
struct RingTriple {
    p_kj: usize,
    cset: Vec<(usize, usize)>,
    rows: Vec<(usize, usize)>,
    cols: Vec<(usize, usize)>,
    panel_x: Array2<f64>,
}

/// Bytes a triple of a [`RingPlan`] holds beside its panel and index lists.
pub(crate) const RING_TRIPLE_BYTES: usize = std::mem::size_of::<RingTriple>();

/// Bytes of a triple with index lists of these lengths: its panel, the lists and
/// [`RING_TRIPLE_BYTES`].
fn ring_triple_bytes(cset: usize, rows: usize, cols: usize) -> usize {
    let idx = std::mem::size_of::<(usize, usize)>();
    rows * cset * 8 + (cset + rows + cols) * idx + RING_TRIPLE_BYTES
}

/// Bytes one worker of a ring product holds beside its output block, for pairs of
/// at most `n` virtuals and `no` occupied orbitals: the panels of the two factors
/// and their product, and the index lists of one output pair (a list grows by
/// doubling).
pub(crate) fn ring_worker_bytes(n: usize, no: usize) -> usize {
    let idx = std::mem::size_of::<(usize, usize)>();
    let lists = std::mem::size_of::<TripleIndex>() + 6 * n * idx;
    3 * 8 * n * n + 2 * no * lists
}

/// The blocks `each(o)`, `o < n`, of a ring product, on the workers of `width`.
fn ring_blocks(
    width: WorkerWidth,
    n: usize,
    first_charged: bool,
    each: impl Fn(usize) -> Array2<f64> + Sync + Send,
) -> Vec<Array2<f64>> {
    let mut out = vec![Array2::zeros((0, 0)); n];
    let jobs = out.iter_mut().enumerate().collect();
    let body = |(o, z): (usize, &mut Array2<f64>)| *z = each(o);
    match first_charged {
        true => crate::pair_product::run_charged(width, jobs, body),
        false => crate::pair_product::run_at(width, jobs, body),
    }
    out
}

/// Pre-resolved ring-product plan for a FIXED pattern (`rg`) and a FIXED
/// first operand `x` — built once per solve, reused every fixed-point
/// iteration. Amortizes two things that [`ring_product`] recomputes on
/// every call even though neither depends on the varying operand `y`:
///
/// 1. the plan/intersection bookkeeping (rows/cset/cols index pairs) —
///    measured 8.4% of ring_product's serial wall (2026-08-17 profile);
/// 2. `x`'s sub-block gathers (the `xa` panel in [`ring_product`]) — valid
///    to cache ONLY because the dRPA fixed point's `ring_product(B, T)`
///    call uses the same `B` (the integral blocks) as `x` on every
///    iteration; `T` (the `y` operand) changes every iteration and is
///    still gathered fresh in [`ring_product_planned`].
///
/// Per-iteration work with a plan is therefore: gather `y`'s sub-block +
/// one GEMM + scatter-add, per triple — the gather-39%/gemm-41% panel
/// batching attempt (2026-08-17, feat/drpa-ragged-blas3) that zero-padded
/// BOTH operands into one big GEMM measured 24% SLOWER (FLOP inflation
/// from padding beat the plan-hoist saving); this does NOT repeat that:
/// no padding, one GEMM per triple exactly as before, only the constant
/// side's gather and the index bookkeeping are hoisted out of the loop.
#[derive(Debug)]
pub struct RingPlan {
    /// same length/order as `rg.ordered()`; `dims[out_p]` is that output
    /// pair's `(na, nb)` block shape (needed to emit the right-shaped
    /// zero block even when `triples[out_p]` is empty).
    dims: Vec<(usize, usize)>,
    /// `triples[out_p]` are the (i,k,j) contributions to output pair
    /// `out_p`.
    triples: Vec<Vec<RingTriple>>,
}

/// Both orders of every pair, the blocks of the vectors of a ring product.
struct OrderedPairs {
    refs: Vec<PairRef>,
    /// Position of `(i, j)` in `refs`.
    at: HashMap<(usize, usize), usize>,
}

impl OrderedPairs {
    fn of(rg: &Ragged) -> Self {
        let refs = rg.ordered();
        let at = refs.iter().enumerate().map(|(o, r)| ((r.i, r.j), o));
        let at = at.collect();
        Self { refs, at }
    }
}

/// The pattern-only index sets of one (i,k,j) ring-product triple:
/// `(p_ik, p_kj, cset, rows, cols)` exactly as [`RingTriple`] stores them.
type TripleIndex = (
    usize,
    usize,
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
);

/// Every contributing triple of the output pair `out`, resolved from the
/// pattern alone. Shared by [`RingPlan::new`] (which then gathers the
/// constant operand's panels) and [`RingPlan::bytes_for`] (which only sizes
/// them), so the size a caller budgets for and the plan that is built cannot
/// disagree.
fn triple_index_sets(rg: &Ragged, order: &OrderedPairs, out: PairRef) -> Vec<TripleIndex> {
    // the places in `at` of the virtuals `dom`
    let common = |dom: &[usize], at: &[usize]| -> Vec<(usize, usize)> {
        let hit = dom.iter().enumerate().map(|(k, &a)| (k, at[a]));
        let mut hit: Vec<_> = hit.filter(|&(_, x)| x != usize::MAX).collect();
        hit.shrink_to_fit();
        hit
    };
    let mut sets = Vec::new();
    for ik in rg.with_first(out.i) {
        let (o_ik, o_kj) = (order.at[&(ik.i, ik.j)], order.at.get(&(ik.j, out.j)));
        let Some(&o_kj) = o_kj else {
            continue;
        };
        let kj = order.refs[o_kj];
        let cset = common(ik.cols(rg), kj.row_at(rg));
        if cset.is_empty() {
            continue;
        }
        let rows = common(out.rows(rg), ik.row_at(rg));
        let cols = common(out.cols(rg), kj.col_at(rg));
        if rows.is_empty() || cols.is_empty() {
            continue;
        }
        sets.push((o_ik, o_kj, cset, rows, cols));
    }
    sets
}

impl RingTriple {
    /// The triple of `idx` with its block of the first operand gathered.
    fn gather((p_ik, p_kj, cset, rows, cols): TripleIndex, x: &[Array2<f64>]) -> Self {
        let xs = &x[p_ik];
        let mut panel_x = Array2::<f64>::zeros((rows.len(), cset.len()));
        for (rr, &(_, rx)) in rows.iter().enumerate() {
            for (cc, &(cx, _)) in cset.iter().enumerate() {
                panel_x[(rr, cc)] = xs[(rx, cx)];
            }
        }
        RingTriple {
            p_kj,
            cset,
            rows,
            cols,
            panel_x,
        }
    }
}

impl RingPlan {
    /// Bytes a [`RingPlan`] built on `rg` holds: every gathered `panel_x`
    /// (`rows × cset` f64), its three `(usize, usize)` index lists and the
    /// triple itself.
    ///
    /// This is the dominant allocation of the dRPA Riccati solve when the
    /// pattern is full: at ε = 0 every output pair has `no` triples of
    /// `nv × nv` panels, i.e. `no` times the size of B itself. Computed from
    /// the same index sets [`RingPlan::new`] uses, without gathering
    /// anything.
    pub fn bytes_for(rg: &Ragged) -> usize {
        let order = OrderedPairs::of(rg);
        order
            .refs
            .iter()
            .map(|&out| {
                triple_index_sets(rg, &order, out)
                    .iter()
                    .map(|(_, _, cset, rows, cols)| {
                        ring_triple_bytes(cset.len(), rows.len(), cols.len())
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// Build the plan for ring products with a CONSTANT first operand `x`
    /// (caller's responsibility: `x` must not change for the lifetime of
    /// this plan — the dRPA solver forms `x`, B with its weights, once
    /// before the fixed-point loop starts).
    pub fn new(rg: &Ragged, x: &[Array2<f64>]) -> RingPlan {
        let order = OrderedPairs::of(rg);
        let dims: Vec<(usize, usize)> = order
            .refs
            .iter()
            .map(|out| (out.rows(rg).len(), out.cols(rg).len()))
            .collect();
        let triples: Vec<Vec<RingTriple>> = order
            .refs
            .iter()
            .map(|&out| {
                triple_index_sets(rg, &order, out)
                    .into_iter()
                    .map(|idx| RingTriple::gather(idx, x))
                    .collect()
            })
            .collect();
        RingPlan { dims, triples }
    }
}

/// [`ring_product`] using a pre-built [`RingPlan`]: skips the plan
/// bookkeeping and the constant operand's gathers, both hoisted into the
/// plan at construction. `y` is the varying operand (gathered fresh here
/// every call) and must be indexed identically to the `rg` the plan was
/// built from (same pair order/count) — same contract as [`ring_product`].
pub fn ring_product_planned(plan: &RingPlan, y: &[Array2<f64>]) -> Vec<Array2<f64>> {
    // the panel of `y` and the product
    let scratch = plan.triples.iter().flatten();
    let scratch = scratch.map(|t| 8 * (t.cset.len() + t.rows.len()) * t.cols.len());
    let width = WorkerWidth::beside_live(scratch.max().unwrap_or(0), 0, None);
    ring_blocks(width, plan.dims.len(), false, |o| {
        let mut acc = Array2::<f64>::zeros(plan.dims[o]);
        for t in &plan.triples[o] {
            accumulate_triple(&mut acc, t, y);
        }
        acc
    })
}

#[inline]
fn accumulate_triple(acc: &mut Array2<f64>, t: &RingTriple, y: &[Array2<f64>]) {
    let ys = &y[t.p_kj];
    let mut yb = Array2::<f64>::zeros((t.cset.len(), t.cols.len()));
    for (rr, &(_, ry)) in t.cset.iter().enumerate() {
        for (cc, &(_, cy)) in t.cols.iter().enumerate() {
            yb[(rr, cc)] = ys[(ry, cy)];
        }
    }
    let prod = t.panel_x.dot(&yb);
    for (rr, &(r, _)) in t.rows.iter().enumerate() {
        for (cc, &(c, _)) in t.cols.iter().enumerate() {
            acc[(r, c)] += prod[(rr, cc)];
        }
    }
}

/// Ragged pair-space ring product: `(X·Y)_ij = Σ_k X_ik Y_kj`, projected
/// onto the OUTPUT pair's pattern — the contraction the drCCD ring terms
/// (BT, TB, TBT) need, with every factor living on the SAME ragged
/// structure `rg` (dRPA's B and T share the Eq-8 pattern by construction).
/// The vectors `x`, `y` and the result hold one block per ordered pair
/// ([`Ragged::ordered`], [`Ragged::ordered_blocks`]): neither factor needs
/// `x_ji = x_ijᵀ`.
///
/// Per output pair (i, j) and middle occupied k with both (i,k) and (k,j)
/// blocks present: the contraction index runs over Db_ik ∩ Da_kj, output
/// rows over Da_ij ∩ Da_ik, output columns over Db_ij ∩ Db_kj — three
/// intersections resolved through the O(1) position maps, then ONE
/// domain-sized GEMM per (i,k,j) triple and a scatter-add. Cost scales
/// with present pairs × domain³ instead of the dense (no·nv)³.
///
/// Rayon-parallel over output pairs (each writes only its own block —
/// deterministic by construction). The result is NOT pattern-masked here;
/// callers project with [`apply_pattern`] when required.
pub fn ring_product(rg: &Ragged, x: &[Array2<f64>], y: &[Array2<f64>]) -> Vec<Array2<f64>> {
    let scratch = ring_worker_bytes(rg.widest(), rg.occupied().count());
    let width = WorkerWidth::beside_live(scratch, 0, None);
    ring_product_blocks(width, false, rg, x, y)
}

/// [`ring_product`] on at most the workers of `width`, for a caller that has
/// charged the pool with one worker already.
pub(crate) fn ring_product_at(
    width: WorkerWidth,
    rg: &Ragged,
    x: &[Array2<f64>],
    y: &[Array2<f64>],
) -> Vec<Array2<f64>> {
    ring_product_blocks(width, true, rg, x, y)
}

fn ring_product_blocks(
    width: WorkerWidth,
    first_charged: bool,
    rg: &Ragged,
    x: &[Array2<f64>],
    y: &[Array2<f64>],
) -> Vec<Array2<f64>> {
    let order = OrderedPairs::of(rg);
    ring_blocks(width, order.refs.len(), first_charged, |o| {
        let out = order.refs[o];
        let mut acc = Array2::<f64>::zeros((out.rows(rg).len(), out.cols(rg).len()));
        // One gathered panel at a time; [`RingPlan`] keeps them all.
        for idx in triple_index_sets(rg, &order, out) {
            accumulate_triple(&mut acc, &RingTriple::gather(idx, x), y);
        }
        acc
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A block on two virtuals with every denominator 1, the pattern `pat` and
    /// the level shifts `shift`.
    fn two_virtuals(pat: [bool; 4], shift: &[(u32, f64)]) -> PairBlock {
        let all = vec![0, 1];
        PairBlock {
            i: 0,
            j: 1,
            pat: pat.to_vec(),
            j_blk: Array2::zeros((2, 2)),
            denom: Denominators {
                row: vec![0.5; 2],
                col: vec![0.5; 2],
                occ: [0.0; 2],
                shift: shift.into(),
            },
            pos_da: all.clone(),
            pos_db: all.clone(),
            da: all.clone(),
            db: all,
        }
    }

    /// The domain weight of a virtual has no kink where two of its amplitude
    /// weights cross (the largest of them has one), and is exactly 0 or 1 on a
    /// sharp mask.
    #[test]
    fn the_virtual_weights_are_smooth_where_amplitude_weights_cross() {
        // the weights of (0, 0) and (0, 1) cross at s = 0
        let at = |s: f64| {
            let pb = two_virtuals([true; 4], &[(0, 1.0 + s), (1, 1.0 - s), (3, 2.0)]);
            pb.virtual_weights()[0]
        };
        let h = 1e-5;
        let (left, right) = ((at(0.0) - at(-h)) / h, (at(h) - at(0.0)) / h);
        assert!(
            (left - right).abs() < 1e-3,
            "slopes {left:.6} and {right:.6}"
        );
        let sharp = two_virtuals([true, false, false, false], &[]);
        assert_eq!(sharp.virtual_weights(), [1.0, 0.0]);
    }

    /// A level shift listed for row ≤ column acts on both elements of a pair,
    /// in every function that reads it, on a square block and on one with a row
    /// more than columns. A shift on the diagonal is applied once.
    #[test]
    fn a_shift_listed_once_acts_on_both_elements() {
        const N: usize = 5;
        for rows in [N, N + 1] {
            let at = |r: usize, c: usize| (r * N + c) as u32;
            let listed = [(0, 0), (0, 3), (1, 2), (1, 4), (2, 2), (2, 4), (3, 4)];
            let of = |(k, &(r, c)): (usize, &(usize, usize))| (at(r, c), 0.5 + k as f64);
            let d = Denominators {
                row: (0..rows).map(|a| 0.3 * a as f64).collect(),
                col: (0..N).map(|a| 0.3 * a as f64).collect(),
                occ: [-1.0, -0.7],
                shift: listed.iter().enumerate().map(of).collect(),
            };
            let want = |r: usize, c: usize| {
                let k = listed.iter().position(|&l| l == (r.min(c), r.max(c)));
                k.map_or(0.0, |k| 0.5 + k as f64)
            };
            let t = Array2::from_shape_fn((rows, N), |(r, c)| 1.0 + (r * 7 + c) as f64);
            let (mut sum, mut damped) = (Array2::zeros(t.dim()), t.clone());
            d.add_shift(&t, &mut sum);
            d.damp(&mut damped);
            let quotient = d.divide(&t);
            for ((r, c), &x) in t.indexed_iter() {
                let (s, plain) = (want(r, c), d.at(r, c));
                assert_eq!(d.shift_at(r, c), s, "({r}, {c})");
                assert_eq!(sum[(r, c)], s * x, "({r}, {c})");
                assert_eq!(quotient[(r, c)], x / (plain + s), "({r}, {c})");
                assert_eq!(damped[(r, c)], x / (1.0 + s / plain).sqrt(), "({r}, {c})");
            }
        }
    }
    use crate::pair_product::PairProduct;
    use ndarray::{s, Axis};

    /// The one pair (0, 1) with a full (1 × m) block and the given denominators.
    fn diag_block(denom: &[f64]) -> Ragged {
        let m = denom.len();
        let j_blk = Array2::from_shape_fn((1, m), |(_, c)| 0.3 + 0.1 * c as f64);
        let pb = PairBlock {
            i: 0,
            j: 1,
            da: vec![0],
            db: (0..m).collect(),
            pat: vec![true; m],
            j_blk,
            denom: Denominators {
                shift: Default::default(),
                row: vec![0.0],
                col: denom.to_vec(),
                occ: [0.0; 2],
            },
            pos_da: position_map(&[0], m).unwrap(),
            pos_db: (0..m).collect(),
        };
        Ragged::from_pairs(vec![pb], Array2::zeros((m, m)))
    }

    /// A block on global domains `da` × `db` of an `nv`-virtual space (only
    /// the index fields matter to a gather).
    fn index_block(da: Vec<usize>, db: Vec<usize>, nv: usize) -> PairBlock {
        let pos_da = position_map(&da, nv).unwrap();
        let pos_db = position_map(&db, nv).unwrap();
        let (na, nb) = (da.len(), db.len());
        PairBlock {
            i: 0,
            j: 0,
            pat: vec![true; na * nb],
            j_blk: Array2::zeros((na, nb)),
            denom: Denominators {
                shift: Default::default(),
                row: vec![0.0; na],
                col: vec![1.0; nb],
                occ: [0.0; 2],
            },
            da,
            db,
            pos_da,
            pos_db,
        }
    }

    /// The gather as it was before the column runs: one position lookup per
    /// element, row-major. The oracle of the test below.
    fn gather_elementwise(
        out: &mut Array2<f64>,
        src: &PairBlock,
        dst: &PairBlock,
        coeff: f64,
        tq: &Array2<f64>,
    ) -> u64 {
        let mut n = 0u64;
        for (r, &a) in dst.da.iter().enumerate() {
            let sr = src.pos_da[a];
            if sr == usize::MAX {
                continue;
            }
            for (c, &b) in dst.db.iter().enumerate() {
                let sc = src.pos_db[b];
                if sc == usize::MAX {
                    continue;
                }
                out[(r, c)] += coeff * tq[(sr, sc)];
                n += 1;
            }
        }
        n
    }

    /// The run-based [`gather_into`] is bitwise the element-by-element
    /// gather, flop count included: random domain subsets of a 60-virtual
    /// space (runs of every length, gaps, a disjoint pair, a full overlap),
    /// accumulating onto a nonzero output, also from a column-major output.
    #[test]
    fn run_gather_is_bitwise_the_elementwise_gather() {
        let nv = 60;
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut subset = |keep: f64| -> Vec<usize> { (0..nv).filter(|_| rnd() < keep).collect() };
        let mut cases: Vec<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>)> = Vec::new();
        for keep in [0.2, 0.5, 0.8, 0.95] {
            cases.push((subset(keep), subset(keep), subset(keep), subset(keep)));
        }
        let all: Vec<usize> = (0..nv).collect();
        cases.push((all.clone(), all.clone(), all.clone(), all.clone()));
        cases.push((
            (0..20).collect(),
            (0..20).collect(),
            (30..50).collect(),
            (30..50).collect(),
        ));
        let mut seed2 = 99u64;
        let mut val = || {
            seed2 = seed2
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed2 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut checked = 0u64;
        for (dda, ddb, sda, sdb) in cases {
            let dst = index_block(dda, ddb, nv);
            let src = index_block(sda, sdb, nv);
            let tq = Array2::from_shape_fn((src.da.len(), src.db.len()), |_| val());
            let out0 = Array2::from_shape_fn((dst.da.len(), dst.db.len()), |_| val());
            let coeff = -0.37;
            let mut want = out0.clone();
            let n_want = gather_elementwise(&mut want, &src, &dst, coeff, &tq);
            let mut got = out0.clone();
            let mut n_got = 0u64;
            gather_into(&mut got, &src, &dst, coeff, &tq, &mut n_got);
            assert_eq!(n_got, n_want);
            assert!(want
                .iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            // a column-major output and source: same bits
            use ndarray::ShapeBuilder;
            let mut got_f = Array2::<f64>::zeros(out0.dim().f());
            got_f.assign(&out0);
            let mut tq_f = Array2::<f64>::zeros(tq.dim().f());
            tq_f.assign(&tq);
            assert!(got_f.nrows() <= 1 || got_f.ncols() <= 1 || !got_f.is_standard_layout());
            let mut n_f = 0u64;
            gather_into(&mut got_f, &src, &dst, coeff, &tq_f, &mut n_f);
            assert_eq!(n_f, n_want);
            assert!(want
                .iter()
                .zip(&got_f)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            checked += n_want;
        }
        assert!(
            checked > 5_000,
            "the cases gathered only {checked} elements"
        );
    }

    /// `kept_fraction` counts retained entries over the FULL `(no·nv)²`
    /// space, in both orders of a pair: one 1×5 block with 4 of 5 kept, in a
    /// no = 2, nv = 5 space, is 8/100 exactly (a per-block or per-pair
    /// denominator gives 4/5).
    #[test]
    fn kept_fraction_is_over_the_full_amplitude_space() {
        let mut rg = diag_block(&[1.0; 5]);
        rg.pairs[0].pat[2] = false;
        assert_eq!(
            kept_fraction(&rg, 2, 5).to_bits(),
            (8.0f64 / 100.0).to_bits()
        );
    }

    /// The explicit-rhs seam: `rhs = −J` is the amplitude solve bit for bit,
    /// and the solve is linear in the rhs — doubling it (exact in floating
    /// point: every CG scalar is scale-invariant) doubles every amplitude
    /// exactly. A seam that ignored `rhs` (solving −J regardless) fails the
    /// second check.
    #[test]
    fn explicit_rhs_matches_the_amplitude_solve_and_is_linear() {
        let m = 5;
        let mut rg = diag_block(&[1.5, 1.8, 2.1, 2.6, 3.0]);
        rg.f_vv = Arc::new(Array2::from_shape_fn((m, m), |(a, b)| {
            if a == b {
                1.0 + 0.3 * a as f64
            } else {
                0.05
            }
        }));
        let f_oo = Array2::from_diag_elem(2, -0.4);
        let base = solve_ragged_traced(&rg, &f_oo, 1e-12, 100).unwrap();
        assert!(base.converged);
        let neg_j: Vec<Array2<f64>> = rg.pairs.iter().map(|pb| -&pb.j_blk).collect();
        let same = solve_ragged_rhs(&rg, &f_oo, &neg_j, 1e-12, 100).unwrap();
        let bits = |t: &[Array2<f64>]| -> Vec<u64> {
            t.iter()
                .flat_map(|b| b.iter().map(|x| x.to_bits()))
                .collect()
        };
        assert_eq!(bits(&same.t), bits(&base.t));
        assert_eq!(same.iterations, base.iterations);
        let twice: Vec<Array2<f64>> = neg_j.iter().map(|b| b * 2.0).collect();
        let doubled = solve_ragged_rhs(&rg, &f_oo, &twice, 1e-12, 100).unwrap();
        let scaled: Vec<Array2<f64>> = base.t.iter().map(|b| b * 2.0).collect();
        assert_eq!(bits(&doubled.t), bits(&scaled));
    }

    /// The six pairs of three occupieds over twelve virtuals, Eq-8 masks of
    /// several sizes, coupled through an off-diagonal `f_oo`.
    fn coupled_system() -> (Ragged, Array2<f64>) {
        coupled_system_of(&[-1.2, -0.9, -0.6])
    }

    pub(crate) fn coupled_system_of(fo: &[f64]) -> (Ragged, Array2<f64>) {
        coupled_system_under(fo, 1e-3.into())
    }

    /// The integrals of pair `(i, j)` of [`coupled_system_of`], `J_ij = J_jiᵀ`.
    fn coupled_integrals(i: usize, j: usize, nv: usize) -> Array2<f64> {
        if i > j {
            return coupled_integrals(j, i, nv).reversed_axes();
        }
        Array2::from_shape_fn((nv, nv), |(a, b)| {
            let x = (1 + a * (i + 1)) as f64 * 0.7 + (1 + b * (j + 1)) as f64 * 0.7;
            0.1 * x.sin() * (-0.3 * (a + b) as f64 - 0.8 * i.abs_diff(j) as f64).exp()
        })
    }

    /// The numerator of the occupied gate of pair `(i, j)` of these integrals.
    fn coupled_numerator(f_oo: &Array2<f64>, (i, j): (usize, usize), nv: usize) -> Array2<f64> {
        let no = f_oo.nrows();
        let all: Vec<Vec<Array2<f64>>> = (0..no)
            .map(|k| (0..no).map(|l| coupled_integrals(k, l, nv)).collect())
            .collect();
        occupied_couplings(f_oo, (i, j), |k, l| all[k][l].view())
    }

    /// [`coupled_system_of`] masked by `cut`; if smooth, with the level shifts of
    /// all three gates.
    pub(crate) fn coupled_system_under(fo: &[f64], cut: Cutoff) -> (Ragged, Array2<f64>) {
        let (no, nv) = (fo.len(), 12);
        let (fo, fv): (Vec<f64>, Vec<f64>) = (
            fo.to_vec(),
            (0..nv).map(|a| 0.2 + 0.25 * a as f64).collect(),
        );
        let fock = |e: &[f64], c: f64| {
            Array2::from_shape_fn((e.len(), e.len()), |(p, q)| {
                if p == q {
                    e[p]
                } else {
                    c / (1.0 + p.abs_diff(q) as f64)
                }
            })
        };
        let (f_oo, f_vv) = (fock(&fo, 0.12), fock(&fv, 0.1));
        let cand: Vec<usize> = (0..nv).collect();
        let mut pairs = Vec::new();
        for i in 0..no {
            for j in i..no {
                let g = coupled_integrals(i, j, nv);
                let near = &NearLevels::default();
                let mut dressed = Vec::new();
                if cut.is_smooth() {
                    let e_occ = (fo[i], fo[j]);
                    dressed.push(fock_dressed(&g, &cand, &f_vv, e_occ, &fv, 1.0));
                    let n = coupled_numerator(&f_oo, (i, j), nv);
                    dressed.push(occupied_gate(n, &cand, e_occ, &fv, 1.0));
                }
                let fock = (fo.as_slice(), fv.as_slice());
                let of = pair_blocks_gated((i, j), &g, &g, &dressed, &cand, fock, (cut, near));
                assert!(!of.is_empty(), "a retained element");
                pairs.extend(of);
            }
        }
        (Ragged::from_pairs(pairs, f_vv), f_oo)
    }

    /// The halved solve stores one half of `(i, j)` and `(j, i)` and mirrors it:
    /// the level shift must be the same for `(ij, ab)` and `(ji, ba)`, and for
    /// `ab` and `ba`, with the occupied gate too. The blocks of `(j, i)` are built
    /// here from its own integrals, not from the mirror. Without the swap in the
    /// weight, or with one of the two sums of the numerator only, this fails.
    #[test]
    fn the_level_shift_of_the_occupied_gate_is_symmetric_in_the_pair() {
        let cut = Cutoff {
            eps: 1e-3,
            ratio: 2.0,
        };
        let (rg, f_oo) = coupled_system_under(&[-1.2, -0.9, -0.6], cut);
        check_swap_closed(&rg).unwrap();
        let nv = 12;
        let fo: Vec<f64> = f_oo.diag().to_vec();
        let fv: Vec<f64> = (0..nv).map(|a| 0.2 + 0.25 * a as f64).collect();
        let f_vv = Array2::from_shape_fn((nv, nv), |(p, q)| match p == q {
            true => fv[p],
            false => 0.1 / (1.0 + p.abs_diff(q) as f64),
        });
        let cand: Vec<usize> = (0..nv).collect();
        let near = NearLevels::default();
        // strong couplings, so that the occupied gate decides some of the weights:
        // it reads the elements off the diagonal only
        let strong = f_oo.mapv(|x| 10.0 * x);
        let kappa = Some(1.0);
        let of = |i: usize, j: usize, occupied: bool| {
            let g = coupled_integrals(i, j, nv);
            let n = occupied.then(|| coupled_numerator(&strong, (i, j), nv));
            pair_blocks_screened(i, j, &g, &cand, nv, &f_vv, &fo, &fv, cut, kappa, &near, n)
        };
        // the shift of a block on the whole square, NaN where nothing is kept.
        // Of (a, b) and (b, a) the block stores the row ≤ column one for both
        let shift = |pb: &PairBlock| {
            let mut out = Array2::from_elem((nv, nv), f64::NAN);
            for (r, &a) in pb.da.iter().enumerate() {
                for (c, &b) in pb.db.iter().enumerate() {
                    if pb.pat[r * pb.db.len() + c] {
                        out[(a, b)] = 0.0;
                    }
                }
            }
            for &(at, x) in pb.denom.shift.iter() {
                let at = at as usize;
                let (a, b) = (pb.da[at / pb.db.len()], pb.db[at % pb.db.len()]);
                assert!(a <= b && !out[(a, b)].is_nan() && !out[(b, a)].is_nan());
                (out[(a, b)], out[(b, a)]) = (x, x);
            }
            out
        };
        let same = |x: &Array2<f64>, y: &Array2<f64>| {
            x.iter().zip(y).all(|(x, y)| {
                x.is_nan() == y.is_nan() && (x.is_nan() || (x - y).abs() <= 1e-10 * x.abs())
            })
        };
        let (mut partial, mut moved) = (0, 0);
        for i in 0..3 {
            for j in i..3 {
                let (ij, ji) = (of(i, j, true), of(j, i, true));
                let s = shift(&ij[0]);
                assert!(same(&s, &s.t().to_owned()), "({i},{j}) under a <-> b");
                assert!(same(&s, &shift(&ji[0])), "({i},{j}) against ({j},{i})");
                partial += s.iter().filter(|&&x| x > 0.0).count();
                moved += usize::from(!same(&s, &shift(&of(i, j, false)[0])));
            }
        }
        assert!(
            partial > 0 && moved > 0,
            "{partial} partial, {moved} pairs moved by the gate"
        );
    }

    /// The loop [`pcg_steered`] ran before it moved to [`pcg_with`], in memory
    /// on one rank: `(t, iterations, relres, converged, trace)`.
    fn former_pcg(
        rg: &Ragged,
        f_oo: &Array2<f64>,
        (rtol, max_iter): (f64, usize),
        mut steer: impl FnMut(f64) -> Option<f64>,
    ) -> (Vec<Array2<f64>>, usize, f64, bool, CgTrace) {
        let mut r = neg_j_rhs(rg);
        for (b, pb) in r.iter_mut().zip(&rg.pairs) {
            pb.project(b);
        }
        let bnorm = rg.dot(&r, &r).sqrt();
        let quotient = |r: &[Array2<f64>]| -> Vec<Array2<f64>> {
            let z = r.iter().zip(&rg.pairs);
            z.map(|(r, pb)| pb.denom.divide(r)).collect()
        };
        let mut t = rg.owned_zeros();
        let mut p = quotient(&r);
        let mut rz = rg.dot(&r, &p);
        let (mut rz_new, mut trace) = (rz, CgTrace::default());
        let (mut it, mut relres, mut target) = (0, 1.0, rtol);
        let converged = loop {
            let mut reached = false;
            while it < max_iter {
                if it > 0 {
                    let beta = rz_new / rz;
                    trace.betas.push(beta);
                    for ((pk, rk), pb) in p.iter_mut().zip(&r).zip(&rg.pairs) {
                        pb.denom.zip_quotient(pk, rk, |p, z| *p = z + beta * *p);
                    }
                    rz = rz_new;
                }
                it += 1;
                let ap = PairProduct::new(rg, f_oo, &[], Parity::Even)
                    .unwrap()
                    .apply(&p, &mut 0);
                let alpha = rz / rg.dot(&p, &ap);
                trace.alphas.push(alpha);
                for k in 0..t.len() {
                    t[k].scaled_add(alpha, &p[k]);
                    r[k].scaled_add(-alpha, &ap[k]);
                }
                relres = rg.dot(&r, &r).sqrt() / bnorm;
                rz_new = rg.dot(&r, &quotient(&r));
                if relres < target {
                    reached = true;
                    break;
                }
            }
            if !reached {
                break false;
            }
            match steer(relres) {
                Some(tighter) if relres >= tighter => target = tighter,
                _ => break true,
            }
        };
        (t, it, relres, converged, trace)
    }

    /// Catches: the shared recurrence taking another step count or other
    /// iterates than the loop it replaced (a reordered update, a restart where
    /// the tolerance tightens, an off-by-one at `max_iter`), and vectors on
    /// scratch disk giving other bits than vectors in memory.
    #[test]
    fn the_shared_recurrence_is_the_former_loop_on_both_tiers() {
        let (rg, f_oo) = coupled_system();
        let panels = pcg_panels(&rg);
        assert!(panels.len() >= 3, "vacuous: {} panels", panels.len());
        assert!(rg.pairs.iter().any(|pb| pb.pat.contains(&false)));
        let bits =
            |t: &[Array2<f64>]| -> Vec<u64> { t.iter().flatten().map(|x| x.to_bits()).collect() };
        let tighten = |_: f64| Some(1e-10);
        let stay = |_: f64| None;
        let rules: [(f64, usize, &dyn Fn(f64) -> Option<f64>); 3] = [
            (1e-10, 200, &stay),
            (1e-3, 200, &tighten),
            (1e-10, 4, &stay),
        ];
        let mut steps = Vec::new();
        let product = PairProduct::new(&rg, &f_oo, &[], Parity::Even).unwrap();
        for (rtol, max_iter, steer) in rules {
            let (t, it, relres, converged, trace) = former_pcg(&rg, &f_oo, (rtol, max_iter), steer);
            // the widest panels, one block each, and a width between
            let disk = |panel_elems| PcgPlace {
                tier: Tier::Disk,
                panel_elems,
            };
            for at in [Tier::Memory.into(), disk(usize::MAX), disk(0), disk(150)] {
                let got = pcg_steered(
                    &rg,
                    neg_j_rhs(&rg),
                    rtol,
                    max_iter,
                    at,
                    |p, first, ap, flops| product.apply_from(p, first, ap, flops),
                    steer,
                )
                .unwrap();
                let label = format!("{at:?}, rtol {rtol:e}, at most {max_iter}");
                assert_eq!((got.iterations, got.converged), (it, converged), "{label}");
                assert_eq!(got.relres.to_bits(), relres.to_bits(), "{label}");
                assert_eq!(got.trace.alphas, trace.alphas, "{label}");
                assert_eq!(got.trace.betas, trace.betas, "{label}");
                assert_eq!(bits(&got.t), bits(&t), "{label}");
            }
            steps.push((it, converged));
        }
        // The tightened solve is the direct one; the capped one stops short.
        assert!(steps[0].1 && steps[0].0 > 5, "vacuous: {steps:?}");
        assert_eq!(steps[1], steps[0]);
        assert_eq!(steps[2], (4, false));
    }

    /// On disk a panel of a vector is one read or one write, however many
    /// blocks it holds. Catches: IO per pair block (what made a forced-disk
    /// solve 10 to 30 times slower), a vector read twice in one pass, and zeros
    /// written at the start.
    #[test]
    fn a_panel_is_one_read_or_write_per_vector() {
        use ferric_tensors::store::trace::record_io;
        // 21 blocks: half a buffer, an eighth of a vector, holds several.
        let (rg, f_oo) = coupled_system_of(&[-1.6, -1.4, -1.2, -1.0, -0.8, -0.6]);
        let product = PairProduct::new(&rg, &f_oo, &[], Parity::Even).unwrap();
        let blocks = rg.pairs.len();
        for panel_elems in [usize::MAX, 0] {
            let at = PcgPlace {
                tier: Tier::Disk,
                panel_elems,
            };
            let np = Passes::at(&rg, at).panels.len();
            assert_eq!(np == blocks, panel_elems == 0, "vacuous: {np} panels");
            let (s, files) = record_io(|| {
                solve_ragged_into(&rg, 1e-10, 200, at, |p, first, ap, flops| {
                    product.apply_from(p, first, ap, flops)
                })
                .unwrap()
            });
            let (np, it) = (np as u64, s.iterations as u64);
            assert!(it > 3);
            let calls = |what: &str| {
                let mut of = files.iter().filter(|f| f.what.ends_with(what));
                let c = of.next().expect("a file of this vector").calls;
                assert!(of.next().is_none());
                (c.reads, c.writes)
            };
            // One pass per product, step and new direction (the first is formed
            // from the residual too), and the amplitudes read back at the end.
            assert_eq!(calls("A p"), (it * np, it * np));
            assert_eq!(calls("amplitudes"), ((it + 1) * np, it * np));
            assert_eq!(calls("residual"), (2 * it * np, (it + 1) * np));
            assert_eq!(files.len(), 3);
        }
    }

    /// The panels follow the budget: the widest from the least the solve is
    /// charged on, one block when nothing is left.
    #[test]
    fn panels_narrow_to_one_block_below_the_least_budget() {
        let (rg, _) = coupled_system();
        let count = |budget| pcg_panels_within(&rg, pcg_panel_elems(&rg, budget)).len();
        let least = solve_bytes_at(&rg, 0, Tier::Disk);
        assert_eq!(count(usize::MAX), pcg_panels(&rg).len());
        assert_eq!(count(least), pcg_panels(&rg).len());
        assert_eq!(count(0), rg.pairs.len());
        let between = least - amplitude_vector_bytes(&rg) * 3 / 4;
        assert!((pcg_panels(&rg).len()..=rg.pairs.len()).contains(&count(between)));
    }

    /// The CG-coefficient κ estimate on an operator with a KNOWN spectrum:
    /// A = diag(1..m) with a unit preconditioner is plain CG, which resolves
    /// all m distinct eigenvalues in m steps, so κ_est must be m; with the
    /// exact diagonal as preconditioner the preconditioned operator is the
    /// identity (κ = 1, one step).
    #[test]
    fn lanczos_kappa_recovers_a_known_spectrum() {
        let m = 6;
        let d: Vec<f64> = (1..=m).map(|x| x as f64).collect();
        let matvec = |p: &[Array2<f64>], _: &mut u64| -> Vec<Array2<f64>> {
            vec![Array2::from_shape_fn((1, m), |(_, c)| p[0][(0, c)] * d[c])]
        };
        let plain = solve_ragged_with_trace(&diag_block(&[1.0; 6]), 1e-13, 50, matvec);
        assert!(plain.converged);
        let k = lanczos_kappa(&plain.trace);
        assert!(
            (k - m as f64).abs() < 1e-8 * m as f64,
            "unit preconditioner: kappa {k} != {m}"
        );
        let pre = solve_ragged_with_trace(&diag_block(&d), 1e-13, 50, matvec);
        assert_eq!(pre.iterations, 1);
        let k1 = lanczos_kappa(&pre.trace);
        assert!((k1 - 1.0).abs() < 1e-12, "exact preconditioner: kappa {k1}");
        assert!(lanczos_kappa(&CgTrace::default()).is_nan());
    }

    /// The swap-closure assertion the stationary energy relies on: a block
    /// built by the Eq-8 builder passes; flipping ONE pattern element (its
    /// mirror left alone) or giving the block unequal domains fails.
    #[test]
    fn swap_closure_check_catches_a_one_sided_pattern() {
        let nv = 6;
        let g = Array2::from_shape_fn((nv, nv), |(a, b)| {
            1e-3 * (((a * 7 + b * 3) % 5) as f64 - 2.0)
        });
        let fo = vec![-1.0, -0.8];
        let fv = vec![1.0; nv];
        let cand: Vec<usize> = (0..nv).collect();
        let pb = pair_block_from_g_cand(0, 1, &g, &cand, nv, &fo, &fv, 1.5e-3).unwrap();
        let n = pb.da.len();
        let rg = |pb: PairBlock| Ragged::from_pairs(vec![pb], Array2::zeros((nv, nv)));
        assert!(check_swap_closed(&rg(pb.clone())).is_ok());
        let off = (0..n * n)
            .find(|&k| k / n != k % n && pb.pat[k])
            .expect("an off-diagonal retained element");
        let mut broken = pb.clone();
        broken.pat[off] = false;
        assert!(check_swap_closed(&rg(broken)).is_err());
        let mut short = pb;
        short.db.pop();
        assert!(check_swap_closed(&rg(short)).is_err());
    }

    /// Byte-identity guard for the ferric-pbc seam: with `gate = g` the gated
    /// builder IS the original (every field bitwise), on a block with
    /// elements straddling eps in both orientations.
    #[test]
    fn gated_with_gate_equal_to_g_is_bitwise_the_original() {
        let nv = 5;
        let mut seed = 99u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let g = Array2::from_shape_fn((nv, nv), |_| 1e-3 * rnd());
        let fo = vec![-1.0, -0.7];
        let fv: Vec<f64> = (0..nv).map(|a| 1.0 + a as f64).collect();
        let cand: Vec<usize> = (0..nv).collect();
        for eps in [0.0, 1e-4, 2e-4, 1.0] {
            let a = pair_block_from_g_cand(0, 1, &g, &cand, nv, &fo, &fv, eps);
            let b = pair_block_from_g_cand_gated(0, 1, &g, &g, &cand, nv, &fo, &fv, eps);
            match (a, b) {
                (None, None) => assert_eq!(eps, 1.0),
                (Some(a), Some(b)) => {
                    assert_eq!(
                        (a.i, a.j, &a.da, &a.db, &a.pat),
                        (b.i, b.j, &b.da, &b.db, &b.pat)
                    );
                    assert_eq!((&a.pos_da, &a.pos_db), (&b.pos_da, &b.pos_db));
                    assert_eq!(a.denom, b.denom);
                    assert!(a
                        .j_blk
                        .iter()
                        .zip(b.j_blk.iter())
                        .all(|(p, q)| p.to_bits() == q.to_bits()));
                }
                _ => panic!("gated and original disagree on emptiness at eps {eps}"),
            }
        }
        // And the gate is really consulted: an all-zero gate at eps > 0
        // retains nothing although g has elements above eps.
        let zero = Array2::<f64>::zeros((nv, nv));
        assert!(pair_block_from_g_cand_gated(0, 1, &g, &zero, &cand, nv, &fo, &fv, 1e-4).is_none());
    }

    /// Random pair data for the Fock-gate tests: (g, f_vv, fo, fv, cand) on
    /// a 7-virtual space with a 5-element candidate subset.
    #[allow(clippy::type_complexity)]
    fn fock_gate_data() -> (Array2<f64>, Array2<f64>, Vec<f64>, Vec<f64>, Vec<usize>) {
        let nv = 7;
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let cand = vec![0usize, 2, 3, 5, 6];
        let nc = cand.len();
        // candidate 0 has ZERO integrals with everything (the symmetry-zero
        // case): Eq 8 can never keep it, its dressed integral is not zero
        let g = Array2::from_shape_fn((nc, nc), |(a, b)| {
            let x = 1e-3 * rnd();
            if a == 0 || b == 0 {
                0.0
            } else {
                x
            }
        });
        let mut f_vv = Array2::from_shape_fn((nv, nv), |_| 0.2 * rnd());
        f_vv = &f_vv + &f_vv.t();
        let fv: Vec<f64> = (0..nv).map(|a| 0.5 + 0.3 * a as f64).collect();
        for a in 0..nv {
            f_vv[(a, a)] = fv[a];
        }
        (g, f_vv, vec![-0.9, -0.6, -0.4], fv, cand)
    }

    /// The gate against an independent elementwise transcription of
    /// g̃_ab = g_ab − Σ_{c≠a} F_ac g_cb/Δ_cb − Σ_{c≠b} g_ac F_cb/Δ_ac, and its
    /// pair-transpose covariance gate(gᵀ, i↔j) = gate(g)ᵀ. Mutation seen to
    /// fail (2026-11-16): dropping either Fock product breaks both checks.
    #[test]
    fn fock_dressed_gate_matches_elementwise_formula_and_is_transpose_covariant() {
        let (g, f_vv, fo, fv, cand) = fock_gate_data();
        let nc = cand.len();
        let (i, j) = (0usize, 2usize);
        let kappa = 0.3;
        let gate = fock_dressed_gate(&g, &cand, &f_vv, fo[i], fo[j], &fv, kappa);
        let d = |r: usize, c: usize| fv[cand[r]] + fv[cand[c]] - fo[i] - fo[j];
        let mut worst = 0.0f64;
        for a in 0..nc {
            for b in 0..nc {
                let mut gt = g[(a, b)];
                for c in 0..nc {
                    if c != a {
                        gt -= f_vv[(cand[a], cand[c])] * g[(c, b)] / d(c, b);
                    }
                    if c != b {
                        gt -= g[(a, c)] * f_vv[(cand[c], cand[b])] / d(a, c);
                    }
                }
                let want = g[(a, b)].abs().max(gt.abs() / kappa);
                worst = worst.max((gate[(a, b)] - want).abs());
                assert!(gate[(a, b)] >= g[(a, b)].abs(), "union never drops Eq 8");
            }
        }
        assert!(worst < 1e-18, "gate vs elementwise formula: {worst:.2e}");
        let gt = g.t().to_owned();
        let gate_t = fock_dressed_gate(&gt, &cand, &f_vv, fo[j], fo[i], &fv, kappa);
        let dev = (&gate_t - &gate.t())
            .iter()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(dev < 1e-18, "transpose covariance: {dev:.2e}");
    }

    /// Factorized pair data g = B_iᵀ B_j (so |g_ab| ≤ q_ia q_jb holds
    /// exactly), a dense symmetric F_vv with diagonal fv, and fo < 0.
    #[allow(clippy::type_complexity)]
    fn factorized_pair(
        nv: usize,
        naux: usize,
        seed: u64,
    ) -> (Array2<f64>, Vec<f64>, Array2<f64>, Vec<f64>, Vec<f64>) {
        let mut st = seed;
        let mut rnd = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        // two occupieds; decaying columns so the Schwarz factors spread
        let mut b = Array2::<f64>::zeros((naux, 2 * nv));
        for k in 0..2 {
            for a in 0..nv {
                let amp = (-(a as f64) * 0.35 * (1.0 + k as f64)).exp();
                for p in 0..naux {
                    b[(p, k * nv + a)] = amp * rnd();
                }
            }
        }
        let g = b.slice(s![.., 0..nv]).t().dot(&b.slice(s![.., nv..2 * nv]));
        let q: Vec<f64> = (0..2 * nv)
            .map(|c| b.column(c).dot(&b.column(c)).sqrt())
            .collect();
        let mut f = Array2::<f64>::zeros((nv, nv));
        let fv: Vec<f64> = (0..nv).map(|a| 0.6 + 0.1 * a as f64).collect();
        for a in 0..nv {
            f[(a, a)] = fv[a];
            for c in 0..a {
                let x = 0.3 * rnd();
                f[(a, c)] = x;
                f[(c, a)] = x;
            }
        }
        (g, q, f, fv, vec![-0.5, -0.4])
    }

    /// The rectangular gate (Fock sums over every virtual) is the full-square
    /// gate restricted to the candidates, and NOT the candidate-square gate
    /// (whose sums run over the candidates only — the pre-2026-11-19 bug).
    #[test]
    fn rect_gate_is_the_full_square_gate_restricted() {
        let nv = 12;
        let (g, _, f, fv, fo) = factorized_pair(nv, 20, 7);
        let all: Vec<usize> = (0..nv).collect();
        let cand = vec![0usize, 2, 3, 7, 11];
        let full = fock_dressed_gate(&g, &all, &f, fo[0], fo[1], &fv, 0.5);
        let g_cf = g.select(Axis(0), &cand);
        let g_fc = g.select(Axis(1), &cand);
        let rect = fock_dressed_gate_rect(&g_cf, &g_fc, &cand, &f, fo[0], fo[1], &fv, 0.5);
        let g_cc = g_cf.select(Axis(1), &cand);
        let sq = fock_dressed_gate(&g_cc, &cand, &f, fo[0], fo[1], &fv, 0.5);
        let (mut dev, mut dsq) = (0.0f64, 0.0f64);
        for (r, &a) in cand.iter().enumerate() {
            for (c, &b) in cand.iter().enumerate() {
                dev = dev.max((rect[(r, c)] - full[(a, b)]).abs());
                dsq = dsq.max((sq[(r, c)] - full[(a, b)]).abs());
            }
        }
        assert!(dev < 1e-14, "rect vs full-square gate: {dev:.2e}");
        assert!(
            dsq > 1e-6,
            "test cannot see a candidate-only Fock sum: {dsq:.2e}"
        );
    }

    /// The Fock-aware bound dominates the full-square gate elementwise, so a
    /// virtual it rejects has no retained element in either orientation; and
    /// the plain Eq-8 Schwarz filter does NOT (it misses some virtual on this
    /// data), which is what made the bound necessary.
    #[test]
    fn fock_bound_dominates_the_dressed_gate() {
        let nv = 14;
        let kappa = 1.0;
        let mut plain_misses = 0usize;
        for seed in 1..40u64 {
            let (g, q, f, fv, fo) = factorized_pair(nv, 16, seed);
            let all: Vec<usize> = (0..nv).collect();
            let gate = fock_dressed_gate(&g, &all, &f, fo[0], fo[1], &fv, kappa);
            let (w, wmax) = fock_bound_weights(&q, 2, &f, &fo, &fv).unwrap();
            let qmax: Vec<f64> = (0..2)
                .map(|k| q[k * nv..(k + 1) * nv].iter().cloned().fold(0.0, f64::max))
                .collect();
            for a in 0..nv {
                for b in 0..nv {
                    let beta = q[a] * q[nv + b] + q[nv + b] * w[a] + q[a] * w[nv + b];
                    assert!(
                        gate[(a, b)] <= (q[a] * q[nv + b]).max(beta / kappa) * (1.0 + 1e-12),
                        "bound violated at seed {seed} ({a},{b})"
                    );
                }
                // the row/column of a: the largest gate entry anywhere in it
                let reach = (0..nv).fold(0.0f64, |m, b| m.max(gate[(a, b)]).max(gate[(b, a)]));
                // just below that, the gate keeps something in row/col a
                let eps = 0.999 * reach;
                assert!(
                    fock_bound_keeps(&q, &qmax, &w, &wmax, nv, 0, 1, a, eps, kappa),
                    "bound rejected a retained virtual (seed {seed}, a={a})"
                );
                if !(q[a] * qmax[1] >= eps || q[nv + a] * qmax[0] >= eps) {
                    plain_misses += 1;
                }
            }
        }
        assert!(
            plain_misses > 0,
            "plain Schwarz filter never misses: test is vacuous"
        );
    }

    /// No bound without a positive denominator floor: `D_c ≤ 0` for some
    /// `c` returns `None`, and the in-core assembly then keeps every virtual.
    #[test]
    fn fock_bound_weights_refuses_a_nonpositive_denominator() {
        let f = Array2::from_shape_vec((2, 2), vec![0.1, 0.05, 0.05, 0.3]).unwrap();
        let q = vec![1.0, 1.0];
        assert!(fock_bound_weights(&q, 1, &f, &[-0.5], &[0.1, 0.3]).is_some());
        assert!(fock_bound_weights(&q, 1, &f, &[0.2], &[0.1, 0.3]).is_none());
    }

    /// CodeRabbit's toy (PR #671 review): one occupied, whitened row
    /// [1e-6, 1], f_oo = −1, f_vv = [[2, 0.5], [0.5, 2]], ε = 1e-4. The plain
    /// filter keeps only virtual 1; the dressed gate of (0, 1) clears ε, so
    /// the Fock-aware bound must keep virtual 0.
    #[test]
    fn fock_bound_keeps_the_review_toy() {
        let b = Array2::from_shape_vec((1, 2), vec![1e-6, 1.0]).unwrap();
        let g = b.t().dot(&b);
        let f = Array2::from_shape_vec((2, 2), vec![2.0, 0.5, 0.5, 2.0]).unwrap();
        let (fv, fo) = (vec![2.0, 2.0], vec![-1.0]);
        let q = vec![1e-6, 1.0];
        let eps = 1e-4;
        let gate = fock_dressed_gate(&g, &[0, 1], &f, fo[0], fo[0], &fv, 1.0);
        assert!(gate[(0, 1)] > eps, "toy gate {:.3e}", gate[(0, 1)]);
        assert!(
            q[0] * 1.0 < eps,
            "plain filter keeps virtual 0: toy is vacuous"
        );
        let (w, wmax) = fock_bound_weights(&q, 1, &f, &fo, &fv).unwrap();
        assert!(fock_bound_keeps(
            &q,
            &[1.0],
            &w,
            &wmax,
            2,
            0,
            0,
            0,
            eps,
            1.0
        ));
    }

    /// The integrals of a pair (i, i) are their own transpose to the bit, whatever
    /// the rounding of the product that made them: without it no solve would
    /// have a mirror-symmetric right-hand side.
    #[test]
    fn a_pair_of_one_orbital_has_symmetric_integrals() {
        let (g, f_vv, fo, fv, cand) = fock_gate_data();
        let nv = f_vv.nrows();
        let mut g = 0.5 * (&g + &g.t());
        g[(1, 2)] = f64::from_bits(g[(1, 2)].to_bits() + 1);
        assert_ne!(g[(1, 2)], g[(2, 1)]);
        let of = |j| pair_block_from_g_cand(0, j, &g, &cand, nv, &fo, &fv, 0.0).unwrap();
        let own = of(0).j_blk;
        assert_eq!(own, own.t());
        assert_eq!(of(1).j_blk, g);
    }

    /// `fock_screen = None` is the plain builder call, bitwise; `Some`
    /// keeps a superset of the Eq-8 pattern, keeps the retained values from
    /// `g`, stays swap-closed, and is inert at eps = 0. A vacuous κ keeps the
    /// whole candidate square.
    #[test]
    fn screened_blocks_none_is_bitwise_plain_and_some_is_a_superset() {
        let (g, f_vv, fo, fv, cand) = fock_gate_data();
        let nv = f_vv.nrows();
        let (i, j) = (0usize, 1usize);
        let eps = 5e-6;
        let plain_ij = pair_block_from_g_cand(i, j, &g, &cand, nv, &fo, &fv, eps).unwrap();
        let none = pair_blocks_screened(
            i,
            j,
            &g,
            &cand,
            nv,
            &f_vv,
            &fo,
            &fv,
            eps,
            None,
            &NearLevels::default(),
            None,
        );
        assert_eq!(none.len(), 1);
        for (x, y) in none.iter().zip([&plain_ij]) {
            assert_eq!(
                (x.i, x.j, &x.da, &x.db, &x.pat),
                (y.i, y.j, &y.da, &y.db, &y.pat)
            );
            assert!(x
                .j_blk
                .iter()
                .zip(y.j_blk.iter())
                .all(|(p, q)| p.to_bits() == q.to_bits()));
        }
        // The pair holds no Fock block, and its denominators as energies. The blocks a product copies have the values of F.
        let n = none[0].da.len();
        assert_eq!(none[0].held_elems(), n * n + 2 * n);
        let rg = Ragged::from_pairs(none.clone(), f_vv.clone());
        for x in &none {
            let f = rg.fock_on(&x.da);
            let q = x.denom.divide(&x.j_blk);
            for (r, &a) in x.da.iter().enumerate() {
                for (c, &b) in x.db.iter().enumerate() {
                    assert_eq!(f[(r, c)], f_vv[(a, b)]);
                    let (lo, hi) = (fo[x.i].min(fo[x.j]), fo[x.i].max(fo[x.j]));
                    let d = fv[a] + fv[b] - lo - hi;
                    assert_eq!(q[(r, c)], x.j_blk[(r, c)] / d);
                }
            }
        }
        let some = pair_blocks_screened(
            i,
            j,
            &g,
            &cand,
            nv,
            &f_vv,
            &fo,
            &fv,
            eps,
            Some(1.0),
            &NearLevels::default(),
            None,
        );
        let count = |pb: &PairBlock| pb.pat.iter().filter(|&&k| k).count();
        let mut grew = false;
        for (x, y) in some.iter().zip([&plain_ij]) {
            let nb = x.db.len();
            let ynb = y.db.len();
            for (r, &a) in y.da.iter().enumerate() {
                for (c, &b) in y.db.iter().enumerate() {
                    if y.pat[r * ynb + c] {
                        let (xr, xc) = (x.pos_da[a], x.pos_db[b]);
                        assert!(x.pat[xr * nb + xc], "Eq-8 element dropped by the screen");
                        assert_eq!(x.j_blk[(xr, xc)].to_bits(), y.j_blk[(r, c)].to_bits());
                    }
                }
            }
            grew |= count(x) > count(y);
        }
        assert!(
            grew,
            "test data must exercise the screen (no element added)"
        );
        let rg = Ragged::from_pairs(some, f_vv.clone());
        check_swap_closed(&rg).unwrap();
        // vacuous κ: every element with a nonzero dressed integral is kept
        // (shifted g so that no element is an exact structural zero)
        let g_nz = g.mapv(|x| x + 1e-9);
        let vac = pair_blocks_screened(
            i,
            j,
            &g_nz,
            &cand,
            nv,
            &f_vv,
            &fo,
            &fv,
            eps,
            Some(1e-300),
            &NearLevels::default(),
            None,
        );
        assert!(vac
            .iter()
            .all(|pb| pb.pat.iter().all(|&k| k) && pb.da == cand));
        let at0 = pair_blocks_screened(
            i,
            j,
            &g,
            &cand,
            nv,
            &f_vv,
            &fo,
            &fv,
            0.0,
            Some(1.0),
            &NearLevels::default(),
            None,
        );
        let plain0 = pair_block_from_g_cand(i, j, &g, &cand, nv, &fo, &fv, 0.0).unwrap();
        assert_eq!(at0[0].pat, plain0.pat);
        // a huge κ silences the dressed term: the union must then be exactly
        // the plain pattern (mutation seen to fail 2026-11-16: a gate of
        // |g~|/κ alone, without the |g| arm, drops the plain elements)
        let big = pair_blocks_screened(
            i,
            j,
            &g,
            &cand,
            nv,
            &f_vv,
            &fo,
            &fv,
            eps,
            Some(1e12),
            &NearLevels::default(),
            None,
        );
        assert_eq!(big.len(), 1, "the union must keep the plain block");
        for (x, y) in big.iter().zip([&plain_ij]) {
            assert_eq!((&x.da, &x.db, &x.pat), (&y.da, &y.db, &y.pat));
        }
    }
}
