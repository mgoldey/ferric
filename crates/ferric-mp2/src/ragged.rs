//! Shared ragged pair-block machinery for the amplitude-threshold family
//! (LMP2 linear solve; dRPA ring products; LinLCCD ladders). Extracted from
//! `lmp2_amplitude` when the dRPA/LinLCCD ports moved onto the direct
//! assembly path — the block layout, Eq-8 pattern conventions, and the
//! solver are documented there and in `book/src/13-local-mp2/01-amplitude-lmp2.md`.

use crate::cutoff::{level_shift, Cutoff, LevelShift, WEIGHT_FLOOR};
use crate::mirror_matvec::{matvec_of_any, MirrorPairs};
use crate::near_levels::NearLevels;
use crate::ragged_transport::position_map;
use ferric_core::FerricError;
use ferric_solve::{pcg_with, CgTrace, CgVectors, LinearOutcome, Residual, Solution};
use ferric_tensors::store::stream::STREAM_BUFFER_BYTES;
use ferric_tensors::store::{row_panels, stream_panels, RaggedStore, StoreWant, Tier};
use ndarray::{Array2, ArrayBase, ArrayView2, ArrayViewMut2, Data, Ix2};
use rayon::prelude::*;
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
    /// The level shift of the elements in the switch of a smooth cutoff
    /// ([`crate::cutoff`]); empty for a sharp mask.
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
        let nb = self.col.len();
        let mut shift = &self.shift[..];
        for (k, ((mut o, r), &ea)) in out
            .rows_mut()
            .into_iter()
            .zip(r.rows())
            .zip(&self.row)
            .enumerate()
        {
            let of_row = shift.partition_point(|&(at, _)| (at as usize) < (k + 1) * nb);
            let (here, later) = shift.split_at(of_row);
            shift = later;
            if here.is_empty() {
                ndarray::Zip::from(o)
                    .and(r)
                    .and(&col)
                    .for_each(|o, &r, &eb| f(o, r, ea + eb - ei - ej));
                continue;
            }
            let mut here = here.iter().peekable();
            for (c, &eb) in self.col.iter().enumerate() {
                let c_shift = here.next_if(|s| s.0 as usize == k * nb + c);
                let d = ea + eb - ei - ej + c_shift.map_or(0.0, |s| s.1);
                f(&mut o[c], r[c], d);
            }
        }
    }

    /// The level shift of row `r` and column `c`, 0 where there is none.
    pub(crate) fn shift_at(&self, r: usize, c: usize) -> f64 {
        let at = r * self.col.len() + c;
        self.shift
            .binary_search_by_key(&at, |s| s.0 as usize)
            .map_or(0.0, |k| self.shift[k].1)
    }

    /// Whether the level shift is, bit for bit, that of `other` with rows and
    /// columns exchanged.
    pub(crate) fn shift_is_transpose_of(&self, other: &Self) -> bool {
        let nb = self.col.len();
        let swapped = |&(at, c): &(u32, f64)| {
            let at = at as usize;
            other.shift_at(at % nb, at / nb).to_bits() == c.to_bits()
        };
        self.shift.len() == other.shift.len() && self.shift.iter().all(swapped)
    }

    /// `out += C t`, the level shift on `t`.
    pub(crate) fn add_shift(&self, t: &Array2<f64>, out: &mut Array2<f64>) {
        let nb = self.col.len();
        for &(at, c) in self.shift.iter() {
            let at = (at as usize / nb, at as usize % nb);
            out[at] += c * t[at];
        }
    }

    /// `x` times the weights of the smooth cutoff, `w = (1 + C/D)^(-1/2)`.
    pub(crate) fn damp(&self, x: &mut Array2<f64>) {
        let nb = self.col.len();
        for &(at, c) in self.shift.iter() {
            let (r, k) = (at as usize / nb, at as usize % nb);
            x[(r, k)] /= (1.0 + c / self.at(r, k)).sqrt();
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
    /// Virtual-virtual Fock block for domain A (da × da).
    pub fvv_aa: Arc<Array2<f64>>,
    /// Virtual-virtual Fock block for domain B (db × db): the allocation of
    /// `fvv_aa` when the domains are equal, as the Eq-8 mask makes them.
    pub fvv_bb: Arc<Array2<f64>>,
    /// The Fock blocks are those of the mirror pair (j, i), which holds them.
    pub fvv_of_mirror: bool,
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

/// Collection of ragged pair blocks with index maps over both orders of a pair.
#[derive(Debug, Clone)]
pub struct Ragged {
    /// All pair blocks, in construction order.
    pub pairs: Vec<PairBlock>,
    /// The pairs `(i, k)` of each occupied `i`, in the order of `pairs`.
    first: HashMap<usize, Vec<PairRef>>,
    /// The pairs `(k, j)` of each occupied `j`, in the order of `pairs`.
    second: HashMap<usize, Vec<PairRef>>,
    /// `Some` when the system is split over MPI ranks. `None` is the whole
    /// system on this process.
    pub share: Option<RaggedShare>,
}

/// One rank's share of a ragged system split over MPI ranks.
///
/// Every rank lists every block, so the index maps and the masks are whole,
/// but a block this rank does not own is hollow: its `fvv_aa`, `fvv_bb`,
/// `j_blk` and `denom` are empty. The PCG ([`solve_ragged_budgeted_steered`]
/// and its callers) then keeps its vectors over the owned blocks only,
/// exchanges the search direction each iteration, and sums its dot products
/// over the ranks. Both matvecs compute the owned output blocks only and read
/// any block of the (whole) search direction; a [`SolvePlan`] built on a
/// shared system holds the gathers of the owned output blocks only.
#[derive(Debug, Clone)]
pub struct RaggedShare {
    /// The MPI context the ranks reduce over.
    pub ctx: ferric_core::parallel::ParallelContext,
    /// Per block of `pairs`: this rank holds its integrals and solves for it.
    pub owned: Vec<bool>,
}

impl PairBlock {
    /// f64 values this block holds: its integrals, the energies of its
    /// denominators, and its Fock blocks, once each and not those of the
    /// mirror pair.
    pub fn held_elems(&self) -> usize {
        let fock = match (self.fvv_of_mirror, Arc::ptr_eq(&self.fvv_aa, &self.fvv_bb)) {
            (true, _) => 0,
            (false, true) => self.fvv_aa.len(),
            (false, false) => self.fvv_aa.len() + self.fvv_bb.len(),
        };
        self.j_blk.len() + fock + self.denom.row.len() + self.denom.col.len()
    }

    /// Bytes of the level shift, which the block shares with its mirror.
    fn shift_bytes(&self) -> usize {
        match self.i <= self.j {
            true => std::mem::size_of_val(&self.denom.shift[..]),
            false => 0,
        }
    }

    /// Heap bytes this block holds (Vec capacities, array lengths); the
    /// struct itself is counted by its owner's `Vec<PairBlock>`. The level
    /// shift is not in it ([`Ragged::shift_bytes`]).
    pub fn heap_bytes(&self) -> usize {
        let us = std::mem::size_of::<usize>();
        let f = std::mem::size_of::<f64>();
        us * (self.da.capacity()
            + self.db.capacity()
            + self.pos_da.capacity()
            + self.pos_db.capacity())
            + self.pat.capacity()
            + f * self.held_elems()
    }
}

impl Ragged {
    /// The ragged system of `pairs`, in that order. A pair listed in one order
    /// only stands for both: the block of `(j, i)` is that of `(i, j)`
    /// transposed.
    pub fn from_pairs(pairs: Vec<PairBlock>) -> Self {
        let mut first: HashMap<usize, Vec<PairRef>> = HashMap::new();
        let mut second: HashMap<usize, Vec<PairRef>> = HashMap::new();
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
                second.entry(r.j).or_default().push(r);
            }
        }
        Ragged {
            pairs,
            first,
            second,
            share: None,
        }
    }

    /// The pairs `(i, k)`, in the order of `pairs`.
    pub fn with_first(&self, i: usize) -> &[PairRef] {
        self.first.get(&i).map_or(&[], Vec::as_slice)
    }

    /// The pairs `(k, j)`, in the order of `pairs`.
    fn with_second(&self, j: usize) -> &[PairRef] {
        self.second.get(&j).map_or(&[], Vec::as_slice)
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

    /// Every ordered pair: the stored blocks in order, each followed by its
    /// mirror where that has no block of its own.
    pub fn ordered(&self) -> Vec<PairRef> {
        let mut out = Vec::with_capacity(2 * self.pairs.len());
        for (p, pb) in self.pairs.iter().enumerate() {
            let own = PairRef {
                i: pb.i,
                j: pb.j,
                p,
                transposed: false,
            };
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

    /// Whether `here` holds on every rank of the share (itself without one).
    /// Every rank must call it, in the same order, with or without blocks.
    pub(crate) fn on_all_ranks(&self, here: bool, stage: &str) -> bool {
        match &self.share {
            None => here,
            Some(s) => s.ctx.all_true(here, stage),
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
            .map(|(p, (a, b))| (a * b).sum() * self.weight(p))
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
    /// one byte per bucket). The level shifts are counted apart
    /// ([`Self::shift_bytes`]).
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
            + map_bytes(&self.second)
    }
}

impl Ragged {
    /// Bytes of the level shifts of a smooth cutoff: 16 per element in the
    /// switch, once per pair and its mirror. The solve counts them where it
    /// picks a tier. No refusal of the pair solve reads them, and that of dRPA
    /// never asks for more than a sharp mask needs
    /// ([`crate::drpa_amplitude::riccati_least_bytes`]), so a run that fits
    /// with a sharp mask is not refused with a smooth one.
    pub fn shift_bytes(&self) -> usize {
        self.pairs.iter().map(PairBlock::shift_bytes).sum()
    }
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

/// Bytes resident for the whole ragged PCG solve BESIDES the gather plan:
/// the ragged system `rg` itself, the [`PCG_RESIDENT_VECTORS`] iteration
/// vectors, and the CG coefficient trace (two f64 per iteration, at most
/// `max_iter`). Per-task matvec temporaries (one block per rayon worker)
/// are not counted.
///
/// Under a [`RaggedShare`] the vectors cover the owned blocks, and two of
/// them (the search direction during the solve, the amplitudes at its end)
/// also the blocks of the other ranks.
pub fn solve_resident_bytes(rg: &Ragged, max_iter: usize) -> usize {
    rg.heap_bytes()
        + rg.shift_bytes()
        + pcg_vector_bytes(rg)
        + 2 * std::mem::size_of::<f64>() * max_iter
}

/// Bytes of the PCG iteration vectors: [`PCG_RESIDENT_VECTORS`] whole ones,
/// or under a [`RaggedShare`] that many over the owned blocks plus two over
/// the other ranks' blocks.
fn pcg_vector_bytes(rg: &Ragged) -> usize {
    let whole = amplitude_vector_bytes(rg);
    let Some(s) = &rg.share else {
        return PCG_RESIDENT_VECTORS * whole;
    };
    let own: usize = rg
        .pairs
        .iter()
        .zip(&s.owned)
        .filter(|(_, &o)| o)
        .map(|(pb, _)| pb.da.len() * pb.db.len() * std::mem::size_of::<f64>())
        .sum();
    PCG_RESIDENT_VECTORS * own + 2 * whole.saturating_sub(own)
}

/// [`solve_resident_bytes`] of the smallest tier the storage policy allows
/// ([`pcg_least_vectors`]), without the level shifts ([`Ragged::shift_bytes`]).
pub fn solve_least_bytes(rg: &Ragged, max_iter: usize) -> usize {
    let tier = match pcg_least_vectors(rg.share.is_some()) {
        PCG_RESIDENT_VECTORS => Tier::Memory,
        _ => Tier::Disk,
    };
    solve_bytes_at(rg, max_iter, tier) - rg.shift_bytes()
}

/// [`solve_resident_bytes`] with the vectors `t`, `r`, `ap` at `tier`.
pub fn solve_bytes_at(rg: &Ragged, max_iter: usize, tier: Tier) -> usize {
    match tier {
        Tier::Memory => solve_resident_bytes(rg, max_iter),
        _ => {
            rg.heap_bytes()
                + rg.shift_bytes()
                + PCG_OFF_MEMORY_VECTORS * amplitude_vector_bytes(rg)
                + 2 * std::mem::size_of::<f64>() * max_iter
        }
    }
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
    let held = rg.heap_bytes() + rg.shift_bytes() + amplitude_vector_bytes(rg);
    budget_bytes.saturating_sub(held) / (2 * std::mem::size_of::<f64>())
}

/// The blocks of an off-memory PCG vector in panels: consecutive blocks up to
/// a quarter of the vector, at least one. A function of the pattern alone.
pub(crate) fn pcg_panels(rg: &Ragged) -> Vec<(usize, usize)> {
    pcg_panels_within(rg, usize::MAX)
}

/// [`pcg_panels`] of at most `elems` elements, or one block.
fn pcg_panels_within(rg: &Ragged, elems: usize) -> Vec<(usize, usize)> {
    let lens = block_lens(&rg.pairs);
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
        if at.tier == Tier::Memory {
            return Self {
                panels: vec![(0, rg.pairs.len())],
                ahead: false,
            };
        }
        let lens = block_lens(&rg.pairs);
        let half = lens.iter().sum::<usize>().div_ceil(4).min(at.panel_elems) / 2;
        let largest = lens.iter().copied().max().unwrap_or(0);
        let ahead = largest <= half;
        let width = half.min(largest.max(STREAM_BUFFER_BYTES / 8));
        Self {
            panels: match ahead {
                true => row_panels(lens, width),
                false => pcg_panels_within(rg, at.panel_elems),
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
    let blocks = rg.heap_bytes() + rg.shift_bytes();
    plan.reserve("pair blocks", blocks / 8, Lifetime::Resident);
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

/// The blocks of `pairs` in `flat`, which holds them packed and row-major.
pub(crate) fn block_views<'a>(
    mut flat: &'a [f64],
    pairs: &[PairBlock],
) -> Vec<ArrayView2<'a, f64>> {
    let mut out = Vec::with_capacity(pairs.len());
    for pb in pairs {
        let dim = (pb.da.len(), pb.db.len());
        let (block, rest) = flat.split_at(dim.0 * dim.1);
        out.push(ArrayView2::from_shape(dim, block).expect("the block's length"));
        flat = rest;
    }
    out
}

/// [`block_views`], to write through.
fn block_views_mut<'a>(
    mut flat: &'a mut [f64],
    pairs: &[PairBlock],
) -> Vec<ArrayViewMut2<'a, f64>> {
    let mut out = Vec::with_capacity(pairs.len());
    for pb in pairs {
        let dim = (pb.da.len(), pb.db.len());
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

/// Every block of `st`, whose rows are the blocks of `rg`, read a panel at a
/// time.
pub(crate) fn read_all_blocks(
    st: &RaggedStore<'static>,
    rg: &Ragged,
    passes: &Passes,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let mut out = Vec::with_capacity(rg.pairs.len());
    let lanes = vec![st.read_lane(&passes.panels)?];
    stream_panels(lanes, passes.ahead, |k, flat, _| {
        let (p0, p1) = passes.panels[k];
        let views = block_views(flat[0], &rg.pairs[p0..p1]);
        out.par_extend(views.par_iter().map(|b| b.to_owned()));
        Ok(())
    })?;
    Ok(out)
}

/// Copy `blocks` into `flat`, packed.
fn pack_blocks(blocks: &[Array2<f64>], flat: &mut [f64], pairs: &[PairBlock]) {
    block_views_mut(flat, pairs)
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
                    let (p0, p1) = passes.panels[k];
                    f((p0, p1), &block_views(flat[0], &rg.pairs[p0..p1]));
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
                    let pairs = &rg.pairs[p0..p1];
                    let beside = beside.first().map(|o| block_views(o, pairs));
                    f(
                        (p0, p1),
                        &mut block_views_mut(flat[0], pairs),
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
            Self::Stored(rg, st) => read_all_blocks(&st, rg, passes),
        }
    }
}

fn apart() -> FerricError {
    FerricError::General("ragged PCG: its vectors are on different tiers".into())
}

/// THE admission gate for the gather plan: the plan is built only when it
/// fits what the budget has left after the solve's resident footprint
/// (`plan_bytes <= budget_bytes - resident_bytes`), AND an installed global
/// pool can hold plan + resident together. Both gates charge the same total,
/// so they cannot disagree about what the solve holds. `None` means "take
/// the plan-free indexed matvec". Inert reservation when no pool is
/// installed.
fn admit_plan(
    plan_bytes: usize,
    resident_bytes: usize,
    budget_bytes: usize,
) -> Option<ferric_core::memory::pool::Reservation> {
    if plan_bytes > budget_bytes.saturating_sub(resident_bytes) {
        return None;
    }
    ferric_core::memory::pool::try_reserve_global(
        "ragged PCG gather plan + resident solve",
        plan_bytes.saturating_add(resident_bytes),
    )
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
    f_vv: &Array2<f64>,
    fo: &[f64],
    fv: &[f64],
    eps: f64,
) -> Option<PairBlock> {
    pair_block_from_g_cand_gated(i, j, g, g, cand, nv_full, f_vv, fo, fv, eps)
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
    f_vv: &Array2<f64>,
    fo: &[f64],
    fv: &[f64],
    eps: f64,
) -> Option<PairBlock> {
    let _ = nv_full;
    masked_pair_block((i, j), (g, gate), cand, (f_vv, fo, fv), eps, None)
}

/// The block of [`pair_block_from_g_cand_gated`]; its Fock blocks are those
/// of `mirror` (the block of the pair (j, i)) when the domains are the same.
fn masked_pair_block(
    (i, j): (usize, usize),
    (g, gate): (&Array2<f64>, &Array2<f64>),
    cand: &[usize],
    (f_vv, fo, fv): (&Array2<f64>, &[f64], &[f64]),
    eps: f64,
    mirror: Option<&PairBlock>,
) -> Option<PairBlock> {
    assert_eq!(
        g.dim(),
        gate.dim(),
        "pair_block_from_g_cand_gated: gate shape differs from g"
    );
    let nv = cand.len();
    let mut any_a = vec![false; nv];
    let mut any_b = vec![false; nv];
    let mut any = false;
    for a in 0..nv {
        for b in 0..nv {
            let jd = gate[(a, b)].abs();
            let kd = gate[(b, a)].abs();
            if eps == 0.0 || jd > eps || kd > eps {
                any_a[a] = true;
                any_b[b] = true;
                any = true;
            }
        }
    }
    if !any {
        return None;
    }
    // local (candidate-space) retained axes -> GLOBAL virtual indices
    let da_loc: Vec<usize> = (0..nv).filter(|&a| any_a[a]).collect();
    let db_loc: Vec<usize> = (0..nv).filter(|&b| any_b[b]).collect();
    let da: Vec<usize> = da_loc.iter().map(|&a| cand[a]).collect();
    let db: Vec<usize> = db_loc.iter().map(|&b| cand[b]).collect();
    let (na, nb) = (da.len(), db.len());
    let mut pat = vec![false; na * nb];
    let mut j_blk = Array2::<f64>::zeros((na, nb));
    for (r, &al) in da_loc.iter().enumerate() {
        for (c, &bl) in db_loc.iter().enumerate() {
            // (ia|ib) is symmetric, the product that made it to rounding only
            let jd = match i == j {
                true => 0.5 * (g[(al, bl)] + g[(bl, al)]),
                false => g[(al, bl)],
            };
            let (gj, gk) = (gate[(al, bl)], gate[(bl, al)]);
            if eps == 0.0 || gj.abs() > eps || gk.abs() > eps {
                pat[r * nb + c] = true;
                j_blk[(r, c)] = jd;
            }
        }
    }
    let denom = Denominators {
        row: da.iter().map(|&a| fv[a]).collect(),
        col: db.iter().map(|&b| fv[b]).collect(),
        occ: [fo[i], fo[j]],
        shift: LevelShift::default(),
    };
    let fock_block = |dom: &[usize]| {
        Arc::new(Array2::from_shape_fn((dom.len(), dom.len()), |(r, c)| {
            f_vv[(dom[r], dom[c])]
        }))
    };
    let mirror = mirror.filter(|m| m.da == db && m.db == da);
    let (fvv_aa, fvv_bb) = match mirror {
        Some(m) => (Arc::clone(&m.fvv_bb), Arc::clone(&m.fvv_aa)),
        None => {
            let aa = fock_block(&da);
            let bb = if da == db {
                Arc::clone(&aa)
            } else {
                fock_block(&db)
            };
            (aa, bb)
        }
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
        fvv_aa,
        fvv_bb,
        fvv_of_mirror: mirror.is_some(),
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
/// and the virtual Fock block on it (two `|C|³` GEMMs); the occupied
/// off-diagonal coupling, which would need other pairs' integrals, is left
/// out (measured to be the minor driver, theory.md §12.6).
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
    let fv_min = fv.iter().cloned().fold(f64::INFINITY, f64::min);
    let fo_max = fo.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let d: Vec<f64> = fv
        .iter()
        .map(|&f| gate_denominator_floor(f, fv_min, fo_max))
        .collect();
    if d.iter().any(|&x| !(x > 0.0 && x.is_finite())) {
        return None;
    }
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
/// threshold.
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
) -> Vec<PairBlock> {
    let _ = nv_full;
    let cut = eps.into();
    let dressed = fock_screen
        .filter(|_| cut.eps > 0.0)
        .map(|kappa| fock_dressed(g, cand, f_vv, (fo[i], fo[j]), fv, kappa));
    let fock = (f_vv, fo, fv);
    pair_blocks_gated((i, j), g, g, dressed.as_ref(), cand, fock, (cut, near))
}

/// The weights of a smooth cutoff for one pair's candidate square, from the
/// integrals `gate` and, with the Fock screen, the `dressed` ones, each averaged
/// over the hard virtuals close in energy.
pub(crate) fn smooth_weights(
    gate: &Array2<f64>,
    dressed: Option<&Array2<f64>>,
    cand: &[usize],
    (cut, near): (Cutoff, &NearLevels),
) -> Array2<f64> {
    let gate = near.average(gate, cand);
    match dressed {
        None => cut.weights(&[&gate]),
        Some(d) => cut.weights(&[&gate, &near.average(d, cand)]),
    }
}

/// The blocks of pair `(i, j)` and of its mirror under `cut`: the integrals
/// `g` on `cand × cand`, kept by the values `gate` or, with the Fock screen, by
/// the dressed ones ([`fock_dressed_gate`], its `g̃/κ`). A sharp cutoff keeps an
/// element with `|gate|` or `|dressed|` above ε in either order of the
/// virtuals. A smooth one keeps those with a weight ([`Cutoff::weight`]) and
/// gives them the level shift of [`crate::cutoff`]; it reads the gates averaged
/// over the hard virtuals close in energy (`near`).
pub fn pair_blocks_gated(
    (i, j): (usize, usize),
    g: &Array2<f64>,
    gate: &Array2<f64>,
    dressed: Option<&Array2<f64>>,
    cand: &[usize],
    fock: (&Array2<f64>, &[f64], &[f64]),
    (cut, near): (Cutoff, &NearLevels),
) -> Vec<PairBlock> {
    let nv = fock.2.len();
    let sharp = |gate: Option<&Array2<f64>>, eps: f64| {
        pair_blocks_with_gate(i, j, g, gate, cand, nv, fock.0, fock.1, fock.2, eps)
    };
    if !cut.is_smooth() {
        let both = dressed.map(|d| larger(gate, d));
        return sharp(Some(both.as_ref().unwrap_or(gate)), cut.eps);
    }
    let w = smooth_weights(gate, dressed, cand, (cut, near));
    let mut blocks = sharp(Some(&w), WEIGHT_FLOOR);
    let Some(pb) = blocks.first() else {
        return blocks;
    };
    // `w` is symmetric, so the mirror has the same domain and the same shift
    let kept: Vec<usize> = (0..cand.len())
        .filter(|&k| pb.pos_da[cand[k]] != usize::MAX)
        .collect();
    let w = w
        .select(ndarray::Axis(0), &kept)
        .select(ndarray::Axis(1), &kept);
    let shift = level_shift(&w, &pb.denom);
    for pb in &mut blocks {
        pb.denom.shift = Arc::clone(&shift);
    }
    blocks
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
    f_vv: &Array2<f64>,
    fo: &[f64],
    fv: &[f64],
    eps: f64,
) -> Vec<PairBlock> {
    let mut out = Vec::with_capacity(if i == j { 1 } else { 2 });
    let gate_ij = gate.unwrap_or(g);
    if let Some(pb) =
        pair_block_from_g_cand_gated(i, j, g, gate_ij, cand, nv_full, f_vv, fo, fv, eps)
    {
        out.push(pb);
    }
    if i != j {
        let gt = g.t().to_owned();
        let gate_t = gate.map(|x| x.t().to_owned());
        let gate_ji = gate_t.as_ref().unwrap_or(&gt);
        let fock = (f_vv, fo, fv);
        let pb = masked_pair_block((j, i), (&gt, gate_ji), cand, fock, eps, out.first());
        out.extend(pb);
    }
    out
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

/// Ragged PCG on the fixed pattern: solve P A P t = −P J.
pub fn solve_ragged(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
) -> (Vec<Array2<f64>>, usize, f64, bool, u64) {
    let s = solve_ragged_traced(rg, f_oo, rtol, max_iter);
    (s.t, s.iterations, s.relres, s.converged, s.flops_per_matvec)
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
/// IO errors of the disk tier.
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

/// Which matvec a ragged PCG solve ran. The mirror symmetry of the system and
/// the right-hand side alone decide on [`MatvecPath::Halved`]; between the other
/// two, bitwise the same with every Fvv product dense, the budget decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatvecPath {
    /// The halved product of mirror-symmetric amplitudes
    /// ([`MirrorPairs::matvec_from`]), at any budget.
    Halved,
    /// Through a prebuilt [`SolvePlan`].
    Planned,
    /// Through [`matvec_indexed`], with no plan.
    Indexed,
}

impl MatvecPath {
    /// Lower-case label for printouts (`"halved"` / `"planned"` / `"indexed"`).
    pub fn as_str(self) -> &'static str {
        match self {
            MatvecPath::Halved => "halved",
            MatvecPath::Planned => "planned",
            MatvecPath::Indexed => "indexed",
        }
    }
}

/// The plan decision of one solve: the path taken, the plan's size (that of the
/// general product is reported even when the plan was not built) and the
/// footprint resident beside it for the whole solve ([`solve_resident_bytes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanDecision {
    /// The matvec the solve ran.
    pub path: MatvecPath,
    /// Size of the solve plan in bytes, whether or not it was built.
    pub plan_bytes: usize,
    /// Bytes resident beside the plan for the whole solve (`rg` plus the PCG
    /// vectors).
    pub resident_bytes: usize,
}

/// [`solve_ragged`] that also returns the CG coefficient trace, budgeted
/// against the resolved default memory budget
/// ([`ferric_core::memory::resolve_budget_bytes`]); see
/// [`solve_ragged_budgeted`].
pub fn solve_ragged_traced(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
) -> RaggedSolve {
    let budget = ferric_core::memory::resolve_budget_bytes(None);
    solve_ragged_budgeted(rg, f_oo, rtol, max_iter, budget).0
}

/// The ragged PCG solve with the [`SolvePlan`] charged to a memory budget,
/// every Fvv product dense: [`solve_ragged_budgeted_with`] at ρ* = 0,
/// returning the solve and the plan decision only.
pub fn solve_ragged_budgeted(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
    budget_bytes: usize,
) -> (RaggedSolve, PlanDecision) {
    let b = solve_ragged_budgeted_with(rg, f_oo, rtol, max_iter, budget_bytes, 0.0);
    (b.solve, b.decision)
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
    plan: Option<MatvecPlan>,
    _charge: Option<ferric_core::memory::pool::Reservation>,
}

impl BudgetedSolve {
    /// The plan the solve ran through; `None` on the indexed fallback.
    pub fn plan(&self) -> Option<&MatvecPlan> {
        self.plan.as_ref()
    }
}

/// The ragged PCG solve with the [`SolvePlan`] charged to a memory budget.
/// The plan's size, sparse Fvv lists included, is computed BEFORE it is
/// built ([`SolvePlan::bytes_for_with_threshold`], ρ* = `fvv_rho_star`),
/// and it is admitted against what `budget_bytes` has left after the
/// solve's resident footprint ([`solve_resident_bytes`]: `rg` plus the PCG
/// vectors), not against the whole budget. When it does not fit there, or
/// an installed global memory pool cannot hold plan + resident, the solve
/// runs on the plan-free [`matvec_indexed`] instead (logged on stderr; every
/// Fvv product is then dense). With ρ* = 0 both paths give
/// bitwise-identical iterates, so the fallback costs time, never accuracy.
///
/// A system and right-hand side with the mirror symmetry `T_ji = T_ijᵀ` take the
/// halved product instead, which has no gather edges and no such choice: its few
/// bytes per pair are charged with the footprint, whatever the budget.
pub fn solve_ragged_budgeted_with(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
    budget_bytes: usize,
    fvv_rho_star: f64,
) -> BudgetedSolve {
    solve_ragged_budgeted_steered(rg, f_oo, rtol, max_iter, budget_bytes, fvv_rho_star, |_| {
        None
    })
}

/// [`solve_ragged_budgeted_with`] with a CONTINUATION rule. Each time the PCG
/// reaches its current tolerance, `steer(relres)` may return a tighter one;
/// the SAME Krylov sequence then carries on (no restart, no extra matvec), so
/// the iterates are bitwise those of a straight solve at the final tolerance.
/// `cg_max_iter` bounds the iterations over all the stages together.
#[allow(clippy::too_many_arguments)]
pub fn solve_ragged_budgeted_steered<S>(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rtol: f64,
    max_iter: usize,
    budget_bytes: usize,
    fvv_rho_star: f64,
    steer: S,
) -> BudgetedSolve
where
    S: FnMut(f64) -> Option<f64>,
{
    budgeted_steered_rhs(
        rg,
        f_oo,
        neg_j_rhs(rg),
        rtol,
        max_iter,
        (budget_bytes, Tier::Memory.into()),
        fvv_rho_star,
        steer,
    )
    .expect("a solve in memory does no IO")
}

/// [`solve_ragged_budgeted_steered`] with the PCG vectors where
/// [`pcg_place`] puts them under `budget_bytes` and the storage policy: the
/// same bits, and [`PCG_OFF_MEMORY_VECTORS`] instead of
/// [`PCG_RESIDENT_VECTORS`] vectors in memory when they are on disk.
///
/// # Errors
///
/// IO errors of the disk tier.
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
    budgeted_steered_rhs(
        rg,
        f_oo,
        neg_j_rhs(rg),
        rtol,
        max_iter,
        (budget_bytes, place),
        fvv_rho_star,
        steer,
    )
}

/// Ragged PCG on the Fock operator with a caller-supplied right-hand side:
/// solves `P A P t = P rhs` (the amplitude equations are `rhs = −J`, which is
/// what [`solve_ragged`] passes). `rhs` holds one `(|Da|, |Db|)` block per
/// pair in `rg.pairs` order. Budgeted like [`solve_ragged_traced`] (resolved
/// default budget, every Fvv product dense), so `rhs = −J` reproduces
/// [`solve_ragged_traced`] bit for bit.
pub fn solve_ragged_rhs(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rhs: &[Array2<f64>],
    rtol: f64,
    max_iter: usize,
) -> RaggedSolve {
    let budget = ferric_core::memory::resolve_budget_bytes(None);
    let at = (budget, Tier::Memory.into());
    budgeted_steered_rhs(rg, f_oo, rhs.to_vec(), rtol, max_iter, at, 0.0, |_| None)
        .expect("a solve in memory does no IO")
        .solve
}

/// [`solve_ragged_rhs`] under an explicit budget, with the PCG vectors at
/// `tier` (`None`: where [`pcg_tier`] puts them, as
/// [`solve_ragged_stored_steered`] does). The bits do not depend on the tier.
///
/// The solve needs a symmetric positive definite Fock operator (symmetric
/// `f_oo` and Fvv blocks, a gap between them) and nothing of `rhs`: neither
/// swap nor pair symmetry, and elements off the pattern are projected out.
///
/// # Errors
///
/// IO errors of the disk tier.
pub fn solve_ragged_rhs_stored(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rhs: Vec<Array2<f64>>,
    rtol: f64,
    max_iter: usize,
    budget_bytes: usize,
    tier: Option<Tier>,
) -> Result<BudgetedSolve, FerricError> {
    let at = (
        budget_bytes,
        PcgPlace {
            tier: tier.unwrap_or_else(|| pcg_tier(rg, budget_bytes)),
            panel_elems: pcg_panel_elems(rg, budget_bytes),
        },
    );
    budgeted_steered_rhs(rg, f_oo, rhs, rtol, max_iter, at, 0.0, |_| None)
}

/// The matvec of a solve through `plan`, or without one.
fn solve_product<'a>(
    (rg, f_oo): (&'a Ragged, &'a Array2<f64>),
    plan: Option<&'a MatvecPlan>,
) -> impl Fn(&[Array2<f64>], usize, &mut [Array2<f64>], &mut u64) + 'a {
    move |p, first, ap, flops| match plan {
        Some(MatvecPlan::Halved(plan)) => {
            let HalvedPlan { half, sparse } = plan;
            half.matvec_from(rg, (f_oo, sparse), p, first, ap, flops)
        }
        Some(MatvecPlan::General(plan)) => matvec_planned_from(rg, plan, p, first, ap, flops),
        None => matvec_indexed_from(rg, f_oo, p, first, ap, flops),
    }
}

/// The plan of a solve, what was decided, and the charge of the resident
/// footprint with the plan (`None` where the pool does not hold it: no solve is
/// refused).
fn plan_of_solve(
    (rg, f_oo): (&Ragged, &Array2<f64>),
    half: Option<MirrorPairs>,
    fvv_rho_star: f64,
    resident_bytes: usize,
    budget_bytes: usize,
) -> (
    Option<MatvecPlan>,
    PlanDecision,
    Option<ferric_core::memory::pool::Reservation>,
) {
    let decided = |path, plan_bytes| PlanDecision {
        path,
        plan_bytes,
        resident_bytes,
    };
    if let Some(half) = half {
        let bytes = HalvedPlan::bytes_for(rg.pairs.len());
        let charge = ferric_core::memory::pool::try_reserve_global(
            "ragged PCG halved solve",
            bytes.saturating_add(resident_bytes),
        );
        let plan = MatvecPlan::Halved(HalvedPlan::new(rg, half, fvv_rho_star));
        return (Some(plan), decided(MatvecPath::Halved, bytes), charge);
    }
    // Under a share both sizes cover this rank's owned blocks.
    let bytes = SolvePlan::bytes_for_with_threshold(rg, f_oo, fvv_rho_star);
    if let Some(charge) = admit_plan(bytes, resident_bytes, budget_bytes) {
        let plan = MatvecPlan::General(SolvePlan::with_fvv_threshold(rg, f_oo, fvv_rho_star));
        return (
            Some(plan),
            decided(MatvecPath::Planned, bytes),
            Some(charge),
        );
    }
    eprintln!(
        "  ragged PCG: gather plan ({:.3} GB) + resident solve ({:.3} GB) over the \
         memory budget ({:.3} GB) or the pool; using the plan-free indexed matvec \
         (same result, slower)",
        bytes as f64 / 1e9,
        resident_bytes as f64 / 1e9,
        budget_bytes as f64 / 1e9
    );
    (None, decided(MatvecPath::Indexed, bytes), None)
}

/// [`solve_ragged_budgeted_steered`] with an explicit right-hand side,
/// and the place of the PCG vectors.
#[allow(clippy::too_many_arguments)]
fn budgeted_steered_rhs<S>(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    rhs: Vec<Array2<f64>>,
    rtol: f64,
    max_iter: usize,
    (budget_bytes, place): (usize, PcgPlace),
    fvv_rho_star: f64,
    steer: S,
) -> Result<BudgetedSolve, FerricError>
where
    S: FnMut(f64) -> Option<f64>,
{
    // The iterates of a symmetric system keep the symmetry of what it is given.
    let half = MirrorPairs::of(rg, f_oo, &[&rhs]);
    let resident_bytes = solve_bytes_at(rg, max_iter, place.tier);
    let (plan, decision, charge) =
        plan_of_solve((rg, f_oo), half, fvv_rho_star, resident_bytes, budget_bytes);
    crate::lmp2_direct::mem_trace(
        "solve-plan",
        &[("plan", decision.plan_bytes), ("resident", resident_bytes)],
    );
    let solve = pcg_steered(
        rg,
        rhs,
        rtol,
        max_iter,
        place,
        solve_product((rg, f_oo), plan.as_ref()),
        steer,
    )?;
    Ok(BudgetedSolve {
        solve,
        decision,
        plan,
        _charge: charge,
    })
}

/// The ragged PCG solve through a caller-built [`SolvePlan`] (UNBUDGETED:
/// the caller owns the plan's memory). Tests use it to pick the Fvv product
/// mode ([`SolvePlan::with_fvv_threshold`]) and to reuse the plan after the
/// solve.
pub fn solve_ragged_planned(
    rg: &Ragged,
    plan: &SolvePlan,
    rtol: f64,
    max_iter: usize,
) -> RaggedSolve {
    pcg_core(rg, rtol, max_iter, |p, first, ap, flops| {
        matvec_planned_from(rg, plan, p, first, ap, flops)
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
    .expect("a solve in memory does no IO")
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
        apply_pattern(b, &pb.pat, pb.db.len());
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
            dots.extend(owned_blocks(rg, pan, |k| {
                (&p[k] * &ab[k - pan.0]).sum() * rg.weight(k)
            }));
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
                ((rk * rk).sum() * rg.weight(k), over_denominator(rg, k, rk))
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

/// Index-passing form of the ragged matvec (the one actually used).
///
/// Rayon-parallel over output pairs (2026-08-17: the serial version was
/// the measured dominant solver cost — 62 of 108 s on alkane_12/eps=1e-4
/// while the rayon ring product took 29 s). Each block is computed wholly
/// inside one task with the SAME per-block arithmetic order as the serial
/// version (fvv GEMMs, by_j edges, by_i edges, pattern projection), so
/// the output is bit-identical and deterministic under any schedule.
pub fn matvec_indexed(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    t: &[Array2<f64>],
    flops: &mut u64,
) -> Vec<Array2<f64>> {
    let mut out: Vec<Array2<f64>> = rg.pairs.iter().map(|_| Array2::zeros((0, 0))).collect();
    matvec_indexed_into(rg, f_oo, t, &mut out, flops);
    out
}

/// [`matvec_indexed`] writing each block into its slot of `out` (prior
/// contents replaced) as soon as it is computed, so the matvec holds one
/// block per rayon worker beside `out` instead of a second full
/// amplitude-shaped vector. Same per-block arithmetic: bitwise
/// [`matvec_indexed`].
pub fn matvec_indexed_into(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    t: &[Array2<f64>],
    out: &mut [Array2<f64>],
    flops: &mut u64,
) {
    matvec_indexed_from(rg, f_oo, t, 0, out, flops);
}

/// The blocks `first..first + out.len()` of [`matvec_indexed_into`]'s output.
pub fn matvec_indexed_from(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    t: &[Array2<f64>],
    first: usize,
    out: &mut [Array2<f64>],
    flops: &mut u64,
) {
    let fl: u64 = out
        .par_iter_mut()
        .zip(rg.pairs[first..].par_iter())
        .enumerate()
        .map(|(k, (slot, pb))| {
            let p_idx = first + k;
            if !rg.owns(p_idx) {
                // another rank's output block
                *slot = Array2::zeros((0, 0));
                return 0;
            }
            let (na, nb) = (pb.da.len(), pb.db.len());
            let mut fl = (na * na * nb + na * nb * nb) as u64;
            let mut r = pb.fvv_aa.dot(&t[p_idx]);
            r += &t[p_idx].dot(&*pb.fvv_bb);
            for (q, f) in partners(rg, f_oo, pb) {
                gather_into(&mut r, &rg.pairs[q], pb, -f, &t[q], &mut fl);
            }
            pb.denom.add_shift(&t[p_idx], &mut r);
            apply_pattern(&mut r, &pb.pat, nb);
            *slot = r;
            fl
        })
        .sum();
    *flops += fl;
}

/// One Fock-coupling edge of an output pair's matvec: source pair `q` and
/// coefficient `-f_oo[..]`. The index intersection is resolved by
/// [`gather_into`] on each call (as contiguous column runs, a cost linear in
/// the domain sizes), so the plan holds no per-element indices.
#[derive(Debug, Clone)]
struct PlanEdge {
    q: usize,
    coeff: f64,
}

fn flat_u32(k: usize) -> u32 {
    u32::try_from(k).expect("pair block larger than 2^32 elements")
}

/// The hoisted plan of [`matvec_indexed`] for a FIXED pattern and `f_oo`:
/// every output block's Fock-coupled partners and their coefficients,
/// resolved once. Edges with a zero Fock coupling are dropped at build time,
/// exactly as the indexed matvec skips them; the edge order is by_j then
/// by_i, as there. Each edge's gather runs through the same [`gather_into`]
/// as the indexed matvec, so with every Fvv product dense the two are
/// bitwise the same.
///
/// (Until 2026-11 the plan also stored one `(u32, u32)` index pair per
/// gathered element: 9.0 GB at C16H34/cc-pVDZ, ε = 3·10⁻⁵, which pushed
/// such solves onto the indexed fallback. [`gather_into`] now resolves the
/// intersection per call as contiguous column runs, faster than streaming
/// those indices.)
///
/// It also fixes each block's Fvv product mode ([`SolvePlan::with_fvv_threshold`]).
///
/// Under a [`RaggedShare`] the plan covers this rank's owned OUTPUT blocks
/// only: a block it does not own gets no edges and no Fvv list. An owned
/// block's edges still point at any source block, owned or not (the search
/// direction is whole on every rank), and are the same edges the plan of the
/// unshared system gives that block.
#[derive(Debug, Clone)]
pub struct SolvePlan {
    edges: Vec<Vec<PlanEdge>>,
    /// Per block: `None` → the two dense Fvv GEMMs; `Some(nz)` → the sparse
    /// scatter over the block's retained `(row, col)` elements.
    fvv_sparse: Vec<Option<Vec<(u32, u32)>>>,
    /// Owned blocks of the system the plan was built on ([`n_owned`]).
    n_owned: usize,
}

/// The plan of the halved product: the place of each pair's mirror and the mode
/// of its Fvv product, with neither edges nor lists.
#[derive(Debug, Clone)]
pub struct HalvedPlan {
    half: MirrorPairs,
    /// Per block, whether its Fvv product is the sparse one.
    sparse: Box<[bool]>,
}

/// What a [`BudgetedSolve`] ran through.
#[derive(Debug, Clone)]
pub enum MatvecPlan {
    /// The general product ([`matvec_planned`]).
    General(SolvePlan),
    /// The halved one ([`MirrorPairs::matvec_from`]).
    Halved(HalvedPlan),
}

/// Blocks this rank owns (every block without a share).
fn n_owned(rg: &Ragged) -> usize {
    (0..rg.pairs.len()).filter(|&p| rg.owns(p)).count()
}

/// The Fock-coupled source pairs of output pair `p` in [`matvec_indexed`]'s
/// order (by_j then by_i), zero couplings dropped: `(q, f_oo coefficient)`.
/// None for a block this rank does not own (the plan's ownership filter).
fn plan_partners(rg: &Ragged, f_oo: &Array2<f64>, p: usize) -> Vec<(usize, f64)> {
    match rg.owns(p) {
        true => partners(rg, f_oo, &rg.pairs[p]).collect(),
        false => Vec::new(),
    }
}

/// The blocks `(k, j)` and `(i, k)` the Fock matrix couples to `pb`, with their
/// coefficients; none of them 0. Every ordered pair must have its own block.
fn partners<'a>(
    rg: &'a Ragged,
    f_oo: &'a Array2<f64>,
    pb: &'a PairBlock,
) -> impl Iterator<Item = (usize, f64)> + 'a {
    let of_j = rg.with_second(pb.j).iter();
    let of_j = of_j.map(move |r| (r, f_oo[(pb.i, r.i)]));
    let of_i = rg.with_first(pb.i).iter();
    let of_i = of_i.map(move |r| (r, f_oo[(r.j, pb.j)]));
    of_j.chain(of_i).filter(|(_, f)| *f != 0.0).map(|(r, f)| {
        assert!(!r.transposed, "the general product needs both orders");
        (r.p, f)
    })
}

/// `Some(kept)` when block `p` takes the sparse Fvv product at threshold
/// `rho_star` (retained density `kept / (|Da|·|Db|)` strictly below it);
/// `None` for a block this rank does not own.
fn fvv_sparse_kept(rg: &Ragged, p: usize, rho_star: f64) -> Option<usize> {
    let pat = &rg.pairs[p].pat;
    let kept = pat.iter().filter(|&&x| x).count();
    let rho = kept as f64 / pat.len().max(1) as f64;
    (rg.owns(p) && rho < rho_star).then_some(kept)
}

impl SolvePlan {
    /// Heap bytes a [`SolvePlan`] built on `(rg, f_oo)` with every Fvv
    /// product dense holds; [`SolvePlan::bytes_for_with_threshold`] at ρ* = 0.
    pub fn bytes_for(rg: &Ragged, f_oo: &Array2<f64>) -> usize {
        Self::bytes_for_with_threshold(rg, f_oo, 0.0)
    }

    /// Heap bytes [`SolvePlan::with_fvv_threshold`] on `(rg, f_oo, rho_star)`
    /// holds, computed WITHOUT building it: one `(q, coeff)` edge per
    /// nonzero-coupled edge, plus the per-pair edge-vector header, plus the
    /// per-pair Fvv-mode slot and one `(u32, u32)` per retained element of
    /// every sparse-Fvv block. The plan sizes every vector exactly, so this
    /// is its allocation, not a bound (pinned by `tests/solve_plan_budget.rs`
    /// against a counting allocator). Under a [`RaggedShare`] the edges and
    /// Fvv lists are those of the owned blocks only; the per-pair headers
    /// cover every block.
    pub fn bytes_for_with_threshold(rg: &Ragged, f_oo: &Array2<f64>, rho_star: f64) -> usize {
        let idx = std::mem::size_of::<(u32, u32)>();
        let edge = std::mem::size_of::<PlanEdge>();
        let outer = std::mem::size_of::<Vec<PlanEdge>>();
        let slot = std::mem::size_of::<Option<Vec<(u32, u32)>>>();
        (0..rg.pairs.len())
            .into_par_iter()
            .map(|p| {
                let sparse = fvv_sparse_kept(rg, p, rho_star).map_or(0, |kept| idx * kept);
                outer + slot + sparse + edge * plan_partners(rg, f_oo, p).len()
            })
            .sum()
    }

    /// The plan with every Fvv product dense (ρ* = 0): bitwise
    /// [`matvec_indexed`].
    pub fn new(rg: &Ragged, f_oo: &Array2<f64>) -> Self {
        Self::with_fvv_threshold(rg, f_oo, 0.0)
    }

    /// Blocks whose retained-pattern density `kept / (|Da|·|Db|)` is
    /// strictly below `rho_star` take the sparse Fvv product (cost ∝ kept
    /// elements × (|Da| + |Db|) instead of |Da|·|Db|·(|Da| + |Db|)); the
    /// rest stay dense. `rho_star = 0` → every block dense; `rho_star > 1`
    /// → every block sparse (the forced setting the tests use). The sparse
    /// product equals the dense one up to rounding ONLY for pattern-projected
    /// operands, which is what the PCG feeds it.
    pub fn with_fvv_threshold(rg: &Ragged, f_oo: &Array2<f64>, rho_star: f64) -> Self {
        let fvv_sparse = rg
            .pairs
            .par_iter()
            .enumerate()
            .map(|(p, pb)| {
                fvv_sparse_kept(rg, p, rho_star).map(|kept| {
                    let nb = pb.db.len();
                    let mut nz = Vec::with_capacity(kept);
                    for (k, _) in pb.pat.iter().enumerate().filter(|(_, &x)| x) {
                        nz.push((flat_u32(k / nb), flat_u32(k % nb)));
                    }
                    nz
                })
            })
            .collect();
        Self {
            edges: Self::build_edges(rg, f_oo),
            fvv_sparse,
            n_owned: n_owned(rg),
        }
    }

    /// Number of blocks on the sparse Fvv product.
    pub fn n_fvv_sparse(&self) -> usize {
        self.fvv_sparse.iter().flatten().count()
    }

    fn build_edges(rg: &Ragged, f_oo: &Array2<f64>) -> Vec<Vec<PlanEdge>> {
        (0..rg.pairs.len())
            .into_par_iter()
            .map(|p| {
                plan_partners(rg, f_oo, p)
                    .iter()
                    .map(|&(q, f)| PlanEdge { q, coeff: -f })
                    .collect()
            })
            .collect()
    }
}

impl HalvedPlan {
    /// The plan of the halved product on `rg`, whose mirrors are `half`; the
    /// blocks below `rho_star` take the sparse Fvv product, as in
    /// [`SolvePlan::with_fvv_threshold`].
    pub fn new(rg: &Ragged, half: MirrorPairs, rho_star: f64) -> Self {
        let sparse = |p| fvv_sparse_kept(rg, p, rho_star).is_some();
        let sparse = (0..rg.pairs.len()).into_par_iter().map(sparse).collect();
        Self { half, sparse }
    }

    /// Heap bytes the plan of a system of `n` pairs holds.
    pub fn bytes_for(n: usize) -> usize {
        n * (std::mem::size_of::<usize>() + std::mem::size_of::<bool>())
    }

    /// Whether each block takes the sparse Fvv product.
    pub fn fvv_sparse(&self) -> &[bool] {
        &self.sparse
    }
}

impl MatvecPlan {
    /// `P A t` for whole amplitudes `t` on the system this plan was built on: by
    /// [`matvec_planned`], or from a halved plan by the halved product if `t` is
    /// mirror symmetric to the last bit and by [`matvec_indexed`] if not.
    pub fn apply(
        &self,
        rg: &Ragged,
        f_oo: &Array2<f64>,
        t: &[Array2<f64>],
        flops: &mut u64,
    ) -> Vec<Array2<f64>> {
        match self {
            MatvecPlan::General(plan) => {
                let mut out = vec![Array2::zeros((0, 0)); rg.pairs.len()];
                matvec_planned(rg, plan, t, &mut out, flops);
                out
            }
            MatvecPlan::Halved(HalvedPlan { half, sparse }) => {
                matvec_of_any(rg, f_oo, Some((half, sparse)), t, flops)
            }
        }
    }

    /// Number of blocks on the sparse Fvv product.
    pub fn n_fvv_sparse(&self) -> usize {
        match self {
            MatvecPlan::General(plan) => plan.n_fvv_sparse(),
            MatvecPlan::Halved(plan) => plan.sparse.iter().filter(|&&on| on).count(),
        }
    }
}

/// [`matvec_indexed`] through a [`SolvePlan`], writing into `out` (one
/// block per pair, any prior contents replaced). Per dense block: the same
/// two Fvv GEMMs, the same edge order and per-element `+= coeff·t`, the
/// same pattern projection — so with every block dense ([`SolvePlan::new`])
/// the result is bitwise [`matvec_indexed`]'s. A block the plan put on the
/// sparse Fvv product agrees with it to rounding (`t` pattern-projected).
///
/// Under a [`RaggedShare`] it computes the owned output blocks (reading any
/// block of `t`, which must be whole) and leaves the others empty, as
/// [`matvec_indexed_into`] does. `plan` must have been built on `rg` with
/// the same share.
pub fn matvec_planned(
    rg: &Ragged,
    plan: &SolvePlan,
    t: &[Array2<f64>],
    out: &mut [Array2<f64>],
    flops: &mut u64,
) {
    matvec_planned_from(rg, plan, t, 0, out, flops);
}

/// The blocks `first..first + out.len()` of [`matvec_planned`]'s output.
fn matvec_planned_from(
    rg: &Ragged,
    plan: &SolvePlan,
    t: &[Array2<f64>],
    first: usize,
    out: &mut [Array2<f64>],
    flops: &mut u64,
) {
    assert!(
        plan.edges.len() == rg.pairs.len() && plan.n_owned == n_owned(rg),
        "matvec_planned: the plan was built on another system or another share"
    );
    let fl: u64 = out
        .par_iter_mut()
        .enumerate()
        .map(|(k, slot)| {
            let p_idx = first + k;
            if !rg.owns(p_idx) {
                // another rank's output block
                *slot = Array2::zeros((0, 0));
                return 0;
            }
            let pb = &rg.pairs[p_idx];
            let (na, nb) = (pb.da.len(), pb.db.len());
            let (mut r, mut fl) = match &plan.fvv_sparse[p_idx] {
                None => {
                    let mut r = pb.fvv_aa.dot(&t[p_idx]);
                    r += &t[p_idx].dot(&*pb.fvv_bb);
                    (r, (na * na * nb + na * nb * nb) as u64)
                }
                Some(nz) => (
                    fvv_product_sparse(pb, &t[p_idx], nz),
                    (nz.len() * (na + nb)) as u64,
                ),
            };
            for e in &plan.edges[p_idx] {
                gather_into(&mut r, &rg.pairs[e.q], pb, e.coeff, &t[e.q], &mut fl);
            }
            pb.denom.add_shift(&t[p_idx], &mut r);
            apply_pattern(&mut r, &pb.pat, nb);
            *slot = r;
            fl
        })
        .sum();
    *flops += fl;
}

/// `Fvv_aa · t + t · Fvv_bb` of one block as a scatter over the retained
/// `(row, col)` elements `nz` of `t` (column `k` of Fvv_aa into output
/// column `c`, row `c` of Fvv_bb into output row `k`). Equal to the dense
/// product up to rounding when `t` vanishes off the pattern. Fvv is
/// symmetric (a principal block of `Cᵀ F C`, symmetric to rounding — the
/// `fvv_sparse_branch_matches_dense` test asserts it), so column `k` of
/// Fvv_aa is read as the contiguous ROW `k`: the same values to rounding.
fn fvv_product_sparse(pb: &PairBlock, t: &Array2<f64>, nz: &[(u32, u32)]) -> Array2<f64> {
    let (na, nb) = (pb.da.len(), pb.db.len());
    let mut r = Array2::<f64>::zeros((na, nb));
    for &(k, c) in nz {
        let (k, c) = (k as usize, c as usize);
        let v = t[(k, c)];
        for (a, &f) in pb.fvv_aa.row(k).iter().enumerate() {
            r[(a, c)] += f * v;
        }
        for (b, &f) in pb.fvv_bb.row(c).iter().enumerate() {
            r[(k, b)] += v * f;
        }
    }
    r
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
/// i.e. of the axpys in the PCG's `f_ik t_kj` gathers.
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
/// inner loop is a contiguous axpy instead of a position lookup per element.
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
    let (nb, nbs) = (out.ncols(), tq.ncols());
    let src_std = tq.as_standard_layout();
    let s = src_std.as_slice().expect("standard layout");
    let o = out.as_slice_mut().expect("standard layout");
    let mut rows = 0usize;
    for (r, &a) in dst.da.iter().enumerate() {
        let sr = src.pos_da[a];
        if sr == usize::MAX {
            continue;
        }
        rows += 1;
        let orow = &mut o[r * nb..(r + 1) * nb];
        let srow = &s[sr * nbs..(sr + 1) * nbs];
        for &(c0, s0, len) in &runs {
            for (x, &y) in orow[c0..c0 + len].iter_mut().zip(&srow[s0..s0 + len]) {
                *x += coeff * y;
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
        hit.filter(|&(_, x)| x != usize::MAX).collect()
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

/// Position of each ordered pair `(i, j)` in `rg.pairs`.
pub(crate) fn pair_index_of(rg: &Ragged) -> HashMap<(usize, usize), usize> {
    rg.pairs
        .iter()
        .enumerate()
        .map(|(p, pb)| ((pb.i, pb.j), p))
        .collect()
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
    /// (`rows × cset` f64) plus its three `(usize, usize)` index lists.
    ///
    /// This is the dominant allocation of the dRPA Riccati solve when the
    /// pattern is full: at ε = 0 every output pair has `no` triples of
    /// `nv × nv` panels, i.e. `no` times the size of B itself. Computed from
    /// the same index sets [`RingPlan::new`] uses, without gathering
    /// anything.
    pub fn bytes_for(rg: &Ragged) -> usize {
        let order = OrderedPairs::of(rg);
        let idx = std::mem::size_of::<(usize, usize)>();
        order
            .refs
            .iter()
            .map(|&out| {
                triple_index_sets(rg, &order, out)
                    .iter()
                    .map(|(_, _, cset, rows, cols)| {
                        rows.len() * cset.len() * 8 + (cset.len() + rows.len() + cols.len()) * idx
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// Build the plan for ring products with a CONSTANT first operand `x`
    /// (caller's responsibility: `x` must not change for the lifetime of
    /// this plan — the dRPA solver holds `x = b_blocks`, assembled once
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
    use rayon::prelude::*;
    plan.triples
        .par_iter()
        .zip(&plan.dims)
        .map(|(triples, &(na, nb))| {
            let mut acc = Array2::<f64>::zeros((na, nb));
            for t in triples {
                accumulate_triple(&mut acc, t, y);
            }
            acc
        })
        .collect()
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
    use rayon::prelude::*;
    let order = OrderedPairs::of(rg);
    order
        .refs
        .par_iter()
        .map(|&out| {
            let mut acc = Array2::<f64>::zeros((out.rows(rg).len(), out.cols(rg).len()));
            // One gathered panel at a time; [`RingPlan`] keeps them all.
            for idx in triple_index_sets(rg, &order, out) {
                accumulate_triple(&mut acc, &RingTriple::gather(idx, x), y);
            }
            acc
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ndarray::{s, Axis};

    /// One (1 × m) pair block with a full pattern and the given denominators.
    fn diag_block(denom: &[f64]) -> Ragged {
        let m = denom.len();
        let j_blk = Array2::from_shape_fn((1, m), |(_, c)| 0.3 + 0.1 * c as f64);
        let pb = PairBlock {
            i: 0,
            j: 0,
            da: vec![0],
            db: (0..m).collect(),
            pat: vec![true; m],
            fvv_aa: Arc::new(Array2::zeros((1, 1))),
            fvv_bb: Arc::new(Array2::zeros((m, m))),
            fvv_of_mirror: false,
            j_blk,
            denom: Denominators {
                shift: Default::default(),
                row: vec![0.0],
                col: denom.to_vec(),
                occ: [0.0; 2],
            },
            pos_da: vec![0],
            pos_db: (0..m).collect(),
        };
        Ragged::from_pairs(vec![pb])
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
            fvv_aa: Arc::new(Array2::zeros((na, na))),
            fvv_bb: Arc::new(Array2::zeros((nb, nb))),
            fvv_of_mirror: false,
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
    /// space: one 1×5 block with 4 of 5 kept, in a no = 1, nv = 5 space, is
    /// 4/25 exactly (a per-block or per-pair denominator gives 4/5).
    #[test]
    fn kept_fraction_is_over_the_full_amplitude_space() {
        let mut rg = diag_block(&[1.0; 5]);
        rg.pairs[0].pat[2] = false;
        assert_eq!(
            kept_fraction(&rg, 1, 5).to_bits(),
            (4.0f64 / 25.0).to_bits()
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
        let pb = &mut rg.pairs[0];
        pb.fvv_aa = Arc::new(Array2::from_elem((1, 1), 0.5));
        pb.fvv_bb = Arc::new(Array2::from_shape_fn((m, m), |(a, b)| {
            if a == b {
                1.0 + 0.3 * a as f64
            } else {
                0.05
            }
        }));
        let f_oo = Array2::from_elem((1, 1), -0.4);
        let base = solve_ragged_traced(&rg, &f_oo, 1e-12, 100);
        assert!(base.converged);
        let neg_j: Vec<Array2<f64>> = rg.pairs.iter().map(|pb| -&pb.j_blk).collect();
        let same = solve_ragged_rhs(&rg, &f_oo, &neg_j, 1e-12, 100);
        let bits = |t: &[Array2<f64>]| -> Vec<u64> {
            t.iter()
                .flat_map(|b| b.iter().map(|x| x.to_bits()))
                .collect()
        };
        assert_eq!(bits(&same.t), bits(&base.t));
        assert_eq!(same.iterations, base.iterations);
        let twice: Vec<Array2<f64>> = neg_j.iter().map(|b| b * 2.0).collect();
        let doubled = solve_ragged_rhs(&rg, &f_oo, &twice, 1e-12, 100);
        let scaled: Vec<Array2<f64>> = base.t.iter().map(|b| b * 2.0).collect();
        assert_eq!(bits(&doubled.t), bits(&scaled));
    }

    /// All nine pairs of three occupieds over twelve virtuals, Eq-8 masks of
    /// several sizes, coupled through an off-diagonal `f_oo`.
    fn coupled_system() -> (Ragged, Array2<f64>) {
        coupled_system_of(&[-1.2, -0.9, -0.6])
    }

    pub(crate) fn coupled_system_of(fo: &[f64]) -> (Ragged, Array2<f64>) {
        coupled_system_under(fo, 1e-3.into())
    }

    /// [`coupled_system_of`] masked by `cut`, with its level shifts if smooth.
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
                let g = Array2::from_shape_fn((nv, nv), |(a, b)| {
                    let x = (1 + a * (i + 1)) as f64 * 0.7 + (1 + b * (j + 1)) as f64 * 0.7;
                    0.1 * x.sin() * (-0.3 * (a + b) as f64 - 0.8 * i.abs_diff(j) as f64).exp()
                });
                let near = &NearLevels::default();
                let of =
                    pair_blocks_gated((i, j), &g, &g, None, &cand, (&f_vv, &fo, &fv), (cut, near));
                assert!(!of.is_empty(), "a retained element");
                pairs.extend(of);
            }
        }
        pairs.sort_by_key(|pb| (pb.i, pb.j));
        (Ragged::from_pairs(pairs), f_oo)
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
            apply_pattern(b, &pb.pat, pb.db.len());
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
                let ap = matvec_indexed(rg, f_oo, &p, &mut 0);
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
                    |p, first, ap, flops| matvec_indexed_from(&rg, &f_oo, p, first, ap, flops),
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
        // 25 blocks: half a buffer, an eighth of a vector, holds several.
        let (rg, f_oo) = coupled_system_of(&[-1.4, -1.2, -1.0, -0.8, -0.6]);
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
                    matvec_indexed_from(&rg, &f_oo, p, first, ap, flops)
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
        let f_vv = Array2::from_shape_fn((nv, nv), |(a, b)| if a == b { 1.0 } else { 0.0 });
        let fo = vec![-1.0, -0.8];
        let fv = vec![1.0; nv];
        let cand: Vec<usize> = (0..nv).collect();
        let pb = pair_block_from_g_cand(0, 1, &g, &cand, nv, &f_vv, &fo, &fv, 1.5e-3).unwrap();
        let n = pb.da.len();
        let rg = |pb: PairBlock| Ragged::from_pairs(vec![pb]);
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
        let f_vv = Array2::from_shape_fn(
            (nv, nv),
            |(a, b)| if a == b { 1.0 + a as f64 } else { 0.01 },
        );
        let fo = vec![-1.0, -0.7];
        let fv: Vec<f64> = (0..nv).map(|a| 1.0 + a as f64).collect();
        let cand: Vec<usize> = (0..nv).collect();
        for eps in [0.0, 1e-4, 2e-4, 1.0] {
            let a = pair_block_from_g_cand(0, 1, &g, &cand, nv, &f_vv, &fo, &fv, eps);
            let b = pair_block_from_g_cand_gated(0, 1, &g, &g, &cand, nv, &f_vv, &fo, &fv, eps);
            match (a, b) {
                (None, None) => assert_eq!(eps, 1.0),
                (Some(a), Some(b)) => {
                    assert_eq!(
                        (a.i, a.j, &a.da, &a.db, &a.pat),
                        (b.i, b.j, &b.da, &b.db, &b.pat)
                    );
                    assert_eq!((&a.pos_da, &a.pos_db), (&b.pos_da, &b.pos_db));
                    assert_eq!(a.denom, b.denom);
                    for (x, y) in [
                        (&a.j_blk, &b.j_blk),
                        (&*a.fvv_aa, &*b.fvv_aa),
                        (&*a.fvv_bb, &*b.fvv_bb),
                    ] {
                        assert!(x
                            .iter()
                            .zip(y.iter())
                            .all(|(p, q)| p.to_bits() == q.to_bits()));
                    }
                }
                _ => panic!("gated and original disagree on emptiness at eps {eps}"),
            }
        }
        // And the gate is really consulted: an all-zero gate at eps > 0
        // retains nothing although g has elements above eps.
        let zero = Array2::<f64>::zeros((nv, nv));
        assert!(
            pair_block_from_g_cand_gated(0, 1, &g, &zero, &cand, nv, &f_vv, &fo, &fv, 1e-4)
                .is_none()
        );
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
        let of = |j| pair_block_from_g_cand(0, j, &g, &cand, nv, &f_vv, &fo, &fv, 0.0).unwrap();
        let own = of(0).j_blk;
        assert_eq!(own, own.t());
        assert_eq!(of(1).j_blk, g);
    }

    /// `fock_screen = None` is the two plain builder calls, bitwise; `Some`
    /// keeps a superset of the Eq-8 pattern, keeps the retained values from
    /// `g`, stays swap-closed, and is inert at eps = 0. A vacuous κ keeps the
    /// whole candidate square.
    #[test]
    fn screened_blocks_none_is_bitwise_plain_and_some_is_a_superset() {
        let (g, f_vv, fo, fv, cand) = fock_gate_data();
        let nv = f_vv.nrows();
        let (i, j) = (0usize, 1usize);
        let eps = 5e-6;
        let plain_ij = pair_block_from_g_cand(i, j, &g, &cand, nv, &f_vv, &fo, &fv, eps).unwrap();
        let gt = g.t().to_owned();
        let plain_ji = pair_block_from_g_cand(j, i, &gt, &cand, nv, &f_vv, &fo, &fv, eps).unwrap();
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
        );
        assert_eq!(none.len(), 2);
        for (x, y) in none.iter().zip([&plain_ij, &plain_ji]) {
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
        // The pair and its mirror hold one Fock block between them, with the
        // values of F, and their denominators as energies.
        let n = none[0].da.len();
        assert!(none
            .iter()
            .flat_map(|x| [&x.fvv_aa, &x.fvv_bb])
            .all(|f| Arc::ptr_eq(f, &none[0].fvv_aa)));
        let held: usize = none.iter().map(PairBlock::held_elems).sum();
        assert_eq!(held, 2 * (n * n + 2 * n) + n * n);
        for x in &none {
            let q = x.denom.divide(&x.j_blk);
            for (r, &a) in x.da.iter().enumerate() {
                for (c, &b) in x.db.iter().enumerate() {
                    assert_eq!(x.fvv_aa[(r, c)], f_vv[(a, b)]);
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
        );
        let count = |pb: &PairBlock| pb.pat.iter().filter(|&&k| k).count();
        let mut grew = false;
        for (x, y) in some.iter().zip([&plain_ij, &plain_ji]) {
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
        let rg = Ragged::from_pairs(some);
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
        );
        let plain0 = pair_block_from_g_cand(i, j, &g, &cand, nv, &f_vv, &fo, &fv, 0.0).unwrap();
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
        );
        assert_eq!(big.len(), 2, "the union must keep the plain blocks");
        for (x, y) in big.iter().zip([&plain_ij, &plain_ji]) {
            assert_eq!((&x.da, &x.db, &x.pat), (&y.da, &y.db, &y.pat));
        }
    }
}
