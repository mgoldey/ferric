//! The integrals of the pairs, made in one pass over the occupieds.
//!
//! The gate and the pairs both read `J_kj`. Here they are made in the order of `k`: where
//! the fits are not in memory, those of a few `k` are held, and those of the later occupieds
//! go past them one at a time. A fit is read or made about once for every block of occupieds
//! before its own.
//!
//! [`PairRows`] keeps the integrals. No later pair reads the strip of a `k` that is done, so
//! it goes, and the integrals take its place. [`KeptSquares`] puts them on scratch disk, or
//! makes them again for every tile and pair.
//!
//! A product is always that of the same virtuals, so the integrals have the same bits
//! wherever they are.

use super::*;
use crate::occupied_weights::{mirror_lower, on_blocks, Copies, OnBlocks, TileSource};
use crate::robust_fit::sketch::KeptPair;
use crate::robust_fit::{positions, FitTiles, PairBytes};
use ferric_core::exec::Exec;
use ferric_mo::ov_store::charge_mo_side_soft;
use ferric_tensors::store::{RaggedStore, Tier};
use std::ops::Range;
use std::sync::Arc;

/// `J_kj[rows[a], cols[b]]`, virtual `rows[a]` of `k` and `cols[b]` of `j`.
struct Square {
    j: usize,
    rows: Arc<[usize]>,
    cols: Arc<[usize]>,
    x: Array2<f64>,
}

/// The integrals of every pair of this process.
pub(super) struct PairRows {
    /// Those of `k` with itself and the later occupieds, ascending.
    rows: Vec<RwLock<Vec<Square>>>,
    /// The blocks of occupieds they were made in.
    pub blocks: usize,
    /// The most bytes that making them took beside what was held before.
    pub made_beside: usize,
    _charge: ferric_core::memory::pool::Reservation,
}

/// A pair and the blocks of virtuals whose products make its integrals.
#[derive(Clone)]
pub(super) struct PairBlocks {
    pub j: usize,
    pub rows: Arc<[Vec<usize>]>,
    /// The same list where the virtuals are the same.
    pub cols: Arc<[Vec<usize>]>,
}

impl PairBlocks {
    /// Those on the same virtuals of both occupieds.
    pub(super) fn square(j: usize, on: Vec<Vec<usize>>) -> Self {
        let on: Arc<[Vec<usize>]> = on.into();
        let rows = Arc::clone(&on);
        Self { j, rows, cols: on }
    }

    fn shape(&self) -> (usize, usize) {
        let n = |of: &[Vec<usize>]| of.iter().map(Vec::len).sum();
        (n(&self.rows), n(&self.cols))
    }

    pub(super) fn bytes(&self) -> usize {
        let (rows, cols) = self.shape();
        8 * rows * cols
    }

    /// The virtuals of the rows and of the columns, one list where they are the same.
    fn whole(&self) -> (Arc<[usize]>, Arc<[usize]>) {
        let rows: Arc<[usize]> = self.rows.concat().into();
        let cols = match Arc::ptr_eq(&self.rows, &self.cols) {
            true => Arc::clone(&rows),
            false => self.cols.concat().into(),
        };
        (rows, cols)
    }

    /// The widest block.
    pub(super) fn widest(&self) -> usize {
        let of = self.rows.iter().chain(self.cols.iter());
        of.map(Vec::len).max().unwrap_or(0)
    }
}

/// Some virtuals, as a mark for each.
struct Marks(Vec<bool>);

impl Marks {
    fn new(virtuals: &[usize]) -> Self {
        let mut on = vec![false; virtuals.iter().max().map_or(0, |&a| a + 1)];
        virtuals.iter().for_each(|&a| on[a] = true);
        Self(on)
    }

    /// Those of `of` that are marked, with their positions in it.
    fn among<'a>(&'a self, of: &'a [Vec<usize>]) -> impl Iterator<Item = (usize, usize)> + 'a {
        let all = of.iter().flatten().copied().enumerate();
        all.filter(|&(_, a)| self.0.get(a) == Some(&true))
    }

    /// Whether the pair has rows and columns on them.
    fn meet(&self, p: &PairBlocks) -> bool {
        let any = |of| self.among(of).next().is_some();
        any(&p.rows) && any(&p.cols)
    }
}

impl From<KeptPair> for PairBlocks {
    /// One product.
    fn from(p: KeptPair) -> Self {
        let (rows, cols) = (vec![p.rows].into(), vec![p.cols].into());
        Self { j: p.j, rows, cols }
    }
}

/// The bytes the order of the work is planned with, per occupied.
#[derive(Clone)]
pub(super) struct RowBytes {
    /// The strip, which goes with its row; 0 where it is not counted.
    pub strip: Vec<usize>,
    /// 0 for a fit in memory.
    pub fit: Vec<usize>,
    /// What making the fit takes beside it, or a product if that is more.
    pub solve: Vec<usize>,
    /// Whether the integrals stay in memory.
    pub stay: bool,
}

/// Occupieds whose fits are held at once.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Block {
    /// The first occupied after it.
    pub end: usize,
    /// The bytes held while its integrals are made, with one fit or product at a time.
    pub need: usize,
}

/// The occupieds of `block` whose fits its integrals read: those with a pair, and their
/// partners in the block, which may have no pair of their own on this rank.
fn held_in(pairs: &[Vec<PairBlocks>], block: Range<usize>) -> Vec<usize> {
    let partners = pairs[block.clone()].iter().flatten().map(|p| p.j);
    let own = block.clone().filter(|&k| !pairs[k].is_empty());
    let held: BTreeSet<usize> = own.chain(partners.filter(|j| block.contains(j))).collect();
    held.into_iter().collect()
}

/// The blocks of occupieds: each the longest that stays within `budget` beside `held`
/// bytes, the strips among them. `None` where a single occupied does not.
pub(super) fn blocks_within(
    pairs: &[Vec<PairBlocks>],
    bytes: &RowBytes,
    held: usize,
    budget: usize,
) -> Option<Vec<Block>> {
    let blocks = blocks_near(pairs, bytes, held, budget);
    blocks.iter().all(|b| b.need <= budget).then_some(blocks)
}

/// The same, where an occupied that does not fit is a block of its own with the bytes that
/// it needs.
fn blocks_near(
    pairs: &[Vec<PairBlocks>],
    bytes: &RowBytes,
    mut held: usize,
    budget: usize,
) -> Vec<Block> {
    let no = pairs.len();
    let row = |k: usize| match bytes.stay {
        true => pairs[k].iter().map(PairBlocks::bytes).sum::<usize>(),
        false => 0,
    };
    let mut blocks = Vec::new();
    let mut k = 0;
    while k < no {
        let need = |end: usize| {
            let block = k..end;
            let later = pairs[block.clone()].iter().flatten().map(|p| p.j);
            let later: BTreeSet<usize> = later.filter(|j| !block.contains(j)).collect();
            let held_here = held_in(pairs, block.clone());
            let fits: usize = held_here.iter().map(|&m| bytes.fit[m]).sum();
            let one = later.iter().map(|&j| bytes.fit[j]).max().unwrap_or(0);
            let every = held_here.iter().copied().chain(later.iter().copied());
            let solve = every.map(|m| bytes.solve[m]).max().unwrap_or(0);
            held + fits + one + solve + block.map(row).sum::<usize>()
        };
        let end = last_fit(k, no, budget, &need);
        let need = need(end);
        blocks.push(Block { end, need });
        held += (k..end).map(row).sum::<usize>();
        held -= bytes.strip[k..end].iter().sum::<usize>();
        k = end;
    }
    blocks
}

/// The end of the largest block from `k` whose bytes `need(end)` are within `budget`, `k + 1`
/// when not even one occupied fits. `need` does not decrease with `end`, so when the single
/// occupied is over the budget no longer block is looked at.
fn last_fit(k: usize, no: usize, budget: usize, need: &dyn Fn(usize) -> usize) -> usize {
    if need(k + 1) > budget {
        return k + 1;
    }
    (k + 1..=no)
        .rev()
        .find(|&end| need(end) <= budget)
        .unwrap_or(k + 1)
}

/// Whether the integrals `rows` of the occupieds stay within the strips they replace while
/// both go one by one from the front, with `kept` bytes beside the rows and `left` beside
/// the strips.
pub(super) fn never_more(
    rows: &[usize],
    strips: &[usize],
    (mut kept, mut left): (usize, usize),
) -> bool {
    rows.iter().zip(strips).rev().all(|(row, strip)| {
        kept += row;
        left += strip;
        kept <= left
    })
}

/// Makes integrals from fits.
pub(super) type Product<'a> =
    dyn Fn(&FitTiles<'_>, Pair<'_>) -> Result<Array2<f64>, FerricError> + Sync + 'a;

/// Everything the integrals of the `pairs` are made from.
pub(super) struct Making<'a> {
    pub pairs: &'a [Vec<PairBlocks>],
    pub fitted: &'a FitTiles<'a>,
    pub product: &'a Product<'a>,
    pub bytes: RowBytes,
    /// The bytes held before, and those there are.
    pub held: usize,
    pub budget: usize,
}

/// Where the integrals of a pair of occupied `k` go.
type Take<'a> = dyn FnMut(usize, &PairBlocks, Array2<f64>) -> Result<(), FerricError> + 'a;

impl Making<'_> {
    /// The same of a part of the pairs.
    fn only<'b>(&'b self, pairs: &'b [Vec<PairBlocks>]) -> Making<'b> {
        Making {
            pairs,
            fitted: self.fitted,
            product: self.product,
            bytes: self.bytes.clone(),
            ..*self
        }
    }

    /// The blocks of occupieds within the budget as far as it has room.
    pub(super) fn blocks(&self) -> Vec<Block> {
        blocks_near(self.pairs, &self.bytes, self.held, self.budget)
    }

    /// The partners whose integrals with the occupieds of `block` are made at once: those
    /// whose fits and strips are in memory together, each other one alone.
    fn steps(&self, block: &Range<usize>) -> Vec<Vec<usize>> {
        let of = self.pairs[block.clone()].iter().flatten().map(|p| p.j);
        let js: BTreeSet<usize> = of.collect();
        let every: Vec<usize> = js.iter().copied().collect();
        let (fits, inputs) = (self.fitted.fits, self.fitted.inputs);
        let strips = inputs.off_memory_bytes(&every, 1).1 == 0;
        let here = |j: &usize| fits.tier() == Tier::Memory || block.contains(j);
        let (own, later): (Vec<usize>, Vec<usize>) = every.iter().partition(|j| strips && here(j));
        let steps = std::iter::once(own).chain(later.into_iter().map(|j| vec![j]));
        steps.filter(|js| !js.is_empty()).collect()
    }

    /// Hand every square to `take`, block after block of occupieds; `done(k)` once those of
    /// `k` are made. Fits and products are made at once as far as the budget has room for
    /// them beside what the block needs.
    fn each(
        &self,
        blocks: &[Block],
        take: &mut Take<'_>,
        done: &dyn Fn(usize),
    ) -> Result<(), FerricError> {
        let FitTiles {
            inputs,
            fits,
            scale,
        } = *self.fitted;
        let in_memory = fits.tier() == Tier::Memory;
        let mut held = fits.none();
        let mut k = 0;
        for b in blocks {
            let block = k..b.end;
            k = b.end;
            let of = match in_memory {
                true => Vec::new(),
                false => held_in(self.pairs, block.clone()),
            };
            // the fits are counted, so one more at once takes one more solve
            let solve = of.iter().map(|&m| self.bytes.solve[m]).max().unwrap_or(0);
            let room = solve + self.budget.saturating_sub(b.need);
            fits.hold(&mut held, &of, WorkerWidth::beside(solve, 0, room))?;
            for js in self.steps(&block) {
                let after = !in_memory && !block.contains(&js[0]);
                if after {
                    fits.hold(&mut held, &js, WorkerWidth::beside(1, 0, 0))?;
                }
                let read = self.pairs[block.clone()].iter().flatten();
                let read = read
                    .filter(|p| js.contains(&p.j))
                    .flat_map(|p| p.cols.iter());
                let read = sorted_union(read.map(|c| c.iter().copied()));
                let near = inputs.gathered(&js, &read, Copies::OffMemory)?;
                let tiles = FitTiles {
                    inputs: near.as_deref().unwrap_or(inputs),
                    fits: if in_memory { fits } else { &held },
                    scale,
                };
                self.squares((&block, &js), &tiles, room, take)?;
                if after {
                    held.forget(js[0]);
                }
            }
            for k in block {
                held.forget(k);
                done(k);
            }
        }
        Ok(())
    }

    /// The squares of the occupieds `block` with the partners `js`. `room`: for the products
    /// made at once.
    fn squares(
        &self,
        (block, js): (&Range<usize>, &[usize]),
        tiles: &FitTiles<'_>,
        room: usize,
        take: &mut Take<'_>,
    ) -> Result<(), FerricError> {
        let wanted = |p: &&PairBlocks| js.contains(&p.j);
        let of = |k: usize| self.pairs[k].iter().filter(wanted).map(move |p| (k, p));
        let jobs: Vec<(usize, &PairBlocks)> = block.clone().flat_map(of).collect();
        let n = jobs.iter().map(|(_, p)| p.widest()).max().unwrap_or(0);
        let one = tiles.row_bytes(1, n) + 8 * n * n;
        let mut taken = Ok(());
        Exec::kernel().try_tiles(
            "local MP2 integrals of the pairs",
            jobs.len(),
            WorkerWidth::beside(one, 0, room),
            || (),
            |_, r| {
                let (k, p) = jobs[r];
                square((k, p), &|on| (self.product)(tiles, (k, p.j, on)))
            },
            |r, x| {
                if taken.is_ok() {
                    taken = take(jobs[r].0, jobs[r].1, x);
                }
            },
        )?;
        taken
    }
}

impl PairRows {
    fn empty(no: usize, bytes: usize) -> Self {
        Self {
            rows: (0..no).map(|_| RwLock::default()).collect(),
            blocks: 1,
            made_beside: 0,
            _charge: charge_mo_side_soft("local MP2 integrals of the pairs", bytes),
        }
    }

    /// The integrals of `making` in `blocks`, beside `beside` bytes; `done` drops the strip
    /// of an occupied.
    pub(super) fn new(
        making: &Making<'_>,
        blocks: &[Block],
        done: &dyn Fn(usize),
        beside: usize,
    ) -> Result<Self, FerricError> {
        let total = making.pairs.iter().flatten().map(PairBlocks::bytes).sum();
        let most = blocks.iter().map(|b| b.need).max().unwrap_or(0);
        let out = Self {
            blocks: blocks.len(),
            made_beside: most.saturating_sub(beside),
            ..Self::empty(making.pairs.len(), total)
        };
        let mut take = |k: usize, p: &PairBlocks, x| {
            out.insert(k, (p.j, p.whole()), x);
            Ok(())
        };
        making.each(blocks, &mut take, done)?;
        Ok(out)
    }

    fn insert(
        &self,
        k: usize,
        (j, (rows, cols)): (usize, (Arc<[usize]>, Arc<[usize]>)),
        x: Array2<f64>,
    ) {
        let mut row = self.rows[k].write().unwrap_or_else(PoisonError::into_inner);
        let at = row.partition_point(|s| s.j < j);
        row.insert(at, Square { j, rows, cols, x });
    }

    /// Bytes of the integrals still kept.
    pub(super) fn bytes(&self) -> usize {
        (0..self.rows.len()).map(|k| self.of(k)).sum()
    }

    fn of(&self, k: usize) -> usize {
        let row = self.rows[k].read().unwrap_or_else(PoisonError::into_inner);
        row.iter().map(|s| 8 * s.x.len()).sum()
    }

    /// Drop the integrals of `k`, which no pair reads any more. Their bytes.
    pub(super) fn forget(&self, k: usize) -> usize {
        let bytes = self.of(k);
        *self.rows[k].write().unwrap_or_else(PoisonError::into_inner) = Vec::new();
        bytes
    }
}

/// The same integrals where the budget does not hold them: on scratch disk, or made again
/// for every tile and pair.
pub(super) struct KeptSquares<'a> {
    making: Making<'a>,
    /// One row per pair, and the row of the first pair of each occupied.
    file: Option<(RaggedStore<'static>, Vec<usize>)>,
}

impl<'a> KeptSquares<'a> {
    /// Made again.
    pub(super) fn remade(making: Making<'a>) -> Self {
        Self { making, file: None }
    }

    /// Put them on scratch disk. An error leaves them to be made again.
    pub(super) fn put_on_disk(&mut self) -> Result<(), FerricError> {
        let pairs = self.making.pairs;
        let of = |row: &Vec<PairBlocks>| row.len();
        let first = pairs.iter().map(of).scan(0, |at, n| {
            *at += n;
            Some(*at - n)
        });
        let first: Vec<usize> = first.collect();
        let lens: Vec<usize> = pairs.iter().flatten().map(|p| p.bytes() / 8).collect();
        let what = "local MP2 integrals of the pairs";
        let mut file = RaggedStore::new(&lens, 1, what, Tier::Disk)?;
        let mut take = |k: usize, p: &PairBlocks, x: Array2<f64>| {
            let at = first[k] + pairs[k].partition_point(|q| q.j < p.j);
            file.write_row(at, x.as_slice().expect("a square is in standard layout"))
        };
        let blocks = self.making.blocks();
        self.making.each(&blocks, &mut take, &|_| ())?;
        file.finish_writes()?;
        self.file = Some((file, first));
        Ok(())
    }

    pub(super) fn on_disk(&self) -> bool {
        self.file.is_some()
    }

    pub(super) fn blocks(&self) -> Vec<Block> {
        self.making.blocks()
    }

    /// The most bytes that making them once takes beside what is held.
    pub(super) fn made_beside(&self) -> usize {
        let need = self.blocks().iter().map(|b| b.need).max();
        need.unwrap_or(0).saturating_sub(self.making.held)
    }

    /// The pairs of `k` with the `partners`, each with its position among those of `k`.
    fn of<'b>(
        &'b self,
        k: usize,
        partners: &'b [usize],
    ) -> impl Iterator<Item = (usize, &'b PairBlocks)> {
        let row = self.making.pairs[k].iter().enumerate();
        row.filter(|(_, p)| partners.contains(&p.j))
    }

    /// Bytes that the integrals of `k` with the `partners` take, and what makes them.
    pub(super) fn pair_bytes(&self, (k, partners): (usize, Range<usize>)) -> PairBytes {
        let js: Vec<usize> = partners.clone().collect();
        let squares: usize = self.of(k, &js).map(|(_, p)| p.bytes()).sum();
        if self.on_disk() {
            return squares.into();
        }
        let of = self
            .of(k, &js)
            .flat_map(|(_, p)| p.rows.iter().chain(p.cols.iter()));
        let on = sorted_union(of.map(|b| b.iter().copied()));
        // the bytes of a product have its result
        let fitted = self.making.fitted;
        let made = fitted.pair_bytes((k, partners), &on, on.len());
        made.map(|made| squares + made - 8 * on.len() * on.len())
    }

    /// The integrals of a few pairs in memory.
    fn few(&self, k: usize, partners: &[usize]) -> Result<PairRows, FerricError> {
        let out = PairRows::empty(self.making.pairs.len(), 0);
        let fitted = self.making.fitted;
        let of = self
            .of(k, partners)
            .flat_map(|(_, p)| p.rows.iter().chain(p.cols.iter()));
        let on = sorted_union(of.map(|b| b.iter().copied()));
        let near = match self.on_disk() || on.is_empty() {
            true => None,
            false => fitted.gathered((&[k], partners), &on, Copies::OffMemory)?,
        };
        for (at, p) in self.of(k, partners) {
            let x = match &self.file {
                Some((file, first)) => whole(p, file.row_vec(first[k] + at)?)?,
                None => square((k, p), &|(a, b)| match &near {
                    Some(near) => near.row(k, p.j..p.j + 1, (a, b)),
                    None => fitted.row(k, p.j..p.j + 1, (a, b)),
                })?,
            };
            out.insert(k, (p.j, p.whole()), x);
        }
        Ok(out)
    }

    /// The parts of all integrals on some `virtuals` in memory. Only the pairs with some
    /// there are read or made.
    fn on_tile(&self, virtuals: &[usize]) -> Result<PairRows, FerricError> {
        let out = PairRows::empty(self.making.pairs.len(), 0);
        let marks = Marks::new(virtuals);
        let mut take = |k: usize, p: &PairBlocks, x: Array2<f64>| {
            let (r, rows): (Vec<usize>, Vec<usize>) = marks.among(&p.rows).unzip();
            let (c, cols): (Vec<usize>, Vec<usize>) = marks.among(&p.cols).unzip();
            let x = Array2::from_shape_fn((r.len(), c.len()), |(a, b)| x[(r[a], c[b])]);
            out.insert(k, (p.j, (rows.into(), cols.into())), x);
            Ok(())
        };
        match &self.file {
            None => {
                let of =
                    |row: &Vec<PairBlocks>| row.iter().filter(|p| marks.meet(p)).cloned().collect();
                let pairs: Vec<Vec<PairBlocks>> = self.making.pairs.iter().map(of).collect();
                // in the blocks that all pairs need, which are the counted ones
                let making = self.making.only(&pairs);
                making.each(&self.making.blocks(), &mut take, &|_| ())?;
            }
            Some((file, _)) => {
                let every =
                    |(k, row): (usize, &'a Vec<PairBlocks>)| row.iter().map(move |p| (k, p));
                let every = self.making.pairs.iter().enumerate().flat_map(every);
                let here = every.enumerate().filter(|(_, (_, p))| marks.meet(p));
                for (at, (k, p)) in here {
                    take(k, p, whole(p, file.row_vec(at)?)?)?;
                }
            }
        }
        Ok(out)
    }
}

/// The square of `p` from its elements.
fn whole(p: &PairBlocks, x: Vec<f64>) -> Result<Array2<f64>, FerricError> {
    Array2::from_shape_vec(p.shape(), x)
        .map_err(|e| FerricError::General(format!("local MP2 integrals of the pairs: {e}")))
}

impl TileSource for KeptSquares<'_> {
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        on: (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let js: Vec<usize> = partners.clone().collect();
        self.few(k, &js)?.row(k, partners, on)
    }

    fn on_blocks(&self, (k, _): (usize, usize), of: (&[usize], usize)) -> Vec<(usize, OnBlocks)> {
        let on = |p: &PairBlocks| on_blocks((p.rows.iter().flatten(), p.cols.iter().flatten()), of);
        let row = self.making.pairs[k].iter();
        row.map(|p| (p.j, on(p))).collect()
    }

    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        8 * block * partners * block
    }

    fn gathered(
        &self,
        (k, partners): (&[usize], &[usize]),
        virtuals: &[usize],
        _copies: Copies,
    ) -> Result<Option<Box<dyn TileSource + '_>>, FerricError> {
        let rows = match k {
            [k] => self.few(*k, partners)?,
            _ => self.on_tile(virtuals)?,
        };
        Ok(Some(Box::new(rows)))
    }

    /// The parts on a tile, and what the rest takes while they are made.
    fn gathered_bytes(&self, occupieds: usize, n: usize, _copies: Copies) -> usize {
        let every = self.making.pairs.iter().flatten().map(PairBlocks::bytes);
        let (all, most) = every.fold((0, 0), |(sum, most), b| (sum + b, usize::max(most, b)));
        let made = match self.on_disk() {
            true => most,
            false => self.made_beside(),
        };
        all.min(8 * occupieds * (occupieds + 1) / 2 * n * n) + made
    }
}

/// An occupied `k`, its partner and two blocks of virtuals.
pub(super) type Pair<'a> = (usize, usize, (&'a [usize], &'a [usize]));

/// The integrals of a pair from the products of its blocks. Of `J_kk` only the products of
/// `x ≤ y` are made, and its blocks on the diagonal are symmetric.
fn square(
    (k, p): (usize, &PairBlocks),
    product: &dyn Fn((&[usize], &[usize])) -> Result<Array2<f64>, FerricError>,
) -> Result<Array2<f64>, FerricError> {
    if let ([a], [b]) = (&*p.rows, &*p.cols) {
        let mut x = product((a, b))?;
        if k == p.j {
            mirror_lower(&mut x);
        }
        return Ok(x);
    }
    let first = |of: &[Vec<usize>]| {
        let mut first = vec![0];
        first.extend(of.iter().scan(0, |n, b| {
            *n += b.len();
            Some(*n)
        }));
        first
    };
    let (r, c) = (first(&p.rows), first(&p.cols));
    let mut out = Array2::<f64>::zeros(p.shape());
    for (x, a) in p.rows.iter().enumerate() {
        for (y, b) in p.cols.iter().enumerate() {
            let to = s![r[x]..r[x + 1], c[y]..c[y + 1]];
            if k != p.j || x <= y {
                out.slice_mut(to).assign(&product((a, b))?);
            } else {
                let mirror = s![r[y]..r[y + 1], c[x]..c[x + 1]];
                let mirror = out.slice(mirror).t().to_owned();
                out.slice_mut(to).assign(&mirror);
            }
        }
    }
    Ok(out)
}

impl TileSource for PairRows {
    /// Copied. Zero for a pair or a virtual that is not here.
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        (a, b): (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let (nb, first) = (b.len(), partners.start);
        let mut out = Array2::<f64>::zeros((a.len(), partners.len() * nb));
        let row = self.rows[k].read().unwrap_or_else(PoisonError::into_inner);
        for s in row.iter().filter(|s| partners.contains(&s.j)) {
            let (at_a, runs) = (positions(&s.rows, a), column_runs(&positions(&s.cols, b)));
            let to = (s.j - first) * nb;
            let mut out = out.slice_mut(s![.., to..to + nb]);
            for (out, &r) in out.rows_mut().into_iter().zip(&at_a) {
                if r != usize::MAX {
                    copy_runs(&runs, s.x.row(r), out);
                }
            }
        }
        Ok(out)
    }

    fn on_blocks(&self, (k, _): (usize, usize), of: (&[usize], usize)) -> Vec<(usize, OnBlocks)> {
        let row = self.rows[k].read().unwrap_or_else(PoisonError::into_inner);
        let on = |s: &Square| (s.j, on_blocks((s.rows.iter(), s.cols.iter()), of));
        row.iter().map(on).collect()
    }

    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        8 * block * partners * block
    }
}

#[cfg(test)]
mod tests {
    /// `last_fit` is the largest end that fits, as the search from the top finds it, and when
    /// one occupied does not fit it asks `need` once.
    #[test]
    fn a_block_search_stops_where_one_occupied_does_not_fit() {
        use std::cell::Cell;
        let steps = [3usize, 0, 5, 1, 8, 2, 2, 9, 0, 4];
        let need_of = |k: usize, end: usize| 10 + steps[k..end].iter().sum::<usize>();
        for k in 0..steps.len() {
            for budget in 0..60 {
                let calls = Cell::new(0);
                let need = |end: usize| {
                    calls.set(calls.get() + 1);
                    need_of(k, end)
                };
                let got = super::last_fit(k, steps.len(), budget, &need);
                let top = (k + 1..=steps.len())
                    .rev()
                    .find(|&e| need_of(k, e) <= budget);
                assert_eq!(got, top.unwrap_or(k + 1), "k {k}, budget {budget}");
                if need_of(k, k + 1) > budget {
                    assert_eq!(calls.get(), 1, "k {k}, budget {budget}: a search was made");
                }
            }
        }
    }

    use super::*;

    /// The longest blocks within the budget, by hand: three occupieds, one virtual (a pair
    /// is 8 bytes), strips and fits of 100 bytes, a solve of 50.
    #[test]
    fn blocks_are_the_longest_that_fit() {
        let of = |k: usize| {
            (k..3)
                .map(|j| PairBlocks::square(j, vec![vec![0]]))
                .collect()
        };
        let pairs: Vec<Vec<PairBlocks>> = (0..3).map(of).collect();
        let bytes = RowBytes {
            strip: vec![100; 3],
            fit: vec![100; 3],
            solve: vec![50; 3],
            stay: true,
        };
        let blocks = |budget| {
            let blocks = blocks_within(&pairs, &bytes, 300, budget)?;
            Some(blocks.iter().map(|b| (b.end, b.need)).collect::<Vec<_>>())
        };
        // all three: 300 of strips, 300 of fits, 50 and 6 pairs
        assert_eq!(blocks(698), Some(vec![(3, 698)]));
        // the first two, a later one, 50 and 5 pairs
        assert_eq!(blocks(697), Some(vec![(2, 690), (3, 298)]));
        assert_eq!(blocks(690), Some(vec![(2, 690), (3, 298)]));
        // the first, a later one, 50 and 3 pairs: 574; the other two beside 224: 498
        assert_eq!(blocks(689), Some(vec![(1, 574), (3, 498)]));
        assert_eq!(blocks(574), Some(vec![(1, 574), (3, 498)]));
        assert_eq!(blocks(573), None);
        // then the first goes over alone, with what it needs, and the others as they fit
        let near = blocks_near(&pairs, &bytes, 300, 573);
        let near: Vec<_> = near.iter().map(|b| (b.end, b.need)).collect();
        assert_eq!(near, [(1, 574), (3, 498)]);
        let none = blocks_within(&[], &bytes, 300, 0);
        assert_eq!(none, Some(Vec::new()));
    }

    /// Under MPI a rank may have no pair that begins with an occupied it needs as a partner.
    /// Its fit is held and counted all the same, inside a block and after it.
    #[test]
    fn a_partner_without_pairs_of_its_own_is_held() {
        use crate::robust_fit::{
            fit_domains, DenseInputs, FitFrame, FitStore, FitTiles, FitWindow,
        };
        use ferric_tensors::store::Tier;
        const NO: usize = 4;
        const NV: usize = 3;
        const DIMS: [usize; 4] = [1, 3, 5, 3];
        let offsets = [0, 1, 4, 9];
        let v = Array2::from_shape_fn((12, 12), |(p, q)| (-0.4 * p.abs_diff(q) as f64).exp());
        let b = Array2::from_shape_fn((12, NO * NV), |(p, x)| ((2 * p + 7 * x) as f64).cos());
        let inputs = DenseInputs {
            dims: &DIMS,
            offsets: &offsets,
            v: v.view(),
            b: b.view(),
            nv: NV,
        };
        let points = [0.0, 1.0, 2.0, 3.0].map(|x| [x, 0.0, 0.0]);
        let window = FitWindow {
            inner: 1.5,
            outer: 2.5,
        };
        let domains = fit_domains(&points, &points, window);
        let all: Vec<usize> = (0..NV).collect();
        let frame = |(k, d): (usize, &crate::robust_fit::FitDomain)| {
            let rest = (0..4).filter(|p| !d.shells.contains(p)).collect();
            FitFrame::new(&inputs, k, d.clone(), all.clone(), rest).unwrap()
        };
        let frames: Vec<FitFrame> = domains.iter().enumerate().map(frame).collect();
        let fits = FitStore::new(inputs, frames, Tier::Recompute, 0).unwrap();
        // 1 and 3 begin no pair; 1 is a partner in the first block, 3 after it
        let of = |js: &[usize]| -> Vec<PairBlocks> {
            let pair = |&j: &usize| PairBlocks::square(j, vec![all.clone()]);
            js.iter().map(pair).collect()
        };
        let pairs = vec![of(&[1, 2]), of(&[]), of(&[2, 3]), of(&[])];
        let bytes = || RowBytes {
            strip: vec![0; NO],
            fit: vec![100; NO],
            solve: vec![10, 1000, 10, 10],
            stay: true,
        };
        // four fits, the solve of 1 and four pairs of 72 bytes; two fits, one after them,
        // the solve of 1 and two pairs
        let whole = blocks_within(&pairs, &bytes(), 0, 1688).unwrap();
        assert_eq!((whole[0].end, whole[0].need), (4, 1688));
        let parts = blocks_within(&pairs, &bytes(), 0, 1687).unwrap();
        assert_eq!((parts[0].end, parts[0].need), (2, 1444));
        for blocks in [whole, parts] {
            let product = |tiles: &FitTiles<'_>, (k, j, on): Pair<'_>| tiles.row(k, j..j + 1, on);
            let fitted = FitTiles {
                inputs: &inputs,
                fits: &fits,
                scale: 1.0,
            };
            let making = Making {
                pairs: &pairs,
                fitted: &fitted,
                product: &product,
                bytes: bytes(),
                held: 0,
                budget: 0,
            };
            let rows = PairRows::new(&making, &blocks, &|_| (), 0).unwrap();
            for (k, p) in pairs
                .iter()
                .enumerate()
                .flat_map(|(k, p)| p.iter().map(move |p| (k, p)))
            {
                let mut want = product(&fitted, (k, p.j, (&all, &all))).unwrap();
                if k == p.j {
                    mirror_lower(&mut want);
                }
                assert_eq!(rows.row(k, p.j..p.j + 1, (&all, &all)).unwrap(), want);
            }
        }
    }

    /// The last rows must fit in the last strips, not only the sum in the sum.
    #[test]
    fn rows_stay_within_the_strips_they_replace() {
        assert!(never_more(&[9, 5, 1], &[5, 5, 5], (0, 0)));
        assert!(!never_more(&[1, 5, 6], &[5, 5, 5], (0, 0)));
        assert!(!never_more(&[1, 5, 5], &[5, 5, 5], (1, 0)));
        assert!(never_more(&[1, 5, 6], &[5, 5, 5], (0, 1)));
        assert!(!never_more(&[16, 0, 0], &[5, 5, 5], (0, 0)));
    }

    /// Rows read back the products they were made from, on the blocks and on virtuals in any
    /// order; a virtual or a pair that is not there gives zero.
    #[test]
    fn a_square_is_its_products() {
        let p = PairBlocks::square(2, vec![vec![4, 1], vec![3]]);
        let value = |a: usize, b: usize| (10 * a + b) as f64;
        let product = |(a, b): (&[usize], &[usize])| {
            Ok(Array2::from_shape_fn((a.len(), b.len()), |(r, c)| {
                value(a[r], b[c])
            }))
        };
        let x = square((0, &p), &product).unwrap();
        let rows = PairRows {
            rows: vec![RwLock::new(vec![Square {
                j: 2,
                rows: vec![4, 1, 3].into(),
                cols: vec![4, 1, 3].into(),
                x,
            }])],
            blocks: 1,
            made_beside: 0,
            _charge: ferric_core::memory::pool::Reservation::inert("test"),
        };
        let got = rows.row(0, 1..3, (&[3, 0, 4], &[1, 4])).unwrap();
        for (r, a) in [3, 0, 4].into_iter().enumerate() {
            for (c, b) in [1, 4].into_iter().enumerate() {
                let want = if a == 0 { 0.0 } else { value(a, b) };
                assert_eq!((got[(r, c)], got[(r, 2 + c)]), (0.0, want));
            }
        }
        assert_eq!((rows.forget(0), rows.bytes()), (72, 0));
        // of a pair of an occupied with itself the lower blocks are the mirrored upper ones
        let own = square((2, &p), &product).unwrap();
        assert_eq!((own[(2, 0)], own[(0, 2)]), (value(4, 3), value(4, 3)));
    }
}
