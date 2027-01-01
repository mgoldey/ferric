//! The weights of the occupied gate ([`crate::ragged::occupied_gate`]) from the
//! integrals themselves.
//!
//! The gate of pair `(i, j)` reads
//!
//! `n_ij = Σ_{k ≠ i} F_ik J_kj + Σ_{k ≠ j} J_ik F_kj`,
//!
//! where no index is a virtual: element `[a, b]` of every `n_ij` needs element
//! `[a, b]` of every `J_kj` and nothing else. So the work goes over TILES, one
//! block `A` of virtuals by another block `B`: a tile holds `J_kj[A, B]` of the
//! ordered pairs that have integrals there ([`TileSource::on_blocks`]), one row of
//! `|A|·|B|` elements each. `F J + J F` takes two products with the couplings of one
//! occupied to those it has rows with, for the pairs that may reach the gate, and only
//! the nonzero weights stay. `J_jk[B, A]` is the
//! transpose of `J_kj[A, B]`, so the tiles with `A ≤ B` make every integral once.
//!
//! A panel of all `J_kj` at one `j` would not do: it has the first sum of the
//! pairs `(i, j)`, and the second one is in panel `i`.
//!
//! The blocks of virtuals hold whole sets of near levels
//! (`NearLevels::groups`), because the gate is averaged over them. Their width
//! follows from the shape alone, so the weights do not depend on the memory or on
//! the threads.
//!
//! The pairs need the integrals again after their weights. [`Tiles`] keeps the
//! first tiles for that, as many as the budget holds, and makes the others again.
//! Both come from the same products ([`TileSource::row`]), so what is kept changes
//! the time and no bit.

use crate::cutoff::Cutoff;
use crate::near_levels::NearLevels;
use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::memory::pool::Reservation;
use ferric_core::memory::BudgetResolution;
use ferric_core::FerricError;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, Axis};
use std::ops::Range;

/// Where the integrals come from.
pub trait TileSource: Sync {
    /// `J_kj[a, b]` for the occupieds `j` in `partners`, none before `k`, side by
    /// side: `(|a|, |partners|·|b|)`, with the scale of the amplitude equations. The
    /// same arguments give the same bits.
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        on: (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError>;

    /// The partners `j` from `k` to `no` with integrals `J_kj`, ascending, and whether any
    /// of its rows and any of its columns is in each of `n` blocks of virtuals. Virtual
    /// `a` is in block `block_of[a]`. All of them, unless the source knows better.
    fn on_blocks(
        &self,
        (k, no): (usize, usize),
        (_block_of, n): (&[usize], usize),
    ) -> Vec<(usize, OnBlocks)> {
        (k..no).map(|j| (j, vec![[true; 2]; n])).collect()
    }

    /// Bytes of one [`TileSource::row`] of `partners` occupieds on blocks of up to
    /// `block` virtuals, with its result.
    fn row_bytes(&self, partners: usize, block: usize) -> usize;

    /// The same integrals of the occupieds `k` with the partners `j` on the `virtuals`,
    /// from `copies` of what [`TileSource::row`] reads for them; `None` where there are
    /// none.
    fn gathered(
        &self,
        _kj: (&[usize], &[usize]),
        _virtuals: &[usize],
        _copies: Copies,
    ) -> Result<Option<Box<dyn TileSource + '_>>, FerricError> {
        Ok(None)
    }

    /// Bytes of [`TileSource::gathered`] of `occupieds` occupieds on `n` virtuals.
    fn gathered_bytes(&self, _occupieds: usize, _n: usize, _copies: Copies) -> usize {
        0
    }
}

/// Whether the rows and the columns of a pair have a virtual in each block.
pub type OnBlocks = Vec<[bool; 2]>;

/// [`OnBlocks`] of a pair with the virtuals `rows` and `cols`.
pub(crate) fn on_blocks<'a>(
    (rows, cols): (
        impl IntoIterator<Item = &'a usize>,
        impl IntoIterator<Item = &'a usize>,
    ),
    (block_of, n): (&[usize], usize),
) -> OnBlocks {
    let mut on = vec![[false; 2]; n];
    rows.into_iter().for_each(|&a| on[block_of[a]][0] = true);
    cols.into_iter().for_each(|&a| on[block_of[a]][1] = true);
    on
}

/// What is copied to memory for the columns of some virtuals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copies {
    /// Everything: the products of a tile read it many times, and then whole rows.
    All,
    /// What is on scratch disk or is made again.
    OffMemory,
}

/// The integrals `scale · B_iᵀ B_j` of a whitened factor `(rows, no·nv)`.
pub struct FactorTiles<'a> {
    pub b: ArrayView2<'a, f64>,
    pub nv: usize,
    pub scale: f64,
}

/// The columns `(k, of[a])` of the factor `b` for the `occupied`, in that order.
fn columns_of(
    b: ArrayView2<'_, f64>,
    nv: usize,
    occupied: Range<usize>,
    of: &[usize],
) -> Array2<f64> {
    let columns: Vec<usize> = occupied
        .flat_map(|k| of.iter().map(move |&a| k * nv + a))
        .collect();
    b.select(Axis(1), &columns)
}

impl TileSource for FactorTiles<'_> {
    /// One product.
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        (a, b): (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let left = columns_of(self.b, self.nv, k..k + 1, a);
        let right = columns_of(self.b, self.nv, partners, b);
        let mut out = Array2::<f64>::zeros((left.ncols(), right.ncols()));
        general_mat_mul(self.scale, &left.t(), &right, 0.0, &mut out);
        Ok(out)
    }

    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        8 * block * (self.b.nrows() * (1 + partners) + partners * block)
    }
}

/// The largest width of a block of virtuals.
pub(crate) const LARGEST_BLOCK: usize = 64;

/// What a tile may take where the budget has room for it twice.
const TILE_BYTES: usize = 256 << 20;

/// The bytes one tile of the gate and its products may take: a quarter of the
/// `source` bytes behind them, or more, up to 256 MiB, where half of the `left` bytes
/// of the budget holds that. Narrow tiles cost more to gather than to multiply.
pub(crate) fn tile_cap(source: usize, left: usize) -> usize {
    (source / 4).max(TILE_BYTES.min(left / 2))
}

/// One matrix on two blocks of virtuals for each of some ordered pairs of occupieds.
#[derive(Debug, Clone)]
struct Tile {
    /// The pairs of the rows, ascending.
    at: Vec<(usize, usize)>,
    /// Row by row; `(pairs, |A|·|B|)`.
    x: Array2<f64>,
    /// `|B|`.
    nb: usize,
}

/// Rows of a tile that share one occupied: the other one and the row.
type RowsOf<T> = Vec<Vec<(usize, T)>>;

impl Tile {
    fn zeros(at: Vec<(usize, usize)>, (na, nb): (usize, usize)) -> Self {
        let x = Array2::zeros((at.len(), na * nb));
        Self { at, x, nb }
    }

    fn bytes(&self) -> usize {
        8 * self.x.len()
    }

    /// The matrix of an ordered pair.
    fn pair(&self, of: (usize, usize)) -> Option<ArrayView2<'_, f64>> {
        let row = self.x.row(self.at.binary_search(&of).ok()?);
        let shape = (self.x.ncols() / self.nb, self.nb);
        Some(row.into_shape_with_order(shape).expect("a whole row"))
    }

    /// The rows by one occupied of their pair: `split` gives it and what to keep.
    fn rows_by(
        &self,
        no: usize,
        split: impl Fn((usize, usize)) -> (usize, usize),
    ) -> RowsOf<usize> {
        let mut out = vec![Vec::new(); no];
        for (r, &ij) in self.at.iter().enumerate() {
            let (of, other) = split(ij);
            out[of].push((other, r));
        }
        out
    }

    /// [`Tile::rows_by`] with that occupied, to write to them.
    fn rows_mut_by<K>(
        &mut self,
        no: usize,
        split: impl Fn((usize, usize)) -> (usize, K),
    ) -> Vec<(usize, Vec<(K, &mut [f64])>)> {
        let mut out: Vec<_> = (0..no).map(|o| (o, Vec::new())).collect();
        for (&ij, row) in self.at.iter().zip(self.x.rows_mut()) {
            let (of, other) = split(ij);
            out[of]
                .1
                .push((other, row.into_slice().expect("a whole row")));
        }
        out
    }
}

/// The integrals of every pair, cut into tiles: block `x` of virtuals by block
/// `y ≥ x`, for the ordered pairs of occupieds that have some there.
pub struct Tiles<'a> {
    source: &'a dyn TileSource,
    blocks: Vec<Vec<usize>>,
    /// [`TileSource::on_blocks`] of every occupied.
    on: Vec<Vec<(usize, OnBlocks)>>,
    no: usize,
    /// The most ordered pairs that get weights.
    gated: usize,
    nv: usize,
    /// Partners of one [`TileSource::row`].
    run: usize,
    /// The first tiles of [`Tiles::pairs_of_blocks`].
    kept: Vec<Tile>,
    /// What is copied for the products of a tile. No bit depends on it.
    copies: Copies,
    charge: Reservation,
}

impl<'a> Tiles<'a> {
    /// Tiles over the `blocks` of [`virtual_blocks`] for `no` occupieds, made for
    /// `run` partners at a time. `gated`: how many ordered pairs get weights at most.
    pub fn new(
        source: &'a dyn TileSource,
        blocks: Vec<Vec<usize>>,
        (no, gated): (usize, usize),
        run: usize,
    ) -> Self {
        assert!(run > 0, "a run has at least one partner");
        let nv = blocks.iter().map(Vec::len).sum();
        let mut block_of = vec![0; nv];
        for (x, block) in blocks.iter().enumerate() {
            block.iter().for_each(|&a| block_of[a] = x);
        }
        let n = blocks.len();
        Self {
            source,
            on: (0..no)
                .map(|k| source.on_blocks((k, no), (&block_of, n)))
                .collect(),
            nv,
            blocks,
            no,
            gated,
            run,
            kept: Vec::new(),
            copies: Copies::All,
            charge: Reservation::inert("local MP2 kept tiles of integrals"),
        }
    }

    /// Give every rank the pairs that any of them has integrals of.
    pub(crate) fn join(&mut self, ranks: &ferric_core::parallel::ParallelContext) {
        let n = self.blocks.len();
        for (k, row) in self.on.iter_mut().enumerate() {
            let mut any = vec![0.0; 2 * n * (self.no - k)];
            for (j, on) in row.iter() {
                let to = &mut any[2 * n * (j - k)..2 * n * (j - k + 1)];
                let on = on.iter().flatten();
                to.iter_mut()
                    .zip(on)
                    .for_each(|(x, &on)| *x = f64::from(u8::from(on)));
            }
            ranks.all_reduce_sum(&mut any);
            let of = |(at, on): (usize, &[f64])| {
                let on = on.chunks(2).map(|x| [x[0] > 0.0, x[1] > 0.0]).collect();
                (k + at, on)
            };
            *row = any.chunks((2 * n).max(1)).enumerate().map(of).collect();
        }
    }

    /// The ordered pairs with integrals on tile `(x, y)`. `J_jk[A, B]`, `k < j`, is the
    /// transpose of `J_kj[B, A]`.
    fn pairs_on(&self, (x, y): (usize, usize)) -> Vec<(usize, usize)> {
        let mut at = Vec::new();
        for (k, row) in self.on.iter().enumerate() {
            for (j, on) in row {
                if on[x][0] && on[y][1] {
                    at.push((k, *j));
                }
                if k != *j && on[y][0] && on[x][1] {
                    at.push((*j, k));
                }
            }
        }
        at.sort_unstable();
        at
    }

    /// The largest width of a block.
    pub fn block(&self) -> usize {
        widest(&self.blocks)
    }

    /// The number of occupieds.
    pub fn occupieds(&self) -> usize {
        self.no
    }

    /// The number of tiles.
    pub fn n_tiles(&self) -> usize {
        self.blocks.len() * (self.blocks.len() + 1) / 2
    }

    /// The number of tiles [`Tiles::square`] does not make again.
    pub fn n_kept(&self) -> usize {
        self.kept.len()
    }

    /// The tiles `(x, y)`, `x ≤ y`, in their order.
    fn pairs_of_blocks(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let n = self.blocks.len();
        (0..n).flat_map(move |x| (x..n).map(move |y| (x, y)))
    }

    /// Bytes of tile `(x, y)`.
    fn bytes_of(&self, (x, y): (usize, usize)) -> usize {
        8 * self.pairs_on((x, y)).len() * self.blocks[x].len() * self.blocks[y].len()
    }

    /// How many tiles, from the first one, take at most `room` bytes, and how many
    /// bytes that is.
    pub fn that_fit(&self, room: usize) -> (usize, usize) {
        let mut held = 0;
        let fit = self
            .pairs_of_blocks()
            .map(|t| self.bytes_of(t))
            .take_while(|bytes| {
                let fits = held + bytes <= room;
                held += if fits { *bytes } else { 0 };
                fits
            })
            .count();
        (fit, held)
    }

    /// The runs of partners of occupied `k`, itself the first.
    pub fn runs(&self, k: usize) -> impl Iterator<Item = Range<usize>> + use<> {
        let (no, run) = (self.no, self.run);
        (k..no).step_by(run).map(move |j| j..(j + run).min(no))
    }

    /// The run of [`Tiles::runs`] with the pair `(k, j)`.
    pub fn run_of(&self, (k, j): (usize, usize)) -> Range<usize> {
        let first = k + (j - k) / self.run * self.run;
        first..(first + self.run).min(self.no)
    }

    /// From now on copy only what is not in memory for the products of a tile: slower, in
    /// less memory.
    pub(crate) fn copy_only_off_memory(&mut self) {
        self.copies = Copies::OffMemory;
    }

    /// Bytes of a tile, its couplings and the copies behind it.
    fn tile_and_copies(&self) -> usize {
        let block = self.block();
        let most = self.pairs_of_blocks().map(|t| self.bytes_of(t)).max();
        let couplings = 8 * self.gated * block * block;
        most.unwrap_or(0) + couplings + self.source.gathered_bytes(self.no, 2 * block, self.copies)
    }

    /// The rows or couplings made at once for a tile, and their bytes.
    fn rows_at_once(&self) -> (WorkerWidth, usize) {
        let block = self.block();
        // a worker makes a row, or gathers and multiplies the blocks of one occupied, its
        // part of the Fock matrix among them ([`rows_of_couplings`])
        let couplings = 2 * 8 * self.no * block * block;
        let row = self.source.row_bytes(self.run, block).max(couplings);
        let row = WorkerWidth::beside(row, 0, usize::MAX);
        let bytes = row.bytes_at(row.live_workers("local MP2 tile", self.no));
        (row, bytes)
    }

    /// Bytes held while a tile is made and its couplings are.
    pub(crate) fn made_bytes(&self) -> usize {
        self.tile_and_copies() + self.rows_at_once().1
    }

    /// Bytes of a tile and its couplings, and of the rows made at once for it.
    fn charge_one(&self) -> (Reservation, Reservation) {
        let (row, bytes) = self.rows_at_once();
        let what = "local MP2 integral products of a tile";
        (
            soft_charge(
                "local MP2 tile of the occupied gate",
                self.tile_and_copies(),
            ),
            noted(what, bytes, row.charge_soft(what, self.no)),
        )
    }

    /// Tile `(x, y)`: `J_kj[A, B]` of its pairs, one task per occupied. `J_kj` with `j < k`
    /// is the transpose of `J_jk`.
    fn make(&self, (x, y): (usize, usize)) -> Result<Tile, FerricError> {
        let (a, b) = (self.blocks[x].as_slice(), self.blocks[y].as_slice());
        let every: Vec<usize> = (0..self.no).collect();
        let both = if x == y { a.to_vec() } else { [a, b].concat() };
        let near = self.source.gathered((&every, &every), &both, self.copies)?;
        let source = near.as_deref().unwrap_or(self.source);
        let mut out = Tile::zeros(self.pairs_on((x, y)), (a.len(), b.len()));
        // those that one product gives: the pairs and the mirrored ones of its first occupied
        let rows = out.rows_mut_by(self.no, |(k, j)| (k.min(j), (k.max(j), k > j)));
        Exec::kernel().try_tiles_into(rows, |(k, mut rows): (usize, Vec<_>)| {
            let mut fill = |run: &Range<usize>, mirrored: bool, on: (&[usize], &[usize])| {
                let here = |((j, m), _): &&mut ((usize, bool), &mut [f64])| {
                    run.contains(j) && (x == y || *m == mirrored)
                };
                let mut rows = rows.iter_mut().filter(here).peekable();
                if rows.peek().is_none() {
                    return Ok(());
                }
                let made = source.row(k, run.clone(), on)?;
                let n = on.1.len();
                for ((j, mirrored), to) in rows {
                    let at = (*j - run.start) * n;
                    let from = made.slice(s![.., at..at + n]);
                    let from = if *mirrored {
                        from.reversed_axes()
                    } else {
                        from
                    };
                    to.iter_mut().zip(from).for_each(|(to, &x)| *to = x);
                }
                Ok::<(), FerricError>(())
            };
            self.runs(k).try_for_each(|run| {
                fill(&run, false, (a, b))?;
                if x == y {
                    Ok(())
                } else {
                    fill(&run, true, (b, a))
                }
            })
        })?;
        Ok(out)
    }

    /// Drop the kept tiles and their charge; [`Tiles::square`] makes them again.
    pub fn release(&mut self) {
        self.kept = Vec::new();
        self.charge = Reservation::inert("local MP2 kept tiles of integrals");
    }

    /// Bytes of the kept tiles.
    pub fn kept_bytes(&self) -> usize {
        self.kept.iter().map(Tile::bytes).sum()
    }

    /// The virtuals of every block with any of `on`, which [`Tiles::square`] reads for
    /// them: whole blocks, so that its products are those of the kept tiles.
    pub(crate) fn whole_blocks(&self, on: &[usize]) -> Vec<usize> {
        let mut read = vec![false; self.nv];
        on.iter().for_each(|&a| read[a] = true);
        let whole = |b: &&Vec<usize>| b.iter().any(|&a| read[a]);
        self.blocks
            .iter()
            .filter(whole)
            .flatten()
            .copied()
            .collect()
    }

    /// `J_kj` on the virtuals `on` (ascending) for the `partners` `j`, one of
    /// [`Tiles::runs`] of `k` or, where the source makes the integrals of a partner
    /// whatever others there are, a part of one, side by side: `(|on|, |partners|·|on|)`. `J_kk` is
    /// symmetric to the bit.
    pub fn square(
        &self,
        k: usize,
        partners: Range<usize>,
        on: &[usize],
    ) -> Result<Array2<f64>, FerricError> {
        let n = on.len();
        let mut at = vec![usize::MAX; self.nv];
        on.iter().enumerate().for_each(|(r, &a)| at[a] = r);
        let read = |block: &[usize]| block.iter().any(|&a| at[a] != usize::MAX);
        let on_block: Vec<bool> = self.blocks.iter().map(|b| read(b)).collect();
        let later: Vec<usize> = partners.clone().collect();
        let virtuals = self.whole_blocks(on);
        let near = match self.kept.len() < self.n_tiles() {
            true => self
                .source
                .gathered((&[k], &later), &virtuals, Copies::OffMemory)?,
            false => None,
        };
        let source = near.as_deref().unwrap_or(self.source);
        let mut out = Array2::<f64>::zeros((n, partners.len() * n));
        for (t, (x, y)) in self.pairs_of_blocks().enumerate() {
            if !(on_block[x] && on_block[y]) {
                continue;
            }
            let (a, b) = (self.blocks[x].as_slice(), self.blocks[y].as_slice());
            let (na, nb) = (a.len(), b.len());
            let row = |on| source.row(k, partners.clone(), on);
            let none = || Array2::<f64>::zeros((0, 0));
            let (up, low) = match self.kept.get(t) {
                Some(_) => (none(), none()),
                None if x == y => (row((a, b))?, none()),
                None => (row((a, b))?, row((b, a))?),
            };
            for (w, j) in partners.clone().enumerate() {
                let to = (at.as_slice(), w * n);
                let (upper, lower) = match self.kept.get(t) {
                    Some(tile) => (
                        tile.pair((k, j)),
                        tile.pair((j, k)).map(ArrayView2::reversed_axes),
                    ),
                    None => (
                        Some(up.slice(s![.., w * nb..(w + 1) * nb])),
                        (x != y).then(|| low.slice(s![.., w * na..(w + 1) * na])),
                    ),
                };
                if let Some(upper) = upper {
                    scatter(upper, (a, b), to, &mut out);
                    if x != y && j == k {
                        scatter(upper.reversed_axes(), (b, a), to, &mut out);
                    }
                }
                if let Some(lower) = lower.filter(|_| x != y && j != k) {
                    scatter(lower, (b, a), to, &mut out);
                }
            }
        }
        if partners.start == k {
            mirror_lower(&mut out);
        }
        Ok(out)
    }
}

/// Copy the upper triangle of the leading square of `x` to the lower one.
pub(crate) fn mirror_lower(x: &mut Array2<f64>) {
    for a in 0..x.nrows() {
        for b in 0..a {
            x[(a, b)] = x[(b, a)];
        }
    }
}

/// `out[(at[a[r]], first + at[b[c]])] = x[(r, c)]` where `at` has both.
fn scatter(
    x: ArrayView2<'_, f64>,
    (a, b): (&[usize], &[usize]),
    (at, first): (&[usize], usize),
    out: &mut Array2<f64>,
) {
    for (x, &a) in x.rows().into_iter().zip(a) {
        if at[a] == usize::MAX {
            continue;
        }
        let mut out = out.row_mut(at[a]);
        for (&x, &b) in x.iter().zip(b) {
            if at[b] != usize::MAX {
                out[first + at[b]] = x;
            }
        }
    }
}

/// What the weights are made of besides the integrals.
pub struct GateInput<'a> {
    pub f_oo: &'a Array2<f64>,
    /// The diagonals of the two Fock blocks.
    pub energies: (&'a [f64], &'a [f64]),
    pub near: &'a NearLevels,
    /// A smooth cutoff.
    pub cut: Cutoff,
    /// κ of the gate ([`crate::ragged::occupied_kappa`]).
    pub kappa: f64,
    /// The pairs `i ≤ j` that get weights. The sums over `k` run over every
    /// occupied, whether its pairs are among these or not.
    pub pairs: &'a [(usize, usize)],
    /// The factor of each virtual (columns) with each occupied: `J_kj[a, b]` enters
    /// the sums times `h_a h_b`, `h_a = 1 − (1 − s_ka)(1 − s_ja)`. `None`: all 1.
    pub reach: Option<&'a Array2<f64>>,
    /// The ranks that each make a part of the integrals: their tiles are added.
    pub ranks: Option<ferric_core::parallel::ParallelContext>,
}

/// The nonzero weights of one pair.
#[derive(Debug, Clone, Default, PartialEq)]
struct PairWeights {
    /// `a·nv + b` with `a ≤ b`: the weight of `[a, b]` and of `[b, a]`.
    at: Vec<u32>,
    w: Vec<f64>,
}

impl PairWeights {
    fn bytes(&self) -> usize {
        4 * self.at.capacity() + 8 * self.w.capacity()
    }
}

/// The nonzero weights of the occupied gate of every pair.
#[derive(Debug)]
pub struct OccupiedWeights {
    no: usize,
    nv: usize,
    /// For `i·no + j`, `i ≤ j`, the entry of `of_pair`; `u32::MAX` for none.
    number: Vec<u32>,
    of_pair: Vec<PairWeights>,
    /// The most bytes they took while they were made.
    made: usize,
    _charge: Reservation,
}

/// Bytes of one tile of blocks up to `block` virtuals beside its source: the
/// integrals and the couplings of up to `pairs` ordered pairs.
fn tile_bytes(pairs: usize, block: usize) -> usize {
    (2 * 8 * block * block).saturating_mul(pairs)
}

/// The virtuals in blocks of whole near-level groups. The width is the largest of
/// 64, 32, … 1 at which one tile of `pairs` ordered pairs and `source(width)` bytes stay
/// within `cap`; a larger group makes its block larger.
pub fn virtual_blocks(
    near: &NearLevels,
    (pairs, nv): (usize, usize),
    source: impl Fn(usize) -> usize,
    cap: usize,
) -> Vec<Vec<usize>> {
    let groups = near.groups(nv);
    let mut width = LARGEST_BLOCK;
    loop {
        let blocks = packed(&groups, width);
        let most = widest(&blocks);
        if width == 1 || tile_bytes(pairs, most).saturating_add(source(most)) <= cap {
            return blocks;
        }
        width /= 2;
    }
}

/// `groups` joined in order to blocks of at most `width`, each ascending.
fn packed(groups: &[Vec<usize>], width: usize) -> Vec<Vec<usize>> {
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for group in groups {
        match blocks.last_mut() {
            Some(last) if last.len() + group.len() <= width => last.extend(group),
            _ => blocks.push(group.clone()),
        }
    }
    blocks.iter_mut().for_each(|b| b.sort_unstable());
    blocks
}

pub(crate) fn widest(blocks: &[Vec<usize>]) -> usize {
    blocks.iter().map(Vec::len).max().unwrap_or(0)
}

/// The factor of virtual `a` in the pair `(i, j)` from those of each occupied: whole
/// where it is whole for either.
pub(crate) fn reach_of(s: &Array2<f64>, (i, j): (usize, usize), a: usize) -> f64 {
    match (s[(i, a)], s[(j, a)]) {
        (x, y) if x == 1.0 || y == 1.0 => 1.0,
        (x, y) => 1.0 - (1.0 - x) * (1.0 - y),
    }
}

/// Multiply the tile `g` of the blocks `a` and `b` by the factors of [`GateInput::reach`].
fn fade(g: &mut Tile, s: &Array2<f64>, (a, b): (&[usize], &[usize])) {
    let rows: Vec<_> = g.rows_mut_by(s.nrows(), |kj| (kj.0, kj));
    Exec::kernel().tiles_into(
        rows,
        |(_, rows): (usize, Vec<((usize, usize), &mut [f64])>)| {
            for (kj, pair) in rows {
                let of =
                    |x: &[usize]| -> Vec<f64> { x.iter().map(|&a| reach_of(s, kj, a)).collect() };
                let (h_a, h_b) = (of(a), of(b));
                if h_a.iter().chain(&h_b).all(|&h| h == 1.0) {
                    continue;
                }
                for (row, h_a) in pair.chunks_mut(b.len()).zip(&h_a) {
                    row.iter_mut()
                        .zip(&h_b)
                        .for_each(|(x, h_b)| *x *= h_a * h_b);
                }
            }
        },
    );
}

/// The largest size of an element of every row.
fn largest_of_rows(x: &Array2<f64>) -> Vec<f64> {
    const ROWS: usize = 64;
    let mut out = vec![0.0; x.nrows()];
    let jobs = x.axis_chunks_iter(Axis(0), ROWS).zip(out.chunks_mut(ROWS));
    let of = |(x, out): (ArrayView2<'_, f64>, &mut [f64])| {
        for (x, out) in x.rows().into_iter().zip(out) {
            *out = x.iter().fold(0.0, |m, x| x.abs().max(m));
        }
    };
    Exec::kernel().tiles_into(jobs.collect(), of);
    out
}

/// How many rows of the couplings of one occupied are made at once on `square` elements a
/// pair: as many as take, with the integrals they are made from and their part of the Fock
/// matrix, no more than the integrals and the couplings of `no` partners.
fn rows_of_couplings(no: usize, square: usize) -> usize {
    (no * square / (square + no)).max(1)
}

/// `F J + J F` of the integrals `g` of a tile for the ordered pairs `needed`. `f`: the
/// couplings without their diagonal.
fn couplings_of_tile(f: &Array2<f64>, g: &Tile, needed: Vec<(usize, usize)>) -> Tile {
    let no = f.nrows();
    let mut n = Tile::zeros(needed, (g.x.ncols() / g.nb, g.nb));
    // J F shares the first occupied of J_ik, F J the second one of J_kj
    for first in [true, false] {
        let split = |(p, q)| if first { (p, q) } else { (q, p) };
        let read = g.rows_by(no, split);
        let rows = n.rows_mut_by(no, split);
        let of = |(o, mut rows): (usize, Vec<(usize, &mut [f64])>)| {
            let (k, at): (Vec<usize>, Vec<usize>) = read[o].iter().copied().unzip();
            if k.is_empty() || rows.is_empty() {
                return;
            }
            let read = g.x.select(Axis(0), &at);
            for rows in rows.chunks_mut(rows_of_couplings(no, g.x.ncols())) {
                // F_oo is symmetric up to rounding only: J F reads its columns
                let f = Array2::from_shape_fn((rows.len(), k.len()), |(r, c)| match first {
                    true => f[(k[c], rows[r].0)],
                    false => f[(rows[r].0, k[c])],
                });
                let made = f.dot(&read);
                for ((_, to), made) in rows.iter_mut().zip(made.rows()) {
                    to.iter_mut().zip(made).for_each(|(to, x)| *to += x);
                }
            }
        };
        Exec::kernel().tiles_into(rows, of);
    }
    n
}

impl GateInput<'_> {
    /// The nonzero weights of the occupied gate of [`GateInput::pairs`]. The first
    /// `keep` of the `tiles` stay in them; they are charged by then or none is kept.
    ///
    /// The bytes of a tile are charged to the pool if it has them. If not, the
    /// run goes on and says so: the widths do not follow the memory, since the
    /// weights would then follow it in their last digits.
    pub fn weights(
        &self,
        tiles: &mut Tiles<'_>,
        keep: usize,
    ) -> Result<OccupiedWeights, FerricError> {
        let (no, nv) = (self.energies.0.len(), self.energies.1.len());
        assert!(self.kappa > 0.0, "occupied gate: kappa must be positive");
        assert!(nv < 1 << 16, "occupied gate: more than 65535 virtuals");
        let mut f = self.f_oo.clone();
        f.diag_mut().fill(0.0);
        let mut number = vec![u32::MAX; no * no];
        for (p, &(i, j)) in self.pairs.iter().enumerate() {
            debug_assert!(i <= j, "pairs are listed with i <= j");
            number[i * no + j] = p as u32;
        }
        let mut of_pair = vec![PairWeights::default(); self.pairs.len()];
        let mut made = 0;
        let tile = tiles.charge_one();
        let order: Vec<(usize, usize)> = tiles.pairs_of_blocks().collect();
        for (t, &(x, y)) in order.iter().enumerate() {
            let mut g = self.over_ranks(tiles.make((x, y)))?;
            let (a, b) = (&tiles.blocks[x], &tiles.blocks[y]);
            // a tile that stays is kept as it is, beside the faded one and its couplings
            let whole = (t < keep && self.reach.is_some()).then(|| g.clone());
            if let Some(s) = self.reach {
                fade(&mut g, s, (a, b));
            }
            let needed = self.needed(&f, &g, (a, b));
            let n = couplings_of_tile(&f, &g, needed);
            if t < keep {
                tiles.kept.push(whole.unwrap_or(g));
            } else {
                drop(g);
            }
            self.collect(&n, (a, b), x == y, &mut of_pair);
            made = made.max(of_pair.iter().map(PairWeights::bytes).sum());
        }
        drop(tile);
        let held = of_pair.iter().map(|p| 12 * p.at.len()).sum();
        of_pair.iter_mut().for_each(|p| {
            p.at.shrink_to_fit();
            p.w.shrink_to_fit();
        });
        Ok(OccupiedWeights {
            no,
            nv,
            number,
            of_pair,
            made,
            _charge: soft_charge("local MP2 weights of the occupied gate", held),
        })
    }

    /// A tile with the parts of all ranks, which have the same pairs on it.
    fn over_ranks(&self, g: Result<Tile, FerricError>) -> Result<Tile, FerricError> {
        let Some(c) = self.ranks else { return g };
        let mut g = crate::mpi_rimp2::agree_as(&c, "local MP2", "a tile of the occupied gate", g)?;
        c.all_reduce_sum(
            g.x.as_slice_mut()
                .expect("a tile is one array in standard layout"),
        );
        Ok(g)
    }

    /// The ordered pairs whose weights need the couplings on a tile, each with its mirror.
    /// Element `[a, b]` of `F J + J F` is at most `|F| m + m |F|`, with `m` the largest
    /// elements of the `J_kj` on the tile. Where that over the smallest denominator is
    /// below the floor of the cutoff, no weight of the pair or of its mirror is above 0,
    /// averaged over near levels or not.
    fn needed(
        &self,
        f: &Array2<f64>,
        g: &Tile,
        (a, b): (&[usize], &[usize]),
    ) -> Vec<(usize, usize)> {
        let (fo, fv) = self.energies;
        let m = largest_of_rows(&g.x);
        let of_first = g.rows_by(fo.len(), |(i, k)| (i, k));
        let of_second = g.rows_by(fo.len(), |(k, j)| (j, k));
        let lowest = |of: &[usize]| of.iter().map(|&a| fv[a]).fold(f64::INFINITY, f64::min);
        let gap = lowest(a) + lowest(b);
        // the slack covers the rounding of both sides
        let floor = self.cut.floor() * self.kappa * (1.0 - 1e-9);
        let small = |i: usize, j: usize| {
            let fj = of_second[j].iter().map(|&(k, r)| f[(i, k)].abs() * m[r]);
            let jf = of_first[i].iter().map(|&(k, r)| m[r] * f[(k, j)].abs());
            fj.chain(jf).sum::<f64>() < floor * (gap - fo[i] - fo[j])
        };
        let any = |&&(i, j): &&(usize, usize)| !(small(i, j) && small(j, i));
        let here = self.pairs.iter().filter(any);
        let mut out: Vec<_> = here.flat_map(|&(i, j)| [(i, j), (j, i)]).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Add the nonzero weights of the tile of couplings `n` to those of each pair.
    fn collect(
        &self,
        n: &Tile,
        tile: (&[usize], &[usize]),
        diagonal: bool,
        of_pair: &mut [PairWeights],
    ) {
        const PAIRS: usize = 16;
        let jobs = self
            .pairs
            .chunks(PAIRS)
            .zip(of_pair.chunks_mut(PAIRS))
            .collect::<Vec<_>>();
        Exec::kernel().tiles_into(
            jobs,
            |(pairs, out): (&[(usize, usize)], &mut [PairWeights])| {
                for (&(i, j), out) in pairs.iter().zip(out) {
                    if let (Some(n), Some(mirror)) = (n.pair((i, j)), n.pair((j, i))) {
                        self.pair_on_tile((n, mirror), (i, j), tile, diagonal, out);
                    }
                }
            },
        );
    }

    /// The nonzero weights of one pair on one tile from its couplings and those of its
    /// mirror. `diagonal`: `a` and `b` are the same block.
    fn pair_on_tile(
        &self,
        (n, mirror): (ArrayView2<'_, f64>, ArrayView2<'_, f64>),
        (i, j): (usize, usize),
        (a, b): (&[usize], &[usize]),
        diagonal: bool,
        out: &mut PairWeights,
    ) {
        let (fo, fv) = self.energies;
        let nv = fv.len() as u32;
        // n_ij[b, a] = n_ji[a, b], and that is on this tile too
        let gate = |n: ArrayView2<'_, f64>| {
            let o = Array2::from_shape_fn((a.len(), b.len()), |(r, c)| {
                n[(r, c)] / ((fv[a[r]] + fv[b[c]] - fo[i] - fo[j]) * self.kappa)
            });
            self.near.average_block(&o, (a, b))
        };
        let (o, swapped) = (gate(n), gate(mirror));
        for ((r, c), &x) in o.indexed_iter() {
            if diagonal && r > c {
                continue;
            }
            let w = self.cut.weight(x, swapped[(r, c)]);
            if w > 0.0 {
                let (p, q) = (a[r].min(b[c]) as u32, a[r].max(b[c]) as u32);
                out.at.push(p * nv + q);
                out.w.push(w);
            }
        }
    }
}

/// `charge`, with a note that its `bytes` are held without room if it is inert.
fn noted(label: &str, bytes: usize, charge: Reservation) -> Reservation {
    if charge.is_inert() && ferric_core::memory::pool::global().is_some() {
        eprintln!(
            "{label}: the memory budget has no room for its {:.3} GB; the run goes on (same \
             energy)",
            bytes as f64 / 1e9
        );
    }
    charge
}

/// `bytes` from the pool, or a note that they are held without room.
fn soft_charge(label: &str, bytes: usize) -> Reservation {
    noted(
        label,
        bytes,
        ferric_mo::ov_store::charge_mo_side_soft(label, bytes),
    )
}

/// How many tiles stay: those that take at most half of what `budget` leaves
/// beside `resident` bytes, since the blocks of the pairs grow beside them, and no more
/// than leaves room to make the others. None
/// when `[memory] storage` asks for tensors out of memory, or when the pool does
/// not hold them. Printed and recorded; `tiles` then has their charge.
pub(crate) fn kept_within(
    tiles: &mut Tiles<'_>,
    resident: usize,
    budget: BudgetResolution,
) -> Result<usize, FerricError> {
    use ferric_tensors::store::StoragePolicy;
    let room = match crate::local_memory::local_storage_policy()? {
        StoragePolicy::Disk | StoragePolicy::Recompute => 0,
        StoragePolicy::Memory | StoragePolicy::Auto => {
            let left = budget.bytes.saturating_sub(resident);
            (left / 2).min(left.saturating_sub(tiles.made_bytes()))
        }
    };
    let (mut keep, bytes) = tiles.that_fit(room);
    if keep > 0 {
        tiles.charge = soft_charge("local MP2 kept tiles of integrals", bytes);
        if tiles.charge.is_inert() && ferric_core::memory::pool::global().is_some() {
            keep = 0;
        }
    }
    let chosen = format!(
        "{keep} of {} tiles of integrals kept, the others made twice (blocks of up to {} virtuals)",
        tiles.n_tiles(),
        tiles.block()
    );
    eprintln!("local MP2 occupied gate: {chosen}");
    ferric_core::memory::choices::record("lmp2-gate-tiles", chosen, budget);
    Ok(keep)
}

impl OccupiedWeights {
    /// The weights of pair `(i, j)`, `i ≤ j`, on the square of the virtuals `cand`
    /// (ascending).
    pub fn on(&self, (i, j): (usize, usize), cand: &[usize]) -> Array2<f64> {
        let mut w = Array2::<f64>::zeros((cand.len(), cand.len()));
        let Some(of) = self.of_pair.get(self.number[i * self.no + j] as usize) else {
            return w;
        };
        let mut position = vec![usize::MAX; self.nv];
        for (r, &a) in cand.iter().enumerate() {
            position[a] = r;
        }
        for (&at, &x) in of.at.iter().zip(&of.w) {
            let at = at as usize;
            let (r, c) = (position[at / self.nv], position[at % self.nv]);
            if r != usize::MAX && c != usize::MAX {
                w[(r, c)] = x;
                w[(c, r)] = x;
            }
        }
        w
    }

    /// The virtuals with a nonzero weight in pair `(i, j)`, `i ≤ j`, ascending.
    pub fn virtuals(&self, (i, j): (usize, usize)) -> Vec<usize> {
        let mut any = vec![false; self.nv];
        if let Some(of) = self.of_pair.get(self.number[i * self.no + j] as usize) {
            for &at in &of.at {
                any[at as usize / self.nv] = true;
                any[at as usize % self.nv] = true;
            }
        }
        (0..self.nv).filter(|&a| any[a]).collect()
    }

    /// Bytes of all weights.
    pub fn bytes(&self) -> usize {
        self.of_pair.iter().map(PairWeights::bytes).sum()
    }

    /// The most bytes held while the weights were made from `tiles`: those that stayed,
    /// one more with what makes it, and the weights.
    pub fn peak_bytes(&self, tiles: &Tiles<'_>) -> usize {
        tiles.kept_bytes() + tiles.made_bytes() + self.made
    }

    /// Drop the weights of pair `(i, j)`, `i ≤ j`, which are then 0.
    pub(crate) fn forget(&mut self, (i, j): (usize, usize)) {
        if let Some(of) = self.of_pair.get_mut(self.number[i * self.no + j] as usize) {
            *of = PairWeights::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ragged::{occupied_couplings, occupied_gate};

    const NO: usize = 5;
    const NV: usize = 11;

    struct Case {
        b: Array2<f64>,
        f_oo: Array2<f64>,
        fo: Vec<f64>,
        fv: Vec<f64>,
        near: NearLevels,
        pairs: Vec<(usize, usize)>,
        cut: Cutoff,
    }

    fn case() -> Case {
        let b = Array2::from_shape_fn((17, NO * NV), |(p, x)| {
            // sizes over three decades, so that weights of 0, 1 and between occur
            let size = 10f64.powf(-1.5 * ((x % NV) as f64 / NV as f64) - 0.7);
            size * ((7 * p + 3 * x + p * x) as f64).sin()
        });
        // not symmetric to the last digits, as a computed Fock matrix
        let f_oo = Array2::from_shape_fn((NO, NO), |(i, k)| match i == k {
            true => -1.0 + 0.1 * i as f64,
            false => 0.2 / (1.0 + i as f64 + k as f64) + 1e-16 * i as f64,
        });
        let fv: Vec<f64> = [0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 1.02, 1.3, 1.0, 1.05, 1.5].to_vec();
        let near = NearLevels::new(&[0, 0, 0, 1, 1, 1], &fv);
        assert!(!near.is_trivial());
        Case {
            fo: f_oo.diag().to_vec(),
            b,
            f_oo,
            fv,
            near,
            pairs: (0..NO)
                .flat_map(|i| (i..NO).map(move |j| (i, j)))
                .filter(|&p| p != (1, 3))
                .collect(),
            cut: Cutoff {
                eps: 2e-2,
                ratio: 2.0,
            },
        }
    }

    impl Case {
        fn input(&self) -> GateInput<'_> {
            GateInput {
                f_oo: &self.f_oo,
                energies: (&self.fo, &self.fv),
                near: &self.near,
                cut: self.cut,
                kappa: 0.8,
                pairs: &self.pairs,
                reach: None,
                ranks: None,
            }
        }

        fn weights(&self, width: usize) -> OccupiedWeights {
            let source = FactorTiles {
                b: self.b.view(),
                nv: NV,
                scale: 2.0,
            };
            let blocks = packed(&self.near.groups(NV), width);
            let mut tiles = Tiles::new(&source, blocks, (NO, NO * NO), 2);
            self.input().weights(&mut tiles, 0).unwrap()
        }

        /// The weights pair by pair, from the numerator over all blocks.
        fn by_pair(&self, ij: (usize, usize)) -> Array2<f64> {
            let j = self.b.t().dot(&self.b) * 2.0;
            let block =
                |k: usize, l: usize| j.slice(s![k * NV..(k + 1) * NV, l * NV..(l + 1) * NV]);
            let all: Vec<usize> = (0..NV).collect();
            let n = occupied_couplings(&self.f_oo, ij, block);
            let e = (self.fo[ij.0], self.fo[ij.1]);
            let o = self
                .near
                .average(&occupied_gate(n, &all, e, &self.fv, 0.8), &all);
            self.cut.weights(&[&o])
        }
    }

    fn off(x: &Array2<f64>, y: &Array2<f64>) -> f64 {
        (x - y).iter().fold(0.0, |m, d| m.max(d.abs()))
    }

    /// The tiles give the weights of the pair-by-pair gate at every block width.
    #[test]
    fn tiles_give_the_weights_of_the_pair_by_pair_gate() {
        let c = case();
        let all: Vec<usize> = (0..NV).collect();
        let (mut whole, mut between, mut none) = (0, 0, 0);
        for width in [1, 3, 64] {
            let got = c.weights(width);
            for &ij in &c.pairs {
                let want = c.by_pair(ij);
                let w = got.on(ij, &all);
                assert!(off(&w, &want) < 1e-12, "width {width}, {ij:?}");
                assert_eq!(w, w.t(), "{ij:?}");
                whole += want.iter().filter(|&&w| w == 1.0).count();
                none += want.iter().filter(|&&w| w == 0.0).count();
                between += want.iter().filter(|&&w| w > 0.0 && w < 1.0).count();
            }
        }
        assert!(
            whole > 0 && between > 0 && none > 0,
            "{whole} {between} {none}"
        );
    }

    /// Integrals that are zero off a few blocks for some pairs, and whether that is told.
    struct Holes<'a> {
        full: FactorTiles<'a>,
        told: bool,
    }

    impl Holes<'_> {
        /// Pairs far apart have no rows, or no columns, on the last virtuals.
        fn zero(k: usize, j: usize, (a, b): (usize, usize)) -> bool {
            let far = |a: usize| a >= 6;
            (j - k > 1 && (far(a) || far(b))) || (j - k == 1 && far(b)) || j - k > 3
        }
    }

    impl TileSource for Holes<'_> {
        fn row(
            &self,
            k: usize,
            partners: Range<usize>,
            on: (&[usize], &[usize]),
        ) -> Result<Array2<f64>, FerricError> {
            let mut x = self.full.row(k, partners.clone(), on)?;
            let n = on.1.len();
            for ((r, c), x) in x.indexed_iter_mut() {
                if Self::zero(k, partners.start + c / n, (on.0[r], on.1[c % n])) {
                    *x = 0.0;
                }
            }
            Ok(x)
        }

        fn on_blocks(
            &self,
            (k, no): (usize, usize),
            of: (&[usize], usize),
        ) -> Vec<(usize, OnBlocks)> {
            if !self.told {
                return self.full.on_blocks((k, no), of);
            }
            let all: Vec<usize> = (0..NV).collect();
            let with = |j: usize| {
                let some = |a: usize, b: usize| !Self::zero(k, j, (a, b));
                let rows = all.iter().filter(|&&a| all.iter().any(|&b| some(a, b)));
                let cols = all.iter().filter(|&&b| all.iter().any(|&a| some(a, b)));
                (j, on_blocks((rows, cols), of))
            };
            let any = |(_, on): &(usize, OnBlocks)| on.iter().flatten().any(|&x| x);
            (k..no).map(with).filter(any).collect()
        }

        fn row_bytes(&self, partners: usize, block: usize) -> usize {
            self.full.row_bytes(partners, block)
        }
    }

    /// Tiles that store only the pairs with integrals on them give the weights and the
    /// squares of tiles that store every pair, zeros and all, in fewer bytes.
    #[test]
    fn sparse_tiles_give_the_weights_of_dense_ones() {
        let c = case();
        let all: Vec<usize> = (0..NV).collect();
        let run = |told| {
            let full = FactorTiles {
                b: c.b.view(),
                nv: NV,
                scale: 2.0,
            };
            let source = Holes { full, told };
            let blocks = packed(&c.near.groups(NV), 3);
            let mut tiles = Tiles::new(&source, blocks, (NO, NO * NO), 2);
            let n = tiles.n_tiles();
            let w = c.input().weights(&mut tiles, n).unwrap();
            let of = |&ij: &(usize, usize)| w.on(ij, &all);
            let w: Vec<Array2<f64>> = c.pairs.iter().map(of).collect();
            let runs: Vec<_> = (0..NO)
                .flat_map(|k| tiles.runs(k).map(move |r| (k, r)))
                .map(|(k, r)| tiles.square(k, r, &all).unwrap())
                .collect();
            (w, runs, tiles.kept_bytes())
        };
        let ((w, x, few), (dense_w, dense_x, many)) = (run(true), run(false));
        assert_eq!(x, dense_x);
        for (w, dense) in w.iter().zip(&dense_w) {
            assert!(off(w, dense) < 1e-14);
        }
        assert!(
            w.iter().flatten().any(|&w| w > 0.0) && few < many / 4 * 3,
            "{few} {many}"
        );
    }

    /// The squares have the same bits whichever tiles are kept, they are the
    /// integrals, and `J_kk` is symmetric.
    #[test]
    fn kept_and_remade_tiles_give_the_same_bits() {
        let c = case();
        let j = c.b.t().dot(&c.b) * 2.0;
        let source = FactorTiles {
            b: c.b.view(),
            nv: NV,
            scale: 2.0,
        };
        let all: Vec<usize> = (0..NV).collect();
        let squares = |keep: usize| {
            let blocks = packed(&c.near.groups(NV), 3);
            let mut tiles = Tiles::new(&source, blocks, (NO, NO * NO), 2);
            assert!(tiles.n_tiles() > 4);
            let keep = keep.min(tiles.n_tiles());
            c.input().weights(&mut tiles, keep).unwrap();
            assert_eq!(tiles.n_kept(), keep);
            let runs: Vec<_> = (0..NO)
                .flat_map(|k| tiles.runs(k).map(move |r| (k, r)))
                .collect();
            let of = |(k, run): (usize, Range<usize>)| {
                (k, run.clone(), tiles.square(k, run, &all).unwrap())
            };
            runs.into_iter().map(of).collect::<Vec<_>>()
        };
        let none = squares(0);
        for (k, run, g) in &none {
            let cols = run.start * NV..run.end * NV;
            let want = j.slice(s![k * NV..(k + 1) * NV, cols]).to_owned();
            assert!(off(g, &want) < 1e-14);
            if run.start == *k {
                let own = g.slice(s![.., ..NV]);
                assert_eq!(own, own.t());
            }
        }
        assert_eq!(none, squares(4));
        assert_eq!(none, squares(usize::MAX));
    }

    /// Without virtuals there is no tile, and every shape is still right.
    #[test]
    fn no_virtuals_means_no_tiles() {
        let b = Array2::<f64>::zeros((17, 0));
        let source = FactorTiles {
            b: b.view(),
            nv: 0,
            scale: 2.0,
        };
        let c = case();
        let near = NearLevels::new(&[], &[]);
        let blocks = virtual_blocks(&near, (NO * NO, 0), |w| 8 * w, 0);
        let mut tiles = Tiles::new(&source, blocks, (NO, NO * NO), 2);
        assert_eq!((tiles.n_tiles(), tiles.block()), (0, 0));
        assert_eq!(tiles.that_fit(usize::MAX), (0, 0));
        let input = GateInput {
            energies: (&c.fo, &[]),
            near: &near,
            ..c.input()
        };
        let w = input.weights(&mut tiles, 0).unwrap();
        assert_eq!((w.bytes(), w.virtuals((0, 3)).len()), (0, 0));
        assert_eq!(w.on((0, 3), &[]).dim(), (0, 0));
        assert_eq!(tiles.square(0, 0..2, &[]).unwrap().dim(), (0, 0));
    }

    /// The tiles that fit are the first ones, and their bytes are those held.
    #[test]
    fn the_tiles_that_fit_take_no_more_than_the_room() {
        let c = case();
        let source = FactorTiles {
            b: c.b.view(),
            nv: NV,
            scale: 1.0,
        };
        let mut tiles = Tiles::new(&source, packed(&c.near.groups(NV), 3), (NO, NO * NO), 2);
        assert_eq!(tiles.that_fit(0), (0, 0));
        let (all, bytes) = tiles.that_fit(usize::MAX);
        assert_eq!(all, tiles.n_tiles());
        let (keep, held) = tiles.that_fit(bytes - 1);
        assert!(0 < keep && keep < all && held < bytes);
        c.input().weights(&mut tiles, keep).unwrap();
        assert_eq!(held, tiles.kept_bytes());
    }

    /// A pair that is not asked for has no weights, yet its integrals are in the
    /// sums of the others.
    #[test]
    fn a_pair_left_out_still_couples() {
        let mut c = case();
        let all: Vec<usize> = (0..NV).collect();
        assert_eq!(c.weights(4).on((1, 3), &all).sum(), 0.0);
        c.pairs = vec![(0, 3)];
        assert!(off(&c.weights(4).on((0, 3), &all), &c.by_pair((0, 3))) < 1e-12);
    }

    /// The candidates pick rows and columns; their list covers every weight.
    #[test]
    fn candidates_pick_out_of_the_square() {
        let c = case();
        let got = c.weights(4);
        let all: Vec<usize> = (0..NV).collect();
        let ij = (0, 2);
        let few = [1, 4, 6, 9];
        let square = got.on(ij, &all);
        let want = square.select(Axis(0), &few).select(Axis(1), &few);
        assert_eq!(got.on(ij, &few), want);
        let virtuals = got.virtuals(ij);
        for ((a, b), &w) in square.indexed_iter() {
            assert!(w == 0.0 || (virtuals.contains(&a) && virtuals.contains(&b)));
        }
    }

    /// Whole groups stay together, and the width follows the cap down to them.
    #[test]
    fn blocks_hold_whole_groups_within_the_cap() {
        let c = case();
        let blocks = |cap: usize| virtual_blocks(&c.near, (NO * NO, NV), |w| 8 * w, cap);
        let one = blocks(usize::MAX);
        assert_eq!(one.len(), 1);
        let small = blocks(0);
        let largest_group = widest(&c.near.groups(NV));
        assert_eq!(widest(&small), largest_group);
        let cap = tile_bytes(NO * NO, 8) + 64;
        assert!(widest(&blocks(cap)) <= 8);
        for blocks in [one, small] {
            let mut every: Vec<usize> = blocks.concat();
            every.sort_unstable();
            assert_eq!(every, (0..NV).collect::<Vec<_>>());
        }
    }
}
