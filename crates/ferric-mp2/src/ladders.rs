//! hh / pp ladder application on the ragged pair-block pattern — the ladder
//! part of the amplitude-threshold LinLCCD matvec, shared so other ladder
//! members of the local family (a local OP-MP3) reuse it rather than copy it.
//!
//! The pp ladder is applied from half factors `B` with
//! `(ac|bd) = Σ_P B_ac^P B_bd^P`: two matrix products per run of aux functions
//! ([`PP_AUX_CHUNK`]), `Y = B·T` and `R += Y·Bᵀ`, and `(ac|bd)` is never
//! formed.
//!
//! For each OUTPUT pair `(i, j)`:
//!
//! ```text
//! hh: R_ij += Σ_(k,l) (ik|jl) · gather(T_kl)          (coefficients: HoleHole)
//! pp: R_ij[a,b] += Σ_(c,d) (ac|bd) T_ij[c,d]          (source: PpSource)
//! ```
//!
//! Moved verbatim from `ferric_cc::linlccd_amplitude` (ferric-cc depends on
//! ferric-mp2, not the reverse); the per-pair arithmetic order is unchanged,
//! so LinLCCD energies are bit-identical.
//!
//! The output is streamed by pair, so it can be asked for one run of blocks
//! at a time (the PCG with its vectors on disk does). The amplitudes `t` are
//! read at random and stay in memory.

use ferric_core::error::FerricError;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, ArrayView3, ArrayViewMut3, Axis};
use rayon::prelude::*;

use crate::lmp2_direct::{OoGram, PpBatch, PpFitted};
use crate::ragged::{gather_into, PairBlock, PairRef, Ragged};

/// Which source pairs `(k,l)` the hole-hole ladder of each stored pair `(i,j)`
/// reads: the ordered pairs whose pattern has an element `(a,b)` in common
/// with the pattern of `(i,j)`.
///
/// The ladder adds `coeff · T_kl[a,b]` into `R_ij[a,b]` and projects on the
/// pattern of `(i,j)`, and `T_kl` is zero off its own pattern, so no other
/// source changes the result: the list is exact, not a screen. One coefficient
/// per listed entry takes memory that follows the number of kept pairs, where
/// the dense `(no², no²)` matrix of [`OoGram`] does not. At a full pattern
/// every source is listed, once per stored pair.
///
/// The amplitudes the list is applied to must be zero off their patterns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HhSources {
    /// Entries of stored pair `p` are `offsets[p]..offsets[p + 1]`.
    offsets: Vec<usize>,
    /// Positions in [`Ragged::ordered`].
    sources: Vec<u32>,
}

/// The pattern of a stored block, or of its transpose, as one bit row over all
/// virtuals per row of the block, and which virtuals have an element.
struct PatternRows {
    words: usize,
    bits: Vec<u64>,
    rows: Vec<u64>,
}

impl PatternRows {
    fn of(pb: &PairBlock, transposed: bool, words: usize) -> Self {
        let (da, db) = (&pb.da, &pb.db);
        let n = if transposed { db.len() } else { da.len() };
        let mut bits = vec![0u64; n * words];
        let mut rows = vec![0u64; words];
        for (x, _) in pb.pat.iter().enumerate().filter(|&(_, &on)| on) {
            let (mut r, c) = (x / db.len(), x % db.len());
            let (mut a, mut b) = (da[r], db[c]);
            if transposed {
                r = c;
                std::mem::swap(&mut a, &mut b);
            }
            bits[r * words + b / 64] |= 1 << (b % 64);
            rows[a / 64] |= 1 << (a % 64);
        }
        Self { words, bits, rows }
    }

    fn row(&self, r: usize) -> &[u64] {
        &self.bits[r * self.words..(r + 1) * self.words]
    }
}

fn meet(x: &[u64], y: &[u64]) -> bool {
    x.iter().zip(y).any(|(a, b)| a & b != 0)
}

/// The first pass of [`HhSources::of`]: how long the list of each stored pair
/// is, and the pattern rows that say which sources are in it. A caller that
/// admits its memory counts first, admits [`Self::len`] entries and then
/// [`Self::build`]s.
pub struct HhCount {
    stored: Vec<PatternRows>,
    mirrored: Vec<PatternRows>,
    offsets: Vec<usize>,
}

/// Whether the source `src` has an element in common with the output pair
/// `out`, of pattern rows `mine`.
fn reads(
    rg: &Ragged,
    (stored, mirrored): (&[PatternRows], &[PatternRows]),
    (out, mine): (&PairBlock, &PatternRows),
    src: &PairRef,
) -> bool {
    let from = &rg.pairs[src.p];
    let (other, position) = match src.transposed {
        true => (&mirrored[src.p], &from.pos_db),
        false => (&stored[src.p], &from.pos_da),
    };
    meet(&mine.rows, &other.rows)
        && out
            .da
            .iter()
            .enumerate()
            .any(|(r, &a)| position[a] != usize::MAX && meet(mine.row(r), other.row(position[a])))
}

impl HhCount {
    /// Entries of the list, over all stored pairs.
    pub fn len(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0)
    }

    /// Whether nothing is listed.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The list, filled in its own memory: no second copy of it is made.
    /// `rg` is the system that was counted.
    pub fn build(self, rg: &Ragged) -> HhSources {
        let mut list = HhSources {
            sources: vec![0; self.len()],
            offsets: self.offsets,
        };
        let mut runs = Vec::with_capacity(rg.pairs.len());
        let mut rest = &mut list.sources[..];
        for w in list.offsets.windows(2) {
            let (run, tail) = std::mem::take(&mut rest).split_at_mut(w[1] - w[0]);
            runs.push(run);
            rest = tail;
        }
        let ordered = rg.ordered();
        let (stored, mirrored) = (&self.stored, &self.mirrored);
        rg.pairs
            .par_iter()
            .zip(stored)
            .zip(runs)
            .for_each(|((out, mine), run)| {
                let meets =
                    |(_, src): &(usize, &PairRef)| reads(rg, (stored, mirrored), (out, mine), src);
                let listed = ordered.iter().enumerate().filter(meets);
                for (to, (s, _)) in run.iter_mut().zip(listed) {
                    *to = s as u32;
                }
            });
        list
    }
}

impl HhSources {
    /// Bytes [`Self::count`] holds, and [`HhCount`] until it is built, beside
    /// the list itself: the pattern rows of every stored pair and of its
    /// transpose, the offsets and the ordered pairs. From the shapes of `rg`.
    pub fn count_bytes(rg: &Ragged) -> usize {
        let words = rg.f_vv.nrows().div_ceil(64).max(1);
        let word = std::mem::size_of::<u64>();
        let rows: usize = rg
            .pairs
            .iter()
            .map(|pb| pb.da.len() + pb.db.len() + 2)
            .sum();
        let pairs = rg.pairs.len();
        (rows * words * word)
            .saturating_add(2 * pairs * std::mem::size_of::<PatternRows>())
            .saturating_add((pairs + 1) * std::mem::size_of::<usize>())
            .saturating_add(2 * pairs * std::mem::size_of::<PairRef>())
    }

    /// Count the sources of every stored pair of `rg`, without listing them.
    pub fn count(rg: &Ragged) -> HhCount {
        let words = rg.f_vv.nrows().div_ceil(64).max(1);
        let rows_of = |transposed: bool| -> Vec<PatternRows> {
            let of = |pb| PatternRows::of(pb, transposed, words);
            rg.pairs.par_iter().map(of).collect()
        };
        let (stored, mirrored) = (rows_of(false), rows_of(true));
        let ordered = rg.ordered();
        let lengths: Vec<usize> = rg
            .pairs
            .par_iter()
            .zip(&stored)
            .map(|(out, mine)| {
                let meets = |src: &&PairRef| reads(rg, (&stored, &mirrored), (out, mine), src);
                ordered.iter().filter(meets).count()
            })
            .collect();
        let mut offsets = Vec::with_capacity(lengths.len() + 1);
        let mut total = 0;
        offsets.push(total);
        for n in lengths {
            total += n;
            offsets.push(total);
        }
        HhCount {
            stored,
            mirrored,
            offsets,
        }
    }

    /// The sources of every stored pair of `rg`.
    pub fn of(rg: &Ragged) -> Self {
        Self::count(rg).build(rg)
    }

    /// Listed entries, over all stored pairs.
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    /// Whether nothing is listed.
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Bytes of the list.
    pub fn heap_bytes(&self) -> usize {
        std::mem::size_of_val(&self.sources[..]) + std::mem::size_of_val(&self.offsets[..])
    }

    /// The sources of stored pair `p`, as positions in [`Ragged::ordered`].
    pub fn of_pair(&self, p: usize) -> &[u32] {
        &self.sources[self.offsets[p]..self.offsets[p + 1]]
    }

    /// The part of `values`, one per listed entry, that belongs to stored pair
    /// `p`.
    pub fn run<'v>(&self, values: &'v [f64], p: usize) -> &'v [f64] {
        &values[self.offsets[p]..self.offsets[p + 1]]
    }

    /// `values`, one per listed entry, cut into the run of each stored pair.
    ///
    /// # Panics
    ///
    /// `values` is not [`Self::len`] long.
    pub fn per_pair_mut<'v>(&self, mut values: &'v mut [f64]) -> Vec<&'v mut [f64]> {
        assert_eq!(values.len(), self.len(), "one value per listed entry");
        let runs = self.offsets.windows(2).map(|w| {
            let (run, rest) = std::mem::take(&mut values).split_at_mut(w[1] - w[0]);
            values = rest;
            run
        });
        runs.collect()
    }

    /// Bytes one worker of [`Self::gram`] holds.
    pub fn gram_worker_bytes(naux: usize, no: usize) -> usize {
        let columns = naux.saturating_mul(no).saturating_mul(2);
        columns
            .saturating_add(no.saturating_mul(no))
            .saturating_mul(8)
    }

    /// `(ik|jl) = Σ_P B_P,ik B_P,jl` of each listed entry, in the order of the
    /// list. `col_of[i·no + k]` is the column of `b` that holds `(ik|`, or
    /// `usize::MAX` for a column that is zero. One `(no, no)` product per
    /// stored pair, on the workers `budget` (`None` auto-resolves) holds.
    pub fn gram(
        &self,
        rg: &Ragged,
        b: ArrayView2<'_, f64>,
        col_of: &[usize],
        budget: Option<usize>,
    ) -> Vec<f64> {
        let ordered = rg.ordered();
        let no = col_of.len().isqrt();
        let columns = |i: usize| {
            let mut out = Array2::<f64>::zeros((b.nrows(), no));
            for (k, mut to) in out.axis_iter_mut(Axis(1)).enumerate() {
                if col_of[i * no + k] != usize::MAX {
                    to.assign(&b.column(col_of[i * no + k]));
                }
            }
            out
        };
        let mut values = vec![0.0; self.len()];
        let runs = self.per_pair_mut(&mut values);
        let jobs: Vec<_> = runs.into_iter().enumerate().collect();
        let scratch = Self::gram_worker_bytes(b.nrows(), no);
        crate::pair_product::run_within(scratch, budget, jobs, |(p, run)| {
            if run.is_empty() {
                return;
            }
            let pb = &rg.pairs[p];
            let g = columns(pb.i).t().dot(&columns(pb.j));
            for (x, &s) in run.iter_mut().zip(self.of_pair(p)) {
                let src = ordered[s as usize];
                *x = g[(src.i, src.j)];
            }
        });
        values
    }
}

/// The hole-hole coefficients of the ladder.
#[derive(Clone, Copy)]
pub enum HoleHole<'a> {
    /// `(ik|jl)` looked up for every source pair.
    Gram(&'a OoGram),
    /// One coefficient per entry of the list, in its order.
    Listed(&'a HhSources, &'a [f64]),
}

/// The two ladders of one application, and the budget their workers share.
#[derive(Clone, Copy)]
pub struct LadderOperator<'a> {
    /// `None` for no hole-hole ladder.
    pub hole_hole: Option<HoleHole<'a>>,
    /// The particle-particle factors.
    pub pp: &'a PpSource<'a>,
    /// The run's memory budget (`None` auto-resolves), which the workers, each
    /// holding its pair's gathered factors, stay within beside what the pool
    /// has.
    pub memory_budget_bytes: Option<usize>,
}

/// pp-ladder source.
pub enum PpSource<'a> {
    /// No pp ladder (DriversOnly / Hh tiers).
    None,
    /// Licensed consistent Gram: per-pair gathers from ONE whitened global
    /// Bvv `(naux, nv²)` — provably structured, the original path.
    GlobalWhitened {
        /// Whitened `B_vv`, `(naux, nv²)`, column `a·nv + c`.
        bvv_t: &'a Array2<f64>,
        /// Number of localized virtuals.
        nv: usize,
        /// Whitened `B_ov`, `(naux, no·nv)`, column `i·nv + a`, for the
        /// coupling to the singles ([`crate::singles_coupling`]).
        bov_t: Option<&'a Array2<f64>>,
    },
    /// Integral-direct domain-FITTED factors, one per pair aux domain — the
    /// PSD contract here is the MEASURED one (see [`PpFitted`]'s doc for the
    /// license).
    Fitted(&'a PpFitted),
}

/// Aux functions of one pass of the particle-particle ladder. Fixed, so that
/// neither the thread count nor the memory budget changes the arithmetic. A
/// worker holds this many aux columns of its pair's factors; 64 is wide enough
/// for full-speed matrix products.
pub const PP_AUX_CHUNK: usize = 64;

/// Bytes one worker holds to apply a pp ladder to a pair of `na` row and `nb`
/// column virtuals from factors with `naux` aux functions: one run of
/// [`PP_AUX_CHUNK`] aux functions of the row factor `B_ac`, of the column
/// factor `B_bd` (none of its own when `shared`, the two domains being one)
/// and of the intermediate `Y`, and the pair's output.
pub fn pp_apply_bytes(naux: usize, na: usize, nb: usize, shared: bool) -> usize {
    let (out, own) = (na.saturating_mul(nb), nb * usize::from(!shared));
    let rows = (na.saturating_mul(na).saturating_add(own.saturating_mul(nb))).saturating_add(out);
    let run = rows.saturating_mul(naux.min(PP_AUX_CHUNK));
    run.saturating_add(out).saturating_mul(8)
}

/// The half factor `B_ac^P` of one side of a pair, over its domain `D`.
#[derive(Clone, Copy)]
pub(crate) enum HalfFactor<'a> {
    /// One row of `half` per couple of virtuals, `rows[a·n + c]` that of
    /// `(a, c)`.
    Couples {
        half: ArrayView2<'a, f64>,
        rows: &'a [u32],
    },
    /// The whitened global `B_vv`, `(naux, nv²)`, and the domain.
    Whitened {
        bvv: &'a Array2<f64>,
        nv: usize,
        domain: &'a [usize],
    },
}

impl HalfFactor<'_> {
    /// `out[a, p, c] = B_ac^(first + p)`.
    fn gather(&self, first: usize, out: &mut ArrayViewMut3<'_, f64>) {
        let (n, width, _) = out.dim();
        for (a, mut to) in out.outer_iter_mut().enumerate() {
            match *self {
                HalfFactor::Couples { half, rows } => {
                    for (mut column, &r) in to.columns_mut().into_iter().zip(&rows[a * n..]) {
                        column.assign(&half.row(r as usize).slice(s![first..first + width]));
                    }
                }
                HalfFactor::Whitened { bvv, nv, domain } => {
                    let row = domain[a] * nv;
                    for (p, mut to) in to.rows_mut().into_iter().enumerate() {
                        for (x, &c) in to.iter_mut().zip(domain) {
                            *x = bvv[(first + p, row + c)];
                        }
                    }
                }
            }
        }
    }

    /// The run `first..first + width` in `buffer`, `(a, p, c)`.
    pub(crate) fn run<'b>(
        &self,
        (first, width): (usize, usize),
        n: usize,
        buffer: &'b mut Vec<f64>,
    ) -> ArrayView3<'b, f64> {
        buffer.resize(n * width * n, 0.0);
        let mut view = ArrayViewMut3::from_shape((n, width, n), buffer.as_mut_slice())
            .expect("buffer of the run's length");
        self.gather(first, &mut view);
        ArrayView3::from_shape((n, width, n), buffer.as_slice()).expect("the same shape")
    }
}

/// `out[a, b] += Σ_P Σ_cd B_ac^P t[c, d] B_bd^P`, a run of aux functions at a
/// time: `Y = B_a·t`, then `out += Y·B_bᵀ` summed over `(P, d)`. `column` is
/// `None` when the column domain is the row domain.
fn add_pp(
    out: &mut Array2<f64>,
    (row, column): (HalfFactor<'_>, Option<HalfFactor<'_>>),
    t: &Array2<f64>,
    naux: usize,
) {
    let (na, nb) = out.dim();
    let (mut row_buffer, mut column_buffer, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for first in (0..naux).step_by(PP_AUX_CHUNK) {
        let run = (first, PP_AUX_CHUNK.min(naux - first));
        let width = run.1;
        let b_a = row.run(run, na, &mut row_buffer);
        let b_b = match &column {
            Some(column) => column.run(run, nb, &mut column_buffer),
            None => b_a,
        };
        y.resize(na * width * nb, 0.0);
        let mut y_rows = ndarray::ArrayViewMut2::from_shape((na * width, nb), y.as_mut_slice())
            .expect("na·width rows of nb");
        let stacked = b_a
            .into_shape_with_order((na * width, na))
            .expect("gathered factors are contiguous");
        general_mat_mul(1.0, &stacked, t, 0.0, &mut y_rows);
        let y_wide =
            ArrayView2::from_shape((na, width * nb), y.as_slice()).expect("na rows of width·nb");
        let wide = b_b
            .into_shape_with_order((nb, width * nb))
            .expect("gathered factors are contiguous");
        general_mat_mul(1.0, &y_wide, &wide.t(), 1.0, out);
    }
}

impl PpSource<'_> {
    /// Aux functions of the factors of stored pair `p`.
    pub(crate) fn aux_len(&self, p: usize) -> usize {
        match self {
            PpSource::None => 0,
            PpSource::GlobalWhitened { bvv_t, .. } => bvv_t.nrows(),
            PpSource::Fitted(f) => f.aux_len(p),
        }
    }

    /// Bytes one worker holds to apply the ladders to pair `p` of `rg`.
    fn apply_bytes(&self, rg: &Ragged, p: usize) -> usize {
        let pb = &rg.pairs[p];
        let (na, nb, shared) = (pb.da.len(), pb.db.len(), pb.da == pb.db);
        match self {
            PpSource::None => 8 * na * nb,
            _ => pp_apply_bytes(self.aux_len(p), na, nb, shared),
        }
    }

    /// Bytes the worker of the widest pair of `rg` holds to apply the ladders,
    /// 0 without a pp ladder.
    pub fn worker_bytes(&self, rg: &Ragged) -> usize {
        match self {
            PpSource::None => 0,
            _ => (0..rg.pairs.len())
                .map(|p| self.apply_bytes(rg, p))
                .max()
                .unwrap_or(0),
        }
    }

    /// The ladder alone from the whitened `B_vv`, `(naux, nv²)`.
    pub fn ladder_of(bvv_t: &Array2<f64>, nv: usize) -> PpSource<'_> {
        PpSource::GlobalWhitened {
            bvv_t,
            nv,
            bov_t: None,
        }
    }

    /// Bytes of the factors behind the source.
    pub fn heap_bytes(&self) -> usize {
        match self {
            PpSource::None => 0,
            PpSource::GlobalWhitened { bvv_t, bov_t, .. } => global_bytes(bvv_t, *bov_t),
            PpSource::Fitted(f) => f.heap_bytes(),
        }
    }
}

fn global_bytes(bvv: &Array2<f64>, bov: Option<&Array2<f64>>) -> usize {
    8 * (bvv.len() + bov.map_or(0, Array2::len))
}

/// The row and column factors of one pair.
pub(crate) type Sides<'a> = (HalfFactor<'a>, Option<HalfFactor<'a>>);

/// What the ladders of one output pair read.
struct Ladder<'a> {
    rg: &'a Ragged,
    sources: Vec<PairRef>,
    t: &'a [Array2<f64>],
    hh: Option<HoleHole<'a>>,
    pp: &'a PpSource<'a>,
}

impl Ladder<'_> {
    /// Add the ladders of pair `p` to `out`, project it, and count the
    /// multiply-adds. `batch` holds the fitted factors of the pair.
    fn pair(&self, p: usize, batch: Option<&PpBatch<'_>>, out: &mut Array2<f64>) -> u64 {
        let pb = &self.rg.pairs[p];
        let mut rp = Array2::<f64>::zeros((pb.da.len(), pb.db.len()));
        let mut fl = 0u64;
        match self.hh {
            Some(HoleHole::Gram(oo)) => self.hh_gram(oo, pb, &mut rp, &mut fl),
            Some(HoleHole::Listed(list, values)) => {
                for (&s, &coeff) in list.of_pair(p).iter().zip(list.run(values, p)) {
                    self.hh_source(self.sources[s as usize], coeff, pb, &mut rp, &mut fl);
                }
            }
            None => {}
        }
        if let Some((sides, naux)) = self.pp.half_factors(pb, p, batch) {
            let (nda, ndb) = (pb.da.len(), pb.db.len());
            fl += (naux * nda * ndb * (nda + ndb)) as u64;
            add_pp(&mut rp, sides, &self.t[p], naux);
        }
        *out += &rp;
        pb.project(out);
        fl
    }

    /// `out_ij += Σ_(k,l) (ik|jl) · gather(T_kl)`. For a FIXED output (i,j),
    /// sum over the ordered source pairs (k,l) with a nonzero OOOO
    /// coefficient. Every output scans the same sources but writes only into
    /// ITS rp. The virtuals of a pair's rows and columns are the same
    /// (swap-closed masks), so the stored block places the transposed
    /// amplitudes too.
    fn hh_gram(&self, oo: &OoGram, pb: &PairBlock, rp: &mut Array2<f64>, fl: &mut u64) {
        for &src in &self.sources {
            let coeff = oo.coeff(pb.i, src.i, pb.j, src.j);
            self.hh_source(src, coeff, pb, rp, fl);
        }
    }

    /// `rp += coeff · gather(T_src)`.
    fn hh_source(
        &self,
        src: PairRef,
        coeff: f64,
        pb: &PairBlock,
        rp: &mut Array2<f64>,
        fl: &mut u64,
    ) {
        if coeff != 0.0 {
            let from = &self.rg.pairs[src.p];
            gather_into(rp, from, pb, coeff, &src.of(self.t), fl);
        }
    }
}

impl PpSource<'_> {
    /// The half factors of the row and column domain of pair `p` (the second
    /// `None` when the domains are one) and their aux length. `batch` holds the
    /// fitted factors of the pair.
    pub(crate) fn half_factors<'b>(
        &'b self,
        pb: &'b PairBlock,
        p: usize,
        batch: Option<&'b PpBatch<'_>>,
    ) -> Option<(Sides<'b>, usize)> {
        match self {
            PpSource::None => None,
            PpSource::GlobalWhitened { bvv_t, nv, .. } => {
                let side = |domain| HalfFactor::Whitened {
                    bvv: bvv_t,
                    nv: *nv,
                    domain,
                };
                let column = (pb.da != pb.db).then(|| side(&pb.db[..]));
                Some(((side(&pb.da[..]), column), bvv_t.nrows()))
            }
            PpSource::Fitted(factors) => {
                let Some(batch) = batch else {
                    unreachable!("fitted factors are applied batch by batch")
                };
                let (half, rows, columns) = factors.half_in(batch, p);
                let side = |rows| HalfFactor::Couples { half, rows };
                Some(((side(rows), columns.map(side)), factors.aux_len(p)))
            }
        }
    }

    /// `f` on lists that together hold every pair of `range` once, each with
    /// the fitted factors its pairs read: one list, or one per panel of
    /// factors on scratch disk.
    pub(crate) fn for_each_batch(
        &self,
        range: std::ops::Range<usize>,
        mut f: impl FnMut(Vec<usize>, Option<&PpBatch<'_>>),
    ) -> Result<(), FerricError> {
        match self {
            PpSource::Fitted(factors) => {
                factors.for_each_batch(range, |b| f(b.pairs.clone(), Some(b)))
            }
            _ => {
                f(range.collect(), None);
                Ok(())
            }
        }
    }
}

/// Add the hh ladder (`oo`, when given) and the pp ladder (`pp`) applied to
/// `t` into `r`, the blocks `first..first + r.len()` of the output, then
/// pattern-project every block of `r`; `flops` gets the ladder multiply-adds.
///
/// Each output block is computed and added wholly inside ONE rayon task keyed
/// by the OUTPUT pair (disjoint writes only), with the serial loop's per-block
/// arithmetic order: deterministic and bit-identical under any schedule. As
/// many tasks run at once as the memory budget has room for. Fitted factors on
/// scratch disk are read a panel of aux domains at a time, and the pairs of a
/// panel run together.
///
/// # Errors
///
/// A read of the fitted factors.
pub fn apply_ladders_into(
    rg: &Ragged,
    t: &[Array2<f64>],
    oo: Option<&OoGram>,
    pp: &PpSource<'_>,
    first: usize,
    r: &mut [Array2<f64>],
    flops: &mut u64,
) -> Result<(), FerricError> {
    let ladders = LadderOperator {
        hole_hole: oo.map(HoleHole::Gram),
        pp,
        memory_budget_bytes: None,
    };
    apply_ladder_operator_into(rg, t, &ladders, first, r, flops)
}

/// [`apply_ladders_into`] with either kind of hole-hole coefficients, under the
/// operator's memory budget.
///
/// # Errors
///
/// A read of the fitted factors.
pub fn apply_ladder_operator_into(
    rg: &Ragged,
    t: &[Array2<f64>],
    ladders: &LadderOperator<'_>,
    first: usize,
    r: &mut [Array2<f64>],
    flops: &mut u64,
) -> Result<(), FerricError> {
    let pp = ladders.pp;
    let ladder = Ladder {
        rg,
        sources: rg.ordered(),
        t,
        hh: ladders.hole_hole,
        pp,
    };
    let range = first..first + r.len();
    let scratch = range
        .clone()
        .map(|p| pp.apply_bytes(rg, p))
        .max()
        .unwrap_or(0);
    let mut counts = vec![0u64; r.len()];
    let mut slots: Vec<_> = r.iter_mut().zip(&mut counts).map(Some).collect();
    pp.for_each_batch(range, |pairs, batch| {
        // each pair with its own output block
        let jobs: Vec<_> = pairs
            .into_iter()
            .filter_map(|p| Some((p, slots[p - first].take()?)))
            .collect();
        let budget = ladders.memory_budget_bytes;
        crate::pair_product::run_within(scratch, budget, jobs, |(p, (out, count))| {
            *count = ladder.pair(p, batch, out);
        });
    })?;
    *flops += counts.iter().sum::<u64>();
    Ok(())
}

/// A ragged system without integrals, for the unit tests of what runs on one.
#[cfg(test)]
pub(crate) mod test_system {
    use super::*;
    use crate::ragged::Denominators;
    use crate::ragged_transport::position_map;

    pub(crate) const NO: usize = 6;
    pub(crate) const NV: usize = 70;

    /// Deterministic values in `[-1, 1)`.
    pub(crate) fn noise(mut x: u64) -> f64 {
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (x >> 7);
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    /// Pairs `i <= j` of a chain, each on a window of virtuals that moves with
    /// `i + j` (past one 64-bit word), with a pattern of scattered elements;
    /// that of a diagonal pair is symmetric.
    pub(crate) fn chain() -> Ragged {
        let mut pairs = Vec::new();
        for i in 0..NO {
            for j in i..NO.min(i + 4) {
                let da: Vec<usize> = (5 * (i + j)..5 * (i + j) + 18)
                    .filter(|&a| a < NV)
                    .collect();
                let n = da.len();
                let seed = (i * NO + j) as u64 * 1009;
                let on = |r: usize, c: usize| {
                    let (r, c) = match i == j {
                        true => (r.min(c), r.max(c)),
                        false => (r, c),
                    };
                    noise(seed + (r * n + c) as u64) > 0.6
                };
                pairs.push(PairBlock {
                    i,
                    j,
                    pat: (0..n * n).map(|x| on(x / n, x % n)).collect(),
                    j_blk: Array2::zeros((n, n)),
                    denom: Denominators {
                        row: vec![0.0; n],
                        col: vec![0.0; n],
                        occ: [-1.0; 2],
                        shift: Default::default(),
                    },
                    pos_da: position_map(&da, NV).unwrap(),
                    pos_db: position_map(&da, NV).unwrap(),
                    db: da.clone(),
                    da,
                });
            }
        }
        Ragged::from_pairs(pairs, Array2::zeros((NV, NV)))
    }

    /// Amplitudes on the pattern, zero off it.
    pub(crate) fn amplitudes(rg: &Ragged) -> Vec<Array2<f64>> {
        let of = |(p, pb): (usize, &PairBlock)| {
            let n = pb.da.len();
            let at = |r: usize, c: usize| match pb.i == pb.j {
                true => (r.min(c), r.max(c)),
                false => (r, c),
            };
            Array2::from_shape_fn((n, n), |(r, c)| {
                let (a, b) = at(r, c);
                let v = noise((p * 100_000 + a * n + b) as u64 + 77);
                if pb.pat[r * n + c] {
                    v
                } else {
                    0.0
                }
            })
        };
        rg.pairs.iter().enumerate().map(of).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_system::*;
    use super::*;

    fn ladder(rg: &Ragged, t: &[Array2<f64>], hh: HoleHole<'_>) -> Vec<Array2<f64>> {
        let mut r: Vec<_> = t.iter().map(|t| Array2::zeros(t.dim())).collect();
        let mut flops = 0;
        let ladders = LadderOperator {
            hole_hole: Some(hh),
            pp: &PpSource::None,
            memory_budget_bytes: None,
        };
        apply_ladder_operator_into(rg, t, &ladders, 0, &mut r, &mut flops).unwrap();
        r
    }

    /// The ladder on the listed coefficients is the ladder on the dense matrix,
    /// bit for bit, and what the dense matrix holds for an unlisted source
    /// never reaches the result.
    #[test]
    fn the_listed_ladder_is_the_dense_one() {
        let rg = chain();
        let t = amplitudes(&rg);
        let (list, ordered) = (HhSources::of(&rg), rg.ordered());
        let all = rg.pairs.len() * ordered.len();
        assert!(3 * list.len() < 2 * all, "{} of {all}", list.len());
        let coefficient = |i: usize, k: usize, j: usize, l: usize| {
            noise(((i * NO + k) * NO * NO + j * NO + l) as u64 + 5)
        };
        let mut values = vec![0.0; list.len()];
        let mut listed = vec![false; NO.pow(4)];
        for (p, run) in list.per_pair_mut(&mut values).into_iter().enumerate() {
            let pb = &rg.pairs[p];
            for (v, &s) in run.iter_mut().zip(list.of_pair(p)) {
                let src = ordered[s as usize];
                *v = coefficient(pb.i, src.i, pb.j, src.j);
                listed[(pb.i * NO + src.i) * NO * NO + pb.j * NO + src.j] = true;
            }
        }
        let dense = |unlisted: f64| {
            let g = Array2::from_shape_fn((NO * NO, NO * NO), |(ik, jl)| {
                match listed[ik * NO * NO + jl] {
                    true => coefficient(ik / NO, ik % NO, jl / NO, jl % NO),
                    false => unlisted,
                }
            });
            ladder(&rg, &t, HoleHole::Gram(&OoGram::dense(g, NO)))
        };
        let got = ladder(&rg, &t, HoleHole::Listed(&list, &values));
        assert!(got.iter().any(|r| r.iter().any(|&x| x != 0.0)));
        assert_eq!(got, dense(0.0));
        assert_eq!(got, dense(1e6));
    }

    /// The pp ladder applied from half factors over several aux runs is the
    /// one of the formed `(ac|bd)`, for both kinds of factor, for equal and
    /// unequal row and column domains.
    #[test]
    fn the_pp_ladder_from_half_factors_is_that_of_the_formed_block() {
        let (nv, naux) = (9, 2 * PP_AUX_CHUNK + 7);
        // symmetric in (a, c), as (P|ac) is
        let bvv = Array2::from_shape_fn((naux, nv * nv), |(p, x)| {
            let (a, c) = (x / nv, x % nv);
            noise((p * 1000 + a.max(c) * nv + a.min(c)) as u64 + 3)
        });
        let couples: Vec<_> = (0..nv).flat_map(|a| (0..=a).map(move |c| (a, c))).collect();
        let half = Array2::from_shape_fn((couples.len(), naux), |(r, p)| {
            let (a, c) = couples[r];
            bvv[(p, a * nv + c)]
        });
        let rows = |d: &[usize]| -> Vec<u32> {
            let row = |a: usize, c: usize| a.max(c) * (a.max(c) + 1) / 2 + a.min(c);
            d.iter()
                .flat_map(|&a| d.iter().map(move |&c| row(a, c) as u32))
                .collect()
        };
        let (da, db) = (vec![0, 2, 3, 7, 8], vec![1, 2, 4, 5, 6, 8, 0]);
        for (da, db) in [(&da, &db), (&db, &da), (&da, &da)] {
            let t = Array2::from_shape_fn((da.len(), db.len()), |(c, d)| {
                noise((c * 31 + d) as u64 + 11)
            });
            let want = Array2::from_shape_fn(t.dim(), |(a, b)| {
                let mut sum = 0.5;
                for (c, &vc) in da.iter().enumerate() {
                    for (d, &vd) in db.iter().enumerate() {
                        let ac = bvv.column(da[a] * nv + vc);
                        sum += ac.dot(&bvv.column(db[b] * nv + vd)) * t[(c, d)];
                    }
                }
                sum
            });
            let (rows_a, rows_b) = (rows(da), rows(db));
            let couple = |rows| HalfFactor::Couples {
                half: half.view(),
                rows,
            };
            let whole = |domain| HalfFactor::Whitened {
                bvv: &bvv,
                nv,
                domain,
            };
            let differ = da != db;
            for sides in [
                (couple(&rows_a), differ.then(|| couple(&rows_b))),
                (whole(da), differ.then(|| whole(db))),
            ] {
                let mut got = Array2::from_elem(t.dim(), 0.5);
                add_pp(&mut got, sides, &t, naux);
                let off = (&got - &want).iter().fold(0.0f64, |m, x| m.max(x.abs()));
                assert!(off < 1e-11, "{off:e}");
            }
        }
    }

    /// [`HhSources::gram`] is the product of the columns of `B`, a dropped
    /// column counting as zero.
    #[test]
    fn the_listed_gram_is_the_dense_one() {
        let rg = chain();
        let (list, ordered) = (HhSources::of(&rg), rg.ordered());
        let naux = 11;
        // one column per unordered (i, k); that of (1, 2) is dropped
        let mut col_of = vec![usize::MAX; NO * NO];
        let mut ncols = 0;
        for i in 0..NO {
            for k in (i..NO).filter(|&k| (i, k) != (1, 2)) {
                (col_of[i * NO + k], col_of[k * NO + i]) = (ncols, ncols);
                ncols += 1;
            }
        }
        let b = Array2::from_shape_fn((naux, ncols), |(p, c)| noise((p * 1000 + c) as u64 + 9));
        let got = list.gram(&rg, b.view(), &col_of, None);
        for (p, pb) in rg.pairs.iter().enumerate() {
            for (&x, &s) in list.run(&got, p).iter().zip(list.of_pair(p)) {
                let src = ordered[s as usize];
                let (ik, jl) = (col_of[pb.i * NO + src.i], col_of[pb.j * NO + src.j]);
                let want = match (ik, jl) {
                    (usize::MAX, _) | (_, usize::MAX) => 0.0,
                    _ => b.column(ik).dot(&b.column(jl)),
                };
                assert!((x - want).abs() < 1e-13, "{x} vs {want}");
            }
        }
    }
}
