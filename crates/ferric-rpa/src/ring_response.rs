//! The auxiliary response matrix over MPI ranks: `B(P|ia)` cut by auxiliary
//! rows, `Π(iω)` built as tiles in a ring, `ln det` taken by one rank per
//! frequency.
//!
//! # Partition
//!
//! Rank `r` stores the rows `P` of its own run ([`Distribution`](ferric_tensors::dist::Distribution)) for every
//! column `ia`, as an ordinary panel tensor in memory, on disk or recomputed
//! ([`LocalRows`](crate::ring_response::LocalRows)); ranks may differ in tier. No rank ever holds the whole `B`.
//!
//! `Π_PQ(iω) = Σ_ia B_P,ia s_ia(ω)² B_Q,ia` is symmetric, so each pair of ranks
//! needs one tile. On the ring, rank `v` computes its tile with rank `v + d` for
//! `2d < size` (and for `2d = size` when `v` is the smaller of the two), plus
//! the upper triangle of its own: equal work, and each rank sends its rows to
//! about half of the others. The products are the closed-shell loop's: a scaled
//! panel and a SYRK on the diagonal, a scaled panel and a GEMM off it.
//!
//! # The log-determinant
//!
//! The tiles of frequency `k` of a batch go to rank `k mod size`, which
//! assembles `ε̃` and factors it. That rank holds the whole `naux²` matrix and
//! LAPACK's copy, `16 naux²` bytes, and this does NOT fall with the number of
//! ranks: 1.6 GB at `naux` = 10,000, 40 GB at 50,000. Beyond what one rank can
//! hold (or beyond MPI's count limit on the tiles of one frequency, reached
//! near `naux` = 65,000) a distributed factorization is needed; there is none
//! here, and [`RingPlan::decide`](crate::ring_response::RingPlan::decide) or its memory check refuses.
//!
//! A rank factors its frequencies side by side, each on one BLAS thread, also
//! when it has only one: a threaded LU rounds differently, and since the number
//! of ranks decides how many frequencies a rank has, the bits would follow it.
//! So with as many ranks as frequencies this step uses one core of each rank,
//! and ranks beyond that number factor nothing.
//!
//! # Memory and traffic
//!
//! [`RingPlan`](crate::ring_response::RingPlan) is a pure function of the shape, the number of ranks and the
//! budget. When the tiles of all frequencies do not fit, or leave room for very
//! low panels only, the frequencies go in batches, each with its own ring: more
//! bytes sent, less memory. It predicts the bytes each rank sends exactly.
//!
//! # Exactness
//!
//! The same sums as on one rank, cut at other places: equal to rounding, not to
//! the bit. At one number of ranks the storage tiers give the same bits, every
//! rank returns the same bits, and so do all widths of a plan whose panels hold
//! whole blocks of [`AUX_BLOCK`](ferric_tensors::grid::AUX_BLOCK) rows: the products run block by block. A
//! budget too small for one block gives lower panels, which is recorded.
//!
//! # Operators and spins
//!
//! The rows are any dressed factor's. A signed factor (terf: Coulomb minus
//! terfc) stacks its two row sets and finishes with [`Finish::Signed`](crate::ring_response::Finish::Signed); the
//! spins of an open shell are two [`RingChannel`](crate::ring_response::RingChannel)s.

use crate::energy::{dielectric_trace_log_summand, NOMINAL_PANEL_WORKERS};
use crate::sternheimer::{
    finish_panelled_dielectric, finish_signed_dielectric, syrk_upper_accumulate,
};
use ferric_core::linalg::par_gemm_into;
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan};
use ferric_core::FerricError;
use ferric_integrals::blas_threads::with_blas_threads;
use ferric_tensors::dist::{
    ring, DistPanels, Distribution, Driver, Layout, Section, MAX_MESSAGE_ELEMS,
};
use ferric_tensors::grid::{Grid, AUX_BLOCK};
use ferric_tensors::store::{placed, PanelStore, Panels, Residency, StoreWant, Tier};
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2};
use rayon::prelude::*;

/// The vote (and fault-injection site) that ends each ring.
pub const RING_VOTE: &str = "distributed dRPA: the response ring";
/// The sum (and fault-injection site) that shares each batch's summands.
pub const LOG_DET_SUM: &str = "distributed dRPA: the log-determinants";

/// Most `ia` columns scaled at once.
const OV_BLOCK: usize = 2048;

/// The least panel height [`RingPlan::decide`] keeps all frequencies in one ring
/// for when no batch has whole blocks. Below it the products are nearly rank-one
/// updates, each panel is a message with its vote, and recomputed rows cost a
/// pass over the integrals per panel.
const LEAST_PANEL_ROWS: usize = 64;

/// Panels in flight beside the stored rows, on any tier: at most the panel
/// being sent, the one received and the own one it is multiplied with.
const PANELS_IN_FLIGHT: usize = 3;

/// Whether `visitor` computes the tile between its rows and `owner`'s: exactly
/// one of the two ranks of every pair does, and every rank its own.
fn computes(visitor: usize, owner: usize, size: usize) -> bool {
    let d = (owner + size - visitor) % size;
    2 * d < size || (2 * d == size && visitor < owner)
}

/// The tiles `rank` computes, as rectangles of `Π`, in the order the ring
/// brings them: own panel × visiting panel, on or above the diagonal within
/// its own rows.
fn tiles_of(layout: &Layout, rank: usize) -> Vec<Section> {
    let size = layout.sections.len();
    let mut out = Vec::new();
    for owner in (0..size).map(|d| (rank + d) % size) {
        if !computes(rank, owner, size) {
            continue;
        }
        for j in 0..layout.npanels(owner) {
            let cols = layout.panel(owner, j).rows;
            let own = if owner == rank {
                j + 1
            } else {
                layout.npanels(rank)
            };
            out.extend((0..own).map(|i| Section::new(layout.panel(rank, i).rows, cols)));
        }
    }
    out
}

/// What a distributed response needs memory for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingShape {
    /// Rows of `B` (`naux`; both parts of a signed factor together).
    pub rows: usize,
    /// `ia` columns of each channel.
    pub novs: Vec<usize>,
    /// Frequencies.
    pub n_freq: usize,
    /// f64 resident on every rank throughout (the metric factors).
    pub resident: usize,
    /// f64 the row producer needs beside its output (the MO stream chunk).
    pub producer: usize,
}

impl RingShape {
    fn widest_nov(&self) -> usize {
        self.novs.iter().copied().max().unwrap_or(0)
    }
}

/// The widths a [`RingPlan`] chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingWidths {
    /// Auxiliary rows per panel.
    pub panel_rows: usize,
    /// Frequencies per ring.
    pub freq_batch: usize,
    /// Frequencies one rank factors at once.
    pub planes: usize,
}

/// Ownership, widths, memory and traffic of a distributed response. The same
/// value on every rank that passes the same arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingPlan {
    shape: RingShape,
    /// The rows `[p0, p1)` of each rank.
    owned: Vec<(usize, usize)>,
    widths: RingWidths,
    budget: usize,
}

impl RingPlan {
    /// A plan for `ranks` ranks of `budget_bytes` each. It prefers, in this
    /// order, `B` in memory over disk over recomputation, panels of whole
    /// blocks of [`AUX_BLOCK`] rows (or a rank's whole share), else of at least 64
    /// rows, all frequencies in one ring, and wide panels. When no batch of frequencies leaves room for such panels it
    /// takes the tallest there are, and [`narrow_panels`](Self::narrow_panels)
    /// says so. When nothing fits it returns the narrowest widths, whose
    /// [`memory_plan`](Self::memory_plan) then fails its check with the terms
    /// named.
    ///
    /// An error when the tiles of one frequency are over MPI's count limit.
    pub fn decide(
        shape: &RingShape,
        ranks: usize,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        let (size, n_freq) = (ranks.max(1), shape.n_freq.max(1));
        let with = |panel_rows, freq_batch, planes| {
            let widths = RingWidths {
                panel_rows,
                freq_batch,
                planes,
            };
            Self::with_widths(shape, size, widths, budget_bytes)
        };
        let narrow = with(1, 1, 1);
        if narrow.largest_message() > MAX_MESSAGE_ELEMS {
            return Err(FerricError::General(format!(
                "distributed dRPA: the response matrix of {} auxiliary functions is gathered \
                 on one rank per frequency, which is over MPI's limit of {MAX_MESSAGE_ELEMS} \
                 elements a message; this size needs a distributed factorization, which ferric \
                 does not have",
                shape.rows
            )));
        }
        let tallest = narrow.tallest();
        // Whole blocks in any batch come before a lower panel in a wide one.
        let whole = tallest.min(AUX_BLOCK);
        let least = narrow.least_panel_rows();
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            // (panel rows, frequencies): the tallest panels so far, in the
            // widest batch that has them.
            let mut best: Option<(usize, usize)> = None;
            let mut batch = n_freq;
            loop {
                let fits = |p: usize| with(p, batch, 1).fits(tier);
                let p = Grid::aux(tallest).whole_or_less(widest_fitting(tallest, fits));
                let better = |(b, _): (usize, usize)| p > b && (b < least || p >= whole);
                if fits(p) && best.is_none_or(better) {
                    best = Some((p, batch));
                }
                if batch == 1 || best.is_some_and(|(b, _)| b >= whole) {
                    break;
                }
                batch = batch.div_ceil(2);
            }
            if let Some((p, batch)) = best {
                let most = batch.div_ceil(size).min(NOMINAL_PANEL_WORKERS);
                let planes = widest_fitting(most, |k| with(p, batch, k).fits(tier));
                return Ok(with(p, batch, planes));
            }
        }
        Ok(narrow)
    }

    /// The plan at given `widths`.
    pub fn with_widths(
        shape: &RingShape,
        ranks: usize,
        widths: RingWidths,
        budget_bytes: usize,
    ) -> Self {
        Self {
            owned: Distribution::by_cost(&vec![1.0; shape.rows], ranks).ranges(),
            widths: RingWidths {
                panel_rows: widths.panel_rows.max(1),
                freq_batch: widths.freq_batch.clamp(1, shape.n_freq.max(1)),
                planes: widths.planes.max(1),
            },
            shape: shape.clone(),
            budget: budget_bytes,
        }
    }

    /// Number of ranks.
    pub fn ranks(&self) -> usize {
        self.owned.len()
    }

    /// Rows of the largest share.
    fn tallest(&self) -> usize {
        (0..self.ranks()).map(|r| self.height(r)).max().unwrap_or(0)
    }

    fn least_panel_rows(&self) -> usize {
        self.tallest().min(LEAST_PANEL_ROWS)
    }

    /// Whether the budget left only panels so low that the ring is slow.
    pub fn narrow_panels(&self) -> bool {
        self.widths.panel_rows < self.least_panel_rows()
    }

    /// Whether the budget left panels below one block of the products, so that
    /// last bits follow it.
    pub fn cuts_blocks(&self) -> bool {
        self.widths.panel_rows < self.tallest().min(AUX_BLOCK)
    }

    /// Panels `rank` loads over all rings and channels: each of its own once, to
    /// send it to each rank that needs it, and to multiply visitors with. Each
    /// is one call of the row producer when the rows are recomputed.
    pub fn panel_loads(&self, rank: usize) -> usize {
        let panels = |r: usize| self.height(r).div_ceil(self.widths.panel_rows);
        let (size, own) = (self.ranks(), panels(rank));
        let visitors = (0..size).filter(|&o| o != rank && computes(rank, o, size));
        // One tile per pair of panels; the diagonal ones use the panel at hand.
        let within = own * (own + 1) / 2;
        let tiles = within + own * visitors.map(panels).sum::<usize>();
        let sent_to = (0..size).filter(|&v| v != rank && computes(v, rank, size));
        let sent = own * sent_to.count();
        let rings = self.shape.n_freq.div_ceil(self.widths.freq_batch);
        rings * self.shape.novs.len() * (tiles + sent)
    }

    /// The rows `[p0, p1)` rank `rank` stores.
    pub fn rows(&self, rank: usize) -> (usize, usize) {
        self.owned[rank]
    }

    /// The chosen widths.
    pub fn widths(&self) -> RingWidths {
        self.widths
    }

    /// Every rank's section of a channel of `nov` columns.
    pub fn layout(&self, nov: usize) -> Layout {
        let all = |&rows: &(usize, usize)| Section::new(rows, (0, nov));
        Layout {
            sections: self.owned.iter().map(all).collect(),
            panel_rows: self.widths.panel_rows,
        }
    }

    fn height(&self, rank: usize) -> usize {
        self.owned[rank].1 - self.owned[rank].0
    }

    /// f64 of the tiles `rank` computes for one frequency.
    fn tile_elems(&self, rank: usize) -> usize {
        let (size, n) = (self.ranks(), self.height(rank));
        // Panel pairs i <= j: half of the square and of the diagonal blocks.
        let p = self.widths.panel_rows.min(n.max(1));
        let last = n % p;
        let own = (n * n + (n / p) * p * p + last * last) / 2;
        let others = (0..size).filter(|&o| o != rank && computes(rank, o, size));
        own + others.map(|o| n * self.height(o)).sum::<usize>()
    }

    fn all_tile_elems(&self) -> usize {
        (0..self.ranks()).map(|r| self.tile_elems(r)).sum()
    }

    /// Frequencies gathered in one exchange.
    fn round(&self) -> usize {
        self.ranks().saturating_mul(self.widths.planes)
    }

    /// f64 `rank` sends (itself included) and the most a rank receives in one
    /// gathering exchange.
    fn gather_elems(&self, rank: usize) -> (usize, usize) {
        let n = self.round().min(self.widths.freq_batch);
        let received = n.div_ceil(self.ranks());
        (
            n.saturating_mul(self.tile_elems(rank)),
            received.saturating_mul(self.all_tile_elems()),
        )
    }

    fn largest_message(&self) -> usize {
        (0..self.ranks())
            .map(|r| {
                let (sent, received) = self.gather_elems(r);
                sent.max(received)
            })
            .max()
            .unwrap_or(0)
    }

    /// Whether every rank's plan fits with its rows at `tier`.
    fn fits(&self, tier: Tier) -> bool {
        self.largest_message() <= MAX_MESSAGE_ELEMS
            && (0..self.ranks()).all(|r| self.peak_bytes(r, tier) <= self.budget)
    }

    /// Rank `rank`'s planned peak with its rows at `tier`.
    pub fn peak_bytes(&self, rank: usize, tier: Tier) -> usize {
        let mut plan = self.memory_plan(rank);
        for w in self.wants(rank) {
            plan.reserve(&w.label, w.charged_elems(tier), Lifetime::Resident);
        }
        plan.peak_bytes()
    }

    /// The stored rows of `rank`, one want per channel (recomputable).
    pub fn wants(&self, rank: usize) -> Vec<StoreWant> {
        let want = |(c, &nov): (usize, &usize)| {
            StoreWant::new(
                format!("B(P|ia) own aux rows, channel {c}"),
                self.height(rank),
                nov,
                self.widths.panel_rows,
            )
            .recomputable()
        };
        self.shape.novs.iter().enumerate().map(want).collect()
    }

    /// Everything `rank` allocates beside its stored rows.
    pub fn memory_plan(&self, rank: usize) -> MemoryPlan {
        let (rows, n_ranks) = (self.shape.rows, self.ranks());
        let nov = self.shape.widest_nov();
        let p = self.widths.panel_rows.min(self.tallest());
        let batch = self.widths.freq_batch;
        let mut plan = MemoryPlan::with_budget_bytes(
            self.budget,
            format!("dRPA, B(P|ia) over {n_ranks} ranks (naux={rows}, rank {rank})"),
        );
        plan.reserve("metric factors", self.shape.resident, Lifetime::Resident);
        let panel = p.saturating_mul(nov);
        plan.reserve(
            "aux panels in flight",
            PANELS_IN_FLIGHT.saturating_mul(panel),
            Lifetime::Resident,
        );
        plan.reserve(
            "build: stream chunk + dressed panel",
            self.shape.producer.saturating_add(panel),
            Lifetime::Transient,
        );
        let tiles = batch.saturating_mul(self.tile_elems(rank));
        let scratch = batch
            .min(NOMINAL_PANEL_WORKERS)
            .saturating_mul(p)
            .saturating_mul(nov.min(OV_BLOCK));
        plan.reserve(
            "ring: response tiles + scaled panels",
            tiles.saturating_add(scratch),
            Lifetime::Transient,
        );
        let (sent, received) = self.gather_elems(rank);
        let planes = self
            .widths
            .planes
            .min(batch.div_ceil(n_ranks))
            .saturating_mul(rows)
            .saturating_mul(rows);
        let gather = sent
            .saturating_add(received)
            .max(received.saturating_add(planes))
            .max(planes.saturating_mul(2));
        plan.reserve(
            "log-det: response tiles + messages, or naux^2 matrices and LU copies",
            tiles.saturating_add(gather),
            Lifetime::Transient,
        );
        plan
    }

    /// Payload bytes `rank` sends to other ranks.
    pub fn bytes_sent(&self, rank: usize) -> u64 {
        let (size, n_freq) = (self.ranks(), self.shape.n_freq);
        let visitors = (0..size)
            .filter(|&v| v != rank && computes(v, rank, size))
            .count();
        let nov: usize = self.shape.novs.iter().sum();
        let ring = visitors * self.height(rank) * nov;
        let (mut rings, mut gathered) = (0, 0);
        for f0 in (0..n_freq).step_by(self.widths.freq_batch) {
            let n = self.widths.freq_batch.min(n_freq - f0);
            rings += 1;
            gathered += (0..n).filter(|k| k % size != rank).count();
        }
        8 * (rings * ring + gathered * self.tile_elems(rank)) as u64
    }
}

/// Fills rows `[p0, p0 + out.nrows())` of `B` (numbered over the whole matrix)
/// into `out`. The values depend on nothing but the rows asked for.
pub type FillRows<'a> = dyn Fn(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError> + 'a;

/// This rank's rows of one channel's `B`.
pub struct LocalRows<'a> {
    layout: Layout,
    rank: usize,
    residency: Residency,
    /// `None` when recomputed.
    store: Option<PanelStore>,
    fill: &'a FillRows<'a>,
}

impl<'a> LocalRows<'a> {
    /// Rank `rank`'s section of `layout` at `residency`, from `fill`. Local: no
    /// collective.
    pub fn build(
        layout: Layout,
        rank: usize,
        residency: Residency,
        fill: &'a FillRows<'a>,
    ) -> Result<Self, FerricError> {
        let sec = layout.sections[rank];
        let mut rows = Self {
            residency: placed(sec.nrows(), sec.ncols(), residency),
            layout,
            rank,
            store: None,
            fill,
        };
        if rows.residency.tier != Tier::Recompute {
            let store = rows.produce()?.into_store();
            rows.store = store;
        }
        Ok(rows)
    }

    /// Where the rows live.
    pub fn tier(&self) -> Tier {
        self.residency.tier
    }

    fn produce(&self) -> Result<Panels<'a>, FerricError> {
        let (sec, fill) = (self.layout.sections[self.rank], self.fill);
        Panels::build(
            sec.nrows(),
            sec.ncols(),
            "B(P|ia) own aux rows",
            &self.residency,
            move |r0, out| fill(sec.rows.0 + r0, out),
        )
    }

    /// One reader. The ring sends from one while the products read another.
    fn reader(&self) -> Result<Panels<'_>, FerricError> {
        match &self.store {
            Some(s) => Ok(Panels::view(s)),
            None => self.produce(),
        }
    }
}

/// One term of the response: a spin, or the only one of a closed shell.
pub struct RingChannel<'a> {
    /// This rank's rows of the channel's `B`.
    pub rows: LocalRows<'a>,
    /// `s_ia(ω_k)` per frequency
    /// ([`build_scale_factors`](crate::sternheimer::build_scale_factors)).
    pub scales: Vec<Array1<f64>>,
}

/// How the summed `Π` becomes the matrix whose determinant is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// `1 + Π`.
    Dielectric,
    /// `1 + ΣΠ` with `Σ = diag(1, −1)`, `+1` on the first `n_pos` rows (the
    /// signed factor of [`crate::energy::SignedChannel`]).
    Signed {
        /// Rows that enter with `+1`.
        n_pos: usize,
    },
}

/// `x[p, k] = l[p, k] f(k)`.
fn scale_columns(l: ArrayView2<'_, f64>, f: impl Fn(usize) -> f64, x: &mut ArrayViewMut2<'_, f64>) {
    x.assign(&l);
    for mut row in x.rows_mut() {
        for (k, v) in row.iter_mut().enumerate() {
            *v *= f(k);
        }
    }
}

/// `out[k] += left diag(s_k²) rightᵀ` for every frequency `k` (`right` `None`:
/// `left` again, upper triangle only), in ordered groups of frequencies with
/// one scaled scratch each. One product per pair of [`AUX_BLOCK`] row blocks,
/// a SYRK on the diagonal, so a tile has the bits of its blocks computed as
/// tiles of their own.
fn add_products(
    out: &mut [Array2<f64>],
    left: ArrayView2<'_, f64>,
    right: Option<ArrayView2<'_, f64>>,
    scales: &[Array1<f64>],
) {
    let nov = left.ncols();
    let width = OV_BLOCK.min(nov).max(1);
    let group = out.len().div_ceil(NOMINAL_PANEL_WORKERS).max(1);
    // BLAS at one thread inside the rayon region, as in `panel_freq`.
    with_blas_threads(1, || {
        out.par_chunks_mut(group)
            .zip(scales.par_chunks(group))
            .for_each(|(tiles, scales)| {
                let mut scratch = Array2::<f64>::zeros((left.nrows(), width));
                for (tile, scale) in tiles.iter_mut().zip(scales) {
                    for c0 in (0..nov).step_by(width) {
                        let c1 = (c0 + width).min(nov);
                        let cols = s![.., c0..c1];
                        let (l, f) = (left.slice(cols), scale.slice(s![c0..c1]));
                        let x = scratch.slice_mut(s![.., ..c1 - c0]);
                        match &right {
                            Some(r) => add_pair_product(tile, (l, r.slice(cols)), f, x),
                            None => add_own_product(tile, l, f, x),
                        }
                    }
                }
            })
    });
}

/// `tile += l diag(f²) rᵀ`, with `x` of the shape of `l` as scratch.
fn add_pair_product(
    tile: &mut Array2<f64>,
    (l, r): (ArrayView2<'_, f64>, ArrayView2<'_, f64>),
    f: ArrayView1<'_, f64>,
    mut x: ArrayViewMut2<'_, f64>,
) {
    scale_columns(l, |k| f[k] * f[k], &mut x);
    for rows in Grid::aux(l.nrows()).blocks() {
        for cols in Grid::aux(r.nrows()).blocks() {
            add_block_product(tile, x.view(), r, (rows, cols));
        }
    }
}

/// The upper triangle of `tile += l diag(f²) lᵀ`, with `x` of the shape of `l`
/// as scratch.
fn add_own_product(
    tile: &mut Array2<f64>,
    l: ArrayView2<'_, f64>,
    f: ArrayView1<'_, f64>,
    mut x: ArrayViewMut2<'_, f64>,
) {
    let rows = Grid::aux(l.nrows());
    scale_columns(l, |k| f[k], &mut x);
    for (r0, r1) in rows.blocks() {
        let mut own = tile.slice(s![r0..r1, r0..r1]).to_owned();
        syrk_upper_accumulate(x.slice(s![r0..r1, ..]), &mut own, 1.0);
        tile.slice_mut(s![r0..r1, r0..r1]).assign(&own);
    }
    if rows.widest() == l.nrows() {
        return;
    }
    scale_columns(l, |k| f[k] * f[k], &mut x);
    for (r0, r1) in rows.blocks() {
        for cols in rows.blocks().filter(|&(q0, _)| q0 > r0) {
            add_block_product(tile, x.view(), l, ((r0, r1), cols));
        }
    }
}

/// `tile[rows, cols] += x[rows] r[cols]ᵀ`, one GEMM.
fn add_block_product(
    tile: &mut Array2<f64>,
    x: ArrayView2<'_, f64>,
    r: ArrayView2<'_, f64>,
    ((r0, r1), (q0, q1)): ((usize, usize), (usize, usize)),
) {
    let r = r.slice(s![q0..q1, ..]);
    let c = tile.slice_mut(s![r0..r1, q0..q1]);
    par_gemm_into(1.0, &x.slice(s![r0..r1, ..]), &r.t(), 1.0, c);
}

/// One ring: add `channel`'s products for the frequencies `freqs` to this
/// rank's `tiles`, whose values per frequency are `acc[tile][k]`. Collective.
fn add_channel(
    driver: &Driver<'_>,
    channel: &RingChannel<'_>,
    freqs: std::ops::Range<usize>,
    tiles: &[Section],
    acc: &mut [Vec<Array2<f64>>],
) -> Result<(), FerricError> {
    let (me, size) = (driver.rank(), driver.size());
    let rows = &channel.rows;
    let scales = &channel.scales[freqs];
    // Neither reader touches the data yet, so this fails on no rank or, for a
    // wrong layout, on all.
    let mut moving = DistPanels::new(rows.layout.clone(), me, rows.reader()?)?;
    let mut held = rows.reader()?;
    let mut buf = Vec::new();
    let mut next = 0;
    ring(
        driver,
        RING_VOTE,
        &mut moving,
        |owner, visitor| computes(visitor, owner, size),
        |owner, sec, visiting| {
            for i in 0..held.npanels() {
                let mine = rows.layout.panel(me, i).rows;
                if owner == me && mine.0 > sec.rows.0 {
                    break;
                }
                if tiles.get(next) != Some(&Section::new(mine, sec.rows)) {
                    return Err(FerricError::General(format!(
                        "{RING_VOTE}: rows {:?} of rank {owner} came out of order",
                        sec.rows
                    )));
                }
                let out = &mut acc[next];
                next += 1;
                if mine == sec.rows {
                    add_products(out, visiting, None, scales);
                } else {
                    held.with_panel(i, &mut buf, |_, own| {
                        add_products(out, own, Some(visiting), scales)
                    })?;
                }
            }
            Ok(())
        },
    )
}

/// The matrices of the frequencies this rank factors, from every rank's
/// messages: `n` of them, `tiles[s]` being the tiles rank `s` sent for each.
fn assemble(
    m: usize,
    n: usize,
    tiles: &[Vec<Section>],
    (recv, offsets): (&[f64], &[usize]),
) -> Result<Vec<Array2<f64>>, FerricError> {
    let mut out: Vec<Array2<f64>> = (0..n).map(|_| Array2::zeros((m, m))).collect();
    for (sender, tiles) in tiles.iter().enumerate() {
        let mut got = &recv[offsets[sender]..offsets[sender + 1]];
        let want = n * tiles.iter().map(Section::len).sum::<usize>();
        if got.len() != want {
            return Err(FerricError::General(format!(
                "{LOG_DET_SUM}: rank {sender} sent {} values, expected {want}",
                got.len()
            )));
        }
        for pi in &mut out {
            for t in tiles {
                let (head, rest) = got.split_at(t.len());
                got = rest;
                let v = ArrayView2::from_shape((t.nrows(), t.ncols()), head)
                    .map_err(|e| FerricError::General(format!("{LOG_DET_SUM}: {e}")))?;
                let ((r0, r1), (c0, c1)) = (t.rows, t.cols);
                // The upper triangle: a tile that wrapped around the ring is
                // below it.
                if r0 <= c0 {
                    pi.slice_mut(s![r0..r1, c0..c1]).assign(&v);
                } else {
                    pi.slice_mut(s![c0..c1, r0..r1]).assign(&v.t());
                }
            }
        }
    }
    Ok(out)
}

/// The summands of one batch from everyone's tiles: frequency `k` on rank
/// `k mod size`, `planes` a rank at a time, zeros for the others' in `out`.
/// The outer error is the exchange's, on every rank; the inner one this
/// rank's own.
fn gathered_log_dets(
    driver: &Driver<'_>,
    (m, planes, finish): (usize, usize, Finish),
    tiles: &[Vec<Section>],
    acc: &[Vec<Array2<f64>>],
    out: &mut [f64],
) -> Result<Result<(), FerricError>, FerricError> {
    let (me, size) = (driver.rank(), driver.size());
    let mine: usize = tiles[me].iter().map(Section::len).sum();
    let mut local = Ok(());
    for k0 in (0..out.len()).step_by(size * planes) {
        let k1 = (k0 + size * planes).min(out.len());
        let owned = |r: usize| (k0 + r..k1).step_by(size);
        let counts: Vec<usize> = (0..size).map(|r| mine * owned(r).count()).collect();
        let mut send = Vec::with_capacity(counts.iter().sum());
        for k in (0..size).flat_map(owned) {
            for tile in acc {
                send.extend(tile[k].iter());
            }
        }
        let (recv, offsets) = driver.exchange(&send, &counts)?;
        drop(send);
        if local.is_err() {
            continue;
        }
        let summands = assemble(m, owned(me).count(), tiles, (&recv, &offsets));
        drop(recv);
        let summands = summands.and_then(|mut eps| {
            // One thread each, whatever their number: see the module notes.
            with_blas_threads(1, || {
                eps.par_iter_mut()
                    .map(|e| {
                        match finish {
                            Finish::Dielectric => finish_panelled_dielectric(e),
                            Finish::Signed { n_pos } => finish_signed_dielectric(e, n_pos),
                        }
                        dielectric_trace_log_summand(e, "dielectric log-det failed")
                    })
                    .collect::<Result<Vec<f64>, FerricError>>()
            })
        });
        local = summands.map(|v| {
            for (k, x) in owned(me).zip(v) {
                out[k] = x;
            }
        });
    }
    Ok(local)
}

/// The summands `ln det ε̃(iω_k) − tr Π(iω_k)` of the response summed over
/// `channels`, `ε̃` as `finish` says; the same bits on every rank.
/// Collective: every rank passes its own rows under the same `plan`. A
/// failure on one rank is an error on every rank.
pub fn ring_log_det_summands(
    driver: &Driver<'_>,
    plan: &RingPlan,
    channels: &[RingChannel<'_>],
    finish: Finish,
) -> Result<Vec<f64>, FerricError> {
    let (me, size, n_freq) = (driver.rank(), driver.size(), plan.shape.n_freq);
    let matches = channels.len() == plan.shape.novs.len()
        && channels.iter().zip(&plan.shape.novs).all(|(c, &nov)| {
            c.rows.rank == me
                && c.rows.layout == plan.layout(nov)
                && c.scales.len() == n_freq
                && c.scales.iter().all(|s| s.len() == nov)
        });
    let checked = if matches && plan.ranks() == size {
        Ok(())
    } else {
        Err(FerricError::General(format!(
            "{RING_VOTE}: the channels do not match the plan for {} ranks",
            plan.ranks()
        )))
    };
    driver.agree(checked, "distributed dRPA: the channels")?;
    // Tiles depend on the rows alone, not on the channel.
    let layout = plan.layout(0);
    let tiles: Vec<Vec<Section>> = (0..size).map(|r| tiles_of(&layout, r)).collect();
    let mut out = vec![0.0; n_freq];
    for f0 in (0..n_freq).step_by(plan.widths.freq_batch) {
        let f1 = (f0 + plan.widths.freq_batch).min(n_freq);
        let zeros = |t: &Section| vec![Array2::zeros((t.nrows(), t.ncols())); f1 - f0];
        let mut acc: Vec<Vec<Array2<f64>>> = tiles[me].iter().map(zeros).collect();
        for c in channels {
            add_channel(driver, c, f0..f1, &tiles[me], &mut acc)?;
        }
        let batch = &mut out[f0..f1];
        let how = (plan.shape.rows, plan.widths.planes, finish);
        let local = gathered_log_dets(driver, how, &tiles, &acc, batch)?;
        drop(acc);
        driver.settled_sum(local, batch, LOG_DET_SUM)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
