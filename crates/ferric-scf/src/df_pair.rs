//! Pair-major, Schwarz-sparse storage of the dressed three-index tensor: one
//! tensor for RI-J and DF-K (the default RI-JK route where it qualifies;
//! `FERRIC_DF_LAYOUT=aux` opts out).
//!
//! The aux-major RI-JK route ([`crate::df_j`], [`crate::df_k`]) holds two
//! tensors, the raw `(P|μν)` for J and the dressed `B = L⁻¹(P|μν)` for K, each
//! `[P][μν]` over every AO pair. This module holds ONE, AO-major:
//!
//! ```text
//!   B_μ[ν][P]   for ν ∈ sig(μ) = { ν : shell pair (μ, ν) survives Schwarz }
//! ```
//!
//! with `P` the fastest index, so the block of one `μ` is the column-major
//! `naux × |sig(μ)|` matrix BLAS wants and no contraction unpacks or repacks.
//!
//! * **Integrals** are generated pair-outer ([`PairMajor::fill`]): only kept
//!   shell pairs, only `ν ≤ μ`.
//! * **Dressing** is in place ([`PairMajor::dress`]): the Cholesky `L⁻¹` on
//!   the columns `ν ≤ μ`, one `DTRMM` per panel of consecutive `μ` (gathered
//!   into a small buffer), then a mirror to `ν > μ`. `naux² · (kept lower
//!   pairs)` flops and no second tensor.
//! * **J** ([`PairMajor::build_j`]) is two `DGEMV` per `μ` on the dressed
//!   tensor, `J = Σ_P B_P (B_P · D)`: the same fit as `(P|μν) V⁻¹ (Q|λσ)`
//!   without a raw tensor or a metric solve per build.
//! * **K** ([`PairMajor::build_k_occ`]) half-transforms with one `DGEMM` per
//!   `μ` against the gathered rows `C[sig(μ)]`, then reduces `K = T Tᵀ` over
//!   the `(n, naux·nocc)` intermediate, one `DSYRK` per fixed chunk of its
//!   `(P, i)` index, the partials folded in chunk order. With
//!   `[scf] ri_k_local` set, the local route
//!   ([`local`](crate::df_pair::local)) replaces `C` by the pivoted Cholesky
//!   factor of `C Cᵀ` and works group by group on the functions near each
//!   group's vectors, within a stated error bound.
//!
//! # Several MPI ranks
//!
//! [`PairMajor::build_on`](crate::df_pair::PairMajor::build_on) spreads the tensor over the ranks by AUX row: each
//! rank holds `B_μ[ν][P]` for `P` in its band (`ParallelContext::aux_band`)
//! and every stored pair, so J and K are band-local (the `g_P` of J is
//! complete for the band's `P`) and each build ends with one all-reduce of
//! the `n × n` J or K ([`PairJ`](crate::df_pair::PairJ), `DfK`). The set-up is spread by ORBITAL
//! shell instead, since dressing mixes all `P`: each rank fills and dresses
//! the `ν ≤ μ` columns of a contiguous, cost-balanced range of shells
//! (`PairLayout::shell_ranges`), then one `MPI_Alltoallv` moves every
//! column's band rows to their rank, which mirrors them to `ν > μ`. Fill and
//! dressing scale with the rank count; the exchange moves the lower half of
//! the tensor once (`(R − 1)/R²` of it into each rank). Every held element is
//! the single-rank tensor's bit for bit; J and K differ from the single-rank
//! ones by the split of their sums over `P` only (measured `|ΔE| ≤ 6e-14` Ha,
//! water RHF at np 2 and 3: `tests/mpi_pair_major.rs`).
//!
//! # When memory does not hold it
//!
//! A run that asks for the local route ([`local`](crate::df_pair::local)) keeps
//! this tensor whatever the memory: its `ν ≤ μ` half then lives in bands of
//! aux rows in memory, on disk or recomputed, and J and K are summed band by
//! band (`df_pair_bands.rs`). Without the local route a tensor that does not
//! fit leaves the run on the aux-major tensors.
//!
//! # Error of the screen
//!
//! A dropped shell pair has `Q_μν · max_P Q_P ≤ thresh`
//! ([`PairLayout::schwarz`], the rule of
//! [`PairScreen`](ferric_integrals::three_index_source::PairScreen)), so every
//! raw `(P|μν)` of it is at most `thresh`; it is stored as zero. Kept pairs
//! are the unscreened build's integrals (same engine call and precision).
//!
//! # Determinism
//!
//! Every output element is produced by one BLAS call whose shape depends on
//! the layout only (`μ`, the fixed [`K_REDUCE_ROWS`], the aux block of
//! [`half_transform_rows`]) and partial sums are folded in a fixed order, so
//! J and K are bit-identical across rayon thread counts at one BLAS thread.
//!
//! [`PairMajor::fill`]: crate::df_pair::PairMajor::fill
//! [`PairMajor::dress`]: crate::df_pair::PairMajor::dress
//! [`PairMajor::build_j`]: crate::df_pair::PairMajor::build_j
//! [`PairMajor::build_k_occ`]: crate::df_pair::PairMajor::build_k_occ
//! [`PairLayout::schwarz`]: crate::df_pair::PairLayout::schwarz
//! [`K_REDUCE_ROWS`]: crate::df_pair::K_REDUCE_ROWS
//! [`half_transform_rows`]: crate::df_pair::half_transform_rows

#[path = "df_pair_bands.rs"]
mod bands;
#[path = "df_pair_local.rs"]
pub mod local;

use crate::fock_assembly::JkBudget;
pub(crate) use crate::rank_agree::{agree_ok, agree_plan};
use ferric_core::blas_ffi::{dgemm_, dgemv_, dsyrk_, dtrmm_};
use ferric_core::config::{ThreadOverride, ThreadOverrideGuard};
use ferric_core::memory::pool::Reservation;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::{packed_len, PairCut, PairOrder, ShellPairSet, Triangle};
use ferric_integrals::threeindex::for_each_eri3_engine;
use ndarray::{Array2, Array3, ArrayViewMut3};
use rayon::prelude::*;
use std::sync::Arc;

/// A context with one rank and no MPI world: the single-rank set-up.
fn serial() -> ParallelContext {
    ParallelContext::for_rank(0, 1)
}

/// Pool label of the resident tensor.
const PAIR_TENSOR_LABEL: &str = "DF pair-major dressed B[mu][nu][P]";

/// Rows of the half-transformed intermediate one K-reduction DSYRK reads.
/// Fixed (never the thread count): the chunks set K's summation order.
pub const K_REDUCE_ROWS: usize = 2048;

/// Bytes the half-transformed intermediate `T` of one aux block may take.
/// Fixed, so the aux blocks (and with them K's summation order) depend on
/// `(n, nocc)` only.
const HALF_TRANSFORM_BYTES: usize = 256 * 1024 * 1024;

/// Aux rows per half-transform block for an `n × nocc` factor: as many as
/// keep `T` (`n · nocc · rows` doubles) within a fixed 256 MiB, at
/// least one.
pub fn half_transform_rows(n: usize, nocc: usize, naux: usize) -> usize {
    (HALF_TRANSFORM_BYTES / (n * nocc * 8).max(1)).clamp(1, naux.max(1))
}

/// Which AO pairs the pair-major tensor stores: per function `μ` the
/// ascending list `sig(μ)` of partners, decided per shell pair.
#[derive(Debug, Clone)]
pub struct PairLayout {
    nao: usize,
    /// `sig[sig_start[μ]..sig_start[μ + 1]]`: the partners of `μ`, ascending.
    /// For a [`Self::full`] layout, the one list `0..nao` every `μ` shares.
    sig: Vec<u32>,
    sig_start: Vec<usize>,
    /// Partners `ν ≤ μ` of each `μ` (a prefix of its list).
    n_lower: Vec<u32>,
    /// Per shell `s1`: its kept partner shells, ascending, and for each the
    /// position of its first function inside `sig(μ)` of any `μ ∈ s1`. For a
    /// [`Self::full`] layout, the one list every shell shares.
    shell_partners: Vec<Vec<(u32, u32)>>,
    /// Every pair kept, the lists above held once ([`Self::full`]).
    full: bool,
    /// The shell sizes and AO offsets the layout was built for.
    shell_dims: Vec<usize>,
    shell_offs: Vec<usize>,
    kept_shell_pairs: usize,
    thresh: f64,
}

impl PairLayout {
    /// Keep shell pair `(s1, s2)` iff `Q[s1, s2] · q_aux_max > thresh`, with
    /// `Q` the operator's Schwarz table of `obs` and `q_aux_max` the largest
    /// `√(P|P)` of the same operator's aux metric. `thresh ≤ 0` keeps all.
    pub fn schwarz(
        op: Operator,
        obs: &PreparedBasis,
        q_aux_max: f64,
        thresh: f64,
    ) -> Result<Self, FerricError> {
        let q = ferric_integrals::schwarz::schwarz(op, obs)?;
        Ok(Self::from_shell_bounds(
            &q,
            obs.shell_dims(),
            obs.shell_offsets(),
            q_aux_max,
            thresh,
        ))
    }

    /// The pure part of [`Self::schwarz`]: the full square of shell pairs
    /// that [`PairCut::above`]`(thresh, [q_aux_max])` keeps (`thresh ≤ 0`
    /// keeps all). `q` must be symmetric (a Schwarz table is).
    pub fn from_shell_bounds(
        q: &Array2<f64>,
        dims: &[usize],
        offs: &[usize],
        q_aux_max: f64,
        thresh: f64,
    ) -> Self {
        let nsh = dims.len();
        let nao = (0..nsh).map(|s| offs[s] + dims[s]).max().unwrap_or(0);
        let set = ShellPairSet::build(
            q.view(),
            &PairCut::above(thresh, &[q_aux_max]),
            Triangle::Full,
            PairOrder::RowMajor,
        );
        let mut shell_partners = Vec::with_capacity(nsh);
        let mut sig = Vec::new();
        let mut sig_start = vec![0usize; nao + 1];
        let mut n_lower = vec![0u32; nao];
        let mut kept_shell_pairs = 0usize;
        for s1 in 0..nsh {
            let mut partners = Vec::new();
            let mut pos = 0u32;
            for &s2 in set.partners(s1) {
                partners.push((s2, pos));
                pos += dims[s2 as usize] as u32;
                kept_shell_pairs += usize::from(s2 as usize <= s1);
            }
            for i in 0..dims[s1] {
                let mu = offs[s1] + i;
                let mut lower = 0u32;
                for &(s2, _) in &partners {
                    let s2 = s2 as usize;
                    for j in 0..dims[s2] {
                        let nu = offs[s2] + j;
                        lower += u32::from(nu <= mu);
                        sig.push(nu as u32);
                    }
                }
                n_lower[mu] = lower;
                sig_start[mu + 1] = sig.len();
            }
            shell_partners.push(partners);
        }
        Self {
            nao,
            sig,
            sig_start,
            n_lower,
            shell_partners,
            shell_dims: dims.to_vec(),
            shell_offs: offs[..nsh].to_vec(),
            kept_shell_pairs,
            thresh,
            full: false,
        }
    }

    /// The layout that keeps every pair of the shells `dims` at the AO
    /// offsets `offs`: [`Self::from_shell_bounds`] with `thresh ≤ 0`, every
    /// accessor the same, but held in memory linear in the basis. Every
    /// function's partners are all functions and every shell's partners all
    /// shells, so each list is stored once and shared, instead of `n²` partner
    /// entries and `nsh²` shell pairs (4 n² + 8 nsh² bytes: over 1.5 GiB at
    /// 20,000 functions). What the aux-major fill over the ranks
    /// (`crate::df_aux_dist`) cuts and fills.
    pub fn full(dims: &[usize], offs: &[usize]) -> Self {
        let nsh = dims.len();
        let nao = (0..nsh).map(|s| offs[s] + dims[s]).max().unwrap_or(0);
        let mut partners = Vec::with_capacity(nsh);
        let mut pos = 0u32;
        for (s2, &d) in dims.iter().enumerate() {
            partners.push((s2 as u32, pos));
            pos += d as u32;
        }
        Self {
            nao,
            sig: (0..nao as u32).collect(),
            sig_start: (0..=nao).map(|mu| mu * nao).collect(),
            n_lower: (1..=nao as u32).collect(),
            shell_partners: vec![partners],
            shell_dims: dims.to_vec(),
            shell_offs: offs[..nsh].to_vec(),
            kept_shell_pairs: packed_len(nsh),
            thresh: 0.0,
            full: true,
        }
    }

    /// Bytes of the layout's own index (its lists), not of any tensor. Test
    /// hook: a [`Self::full`] layout's is linear in the basis.
    #[doc(hidden)]
    pub fn index_bytes(&self) -> usize {
        self.sig.capacity() * 4
            + (self.sig_start.capacity() + self.shell_dims.capacity() + self.shell_offs.capacity())
                * 8
            + self.n_lower.capacity() * 4
            + self
                .shell_partners
                .iter()
                .map(|p| p.capacity() * 8 + 24)
                .sum::<usize>()
    }

    /// The kept partner shells of `s1`, ascending, each with the position of
    /// its first function in the partner list of a function of `s1`.
    fn partner_shells(&self, s1: usize) -> &[(u32, u32)] {
        &self.shell_partners[if self.full { 0 } else { s1 }]
    }

    /// Whether this layout was built for exactly `obs`'s shell partition
    /// (sizes and AO offsets, shell by shell): what makes every column
    /// position [`PairMajor::fill`] writes lie inside its function's list.
    pub fn matches(&self, obs: &PreparedBasis) -> bool {
        let nsh = obs.nshells();
        self.shell_dims.as_slice() == obs.shell_dims()
            && obs.shell_offsets().len() >= nsh
            && self.shell_offs.as_slice() == &obs.shell_offsets()[..nsh]
    }

    /// AO functions.
    pub fn nao(&self) -> usize {
        self.nao
    }
    /// Stored `(μ, ν)` entries, both triangles (the tensor's column count).
    pub fn stored(&self) -> usize {
        self.sig_start[self.nao]
    }
    /// Stored entries with `ν ≤ μ`: what is computed and dressed.
    pub fn stored_lower(&self) -> usize {
        self.n_lower.iter().map(|&c| c as usize).sum()
    }
    /// Kept shell pairs `(s1, s2 ≤ s1)`.
    pub fn kept_shell_pairs(&self) -> usize {
        self.kept_shell_pairs
    }
    /// The screening threshold this layout was built with.
    pub fn thresh(&self) -> f64 {
        self.thresh
    }
    /// Bytes of the f64 tensor for `naux` auxiliary functions.
    pub fn tensor_bytes(&self, naux: usize) -> usize {
        self.stored().saturating_mul(naux).saturating_mul(8)
    }
    /// The partners of `mu`, ascending.
    pub fn partners(&self, mu: usize) -> &[u32] {
        if self.full {
            assert!(mu < self.nao, "pair layout: function {mu} of {}", self.nao);
            return &self.sig;
        }
        &self.sig[self.sig_start[mu]..self.sig_start[mu + 1]]
    }
    /// How many of [`Self::partners`] are `≤ mu` (its leading entries).
    pub fn lower_count(&self, mu: usize) -> usize {
        self.n_lower[mu] as usize
    }

    /// The functions `[μ_lo, μ_hi)` of the shells `[s_lo, s_hi)`.
    pub fn shell_functions(&self, (s_lo, s_hi): (usize, usize)) -> (usize, usize) {
        let at = |s: usize| self.shell_offs.get(s).copied().unwrap_or(self.nao);
        (at(s_lo), at(s_hi))
    }

    /// Stored `ν ≤ μ` entries of the functions of the shells `shells`: the
    /// columns their owner fills and dresses ([`Self::shell_ranges`]).
    pub fn lower_in(&self, shells: (usize, usize)) -> usize {
        let (m0, m1) = self.shell_functions(shells);
        self.n_lower[m0..m1].iter().map(|&c| c as usize).sum()
    }

    /// The most `rank` of `size` holds at once while the tensor of `naux` aux
    /// functions is built over the ranks ([`PairMajor::build_on`]), in bytes:
    /// its filled columns beside the broadcast copy of the `naux × naux`
    /// metric factor they are dressed with, then beside their packed send
    /// buffer, then the send and receive buffers of the exchange, then the
    /// received rows beside its band. `None` when one of the exchange's counts or offsets would not fit
    /// an MPI `int` (the set-up is then declined, by every rank alike: the
    /// counts are the layout's).
    pub fn rank_peak_bytes(&self, naux: usize, rank: usize, size: usize) -> Option<usize> {
        let ranges = self.shell_ranges(size);
        let mine = self.lower_in(ranges[rank]);
        let (p0, p1) = ferric_core::parallel::aux_band_for(naux, rank, size);
        let w = p1 - p0;
        let fits = |n: usize| i32::try_from(n).is_ok();
        let widest = (0..size)
            .map(|r| {
                let (q0, q1) = ferric_core::parallel::aux_band_for(naux, r, size);
                q1 - q0
            })
            .max()
            .unwrap_or(0);
        let recv = self.stored_lower().checked_mul(w)?;
        let send = mine.checked_mul(naux)?;
        if !(fits(send) && fits(recv) && fits(mine.checked_mul(widest)?)) {
            return None;
        }
        let band = self.stored().checked_mul(w)?;
        let factor = naux.checked_mul(naux)?;
        let peak = (send + factor)
            .max(2 * send)
            .max(send + recv)
            .max(recv + band);
        peak.checked_mul(8)
    }

    /// `size` contiguous shell ranges `[s_lo, s_hi)`, in rank order, covering
    /// every shell once, cut where the running count of stored `ν ≤ μ`
    /// entries (the columns the fill computes and the dressing multiplies,
    /// so the set-up cost) first reaches `r / size` of the total. A range may
    /// be empty. A function of the layout alone, so every rank computes the
    /// same ranges.
    pub fn shell_ranges(&self, size: usize) -> Vec<(usize, usize)> {
        self.split_shells((0, self.shell_dims.len()), size)
    }

    /// [`Self::shell_ranges`] of the shells `[s_lo, s_hi)` alone: `parts`
    /// contiguous ranges covering them, cut where the running count of their
    /// stored `ν ≤ μ` entries first reaches `r / parts` of their total (the
    /// rounds of a fill cut to a memory budget, `crate::df_aux_dist`).
    pub fn split_shells(&self, (s_lo, s_hi): (usize, usize), parts: usize) -> Vec<(usize, usize)> {
        let parts = parts.max(1);
        let mut cum = Vec::with_capacity(s_hi - s_lo);
        let mut at = 0usize;
        for s in s_lo..s_hi {
            at += self.lower_in((s, s + 1));
            cum.push(at);
        }
        let total = at as u128;
        let mut cuts = vec![s_lo];
        for r in 1..parts {
            // The first shell whose running count reaches r·total/parts ends
            // range r − 1.
            let goal = r as u128 * total;
            let s = cum.partition_point(|&c| (c as u128) * (parts as u128) < goal);
            let prev = *cuts.last().expect("starts with s_lo");
            cuts.push((s_lo + s + 1).min(s_hi).max(prev));
        }
        cuts.push(s_hi);
        cuts.windows(2).map(|w| (w[0], w[1])).collect()
    }
}

/// The dressed three-index tensor in the pair-major layout (module docs).
///
/// On several MPI ranks ([`PairMajor::build_on`]) each rank holds the aux
/// rows `[p0, p1)` of its band ([`ParallelContext::aux_band`]) for every
/// stored pair, and J, K and the unpacked blocks it returns are that band's
/// partial sums; the caller all-reduces them ([`PairJ`], `DfK`).
pub struct PairMajor {
    /// Rows of the whole fit: the metric's dimension, or the modes it keeps
    /// ([`PairMajor::fill_dress_modes`]).
    naux: usize,
    /// The aux rows held, `[p0, p1)`: `(0, naux)` on one rank.
    rows: (usize, usize),
    layout: Arc<PairLayout>,
    /// Empty when `bands` holds the tensor.
    /// `data[(sig_start[μ] + k)·w + P − p0] = B[P, μ, sig(μ)[k]]`, with
    /// `w = p1 − p0` the held rows.
    data: Vec<f64>,
    /// The tensor when memory does not hold it whole.
    bands: Option<bands::Bands>,
    /// The half-transformed intermediate of [`Self::build_k_occ`], reused.
    k_scratch: std::sync::Mutex<KScratch>,
    /// Norms over the held aux rows of each stored column, for the local
    /// route's screen (`local`); computed on first use.
    col_norms: std::sync::OnceLock<Vec<f64>>,
    /// Set when the tensor is held on column-rotated shells: every public
    /// entry point takes and returns parent-basis matrices.
    rot: Option<Rotation>,
    _charge: Option<Reservation>,
}

/// The retained K workspace and the pool charge for its capacity.
#[derive(Default)]
struct KScratch {
    buf: Vec<f64>,
    charge: Option<Reservation>,
}

/// The column rotation a [`PairMajor`] tensor is stored under: `χ = T χ'`.
struct Rotation {
    basis: ferric_integrals::contraction_rotation::RotatedBasis,
    /// `D' = Tᵀ D T`.
    forward: ferric_integrals::contraction_rotation::AoTranspose,
    /// Dense `T`, for `C' = Tᵀ C`.
    t: Array2<f64>,
}

/// A pair-major tensor screened but not yet filled ([`PairMajor::plan`]), with
/// its pool charge; dropping it releases the charge.
pub struct PairPlan<'b> {
    op: Operator,
    obs: &'b PreparedBasis,
    dfbs: &'b PreparedBasis,
    rot: Option<ferric_integrals::contraction_rotation::RotatedBasis>,
    layout: PairLayout,
    /// Distribute over these ranks ([`PairMajor::build_on`]); `None` on one.
    ctx: Option<ParallelContext>,
    charge: Option<Reservation>,
    /// Memory does not hold the tensor: keep it in these bands.
    bands: Option<bands::BandPlan>,
}

/// Why memory does not hold a pair-major tensor ([`PairPlan::hold`]).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Short {
    /// The numeric budget is smaller than these bytes, or the exchange over
    /// the ranks cannot move them (`usize::MAX`).
    Budget(usize),
    /// The numeric budget holds these bytes and live memory does not.
    Memory(usize),
    /// It holds this rank's share, and another rank's memory does not.
    OtherRank,
}

impl Short {
    /// Record that `site` took `chosen` for this reason.
    pub(crate) fn record(
        self,
        site: &'static str,
        chosen: String,
        budget: ferric_core::memory::BudgetResolution,
    ) {
        use ferric_core::memory::choices;
        let gb = |b: usize| b as f64 / 1e9;
        match self {
            Short::Budget(usize::MAX) => {
                let why = "the exchange over the ranks is too large for MPI's counts";
                choices::record_narrowed(site, chosen, budget, why);
            }
            Short::Budget(need) => {
                let why = format!(
                    "the pair-major tensor needs {:.3} GB of {:.3} GB",
                    gb(need),
                    gb(budget.bytes)
                );
                choices::record_narrowed(site, chosen, budget, why);
            }
            Short::Memory(need) => {
                let what = format!("{:.3} GB of the pair-major tensor", gb(need));
                choices::record_short(site, chosen, budget, &what);
            }
            Short::OtherRank => {
                let why = "another rank's memory does not hold its part of the tensor";
                choices::record_changed(site, chosen, budget, why);
            }
        }
    }
}

impl PairPlan<'_> {
    /// Charge the pool for the whole tensor of `naux` dressed rows (this
    /// rank's band of it on several ranks of `ctx`), or say why memory does
    /// not hold it.
    pub(crate) fn hold(
        &mut self,
        ctx: &ParallelContext,
        budget: JkBudget,
        naux: usize,
    ) -> Result<(), Short> {
        (self.charge, self.bands) = (None, None);
        let whole = self.layout.tensor_bytes(naux);
        let (need, held) = if ctx.reduces() {
            self.ctx = Some(*ctx);
            let (p0, p1) = ctx.aux_band(naux);
            let peak = self.layout.rank_peak_bytes(naux, ctx.rank, ctx.size);
            (
                peak.ok_or(Short::Budget(usize::MAX))?,
                self.layout.tensor_bytes(p1 - p0),
            )
        } else {
            (whole, whole)
        };
        if need > budget.numeric.bytes {
            return Err(Short::Budget(need));
        }
        self.charge = (need <= budget.live)
            .then(|| ferric_core::memory::pool::try_reserve_global(PAIR_TENSOR_LABEL, held))
            .flatten();
        match self.charge {
            Some(_) => Ok(()),
            None => Err(Short::Memory(need)),
        }
    }

    /// Keep the tensor of `naux` dressed rows in bands ([`bands`]) and record
    /// at `site` that `short` was the reason.
    pub(crate) fn band(
        &mut self,
        ctx: &ParallelContext,
        budget: JkBudget,
        naux: usize,
        (site, short): (&'static str, Short),
    ) {
        self.charge = None;
        self.ctx = ctx.reduces().then_some(*ctx);
        let (p0, p1) = self.held(naux);
        let plan = bands::BandPlan::new(&self.layout, p1 - p0, self.dfbs.nbasis(), budget);
        short.record(site, plan.describe(), budget.numeric);
        self.bands = Some(plan);
    }

    /// The aux rows of `naux` this rank holds.
    fn held(&self, naux: usize) -> (usize, usize) {
        self.ctx.map_or((0, naux), |c| c.aux_band(naux))
    }

    /// Fill and dress the planned tensor (`linv` as in [`PairMajor::dress`]).
    /// On several ranks a collective: every rank calls it, with the same
    /// plan, and holds rank 0's `linv` (broadcast) afterwards.
    pub fn build(self, linv: &Array2<f64>) -> Result<PairMajor, FerricError> {
        use ferric_core::timing::Stage;
        use ferric_integrals::contraction_rotation::DerivRotMutant;
        let PairPlan {
            op,
            obs,
            dfbs,
            rot,
            layout,
            ctx,
            charge,
            bands,
        } = self;
        let ints = rot.as_ref().map_or(obs, |r| &r.prep);
        let mut tensor = match ctx {
            _ if bands.is_some() => {
                let factor = bands::Factor::Cholesky(linv);
                PairMajor::fill_bands(ctx, op, (ints, dfbs), layout, factor, bands)?
            }
            Some(ctx) => {
                PairMajor::fill_dress_distributed(&ctx, op, (ints, dfbs), layout, linv, charge)?
            }
            None => {
                let t = Stage::start("dfpair:fill");
                let mut tensor = PairMajor::fill_charged(op, ints, dfbs, layout, charge)?;
                t.end();
                let t = Stage::start("dfpair:dress");
                tensor.dress(linv)?;
                t.end();
                tensor
            }
        };
        tensor.rot = rot.map(|basis| Rotation {
            forward: basis.ao_transpose(DerivRotMutant::None),
            t: basis.dense_t(),
            basis,
        });
        Ok(tensor)
    }

    /// Fill and dress the planned tensor with a rectangular factor: `m` is
    /// `(modes, naux)` with `MᵀM` the (truncated) inverse metric, and the
    /// tensor holds `modes` rows ([`PairMajor::fill_dress_modes`]). The plan
    /// must have been made for `modes` rows ([`PairMajor::plan_rows`]) on one
    /// rank.
    pub(crate) fn build_modes(self, m: &Array2<f64>) -> Result<PairMajor, FerricError> {
        use ferric_integrals::contraction_rotation::DerivRotMutant;
        let PairPlan {
            op,
            obs,
            dfbs,
            rot,
            layout,
            ctx,
            charge,
            bands,
        } = self;
        if ctx.is_some() {
            return Err(FerricError::General(
                "pair-major modes: the rectangular dressing runs on one rank".into(),
            ));
        }
        let ints = rot.as_ref().map_or(obs, |r| &r.prep);
        let mut tensor = if bands.is_some() {
            let factor = bands::Factor::Modes(m);
            PairMajor::fill_bands(None, op, (ints, dfbs), layout, factor, bands)?
        } else {
            PairMajor::fill_dress_modes(op, (ints, dfbs), layout, m, charge)?
        };
        tensor.rot = rot.map(|basis| Rotation {
            forward: basis.ao_transpose(DerivRotMutant::None),
            t: basis.dense_t(),
            basis,
        });
        Ok(tensor)
    }
}

impl std::fmt::Debug for PairMajor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PairMajor")
            .field("naux", &self.naux)
            .field("nao", &self.layout.nao)
            .field("stored", &self.layout.stored())
            .field("thresh", &self.layout.thresh)
            .finish()
    }
}

/// A `*mut f64` shared with rayon workers that write disjoint regions.
#[derive(Clone, Copy)]
struct SharedMut(*mut f64);

impl SharedMut {
    /// The pointer. A method, so a closure captures the whole (`Sync`)
    /// wrapper and not its raw-pointer field.
    fn ptr(self) -> *mut f64 {
        self.0
    }
}
// SAFETY: every user documents why its writes are disjoint.
unsafe impl Send for SharedMut {}
unsafe impl Sync for SharedMut {}

/// Whether `data` holds the `ν ≤ μ` columns (each `ld` long) of every `μ` in
/// `[m0, m1)` at `starts[μ − m0]`: what every raw-pointer kernel below trusts.
fn lower_columns_fit(
    layout: &PairLayout,
    (m0, m1): (usize, usize),
    starts: &[usize],
    ld: usize,
    len: usize,
) -> bool {
    starts.len() >= m1 - m0
        && (m0..m1).all(|mu| (starts[mu - m0] + layout.lower_count(mu)) * ld <= len)
}

/// Raw `(P|μν)` of the kept pairs `ν ≤ μ` of the functions of `shells`,
/// every aux row: column `k` of `μ` at `data[(starts[μ − μ_lo] + k)·naux..]`
/// (`μ_lo` the first function of `shells`). Parallel over the orbital shell
/// `s1`, which owns the columns of its functions; the same engine calls in
/// the same order for any `starts`, so a column is bitwise the same wherever
/// it lands.
fn fill_lower(
    op: Operator,
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    layout: &PairLayout,
    shells: (usize, usize),
    starts: &[usize],
    data: &mut [f64],
) -> Result<(), FerricError> {
    let naux = dfbs.nbasis();
    let mus = layout.shell_functions(shells);
    if !lower_columns_fit(layout, mus, starts, naux, data.len()) {
        return Err(FerricError::General(
            "pair-major fill: the column map does not fit the buffer".into(),
        ));
    }
    let base = SharedMut(data.as_mut_ptr());
    let (dims, offs) = (obs.shell_dims(), obs.shell_offsets());
    let (dims_df, offs_df) = (dfbs.shell_dims(), dfbs.shell_offsets());
    let kept: usize = (shells.0..shells.1)
        .map(|s1| {
            layout
                .partner_shells(s1)
                .iter()
                .filter(|&&(s2, _)| s2 as usize <= s1)
                .count()
        })
        .sum();
    let parallel = dfbs.nshells() * kept >= ferric_integrals::threeindex::PAR_ERI3_TRIPLE_THRESHOLD;
    let m_lo = mus.0;
    for_each_eri3_engine(
        (op, obs, dfbs),
        parallel,
        shells.1 - shells.0,
        |eng, empty, idx| -> Result<(), FerricError> {
            let s1 = shells.0 + idx;
            let (n1, m0) = (dims[s1], offs[s1]);
            for &(s2, pos) in layout.partner_shells(s1) {
                let (s2, pos) = (s2 as usize, pos as usize);
                if s2 > s1 {
                    break;
                }
                if empty.contains(s1, s2) {
                    continue; // null for every aux shell
                }
                let n2 = dims[s2];
                for sp in 0..dfbs.nshells() {
                    let Some(block) = eng.compute_eri3(obs, dfbs, sp, s1, s2) else {
                        continue;
                    };
                    let (np, pbase) = (dims_df[sp], offs_df[sp]);
                    for i in 0..n1 {
                        let col0 = starts[m0 + i - m_lo] + pos;
                        let jmax = if s2 == s1 { i + 1 } else { n2 };
                        for j in 0..jmax {
                            // SAFETY: shell `s1` owns the columns of its
                            // functions, one task per `s1`; `pos + j` is a
                            // `ν ≤ μ` position, so `col0 + j` is inside the
                            // columns `lower_columns_fit` checked, and
                            // `pbase + p < naux`.
                            let dst = unsafe { base.ptr().add((col0 + j) * naux + pbase) };
                            for p in 0..np {
                                unsafe { *dst.add(p) = block[(p * n1 + i) * n2 + j] };
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )
}

/// Refuse a metric factor that is not `(naux, naux)` for a tensor of `naux`
/// aux rows, before anything is dressed: [`dress_lower`] alone checks only
/// that its factor is square and that the columns fit the buffer at the
/// factor's own stride, which a too-small square factor also passes.
fn check_factor(what: &str, m: &Array2<f64>, naux: usize) -> Result<(), FerricError> {
    if m.dim() != (naux, naux) {
        return Err(FerricError::General(format!(
            "{what}: the metric factor is {:?}, expected ({naux}, {naux})",
            m.dim()
        )));
    }
    Ok(())
}

/// Columns of every dressing `DTRMM` call (fixed: never the layout, the
/// thread count or the rank's shells). The `ν ≤ μ` columns of consecutive
/// `μ` are gathered, in `μ` order, into calls of exactly this many columns
/// (the last one zero-padded). A call packs the whole `naux × naux` factor
/// once, so the old one call per `μ` (a few hundred columns) spent about as
/// long packing `L⁻¹` as multiplying by it at `naux` in the thousands. The
/// fixed width is what keeps a column's bits independent of which other
/// columns share its call: OpenBLAS forms a column's sums the same way at a
/// fixed `n` wherever the column sits, but not across different `n`, so the
/// shell ranges of an MPI set-up (`LowerColumns`) reproduce the single-rank
/// tensor bit for bit.
pub(crate) const DRESS_CALL_COLS: usize = 512;

/// Raw `(P|μν)` bytes generated at once by [`PairMajor::fill_dress_modes`].
/// Fixed, so the blocks depend on the layout only.
const MODES_RAW_BYTES: usize = 256 * 1024 * 1024;

/// One `DTRMM` call of [`dress_lower`]: its pieces `(μ, first column of μ,
/// columns)`, in order, filling at most [`DRESS_CALL_COLS`] columns.
type DressCall = Vec<(usize, usize, usize)>;

/// The calls that dress the `ν ≤ μ` columns of `mus`: their concatenation in
/// `μ` order, cut every [`DRESS_CALL_COLS`] columns (a `μ` may span calls).
fn dress_calls(layout: &PairLayout, mus: (usize, usize)) -> Vec<DressCall> {
    let mut calls = Vec::new();
    let mut call: DressCall = Vec::new();
    let mut held = 0usize;
    for mu in mus.0..mus.1 {
        let n = layout.n_lower[mu] as usize;
        let mut k = 0usize;
        while k < n {
            let take = (n - k).min(DRESS_CALL_COLS - held);
            call.push((mu, k, take));
            (k, held) = (k + take, held + take);
            if held == DRESS_CALL_COLS {
                calls.push(std::mem::take(&mut call));
                held = 0;
            }
        }
    }
    if !call.is_empty() {
        calls.push(call);
    }
    calls
}

/// `B_μ[:, ν ≤ μ] ← L⁻¹ B_μ[:, ν ≤ μ]` in place for every `μ` in `mus`
/// (columns at `starts[μ − μ_lo]`, `naux` long). `linv` is the row-major
/// lower triangular `L⁻¹` of `V = L Lᵀ`. The columns are dressed by the
/// fixed-width calls of [`dress_calls`]: gathered into one column-major
/// block, one `DTRMM`, scattered back. A column's result depends on its own
/// values and `linv` only, not on where else the tensor lives or how many
/// threads run.
#[allow(clippy::manual_c_str_literals)] // byte literals match the *const u8 BLAS args
fn dress_lower(
    linv: &Array2<f64>,
    layout: &PairLayout,
    mus: (usize, usize),
    starts: &[usize],
    data: &mut [f64],
) -> Result<(), FerricError> {
    let naux = linv.nrows();
    if linv.ncols() != naux || !lower_columns_fit(layout, mus, starts, naux, data.len()) {
        return Err(FerricError::General(format!(
            "pair-major dress: the metric factor is {:?}, which does not fit the {} held values",
            linv.dim(),
            data.len()
        )));
    }
    if naux == 0 {
        return Ok(());
    }
    let linv = linv.as_standard_layout();
    let lptr = linv.as_ptr() as usize;
    let base = SharedMut(data.as_mut_ptr());
    // Column `k` of `mu`'s block: `naux` values at `(starts[mu − mus.0] + k)·naux`,
    // inside `data` (checked above) and in no other `mu`'s block.
    let column = |mu: usize, k: usize| -> *mut f64 {
        // SAFETY: see above.
        unsafe { base.ptr().add((starts[mu - mus.0] + k) * naux) }
    };
    let width = DRESS_CALL_COLS;
    dress_calls(layout, mus)
        .into_par_iter()
        .for_each_init(Vec::new, |buf: &mut Vec<f64>, call| {
            buf.resize(naux * width, 0.0);
            let mut at = 0usize;
            for &(mu, k, n) in &call {
                // SAFETY: each piece belongs to this call only (the calls
                // partition the columns), `n` columns from column `k` of `mu`.
                let src = unsafe { std::slice::from_raw_parts(column(mu, k), n * naux) };
                buf[at..at + n * naux].copy_from_slice(src);
                at += n * naux;
            }
            // The padding of a short (last) call: zero, whatever an earlier
            // call of this worker left there.
            buf[at..].fill(0.0);
            let (m, n) = (naux as i32, width as i32);
            let one = 1.0f64;
            // The row-major lower `L⁻¹` is the column-major UPPER `(L⁻¹)ᵀ`, so
            // `L⁻¹ X` is `Aᵀ X` with `A` upper.
            // SAFETY: `buf` holds `naux × width` column-major values.
            unsafe {
                dtrmm_(
                    b"L\0".as_ptr(),
                    b"U\0".as_ptr(),
                    b"T\0".as_ptr(),
                    b"N\0".as_ptr(),
                    &m,
                    &n,
                    &one,
                    lptr as *const f64,
                    &m,
                    buf.as_mut_ptr(),
                    &m,
                );
            }
            let mut at = 0usize;
            for &(mu, k, n) in &call {
                // SAFETY: as for the gather.
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr().add(at), column(mu, k), n * naux)
                };
                at += n * naux;
            }
        });
    Ok(())
}

/// Copy every `ν > μ` column of a whole-layout tensor (`data[(sig_start[μ] +
/// k)·ld..]`, `ld` rows per column) from its `ν ≤ μ` mirror.
fn mirror_upper(layout: &PairLayout, ld: usize, data: &mut [f64]) {
    assert_eq!(
        data.len(),
        layout.stored() * ld,
        "pair-major mirror: tensor size"
    );
    let base = SharedMut(data.as_mut_ptr());
    (0..layout.nao).into_par_iter().for_each(|mu| {
        let partners = layout.partners(mu);
        for (k, &nu) in partners.iter().enumerate().skip(layout.lower_count(mu)) {
            let nu = nu as usize;
            let lower = &layout.partners(nu)[..layout.lower_count(nu)];
            let pos = lower
                .binary_search(&(mu as u32))
                .expect("the pair layout is symmetric");
            // SAFETY: the source is a `ν ≤ μ'` column (never written here),
            // the destination a `ν > μ` column of `mu` (written by this task
            // only); both are `ld` long and inside the checked tensor.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    base.ptr().add((layout.sig_start[nu] + pos) * ld) as *const f64,
                    base.ptr().add((layout.sig_start[mu] + k) * ld),
                    ld,
                );
            }
        }
    });
}

/// The `ν ≤ μ` columns one rank fills and dresses on several ranks: those of
/// the functions `[μ_lo, μ_hi)` of its shells, every aux row, packed back to
/// back in `μ` order (no `ν > μ` columns, which the band mirrors later).
pub(crate) struct LowerColumns {
    shells: (usize, usize),
    mus: (usize, usize),
    /// First column of each of `mus`.
    starts: Vec<usize>,
    naux: usize,
    data: Vec<f64>,
}

impl LowerColumns {
    /// Fill the raw columns of `shells` ([`fill_lower`]).
    pub(crate) fn fill(
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        layout: &PairLayout,
        shells: (usize, usize),
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        let mus = layout.shell_functions(shells);
        let mut starts = Vec::with_capacity(mus.1 - mus.0);
        let mut at = 0usize;
        for mu in mus.0..mus.1 {
            starts.push(at);
            at += layout.lower_count(mu);
        }
        let mut data = ferric_core::memory::vec_zeros_huge_paged(at * naux);
        fill_lower(op, (obs, dfbs), layout, shells, &starts, &mut data)?;
        Ok(Self {
            shells,
            mus,
            starts,
            naux,
            data,
        })
    }

    /// Dress the columns in place ([`dress_lower`]).
    pub(crate) fn dress(
        &mut self,
        layout: &PairLayout,
        linv: &Array2<f64>,
    ) -> Result<(), FerricError> {
        check_factor("pair-major dress", linv, self.naux)?;
        dress_lower(linv, layout, self.mus, &self.starts, &mut self.data)
    }

    /// Dress the columns in place by a dense factor `m`: column `c` becomes
    /// `m · c` (the truncated `V^{-1/2}` of DF-K's eigen route, which is not
    /// triangular; [`Self::dress`] is the Cholesky route's DTRMM).
    pub(crate) fn dress_dense(&mut self, m: &Array2<f64>) -> Result<(), FerricError> {
        let naux = self.naux;
        check_factor("aux-major dress", m, naux)?;
        let cols = self.columns();
        let x = ndarray::ArrayView2::from_shape((cols, naux), &self.data[..cols * naux])
            .map_err(|e| FerricError::General(format!("aux-major dress: {e}")))?;
        // Row c of X Mᵀ is (M x_c)ᵀ.
        let out = x.dot(&m.t());
        self.data[..cols * naux].copy_from_slice(
            out.as_slice()
                .ok_or_else(|| FerricError::General("aux-major dress: layout".into()))?,
        );
        Ok(())
    }

    /// The columns dressed by the rectangular factor `m` (`modes × naux`,
    /// [`PairMajor::fill_dress_modes`]), `modes` rows each.
    fn dress_modes(self, layout: &PairLayout, m: &Array2<f64>) -> Result<Self, FerricError> {
        let modes = m.nrows();
        let mut data = ferric_core::memory::vec_zeros_huge_paged(self.columns() * modes);
        self.dress_modes_into(layout, m, &self.starts, &mut data)?;
        Ok(Self {
            naux: modes,
            data,
            ..self
        })
    }

    /// `m · c` for every held column `c`, column `k` of `μ` at
    /// `data[(starts[μ − μ_lo] + k)·modes..]`, by the fixed-width calls of
    /// [`dress_calls`]: a column's bits do not depend on where it lands.
    fn dress_modes_into(
        &self,
        layout: &PairLayout,
        m: &Array2<f64>,
        starts: &[usize],
        data: &mut [f64],
    ) -> Result<(), FerricError> {
        let (modes, naux) = m.dim();
        if naux != self.naux || !lower_columns_fit(layout, self.mus, starts, modes, data.len()) {
            return Err(FerricError::General(format!(
                "pair-major modes: the metric factor is {:?}, which does not fit {} aux rows \
                 and {} dressed values",
                m.dim(),
                self.naux,
                data.len()
            )));
        }
        if modes == 0 || naux == 0 {
            return Ok(());
        }
        let m = m.as_standard_layout();
        let mptr = m.as_ptr() as usize;
        let base = SharedMut(data.as_mut_ptr());
        dress_calls(layout, self.mus).into_par_iter().for_each_init(
            Vec::new,
            |buf: &mut Vec<f64>, call| {
                // Padded to the fixed width, as `dress_lower` does.
                buf.resize((naux + modes) * DRESS_CALL_COLS, 0.0);
                let (x, y) = buf.split_at_mut(naux * DRESS_CALL_COLS);
                let mut at = 0usize;
                for &(mu, k, n) in &call {
                    let c = (self.starts[mu - self.mus.0] + k) * naux;
                    x[at..at + n * naux].copy_from_slice(&self.data[c..c + n * naux]);
                    at += n * naux;
                }
                x[at..].fill(0.0);
                let (mi, ni, ki) = (modes as i32, DRESS_CALL_COLS as i32, naux as i32);
                let (one, zero) = (1.0f64, 0.0f64);
                // SAFETY: the row-major `modes × naux` factor is the
                // column-major `naux × modes` one, transposed here; `x` and
                // `y` hold DRESS_CALL_COLS columns.
                unsafe {
                    dgemm_(
                        c"T".as_ptr().cast(),
                        c"N".as_ptr().cast(),
                        &mi,
                        &ni,
                        &ki,
                        &one,
                        mptr as *const f64,
                        &ki,
                        x.as_ptr(),
                        &ki,
                        &zero,
                        y.as_mut_ptr(),
                        &mi,
                    );
                }
                let mut at = 0usize;
                for &(mu, k, n) in &call {
                    // SAFETY: columns `[k, k + n)` of `mu` belong to this
                    // call only and lie inside `data` (checked above).
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            y.as_ptr().add(at),
                            base.ptr().add((starts[mu - self.mus.0] + k) * modes),
                            n * modes,
                        );
                    }
                    at += n * modes;
                }
            },
        );
        Ok(())
    }

    /// Columns held.
    pub(crate) fn columns(&self) -> usize {
        self.data.len() / self.naux.max(1)
    }

    /// The send buffer of the exchange: for each band `[p0, p1)` in turn,
    /// rows `p0..p1` of every column, in column order.
    pub(crate) fn pack_bands(&self, layout: &PairLayout, bands: &[(usize, usize)]) -> Vec<f64> {
        debug_assert_eq!(layout.lower_in(self.shells), self.columns());
        let (cols, naux) = (self.columns(), self.naux);
        let total: usize = bands.iter().map(|&(p0, p1)| cols * (p1 - p0)).sum();
        let mut out = ferric_core::memory::vec_zeros_huge_paged(total);
        let mut at = 0usize;
        for &(p0, p1) in bands {
            let w = p1 - p0;
            out[at..at + cols * w]
                .par_chunks_mut(w.max(1))
                .enumerate()
                .for_each(|(c, dst)| dst.copy_from_slice(&self.data[c * naux + p0..c * naux + p1]));
            at += cols * w;
        }
        out
    }
}

/// Place the received band rows of every `ν ≤ μ` column into a whole-layout
/// tensor of `w` rows per column. `recv` holds, for each source rank's
/// shells (`ranges`, in rank order), its columns in `μ` order, `w` values
/// each: the [`LowerColumns::pack_bands`] segment for this band.
fn scatter_lower_band(
    layout: &PairLayout,
    ranges: &[(usize, usize)],
    w: usize,
    recv: &[f64],
    data: &mut [f64],
) {
    assert_eq!(
        recv.len(),
        layout.stored_lower() * w,
        "pair-major exchange: received size"
    );
    assert_eq!(
        data.len(),
        layout.stored() * w,
        "pair-major exchange: tensor size"
    );
    // Every function's first received value, in the (rank, μ) order of `recv`;
    // the ranges are contiguous and ascending, so that is plain μ order.
    debug_assert!(ranges.windows(2).all(|r| r[0].1 == r[1].0));
    let mut offs = Vec::with_capacity(layout.nao);
    let mut at = 0usize;
    for mu in 0..layout.nao {
        offs.push(at);
        at += layout.lower_count(mu) * w;
    }
    let base = SharedMut(data.as_mut_ptr());
    (0..layout.nao).into_par_iter().for_each(|mu| {
        let len = layout.lower_count(mu) * w;
        // SAFETY: the `ν ≤ μ` columns of `mu` are `sig_start[mu]·w ..` plus
        // `len`, inside `data` (checked size) and written by this task only.
        unsafe {
            std::ptr::copy_nonoverlapping(
                recv[offs[mu]..offs[mu] + len].as_ptr(),
                base.ptr().add(layout.sig_start[mu] * w),
                len,
            );
        }
    });
}

impl PairMajor {
    /// Raw `(P|μν)` for the kept pairs with `ν ≤ μ`; the `ν > μ` columns stay
    /// zero until [`Self::dress`] mirrors them. Parallel over the orbital
    /// shell `s1`, which owns the columns of its functions.
    pub fn fill(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        layout: PairLayout,
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        let charge = ferric_core::memory::pool::reserve_global(
            PAIR_TENSOR_LABEL,
            layout.tensor_bytes(naux),
        )?;
        Self::fill_charged(op, obs, dfbs, layout, Some(charge))
    }

    /// [`Self::fill`] with the tensor's pool charge already taken.
    fn fill_charged(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        layout: PairLayout,
        charge: Option<Reservation>,
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        // The raw-pointer scatter below trusts the layout's column positions,
        // so a layout built for another shell partition (equal AO counts are
        // not enough) is refused before any worker starts.
        if layout.nao != obs.nbasis() || !layout.matches(obs) {
            return Err(FerricError::General(format!(
                "pair-major fill: the layout ({} functions, {} shells) was not built for \
                 this orbital basis ({} functions, {} shells)",
                layout.nao,
                layout.shell_dims.len(),
                obs.nbasis(),
                obs.nshells()
            )));
        }
        let t = ferric_core::timing::Stage::start("dfpair:alloc");
        let mut data = ferric_core::memory::vec_zeros_huge_paged(layout.stored() * naux);
        t.end();
        let all = (0, obs.nshells());
        let t = ferric_core::timing::Stage::start("dfpair:fill-integrals");
        fill_lower(op, (obs, dfbs), &layout, all, &layout.sig_start, &mut data)?;
        t.end();
        Ok(Self {
            naux,
            rows: (0, naux),
            layout: layout.into(),
            data,
            bands: None,
            k_scratch: std::sync::Mutex::new(KScratch::default()),
            col_norms: std::sync::OnceLock::new(),
            rot: None,
            _charge: charge,
        })
    }

    /// Dress in place: `B_μ[:, ν ≤ μ] ← L⁻¹ B_μ[:, ν ≤ μ]`, then copy every
    /// `ν > μ` column from its mirror. `linv` is the row-major lower
    /// triangular `L⁻¹` of `V = L Lᵀ`
    /// ([`ferric_core::linalg::cholesky_inverse_lower`]). A tensor holding
    /// every aux row only (the dressing mixes them all).
    pub fn dress(&mut self, linv: &Array2<f64>) -> Result<(), FerricError> {
        let naux = self.naux;
        if self.rows != (0, naux) {
            return Err(FerricError::General(format!(
                "pair-major dress: the tensor holds aux rows {:?} of {naux}",
                self.rows
            )));
        }
        check_factor("pair-major dress", linv, naux)?;
        // The local route's cached column norms describe the tensor before
        // this rewrite.
        self.col_norms = std::sync::OnceLock::new();
        let t = ferric_core::timing::Stage::start("dfpair:dress-trmm");
        dress_lower(
            linv,
            &self.layout,
            (0, self.layout.nao),
            &self.layout.sig_start,
            &mut self.data,
        )?;
        t.end();
        let t = ferric_core::timing::Stage::start("dfpair:dress-mirror");
        mirror_upper(&self.layout, naux, &mut self.data);
        t.end();
        Ok(())
    }

    /// The tensor `B = M (P|μν)` for a rectangular factor `m` (`modes × naux`):
    /// raw columns are generated a block of shells at a time
    /// ([`MODES_RAW_BYTES`] of them), dressed out of place into the tensor's
    /// `modes` rows and dropped, so the undressed tensor is never held.
    ///
    /// For the truncated eigenfactor `M = λ^{-1/2} Uᵀ` of a metric with
    /// near-null modes (the long-range `erf(ωr)/r` one) `MᵀM` is the same
    /// truncated `V⁻¹` as the square `V^{-1/2}` gives, so K is the same, on
    /// `modes ≤ naux` rows. A column's bits depend on its own values and `m`
    /// only up to the fixed [`DRESS_CALL_COLS`] blocking, never on the thread
    /// count.
    fn fill_dress_modes(
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        layout: PairLayout,
        m: &Array2<f64>,
        charge: Option<Reservation>,
    ) -> Result<Self, FerricError> {
        use ferric_core::timing::Stage;
        let (modes, naux) = m.dim();
        if naux != dfbs.nbasis() || !layout.matches(obs) {
            return Err(FerricError::General(format!(
                "pair-major modes: the metric factor is {:?} for {} aux functions, or the \
                 layout was built for another orbital basis",
                m.dim(),
                dfbs.nbasis()
            )));
        }
        let mut data = ferric_core::memory::vec_zeros_huge_paged(layout.stored() * modes);
        let raw_bytes = layout.stored_lower() * naux * 8;
        let blocks = layout.split_shells(
            (0, obs.nshells()),
            raw_bytes.div_ceil(MODES_RAW_BYTES).max(1),
        );
        // Soft: the block is a small fixed size beside the tensor.
        let _scratch = ferric_core::memory::pool::try_reserve_global(
            "DF pair-major raw block",
            MODES_RAW_BYTES.min(raw_bytes),
        );
        for shells in blocks {
            let t = Stage::start("dfpair:fill");
            let raw = LowerColumns::fill(op, (obs, dfbs), &layout, shells)?;
            t.end();
            let t = Stage::start("dfpair:dress");
            raw.dress_modes_into(&layout, m, &layout.sig_start[raw.mus.0..], &mut data)?;
            t.end();
        }
        let t = Stage::start("dfpair:dress-mirror");
        mirror_upper(&layout, modes, &mut data);
        t.end();
        Ok(Self {
            naux: modes,
            rows: (0, modes),
            layout: layout.into(),
            data,
            bands: None,
            k_scratch: std::sync::Mutex::new(KScratch::default()),
            col_norms: std::sync::OnceLock::new(),
            rot: None,
            _charge: charge,
        })
    }

    /// The set-up on several ranks ([`PairMajor::build_on`]): this rank fills
    /// and dresses the `ν ≤ μ` columns of its shells
    /// ([`PairLayout::shell_ranges`]) for every aux row, then one
    /// `MPI_Alltoallv` hands every rank the rows of its aux band of every
    /// such column, and each rank mirrors its band to `ν > μ`. Every held
    /// element is the single-rank tensor's bit for bit when every rank
    /// dresses with the same `linv`, which is why rank 0's is broadcast
    /// first. `charge` is this rank's band.
    fn fill_dress_distributed(
        ctx: &ParallelContext,
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        layout: PairLayout,
        linv: &Array2<f64>,
        charge: Option<Reservation>,
    ) -> Result<Self, FerricError> {
        use ferric_core::timing::Stage;
        let (naux, size, rank) = (dfbs.nbasis(), ctx.size, ctx.rank);
        // Every rank built its layout alone; the exchange below trusts them
        // to be one layout. Checked collectively, so all ranks fail together.
        for (what, v) in [
            ("stored entries", layout.stored()),
            ("kept shell pairs", layout.kept_shell_pairs()),
        ] {
            let (hi, lo) = ctx.all_reduce_extremes(v as f64);
            if hi != lo {
                return Err(FerricError::General(format!(
                    "pair-major MPI set-up: the ranks screened different pair layouts \
                     ({lo} vs {hi} {what})"
                )));
            }
        }
        // The broadcast below moves `naux²` values: every rank must pass
        // that count (a mismatched one is an MPI type-signature error or a
        // hang), so the shape is agreed before it, not checked after.
        let shape = check_factor("pair-major MPI set-up", linv, naux);
        agree_ok(ctx, shape, "pair-major MPI set-up: the metric factor")?;
        let mut linv = linv.as_standard_layout().into_owned();
        ctx.broadcast_from_root(linv.as_slice_mut().expect("standard layout"));
        let ranges = layout.shell_ranges(size);
        let bands: Vec<(usize, usize)> = (0..size)
            .map(|r| ferric_core::parallel::aux_band_for(naux, r, size))
            .collect();
        let t = Stage::start("dfpair:fill");
        let mine = LowerColumns::fill(op, (obs, dfbs), &layout, ranges[rank]);
        t.end();
        let t = Stage::start("dfpair:dress");
        let t2 = Stage::start("dfpair:dress-trmm");
        let mine = mine.and_then(|mut m| m.dress(&layout, &linv).map(|()| m));
        t2.end();
        // The copy is live through the fill and the dressing only
        // ([`PairLayout::rank_peak_bytes`]).
        drop(linv);
        // A rank whose fill or dressing failed must not leave the others in
        // the exchange.
        let mine = agree_ok(ctx, mine, "pair-major MPI set-up")?;
        let send_counts: Vec<usize> = bands
            .iter()
            .map(|&(p0, p1)| mine.columns() * (p1 - p0))
            .collect();
        let (p0, p1) = bands[rank];
        let recv_counts: Vec<usize> = ranges
            .iter()
            .map(|&r| layout.lower_in(r) * (p1 - p0))
            .collect();
        let t3 = Stage::start("dfpair:exchange");
        let send = mine.pack_bands(&layout, &bands);
        drop(mine);
        let recv = ctx.all_to_all_varcount(send, &send_counts, &recv_counts)?;
        t3.end();
        let band = Self::from_lower_band(naux, (p0, p1), layout, &ranges, &recv, charge);
        t.end();
        Ok(band)
    }

    /// The tensor kept in `plan`'s bands ([`bands`]), this rank's rows of it on
    /// several ranks of `ctx`: each fills every column for itself (no
    /// exchange) and dresses with rank 0's factor.
    fn fill_bands(
        ctx: Option<ParallelContext>,
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        layout: PairLayout,
        factor: bands::Factor<'_>,
        plan: Option<bands::BandPlan>,
    ) -> Result<Self, FerricError> {
        let what = "pair-major band set-up";
        let plan = plan.ok_or_else(|| FerricError::General(format!("{what}: no bands planned")))?;
        let layout = Arc::new(layout);
        let (naux, shape) = match factor {
            bands::Factor::Cholesky(m) => (m.nrows(), check_factor(what, m, dfbs.nbasis())),
            bands::Factor::Modes(m) => (m.nrows(), Ok(())),
        };
        let rows = ctx.map_or((0, naux), |c| c.aux_band(naux));
        let bands = match (&ctx, factor) {
            (Some(ctx), bands::Factor::Cholesky(linv)) => {
                // As in `fill_dress_distributed`: the shape before the broadcast.
                agree_ok(ctx, shape, "pair-major band set-up: the metric factor")?;
                let mut linv = linv.as_standard_layout().into_owned();
                ctx.broadcast_from_root(linv.as_slice_mut().expect("standard layout"));
                let factor = bands::Factor::Cholesky(&linv);
                let built = bands::Bands::build(op, (obs, dfbs), &layout, rows, factor, &plan);
                agree_ok(ctx, built, what)?
            }
            _ => {
                shape?;
                bands::Bands::build(op, (obs, dfbs), &layout, rows, factor, &plan)?
            }
        };
        Ok(Self {
            naux,
            rows,
            layout,
            data: Vec::new(),
            bands: Some(bands),
            k_scratch: std::sync::Mutex::new(KScratch::default()),
            col_norms: std::sync::OnceLock::new(),
            rot: None,
            _charge: plan.into_charge(),
        })
    }

    /// The band `rows` of the tensor from the received `ν ≤ μ` rows
    /// ([`scatter_lower_band`]), mirrored to `ν > μ`.
    fn from_lower_band(
        naux: usize,
        rows: (usize, usize),
        layout: impl Into<Arc<PairLayout>>,
        ranges: &[(usize, usize)],
        recv: &[f64],
        charge: impl Into<Option<Reservation>>,
    ) -> Self {
        let layout: Arc<PairLayout> = layout.into();
        let w = rows.1 - rows.0;
        let mut data = ferric_core::memory::vec_zeros_huge_paged(layout.stored() * w);
        scatter_lower_band(&layout, ranges, w, recv, &mut data);
        let t = ferric_core::timing::Stage::start("dfpair:dress-mirror");
        mirror_upper(&layout, w, &mut data);
        t.end();
        Self {
            naux,
            rows,
            layout,
            data,
            bands: None,
            k_scratch: std::sync::Mutex::new(KScratch::default()),
            col_norms: std::sync::OnceLock::new(),
            rot: None,
            _charge: charge.into(),
        }
    }

    /// Auxiliary functions of the whole fit (the held rows are
    /// [`Self::rows`]).
    pub fn naux(&self) -> usize {
        self.naux
    }
    /// The aux rows `[p0, p1)` this tensor holds: all of them on one rank,
    /// this rank's band on several.
    pub fn rows(&self) -> (usize, usize) {
        self.rows
    }
    /// The held rows of the stored column `k` of `mu` (`B[p0..p1, μ,
    /// sig(μ)[k]]`) of a tensor held whole. Test hook.
    #[doc(hidden)]
    pub fn column_for_test(&self, mu: usize, k: usize) -> &[f64] {
        let w = self.held();
        let c = self.layout.sig_start[mu] + k;
        &self.data[c * w..(c + 1) * w]
    }
    /// The dense column rotation `T` (`χ = T χ'`) the tensor is stored
    /// under, `None` on unrotated shells. Test hook.
    #[doc(hidden)]
    pub fn rotation_t_for_test(&self) -> Option<&Array2<f64>> {
        self.rot.as_ref().map(|r| &r.t)
    }
    /// Held aux rows (the leading dimension of every block).
    fn held(&self) -> usize {
        self.rows.1 - self.rows.0
    }
    /// AO functions.
    pub fn nao(&self) -> usize {
        self.layout.nao
    }
    /// The stored pairs.
    pub fn layout(&self) -> &PairLayout {
        &self.layout
    }
    /// Bytes of the tensor in memory.
    pub fn bytes(&self) -> usize {
        self.data.len() * 8 + self.bands.as_ref().map_or(0, bands::Bands::resident_bytes)
    }
    /// Whether memory did not hold the tensor and it is kept in bands.
    pub fn is_banded(&self) -> bool {
        self.bands.is_some()
    }

    fn block_ptr(&self, mu: usize) -> *const f64 {
        // In bounds: `sig_start[mu] ≤ stored`, and the tensor is `stored·w`.
        unsafe {
            self.data
                .as_ptr()
                .add(self.layout.sig_start[mu] * self.held())
        }
    }

    /// Write the held aux rows `[p0, p1)` (counted from the first held row,
    /// [`Self::rows`]) as the dense symmetric `(p1 − p0, n, n)`
    /// block the aux-major consumers read, in the PARENT AO basis; dropped
    /// pairs are zero (before the back-transform, when the tensor is held on
    /// rotated shells).
    ///
    /// On unrotated shells only the stored pairs are written, so `out` must
    /// already hold zeros at every dropped pair: a freshly zeroed block, or
    /// one an earlier call on this tensor wrote. On rotated shells every
    /// element is written. `rows` is the rotated case's pair-row workspace,
    /// kept by the caller across blocks (re-zeroed here); it is not touched
    /// on unrotated shells. Each task of the parallel scatters owns one `μ`
    /// and writes only its elements, so the block is the serial one bit for
    /// bit.
    pub(crate) fn unpack_square(
        &self,
        p0: usize,
        p1: usize,
        out: &mut Array3<f64>,
        rows: &mut Vec<f64>,
    ) -> Result<(), FerricError> {
        assert!(
            p0 <= p1 && p1 <= self.held(),
            "pair-major unpack: rows outside the held band"
        );
        match &self.bands {
            Some(bands) => bands.unpack(self, (p0, p1), out.view_mut(), rows),
            None => self.unpack_rows(self.rot.as_ref(), (p0, p1), out.view_mut(), rows),
        }
    }

    /// [`Self::unpack_square`] of a tensor held whole, on the shells `rot`
    /// rotated.
    fn unpack_rows(
        &self,
        rot: Option<&Rotation>,
        (p0, p1): (usize, usize),
        mut out: ArrayViewMut3<'_, f64>,
        rows: &mut Vec<f64>,
    ) -> Result<(), FerricError> {
        let (n, naux, w) = (self.layout.nao, self.held(), p1 - p0);
        assert_eq!(out.dim(), (w, n, n), "pair-major unpack: block shape");
        assert!(out.is_standard_layout(), "pair-major unpack: block layout");
        let nn = n * n;
        let base = SharedMut(out.as_mut_ptr());
        let Some(rot) = rot else {
            (0..n).into_par_iter().for_each(|mu| {
                let col0 = self.layout.sig_start[mu];
                for (k, &nu) in self.layout.partners(mu).iter().enumerate() {
                    let col = &self.data[(col0 + k) * naux + p0..(col0 + k) * naux + p1];
                    for (p, &v) in col.iter().enumerate() {
                        // SAFETY: element `(p, mu, nu)` of the standard-layout
                        // `(w, n, n)` block; only this task writes row `mu`.
                        unsafe { *base.ptr().add(p * nn + mu * n + nu as usize) = v };
                    }
                }
            });
            return Ok(());
        };
        // Pair rows `(μ n + ν, P)`, the layout the rotation's own
        // back-transform takes: `B_P = T B'_P Tᵀ` for every P at once. The
        // dropped pairs' rows must be zero going in.
        rows.clear();
        rows.resize(nn * w, 0.0);
        rows.par_chunks_mut(n * w)
            .enumerate()
            .for_each(|(mu, rows_mu)| {
                let col0 = self.layout.sig_start[mu];
                for (k, &nu) in self.layout.partners(mu).iter().enumerate() {
                    let src = &self.data[(col0 + k) * naux + p0..(col0 + k) * naux + p1];
                    let dst = nu as usize * w;
                    rows_mu[dst..dst + w].copy_from_slice(src);
                }
            });
        rot.basis.back_transform_pair_rows(rows, w)?;
        let rows: &[f64] = rows;
        (0..n).into_par_iter().for_each(|mu| {
            for nu in 0..n {
                let src = &rows[(mu * n + nu) * w..(mu * n + nu + 1) * w];
                for (p, &v) in src.iter().enumerate() {
                    // SAFETY: as above; every element of row `mu` is written.
                    unsafe { *base.ptr().add(p * nn + mu * n + nu) = v };
                }
            }
        });
        Ok(())
    }

    /// `J[μν] = Σ_P B[P,μν] g_P`, `g_P = Σ_λσ B[P,λσ] D[λσ]`, for any `D`
    /// (only its symmetric part contributes). `j` is overwritten. With the
    /// tensor on rotated shells: `J = T J'(Tᵀ D T) Tᵀ`. A band
    /// ([`Self::rows`] not every row) gives its partial `Σ_{P ∈ band}`.
    pub fn build_j(&self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<(), FerricError> {
        let Some(rot) = &self.rot else {
            return self.build_j_stored(d, j);
        };
        let d_rot = rot.forward.matrix(d);
        let mut j_rot = Array2::<f64>::zeros(j.raw_dim());
        self.build_j_stored(&d_rot, &mut j_rot)?;
        j.assign(&rot.basis.back_transform_matrix(&j_rot)?);
        Ok(())
    }

    /// `K = Σ_P (B_P C)(B_P C)ᵀ` for an `n × m` factor `C` (occupied orbitals
    /// with `D = C Cᵀ`, or any factor of a positive semidefinite density).
    /// `k` is overwritten and exactly symmetric. With the tensor on rotated
    /// shells: `K = T K'(Tᵀ C) Tᵀ`. A band gives its partial `Σ_{P ∈ band}`.
    pub fn build_k_occ(&self, c: &Array2<f64>, k: &mut Array2<f64>) -> Result<(), FerricError> {
        self.build_k_occ_banded(c, k, crate::reduce::default_band_bytes())
    }

    /// [`Self::build_k_occ`] with the live-set budget of the reduction's
    /// partials given (`reduce::resolve_band_bytes` of the builder's budget,
    /// as the aux-major occupied path sizes its band). K does not depend on
    /// it.
    pub fn build_k_occ_banded(
        &self,
        c: &Array2<f64>,
        k: &mut Array2<f64>,
        band_bytes: usize,
    ) -> Result<(), FerricError> {
        let tol = local::resolve_local_tol(None)?;
        self.build_k_occ_banded_tol(c, k, band_bytes, tol)
    }

    /// [`Self::build_k_occ_banded`] with the local route's tolerance given
    /// (`None`: the dense route; [`local`](crate::df_pair::local)).
    pub fn build_k_occ_banded_tol(
        &self,
        c: &Array2<f64>,
        k: &mut Array2<f64>,
        band_bytes: usize,
        tol: Option<f64>,
    ) -> Result<(), FerricError> {
        let Some(rot) = &self.rot else {
            return self.build_k_occ_stored(c, k, band_bytes, tol);
        };
        if c.nrows() != self.layout.nao {
            return self.build_k_occ_stored(c, k, band_bytes, tol); // reports the shape error
        }
        let c_rot = rot.t.t().dot(c);
        let mut k_rot = Array2::<f64>::zeros(k.raw_dim());
        self.build_k_occ_stored(&c_rot, &mut k_rot, band_bytes, tol)?;
        k.assign(&rot.basis.back_transform_matrix(&k_rot)?);
        Ok(())
    }

    /// Whether the tensor is held on column-rotated shells.
    pub fn is_rotated(&self) -> bool {
        self.rot.is_some()
    }

    /// The whole set-up: the pair screen, the fill and the dressing, on the
    /// column-rotated shells of `obs` when `level` is given and something
    /// rotates (`ferric_integrals::contraction_rotation`), else on `obs`
    /// itself. `linv` and `q_aux_max` as in [`PairMajor::dress`] and
    /// [`PairLayout::schwarz`]. `None` when the tensor would exceed
    /// `budget_bytes` ([`Self::plan`], then [`PairPlan::build`]). One rank.
    pub fn build(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        linv: &Array2<f64>,
        screen: (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
        budget_bytes: usize,
    ) -> Result<Option<Self>, FerricError> {
        Self::build_on(
            &serial(),
            op,
            (obs, dfbs),
            linv,
            screen,
            level,
            budget_bytes,
        )
    }

    /// [`Self::build`] over the ranks of `ctx`: with a multi-rank world each
    /// rank holds its aux band (`ctx.aux_band(naux)`) of every stored pair,
    /// and fills and dresses only the columns of its shells
    /// ([`PairLayout::shell_ranges`]); one exchange at set-up moves them to
    /// their bands (the struct docs). A collective: every rank calls it, and
    /// a `None` on one rank (budget or pool) must be agreed by all before any
    /// rank builds, which [`Self::plan_on`] leaves to its caller. One rank,
    /// or no world: exactly [`Self::build`].
    pub fn build_on(
        ctx: &ParallelContext,
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        linv: &Array2<f64>,
        screen: (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
        budget_bytes: usize,
    ) -> Result<Option<Self>, FerricError> {
        let budget = JkBudget::explicit(budget_bytes);
        let plan = Self::plan_on(ctx, op, (obs, dfbs), screen, level, budget);
        let plan = agree_plan(ctx, plan, "pair-major set-up")?;
        plan.map(|plan| plan.build(linv)).transpose()
    }

    /// The part of [`Self::build`] that needs no metric factor: the rotation,
    /// the pair screen, the budget test and the tensor's pool charge. `None`
    /// when the tensor would exceed `budget_bytes` or the pool cannot hold
    /// it. One rank.
    pub fn plan<'b>(
        op: Operator,
        obs: &'b PreparedBasis,
        dfbs: &'b PreparedBasis,
        screen: (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
        budget_bytes: usize,
    ) -> Result<Option<PairPlan<'b>>, FerricError> {
        let budget = JkBudget::explicit(budget_bytes);
        Self::plan_on(&serial(), op, (obs, dfbs), screen, level, budget)
    }

    /// [`Self::plan`] for this rank of `ctx` ([`Self::build_on`]). No
    /// collective: the answer is this rank's, so a caller on several ranks
    /// agrees on it (`ctx.all_true`) before any rank builds. With a
    /// multi-rank world the budget test is this rank's peak during the set-up
    /// ([`PairLayout::rank_peak_bytes`]) and the charge its band; a set-up
    /// whose exchange would not fit MPI's `int` counts is declined.
    ///
    /// The numeric budget decides the route. A tensor it holds and live memory
    /// does not has no other tier (K reads it whole), so that decline changes
    /// the route and is recorded.
    pub fn plan_on<'b>(
        ctx: &ParallelContext,
        op: Operator,
        (obs, dfbs): (&'b PreparedBasis, &'b PreparedBasis),
        (q_aux_max, thresh): (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
        budget: JkBudget,
    ) -> Result<Option<PairPlan<'b>>, FerricError> {
        let screen = (q_aux_max, thresh);
        Self::plan_rows(ctx, op, (obs, dfbs), screen, level, (budget, dfbs.nbasis()))
    }

    /// Bytes of the one-rank tensor [`Self::plan`] would charge, without
    /// charging it.
    pub(crate) fn planned_bytes(
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        (q_aux_max, thresh): (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
    ) -> Result<usize, FerricError> {
        use ferric_integrals::contraction_rotation::RotatedBasis;
        let rot = match level {
            Some(level) => RotatedBasis::detect_prepared(obs, level)?,
            None => None,
        };
        let ints = rot.as_ref().map_or(obs, |r| &r.prep);
        let layout = PairLayout::schwarz(op, ints, q_aux_max, thresh)?;
        Ok(layout.tensor_bytes(dfbs.nbasis()))
    }

    /// [`Self::plan_on`] for a tensor of `naux` dressed rows, which is fewer
    /// than the aux functions when the metric's near-null modes are dropped
    /// ([`PairPlan::build_modes`], one rank).
    pub(crate) fn plan_rows<'b>(
        ctx: &ParallelContext,
        op: Operator,
        (obs, dfbs): (&'b PreparedBasis, &'b PreparedBasis),
        (q_aux_max, thresh): (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
        (budget, naux): (JkBudget, usize),
    ) -> Result<Option<PairPlan<'b>>, FerricError> {
        let mut plan = Self::plan_layout(op, (obs, dfbs), (q_aux_max, thresh), level)?;
        // Memory that cannot hold the tensor is a reason to take the
        // aux-major route (which can spill or recompute), not to end the run.
        match plan.hold(ctx, budget, naux) {
            Ok(()) => Ok(Some(plan)),
            Err(short) => {
                if matches!(short, Short::Memory(_)) {
                    let site = crate::fock_assembly::RI_JK_ROUTE;
                    short.record(site, "the aux-major tensors".into(), budget.numeric);
                }
                Ok(None)
            }
        }
    }

    /// [`Self::plan_on`] for a run whose approximation needs this tensor (the
    /// local route): one that memory does not hold is kept in bands
    /// ([`PairPlan::band`]), recorded at `site`, on every rank of `ctx` when
    /// any rank's memory is short. A collective on several ranks.
    pub(crate) fn plan_kept<'b>(
        ctx: &ParallelContext,
        op: Operator,
        bases: (&'b PreparedBasis, &'b PreparedBasis),
        screen: (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
        (budget, site): (JkBudget, &'static str),
    ) -> Result<PairPlan<'b>, FerricError> {
        let plan = Self::plan_layout(op, bases, screen, level);
        let mut plan = agree_ok(ctx, plan, "pair-major set-up")?;
        let naux = bases.1.nbasis();
        let held = plan.hold(ctx, budget, naux);
        if !ctx.all_true(held.is_ok(), "pair-major set-up: the whole tensor") {
            let short = held.err().unwrap_or(Short::OtherRank);
            plan.band(ctx, budget, naux, (site, short));
        }
        Ok(plan)
    }

    /// The rotation and the pair screen, nothing charged.
    pub(crate) fn plan_layout<'b>(
        op: Operator,
        (obs, dfbs): (&'b PreparedBasis, &'b PreparedBasis),
        (q_aux_max, thresh): (f64, f64),
        level: Option<ferric_integrals::contraction_rotation::RotationLevel>,
    ) -> Result<PairPlan<'b>, FerricError> {
        use ferric_integrals::contraction_rotation::RotatedBasis;
        let t = ferric_core::timing::Stage::start("dfpair:rotate");
        let rot = match level {
            Some(level) => RotatedBasis::detect_prepared(obs, level)?,
            None => None,
        };
        t.end();
        let ints = rot.as_ref().map_or(obs, |r| &r.prep);
        let t = ferric_core::timing::Stage::start("dfpair:schwarz");
        let layout = PairLayout::schwarz(op, ints, q_aux_max, thresh)?;
        t.end();
        Ok(PairPlan {
            op,
            obs,
            dfbs,
            rot,
            layout,
            ctx: None,
            charge: None,
            bands: None,
        })
    }

    /// `J[μν] = Σ_P B[P,μν] g_P`, `g_P = Σ_λσ B[P,λσ] D[λσ]`, for any `D`
    /// (only its symmetric part contributes). `j` is overwritten; a dropped
    /// pair's element is zero.
    #[allow(clippy::manual_c_str_literals)]
    fn build_j_stored(&self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<(), FerricError> {
        let (n, naux) = (self.layout.nao, self.held());
        if d.dim() != (n, n) || j.dim() != (n, n) {
            return Err(FerricError::General(format!(
                "pair-major J: D is {:?} and J is {:?}, expected ({n}, {n})",
                d.dim(),
                j.dim()
            )));
        }
        if let Some(bands) = &self.bands {
            return self.sum_bands(bands, j, |t, part| t.build_j_stored(d, part));
        }
        // An empty band (more ranks than aux rows) holds no rows: its partial
        // J is zero, and a GEMV of `m = 0` rows would pass `lda = 0`, which
        // BLAS refuses (`lda ≥ max(1, m)`). The caller's reduction still runs.
        if naux == 0 {
            j.fill(0.0);
            return Ok(());
        }
        let (one, zero, inc, m) = (1.0f64, 0.0f64, 1i32, naux as i32);
        // g_P: one GEMV per μ over its ν ≤ μ columns, weights D_μν + D_νμ.
        let partials: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|mu| {
                let nl = self.layout.lower_count(mu);
                let mut y = vec![0.0f64; naux];
                if nl == 0 {
                    return y;
                }
                let w: Vec<f64> = self.layout.partners(mu)[..nl]
                    .iter()
                    .map(|&nu| {
                        let nu = nu as usize;
                        if nu == mu {
                            d[(mu, mu)]
                        } else {
                            d[(mu, nu)] + d[(nu, mu)]
                        }
                    })
                    .collect();
                let cols = nl as i32;
                // SAFETY: the block is `naux × nl` column-major; `w` has `nl`
                // and `y` has `naux` elements.
                unsafe {
                    dgemv_(
                        b"N\0".as_ptr(),
                        &m,
                        &cols,
                        &one,
                        self.block_ptr(mu),
                        &m,
                        w.as_ptr(),
                        &inc,
                        &zero,
                        y.as_mut_ptr(),
                        &inc,
                    );
                }
                y
            })
            .collect();
        // Fold in μ order: the determinism anchor (see `reduce`).
        let mut g = vec![0.0f64; naux];
        for y in &partials {
            for (a, b) in g.iter_mut().zip(y) {
                *a += *b;
            }
        }
        drop(partials);
        let rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|mu| {
                let nl = self.layout.lower_count(mu);
                let mut out = vec![0.0f64; nl];
                if nl == 0 {
                    return out;
                }
                let cols = nl as i32;
                // SAFETY: as above, with `g` (`naux`) in and `out` (`nl`) out.
                unsafe {
                    dgemv_(
                        b"T\0".as_ptr(),
                        &m,
                        &cols,
                        &one,
                        self.block_ptr(mu),
                        &m,
                        g.as_ptr(),
                        &inc,
                        &zero,
                        out.as_mut_ptr(),
                        &inc,
                    );
                }
                out
            })
            .collect();
        j.fill(0.0);
        for (mu, row) in rows.iter().enumerate() {
            for (&nu, &v) in self.layout.partners(mu).iter().zip(row) {
                j[(mu, nu as usize)] = v;
                j[(nu as usize, mu)] = v;
            }
        }
        Ok(())
    }

    /// `K = Σ_P (B_P C)(B_P C)ᵀ` for an `n × m` factor `C` (occupied orbitals
    /// with `D = C Cᵀ`, or any factor of a positive semidefinite density).
    /// `k` is overwritten and exactly symmetric.
    #[allow(clippy::manual_c_str_literals)]
    fn build_k_occ_stored(
        &self,
        c: &Array2<f64>,
        k: &mut Array2<f64>,
        band_bytes: usize,
        tol: Option<f64>,
    ) -> Result<(), FerricError> {
        let (n, naux) = (self.layout.nao, self.held());
        if c.nrows() != n || k.dim() != (n, n) {
            return Err(FerricError::General(format!(
                "pair-major K: C has {} rows and K is {:?}, expected {n} and ({n}, {n})",
                c.nrows(),
                k.dim()
            )));
        }
        let nocc = c.ncols();
        if let Some(bands) = &self.bands {
            // One plan from every row's norms: the bands truncate alike.
            let plan = tol.and_then(|tol| self.local_plan(c, tol));
            return self.sum_bands(bands, k, |t, part| match &plan {
                Some(plan) => t.run_local_plan(plan, part, band_bytes),
                None => t.build_k_occ_stored(c, part, band_bytes, None),
            });
        }
        // The local route (`local`): the pivoted Cholesky factor of C Cᵀ in
        // place of C, when a tolerance is set and a truncation meets it.
        if self.build_k_occ_local(c, k, band_bytes, tol)?.is_some() {
            return Ok(());
        }
        k.fill(0.0);
        // An empty band: no rows to transform, and no scratch to size.
        if nocc == 0 || n == 0 || naux == 0 {
            return Ok(());
        }
        let rows = half_transform_rows(n, nocc, naux);
        // Kept between builds: a fresh 100+ MB zeroed buffer per build cost a
        // fifth of a steady K at n-dodecane / cc-pVDZ. Every element read is
        // written first (each block's GEMMs fill `t[..n·ld]`). The pool charge
        // lives with the buffer, for as long as it is retained (soft: a
        // refused charge leaves the buffer uncounted, as the aux-major
        // scratch charges do, rather than failing a K build).
        let mut guard = self
            .k_scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let KScratch { buf, charge } = &mut *guard;
        let need = n * nocc * rows;
        if buf.len() < need {
            // Release the old buffer and its charge before asking for the
            // larger size; charge what the allocator actually gave.
            *charge = None;
            *buf = Vec::new();
            *buf = ferric_core::memory::vec_zeros_huge_paged(need);
            *charge = ferric_core::memory::pool::try_reserve_global(
                "DF pair-major half-transformed T[mu][i][P]",
                buf.capacity() * 8,
            );
        }
        let t: &mut [f64] = buf;
        let (one, zero) = (1.0f64, 0.0f64);
        let mut p0 = 0usize;
        while p0 < naux {
            let pb = rows.min(naux - p0);
            let ld = pb * nocc;
            // T column μ (column-major, `ld` long) = B_μ[p0.., sig] · C[sig, :].
            t[..n * ld]
                .par_chunks_mut(ld)
                .enumerate()
                .for_each(|(mu, tcol)| {
                    let partners = self.layout.partners(mu);
                    let ns = partners.len();
                    if ns == 0 {
                        tcol.fill(0.0);
                        return;
                    }
                    // C[sig, :] column-major (ns × nocc).
                    let mut csig = vec![0.0f64; ns * nocc];
                    for (r, &nu) in partners.iter().enumerate() {
                        for i in 0..nocc {
                            csig[i * ns + r] = c[(nu as usize, i)];
                        }
                    }
                    let (m, nn, kk, lda) = (pb as i32, nocc as i32, ns as i32, naux as i32);
                    // SAFETY: A is rows [p0, p0+pb) of the `naux × ns` block
                    // (lda = naux), B is `ns × nocc`, C is `pb × nocc` = `tcol`.
                    unsafe {
                        dgemm_(
                            b"N\0".as_ptr(),
                            b"N\0".as_ptr(),
                            &m,
                            &nn,
                            &kk,
                            &one,
                            self.block_ptr(mu).add(p0),
                            &lda,
                            csig.as_ptr(),
                            &kk,
                            &zero,
                            tcol.as_mut_ptr(),
                            &m,
                        );
                    }
                });
            // K += Tᵀ T as one DSYRK per fixed chunk of T's rows (the (P, i)
            // index), the partials folded in chunk order.
            let tptr = t.as_ptr() as usize;
            let n_chunks = ld.div_ceil(K_REDUCE_ROWS);
            crate::reduce::grouped_deterministic_sum(k, n_chunks, n, band_bytes, |ci| {
                let r0 = ci * K_REDUCE_ROWS;
                let (ni, kk, lda) = (n as i32, K_REDUCE_ROWS.min(ld - r0) as i32, ld as i32);
                let mut kc = Array2::<f64>::zeros((n, n));
                // SAFETY: A is rows [r0, r0 + kk) of the column-major
                // `ld × n` T (lda = ld); the output is `n × n`.
                unsafe {
                    dsyrk_(
                        b"U\0".as_ptr(),
                        b"T\0".as_ptr(),
                        &ni,
                        &kk,
                        &one,
                        (tptr as *const f64).add(r0),
                        &lda,
                        &zero,
                        kc.as_mut_ptr(),
                        &ni,
                    );
                }
                Ok(kc)
            })?;
            p0 += pb;
        }
        // DSYRK 'U' wrote the column-major upper triangle, which is the
        // row-major LOWER one: mirror it up.
        for mu in 0..n {
            for nu in 0..mu {
                k[(nu, mu)] = k[(mu, nu)];
            }
        }
        Ok(())
    }
}

/// `FERRIC_DF_LAYOUT`: `pair` (default: this module, for every RI-JK set-up
/// that qualifies; see `DfK::try_pair_major`) or `aux` (always the aux-major
/// tensors of [`crate::df_j`] / [`crate::df_k`], the only route before
/// 2026-11-27). The two agree to the screening and summation-order level
/// (measured `|ΔE| ≤ 6e-11` Ha on C4–C20 alkane RHF), not bit for bit.
static DF_LAYOUT: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_DF_LAYOUT",
    default: true,
    parse: |s| match s.trim().to_ascii_lowercase().as_str() {
        "pair" => Ok(true),
        "aux" => Ok(false),
        _ => Err(format!(
            "invalid value {s:?}: expected \"aux\" or \"pair\" (unset means \"pair\")"
        )),
    },
    validate: ferric_core::config::accept_any,
};

thread_local! {
    static DF_LAYOUT_CELL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
static DF_LAYOUT_OVERRIDE: ThreadOverride<bool> = ThreadOverride::new(&DF_LAYOUT_CELL);

/// Restores the previous [`override_pair_layout_for_test`] setting on drop.
#[doc(hidden)]
pub type PairLayoutOverrideGuard = ThreadOverrideGuard<bool>;

/// Use `on` in place of `FERRIC_DF_LAYOUT` for every RI-JK set-up on THIS
/// thread until the guard drops. Test hook.
#[doc(hidden)]
pub fn override_pair_layout_for_test(on: bool) -> PairLayoutOverrideGuard {
    DF_LAYOUT_OVERRIDE.set(on)
}

/// Whether the pair-major layout is asked for (the override, else
/// `FERRIC_DF_LAYOUT`). A malformed value is an input error naming the
/// variable.
pub fn pair_layout_requested() -> Result<bool, FerricError> {
    if let Some(on) = DF_LAYOUT_OVERRIDE.get() {
        return Ok(on);
    }
    DF_LAYOUT
        .get()
        .map(|r| r.value)
        .map_err(|e| FerricError::General(format!("FERRIC_DF_LAYOUT: {e}")))
}

thread_local! {
    /// RI-JK set-ups on THIS thread that took the pair-major route.
    /// Thread-local, like [`override_pair_layout_for_test`], so a test reads
    /// only its own solves and never a sibling test's.
    static PAIR_MAJOR_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Of those, the set-ups whose tensor is held on rotated shells.
    static PAIR_MAJOR_ROTATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Record that an RI-JK set-up on this thread took the pair-major route
/// with `tensor`.
pub(crate) fn note_pair_major_taken(tensor: &PairMajor) {
    PAIR_MAJOR_TAKEN.with(|c| c.set(c.get() + 1));
    if tensor.is_rotated() {
        PAIR_MAJOR_ROTATED.with(|c| c.set(c.get() + 1));
    }
}

/// How many of the [`pair_major_count_for_test`] set-ups held the tensor on
/// rotated shells. Test hook.
#[doc(hidden)]
pub fn pair_major_rotated_count_for_test() -> usize {
    PAIR_MAJOR_ROTATED.with(std::cell::Cell::get)
}

/// How many RI-JK set-ups on this thread took the pair-major route. Test hook.
#[doc(hidden)]
pub fn pair_major_count_for_test() -> usize {
    PAIR_MAJOR_TAKEN.with(std::cell::Cell::get)
}

/// Sum a band's partial J or K over the ranks of `ctx` (a no-op on one rank
/// or without a world), then copy its lower triangle up: the reduction may
/// associate the two triangles' sums differently, and J and K are kept
/// exactly symmetric, as on one rank. `local` (the band's build on this
/// rank) is settled in the same reduction
/// ([`crate::rank_agree::settled_sum_array`]): an error on every rank, or
/// the sum on every rank.
pub(crate) fn settle_band_partial(
    ctx: Option<&ParallelContext>,
    local: Result<(), FerricError>,
    m: &mut Array2<f64>,
    what: &str,
) -> Result<(), FerricError> {
    let Some(ctx) = ctx.filter(|c| c.reduces()) else {
        return crate::rank_agree::settled_sum_array_on(None, local, m, what);
    };
    crate::rank_agree::settled_sum_array(ctx, local, m, what)?;
    let n = m.nrows();
    for mu in 0..n {
        for nu in 0..mu {
            m[(nu, mu)] = m[(mu, nu)];
        }
    }
    Ok(())
}

/// RI-J on the shared pair-major tensor.
#[derive(Debug)]
pub struct PairJ {
    tensor: std::sync::Arc<PairMajor>,
    /// The ranks the tensor's aux rows are spread over, `None` on one rank.
    ctx: Option<ParallelContext>,
}

impl PairJ {
    /// J from `tensor` (shared with the run's DF-K), on one rank.
    pub fn new(tensor: std::sync::Arc<PairMajor>) -> Self {
        Self { tensor, ctx: None }
    }
    /// J from `tensor` built over the ranks of `ctx`
    /// ([`PairMajor::build_on`]): each build sums the bands' partial J.
    pub fn new_on(tensor: std::sync::Arc<PairMajor>, ctx: &ParallelContext) -> Self {
        Self {
            tensor,
            ctx: Some(*ctx),
        }
    }
    /// Auxiliary functions.
    pub fn naux(&self) -> usize {
        self.tensor.naux()
    }
}

impl crate::fock::JBuilder for PairJ {
    fn build(&mut self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<usize, FerricError> {
        let built = self.tensor.build_j(d, j);
        settle_band_partial(
            self.ctx.as_ref(),
            built,
            j,
            crate::rank_agree::stage::RI_J_J,
        )?;
        Ok(0)
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::df_k::DfK;
    use crate::fock::{JBuilder, KBuilder};
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_integrals::threeindex::{coulomb_metric_2c, eri3_tensor};

    const AUX: &str = "def2-universal-jkfit";
    /// Two waters 6 Å apart: far enough that a 1e-5 Schwarz screen drops the
    /// intermolecular pairs of a minimal basis, close enough to keep some.
    const TWO_WATERS: &str = "6\n\n\
        O 0.000 0.000 0.117\nH 0.000 0.757 -0.467\nH 0.000 -0.757 -0.467\n\
        O 6.000 0.000 0.117\nH 6.000 0.757 -0.467\nH 6.000 -0.757 -0.467\n";

    struct System {
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        linv: Array2<f64>,
        q_aux_max: f64,
    }

    fn system(obs: &str) -> System {
        let mol = Molecule::parse_xyz(TWO_WATERS, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
        let v = coulomb_metric_2c(Operator::coulomb(), &dfbs).unwrap();
        let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
        // The factorisation above succeeded, so every diagonal is positive and
        // the shared fold's `abs` changes nothing.
        let q_aux_max = ferric_integrals::three_index_source::pair_screen::aux_schwarz_max(&v);
        System {
            obs,
            dfbs,
            linv,
            q_aux_max,
        }
    }

    fn tensor(sys: &System, thresh: f64) -> PairMajor {
        let op = Operator::coulomb();
        let layout = PairLayout::schwarz(op, &sys.obs, sys.q_aux_max, thresh).unwrap();
        let mut t = PairMajor::fill(op, &sys.obs, &sys.dfbs, layout).unwrap();
        t.dress(&sys.linv).unwrap();
        t
    }

    /// The test's own dressed tensor `(naux, n, n)`: the unscreened integrals
    /// with every pair `layout` drops set to zero, times `L⁻¹` by ndarray.
    fn reference_b(sys: &System, layout: &PairLayout) -> Array3<f64> {
        let mut raw = eri3_tensor(Operator::coulomb(), &sys.obs, &sys.dfbs).unwrap();
        let (naux, n, _) = raw.dim();
        for mu in 0..n {
            for nu in 0..n {
                if layout.partners(mu).binary_search(&(nu as u32)).is_err() {
                    raw.slice_mut(ndarray::s![.., mu, nu]).fill(0.0);
                }
            }
        }
        let flat = raw.into_shape_with_order((naux, n * n)).unwrap();
        sys.linv
            .dot(&flat)
            .into_shape_with_order((naux, n, n))
            .unwrap()
    }

    /// A deterministic, non-orthogonal factor with mixed signs.
    fn factor(n: usize, m: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, m), |(i, j)| {
            let x = ((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45;
            x * (1.0 + 0.1 * j as f64)
        })
    }

    /// The largest |element|, or infinity when any element is not finite
    /// (`f64::max` would drop a NaN and let a comparison pass).
    fn max_abs(a: &Array2<f64>) -> f64 {
        if a.iter().any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    }

    /// Panics unless `got` matches a finite, non-vacuous `want` to `rel` of
    /// its largest element. A non-finite element on EITHER side fails (an
    /// infinite error against an infinite scale must not pass).
    fn assert_close(what: &str, got: &Array2<f64>, want: &Array2<f64>, rel: f64) {
        let (scale, err) = (max_abs(want), max_abs(&(got - want)));
        assert!(scale.is_finite(), "{what}: non-finite reference");
        assert!(scale > 1e-2, "{what}: vacuous reference ({scale:e})");
        assert!(
            err.is_finite() && err <= rel * scale,
            "{what}: off by {err:e} (largest element {scale:e})"
        );
    }

    /// Catches: a wrong column position in the fill, a dressing by `L⁻ᵀ` or
    /// the wrong triangle, a mirror from the wrong column, a J that drops the
    /// off-diagonal weight, a K reduction that reads the wrong block of `T`,
    /// and a screen that perturbs kept pairs. Bar: 1e-11 of the largest
    /// element (the two sides differ by GEMM reassociation only).
    #[test]
    fn j_and_k_match_an_independent_dressing_with_and_without_dropped_pairs() {
        let sys = system("sto-3g");
        let n = sys.obs.nbasis();
        for (thresh, drops) in [(0.0, false), (1e-5, true)] {
            let t = tensor(&sys, thresh);
            let stored = t.layout().stored();
            assert_eq!(
                stored < n * n,
                drops,
                "thresh {thresh:e}: {stored} of {}",
                n * n
            );
            for mu in 0..n {
                for &nu in t.layout().partners(mu) {
                    let back = t.layout().partners(nu as usize).binary_search(&(mu as u32));
                    assert!(back.is_ok(), "({mu}, {nu}) kept without its mirror");
                }
            }
            let b = reference_b(&sys, t.layout());
            let naux = b.dim().0;
            let c = factor(n, 4);
            // An asymmetric density: J must see only its symmetric part.
            let d = c.dot(&c.t()) + &factor(n, n) * 0.01;
            let (mut j_ref, mut k_ref) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
            for p in 0..naux {
                let bp = b.index_axis(ndarray::Axis(0), p);
                let g: f64 = bp.iter().zip(d.iter()).map(|(x, y)| x * y).sum();
                j_ref.scaled_add(g, &bp);
                let m = bp.dot(&c);
                k_ref += &m.dot(&m.t());
            }
            let (mut j, mut k) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
            t.build_j(&d, &mut j).unwrap();
            t.build_k_occ(&c, &mut k).unwrap();
            assert_close(&format!("thresh {thresh:e}: J"), &j, &j_ref, 1e-11);
            assert_close(&format!("thresh {thresh:e}: K"), &k, &k_ref, 1e-11);
            assert!(k == k.t(), "K is not exactly symmetric");
            assert!(j == j.t(), "J is not exactly symmetric");
        }
    }

    /// The several-rank set-up ([`PairMajor::build_on`]) with its one
    /// exchange done by hand, at 1 to 5 ranks: the shell ranges cover every
    /// shell once, in order, with the set-up cost (lower columns) split
    /// within one shell's worth of even; every rank's band, assembled from
    /// every rank's filled and dressed columns, is the single-rank tensor's
    /// rows bit for bit; and the bands' partial J and K sum to the
    /// single-rank J and K (bitwise at one rank, else to 1e-12 of the
    /// largest element: the sums over P are split into per-band partials,
    /// a reassociation). Catches a wrong column map in the compact fill, a
    /// pack that reads the wrong rows, a scatter to the wrong column, a band
    /// left unmirrored, and a cut that drops or repeats a shell. 1e-5 screen
    /// on def2-SVP: dropped pairs, and shells of several sizes.
    #[test]
    fn the_distributed_set_up_reproduces_the_single_rank_rows_bit_for_bit() {
        let sys = system("def2-svp");
        let op = Operator::coulomb();
        let serial_t = tensor(&sys, 1e-5);
        let layout = serial_t.layout().clone();
        let (n, naux) = (layout.nao(), sys.dfbs.nbasis());
        assert!(layout.stored() < n * n, "fixture must drop pairs");
        let c = factor(n, 5);
        let d = c.dot(&c.t());
        let (mut j1, mut k1) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
        serial_t.build_j(&d, &mut j1).unwrap();
        serial_t.build_k_occ(&c, &mut k1).unwrap();
        let nsh = sys.obs.nshells();
        let widest = (0..nsh).map(|s| layout.lower_in((s, s + 1))).max().unwrap();
        for size in 1..=5usize {
            let ranges = layout.shell_ranges(size);
            assert_eq!(ranges.len(), size);
            assert_eq!((ranges[0].0, ranges[size - 1].1), (0, nsh));
            assert!(ranges.windows(2).all(|r| r[0].1 == r[1].0), "{ranges:?}");
            let total = layout.stored_lower();
            for &r in &ranges {
                assert!(
                    layout.lower_in(r) <= total / size + widest,
                    "size {size}: range {r:?} holds {} of {total}",
                    layout.lower_in(r)
                );
            }
            let locals: Vec<LowerColumns> = ranges
                .iter()
                .map(|&r| {
                    let mut l = LowerColumns::fill(op, (&sys.obs, &sys.dfbs), &layout, r).unwrap();
                    l.dress(&layout, &sys.linv).unwrap();
                    l
                })
                .collect();
            let (mut j, mut k) = (Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n)));
            for rank in 0..size {
                let rows = ferric_core::parallel::aux_band_for(naux, rank, size);
                let recv: Vec<f64> = locals
                    .iter()
                    .flat_map(|l| l.pack_bands(&layout, &[rows]))
                    .collect();
                let charge = ferric_core::memory::pool::reserve_global("test band", 0).unwrap();
                let band =
                    PairMajor::from_lower_band(naux, rows, layout.clone(), &ranges, &recv, charge);
                for mu in 0..n {
                    for kk in 0..layout.partners(mu).len() {
                        let want = &serial_t.column_for_test(mu, kk)[rows.0..rows.1];
                        let got = band.column_for_test(mu, kk);
                        assert!(
                            want.iter()
                                .zip(got)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "size {size}, rank {rank}: column ({mu}, {kk})"
                        );
                    }
                }
                let (mut jr, mut kr) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
                band.build_j(&d, &mut jr).unwrap();
                band.build_k_occ(&c, &mut kr).unwrap();
                j += &jr;
                k += &kr;
            }
            if size == 1 {
                assert!(
                    j == j1 && k == k1,
                    "one rank must be the single-rank J and K bitwise"
                );
            } else {
                assert_close(&format!("size {size}: J"), &j, &j1, 1e-12);
                assert_close(&format!("size {size}: K"), &k, &k1, 1e-12);
            }
        }
    }

    /// A layout built for another shell partition is refused before the
    /// raw-pointer fill, including one with the SAME number of functions
    /// (shell sizes permuted): its column positions would land outside the
    /// lists of this basis's functions.
    #[test]
    fn a_layout_for_another_shell_partition_is_refused() {
        let sys = system("sto-3g");
        let op = Operator::coulomb();
        let dims = sys.obs.shell_dims();
        let nsh = dims.len();
        // Two waters in STO-3G are [1, 1, 3, 1, 1] twice (a palindrome), so
        // rotate the shell sizes instead of reversing them.
        let mut permuted: Vec<usize> = dims.to_vec();
        permuted.rotate_left(2);
        assert_ne!(
            permuted.as_slice(),
            dims,
            "fixture needs unequal shell sizes"
        );
        let mut offs = vec![0usize; nsh];
        for s in 1..nsh {
            offs[s] = offs[s - 1] + permuted[s - 1];
        }
        let q = Array2::from_elem((nsh, nsh), 1.0);
        let wrong = PairLayout::from_shell_bounds(&q, &permuted, &offs, 1.0, 0.0);
        assert_eq!(
            wrong.nao(),
            sys.obs.nbasis(),
            "same AO count by construction"
        );
        assert!(!wrong.matches(&sys.obs));
        let err = PairMajor::fill(op, &sys.obs, &sys.dfbs, wrong)
            .expect_err("must be refused")
            .to_string();
        assert!(err.contains("was not built for"), "{err}");
        let right = PairLayout::schwarz(op, &sys.obs, sys.q_aux_max, 0.0).unwrap();
        assert!(right.matches(&sys.obs));
    }

    /// A rank whose aux band is EMPTY (more ranks than aux functions) holds a
    /// tensor of no rows, built as the distributed set-up builds every band
    /// (`from_lower_band` of what the exchange delivers to it: nothing). Its
    /// partial J and K are zero and are computed without a BLAS call of zero
    /// rows (`DGEMV` with `m = lda = 0` is an illegal argument: BLAS requires
    /// `lda ≥ max(1, m)`, and OpenBLAS reports it on stdout), on every entry
    /// point: J (also through `PairJ`), the occupied K, and DF-K's density
    /// path through the unpacked blocks. The shapes are still checked.
    /// The distributed set-up's peak counts the broadcast copy of the metric
    /// factor beside the rank's filled columns: on as many ranks as aux
    /// functions (one aux row a rank, so the exchange buffers are small) the
    /// `naux²` copy is most of every rank's peak, which before was left out.
    #[test]
    fn the_distributed_peak_counts_the_metric_factor_copy() {
        let sys = system("def2-svp");
        let layout =
            PairLayout::schwarz(Operator::coulomb(), &sys.obs, sys.q_aux_max, 1e-5).unwrap();
        let naux = sys.dfbs.nbasis();
        let ranges = layout.shell_ranges(naux);
        for (rank, &range) in ranges.iter().enumerate() {
            let send = layout.lower_in(range) * naux;
            let peak = layout.rank_peak_bytes(naux, rank, naux).unwrap();
            assert!(
                peak >= 8 * (send + naux * naux),
                "rank {rank}: peak {peak} below its columns ({send}) beside the factor ({naux}²)"
            );
        }
    }

    #[test]
    fn an_empty_band_gives_zero_j_and_k_without_a_zero_row_blas_call() {
        let sys = system("def2-svp");
        let op = Operator::coulomb();
        let layout = PairLayout::schwarz(op, &sys.obs, sys.q_aux_max, 1e-5).unwrap();
        let (n, naux) = (layout.nao(), sys.dfbs.nbasis());
        assert!(layout.stored_lower() > 0);
        let ranges = layout.shell_ranges(2);
        let charge = ferric_core::memory::pool::reserve_global("test band", 0).unwrap();
        let band = std::sync::Arc::new(PairMajor::from_lower_band(
            naux,
            (naux, naux),
            layout,
            &ranges,
            &[],
            charge,
        ));
        assert_eq!(band.rows(), (naux, naux));
        let c = factor(n, 5);
        let d = c.dot(&c.t());
        let ones = || Array2::<f64>::from_elem((n, n), 1.0);
        let zero = Array2::<f64>::zeros((n, n));
        let (mut j, mut k) = (ones(), ones());
        band.build_j(&d, &mut j).unwrap();
        band.build_k_occ(&c, &mut k).unwrap();
        assert!(j == zero && k == zero, "an empty band's partial J and K");
        let mut jp = ones();
        PairJ::new(band.clone()).build(&d, &mut jp).unwrap();
        assert!(jp == zero, "PairJ on an empty band");
        let mut dfk = DfK::from_pair_major(band.clone(), usize::MAX, None);
        for occ in [false, true] {
            let mut kd = ones();
            if occ {
                dfk.build_from_occ(&c, &mut kd).unwrap();
            } else {
                dfk.build(&d, &mut kd).unwrap();
            }
            assert!(kd == zero, "DF-K (occ = {occ}) on an empty band");
        }
        let wrong = Array2::<f64>::zeros((n + 1, n + 1));
        assert!(band.build_j(&wrong, &mut j).is_err(), "J shape check");
        assert!(
            band.build_k_occ(&Array2::zeros((n + 1, 2)), &mut k)
                .is_err(),
            "K shape check"
        );
    }

    /// A metric factor of the wrong size is refused before the tensor is
    /// touched, by the whole-tensor dressing and by a rank's lower columns
    /// alike. Catches the case a square-and-fits check alone lets through: a
    /// `1 × 1` factor on a tensor of `naux > 1` rows passes "square" and "the
    /// columns fit the buffer" (at stride one), is applied with stride one,
    /// and the mirror then copies with stride `naux`, so `dress` returned
    /// success with wrong integrals. Also a non-square factor and one with the
    /// right row count but too few columns.
    #[test]
    fn a_metric_factor_of_the_wrong_size_is_refused_before_any_mutation() {
        let sys = system("sto-3g");
        let op = Operator::coulomb();
        let naux = sys.dfbs.nbasis();
        assert!(naux > 2, "fixture needs several aux rows");
        let layout = PairLayout::schwarz(op, &sys.obs, sys.q_aux_max, 0.0).unwrap();
        let bits = |d: &[f64]| d.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for dim in [
            (1, 1),
            (naux - 1, naux - 1),
            (naux, naux - 1),
            (naux - 1, naux),
        ] {
            let bad = Array2::<f64>::eye(dim.0.max(dim.1))
                .slice(ndarray::s![..dim.0, ..dim.1])
                .to_owned();
            let mut t = PairMajor::fill(op, &sys.obs, &sys.dfbs, layout.clone()).unwrap();
            let before = bits(&t.data);
            let err = t
                .dress(&bad)
                .expect_err("a wrong-size factor must be refused");
            assert!(err.to_string().contains("metric factor"), "{dim:?}: {err}");
            assert_eq!(bits(&t.data), before, "{dim:?}: the tensor was touched");
            let all = (0, sys.obs.nshells());
            let mut cols = LowerColumns::fill(op, (&sys.obs, &sys.dfbs), &layout, all).unwrap();
            let before = bits(&cols.data);
            assert!(cols.dress(&layout, &bad).is_err(), "{dim:?}: lower columns");
            assert_eq!(
                bits(&cols.data),
                before,
                "{dim:?}: the columns were touched"
            );
        }
        // The right size still dresses, through the same helper.
        let mut t = PairMajor::fill(op, &sys.obs, &sys.dfbs, layout).unwrap();
        t.dress(&sys.linv).unwrap();
    }

    /// Catches a K (or J) whose bits depend on the rayon pool: a reduction
    /// block or a partial-sum order derived from the thread count.
    #[test]
    fn j_and_k_are_bit_identical_across_thread_counts() {
        let sys = system("def2-svp");
        let n = sys.obs.nbasis();
        let t = tensor(&sys, 1e-12);
        let c = factor(n, 7);
        let d = c.dot(&c.t());
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let (mut j, mut k) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
                t.build_j(&d, &mut j).unwrap();
                t.build_k_occ(&c, &mut k).unwrap();
                (j, k)
            })
        };
        let (one, four) = (run(1), run(4));
        assert!(one.0 == four.0, "J differs between 1 and 4 threads");
        assert!(one.1 == four.1, "K differs between 1 and 4 threads");
    }

    /// A DF-K on the pair-major tensor serves the density path (a general,
    /// asymmetric D) through the unpacked blocks, and RI-J reads the same
    /// tensor. Catches a wrong unpack (transposed, shifted aux row, a missing
    /// mirror). Bar: 1e-11 of the largest element, against the aux-major
    /// builders at f64.
    #[test]
    fn the_density_path_and_ri_j_agree_with_the_aux_major_builders() {
        let sys = system("def2-svp");
        let n = sys.obs.nbasis();
        let op = Operator::coulomb();
        let t = std::sync::Arc::new(tensor(&sys, 0.0));
        let mut pair_k = DfK::from_pair_major(t.clone(), usize::MAX, None);
        let mut pair_j = PairJ::new(t);
        let mut aux_k = DfK::new(op, &sys.obs, &sys.dfbs, usize::MAX).unwrap();
        let mut aux_j = crate::df_j::DfJ::new_with_precision(
            op,
            &sys.obs,
            &sys.dfbs,
            usize::MAX,
            crate::df_j::RiJPrecision::F64,
        )
        .unwrap();
        assert!(pair_k.is_pair_major() && !aux_k.is_pair_major());
        let c = factor(n, 5);
        let d = c.dot(&c.t()) + &factor(n, n) * 0.01;
        let build_k = |b: &mut DfK<'_>, occ: bool| {
            let mut k = Array2::<f64>::zeros((n, n));
            if occ {
                b.build_from_occ(&c, &mut k).unwrap();
            } else {
                b.build(&d, &mut k).unwrap();
            }
            k
        };
        for occ in [false, true] {
            let (a, b) = (build_k(&mut aux_k, occ), build_k(&mut pair_k, occ));
            assert_close(&format!("occ={occ}: K"), &b, &a, 1e-11);
        }
        let (mut ja, mut jp) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
        aux_j.build(&d, &mut ja).unwrap();
        pair_j.build(&d, &mut jp).unwrap();
        assert_close("J", &jp, &ja, 1e-11);
    }

    /// A tensor held on column-rotated shells (cc-pVDZ: the O s and p
    /// groups rotate) gives the parent-basis J, K and unpacked blocks.
    /// Catches a missing or one-sided transform of D, C, J or K, `T` used
    /// where `Tᵀ` belongs, and an unpack that returns rotated-basis blocks.
    /// Bar 1e-10 of the largest element: nothing is screened (thresh 0), so
    /// the two tensors span the same integrals and differ by the rounding of
    /// `T` (condition number below 2) on top of GEMM reassociation.
    #[test]
    fn a_rotated_tensor_gives_the_parent_basis_j_and_k() {
        use ferric_integrals::contraction_rotation::RotationLevel;
        let sys = system("cc-pvdz");
        let n = sys.obs.nbasis();
        let op = Operator::coulomb();
        let build = |level| {
            PairMajor::build(
                op,
                &sys.obs,
                &sys.dfbs,
                &sys.linv,
                (sys.q_aux_max, 0.0),
                level,
                usize::MAX,
            )
            .unwrap()
            .expect("fits an unbounded budget")
        };
        let plain = std::sync::Arc::new(build(None));
        let c = factor(n, 6);
        let d = c.dot(&c.t()) + &factor(n, n) * 0.01;
        let jk = |t: &PairMajor| {
            let (mut j, mut k) = (Array2::<f64>::zeros((n, n)), Array2::zeros((n, n)));
            t.build_j(&d, &mut j).unwrap();
            t.build_k_occ(&c, &mut k).unwrap();
            (j, k)
        };
        let density_k = |t: &std::sync::Arc<PairMajor>| {
            let mut k = Array2::<f64>::zeros((n, n));
            DfK::from_pair_major(t.clone(), usize::MAX, None)
                .build(&d, &mut k)
                .unwrap();
            k
        };
        let (j0, k0) = jk(&plain);
        let kd0 = density_k(&plain);
        assert!(!plain.is_rotated());
        for level in [RotationLevel::Rot1, RotationLevel::Ogc] {
            let rot = std::sync::Arc::new(build(Some(level)));
            assert!(rot.is_rotated(), "{level:?}: nothing rotated in cc-pVDZ");
            let (j, k) = jk(&rot);
            let kd = density_k(&rot);
            for (what, got, want) in [("J", &j, &j0), ("K", &k, &k0), ("density K", &kd, &kd0)] {
                assert_close(&format!("{level:?}: {what}"), got, want, 1e-10);
            }
            assert!(k == k.t() && j == j.t(), "{level:?}: J or K not symmetric");
        }
    }

    /// The whole RI-JK RHF on the pair-major route reaches the aux-major
    /// energy, on a segmented basis and on a generally contracted one (the
    /// tensor is then held on rotated shells). Catches a route that is not
    /// taken (the counter), a J or K off by a factor, and a first build (the
    /// factored guess density) that disagrees. Bar 1e-9 Ha: both runs stop at
    /// density_conv 1e-9, whose energy error is second order, and at
    /// integral_thresh 1e-12 no pair of this system is dropped.
    #[test]
    fn an_ri_jk_rhf_reaches_the_aux_major_energy() {
        for name in ["def2-svp", "cc-pvdz"] {
            rhf_matches_the_aux_major_route(name);
        }
    }

    /// A pair route that declines after computing DF-K's metric (the tensor
    /// does not fit the budget) hands that metric to the aux-major route,
    /// and the RHF energy is the opted-out aux-major run's bit for bit.
    /// Catches a handed-on metric or factor that differs from the one the
    /// aux-major route computes itself, and a decline that takes the pair
    /// route anyway.
    #[test]
    fn a_declined_pair_route_gives_the_aux_major_energy_bit_for_bit() {
        use crate::rhf::{solve_rhf, RhfConfig};
        let sys = system("def2-svp");
        let op = Operator::coulomb();
        let full = PairLayout::schwarz(op, &sys.obs, sys.q_aux_max, 0.0)
            .unwrap()
            .tensor_bytes(sys.dfbs.nbasis());
        let budget = full / 2;
        let declined = {
            let _g = override_pair_layout_for_test(true);
            DfK::try_pair_major(
                &serial(),
                op,
                (&sys.obs, &sys.dfbs),
                crate::fock_assembly::JkBudget::explicit(budget),
                1e-12,
                crate::df_k::RiKPrecision::F64,
                (None, None),
            )
            .unwrap()
        };
        assert!(
            matches!(declined, crate::df_k::PairRoute::Declined(Some(_))),
            "the attempt must decline after computing the metric"
        );
        let mol = Molecule::parse_xyz(TWO_WATERS, 0, 1).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let bounds = crate::screening::SchwarzBounds::compute(op, &sys.obs).unwrap();
        let mut cfg = RhfConfig::default()
            .with_energy_conv(1e-3)
            .with_density_conv(1e-9)
            .with_max_iter(100)
            .with_df_j_aux(crate::options::AuxBasis::parse(AUX).unwrap())
            .with_df_k_aux(crate::options::AuxBasis::parse(AUX).unwrap())
            .with_ri_j_precision(crate::df_j::RiJPrecision::F64);
        cfg.three_index_budget_bytes = budget;
        let run = |pair: bool| {
            let _g = override_pair_layout_for_test(pair);
            let before = pair_major_count_for_test();
            let r = solve_rhf(&ctx, &mol, &sys.obs, op, &bounds, &cfg).unwrap();
            (r.energy, pair_major_count_for_test() - before)
        };
        let (e_aux, taken_aux) = run(false);
        let (e_pair, taken_pair) = run(true);
        assert_eq!((taken_aux, taken_pair), (0, 0), "a pair route was taken");
        assert!(
            e_pair.to_bits() == e_aux.to_bits(),
            "declined pair route {e_pair} vs aux-major {e_aux}"
        );
    }

    /// The pair-major tensor follows the configured `gc_rotation`
    /// (`[scf] gc_rotation`): `off` holds it on the parent shells, and an
    /// explicit `auto` is the unset key's run bit for bit (rotated).
    /// cc-pVDZ, where the O s and p groups rotate. Catches a pair route that
    /// reads only `FERRIC_GC_ROTATE` and ignores the config.
    #[test]
    fn the_pair_major_tensor_follows_the_configured_gc_rotation() {
        use crate::direct_jk::GcRotate;
        use crate::rhf::{solve_rhf, RhfConfig};
        let mol = Molecule::parse_xyz(TWO_WATERS, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let bounds = crate::screening::SchwarzBounds::compute(op, &obs).unwrap();
        let base = RhfConfig::default()
            .with_energy_conv(1e-3)
            .with_density_conv(1e-9)
            .with_max_iter(100)
            .with_df_j_aux(crate::options::AuxBasis::parse(AUX).unwrap())
            .with_df_k_aux(crate::options::AuxBasis::parse(AUX).unwrap())
            .with_ri_j_precision(crate::df_j::RiJPrecision::F64);
        let run = |mode: Option<GcRotate>| {
            let cfg = match mode {
                Some(m) => base.clone().with_gc_rotation(m),
                None => base.clone(),
            };
            let _g = override_pair_layout_for_test(true);
            let taken0 = pair_major_count_for_test();
            let rotated0 = pair_major_rotated_count_for_test();
            let r = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
            let taken = pair_major_count_for_test() - taken0;
            assert!(taken >= 1, "{mode:?}: the pair-major route was not taken");
            (
                r.energy,
                pair_major_rotated_count_for_test() - rotated0,
                taken,
            )
        };
        let (e_unset, rot_unset, taken_unset) = run(None);
        assert_eq!(rot_unset, taken_unset, "unset: every pair tensor rotated");
        let (e_auto, rot_auto, _) = run(Some(GcRotate::Auto));
        assert_eq!(rot_auto, rot_unset, "auto: rotated as unset");
        assert!(
            e_auto.to_bits() == e_unset.to_bits(),
            "auto {e_auto} vs unset {e_unset}"
        );
        let (_, rot_off, _) = run(Some(GcRotate::Off));
        assert_eq!(
            rot_off, 0,
            "gc_rotation = off still rotated the pair tensor"
        );
    }

    fn rhf_matches_the_aux_major_route(name: &str) {
        use crate::rhf::{solve_rhf, RhfConfig};
        let mol = Molecule::parse_xyz(TWO_WATERS, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let bounds = crate::screening::SchwarzBounds::compute(op, &obs).unwrap();
        let cfg = RhfConfig::default()
            .with_energy_conv(1e-3)
            .with_density_conv(1e-9)
            .with_max_iter(100)
            .with_df_j_aux(crate::options::AuxBasis::parse(AUX).unwrap())
            .with_df_k_aux(crate::options::AuxBasis::parse(AUX).unwrap())
            .with_ri_j_precision(crate::df_j::RiJPrecision::F64);
        let run = |pair: bool| {
            let _g = override_pair_layout_for_test(pair);
            let before = pair_major_count_for_test();
            let r = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
            (r.energy, pair_major_count_for_test() - before)
        };
        let (e_aux, taken_aux) = run(false);
        let (e_pair, taken_pair) = run(true);
        assert_eq!(
            taken_aux, 0,
            "{name}: the aux-major run took the pair route"
        );
        assert!(
            taken_pair >= 1,
            "{name}: the pair-major route was not taken"
        );
        assert!(
            (e_aux - e_pair).abs() <= 1e-9,
            "{name}: pair-major {e_pair} vs aux-major {e_aux}"
        );
    }
}
