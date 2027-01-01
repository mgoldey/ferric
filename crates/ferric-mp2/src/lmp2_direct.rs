//! Integral-direct assembly for the amplitude-threshold local MP2 family
//! (`book/src/13-local-mp2/02-integral-direct.md`): the global 3-index tensor
//! (`eri3_mo_ov_blocked`, `(naux, no·nv)`), its N⁴ whitening `B̃ = V^{-1/2}B`,
//! and the N⁵ all-pairs Gram product `J = B̃ᵀB̃` behind
//! `assemble_ragged_direct_aux` are never formed here.
//!
//! Pipeline (paper's Alg-2 shape, per-atom batched):
//! 1. Integral-free R⁻⁶ pair gate (shared `pair_gate_keep`) → surviving
//!    pairs and per-occupied partner lists.
//! 2. Distance/magnitude-linked maps: i → aux-shell fit domain `D_i` (the window
//!    that starts at `aux_radius_bohr`, [`crate::robust_fit::FitWindow`]), i → virtual
//!    domain `V_i` (`virt_radius_bohr` on dipole centroids), and AO
//!    supports for occupied and virtual columns (`ao_tail` on the norm per
//!    atom, a smooth cutoff: `smooth_maps`).
//! 3. Per-atom batches (occupieds grouped by nearest atom to their Boys
//!    centroid): evaluate only the (μν|P) shell triples the batch needs,
//!    half-transform into per-occupied sparse strips
//!    `B_i[P ∈ D̃_i, a ∈ Ṽ_i]` (raw, the same values as the global B),
//!    where D̃_i/Ṽ_i are unions over i's surviving partners.
//! 4. The 2-center metric only on the (P|Q) shell pairs of `D̃_i × D_i`, all that
//!    the fits and their residuals read.
//! 5. One robust local fit per occupied and the integrals of the pairs from them
//!    ([`crate::robust_fit`], `lmp2_direct::robust`; book 13.8) → the occupied gate
//!    → Eq-8 mask → `PairBlock`s. Solve and energy are the unchanged ragged
//!    machinery.
//!
//! # Exactness anchor (written BEFORE any sweep — Experimental Protocol)
//!
//! Trivial maps (`virt_radius_bohr = None`, `ao_tail = 0`, huge
//! `aux_radius_bohr`, no gate, ε = 0) make every map a no-op; the energy
//! must reproduce the existing global-B domain-fit path (same radius) and
//! the canonical `ri_mp2` to CG tolerance. Enforced in
//! `tests/lmp2_direct.rs`, with one mutation arm per map.
//!
//! # Artifact hypothesis (stated before measuring)
//!
//! If the locality is real: at FIXED radii/thresholds the extra error vs
//! the eps-only path stays flat as the alkane grows, and strip sizes
//! saturate past the onset. If a map is mis-constructed (mixed index
//! sets, such as masking canonical orbital i by localized orbital i's domain),
//! exactness will instead demand radii that track the molecular
//! DIAMETER. These predictions differ, so the sweep can distinguish them.

use ferric_integrals::engine_pool::DF_ERI_PRECISION;
use ferric_scf::PreparedAux;
use ndarray::{s, Array2, Array3, ArrayView2, Axis};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard};
use std::time::Instant;

use ferric_core::error::FerricError;
use ferric_core::layout::{rows_as_points, IndexRuns};
use ferric_core::mol::Molecule;
use ferric_core::worker_width::{ordered_waves, WorkerWidth};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::{PairCut, PairOrder, ShellPairSet, Triangle};
use ferric_scf::result::ScfResult;
use ferric_tensors::store::{row_panels, RaggedStore, Tier};

use crate::column_file::{ColumnFile, Pass, Wanted};
use crate::cutoff::Cutoff;
use crate::lmp2_amplitude::{
    checked_vvhv_with, localized_spaces_lambda, pair_gate_keep, solve_and_count,
    AmplitudeLmp2Config, AmplitudeLmp2Result, LocalizedSpaces, StageTimings, VvHv,
};
pub use crate::lmp2_pair_skip::PairSkip;
use crate::ragged::{occupied_kappa, pair_blocks_in_reach, OccupiedTerm, PairBlock, Ragged};
use crate::rimp2::{ri_mp2, RiMp2Config};
use crate::robust_fit::{column_runs, copy_runs, fit_domains, FitDomain, FitWindow};
use crate::singles_coupling::InternalBlocks;

mod fit_strips;
mod pair_rows;
mod robust;
pub use fit_strips::{fit_strips, FitStripInputs, StripCuts};
mod smooth_maps;
mod strip_owner;
mod strip_passes;

use smooth_maps::{n_shifts, pair_reach, smooth_triple_factors, without_tails};
pub use smooth_maps::{AO_TAIL_SWITCH, SCHWARZ_SKIP_SWITCH, VIRT_RADIUS_SWITCH};
#[doc(hidden)]
pub use strip_owner::override_strip_exchange_budget;

/// Test-only: the rank-local failure points of the striped driver, each a
/// place where one rank may refuse alone (a memory gate on its own share)
/// while its peers go on to a collective.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FailPoint {
    /// The integral-free pre-flight memory gate.
    Preflight = 1,
    /// The pair fits (stage 5), before the pair-block gather.
    Fits = 2,
    /// The gather buffer's memory check.
    Gather = 3,
    /// The exact solve footprint, before the solve.
    Solve = 4,
    /// After a pass over the integrals, before the next one.
    StripPass = 5,
}

static FAIL_AT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test-only: make THIS process fail at `at` (`None`: never). Set on one
/// rank only, it is the one-rank failure every rank must report.
#[doc(hidden)]
pub fn inject_rank_failure(at: Option<FailPoint>) {
    FAIL_AT.store(at.map_or(0, |p| p as u8), Ordering::Relaxed);
}

/// Whether [`inject_rank_failure`] armed `at` here.
pub(crate) fn injected(at: FailPoint) -> bool {
    FAIL_AT.load(Ordering::Relaxed) == at as u8
}

/// The injected failure's error.
pub(crate) fn injected_error(at: FailPoint) -> FerricError {
    FerricError::MemoryExhausted(format!("lmp2_direct: injected failure at {at:?}"))
}

/// κ of the Fock-propagated screen on the integral-direct path. Kept as the
/// name the direct-path code and tests use; it is
/// [`crate::lmp2_amplitude::FOCK_SCREEN_KAPPA_DEFAULT`], which the CLI and
/// Python switch on by default on the in-core path too.
pub const DIRECT_FOCK_SCREEN_KAPPA: f64 = crate::lmp2_amplitude::FOCK_SCREEN_KAPPA_DEFAULT;

/// Production default of [`DirectConfig::aux_radius_bohr`] (Bohr) on the
/// user-facing integral-direct entry points. The CLI `[local]` parser and
/// Python `run_rimp2(..., integral_direct=True)` both read the defaults from
/// [`DirectConfig::production`], the one place they are written down.
pub const DIRECT_DEFAULT_AUX_RADIUS_BOHR: f64 = 10.0;
/// Production default of [`DirectConfig::virt_radius_bohr`] (Bohr). Raised
/// from 12 with `ao_tail` 1e-3 → 1e-4 after the ε = 0 map ablation on folded
/// C20H42 conformers (book chapter 13, options table).
pub const DIRECT_DEFAULT_VIRT_RADIUS_BOHR: f64 = 20.0;
/// Production default of [`DirectConfig::ao_tail`].
pub const DIRECT_DEFAULT_AO_TAIL: f64 = 1e-4;
/// Production default of [`DirectConfig::schwarz_skip`].
pub const DIRECT_DEFAULT_SCHWARZ_SKIP: f64 = 1e-5;
/// Production default of the pair gate
/// ([`AmplitudeLmp2Config::pair_gate_cal`]) on the integral-direct path; see
/// [`AmplitudeLmp2Config::production_direct`]. Of the pairs measured, the energy
/// was at most 8.3 times the estimate (polyenes), so a pair at the edge of the gate costs up to about
/// 1e-7 Ha at ε = 1e-4 (book chapter 13). A measured worst case, not a bound.
pub const DIRECT_DEFAULT_PAIR_GATE_CAL: f64 = 40.0;
/// Default of [`DirectConfig::batch_merge`] when the user picks the
/// [`Eri3Pass::Batches`] pass (the production pass is [`Eri3Pass::AuxMajor`],
/// which has no batches and runs at `batch_merge = 1`).
pub const DIRECT_DEFAULT_BATCH_MERGE: usize = 4;
/// Default of [`DirectConfig::scratch_budget_bytes`]: 2 GiB.
pub const DIRECT_DEFAULT_SCRATCH_BUDGET_BYTES: usize = 2usize << 30;
/// Default of [`DirectConfig::slab_budget_bytes`]: 64 MiB per node. Measured
/// (release, 1 rank x 6 threads unbound, 6-31G / cc-pVDZ-RI, eps 1e-4,
/// production maps, two runs at the deciding caps): the alkane_20 stage-3
/// wall did not depend on the cap (4.9-5.9 s from 1 MiB to 2 GiB, 4.9/5.3 s
/// at 64 MiB, 5.6/5.9 s at 2 GiB), while the stage-3 peak resident set fell
/// from 2.3 GB at 2 GiB to 0.35 GB at 64 MiB.
pub const DIRECT_DEFAULT_SLAB_BUDGET_BYTES: usize = 64usize << 20;

/// Locality knobs of the integral-direct path. Every knob has a trivial
/// limit in which it is a no-op (the exactness-anchor configuration).
#[derive(Debug, Clone)]
pub struct DirectConfig {
    /// Aux fit-domain radius (Bohr): each occupied is fitted in the aux functions
    /// within this radius of its Boys centroid, and with a growing penalty in those up
    /// to [`crate::robust_fit::FitWindow::around`] it. Huge (≥1e5) = global fit. The
    /// ladder of [`assemble_pp_fitted_direct`] cuts sharply at this radius.
    pub aux_radius_bohr: f64,
    /// Virtual domain radius (Bohr) on dipole centroids: pair (i,j)'s
    /// candidate virtuals are those within this radius of either occupied
    /// centroid. With [`Self::smooth_maps`] an element fades out as one of its
    /// virtuals goes from this distance to this over [`VIRT_RADIUS_SWITCH`], at
    /// ε = 0 too. `None` = all virtuals (trivial limit).
    pub virt_radius_bohr: Option<f64>,
    /// AO-support threshold: an orbital has its whole part on an atom where the
    /// norm of its coefficients is at least this, and none where it is below this
    /// over [`AO_TAIL_SWITCH`]. With sharp maps
    /// ([`Self::smooth_maps`]) a shell is read iff its largest `|C|` is at
    /// least this. 0.0 keeps everything (trivial limit). The same coefficients
    /// enter both strips of a pair.
    pub ao_tail: f64,
    /// The maps fade out over a window instead of keeping or dropping (default).
    /// A sharp amplitude mask turns it off ([`Self::under`]).
    pub smooth_maps: bool,
    /// Shell-pair Schwarz skip: batch triples whose Cauchy–Schwarz bound
    /// √max(P|P) · Q(μν) (with Q(μν) = √(μν|μν), both under the same
    /// operator) falls below this are never evaluated (their T entries
    /// stay zero) — a rigorous upper-bound cut on the raw 3-index entries
    /// feeding the strips, anchored by the conservativeness test. With
    /// [`Self::smooth_maps`] the bound is a smooth one (sums in the place of
    /// largest elements), and a triple whose bound is between
    /// this over [`SCHWARZ_SKIP_SWITCH`] and this enters with a weight. 0.0
    /// evaluates everything (trivial limit).
    pub schwarz_skip: f64,
    /// Nearest-atom batches merged per integral pass. 1 = one batch per
    /// atom (the anchor limit). Per-atom batches re-evaluate shared shell
    /// triples ~5-6× (measured on C20-C48 maps,
    /// `scripts/queue/proto_batch_amortization.py`); merging 4 batches
    /// along the molecule's long axis cuts evaluations to ~0.40× at the
    /// cost of larger scratch slabs. Energies agree with k=1 to the
    /// float-reassociation floor (anchored ≤1e-10), not bit-identically —
    /// the per-occupied transform runs over the larger batch union.
    pub batch_merge: usize,
    /// GLOBAL scratch cap (bytes) of the stage-3 aux-major pass (it sizes the
    /// tasks in flight). The pass splits it over its concurrent workers, so the co-resident scratch
    /// never exceeds it (the ferric-batch N×-overcommit lesson: a per-worker
    /// budget is a budget on nothing). It also bounds
    /// [`Self::slab_budget_bytes`] from above. Floor: one indivisible unit
    /// (one aux-shell task of the aux-major pass; under a rank stripe, one
    /// exchange round of a single aux shell's strip block) may exceed it.
    /// Under a rank stripe such a round is admitted only when the solve's
    /// memory budget holds it beside the strips; ungated, every rank refuses
    /// it together before any strip is built.
    pub scratch_budget_bytes: usize,
    /// Integral-slab scratch cap (bytes) of the stage-3 batch pass
    /// ([`Eri3Pass::Batches`]), per node and shared across the batch workers:
    /// each slabs under an eighth of the cap and at most eight run at once,
    /// whatever the pool, so the slabs do not follow the thread count. Under a rank stripe
    /// ([`Self::mpi`]) each rank takes `1 / (ranks on this node)` of it, so
    /// the node's slabs do not multiply by the rank count (see
    /// `batch_slab_cap`). It is further capped by
    /// [`Self::scratch_budget_bytes`] and by what the memory budget leaves
    /// beside the strips. It changes how many slabs a batch is cut into, and
    /// the strips only at round-off (the virtual GEMM's row count follows the
    /// slab). Default
    /// [`DIRECT_DEFAULT_SLAB_BUDGET_BYTES`].
    pub slab_budget_bytes: usize,
    /// ε-linked Schwarz virtual-candidate screen (prototype and rows:
    /// `scripts/queue/proto_eps_linked_maps.py`): with `Some(kappa)` and ε > 0, the
    /// pair candidate set C_ij = V_i ∪ V_j keeps virtual `a` iff
    /// scale·q_ia·qmax_j ≥ kappa·ε or scale·q_ja·qmax_i ≥ kappa·ε, with
    /// q_ia = √(b_ia^T V_{D_i D_i}⁻¹ b_ia) the strip-local fitted
    /// diagonal (Cauchy–Schwarz-exact on a global Gram fit; measured
    /// escape-free against the domain-local fit at kappa ≤ 1, both
    /// operators, C8). `None` — or ε = 0 — is the trivial limit (no
    /// refinement). kappa = 1 is the conservative candidate; larger kappa
    /// trades bounded sub-dominant error for smaller pair blocks
    /// (measured C8/erfc/1e-3: kappa=3 cut |C_ij| 40% at +2.9e-6 Ha,
    /// 1600× below the ε truncation).
    pub virt_schwarz_kappa: Option<f64>,
    /// Stats flag: split the integral-fill timer into libint evaluation and
    /// slab scatter (`t_eri3_eval_thread_s` / `t_eri3_scatter_thread_s`).
    /// Splitting buffers each chunk's blocks (an extra copy), so it is OFF
    /// by default; off, only their sum `t_eri3_fill_thread_s` is timed and
    /// the two split timers are NaN. Never changes a result.
    pub split_eri3_timers: bool,
    /// How stage 3 walks the (P|μν) triples. See [`Eri3Pass`].
    pub eri3_pass: Eri3Pass,
    /// MPI context to stripe the assembly over. `None`, or a one-rank
    /// context, is the serial path exactly. With `size > 1` the domain
    /// groups are ordered along the molecule and cut into one contiguous run
    /// per rank; a rank builds strips only for the occupieds in its pairs,
    /// each covering only the partners it has there, and the metric blocks
    /// those need. The ranks then exchange their pair blocks (the
    /// `ragged_transport` module), so every rank returns the full ragged
    /// system and runs the same solve.
    ///
    /// What is distributed: the strip build, the metric and the pair fits,
    /// in time and in memory. What is not: every rank ends up holding all
    /// pair blocks and the solver's vectors, so the solve's footprint does
    /// not shrink with the rank count.
    ///
    /// A strip built over fewer partners goes through differently shaped
    /// GEMMs, so a striped run agrees with the serial one to rounding, not
    /// bit for bit. The ranks must hold identical localized spaces: the
    /// owner of each group is computed on every rank from them. Stage-3 and
    /// stage-5 counters, timers and strip sizes describe this rank's share.
    pub mpi: Option<ferric_core::parallel::ParallelContext>,
    /// Stage-5 provable-empty pair skip ([`crate::lmp2_pair_skip`]): a pair
    /// whose retention test is bounded below ε is not made. Energies are unchanged
    /// (bitwise: a skipped pair is one whose blocks the mask would drop). [`PairSkip::Off`] is the anchor limit; production is
    /// [`PairSkip::Auto`] (on for erfc / terfc, off for Coulomb, where the
    /// bound never reaches a pair).
    pub pair_skip: PairSkip,
    /// Make the integrals of every pair whole. By default those of the smooth cutoff with the
    /// Fock screen are made on the virtuals only whose rows and columns
    /// [`crate::robust_fit::sketch`] estimates to be above a small part of ε, and count as
    /// zero elsewhere. For tests. Local dRPA and LinLCCD always make them whole.
    pub exact_gate: bool,
}

impl DirectConfig {
    /// The locality maps the user-facing integral-direct entry points run
    /// when no map key is given: aux radius 10 Bohr, virtual radius 20 Bohr,
    /// AO tail 1e-4, Schwarz skip 1e-5, the aux-major stage-3 pass
    /// ([`Eri3Pass::AuxMajor`], `batch_merge = 1`), no ε-linked virtual
    /// screen. Measured against the batches pass at merge 4 (release, 6
    /// cores, 6-31G / cc-pVDZ-RI, eps 1e-4, energies identical to 12
    /// digits): stage 3 1.35 -> 0.27 s (C12), 5.17 -> 1.19 s (C20),
    /// 15.6 -> 5.6 s (C32); shell triples 11.2M -> 1.2M, 41.8M -> 3.4M,
    /// 122M -> 8.9M; peak RSS unchanged. ([`Default`] is instead the exactness-anchor configuration,
    /// every map at or near its no-op limit.) The pair gate
    /// ([`AmplitudeLmp2Config::production_direct`]), the Fock screen
    /// (on, κ = [`DIRECT_FOCK_SCREEN_KAPPA`]) and λ-Boys live on
    /// [`AmplitudeLmp2Config`], not here.
    pub fn production() -> Self {
        Self {
            aux_radius_bohr: DIRECT_DEFAULT_AUX_RADIUS_BOHR,
            virt_radius_bohr: Some(DIRECT_DEFAULT_VIRT_RADIUS_BOHR),
            ao_tail: DIRECT_DEFAULT_AO_TAIL,
            schwarz_skip: DIRECT_DEFAULT_SCHWARZ_SKIP,
            batch_merge: 1,
            eri3_pass: Eri3Pass::AuxMajor,
            virt_schwarz_kappa: None,
            pair_skip: PairSkip::Auto,
            ..Self::default()
        }
    }

    /// The ONE place a user-facing (pass, batch_merge) pair is resolved, for
    /// the CLI and Python alike. `pass`: `None` = the production pass
    /// (aux-major), else [`Eri3Pass::parse_config_str`]. `batch_merge`:
    /// `None` = the pass's default (1 for aux-major, [`DIRECT_DEFAULT_BATCH_MERGE`]
    /// for batches). An explicit `batch_merge > 1` with aux-major is an
    /// error, as is `batch_merge = 0`.
    pub fn resolve_pass(
        pass: Option<&str>,
        batch_merge: Option<usize>,
    ) -> Result<(Eri3Pass, usize), String> {
        let pass = match pass {
            None => Self::production().eri3_pass,
            Some(s) => Eri3Pass::parse_config_str(s)?,
        };
        if batch_merge == Some(0) {
            return Err("batch_merge must be >= 1".to_string());
        }
        match (pass, batch_merge) {
            (Eri3Pass::AuxMajor, Some(m)) if m > 1 => Err(format!(
                "batch_merge = {m} needs the batches pass: the aux-major pass \
                 (the default) has no batches; set eri3_pass = \"batches\" or drop batch_merge"
            )),
            (Eri3Pass::AuxMajor, _) => Ok((pass, 1)),
            (Eri3Pass::Batches, m) => Ok((pass, m.unwrap_or(DIRECT_DEFAULT_BATCH_MERGE))),
        }
    }
}

/// Stage-3 integral pass. Both build the same strips to round-off: every strip
/// element sums the same integrals with the same coefficients and the same
/// Schwarz cut. They differ in how often a triple is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Eri3Pass {
    /// Occupied batches, each with its own union slab
    /// ([`DirectConfig::batch_merge`]). A triple needed by several batches is
    /// evaluated once per batch.
    #[default]
    Batches,
    /// One task per aux shell, or for a few of one atom, over the union of the supports of the occupieds
    /// that need that shell: each needed triple is evaluated once. Rejects
    /// `batch_merge > 1`, which has no meaning here. The production pass.
    AuxMajor,
}

impl Eri3Pass {
    /// Strict parser for the user-facing spelling: `"aux-major"` or
    /// `"batches"`; anything else (case, underscores, empty) is an error.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s {
            "aux-major" => Ok(Self::AuxMajor),
            "batches" => Ok(Self::Batches),
            other => Err(format!(
                "unknown eri3_pass {other:?}: expected \"aux-major\" or \"batches\""
            )),
        }
    }

    /// The user-facing spelling ([`Self::parse_config_str`] round-trips it).
    pub fn as_config_str(self) -> &'static str {
        match self {
            Self::AuxMajor => "aux-major",
            Self::Batches => "batches",
        }
    }
}

impl Default for DirectConfig {
    fn default() -> Self {
        Self {
            aux_radius_bohr: 10.0,
            virt_radius_bohr: None,
            smooth_maps: true,
            ao_tail: 0.0,
            schwarz_skip: 0.0,
            batch_merge: 1,
            scratch_budget_bytes: DIRECT_DEFAULT_SCRATCH_BUDGET_BYTES,
            slab_budget_bytes: DIRECT_DEFAULT_SLAB_BUDGET_BYTES,
            virt_schwarz_kappa: None,
            split_eri3_timers: false,
            eri3_pass: Eri3Pass::Batches,
            mpi: None,
            pair_skip: PairSkip::Off,
            exact_gate: false,
        }
    }
}

/// Counters + stage timings of one direct assembly — the honest-measurement
/// surface: strip saturation is the locality claim, so it is reported, not
/// inferred.
#[derive(Debug, Clone, Default)]
pub struct DirectStats {
    /// Mean per-occupied strip aux rows (functions).
    pub strip_rows_mean: f64,
    /// Maximum per-occupied strip aux rows (functions).
    pub strip_rows_max: usize,
    /// Mean per-occupied strip virtual columns.
    pub strip_cols_mean: f64,
    /// Maximum per-occupied strip virtual columns.
    pub strip_cols_max: usize,
    /// Total bytes held by all strips (the peak 3-index working set).
    pub strip_bytes_total: usize,
    /// Per-occupied strips this process built: all `no` serially, under a
    /// rank stripe only the ones its own pairs read.
    pub n_strips_built: usize,
    /// Under a rank stripe with the aux-major pass: strip bytes this process
    /// sent to the other ranks (each strip is built by one owner and shipped;
    /// see `strip_owner`), the exchange rounds, and their wall seconds (part
    /// of `t_eri3_s`). 0 serially.
    pub strip_exchange_bytes: usize,
    pub strip_exchange_rounds: usize,
    pub t_strip_exchange_s: f64,
    /// (P|μν) shell triples actually evaluated (recompute across batches
    /// included — the honest integral-work counter).
    pub n_eri3_shell_triples: u64,
    /// Batch triples skipped by the shell-pair Schwarz cut (0 when
    /// `schwarz_skip` is 0.0).
    pub n_eri3_skipped: u64,
    /// (P|Q) metric shell pairs evaluated (of nshdf·(nshdf+1)/2 total).
    pub n_metric_shell_pairs: usize,
    /// Mean pair virtual-candidate columns |C_ij| after the Schwarz screen,
    /// over unique surviving pairs (the V_i ∪ V_j union sizes when
    /// `virt_schwarz_kappa` is off).
    pub virt_cand_mean: f64,
    /// Maximum of the same |C_ij| over unique surviving pairs.
    pub virt_cand_max: usize,
    /// Stages 1+2 wall seconds: pair gate, per-occupied distance/support maps
    /// and integral batches (integral-free).
    pub t_maps_s: f64,
    /// Stage-3 wall seconds (all batch workers).
    pub t_eri3_s: f64,
    /// Stage-3 split, wall seconds measured on each batch worker's thread
    /// and summed over workers (thread-seconds; NOT CPU time — a descheduled
    /// worker still accrues): the integral fill (libint evaluation +
    /// scatter into the slab) and the half-transform into the strips. Their
    /// sum is below the workers' total by the per-batch setup. This field is
    /// the fill.
    pub t_eri3_fill_thread_s: f64,
    /// The fill split into evaluation and scatter: only with
    /// [`DirectConfig::split_eri3_timers`] (NaN otherwise). The clock is read
    /// per 64-shell-pair chunk, not per triple.
    pub t_eri3_eval_thread_s: f64,
    /// The scatter half of the fill split (NaN unless
    /// [`DirectConfig::split_eri3_timers`]).
    pub t_eri3_scatter_thread_s: f64,
    /// Half-transform thread-seconds, summed over workers (see
    /// `t_eri3_fill_thread_s`).
    pub t_eri3_transform_thread_s: f64,
    /// The serial prefix of `t_eri3_s`, wall seconds: the construction check
    /// and the shell-pair / aux Schwarz factors, before any batch worker runs.
    pub t_eri3_setup_s: f64,
    /// Integral slabs filled, over all batches.
    pub n_eri3_slabs: usize,
    /// Largest single stage-3 slab with every buffer its transform holds
    /// beside it (the occupied half-transform, one occupied's selected rows
    /// and their product, the index maps), measured on the buffers, bytes
    /// (batch pass; 0 on the aux-major pass). Up to one such slab per batch
    /// worker is resident at once.
    pub eri3_slab_bytes_max: usize,
    /// Half-transform floating-point operations actually done
    /// (`Σ_i Σ_{P∈slab} 2·nsf·nnf + 2·nnf·|V_i|`, batch-union axes), and what
    /// the same contraction would cost restricted to i's OWN occupied and
    /// virtual AO support (a counter for the sparsity the transform does not
    /// exploit; batch pass only). On the aux-major pass `transform_flops` counts
    /// its own contraction and the second counter stays 0.
    pub transform_flops: f64,
    /// Half-transform flops restricted to each occupied's own AO support (see
    /// `transform_flops`; 0 on the aux-major pass).
    pub transform_flops_own_support: f64,
    /// Integrals libint wrote, and shell triples it screened to nothing. Only
    /// with [`DirectConfig::split_eri3_timers`] (0 otherwise).
    pub n_eri3_integrals: u64,
    /// Shell triples libint screened to nothing (0 unless
    /// [`DirectConfig::split_eri3_timers`]).
    pub n_eri3_null_blocks: u64,
    /// [`Eri3Pass::AuxMajor`]: largest one-task scratch (slab + half-transformed
    /// slab + occupied coefficients), and how many tasks the scratch budget lets
    /// run at once. 0 on the batch pass.
    pub aux_major_task_bytes_max: usize,
    /// [`Eri3Pass::AuxMajor`]: tasks the scratch budget lets run at once
    /// (0 on the batch pass).
    pub aux_major_concurrency: usize,
    /// [`Eri3Pass::AuxMajor`]: the most tasks actually observed in flight at once
    /// (0 on the batch pass). Never above `aux_major_concurrency`.
    pub aux_major_in_flight_peak: usize,
    /// [`Eri3Pass::AuxMajor`]: bytes of the per-occupied virtual coefficient
    /// blocks, resident for all of stage 3 (0 on the batch pass).
    pub aux_major_coeff_bytes: usize,
    /// Integral batches run (aux-shell tasks on the aux-major pass), and the max/mean wall seconds of one batch
    /// worker (the load-balance counter: max ≫ mean is a tail imbalance).
    pub n_batches: usize,
    /// Longest wall seconds of one batch worker.
    pub batch_work_max_s: f64,
    /// Mean wall seconds of one batch worker.
    pub batch_work_mean_s: f64,
    /// Wall seconds evaluating the needed (P|Q) metric shell pairs.
    pub t_metric_s: f64,
    /// Stage-5 wall seconds: the optional Schwarz virtual-candidate screen,
    /// per-pair-domain fits and ragged assembly.
    pub t_pairs_s: f64,
    /// Pairs whose integrals this rank makes or proves empty.
    pub n_pairs_here: usize,
    /// Wall seconds of the parts of stage 5: `[local fits, occupied gate, pairs]`.
    pub pair_fit_s: [f64; 3],
    /// Bytes of the local fits of this rank: one set of coefficients and residuals
    /// per occupied.
    pub fit_bytes: usize,
    /// Whether each local fit was made once: kept in memory or on scratch disk, or all
    /// integrals of the pairs were made from fits held together. If not, the
    /// fits are made again, with the same bits.
    pub fits_kept: bool,
    /// Local fits made: one per occupied, one more with `virt_schwarz_kappa`. Fits that
    /// are not kept ([`Self::fits_kept`]) count each time all or a part is made again.
    pub n_fit_solves: usize,
    /// Evaluations of the 3-index integrals: 1, or more where the memory budget
    /// does not hold the strips of all orbitals during one.
    pub n_strip_passes: usize,
    /// Whether strips were on scratch disk during the pair fits, on any rank.
    pub strips_on_disk: bool,
    /// Boys localization + localized-space setup (`localized_spaces`),
    /// wall seconds; set by the driver (0 when the assembly is called
    /// directly).
    pub t_loc_s: f64,
    /// The integral-free memory pre-flight of this assembly (see
    /// [`DirectMemoryEstimate`]).
    pub memory: DirectMemoryEstimate,
    /// The largest charge in the memory budget beside the strips and the metric: of a run of
    /// pairs, its integrals, its gate and what makes them, or of the integrals of all pairs
    /// and the fits they are made from, where those are made first.
    pub pair_scratch_bytes_max: usize,
    /// How often the kept tiles of the occupied gate are weighed against the blocks.
    pub n_pair_waves: usize,
    /// The fewest products of pairs that the memory budget let run at once, over the
    /// parts of [`Self::n_pair_waves`]; the threads may be fewer. 0 without a pair.
    pub pair_products_at_once: usize,
    /// The pair-skip mode this run used ([`PairSkip::resolve`]d for the
    /// operator: `Off`, `On` or `Audit`).
    pub pair_skip: PairSkip,
    /// Off-diagonal pairs whose bound is finite (`γ < 1`); 0 when off.
    pub n_pair_skip_bounded: usize,
    /// Pairs the bound proves empty: skipped under `On`, still fitted under
    /// `Audit`.
    pub n_pairs_proved_empty: usize,
    /// Fitted pairs whose Eq-8 mask (and Fock screen) kept nothing.
    pub n_pairs_empty: usize,
    /// Wall seconds of the skip proof: the own-domain eigenvalue floors, the
    /// strip and metric norm tables and the per-pair bounds (0 when off).
    pub t_pair_skip_s: f64,
    /// `Audit`: bounded pairs compared with their fit.
    pub pair_skip_audit_n: usize,
    /// `Audit`: largest `max|g| / bound` over bounded fitted pairs (must be
    /// ≤ 1; 0 unless audit).
    pub pair_skip_audit_max_ratio: f64,
    /// `Audit`: largest `max(|g|, |g̃|/κ) / gate bound` (must be ≤ 1; 0
    /// unless audit).
    pub pair_skip_audit_gate_max_ratio: f64,
    /// `Audit`: pairs proved empty whose fit kept a block (must be 0).
    pub pair_skip_audit_violations: usize,
}

/// Byte accounting of the direct LMP2 path, computed from the locality maps
/// BEFORE any integral is evaluated.
///
/// With `n_ij = |V_i ∪ V_j|` the candidate width of surviving pair `(i,j)`
/// (`i ≤ j`: one block serves `(j,i)` too), `nv` the virtual count and `S` the
/// strips:
///
/// ```text
/// R  = Σ_pairs [ 8·(n² + 2n) + n² + 8·(2n + 2nv) + sizeof(PairBlock) ] pair blocks,
///                                      + 8·n(n + 1) with a smooth cutoff
/// V  = Σ_pairs [  8·n² + sizeof(Array2) ]                              one PCG vector
/// S  = Σ_i [ 8·rows_i·cols_i + 8·(rows_i + naux + cols_i + nv) ]       strips
/// G  = the largest pair's fits, products and gate, one pair at a time    fits
/// assembly peak = max(S + scratch, S + metric + R + G)                 (S on disk: one strip)
/// M  = one matvec worker: a Fock block on n_ij, or the panel of one occupied
/// solve peak    = R + pcg_vectors · V + M                                (more workers: only
///                                                                        what the budget has left)
/// ```
///
/// At ε = 0 the Eq-8 mask keeps every candidate, so `n_ij` is each block's
/// exact width and the estimate is exact (`exact = true`). At ε > 0 the mask
/// drops rows and columns, so it is an upper bound; the assembly then charges
/// each block's exact bytes as it is built instead of refusing on the bound.
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectMemoryEstimate {
    /// Per-occupied unwhitened strips, `S`.
    pub strips_bytes: usize,
    /// The part of `S` that stage 5 holds at least: the largest strip where scratch
    /// disk may have them, else all.
    pub least_strips_bytes: usize,
    /// Domain-restricted 2-center metric blocks.
    pub metric_bytes: usize,
    /// Stage-3 scratch cap actually used by this process: on the batch pass
    /// the slab cap ([`DirectConfig::slab_budget_bytes`] over the ranks on
    /// the node), on the aux-major pass `scratch_budget_bytes`; either one
    /// lowered to what the budget leaves beside `S`.
    pub stage3_scratch_bytes: usize,
    /// The ragged pair system, `R`.
    pub pair_block_bytes: usize,
    /// Stage-5 scratch of the largest pair, `G`: what its integrals and its gate
    /// hold beside everything else when no local fit is kept and the pairs run one
    /// at a time (kept fits and more pairs take only what the budget leaves).
    pub pair_scratch_bytes: usize,
    /// ONE amplitude-shaped PCG vector, `V`.
    pub pcg_vector_bytes: usize,
    /// PCG vectors the solve holds at least: all of them in memory, or what is
    /// left with the rest on scratch disk ([`crate::ragged::pcg_least_vectors`]).
    pub pcg_vectors: usize,
    /// What one worker of the solve's matvec holds, `M`.
    pub matvec_worker_bytes: usize,
    /// Whether `R` and `V` are exact (ε = 0) rather than candidate bounds.
    pub exact: bool,
}

impl DirectMemoryEstimate {
    /// Stage 3 (strips + slab scratch) or stage 5
    /// ([`fits_peak`](Self::fits_peak)), whichever is larger.
    pub fn assembly_peak(&self) -> usize {
        (self.strips_bytes + self.stage3_scratch_bytes).max(self.fits_peak())
    }

    /// Stage 5: the strips it holds at least, metric, pair blocks and one pair's
    /// scratch.
    pub fn fits_peak(&self) -> usize {
        self.least_strips_bytes + self.fits_beside_strips()
    }

    fn fits_beside_strips(&self) -> usize {
        self.metric_bytes + self.pair_block_bytes + self.pair_scratch_bytes
    }

    /// The ragged system, the PCG iteration vectors and one matvec worker.
    pub fn solve_peak(&self) -> usize {
        self.pair_block_bytes + self.pcg_vectors * self.pcg_vector_bytes + self.matvec_worker_bytes
    }

    /// The larger of the assembly and solve peaks.
    pub fn peak(&self) -> usize {
        self.assembly_peak().max(self.solve_peak())
    }

    /// The peak without the stage-3 slab scratch (which the budget blocks):
    /// the pair fits ([`fits_peak`](Self::fits_peak)) or the solve. This is
    /// what the gate compares with the budget.
    pub fn resident_peak(&self) -> usize {
        self.fits_peak().max(self.solve_peak())
    }
}

/// Bytes the [`PairBlock`] of one pair `i ≤ j`, of shape `n × n` over `nv`
/// virtuals, holds: its [`PairBlock::heap_bytes`] at exact capacities plus its
/// slot in `Ragged::pairs`, with `n_shift` listed level shifts
/// ([`smooth_maps::n_shifts`]).
fn pair_bytes(n: usize, nv: usize, n_shift: usize) -> usize {
    let (us, f) = (std::mem::size_of::<usize>(), std::mem::size_of::<f64>());
    let shift = std::mem::size_of::<(u32, f64)>() * n_shift;
    std::mem::size_of::<PairBlock>() + us * 2 * (n + nv) + n * n + f * (n * n + 2 * n) + shift
}

/// Bytes of one amplitude-shaped block (as [`crate::ragged::amplitude_vector_bytes`]).
fn amp_block_bytes(na: usize, nb: usize) -> usize {
    std::mem::size_of::<Array2<f64>>() + std::mem::size_of::<f64>() * na * nb
}

/// The memory budget the assembly is gated against: the LMP2 solve that
/// consumes it must fit, so the pre-flight refuses an exact over-budget
/// estimate up front and stage 5 charges every built block.
#[derive(Debug, Clone, Copy)]
struct SolveGate {
    budget_bytes: usize,
}

/// The memory budget of an assembly.
#[derive(Debug, Clone, Copy)]
struct AssemblyBudget {
    bytes: usize,
    /// Whether it is also the [`SolveGate`]: a run that needs more is refused.
    /// Without, it decides only how the strips of the occupied gate are built and
    /// where they are.
    gated: bool,
    /// Without `gated`: refuse pair blocks that, with the least solve, are over
    /// these bytes. The strips are placed as without it.
    block_ceiling: Option<usize>,
}

impl AssemblyBudget {
    fn gate(self) -> Option<SolveGate> {
        self.gated.then_some(SolveGate {
            budget_bytes: self.bytes,
        })
    }

    /// The gate of the pair fits and their blocks.
    fn block_gate(self) -> Option<SolveGate> {
        let ceiling = self.block_ceiling;
        self.gate()
            .or(ceiling.map(|budget_bytes| SolveGate { budget_bytes }))
    }
}

/// The stage-3 slab scratch under a budget: the configured cap, lowered to
/// what the budget leaves beside the strips (at least one byte, which slabs
/// one aux shell at a time).
fn stage3_scratch(configured: usize, budget: usize, strips: usize) -> usize {
    configured.min(budget.saturating_sub(strips).max(1))
}

// Ranks of a `world`-rank stripe that share this node (shared with the
// distributed XC grid's budget split; see the core function).
use ferric_core::parallel::ranks_sharing_node;

/// The launcher's node-local rank count, `None` when no launcher variable
/// parses as a positive count (unset, or Slurm's `"4,2"`): the world-size
/// fallback of [`ranks_sharing_node`] then applies, never a guessed 1.
fn launcher_local_ranks() -> Option<usize> {
    ferric_core::parallel::local_ranks_hint_with(|k| std::env::var(k).ok())
}

/// The batch-pass workers [`DirectConfig::slab_budget_bytes`] is shared over:
/// at most this many batches run at once, on any pool.
const SLAB_WORKERS: usize = 8;

/// This process's batch-pass slab cap: [`DirectConfig::slab_budget_bytes`]
/// over the ranks sharing the node (1 without a multi-rank stripe), never
/// above `scratch` (the stage-3 scratch after the memory gate), at least one
/// byte (one aux shell per slab).
fn batch_slab_cap(dcfg: &DirectConfig, scratch: usize) -> usize {
    let ranks = dcfg
        .mpi
        .map_or(1, |c| ranks_sharing_node(c.size, launcher_local_ranks()));
    (dcfg.slab_budget_bytes / ranks).min(scratch).max(1)
}

/// The typed refusal: names the estimate, the budget and the knobs.
fn memory_refusal(est: &DirectMemoryEstimate, budget: usize, lead: &str) -> FerricError {
    let gb = |b: usize| b as f64 / 1e9;
    FerricError::MemoryExhausted(format!(
        "lmp2_direct: {lead}: resident peak {:.2} GB (pair blocks {:.2} GB + {} PCG amplitude vectors \
         {:.2} GB + matvec scratch {:.2} GB; strips {:.2} GB, metric {:.2} GB, pair-fit scratch {:.2} GB) is over the memory budget of {:.2} GB. \
         The pair blocks and these PCG vectors stay resident for the whole solve. Raise [memory] budget_gb / FERRIC_MEM_BUDGET_GB, or shrink the pair blocks: \
         a larger [local] eps, a smaller virt_radius, or the pair gate (gate_cal)",
        gb(est.resident_peak()),
        gb(est.pair_block_bytes),
        est.pcg_vectors,
        gb(est.pcg_vectors * est.pcg_vector_bytes),
        gb(est.matvec_worker_bytes),
        gb(est.strips_bytes),
        gb(est.metric_bytes),
        gb(est.pair_scratch_bytes),
        gb(budget),
    ))
}

/// Heap bytes of one [`Strip`] of `rows` aux rows by `cols` virtuals (its
/// values and index vectors), as the pre-flight charges it.
fn strip_heap_bytes(rows: usize, cols: usize, naux: usize, nv: usize) -> usize {
    let us = std::mem::size_of::<usize>();
    std::mem::size_of::<Strip>() + 8 * rows * cols + us * (rows + naux + cols + nv)
}

/// What one worker of the solve's products holds, from the virtuals of the pairs.
struct MatvecWorker {
    nv: usize,
    /// The pairs of each occupied orbital and the union of their virtuals.
    of_occ: Vec<(usize, BTreeSet<usize>)>,
    /// The largest Fock block that is copied.
    fock_copy: usize,
}

impl MatvecWorker {
    fn new(no: usize, nv: usize) -> Self {
        Self {
            nv,
            of_occ: vec![Default::default(); no],
            fock_copy: 0,
        }
    }

    fn add_pair(&mut self, (i, j): (usize, usize), dom: &[usize]) {
        let n = dom.len();
        let copy = if n < self.nv { 8 * n * n } else { 0 };
        self.fock_copy = self.fock_copy.max(copy);
        for k in if i == j { vec![i] } else { vec![i, j] } {
            self.of_occ[k].0 += 1;
            self.of_occ[k].1.extend(dom);
        }
    }

    fn bytes(&self) -> usize {
        let panel = |(pairs, dom): &(usize, BTreeSet<usize>)| match pairs {
            0 => 0,
            _ => crate::pair_product::panel_bytes(self.nv, *pairs, dom.len()),
        };
        let panels = self.of_occ.iter().map(panel).max();
        self.fock_copy.max(panels.unwrap_or(0))
    }
}

/// The integral-free pre-flight (see [`DirectMemoryEstimate`]); the stage-3
/// scratch is left at 0 for the caller to fill. `on_disk`: scratch disk may hold the
/// strips.
fn preflight_memory(
    maps: &LocalityMaps,
    need: &ShellPairSet,
    dfbs: &PreparedBasis,
    no: usize,
    nv: usize,
    cut: Cutoff,
    on_disk: bool,
) -> DirectMemoryEstimate {
    let eps = cut.eps;
    let dims_df = dfbs.shell_dims();
    let naux = dfbs.nbasis();
    let strips = (0..no).map(|i| maps.strip_bytes(i, dims_df, (naux, nv)));
    let strips_bytes = strips.clone().sum();
    let least_strips_bytes = match on_disk {
        true => strips.max().unwrap_or(0),
        false => strips_bytes,
    };
    let metric_bytes = need
        .iter()
        .map(|(sp, sq)| 8 * dims_df[sp] * dims_df[sq])
        .sum::<usize>()
        + 4 * dfbs.nshells() * dfbs.nshells();
    let (mut pair_block_bytes, mut pcg_vector_bytes) = (0usize, 0usize);
    let mut worker = MatvecWorker::new(no, nv);
    for i in 0..no {
        for j in i..no {
            if !maps.keep[i * no + j] {
                continue;
            }
            let dom = sorted_union([
                maps.virt_dom[i].iter().copied(),
                maps.virt_dom[j].iter().copied(),
            ]);
            let n = dom.len();
            if n == 0 {
                continue;
            }
            let n_shift = n_shifts(cut, n, &pair_reach(maps.reach.as_ref(), (i, j), &dom));
            pair_block_bytes += pair_bytes(n, nv, n_shift);
            pcg_vector_bytes += amp_block_bytes(n, n);
            worker.add_pair((i, j), &dom);
        }
    }
    let pair_scratch_bytes = robust::least_scratch(maps, dims_df, no, gate_squares(eps, true));
    DirectMemoryEstimate {
        strips_bytes,
        least_strips_bytes,
        metric_bytes,
        stage3_scratch_bytes: 0,
        pair_block_bytes,
        pair_scratch_bytes,
        pcg_vector_bytes,
        pcg_vectors: crate::ragged::pcg_least_vectors(maps.stripe.is_some()),
        matvec_worker_bytes: worker.bytes(),
        exact: eps == 0.0,
    }
}

/// One batch worker's stage-3 timers (thread-seconds).
#[derive(Debug, Clone, Copy, Default)]
struct BatchTimers {
    fill_s: f64,
    eval_s: f64,
    scatter_s: f64,
    transform_s: f64,
    total_s: f64,
    n_slabs: usize,
    transform_flops: f64,
    transform_flops_own_support: f64,
    n_integrals: u64,
    n_null_blocks: u64,
    /// Largest live slab this worker held, measured on the buffers
    /// themselves ([`SlabDims::live_bytes`] bounds it).
    slab_bytes_max: usize,
}

/// One batch's output: its strips, evaluated/skipped triple counts and
/// timers.
type BatchOut = (Vec<(usize, Strip)>, u64, u64, BatchTimers);

/// One occupied's sparse unwhitened RI strip: `b[(r, c)] = (P_r | i a_c)`.
struct Strip {
    /// Global aux FUNCTION ids of the rows (sorted).
    rows: Vec<usize>,
    /// naux-length inverse map (usize::MAX = absent).
    row_pos: Vec<usize>,
    /// Global virtual ids of the columns (sorted).
    cols: Vec<usize>,
    /// nv-length inverse map (usize::MAX = absent).
    col_pos: Vec<usize>,
    /// The values, `rows × cols` row-major; empty once [`store_strips`] moved
    /// them to scratch disk or [`Strip::forget`] dropped them.
    b: RwLock<Array2<f64>>,
    /// The values on scratch disk: matrix `k` of the file of its pass
    /// ([`store_strips`]); `None` while they are in `b`.
    disk: Option<(Arc<ColumnFile>, usize)>,
}

impl Strip {
    /// A zero strip on these aux-function rows and virtual columns (both
    /// sorted), with its `naux`- and `nv`-length inverse maps.
    fn zeros(rows: Vec<usize>, cols: Vec<usize>, naux: usize, nv: usize) -> Self {
        let mut row_pos = vec![usize::MAX; naux];
        for (k, &f) in rows.iter().enumerate() {
            row_pos[f] = k;
        }
        let mut col_pos = vec![usize::MAX; nv];
        for (k, &a) in cols.iter().enumerate() {
            col_pos[a] = k;
        }
        let b = Array2::<f64>::zeros((rows.len(), cols.len()));
        Self {
            rows,
            row_pos,
            cols,
            col_pos,
            b: RwLock::new(b),
            disk: None,
        }
    }

    /// Elements of the values, wherever they are.
    fn len(&self) -> usize {
        self.rows.len() * self.cols.len()
    }

    /// The placeholder for an occupied this rank does not build under a
    /// rank stripe. Its inverse maps are empty, so any read of it panics on
    /// the index instead of returning a zero integral.
    fn absent() -> Self {
        Self {
            rows: Vec::new(),
            row_pos: Vec::new(),
            cols: Vec::new(),
            col_pos: Vec::new(),
            b: RwLock::default(),
            disk: None,
        }
    }

    /// The values in memory.
    fn values(&self) -> RwLockReadGuard<'_, Array2<f64>> {
        self.b.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn values_mut(&mut self) -> &mut Array2<f64> {
        self.b.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    /// [`Self::values`] of a strip that is not on disk, for a reader of the pair fits.
    fn held(&self) -> Result<RwLockReadGuard<'_, Array2<f64>>, FerricError> {
        let b = self.values();
        match b.len() == self.len() {
            true => Ok(b),
            false => Err(FerricError::General(
                "lmp2_direct: a strip is read after the last pair that needs it".into(),
            )),
        }
    }

    /// Drop the values in memory, which no reader needs any more. Their bytes.
    fn forget(&self) -> usize {
        let mut b = self.b.write().unwrap_or_else(PoisonError::into_inner);
        8 * std::mem::take(&mut *b).len()
    }

    /// `f` on the values `rows × cols` (row-major): the in-memory block, or
    /// the strip read from scratch disk into a buffer of this call (several
    /// threads may read strips at once). The same bits either way.
    fn with_b<R>(&self, f: impl FnOnce(ArrayView2<'_, f64>) -> R) -> Result<R, FerricError> {
        match &self.disk {
            None => Ok(f(self.held()?.as_standard_layout().view())),
            Some((file, k)) => Ok(f(file.whole(*k)?.view())),
        }
    }

    /// The columns `at[r]` of the values of each `strips[r]`, in memory. Those on disk
    /// are read in one `pass` over each file.
    fn columns(
        strips: &[&Strip],
        at: &[Vec<usize>],
        pass: Pass,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let runs: Vec<_> = at.iter().map(|at| column_runs(at)).collect();
        let all: Vec<_> = strips.iter().map(|st| 0..st.rows.len()).collect();
        let zeros = |(st, at): (&&Strip, &Vec<usize>)| Array2::zeros((st.rows.len(), at.len()));
        let mut out: Vec<Array2<f64>> = strips.iter().zip(at).map(zeros).collect();
        let mut files: Vec<(&Arc<ColumnFile>, Vec<Wanted<'_>>)> = Vec::new();
        for (r, (st, out)) in strips.iter().zip(&mut out).enumerate() {
            let Some((file, k)) = &st.disk else {
                for (from, to) in st.held()?.rows().into_iter().zip(out.rows_mut()) {
                    copy_runs(&runs[r], from, to);
                }
                continue;
            };
            let wanted = Wanted {
                k: *k,
                rows: std::slice::from_ref(&all[r]),
                runs: &runs[r],
                out: out.view_mut(),
            };
            match files.iter_mut().find(|(f, _)| Arc::ptr_eq(f, file)) {
                Some((_, of)) => of.push(wanted),
                None => files.push((file, vec![wanted])),
            }
        }
        for (file, wanted) in files {
            file.read(wanted, pass)?;
        }
        Ok(out)
    }
}

/// Where stage 5 reads the strips from, decided once stage 3 has built them in one
/// part, by [`crate::local_memory::decide_local_stores`] on a plan of what stage 5
/// holds beside them (the metric blocks and the pair blocks of `est`) under
/// `budget`. They
/// stay in memory when that fits; otherwise every strip's values move into one
/// [`ColumnFile`] on scratch disk, and each reader reads the virtuals it needs of a
/// strip: stage 5 then holds at most one strip per worker thread instead of all of them. The values read back are the bits written.
///
/// Not recomputable: a strip is the sum of every stage-3 slab's contribution
/// to one occupied, so regenerating one strip would rerun the 3-index pass
/// over its whole extended aux domain, the pass the strips exist to do once.
/// `false` when the disk failed, which leaves them in memory.
fn store_strips(
    strips: &mut [Strip],
    est: &DirectMemoryEstimate,
    budget: usize,
) -> Result<bool, FerricError> {
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};
    use ferric_tensors::store::StoragePolicy;
    let lens: Vec<usize> = strips.iter().map(|st| st.values().len()).collect();
    let mut plan = MemoryPlan::resolve(Some(budget), "lmp2_direct stage 5 (pair fits)");
    plan.reserve("metric blocks", est.metric_bytes / 8, Lifetime::Resident);
    let mut want = RaggedStore::want("lmp2_direct per-occupied RI strips", &lens, 1);
    // On disk every worker thread may hold one strip it is gathering from: the
    // charge (not a width, so no bits depend on it) is the largest strip per
    // thread, as two panels.
    want.panel_rows = want
        .panel_rows
        .saturating_mul(rayon::current_num_threads().div_ceil(2).max(1));
    // At ε > 0 the pair-block figure is the candidate-domain bound, loose by
    // construction: it may send the strips to disk, but it must not refuse a
    // run (`BlockCharge` refuses on the blocks actually built). So it is
    // charged only up to what is left beside the strips where they may go: on
    // disk, or in memory when the policy keeps them there.
    let mut pair_blocks = (est.pair_block_bytes + est.pair_scratch_bytes) / 8;
    if !est.exact {
        let least = match crate::local_memory::local_storage_policy()? {
            StoragePolicy::Memory => Tier::Memory,
            _ => Tier::Disk,
        };
        let room = (plan.budget_bytes() / 8)
            .saturating_sub(est.metric_bytes / 8)
            .saturating_sub(want.charged_elems(least));
        pair_blocks = pair_blocks.min(room);
    }
    plan.reserve(
        "pair blocks and one pair's scratch",
        pair_blocks,
        Lifetime::Resident,
    );
    let tier = crate::local_memory::decide_local_stores(&mut plan, &[want])?[0].tier;
    Ok(tier == Tier::Memory || strip_passes::to_disk(strips))
}

#[cfg(test)]
thread_local! {
    /// Test-only: how many times [`store_strips`] moved strips to disk on
    /// this thread.
    static STRIPS_STORED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn sorted_union<T: Ord>(lists: impl IntoIterator<Item = impl IntoIterator<Item = T>>) -> Vec<T> {
    let set: BTreeSet<T> = lists.into_iter().flatten().collect();
    set.into_iter().collect()
}

/// `FERRIC_MEM_TRACE` line at a stage boundary: current and peak RSS beside
/// the byte counts this module accounts for there. Informational only.
pub(crate) fn mem_trace(stage: &str, fields: &[(&str, usize)]) {
    if !ferric_core::memory::trace_enabled() {
        return;
    }
    let gb = |b: Option<usize>| b.map_or("n/a".to_string(), |b| format!("{:.3}", b as f64 / 1e9));
    let mut line = format!(
        "[ferric-mem] lmp2-direct {stage} rss={} GB peak={} GB",
        gb(ferric_core::memory::read_own_rss_bytes()),
        gb(ferric_core::memory::sys::own_peak_rss_bytes())
    );
    for (k, v) in fields {
        line.push_str(&format!(" {k}={:.3}", *v as f64 / 1e9));
    }
    eprintln!("{line}");
}

fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Per-shell max |C| support selection for one coefficient column.
fn supp_shells(prep: &PreparedBasis, col: ndarray::ArrayView1<f64>, tail: f64) -> Vec<usize> {
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    (0..prep.nshells())
        .filter(|&sh| {
            let mut m = 0.0f64;
            for f in 0..dims[sh] {
                m = m.max(col[offs[sh] + f].abs());
            }
            m >= tail
        })
        .collect()
}

/// The evaluated `(P|Q)` metric shell-pair blocks, keyed `(sp ≥ sq)` through
/// a dense `nsh_df²` id table (was a `HashMap<(usize, usize), Array2>`).
struct MetricBlocks {
    nsh: usize,
    id: Vec<u32>,
    blocks: Vec<Array2<f64>>,
}

impl MetricBlocks {
    /// Heap bytes of the evaluated blocks and the shell-pair index.
    fn bytes(&self) -> usize {
        8 * self.blocks.iter().map(Array2::len).sum::<usize>() + 4 * self.id.len()
    }

    /// Block `(sp, sq)` with `sp ≥ sq`; `None` when it was never evaluated.
    fn get(&self, sp: usize, sq: usize) -> Option<&Array2<f64>> {
        let k = self.id[sp * self.nsh + sq];
        (k != u32::MAX).then(|| &self.blocks[k as usize])
    }
}

/// The metric shell pairs `(sp ≥ sq)` with one shell in the rows of a strip and the
/// other in the fit domain of the same occupied: what the fits, their residuals and
/// their products read.
fn metric_need_pairs((rows, domains): (&[Vec<usize>], &[Vec<usize>]), nsh: usize) -> ShellPairSet {
    let mut mark = vec![false; nsh * nsh];
    for (rows, domain) in rows.iter().zip(domains) {
        for &p in rows {
            for &q in domain {
                mark[p.max(q) * nsh + p.min(q)] = true;
            }
        }
    }
    ShellPairSet::from_fn(nsh, Triangle::Lower, |sp, sq| mark[sp * nsh + sq])
}

/// Evaluate the needed metric blocks (rayon, one 2-center engine per
/// worker) into a [`MetricBlocks`] store.
fn eval_metric_blocks(
    op: Operator,
    dfbs: &PreparedBasis,
    need: &ShellPairSet,
) -> Result<MetricBlocks, FerricError> {
    use rayon::prelude::*;
    let dims_df = dfbs.shell_dims();
    let nsh = dfbs.nshells();
    Engine::new_2center(op, dfbs, DF_ERI_PRECISION)?;
    let blocks: Vec<Array2<f64>> = (0..need.len())
        .into_par_iter()
        .map_init(
            || {
                Engine::new_2center(op, dfbs, DF_ERI_PRECISION)
                    .expect("2-center engine (pre-validated)")
            },
            |eng, k| {
                let (sp, sq) = need.get(k);
                let (np, nq) = (dims_df[sp], dims_df[sq]);
                let vals = eng.compute_eri2(dfbs, sp, sq);
                let mut blk = Array2::<f64>::zeros((np, nq));
                for p in 0..np {
                    for q in 0..nq {
                        blk[(p, q)] = vals[p * nq + q];
                    }
                }
                blk
            },
        )
        .collect();
    let mut id = vec![u32::MAX; nsh * nsh];
    for (k, (sp, sq)) in need.iter().enumerate() {
        id[sp * nsh + sq] = u32::try_from(k).map_err(|_| {
            FerricError::General("lmp2_direct: more than 2^32 metric shell pairs".to_string())
        })?;
    }
    Ok(MetricBlocks { nsh, id, blocks })
}

/// Function ids of a sorted shell list.
fn shell_funcs(prep: &PreparedBasis, shells: &[usize]) -> Vec<usize> {
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let mut out = Vec::new();
    for &sh in shells {
        out.extend(offs[sh]..offs[sh] + dims[sh]);
    }
    out
}

/// The blocks of some pairs, each with its slot.
type SlotOut = Vec<(usize, Vec<PairBlock>)>;

/// Seconds since `clock`, which restarts.
fn lap(clock: &mut Instant) -> f64 {
    let t = clock.elapsed().as_secs_f64();
    *clock = Instant::now();
    t
}

/// Cauchy–Schwarz factors for the stage-3 batch triple cut, same-op
/// kernel: |(P|μν)| ≤ √(P|P) · Q(μν), with the aux factor per aux SHELL
/// (√ of the max (P|P) diagonal over the shell — conservative at shell
/// granularity; dropping it makes the cut non-conservative wherever
/// √(P|P) > 1, found in review before any merge). `None` when the cut is
/// off. Schwarz bounds exist for Coulomb/erf/erfc/terfc only, so the error
/// names the `schwarz_skip = 0.0` fix; terfc factors carry the table-error
/// inflation of `schwarz::bound_inflation`.
///
/// The returned pair factor is `Q(μν) · w(μν)`, where `w` bounds the
/// orbital coefficients the triple is transformed with (see
/// [`coefficient_pair_weights`]): the cut then drops a shell triple only
/// when each of its FUNCTION triples contributes below `schwarz_skip` to
/// every TRANSFORMED entry `(P|ia)`, not just when its raw value is small.
/// It is a per-function-triple bound: the dropped shell block's summed
/// contribution to one `(P|ia)` can reach `n_μ n_ν` times it (the shell
/// sizes), and nothing bounds the sum over all dropped triples; the cut's
/// error is calibrated by measurement, as the raw cut's was. A bound on the raw `(P|μν)`
/// alone is not a bound on what it feeds: in a near-linearly-dependent
/// basis the localized virtuals carry |C| ~ 10² (aug-cc-pVDZ n-C12H26:
/// max |C_v| 119), and the raw cut at 1e-5 moved E_corr by -91 mHa, to
/// 79 mHa below canonical RI-MP2 (C10: -7.3 mHa; measured 2026-11-25,
/// `production_schwarz_cut_is_harmless_in_a_diffuse_basis`).
fn schwarz_triple_factors(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    spaces: &LocalizedSpaces,
    dcfg: &DirectConfig,
) -> Result<Option<(Array2<f64>, Vec<f64>)>, FerricError> {
    triple_factors_of(op, obs, dfbs, (&spaces.c_locc, &spaces.c_vloc), dcfg)
}

/// [`schwarz_triple_factors`] from the coefficients of the occupieds and virtuals themselves.
fn triple_factors_of(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    (c_occ, c_vir): (&Array2<f64>, &Array2<f64>),
    dcfg: &DirectConfig,
) -> Result<Option<(Array2<f64>, Vec<f64>)>, FerricError> {
    let schwarz_skip = dcfg.schwarz_skip;
    if schwarz_skip <= 0.0 {
        return Ok(None);
    }
    if dcfg.skip_window().is_some() {
        return smooth_triple_factors(op, obs, dfbs, (c_occ, c_vir), schwarz_skip).map(Some);
    }
    let sb = ferric_scf::screening::SchwarzBounds::compute(op, obs)
        .map_err(|e| no_schwarz_bounds(op, schwarz_skip, e))?;
    // The aux factor is the library's validated per-shell table (floored,
    // terfc-inflated), not a private copy.
    let qp_shell = ferric_integrals::schwarz::schwarz3_aux(op, dfbs)?;
    let w = coefficient_pair_weights(obs, c_occ, c_vir);
    Ok(Some((sb.q * w, qp_shell)))
}

/// The error of a triple cut asked for an operator without Schwarz bounds.
fn no_schwarz_bounds(op: Operator, schwarz_skip: f64, e: FerricError) -> FerricError {
    FerricError::General(format!(
        "lmp2_direct: schwarz_skip = {schwarz_skip} requires shell-pair Schwarz bounds, \
         unavailable for operator {:?} ({e}); set schwarz_skip = 0.0 for this operator",
        op.kind
    ))
}

/// Largest |C_μk| over the functions μ of each obs shell and every column k.
fn shell_coeff_max(prep: &PreparedBasis, c: &Array2<f64>) -> Vec<f64> {
    let (dims, offs) = (prep.shell_dims(), prep.shell_offsets());
    (0..prep.nshells())
        .map(|sh| {
            c.slice(s![offs[sh]..offs[sh] + dims[sh], ..])
                .iter()
                .fold(0.0f64, |m, x| m.max(x.abs()))
        })
        .collect()
}

/// `w(μν) = max(1, cᵒ_μ cᵛ_ν + cᵒ_ν cᵛ_μ)` per shell pair, with `cᵒ`/`cᵛ`
/// the per-shell max |C| of the active occupieds / the virtuals: one stored
/// triple `(P|μν)` enters `(P|ia) = Σ_μν C_μi C_νa (P|μν)` through both
/// orientations, `(C_μi C_νa + C_νi C_μa)(P|μν)`, so
/// `√(P|P)·Q(μν)·w(μν) < skip` bounds each dropped FUNCTION triple's
/// contribution to every transformed entry by `skip` (the shell block sums
/// up to `n_μ n_ν` of them; `schwarz_cut_bounds_the_transformed_entries`
/// checks the function-level claim). The floor at 1 keeps the cut never
/// LOOSER than the raw-value cut it replaces: without it the small
/// coefficients of a compact basis drop more triples (C20/6-31G moved
/// +2.7 µHa from the no-cut energy, vs -0.2 µHa for the raw cut, same RHF),
/// because the per-triple bound says nothing about the sum over the triples
/// dropped. The raw cut's calibration (C12-C48 6-31G) therefore still holds
/// wherever every `w ≤ 1`.
fn coefficient_pair_weights(
    obs: &PreparedBasis,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
) -> Array2<f64> {
    let (co, cv) = (shell_coeff_max(obs, c_occ), shell_coeff_max(obs, c_vir));
    let n = obs.nshells();
    Array2::from_shape_fn((n, n), |(a, b)| (co[a] * cv[b] + co[b] * cv[a]).max(1.0))
}

/// Borrowed, read-only context of the stage-3 batch workers. Extracted from
/// the assembly driver (complexity ceiling); the per-batch arithmetic is
/// IDENTICAL to the pre-extraction inline loop.
struct BatchCtx<'a> {
    op: Operator,
    obs: &'a PreparedBasis,
    dfbs: &'a PreparedBasis,
    /// Number of virtuals (the columns the strips' inverse maps are sized by).
    nv: usize,
    /// Coefficients of the orbitals whose strips the pass builds: the occupieds,
    /// their dressed copies ([`strip_passes`]) or both. The maps below have one
    /// entry per column.
    c_occ: &'a Array2<f64>,
    /// Coefficients of the virtuals.
    c_virt: &'a Array2<f64>,
    aux_ext: &'a [Vec<usize>],
    virt_ext: &'a [Vec<usize>],
    occ_supp: &'a [Vec<usize>],
    virt_supp: &'a [Vec<usize>],
    /// Shell-pair Schwarz factors (Q(μν), per-aux-shell √max(P|P)) when the
    /// triple cut is on.
    qpair: Option<&'a (Array2<f64>, Vec<f64>)>,
    schwarz_skip: f64,
    /// The switch of the triple cut ([`DirectConfig::skip_window`]).
    skip_window: Option<crate::cutoff::Switch>,
    /// Per-worker share of the process's batch-pass slab cap
    /// ([`batch_slab_cap`]), bytes.
    worker_budget: usize,
    /// [`DirectConfig::split_eri3_timers`].
    split_timers: bool,
}

/// One batch's compact AO axes: the occupied-support functions `s` and
/// the virtual-support functions `n`, with their shell sets and nao-length
/// inverse maps.
struct BatchAxes {
    u_shells: Vec<usize>,
    in_s: Vec<bool>,
    in_n: Vec<bool>,
    s_pos: Vec<usize>,
    n_pos: Vec<usize>,
    nsf: usize,
    nnf: usize,
}

impl BatchAxes {
    fn new(ctx: &BatchCtx<'_>, is: &[usize], batch_virts: &[usize]) -> Self {
        let obs = ctx.obs;
        let nao = obs.nbasis();
        let s_shells = sorted_union(is.iter().map(|&i| ctx.occ_supp[i].iter().copied()));
        let n_shells = sorted_union(
            batch_virts
                .iter()
                .map(|&a| ctx.virt_supp[a].iter().copied()),
        );
        let s_funcs = shell_funcs(obs, &s_shells);
        let n_funcs = shell_funcs(obs, &n_shells);
        let mut s_pos = vec![usize::MAX; nao];
        for (k, &f) in s_funcs.iter().enumerate() {
            s_pos[f] = k;
        }
        let mut n_pos = vec![usize::MAX; nao];
        for (k, &f) in n_funcs.iter().enumerate() {
            n_pos[f] = k;
        }
        let u_shells = sorted_union([s_shells.iter().copied(), n_shells.iter().copied()]);
        let mut in_s = vec![false; obs.nshells()];
        for &sh in &s_shells {
            in_s[sh] = true;
        }
        let mut in_n = vec![false; obs.nshells()];
        for &sh in &n_shells {
            in_n[sh] = true;
        }
        Self {
            u_shells,
            in_s,
            in_n,
            s_pos,
            n_pos,
            nsf: s_funcs.len(),
            nnf: n_funcs.len(),
        }
    }
}

/// Per-occupied support-masked coefficients on the batch's compact axes:
/// the occupied columns as the rows of one `(|is|, nsf)` matrix, and each
/// occupied's (nnf, |virt_ext_i|) virtual block.
fn batch_coefficients(
    ctx: &BatchCtx<'_>,
    ax: &BatchAxes,
    is: &[usize],
) -> (Array2<f64>, Vec<Array2<f64>>) {
    let dims_obs = ctx.obs.shell_dims();
    let offs_obs = ctx.obs.shell_offsets();
    let mut c_occ = Array2::<f64>::zeros((is.len(), ax.nsf));
    for (k, &i) in is.iter().enumerate() {
        for &sh in &ctx.occ_supp[i] {
            for f in 0..dims_obs[sh] {
                let g = offs_obs[sh] + f;
                c_occ[(k, ax.s_pos[g])] = ctx.c_occ[(g, i)];
            }
        }
    }
    let c_virt: Vec<Array2<f64>> = is
        .iter()
        .map(|&i| {
            let cols = &ctx.virt_ext[i];
            let mut cv = Array2::<f64>::zeros((ax.nnf, cols.len()));
            for (k, &a) in cols.iter().enumerate() {
                for &sh in &ctx.virt_supp[a] {
                    for f in 0..dims_obs[sh] {
                        let g = offs_obs[sh] + f;
                        cv[(ax.n_pos[g], k)] = ctx.c_virt[(g, a)];
                    }
                }
            }
            cv
        })
        .collect();
    (c_occ, c_virt)
}

/// Zeroed strips (rows = i's extended aux functions, cols = i's extended
/// virtuals) for the batch's occupieds.
fn alloc_strips(ctx: &BatchCtx<'_>, is: &[usize]) -> Vec<Strip> {
    is.iter()
        .map(|&i| {
            Strip::zeros(
                shell_funcs(ctx.dfbs, &ctx.aux_ext[i]),
                ctx.virt_ext[i].clone(),
                ctx.dfbs.nbasis(),
                ctx.nv,
            )
        })
        .collect()
}

/// One (μ, ν) shell pair a batch needs: the shells, which slab orientations
/// it feeds (μ∈s,ν∈n and/or ν∈s,μ∈n), and its Schwarz factor `Q(μν)`
/// (0 when the triple cut is off).
#[derive(Debug, Clone, Copy)]
struct NeedPair {
    ua: usize,
    ub: usize,
    need_ab: bool,
    need_ba: bool,
    q: f64,
}

/// Timer granularity of [`fill_slab`]: the clock is read once per chunk of
/// this many shell pairs (twice when the eval/scatter split is on).
const FILL_CHUNK: usize = 64;

impl NeedPair {
    /// The pair of `shells[x]`, `shells[y]` with the slab orientations it
    /// feeds; `None` when it feeds neither. `in_s` / `in_n`: the shell is on
    /// that axis.
    fn new(
        (ua, ub): (usize, usize),
        in_s: impl Fn(usize) -> bool,
        in_n: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        let need_ab = in_s(ua) && in_n(ub);
        let need_ba = in_s(ub) && in_n(ua);
        (need_ab || need_ba).then_some(Self {
            ua,
            ub,
            need_ab,
            need_ba,
            q: 0.0,
        })
    }
}

/// The batch's needed shell pairs, built ONCE per batch (was: every
/// `u_shells²` pair re-tested per aux shell). With the triple cut on they
/// are in the bound-descending order of [`ShellPairSet`] (`Q(μν)`, ties
/// row-major), so for each aux shell the surviving pairs are a prefix found
/// by binary search. The prefix test stays [`fill_slab`]'s
/// `√(P|P)·Q(μν) ≥ skip`: [`ShellPairSet::count_above`] is a strict `>` on
/// `Q(μν)` alone.
fn batch_pairs(ctx: &BatchCtx<'_>, ax: &BatchAxes) -> Vec<NeedPair> {
    let need = |x: usize, y: usize| {
        let ab = (ax.u_shells[x], ax.u_shells[y]);
        NeedPair::new(ab, |s| ax.in_s[s], |s| ax.in_n[s])
    };
    let nu = ax.u_shells.len();
    let Some((q, _)) = ctx.qpair else {
        return Triangle::Lower
            .pairs(nu)
            .filter_map(|(x, y)| need(x, y))
            .collect();
    };
    let table = Array2::from_shape_fn((nu, nu), |(x, y)| {
        let v = q[(ax.u_shells[x], ax.u_shells[y])];
        assert!(!v.is_nan(), "NaN Schwarz factor");
        v
    });
    // Keep-all cut: a dropped pair must still be counted as skipped.
    let set = ShellPairSet::build(
        table.view(),
        &PairCut::above(0.0, &[]),
        Triangle::Lower,
        PairOrder::BoundDescending,
    );
    let bounds = set.bounds().expect("built from a table");
    set.iter()
        .zip(bounds)
        .filter_map(|((x, y), &q)| need(x, y).map(|p| NeedPair { q, ..p }))
        .collect()
}

/// Write one (P|μν) block of aux shell `sp` into `t_slab[(pl, s, n)]` (both
/// orientations the pair needs).
fn scatter_block(
    ctx: &BatchCtx<'_>,
    ax: &BatchAxes,
    pr: &NeedPair,
    sp: usize,
    block: &[f64],
    p_local: &[usize],
    t_slab: &mut Array3<f64>,
) {
    let weight = ctx.triple_weight(sp, pr);
    let dims_obs = ctx.obs.shell_dims();
    let offs_obs = ctx.obs.shell_offsets();
    let n_p = ctx.dfbs.shell_dims()[sp];
    let off_p = ctx.dfbs.shell_offsets()[sp];
    let (n1, n2) = (dims_obs[pr.ua], dims_obs[pr.ub]);
    for p in 0..n_p {
        let pl = p_local[off_p + p];
        for fa in 0..n1 {
            let ga = offs_obs[pr.ua] + fa;
            for fb in 0..n2 {
                let gb = offs_obs[pr.ub] + fb;
                let val = weight * block[(p * n1 + fa) * n2 + fb];
                if pr.need_ab {
                    t_slab[(pl, ax.s_pos[ga], ax.n_pos[gb])] = val;
                }
                if pr.need_ba {
                    t_slab[(pl, ax.s_pos[gb], ax.n_pos[ga])] = val;
                }
            }
        }
    }
}

/// Evaluate one slab's (P|μν) triples into `t_slab[(pl, s, n)]`. Returns
/// (evaluated, skipped). Per aux shell, the pairs passing the Schwarz cut
/// `√(P|P)·Q(μν) ≥ schwarz_skip` are the prefix of the Q-sorted list (the
/// SAME product and comparison as the unsorted test, so the same triples
/// are evaluated and the same ones counted as skipped). Every slab entry is
/// written only by its own shell pair, so evaluation order cannot change
/// the slab. The fill timer reads the clock once per [`FILL_CHUNK`] pairs;
/// with `ctx.split_timers` each chunk's blocks are buffered so evaluation
/// and scatter are timed apart (an extra copy, hence opt-in).
#[allow(clippy::too_many_arguments)]
fn fill_slab(
    ctx: &BatchCtx<'_>,
    ax: &BatchAxes,
    pairs: &[NeedPair],
    eng: &mut Engine,
    slab: &[usize],
    p_local: &[usize],
    t_slab: &mut Array3<f64>,
    tm: &mut BatchTimers,
) -> (u64, u64) {
    let (obs, dfbs) = (ctx.obs, ctx.dfbs);
    let (mut n_triples, mut n_skipped) = (0u64, 0u64);
    let mut buf: Vec<f64> = Vec::new();
    let mut meta: Vec<(NeedPair, usize)> = Vec::new();
    for &sp in slab {
        let kept = match ctx.qpair {
            Some((_, qp_shell)) => {
                let qp = qp_shell[sp];
                pairs.partition_point(|pr| qp * pr.q >= ctx.schwarz_skip)
            }
            None => pairs.len(),
        };
        n_skipped += (pairs.len() - kept) as u64;
        n_triples += kept as u64;
        for chunk in pairs[..kept].chunks(FILL_CHUNK) {
            let te = Instant::now();
            if !ctx.split_timers {
                for pr in chunk {
                    if let Some(block) = eng.compute_eri3(obs, dfbs, sp, pr.ua, pr.ub) {
                        scatter_block(ctx, ax, pr, sp, block, p_local, t_slab);
                    }
                }
                tm.fill_s += te.elapsed().as_secs_f64();
                continue;
            }
            buf.clear();
            meta.clear();
            for pr in chunk {
                if let Some(block) = eng.compute_eri3(obs, dfbs, sp, pr.ua, pr.ub) {
                    meta.push((*pr, buf.len()));
                    buf.extend_from_slice(block);
                } else {
                    tm.n_null_blocks += 1;
                }
            }
            let ts = Instant::now();
            for (pr, off) in &meta {
                scatter_block(ctx, ax, pr, sp, &buf[*off..], p_local, t_slab);
            }
            let tf = Instant::now();
            tm.n_integrals += buf.len() as u64;
            tm.eval_s += (ts - te).as_secs_f64();
            tm.scatter_s += (tf - ts).as_secs_f64();
            tm.fill_s += (tf - te).as_secs_f64();
        }
    }
    (n_triples, n_skipped)
}

/// The slab-fill kernel signature (a seam so tests can run the frozen
/// pre-B4 scan through the same batch worker).
type FillFn = fn(
    &BatchCtx<'_>,
    &BatchAxes,
    &[NeedPair],
    &mut Engine,
    &[usize],
    &[usize],
    &mut Array3<f64>,
    &mut BatchTimers,
) -> (u64, u64);

/// Half-transform one slab's rows into each batch occupied's strip:
/// row P of strip i is `c_occ_iᵀ · T_P · C_virt_i`. Two BLAS3 steps: per aux
/// function one GEMM over every batch occupied, `H_P = C_occ · T_P`
/// ((|is|, nsf)·(nsf, nnf)), so each `T_P` is read once rather than once per
/// occupied; then per occupied one GEMM of the `H` rows it needs with its
/// virtual block. An `H` row an occupied does not need
/// (its aux shell is outside that occupied's `aux_ext`) is computed and
/// dropped: cheaper than the per-occupied GEMVs it replaces.
fn transform_slab(
    ctx: &BatchCtx<'_>,
    is: &[usize],
    strips: &mut [Strip],
    (c_occ, c_virt): (&Array2<f64>, &[Array2<f64>]),
    p_local: &[usize],
    t_slab: &Array3<f64>,
) -> usize {
    let h = occ_half_transform(c_occ, t_slab);
    let mut per_occ_peak = 0usize;
    for (k, &i) in is.iter().enumerate() {
        let (pls, gps) = slab_rows(ctx, i, p_local);
        if pls.is_empty() {
            continue;
        }
        let g = h.index_axis(Axis(1), k).select(Axis(0), &pls);
        let rows = g.dot(&c_virt[k]);
        per_occ_peak = per_occ_peak.max(8 * (g.len() + rows.len() + pls.len() + gps.len()));
        assign_strip_rows(&mut strips[k], &gps, &rows);
    }
    8 * h.len() + per_occ_peak
}

/// The dimensions a batch slab's live bytes depend on: the batch's AO axes
/// (`nsf`, `nnf`), its occupied count, the widest virtual block of any of
/// them (`max_cols`) and the aux basis size (the slab's `p_local` map).
#[derive(Debug, Clone, Copy)]
struct SlabDims {
    nsf: usize,
    nnf: usize,
    n_occ: usize,
    max_cols: usize,
    naux: usize,
}

impl SlabDims {
    /// Bytes a batch slab of `nps` aux functions holds at its peak, while
    /// one occupied's rows are transformed: the `p_local` map (`naux`), the
    /// triples `t_slab` (`nps·nsf·nnf`), the occupied half-transform `H` of
    /// [`occ_half_transform`] (`nps·|is|·nnf`) and, for that occupied, its
    /// selected `H` rows (`≤ nps·nnf`), their product with its virtual block
    /// (`≤ nps·max_cols`) and the two row-index lists (`≤ 2·nps`). The slab
    /// is sized by this, so all of them stay inside the worker's budget.
    fn live_bytes(&self, nps: usize) -> usize {
        8 * self.naux + nps * self.row_bytes()
    }

    /// Bytes each slab aux function adds to [`Self::live_bytes`].
    fn row_bytes(&self) -> usize {
        8 * (self.nnf * (self.nsf + self.n_occ) + self.nnf + self.max_cols + 2)
    }

    /// Most aux functions a slab may hold under `budget` (at least one).
    fn max_funcs(&self, budget: usize) -> usize {
        (budget.saturating_sub(self.live_bytes(0)) / self.row_bytes()).max(1)
    }
}

/// `H[(pl, k, n)] = Σ_s c_occ[(k, s)] · t_slab[(pl, s, n)]`: one GEMM per aux
/// function, so each `H_P` is a contiguous `(|is|, nnf)` block.
fn occ_half_transform(c_occ: &Array2<f64>, t_slab: &Array3<f64>) -> Array3<f64> {
    let (nps, _, nnf) = t_slab.dim();
    let mut h = Array3::<f64>::zeros((nps, c_occ.nrows(), nnf));
    for (t_p, mut h_p) in t_slab.outer_iter().zip(h.outer_iter_mut()) {
        ferric_core::linalg::gemm(1.0, c_occ, &t_p, 0.0, &mut h_p);
    }
    h
}

/// Occupied `i`'s aux functions present in this slab: their slab positions and
/// global ids, in `aux_ext[i]` order.
fn slab_rows(ctx: &BatchCtx<'_>, i: usize, p_local: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let dims_df = ctx.dfbs.shell_dims();
    let offs_df = ctx.dfbs.shell_offsets();
    let gps: Vec<usize> = ctx.aux_ext[i]
        .iter()
        .filter(|&&sp| p_local[offs_df[sp]] != usize::MAX) // shell in this slab
        .flat_map(|&sp| offs_df[sp]..offs_df[sp] + dims_df[sp])
        .collect();
    let pls = gps.iter().map(|&gp| p_local[gp]).collect();
    (pls, gps)
}

/// Store half-transformed rows in a strip: `rows` row `j` is the strip row of
/// global aux function `gps[j]`.
fn assign_strip_rows(strip: &mut Strip, gps: &[usize], rows: &Array2<f64>) {
    for (row, &gp) in rows.outer_iter().zip(gps) {
        let r = strip.row_pos[gp];
        strip.values_mut().row_mut(r).assign(&row);
    }
}

/// End of the slab starting at `start`: the longest run of shells whose
/// function count stays within `max_funcs` (at least one shell).
fn slab_end(p_shells: &[usize], dims_df: &[usize], start: usize, max_funcs: usize) -> usize {
    let mut end = start;
    let mut nfuncs = 0usize;
    while end < p_shells.len() {
        let add = dims_df[p_shells[end]];
        if nfuncs > 0 && nfuncs + add > max_funcs {
            break;
        }
        nfuncs += add;
        end += 1;
    }
    end
}

/// Half-transform flops of one batch per aux function, per occupied: on the
/// batch-union axes as coded, and on i's own AO support (stats only).
fn transform_flop_rates(ctx: &BatchCtx<'_>, ax: &BatchAxes, is: &[usize]) -> Vec<(f64, f64)> {
    let dims = ctx.obs.shell_dims();
    let nfuncs = |shells: &[usize]| shells.iter().map(|&sh| dims[sh]).sum::<usize>() as f64;
    is.iter()
        .map(|&i| {
            let ncols = ctx.virt_ext[i].len() as f64;
            let own_n = sorted_union(
                ctx.virt_ext[i]
                    .iter()
                    .map(|&a| ctx.virt_supp[a].iter().copied()),
            );
            let (ns, nn) = (nfuncs(&ctx.occ_supp[i]), nfuncs(&own_n));
            let (bs, bn) = (ax.nsf as f64, ax.nnf as f64);
            (
                2.0 * bs * bn + 2.0 * bn * ncols,
                2.0 * ns * nn + 2.0 * nn * ncols,
            )
        })
        .collect()
}

/// One stage-3 batch worker: evaluate only the shell triples the batch's
/// occupieds need, slab by slab under the per-worker scratch share, and
/// half-transform into their strips.
fn eval_batch(ctx: &BatchCtx<'_>, is: &[usize], fill: FillFn) -> BatchOut {
    let t_start = Instant::now();
    let (obs, dfbs) = (ctx.obs, ctx.dfbs);
    let naux = dfbs.nbasis();
    let dims_df = dfbs.shell_dims();
    let offs_df = dfbs.shell_offsets();
    let mut eng = Engine::new_3center(ctx.op, obs, dfbs, DF_ERI_PRECISION)
        .expect("3-center engine (pre-validated)");
    let mut tm = BatchTimers::default();
    let (mut n_triples, mut n_skipped) = (0u64, 0u64);
    let p_shells = sorted_union(is.iter().map(|&i| ctx.aux_ext[i].iter().copied()));
    let batch_virts = sorted_union(is.iter().map(|&i| ctx.virt_ext[i].iter().copied()));
    let ax = BatchAxes::new(ctx, is, &batch_virts);
    let (c_occ, c_virt) = batch_coefficients(ctx, &ax, is);
    let mut strips = alloc_strips(ctx, is);
    let pairs = batch_pairs(ctx, &ax);
    for (k, (full, own)) in transform_flop_rates(ctx, &ax, is).into_iter().enumerate() {
        let n_rows = strips[k].rows.len() as f64;
        tm.transform_flops += full * n_rows;
        tm.transform_flops_own_support += own * n_rows;
    }
    let dims = SlabDims {
        nsf: ax.nsf.max(1),
        nnf: ax.nnf,
        n_occ: is.len(),
        max_cols: c_virt.iter().map(|cv| cv.ncols()).max().unwrap_or(0),
        naux,
    };
    let max_funcs = dims.max_funcs(ctx.worker_budget);
    let mut slab_start = 0usize;
    while slab_start < p_shells.len() {
        let end = slab_end(&p_shells, dims_df, slab_start, max_funcs);
        let slab = &p_shells[slab_start..end];
        let mut p_local = vec![usize::MAX; naux];
        let mut nps = 0usize;
        for &sp in slab {
            for f in 0..dims_df[sp] {
                p_local[offs_df[sp] + f] = nps;
                nps += 1;
            }
        }
        let mut t_slab = Array3::<f64>::zeros((nps, ax.nsf, ax.nnf));
        let (nt, ns) = fill(
            ctx,
            &ax,
            &pairs,
            &mut eng,
            slab,
            &p_local,
            &mut t_slab,
            &mut tm,
        );
        n_triples += nt;
        n_skipped += ns;
        tm.n_slabs += 1;
        let tt = Instant::now();
        let transform_bytes =
            transform_slab(ctx, is, &mut strips, (&c_occ, &c_virt), &p_local, &t_slab);
        tm.transform_s += tt.elapsed().as_secs_f64();
        let live = 8 * (p_local.len() + t_slab.len()) + transform_bytes;
        tm.slab_bytes_max = tm.slab_bytes_max.max(live);
        slab_start = end;
    }
    tm.total_s = t_start.elapsed().as_secs_f64();
    (
        is.iter().copied().zip(strips).collect::<Vec<_>>(),
        n_triples,
        n_skipped,
        tm,
    )
}

/// One occupied's coefficients on its OWN AO support, built once for the whole
/// aux-major pass: the support mask per column is the same as
/// [`batch_coefficients`]'s.
struct OwnCoeffs {
    /// (shell, function within the shell, coefficient) of the occupied column.
    occ: Vec<(usize, usize, f64)>,
    /// Shells the virtual block covers.
    n_shells: Vec<usize>,
    /// The `(functions of n_shells, |virt_ext_i|)` virtual block. When every occupied has all
    /// virtuals on all shells the block is the virtual coefficients themselves, and the
    /// occupieds share one copy ([`own_coeffs_sharing`]).
    c_virt: Arc<Array2<f64>>,
}

/// The one copy of the virtual coefficients that the occupieds with every virtual on every
/// shell read (built by the first of them).
type SharedVirtuals = std::sync::OnceLock<Arc<Array2<f64>>>;

impl OwnCoeffs {
    /// Bytes of one [`OwnCoeffs`] with `occ` occupied entries, `n_shells`
    /// virtual-support shells of `n_funcs` functions, and `cols` virtuals.
    fn bytes(occ: usize, n_shells: usize, n_funcs: usize, cols: usize) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of::<(usize, usize, f64)>() * occ
            + std::mem::size_of::<usize>() * n_shells
            + 8 * n_funcs * cols
    }

    /// [`Self::bytes`] of this block.
    #[cfg(test)]
    fn heap_bytes(&self) -> usize {
        Self::bytes(
            self.occ.len(),
            self.n_shells.len(),
            self.c_virt.nrows(),
            self.c_virt.ncols(),
        )
    }
}

/// [`OwnCoeffs::bytes`] of occupied `i`'s block, from the maps alone (before
/// [`own_coeffs`] allocates it).
fn own_coeffs_bytes(ctx: &BatchCtx<'_>, i: usize) -> usize {
    let dims = ctx.obs.shell_dims();
    let occ: usize = ctx.occ_supp[i].iter().map(|&sh| dims[sh]).sum();
    let cols = &ctx.virt_ext[i];
    let n_shells = sorted_union(cols.iter().map(|&a| ctx.virt_supp[a].iter().copied()));
    let n_funcs: usize = n_shells.iter().map(|&sh| dims[sh]).sum();
    OwnCoeffs::bytes(occ, n_shells.len(), n_funcs, cols.len())
}

#[cfg(test)]
fn own_coeffs(ctx: &BatchCtx<'_>, i: usize) -> OwnCoeffs {
    own_coeffs_sharing(ctx, i, &SharedVirtuals::new())
}

/// Whether the virtual block of an occupied with the virtuals `cols` is `ctx.c_virt` as it is:
/// every virtual, each on every shell. Without virtuals there is no block to share.
fn is_the_whole_virtual_block(ctx: &BatchCtx<'_>, cols: &[usize]) -> bool {
    let nshells = ctx.obs.nshells();
    !cols.is_empty()
        && cols.len() == ctx.c_virt.ncols()
        && cols.iter().enumerate().all(|(k, &a)| k == a)
        && cols.iter().all(|&a| ctx.virt_supp[a].len() == nshells)
}

/// [`own_coeffs`], the blocks that are the whole virtual coefficients shared through `shared`.
fn own_coeffs_sharing(ctx: &BatchCtx<'_>, i: usize, shared: &SharedVirtuals) -> OwnCoeffs {
    let obs = ctx.obs;
    let (dims, offs) = (obs.shell_dims(), obs.shell_offsets());
    let occ = ctx.occ_supp[i]
        .iter()
        .flat_map(|&sh| (0..dims[sh]).map(move |f| (sh, f)))
        .map(|(sh, f)| (sh, f, ctx.c_occ[(offs[sh] + f, i)]))
        .collect();
    let cols = &ctx.virt_ext[i];
    let n_shells = sorted_union(cols.iter().map(|&a| ctx.virt_supp[a].iter().copied()));
    if is_the_whole_virtual_block(ctx, cols) {
        // the functions of all shells in order, the columns in order: the matrix itself
        let c_virt = shared.get_or_init(|| Arc::new(ctx.c_virt.clone()));
        return OwnCoeffs {
            occ,
            n_shells,
            c_virt: Arc::clone(c_virt),
        };
    }
    let n_funcs = shell_funcs(obs, &n_shells);
    let mut pos = vec![usize::MAX; obs.nbasis()];
    for (k, &g) in n_funcs.iter().enumerate() {
        pos[g] = k;
    }
    let mut c_virt = Array2::<f64>::zeros((n_funcs.len(), cols.len()));
    for (k, &a) in cols.iter().enumerate() {
        for &sh in &ctx.virt_supp[a] {
            for f in 0..dims[sh] {
                let g = offs[sh] + f;
                c_virt[(pos[g], k)] = ctx.c_virt[(g, a)];
            }
        }
    }
    OwnCoeffs {
        occ,
        n_shells,
        c_virt: Arc::new(c_virt),
    }
}

/// The compact axes of an aux-major task: the union of the supports of the occupieds
/// that need its shells. A shell's functions are consecutive on both axes.
struct AuxAxes {
    s_shells: Vec<usize>,
    n_shells: Vec<usize>,
    nsf: usize,
    nnf: usize,
    /// [`AuxAxes::widest`].
    own: usize,
}

impl AuxAxes {
    fn new(ctx: &BatchCtx<'_>, own: &[OwnCoeffs], is: &[usize]) -> Self {
        let dims = ctx.obs.shell_dims();
        let s_shells = sorted_union(is.iter().map(|&i| ctx.occ_supp[i].iter().copied()));
        let n_shells = sorted_union(is.iter().map(|&i| own[i].n_shells.iter().copied()));
        let nsf = s_shells.iter().map(|&sh| dims[sh]).sum();
        let nnf = n_shells.iter().map(|&sh| dims[sh]).sum();
        Self {
            s_shells,
            n_shells,
            nsf,
            nnf,
            own: Self::widest(own, is),
        }
    }

    /// The most virtual functions and virtuals of one of the occupieds `is`, together.
    fn widest(own: &[OwnCoeffs], is: &[usize]) -> usize {
        let one = is.iter().map(|&i| own[i].c_virt.dim());
        one.map(|(functions, virtuals)| functions + virtuals)
            .max()
            .unwrap_or(0)
    }

    /// The slab of the largest shell, the half-transformed slabs of all and the
    /// occupied-coefficient bytes of one task. `np`: the functions of the largest shell and
    /// of all.
    fn task_bytes(&self, np: (usize, usize), nocc: usize) -> usize {
        8 * (np.0 * self.nsf * self.nnf + nocc * np.1 * self.nnf + nocc * self.nsf)
    }
}

/// A worker's reusable per-task storage. The slab is kept between tasks so a
/// task's memset replaces a fresh mapping's page faults.
struct AuxWorker {
    eng: Engine,
    slab: Vec<f64>,
    /// Per shell: start on the `s` and `n` axes (usize::MAX = not on the axis).
    s_start: Vec<usize>,
    n_start: Vec<usize>,
    buf: Vec<f64>,
    meta: Vec<(NeedPair, usize)>,
}

/// Record each axis shell's start position; [`clear_starts`] undoes it.
fn set_starts(start: &mut [usize], shells: &[usize], dims: &[usize]) {
    let mut at = 0;
    for &sh in shells {
        start[sh] = at;
        at += dims[sh];
    }
}

fn clear_starts(start: &mut [usize], shells: &[usize]) {
    for &sh in shells {
        start[sh] = usize::MAX;
    }
}

/// Write `weight` times one (P|μν) block into the slab, laid out `[s, (p, n)]`,
/// both orientations the pair needs.
fn scatter_aux_block(
    slab: &mut [f64],
    nnf: usize,
    np: usize,
    (n1, n2): (usize, usize),
    (ab, ba): (Option<(usize, usize)>, Option<(usize, usize)>),
    (block, weight): (&[f64], f64),
) {
    let s_stride = np * nnf;
    for p in 0..np {
        let plane = &block[p * n1 * n2..(p + 1) * n1 * n2];
        if let Some((s0, n0)) = ab {
            for (fa, row) in plane.chunks_exact(n2).enumerate() {
                let d = (s0 + fa) * s_stride + p * nnf + n0;
                for (x, v) in slab[d..d + n2].iter_mut().zip(row) {
                    *x = weight * v;
                }
            }
        }
        if let Some((s0, n0)) = ba {
            for fb in 0..n2 {
                let d = (s0 + fb) * s_stride + p * nnf + n0;
                for fa in 0..n1 {
                    slab[d + fa] = weight * plane[fa * n2 + fb];
                }
            }
        }
    }
}

/// The needed shell pairs of aux shell `sp` that survive the Schwarz cut, plus
/// the count cut. Same product and comparison as the batch pass. Row-major and
/// unsorted: the list serves this one aux shell, so one test per pair decides
/// it and a bound-descending order would only add a sort.
fn aux_pairs(ctx: &BatchCtx<'_>, ax: &AuxAxes, w: &AuxWorker, sp: usize) -> (Vec<NeedPair>, u64) {
    let u_shells = sorted_union([ax.s_shells.iter().copied(), ax.n_shells.iter().copied()]);
    let qp = ctx.qpair.map(|(q, qp_shell)| (q, qp_shell[sp]));
    let on = |start: &[usize], s: usize| start[s] != usize::MAX;
    let mut cut = 0u64;
    let kept = Triangle::Lower
        .pairs(u_shells.len())
        .filter_map(|(x, y)| {
            let ab = (u_shells[x], u_shells[y]);
            NeedPair::new(ab, |s| on(&w.s_start, s), |s| on(&w.n_start, s))
        })
        .filter(|p| {
            let dropped = qp.is_some_and(|(q, qp)| qp * q[(p.ua, p.ub)] < ctx.schwarz_skip);
            cut += u64::from(dropped);
            !dropped
        })
        .collect();
    (kept, cut)
}

/// Evaluate the kept pairs of `sp` into the worker's slab.
fn fill_aux_slab(
    ctx: &BatchCtx<'_>,
    ax: &AuxAxes,
    w: &mut AuxWorker,
    pairs: &[NeedPair],
    sp: usize,
    tm: &mut BatchTimers,
) {
    let (obs, dfbs) = (ctx.obs, ctx.dfbs);
    let dims = obs.shell_dims();
    let np = dfbs.shell_dims()[sp];
    let AuxWorker {
        eng,
        slab,
        s_start,
        n_start,
        buf,
        meta,
    } = w;
    let place = |pr: &NeedPair| {
        (
            pr.need_ab.then(|| (s_start[pr.ua], n_start[pr.ub])),
            pr.need_ba.then(|| (s_start[pr.ub], n_start[pr.ua])),
        )
    };
    for chunk in pairs.chunks(FILL_CHUNK) {
        let te = Instant::now();
        if !ctx.split_timers {
            for pr in chunk {
                if let Some(block) = eng.compute_eri3(obs, dfbs, sp, pr.ua, pr.ub) {
                    let shape = (dims[pr.ua], dims[pr.ub]);
                    let block = (block, ctx.triple_weight(sp, pr));
                    scatter_aux_block(slab, ax.nnf, np, shape, place(pr), block);
                }
            }
            tm.fill_s += te.elapsed().as_secs_f64();
            continue;
        }
        buf.clear();
        meta.clear();
        for pr in chunk {
            if let Some(block) = eng.compute_eri3(obs, dfbs, sp, pr.ua, pr.ub) {
                meta.push((*pr, buf.len()));
                buf.extend_from_slice(block);
            } else {
                tm.n_null_blocks += 1;
            }
        }
        let ts = Instant::now();
        for (pr, off) in meta.iter() {
            let shape = (dims[pr.ua], dims[pr.ub]);
            let block = (&buf[*off..], ctx.triple_weight(sp, pr));
            scatter_aux_block(slab, ax.nnf, np, shape, place(pr), block);
        }
        let tf = Instant::now();
        tm.n_integrals += buf.len() as u64;
        tm.eval_s += (ts - te).as_secs_f64();
        tm.scatter_s += (tf - ts).as_secs_f64();
        tm.fill_s += (tf - te).as_secs_f64();
    }
}

/// The coefficients of the occupieds of a task on its `s` axis.
fn task_occupieds(ax: &AuxAxes, w: &AuxWorker, own: &[OwnCoeffs], is: &[usize]) -> Array2<f64> {
    let mut c_occ = Array2::<f64>::zeros((is.len(), ax.nsf));
    for (k, &i) in is.iter().enumerate() {
        for &(sh, f, c) in &own[i].occ {
            c_occ[(k, w.s_start[sh] + f)] = c;
        }
    }
    c_occ
}

/// The half-transformed slabs `halves` of the shells of a task into the strip rows of its
/// occupieds: per occupied the blocks of all shells on its own virtual support times its
/// virtual coefficients. One product per shell would repack the coefficients for a few
/// rows. Rows of different shells are disjoint, so the lock order cannot change any strip.
fn transform_halves(
    ctx: &BatchCtx<'_>,
    (ax, w): (&AuxAxes, &AuxWorker),
    (own, strips): (&[OwnCoeffs], &[Mutex<Strip>]),
    (shells, is): (&[usize], &[usize]),
    halves: &[Array2<f64>],
    tm: &mut BatchTimers,
) {
    let dims = ctx.obs.shell_dims();
    let gps = shell_funcs(ctx.dfbs, shells);
    for (k, &i) in is.iter().enumerate() {
        let o = &own[i];
        let on = |&sh: &usize| (0..dims[sh]).map(move |f| w.n_start[sh] + f);
        let on: Vec<usize> = o.n_shells.iter().flat_map(on).collect();
        let mut g = Array2::<f64>::zeros((gps.len(), on.len()));
        let rows = halves.iter().flat_map(|h| {
            let h = h.row(k).to_slice().expect("a whole row");
            // no virtual in reach of any occupied: no row
            h.chunks_exact(ax.nnf.max(1))
        });
        for (mut g, h) in g.rows_mut().into_iter().zip(rows) {
            g.iter_mut().zip(&on).for_each(|(g, &n)| *g = h[n]);
        }
        let rows = g.dot(&*o.c_virt);
        let mut strip = strips[i].lock().expect("strip lock");
        assign_strip_rows(&mut strip, &gps, &rows);
        tm.transform_flops += 2.0 * (g.len() * o.c_virt.ncols()) as f64;
    }
}

/// `C_occ · T` with the slab `T` of the shell `sp`, and the pairs that were made and cut.
fn half_of_shell(
    ctx: &BatchCtx<'_>,
    w: &mut AuxWorker,
    (ax, c_occ): (&AuxAxes, &Array2<f64>),
    sp: usize,
    tm: &mut BatchTimers,
) -> (Array2<f64>, [u64; 2]) {
    let (pairs, cut) = aux_pairs(ctx, ax, w, sp);
    let shape = (ax.nsf, ctx.dfbs.shell_dims()[sp] * ax.nnf);
    w.slab.clear();
    w.slab.resize(shape.0 * shape.1, 0.0);
    fill_aux_slab(ctx, ax, w, &pairs, sp, tm);
    let tt = Instant::now();
    let t = ArrayView2::from_shape(shape, &w.slab).expect("aux slab shape");
    let half = c_occ.dot(&t);
    tm.transform_flops += 2.0 * (c_occ.nrows() * t.len()) as f64;
    tm.transform_s += tt.elapsed().as_secs_f64();
    (half, [pairs.len() as u64, cut])
}

/// One aux-major task. Timers and counters land in the returned [`BatchOut`];
/// its strip list stays empty because the rows went straight to the strips.
fn aux_task(
    ctx: &BatchCtx<'_>,
    w: &mut AuxWorker,
    own: &[OwnCoeffs],
    strips: &[Mutex<Strip>],
    (shells, is, ax): &AuxTask<'_>,
) -> BatchOut {
    let t_start = Instant::now();
    let dims = ctx.obs.shell_dims();
    let mut tm = BatchTimers {
        n_slabs: shells.len(),
        ..Default::default()
    };
    set_starts(&mut w.s_start, &ax.s_shells, dims);
    set_starts(&mut w.n_start, &ax.n_shells, dims);
    let c_occ = task_occupieds(ax, w, own, is);
    let one = |&sp: &usize| half_of_shell(ctx, w, (ax, &c_occ), sp, &mut tm);
    let (halves, counts): (Vec<_>, Vec<_>) = shells.iter().map(one).unzip();
    let tt = Instant::now();
    transform_halves(ctx, (ax, w), (own, strips), (shells, is), &halves, &mut tm);
    tm.transform_s += tt.elapsed().as_secs_f64();
    clear_starts(&mut w.s_start, &ax.s_shells);
    clear_starts(&mut w.n_start, &ax.n_shells);
    tm.total_s = t_start.elapsed().as_secs_f64();
    let [made, cut] = [0, 1].map(|x| counts.iter().map(|c: &[u64; 2]| c[x]).sum());
    (Vec::new(), made, cut, tm)
}

/// [`Eri3Pass::AuxMajor`]: one evaluation per needed triple. The budget bounds
/// the co-resident task scratch by limiting how many tasks run at once, so it
/// sets concurrency only and no arithmetic depends on it or on the thread
/// count. A single aux shell cannot be split: one over-budget task still runs
/// alone, the same floor as the batch pass's one-shell slab.
fn aux_major_pass(
    ctx: &BatchCtx<'_>,
    budget_bytes: usize,
    stats: &mut DirectStats,
) -> Vec<BatchOut> {
    let no = ctx.c_occ.ncols();
    let own = aux_own_coeffs(ctx, stats);
    let owners = aux_shell_occupieds(ctx);
    let tasks = aux_tasks(ctx, &own, &owners);
    let all: Vec<usize> = (0..no).collect();
    let strips: Vec<Mutex<Strip>> = alloc_strips(ctx, &all)
        .into_iter()
        .map(Mutex::new)
        .collect();
    let mut out = run_aux_tasks(ctx, &own, &strips, &tasks, budget_bytes, stats);
    let built: Vec<(usize, Strip)> = strips
        .into_iter()
        .enumerate()
        .map(|(i, m)| (i, m.into_inner().expect("strip lock")))
        .collect();
    attach_strips(&mut out, built);
    out
}

/// Every occupied's [`OwnCoeffs`] (the aux-major tasks read them).
fn aux_own_coeffs(ctx: &BatchCtx<'_>, stats: &mut DirectStats) -> Vec<OwnCoeffs> {
    use rayon::prelude::*;
    let shared = SharedVirtuals::new();
    let own: Vec<OwnCoeffs> = (0..ctx.c_occ.ncols())
        .into_par_iter()
        .map(|i| own_coeffs_sharing(ctx, i, &shared))
        .collect();
    stats.aux_major_coeff_bytes = virtual_block_bytes(&own);
    own
}

/// Bytes of the virtual blocks of `own`, a block that several occupieds share counted once.
fn virtual_block_bytes(own: &[OwnCoeffs]) -> usize {
    let mut held: Vec<&Arc<Array2<f64>>> = Vec::new();
    for o in own {
        if !held.iter().any(|h| Arc::ptr_eq(h, &o.c_virt)) {
            held.push(&o.c_virt);
        }
    }
    held.iter().map(|c| 8 * c.len()).sum()
}

/// Per aux shell: the occupieds whose extended aux set holds it, ascending.
fn aux_shell_occupieds(ctx: &BatchCtx<'_>) -> Vec<Vec<usize>> {
    let mut owners: Vec<Vec<usize>> = vec![Vec::new(); ctx.dfbs.nshells()];
    for (i, shells) in ctx.aux_ext.iter().enumerate() {
        for &sp in shells {
            owners[sp].push(i);
        }
    }
    owners
}

/// One aux-major task: the aux shells, the occupieds that need them, its axes.
type AuxTask<'a> = (Vec<usize>, &'a [usize], AuxAxes);

/// [`AuxAxes::task_bytes`] of a task over shells of `dims` functions, and the rows of one
/// occupied before and after its virtual coefficients.
fn aux_task_bytes(dims: &[usize], (shells, is, ax): &AuxTask<'_>) -> usize {
    let np = shells.iter().map(|&p| dims[p]);
    let np = np.fold((0, 0), |(most, all), n| (most.max(n), all + n));
    ax.task_bytes(np, is.len()) + 8 * np.1 * ax.own
}

/// The tasks over the aux shells that some occupied needs, in shell order.
fn aux_tasks<'a>(
    ctx: &BatchCtx<'_>,
    own: &[OwnCoeffs],
    owners: &'a [Vec<usize>],
) -> Vec<AuxTask<'a>> {
    let one = |(sp, is): (usize, &'a Vec<usize>)| {
        let task = (vec![sp], is.as_slice(), AuxAxes::new(ctx, own, is));
        (!is.is_empty()).then_some(task)
    };
    let single = owners.iter().enumerate().filter_map(one).collect();
    joined(ctx.dfbs.shell_dims(), single)
}

/// Neighbours with the same occupieds, as the shells of one atom have, share a task while
/// it takes no more than the largest one of a single shell.
fn joined<'a>(dims: &[usize], single: Vec<AuxTask<'a>>) -> Vec<AuxTask<'a>> {
    let cap = single.iter().map(|t| aux_task_bytes(dims, t)).max();
    let mut out: Vec<AuxTask<'a>> = Vec::new();
    for task in single {
        if let Some(last) = out.last_mut().filter(|last| last.1 == task.1) {
            last.0.extend(&task.0);
            if Some(aux_task_bytes(dims, last)) <= cap {
                continue;
            }
            last.0.pop();
        }
        out.push(task);
    }
    out
}

/// The first output carries the built strips (the tasks wrote them in place).
fn attach_strips(out: &mut Vec<BatchOut>, built: Vec<(usize, Strip)>) {
    match out.first_mut() {
        Some(first) => first.0 = built,
        None => out.push((built, 0, 0, BatchTimers::default())),
    }
}

/// Run `tasks` into `strips` under the scratch budget (see [`aux_major_pass`]).
fn run_aux_tasks(
    ctx: &BatchCtx<'_>,
    own: &[OwnCoeffs],
    strips: &[Mutex<Strip>],
    tasks: &[AuxTask<'_>],
    budget_bytes: usize,
    stats: &mut DirectStats,
) -> Vec<BatchOut> {
    use rayon::prelude::*;
    let dfbs = ctx.dfbs;
    let dims_df = dfbs.shell_dims();
    let task_max = tasks
        .iter()
        .map(|t| aux_task_bytes(dims_df, t))
        .max()
        .unwrap_or(0);
    let concurrent = (budget_bytes / task_max.max(1)).clamp(1, rayon::current_num_threads().max(1));
    stats.aux_major_task_bytes_max = task_max;
    stats.aux_major_concurrency = concurrent;
    let workers = rayon::current_num_threads().max(1).min(tasks.len());
    if concurrent == 1 && workers > 1 {
        ferric_core::memory::warn_width_collapsed(
            "LMP2 aux-major 3-index tasks",
            1,
            workers,
            budget_bytes,
            "stage-3 aux-shell tasks ran one at a time beside the strips (same strips, serial)",
        );
    }
    let nsh = ctx.obs.nshells();
    let mut out: Vec<BatchOut> = Vec::with_capacity(tasks.len() + 1);
    let (in_flight, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
    // Fewer than a full pool only when the budget says so: a chunk at a time
    // keeps at most `concurrent` slabs alive.
    let chunk = if concurrent >= rayon::current_num_threads() {
        tasks.len().max(1)
    } else {
        concurrent
    };
    for group in tasks.chunks(chunk) {
        let done: Vec<BatchOut> = group
            .par_iter()
            .map_init(
                || AuxWorker {
                    eng: Engine::new_3center(ctx.op, ctx.obs, dfbs, DF_ERI_PRECISION)
                        .expect("3-center engine (pre-validated)"),
                    slab: Vec::new(),
                    s_start: vec![usize::MAX; nsh],
                    n_start: vec![usize::MAX; nsh],
                    buf: Vec::new(),
                    meta: Vec::new(),
                },
                |w, task| {
                    let now = in_flight.fetch_add(1, Ordering::Relaxed) + 1;
                    peak.fetch_max(now, Ordering::Relaxed);
                    let done = aux_task(ctx, w, own, strips, task);
                    in_flight.fetch_sub(1, Ordering::Relaxed);
                    done
                },
            )
            .collect();
        out.extend(done);
    }
    stats.aux_major_in_flight_peak = peak.into_inner();
    out
}

/// Stage 1+2 products (integral-free): the pair gate, the per-occupied
/// distance/support maps, their partner-extended unions and the integral
/// batches. Extracted from the assembly driver (complexity ceiling); the
/// construction is unchanged.
struct LocalityMaps {
    keep: Vec<bool>,
    n_gated: usize,
    /// The shells of [`LocalityMaps::fit_dom`].
    aux_dom: Vec<Vec<usize>>,
    fit_dom: Vec<FitDomain>,
    virt_dom: Vec<Vec<usize>>,
    /// The passes take the support of their own orbitals.
    #[cfg(test)]
    occ_supp: Vec<Vec<usize>>,
    virt_supp: Vec<Vec<usize>>,
    /// [`DirectConfig::virt_reach`].
    reach: Option<Array2<f64>>,
    /// The virtuals' coefficients without their tails, `None` where they are
    /// read as they are.
    c_virt: Option<Array2<f64>>,
    aux_ext: Vec<Vec<usize>>,
    virt_ext: Vec<Vec<usize>>,
    batches: Vec<(usize, Vec<usize>)>,
    /// The rank stripe ([`DirectConfig::mpi`] with more than one rank): the
    /// extended sets and batches above then cover this rank's pairs only.
    stripe: Option<RankStripe>,
}

impl LocalityMaps {
    /// Bytes of occupied `i`'s strip on this rank (0 where it builds none).
    fn strip_bytes(&self, i: usize, dims_df: &[usize], (naux, nv): (usize, usize)) -> usize {
        if self.stripe.as_ref().is_some_and(|s| !s.needed[i]) {
            return 0;
        }
        let rows: usize = self.aux_ext[i].iter().map(|&sh| dims_df[sh]).sum();
        strip_heap_bytes(rows, self.virt_ext[i].len(), naux, nv)
    }
}

/// Per orbital centroid of `occ_xyz`, the members of `points` within `radius`
/// of it, ascending.
fn domains_within(occ_xyz: &[[f64; 3]], points: &[[f64; 3]], radius: f64) -> Vec<Vec<usize>> {
    occ_xyz
        .iter()
        .map(|&c| IndexRuns::within(points, c, radius).iter().collect())
        .collect()
}

/// Each occupied's fit domain `D_i`: the aux shells whose atom (`mol`
/// positions) lies within `radius` Bohr of its centroid.
fn aux_shell_domains(
    mol: &Molecule,
    dfbs: &PreparedBasis,
    occ_xyz: &[[f64; 3]],
    radius: f64,
) -> Vec<Vec<usize>> {
    let shells = crate::lmp2_amplitude::shell_points(mol, dfbs);
    domains_within(occ_xyz, &shells, radius)
}

/// The Cartesian axis along which `pts` spread most (largest variance; the
/// lowest axis on a tie).
fn spread_axis(pts: &[[f64; 3]]) -> usize {
    let n = pts.len().max(1) as f64;
    let mut best = (0usize, -1.0f64);
    for x in 0..3 {
        let mean = pts.iter().map(|a| a[x]).sum::<f64>() / n;
        let var = pts.iter().map(|a| (a[x] - mean).powi(2)).sum::<f64>();
        if var > best.1 {
            best = (x, var);
        }
    }
    best.0
}

/// The surviving pairs `(i ≤ j)` in stage-5 order (i-major).
fn kept_pairs(keep: &[bool], no: usize) -> Vec<(usize, usize)> {
    (0..no)
        .flat_map(|i| (i..no).map(move |j| (i, j)))
        .filter(|&(i, j)| keep[i * no + j])
        .collect()
}

/// Each pair's fit domain `D_ij = D_i ∪ D_j` (aux shells).
fn pair_domains(unique: &[(usize, usize)], aux_dom: &[Vec<usize>]) -> Vec<Vec<usize>> {
    unique
        .iter()
        .map(|&(i, j)| sorted_union([aux_dom[i].iter().copied(), aux_dom[j].iter().copied()]))
        .collect()
}

/// One rank's share of the pair fits under [`DirectConfig::mpi`].
#[derive(Debug, Clone)]
struct RankStripe {
    ctx: ferric_core::parallel::ParallelContext,
    /// Per surviving pair ([`kept_pairs`] order): this rank fits it.
    mine: Vec<bool>,
    /// Per occupied: it is in a pair this rank fits, so this rank builds its
    /// strip.
    needed: Vec<bool>,
    /// Every rank's partners, `[rank][occupied]` (the ones `rank_stripe`
    /// returns are this rank's row): what each rank's strips cover, which the
    /// strip owners need to know what to send where.
    partners_all: Vec<Vec<Vec<usize>>>,
}

/// The rank that fits each domain group. Groups are ordered by where their
/// first pair sits along the molecule (`pos` = each occupied's place along
/// [`spread_axis`]; a pair sorts by its lower then its upper occupied) and
/// that order is cut into `size` runs of about equal `weight`. A rank's pairs
/// are then a contiguous run, so the partners an occupied has on one rank sit
/// close together and its strip there covers only their domains.
fn group_owners(
    group_list: &[(Vec<usize>, Vec<usize>)],
    unique: &[(usize, usize)],
    pos: &[usize],
    weight: &[f64],
    size: usize,
) -> Vec<usize> {
    let keys: Vec<(usize, usize)> = group_list
        .iter()
        .map(|(_, pxs)| {
            pxs.iter()
                .map(|&px| {
                    let (i, j) = unique[px];
                    (pos[i].min(pos[j]), pos[i].max(pos[j]))
                })
                .min()
                .expect("a domain group has at least one pair")
        })
        .collect();
    let mut order: Vec<usize> = (0..group_list.len()).collect();
    order.sort_unstable_by_key(|&g| (keys[g], g));
    // The one cost-weighted contiguous split of the distributed stages (the
    // RI-MP2 aux-shell and occupied ownership use it too).
    let sorted: Vec<f64> = order.iter().map(|&g| weight[g]).collect();
    let cuts = ferric_tensors::dist::contiguous_cost_split(&sorted, size);
    let mut owner = vec![0usize; group_list.len()];
    for (r, run) in cuts.windows(2).enumerate() {
        for &g in &order[run[0]..run[1]] {
            owner[g] = r;
        }
    }
    owner
}

/// Rank `ctx.rank`'s stripe of the pair fits, and each occupied's partners
/// on this rank (itself and every occupied it shares one of this rank's
/// pairs with; empty for an occupied this rank never fits). Integral-free and
/// the same arithmetic on every rank, so the ranks agree on the owners
/// without talking. A group's weight is a flop proxy for its fit: `d²·(d +
/// Σ_pairs |V_i ∪ V_j|)` for a domain of `d` functions.
///
/// Calibrated against measured per-group walls (`FERRIC_LMP2_GROUP_TRACE`,
/// one thread, eps 1e-4): R² 0.953 on C20 / 6-31G (251 groups), 0.907 on
/// C12 (42 groups). Adding a per-distinct-occupied `d²` term and a per-group
/// constant (~8 ms) fits better (R² 0.988 / 0.942 with the C20 constants) but
/// did NOT balance the ranks better: pair-fit work max/mean went 1.04 →
/// 1.01 at 3x2 and 1.05 → 1.08 at 6x1, with no LMP2 wall gain beyond the
/// run-to-run spread, so the plain proxy stays.
fn rank_stripe(
    ctx: ferric_core::parallel::ParallelContext,
    keep: &[bool],
    aux_dom: &[Vec<usize>],
    virt_dom: &[Vec<usize>],
    occ_xyz: &[[f64; 3]],
    dims_df: &[usize],
) -> (RankStripe, Vec<Vec<usize>>) {
    let no = occ_xyz.len();
    let unique = kept_pairs(keep, no);
    let group_list = group_by_domain(pair_domains(&unique, aux_dom));
    let axis = spread_axis(occ_xyz);
    let mut along: Vec<usize> = (0..no).collect();
    along.sort_unstable_by(|&a, &b| {
        occ_xyz[a][axis]
            .partial_cmp(&occ_xyz[b][axis])
            .expect("NaN occupied centroid")
            .then(a.cmp(&b))
    });
    let mut pos = vec![0usize; no];
    for (p, &i) in along.iter().enumerate() {
        pos[i] = p;
    }
    let weight: Vec<f64> = group_list
        .iter()
        .map(|(dsh, pxs)| {
            let d: usize = dsh.iter().map(|&sh| dims_df[sh]).sum();
            let cv: usize = pxs
                .iter()
                .map(|&px| {
                    let (i, j) = unique[px];
                    sorted_union([virt_dom[i].iter().copied(), virt_dom[j].iter().copied()]).len()
                })
                .sum();
            (d * d) as f64 * (d + cv) as f64
        })
        .collect();
    let owner = group_owners(&group_list, &unique, &pos, &weight, ctx.size);
    let mut mine = vec![false; unique.len()];
    let mut partners_all: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); no]; ctx.size];
    for ((_, pxs), &r) in group_list.iter().zip(&owner) {
        for &px in pxs {
            mine[px] |= r == ctx.rank;
            let (i, j) = unique[px];
            partners_all[r][i].extend([i, j]);
            partners_all[r][j].extend([i, j]);
        }
    }
    for p in partners_all.iter_mut().flatten() {
        p.sort_unstable();
        p.dedup();
    }
    let partners = partners_all[ctx.rank].clone();
    let needed = partners.iter().map(|p| !p.is_empty()).collect();
    (
        RankStripe {
            ctx,
            mine,
            needed,
            partners_all,
        },
        partners,
    )
}

/// Occupieds grouped by the atom nearest their Boys centroid; with
/// `batch_merge > 1`, ordered along the axis of maximal atomic spread and
/// merged in consecutive runs (amortizes the shell triples neighboring
/// batches re-evaluate — see `DirectConfig::batch_merge`).
fn integral_batches(
    atom_xyz: &[[f64; 3]],
    occ_xyz: &[[f64; 3]],
    batch_merge: usize,
) -> Vec<(usize, Vec<usize>)> {
    let mut batch_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, oc) in occ_xyz.iter().enumerate() {
        let (amin, _) = atom_xyz
            .iter()
            .enumerate()
            .map(|(ai, &axyz)| (ai, dist2(axyz, *oc)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).expect("NaN centroid distance"))
            .expect("molecule has no atoms");
        batch_map.entry(amin).or_default().push(i);
    }
    let mut batches: Vec<(usize, Vec<usize>)> = batch_map.into_iter().collect();
    batches.sort_unstable_by_key(|(a, _)| *a);
    if batch_merge <= 1 {
        return batches;
    }
    let axis = spread_axis(atom_xyz);
    batches.sort_unstable_by(|(a1, _), (a2, _)| {
        atom_xyz[*a1][axis]
            .partial_cmp(&atom_xyz[*a2][axis])
            .expect("NaN atom coordinate")
            .then(a1.cmp(a2))
    });
    batches
        .chunks(batch_merge)
        .map(|ch| {
            (
                ch[0].0,
                ch.iter().flat_map(|(_, is)| is.iter().copied()).collect(),
            )
        })
        .collect()
}

/// The rank stripe (`None` without [`DirectConfig::mpi`] or on one rank) and
/// each occupied's partners: every surviving partner, or under a stripe the
/// ones it shares one of this rank's pairs with ([`rank_stripe`]), so its
/// strip covers those pairs only.
fn stripe_and_partners(
    dcfg: &DirectConfig,
    keep: &[bool],
    aux_dom: &[Vec<usize>],
    virt_dom: &[Vec<usize>],
    occ_xyz: &[[f64; 3]],
    dfbs: &PreparedBasis,
) -> (Option<RankStripe>, Vec<Vec<usize>>) {
    let no = occ_xyz.len();
    match dcfg.mpi.filter(|c| c.size > 1) {
        None => (
            None,
            (0..no)
                .map(|i| (0..no).filter(|&j| keep[i * no + j]).collect())
                .collect(),
        ),
        Some(c) => {
            let (s, p) = rank_stripe(c, keep, aux_dom, virt_dom, occ_xyz, dfbs.shell_dims());
            (Some(s), p)
        }
    }
}

/// `batches` without the occupieds a rank stripe leaves to other ranks.
fn own_batches(
    mut batches: Vec<(usize, Vec<usize>)>,
    stripe: Option<&RankStripe>,
) -> Vec<(usize, Vec<usize>)> {
    if let Some(s) = stripe {
        batches.retain_mut(|(_, is)| {
            is.retain(|&i| s.needed[i]);
            !is.is_empty()
        });
    }
    batches
}

fn build_locality_maps(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    spaces: &LocalizedSpaces,
    eps: f64,
    pair_gate_cal: Option<f64>,
    dcfg: &DirectConfig,
) -> LocalityMaps {
    let (no, nv) = (spaces.no, spaces.nv);
    let (keep, n_gated) = match pair_gate_cal {
        Some(cal) => pair_gate_keep(&spaces.occ_centers, &spaces.occ_spreads, no, eps, cal),
        None => (vec![true; no * no], 0),
    };
    let atom_xyz: Vec<[f64; 3]> = mol.atoms.iter().map(|a| [a.x, a.y, a.zpos]).collect();
    let occ_xyz = rows_as_points(spaces.occ_centers.view());
    let shells = crate::lmp2_amplitude::shell_points(mol, dfbs);
    let fit_dom = fit_domains(&occ_xyz, &shells, FitWindow::around(dcfg.aux_radius_bohr));
    let aux_dom: Vec<Vec<usize>> = fit_dom.iter().map(|d| d.shells.clone()).collect();
    let virt_dom: Vec<Vec<usize>> = match dcfg.virt_extent() {
        None => (0..no).map(|_| (0..nv).collect()).collect(),
        Some(rv) => domains_within(&occ_xyz, &rows_as_points(spaces.virt_centers.view()), rv),
    };
    let (c_virt, virt_supp) = without_tails(obs, &spaces.c_vloc, dcfg);
    let c_virt = match c_virt {
        std::borrow::Cow::Owned(c) => Some(c),
        std::borrow::Cow::Borrowed(_) => None,
    };
    let (stripe, partners) = stripe_and_partners(dcfg, &keep, &aux_dom, &virt_dom, &occ_xyz, dfbs);
    // extended per-occupied unions over surviving partners (pair sets are
    // D_ij = D_i ∪ D_j and C_ij = V_i ∪ V_j, both ⊆ the extended sets)
    let aux_ext = (0..no)
        .map(|i| sorted_union(partners[i].iter().map(|&j| aux_dom[j].iter().copied())))
        .collect();
    let virt_ext = (0..no)
        .map(|i| sorted_union(partners[i].iter().map(|&j| virt_dom[j].iter().copied())))
        .collect();
    let batches = own_batches(
        integral_batches(&atom_xyz, &occ_xyz, dcfg.batch_merge),
        stripe.as_ref(),
    );
    LocalityMaps {
        keep,
        n_gated,
        aux_dom,
        fit_dom,
        reach: dcfg.virt_reach(spaces),
        virt_dom,
        #[cfg(test)]
        occ_supp: without_tails(obs, &spaces.c_locc, dcfg).1,
        virt_supp,
        c_virt,
        aux_ext,
        virt_ext,
        batches,
        stripe,
    }
}

/// Integral-direct ragged assembly: never forms a global 3-index tensor or
/// a global metric factorization. Returns
/// `(ragged, gated_unique_pairs, stats)`. See the module doc for the
/// pipeline and the anchor contract.
#[allow(clippy::too_many_arguments)]
pub fn assemble_ragged_direct_local(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    spaces: &LocalizedSpaces,
    eps: impl Into<Cutoff>,
    scale: f64,
    pair_gate_cal: Option<f64>,
    dcfg: &DirectConfig,
) -> Result<(Ragged, usize, DirectStats), FerricError> {
    assemble_gated(
        mol,
        obs,
        dfbs,
        op,
        spaces,
        eps.into(),
        scale,
        pair_gate_cal,
        dcfg,
        ungated_budget(None),
        None,
    )
}

/// The budget of an assembly that no solve gates: `explicit`, or the resolved
/// default.
fn ungated_budget(explicit: Option<usize>) -> AssemblyBudget {
    AssemblyBudget {
        bytes: ferric_core::memory::resolve_budget_bytes(explicit),
        gated: false,
        block_ceiling: None,
    }
}

/// [`assemble_ragged_direct_local`] with the optional Fock-propagated gate
/// on every pair's candidate square (`AmplitudeLmp2Config::fock_screen`,
/// [`crate::ragged::fock_dressed_gate`]). `None` is
/// [`assemble_ragged_direct_local`] exactly. Refused by no memory
/// budget, like [`assemble_ragged_direct_local`]; `budget_bytes` (`None`: the
/// resolved default) decides how the strips of the occupied gate are built and
/// where they are. The occupied gate reads every integral
/// ([`DirectConfig::exact_gate`]): the estimates are measured for local MP2 only.
#[allow(clippy::too_many_arguments)]
pub fn assemble_ragged_direct_local_screened(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    spaces: &LocalizedSpaces,
    eps: impl Into<Cutoff>,
    scale: f64,
    pair_gate_cal: Option<f64>,
    dcfg: &DirectConfig,
    fock_screen: Option<f64>,
    budget_bytes: Option<usize>,
) -> Result<(Ragged, usize, DirectStats), FerricError> {
    assemble_gated(
        mol,
        obs,
        dfbs,
        op,
        spaces,
        eps.into(),
        scale,
        pair_gate_cal,
        &DirectConfig {
            exact_gate: true,
            ..dcfg.clone()
        },
        ungated_budget(budget_bytes),
        fock_screen,
    )
}

/// [`assemble_ragged_direct_local_screened`] that refuses, as local MP2's
/// assembly does, once the pair blocks with the vectors of the least solve are
/// over the ceiling: what the process pool has left (without a pool the
/// budget), at most `total_bytes`.
/// The strips are placed by `budget_bytes` and refuse nothing. For a caller
/// whose solve holds at least that much.
pub(crate) fn assemble_ragged_direct_local_refusing(
    (mol, obs, dfbs, op): (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    (cut, scale, pair_gate_cal): (Cutoff, f64, Option<f64>),
    dcfg: &DirectConfig,
    (fock_screen, budget_bytes, total_bytes): (Option<f64>, Option<usize>, Option<usize>),
) -> Result<(Ragged, usize, DirectStats), FerricError> {
    let placing = ungated_budget(budget_bytes);
    // admission only: what the process pool has left, without a pool the
    // budget, and never more than the caller's total
    let ceiling = ferric_core::memory::pool::global()
        .map_or(placing.bytes, |pool| {
            ferric_core::memory::plan::MemoryPlan::from_pool(&pool, "lmp2_direct").budget_bytes()
        })
        .min(total_bytes.unwrap_or(usize::MAX));
    assemble_gated(
        mol,
        obs,
        dfbs,
        op,
        spaces,
        cut,
        scale,
        pair_gate_cal,
        &DirectConfig {
            exact_gate: true,
            ..dcfg.clone()
        },
        AssemblyBudget {
            block_ceiling: Some(ceiling),
            ..placing
        },
        fock_screen,
    )
}

/// [`assemble_ragged_direct_local_screened`] gated against the memory
/// budget of the LMP2 solve it feeds, or not ([`AssemblyBudget::gated`]).
/// `fock_screen = None`: the plain Eq-8 mask.
#[allow(clippy::too_many_arguments)]
fn assemble_gated(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    spaces: &LocalizedSpaces,
    cut: Cutoff,
    scale: f64,
    pair_gate_cal: Option<f64>,
    dcfg: &DirectConfig,
    budget: AssemblyBudget,
    fock_screen: Option<f64>,
) -> Result<(Ragged, usize, DirectStats), FerricError> {
    let _timing = ferric_core::timing::Stage::scope("local direct: pairs");
    let (dcfg, gate) = (&dcfg.under(cut), budget.block_gate());
    let mut stats = DirectStats::default();
    // A rank that failed alone after the strip exchange (its strips, its metric
    // blocks) must not leave its peers in the collectives of the fits, nor one that
    // failed in the fits (their memory gate) in the pair-block gather.
    let pre = strips_and_metric(
        mol,
        obs,
        dfbs,
        op,
        spaces,
        cut,
        pair_gate_cal,
        dcfg,
        budget,
        &mut stats,
    );
    let pre = agree_on_stripe(dcfg, "the strips and the metric", pre)?;
    let t0 = Instant::now();
    let staged = {
        let input = PairFitInput {
            pre: &pre,
            dfbs,
            spaces,
            cut,
            scale,
            dcfg,
            gate,
            fock_screen,
        };
        robust::pair_slots(input, budget.bytes, &mut stats).and_then(|done| {
            match injected(FailPoint::Fits) {
                true => Err(injected_error(FailPoint::Fits)),
                false => Ok(done),
            }
        })
    };
    let (slots, need) = agree_on_stripe(dcfg, "the pair fits", staged)?;
    record_strips(dcfg, pre.over, (need, budget.bytes), &mut stats);
    mem_trace(
        "fits",
        &[(
            "own_blocks",
            slots
                .iter()
                .flatten()
                .flatten()
                .map(PairBlock::heap_bytes)
                .sum(),
        )],
    );
    // The fits were the last readers of the strips and the metric: drop them
    // before the ranks exchange blocks, so a rank never holds its strips
    // beside the whole ragged system.
    let (n_gated, ctx) = (pre.n_gated, pre.stripe.as_ref().map(|s| s.ctx));
    drop(pre);
    let ragged = gather_ragged(slots, &spaces.f_vv, ctx, gate, 0, t0, &mut stats);
    let ragged = agree_on_stripe(dcfg, "the pair-block gather", ragged)?;
    Ok((ragged, n_gated, stats))
}

/// Print and record that the pair fits needed more than the budget of `budget` bytes
/// because its strips are in memory (`over`). `need`: the most bytes they held. The ranks combine what
/// each knows, so what one of them needed is in the record of all, and
/// [`DirectStats::strips_on_disk`] is whether any had strips on disk. Collective
/// under a rank stripe.
fn record_strips(
    dcfg: &DirectConfig,
    over: Option<&'static str>,
    (need, budget): (usize, usize),
    stats: &mut DirectStats,
) {
    let on_disk = usize::from(stats.strips_on_disk);
    stats.strips_on_disk = strip_passes::agree_on_most(dcfg, on_disk) > 0;
    // of each rank: what it needs, its budget and which reason it has
    let whys = strip_passes::WHY_IN_MEMORY;
    let over = over.unwrap_or(strip_passes::TILE);
    let why = whys.iter().position(|x| *x == over);
    let mine = match why.filter(|_| need > budget) {
        Some(why) => [need as f64, budget as f64, why as f64],
        None => [0.0; 3],
    };
    let mut all = mine.to_vec();
    if let Some(c) = dcfg.mpi.filter(|c| c.size > 1) {
        all = vec![0.0; 3 * c.size];
        all[3 * c.rank..][..3].copy_from_slice(&mine);
        c.all_reduce_sum(&mut all);
    }
    let ranks: Vec<&[f64]> = all.chunks(3).collect();
    let above = |r: &[f64]| r[0] - r[1];
    let most = (0..ranks.len()).max_by(|&a, &b| above(ranks[a]).total_cmp(&above(ranks[b])));
    let Some((rank, r)) = most.map(|r| (r, ranks[r])).filter(|(_, r)| above(r) > 0.0) else {
        return;
    };
    let on = match ranks.len() {
        1 => String::new(),
        n => format!(" on rank {rank} of {n}"),
    };
    let why = whys[r[2] as usize];
    let with = match why == strip_passes::TILE {
        true => "",
        false => " with its strips in memory",
    };
    let label = format!("local correlation{with}{on}, because {why},");
    ferric_core::memory::choices::go_on_over_budget(&label, r[0] as usize, r[1] as usize);
}

/// Under a rank stripe (`dcfg.mpi` with more than one rank), `res` on every
/// rank only if every rank succeeded: one vote at a serial point, so a rank
/// that failed alone does not leave its peers in the next collective (see
/// [`crate::mpi_rimp2::agree_as`]). Without a stripe, `res`.
fn agree_on_stripe<T>(
    dcfg: &DirectConfig,
    step: &str,
    res: Result<T, FerricError>,
) -> Result<T, FerricError> {
    match dcfg.mpi.filter(|c| c.size > 1) {
        Some(c) => crate::mpi_rimp2::agree_as(&c, "lmp2_direct", step, res),
        None => res,
    }
}

/// What stages 1–4 hand to stage 5: the gate, the distance domains, the
/// unwhitened strips and the domain-restricted metric.
struct StripsAndMetric {
    keep: Vec<bool>,
    n_gated: usize,
    /// The aux shells of each occupied's fit with their penalties.
    fit_dom: Vec<FitDomain>,
    /// [`DirectConfig::virt_reach`].
    reach: Option<Array2<f64>>,
    virt_dom: Vec<Vec<usize>>,
    /// One per occupied.
    strips: Vec<Strip>,
    /// Why they are in memory where the budget may have no room for them.
    over: Option<&'static str>,
    metric_blocks: MetricBlocks,
    /// The rank stripe: `strips` then holds [`Strip::absent`] for every
    /// occupied outside `stripe.needed`, and the built ones cover this
    /// rank's pairs only.
    stripe: Option<RankStripe>,
    /// [`DirectConfig::pair_skip`] resolved for the operator (never `Auto`).
    pair_skip: PairSkip,
    /// Test-only: every pair bound is multiplied by this. Below 1 weakens it, which
    /// the audit must see.
    #[cfg(test)]
    bound_mutant: f64,
}

impl StripsAndMetric {
    /// Bytes of the values of the strips that are in memory.
    fn strips_in_memory(&self) -> usize {
        self.strips.iter().map(|st| 8 * st.values().len()).sum()
    }
}

/// Stages 1–4 of [`assemble_ragged_direct_local`]: gate and maps
/// (integral-free), the batched 3-index evaluation + half-transform into
/// per-occupied strips, and the domain-restricted 2-center metric. Fills
/// the stage-1–4 counters and timers of `stats`.
#[allow(clippy::too_many_arguments)]
fn strips_and_metric(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    spaces: &LocalizedSpaces,
    cut: Cutoff,
    pair_gate_cal: Option<f64>,
    dcfg: &DirectConfig,
    budget: AssemblyBudget,
    stats: &mut DirectStats,
) -> Result<StripsAndMetric, FerricError> {
    let (no, gate) = (spaces.no, budget.gate());
    let pair_skip = dcfg
        .pair_skip
        .resolve(&op)
        .map_err(|e| FerricError::General(format!("lmp2_direct: {e}")))?;
    let t0 = Instant::now();
    let maps = build_locality_maps(mol, obs, dfbs, spaces, cut.floor(), pair_gate_cal, dcfg);
    let need = metric_need_pairs((&maps.aux_ext, &maps.aux_dom), dfbs.nshells());
    // the ranks may differ in it, but one that cannot read it must not fail alone
    let policy = crate::local_memory::local_storage_policy();
    let policy = agree_on_stripe(dcfg, "the storage policy", policy)?;
    let on_disk = policy != ferric_tensors::store::StoragePolicy::Memory;
    let mut est = preflight_memory(&maps, &need, dfbs, no, spaces.nv, cut, on_disk);
    let mut scratch_budget_bytes = dcfg.scratch_budget_bytes;
    if let Some(g) = gate {
        // Stage 3 holds the strips beside the slab scratch: the scratch gets
        // what the budget leaves. Strips depend on the slab partition only at
        // round-off (the per-occupied virtual GEMM's row count follows the
        // slab), so this only changes how many slabs run.
        scratch_budget_bytes =
            stage3_scratch(scratch_budget_bytes, g.budget_bytes, est.strips_bytes);
    }
    let slab_cap = batch_slab_cap(dcfg, scratch_budget_bytes);
    est.stage3_scratch_bytes = match dcfg.eri3_pass {
        Eri3Pass::Batches => slab_cap,
        Eri3Pass::AuxMajor => scratch_budget_bytes,
    };
    stats.memory = est;
    mem_trace(
        "preflight",
        &[
            ("strips", est.strips_bytes),
            ("metric", est.metric_bytes),
            ("pair_blocks", est.pair_block_bytes),
            ("pcg_vector", est.pcg_vector_bytes),
            ("resident_peak", est.resident_peak()),
        ],
    );
    // This rank's estimate: under a stripe it can refuse alone (voted below).
    let preflight = match gate {
        Some(g)
            if est.least_strips_bytes + est.metric_bytes > g.budget_bytes
                || (est.exact && est.resident_peak() > g.budget_bytes) =>
        {
            Err(memory_refusal(
                &est,
                g.budget_bytes,
                "refused before any integral",
            ))
        }
        _ => Ok(()),
    };
    stats.t_maps_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    // Every refusal before the strip exchange's collectives, voted once.
    let qpair = preflight.and_then(|()| {
        if injected(FailPoint::Preflight) {
            return Err(injected_error(FailPoint::Preflight));
        }
        if dcfg.eri3_pass == Eri3Pass::AuxMajor && dcfg.batch_merge > 1 {
            return Err(FerricError::General(format!(
                "lmp2_direct: eri3_pass = AuxMajor has no batches, so batch_merge = {} means \
                 nothing; set batch_merge = 1",
                dcfg.batch_merge
            )));
        }
        Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION)?; // surface construction errors serially
        schwarz_triple_factors(op, obs, dfbs, spaces, dcfg)
    });
    let qpair = agree_on_stripe(dcfg, "the pre-flight and the 3-index set-up", qpair)?;
    stats.t_eri3_setup_s = t0.elapsed().as_secs_f64();
    let passes = strip_passes::StripPasses {
        op,
        obs,
        dfbs,
        spaces,
        dcfg,
        maps: &maps,
        qpair: qpair.as_ref(),
        gate: gate.map(|g| g.budget_bytes),
        budget: budget.bytes,
    };
    let (strips, over) = passes.build(&est, stats)?;
    stats.t_eri3_s = t0.elapsed().as_secs_f64();
    mem_trace(
        "stage3",
        &[
            ("strips", stats.strip_bytes_total),
            ("scratch_cap", stats.memory.stage3_scratch_bytes),
            ("slab_max", stats.eri3_slab_bytes_max),
            ("nominal_slabs", SLAB_WORKERS * stats.eri3_slab_bytes_max),
        ],
    );

    let t0 = Instant::now();
    stats.n_metric_shell_pairs = need.len();
    let metric_blocks = eval_metric_blocks(op, dfbs, &need)?;
    stats.t_metric_s = t0.elapsed().as_secs_f64();
    mem_trace(
        "strips+metric",
        &[
            ("strips", stats.strip_bytes_total),
            ("metric", metric_blocks.bytes()),
        ],
    );
    let LocalityMaps {
        keep,
        n_gated,
        fit_dom,
        reach,
        virt_dom,
        stripe,
        ..
    } = maps;
    Ok(StripsAndMetric {
        keep,
        n_gated,
        fit_dom,
        reach,
        virt_dom,
        strips,
        over,
        metric_blocks,
        stripe,
        pair_skip,
        #[cfg(test)]
        bound_mutant: 1.0,
    })
}

/// Batch outputs → one strip per occupied (an occupied no batch built is a
/// construction bug), summing the stage-3 counters, timers and strip sizes.
/// Under a rank stripe `needed` marks the occupieds this rank builds; the
/// others get [`Strip::absent`], and the row/column means are over the
/// built strips.
fn collect_strips(
    no: usize,
    batch_out: Vec<BatchOut>,
    split_timers: bool,
    needed: Option<&[bool]>,
    stats: &mut DirectStats,
) -> Result<Vec<Strip>, FerricError> {
    // the work of the passes so far, back from its mean
    stats.batch_work_mean_s *= stats.n_batches as f64;
    stats.n_batches += batch_out.len();
    if !split_timers {
        stats.t_eri3_eval_thread_s = f64::NAN;
        stats.t_eri3_scatter_thread_s = f64::NAN;
    }
    let mut strips: Vec<Option<Strip>> = (0..no).map(|_| None).collect();
    for (batch_strips, n_triples, n_skipped, tm) in batch_out {
        stats.n_eri3_shell_triples += n_triples;
        stats.n_eri3_skipped += n_skipped;
        stats.t_eri3_fill_thread_s += tm.fill_s;
        stats.t_eri3_eval_thread_s += tm.eval_s;
        stats.t_eri3_scatter_thread_s += tm.scatter_s;
        stats.t_eri3_transform_thread_s += tm.transform_s;
        stats.n_eri3_slabs += tm.n_slabs;
        stats.transform_flops += tm.transform_flops;
        stats.transform_flops_own_support += tm.transform_flops_own_support;
        stats.n_eri3_integrals += tm.n_integrals;
        stats.n_eri3_null_blocks += tm.n_null_blocks;
        stats.eri3_slab_bytes_max = stats.eri3_slab_bytes_max.max(tm.slab_bytes_max);
        stats.batch_work_max_s = stats.batch_work_max_s.max(tm.total_s);
        stats.batch_work_mean_s += tm.total_s;
        for (i, st) in batch_strips {
            strips[i] = Some(st);
        }
    }
    if stats.n_batches > 0 {
        stats.batch_work_mean_s /= stats.n_batches as f64;
    }
    fill_absent_strips(strips, needed)
}

/// One strip per occupied: the built one, [`Strip::absent`] for an occupied
/// the rank stripe leaves to other ranks, an error for any other gap.
fn fill_absent_strips(
    strips: Vec<Option<Strip>>,
    needed: Option<&[bool]>,
) -> Result<Vec<Strip>, FerricError> {
    strips
        .into_iter()
        .enumerate()
        .map(|(i, s)| match s {
            Some(s) => Ok(s),
            None if needed.is_some_and(|n| !n[i]) => Ok(Strip::absent()),
            None => Err(FerricError::General(format!(
                "lmp2_direct: no strip built for i={i}"
            ))),
        })
        .collect()
}

/// Everything stage 5 ([`robust::pair_slots`]) reads.
#[derive(Clone, Copy)]
struct PairFitInput<'a> {
    pre: &'a StripsAndMetric,
    dfbs: &'a PreparedBasis,
    spaces: &'a LocalizedSpaces,
    cut: Cutoff,
    scale: f64,
    dcfg: &'a DirectConfig,
    gate: Option<SolveGate>,
    fock_screen: Option<f64>,
}

/// Per-pair candidate sets C_ij = V_i ∪ V_j, screened by `qvirt` when the
/// κ screen is on. The screen only ever SHRINKS the union, so the
/// strip-coverage invariant is untouched; `a ∈ V_i ∪ V_j` lies in both
/// strips' extended columns (i, j are mutual partners), so a missing
/// column position is a construction bug and panics loudly. Under a rank
/// stripe `mine` marks this rank's pairs; the others get an empty set and
/// their strips are not read.
fn pair_candidates(
    unique: &[(usize, usize)],
    virt_dom: &[Vec<usize>],
    strips: &[Strip],
    qvirt: Option<&(Vec<Vec<f64>>, Vec<f64>)>,
    kappa_eps: Option<f64>,
    mine: Option<&[bool]>,
) -> Vec<Vec<usize>> {
    unique
        .iter()
        .enumerate()
        .map(|(px, &(i, j))| {
            if mine.is_some_and(|m| !m[px]) {
                return Vec::new();
            }
            let cij = sorted_union([virt_dom[i].iter().copied(), virt_dom[j].iter().copied()]);
            match (qvirt, kappa_eps) {
                (Some((q, qmax)), Some(th)) => cij
                    .into_iter()
                    .filter(|&a| {
                        let qia = q[i][strips[i].col_pos[a]];
                        let qja = q[j][strips[j].col_pos[a]];
                        qia * qmax[j] >= th || qja * qmax[i] >= th
                    })
                    .collect(),
                _ => cij,
            }
        })
        .collect()
}

/// The matrices of a pair's candidate square held beside `J_ij` while its
/// elements are chosen (see [`crate::ragged::pair_blocks_screened`]).
///
/// * ε = 0: the weights of a smooth distance map.
/// * No Fock screen: one gate, averaged over the hard virtuals close in energy
///   ([`crate::near_levels`]), and the weights or the average's temporary.
/// * Fock screen: `g̃`, the occupied gate, the average of each of the three
///   gates and the weights. The last average has two of the others and its own
///   temporary beside it. `g̃` alone takes less: `F'`, `t⁰`, the sum, a product.
pub fn gate_squares(eps: f64, fock_screen: bool) -> usize {
    match (eps > 0.0, fock_screen) {
        (false, _) => 1,
        (true, false) => 2,
        (true, true) => 6,
    }
}

/// Stage-5 charge-as-built gate: every pair's blocks are charged at their
/// EXACT bytes (pair block + PCG vectors) the moment they exist, so at ε > 0,
/// where the pre-flight is only a bound, the assembly stops at the first
/// pair that takes the stage-5 resident set (strips, metric and fits in memory +
/// one product of the running wave + blocks so far) or the solve's
/// (blocks + PCG vectors) over the budget. Waves not yet started are
/// skipped once it trips.
///
/// Strips of the occupied gate that are allowed over the budget
/// ([`StripsAndMetric::over`]) are not in `base_bytes`.
struct BlockCharge {
    budget_bytes: usize,
    base_bytes: AtomicUsize,
    est: DirectMemoryEstimate,
    /// What one product of pairs of the running wave holds.
    scratch: AtomicUsize,
    ragged: AtomicUsize,
    vectors: AtomicUsize,
    /// The refusal.
    tripped: Mutex<Option<String>>,
}

impl BlockCharge {
    fn is_tripped(&self) -> bool {
        match self.tripped.lock() {
            Ok(t) => t.is_some(),
            Err(_) => true,
        }
    }

    fn charge(&self, out: &SlotOut) {
        let (mut r, mut v) = (0usize, 0usize);
        for pb in out.iter().flat_map(|(_, blocks)| blocks) {
            r += std::mem::size_of::<PairBlock>() + pb.heap_bytes();
            v += amp_block_bytes(pb.da.len(), pb.db.len());
        }
        let r_tot = self.ragged.fetch_add(r, Ordering::Relaxed) + r;
        let v_tot = self.vectors.fetch_add(v, Ordering::Relaxed) + v;
        let vectors = self.est.pcg_vectors;
        let solve = r_tot + vectors * v_tot;
        let base = self.base_bytes.load(Ordering::Relaxed) + self.scratch.load(Ordering::Relaxed);
        let held = (base + r_tot).max(solve);
        if held <= self.budget_bytes {
            return;
        }
        let gb = size_of_bytes;
        if let Ok(mut t) = self.tripped.lock() {
            t.get_or_insert_with(|| {
                format!(
                    "lmp2_direct: refused during the pair fits: the blocks built so far already \
                     need {} (pair blocks {} + {} PCG amplitude vectors {}; \
                     strips + metric + pair scratch {}), over the memory budget of \
                     {}; the whole system needs at most {} (candidate-domain \
                     bound). The pair blocks \
                     and these PCG vectors stay resident for the whole solve. \
                     Raise [memory] budget_gb / FERRIC_MEM_BUDGET_GB, or shrink the pair \
                     blocks: a larger [local] eps, a smaller virt_radius, or the pair gate \
                     (gate_cal)",
                    gb(held),
                    gb(r_tot),
                    vectors,
                    gb(vectors * v_tot),
                    gb(base),
                    gb(self.budget_bytes),
                    gb(self.est.resident_peak()),
                )
            });
        }
    }
}

/// `b` bytes for a message.
fn size_of_bytes(b: usize) -> String {
    match b {
        0..100_000_000 => format!("{:.2} MB", b as f64 / 1e6),
        _ => format!("{:.2} GB", b as f64 / 1e9),
    }
}

/// Stage 5 after the fits: the slots become the ragged system. Under a rank
/// stripe the ranks first exchange block skeletons (index lists and masks),
/// and the system comes back as this rank's share
/// ([`crate::ragged::RaggedShare`]): its own blocks whole, the others
/// hollow. `beside_bytes` is what is still resident beside this rank's own
/// blocks; with a gate, the exchange buffer must fit in what the budget has
/// left.
fn gather_ragged(
    mut slots: Vec<crate::ragged_transport::Slot>,
    f_vv: &Arc<Array2<f64>>,
    stripe: Option<ferric_core::parallel::ParallelContext>,
    gate: Option<SolveGate>,
    beside_bytes: usize,
    t0: Instant,
    stats: &mut DirectStats,
) -> Result<Ragged, FerricError> {
    let owned_slots: Vec<bool> = slots.iter().map(Option::is_some).collect();
    if let Some(c) = stripe {
        let avail = gate.map(|g| {
            let own: usize = slots
                .iter()
                .flatten()
                .flatten()
                .map(PairBlock::heap_bytes)
                .sum();
            g.budget_bytes.saturating_sub(beside_bytes + own)
        });
        crate::ragged_transport::gather_slots(&c, &mut slots, avail)?;
    }
    let share = stripe.map(|c| (c, owned_slots.as_slice()));
    let ragged = ragged_from_slots(slots, f_vv, share)?;
    stats.t_pairs_s = t0.elapsed().as_secs_f64();
    mem_trace(
        "pairs",
        &[
            ("ragged", ragged.heap_bytes()),
            ("fits", stats.fit_bytes),
            ("pair_scratch_max", stats.pair_scratch_bytes_max),
        ],
    );
    Ok(ragged)
}

/// Stage 5 on borrowed stage-1–4 products (tests fit the same `pre` more
/// than once): [`robust::pair_slots`] then [`gather_ragged`], with the strips
/// and the metric still resident during the exchange. The driver
/// ([`assemble_gated`]) drops them first.
#[cfg(test)]
fn fit_pairs(
    input: PairFitInput<'_>,
    budget: usize,
    stats: &mut DirectStats,
) -> Result<Ragged, FerricError> {
    let t0 = Instant::now();
    let (slots, base_bytes) = robust::pair_slots(input, budget, stats)?;
    let ctx = input.pre.stripe.as_ref().map(|s| s.ctx);
    let (f_vv, gate) = (&input.spaces.f_vv, input.gate);
    gather_ragged(slots, f_vv, ctx, gate, base_bytes, t0, stats)
}

/// Pairs grouped by their pair domain D_ij (shell list), groups ordered by
/// their first pair index (so the group order is deterministic).
fn group_by_domain(pair_dom: Vec<Vec<usize>>) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut dom_groups: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
    for (px, dsh) in pair_dom.into_iter().enumerate() {
        dom_groups.entry(dsh).or_default().push(px);
    }
    let mut group_list: Vec<(Vec<usize>, Vec<usize>)> = dom_groups.into_iter().collect();
    group_list.sort_unstable_by_key(|(_, pxs)| pxs[0]);
    group_list
}

/// The ragged system of fully filled slots, in slot order. An empty slot is
/// an error: a grouping bug, or a striped run whose skeletons were not
/// gathered (a rank-pinned context with no MPI world behind it). `share`
/// names the MPI context and the slots this rank fitted; the system is then
/// that rank's share.
fn ragged_from_slots(
    slots: Vec<crate::ragged_transport::Slot>,
    f_vv: &Arc<Array2<f64>>,
    share: Option<(ferric_core::parallel::ParallelContext, &[bool])>,
) -> Result<Ragged, FerricError> {
    let mut pairs: Vec<PairBlock> = Vec::new();
    let mut owned: Vec<bool> = Vec::new();
    for (px, s) in slots.into_iter().enumerate() {
        let blocks = s.ok_or_else(|| {
            FerricError::General(format!(
                "lmp2_direct: pair slot {px} never filled (grouping bug, or a rank stripe \
                 without an MPI world to gather over)"
            ))
        })?;
        owned.resize(owned.len() + blocks.len(), share.is_none_or(|(_, o)| o[px]));
        pairs.extend(blocks);
    }
    let mut ragged = Ragged::from_pairs(pairs, Arc::clone(f_vv));
    ragged.share = share.map(|(ctx, _)| crate::ragged::RaggedShare { ctx, owned });
    Ok(ragged)
}

/// Compact whitened occ-occ Gram `(ik|jl)` for the LinLCCD hh ladder —
/// the occ-occ strip extension of the integral-direct path (full
/// auxiliary rows, one global whitening).
///
/// Storage is over the gate-surviving unordered `(i,k)` columns only
/// (`col_of` maps `i*no+k` to a compact column, `usize::MAX` = gated).
/// A gated column is EXACTLY ZERO in the whitened Boo, so the Gram stays
/// a Gram of one consistent whitened B — the CG-license structure is
/// unchanged; the dropped-coupling energy error is a measured quantity
/// (sub-dominance tests), never an assumed one.
#[derive(Debug, Clone)]
pub struct OoGram {
    g: Array2<f64>,
    col_of: Vec<usize>,
    no: usize,
}

impl OoGram {
    /// Wrap a DENSE `(no², no²)` `(ik|jl)` matrix (the global path's
    /// `transform_3center_oo` + whitened Gram) — identical lookups, so the
    /// shared solver reproduces the pre-refactor energies bit for bit.
    pub fn dense(g: Array2<f64>, no: usize) -> Self {
        let col_of = (0..no * no).collect();
        Self { g, col_of, no }
    }

    /// hh coefficient `(ik|jl)`; 0.0 when either column is gated out.
    #[inline]
    pub fn coeff(&self, i: usize, k: usize, j: usize, l: usize) -> f64 {
        let a = self.col_of[i * self.no + k];
        if a == usize::MAX {
            return 0.0;
        }
        let b = self.col_of[j * self.no + l];
        if b == usize::MAX {
            return 0.0;
        }
        self.g[(a, b)]
    }

    /// Bytes of the Gram and its column map.
    pub fn heap_bytes(&self) -> usize {
        8 * self.g.len() + std::mem::size_of::<usize>() * self.col_of.capacity()
    }

    /// Surviving columns (the honesty counter for the gate restriction).
    pub fn ncols(&self) -> usize {
        self.g.nrows()
    }
}

/// Occ-occ half-transform of one aux slab into the surviving columns of
/// `boo`: per aux function, `M = C_occᵀ · T_p · C_occ`, then the compact
/// `(i,k)` entries are read out.
fn boo_transform_slab(
    boo: &mut Array2<f64>,
    t_slab: &Array3<f64>,
    p_funcs: &[usize],
    c_m: &Array2<f64>,
    cols: &[(usize, usize)],
) {
    for (pl, &gp) in p_funcs.iter().enumerate() {
        let tv = t_slab.index_axis(Axis(0), pl);
        let t1 = c_m.t().dot(&tv); // (no, nuf)
        let m = t1.dot(c_m); // (no, no)
        for (cx, &(i, k)) in cols.iter().enumerate() {
            boo[(gp, cx)] = m[(i, k)];
        }
    }
}

/// Integral-direct occ-occ RI Gram for the hh ladder: evaluates `(P|μν)`
/// only over occupied AO supports (never the full AO `eri3_tensor`),
/// half-transforms into unwhitened columns `(P|ik)` for the gate-surviving
/// unordered pairs, then whitens with the GLOBAL metric — full aux rows,
/// so the resulting `(ik|jl)` equals the global path's object exactly at
/// `ao_tail = 0` (reassociation floor), and the hh matvec stays the Gram
/// of ONE consistent whitened B (the PSD license of proof notebook 13).
///
/// The naux² metric IS formed here (like the global path); what is never
/// formed is the `(naux, nao²)` AO tensor and the `(naux, no·nv)` B.
/// Serial integral pass — the occ-occ volume is ~(occ-support)² per aux
/// shell, small next to the main ov strip pass; parallelize only if a
/// measurement says it matters.
#[allow(clippy::too_many_arguments)]
pub fn assemble_boo_direct(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    spaces: &LocalizedSpaces,
    eps: f64,
    pair_gate_cal: Option<f64>,
    dcfg: &DirectConfig,
) -> Result<OoGram, FerricError> {
    let system = (obs, dfbs, op);
    let (boo_t, col_of) = whitened_boo_direct(system, spaces, (eps, pair_gate_cal), dcfg)?;
    let g = boo_t.t().dot(&boo_t);
    Ok(OoGram {
        g,
        col_of,
        no: spaces.no,
    })
}

/// `(P|ab)` for the aux shells of `slab` (functions `p_funcs`) over the AO
/// shells `u_shells`, as `t[P, a, b]` on the compact AO axis `u_pos` of `nuf`
/// functions.
fn eri3_slab(
    eng: &mut Engine,
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    slab: &[usize],
    p_funcs: &[usize],
    (u_shells, u_pos, nuf): (&[usize], &[usize], usize),
) -> Array3<f64> {
    let (dims_obs, offs_obs) = (obs.shell_dims(), obs.shell_offsets());
    let (dims_df, offs_df) = (dfbs.shell_dims(), dfbs.shell_offsets());
    let mut p_local = vec![usize::MAX; dfbs.nbasis()];
    for (k, &f) in p_funcs.iter().enumerate() {
        p_local[f] = k;
    }
    let mut t_slab = Array3::<f64>::zeros((p_funcs.len(), nuf, nuf));
    for &sp in slab {
        for (ux, &ua) in u_shells.iter().enumerate() {
            for &ub in &u_shells[..=ux] {
                let Some(block) = eng.compute_eri3(obs, dfbs, sp, ua, ub) else {
                    continue;
                };
                let shells = [
                    (offs_df[sp], dims_df[sp]),
                    (offs_obs[ua], dims_obs[ua]),
                    (offs_obs[ub], dims_obs[ub]),
                ];
                scatter_eri3_block(&mut t_slab, block, &p_local, u_pos, shells);
            }
        }
    }
    t_slab
}

/// One `(P|ab)` shell block into the slab `t_slab[P, a, b]`, both orders of
/// the AO pair. `shells` is `(first function, size)` of P, a and b.
fn scatter_eri3_block(
    t_slab: &mut Array3<f64>,
    block: &[f64],
    p_local: &[usize],
    u_pos: &[usize],
    shells: [(usize, usize); 3],
) {
    let [(p0, np), (a0, n1), (b0, n2)] = shells;
    let values = block.iter().take(np * n1 * n2);
    for (k, &val) in values.enumerate() {
        let pl = p_local[p0 + k / (n1 * n2)];
        let (ga, gb) = (a0 + (k / n2) % n1, b0 + k % n2);
        t_slab[(pl, u_pos[ga], u_pos[gb])] = val;
        t_slab[(pl, u_pos[gb], u_pos[ga])] = val;
    }
}

/// The whitened `B_oo` behind [`assemble_boo_direct`], `(naux, columns)`, and
/// the column of each ordered `(i, k)` at `i·no + k` (`usize::MAX` for a column
/// the pair gate drops). `(ik|jl)` is the product of two columns.
///
/// # Errors
///
/// As [`assemble_boo_direct`].
pub fn whitened_boo_direct(
    system: (&PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    maps: (f64, Option<f64>),
    dcfg: &DirectConfig,
) -> Result<(Array2<f64>, Vec<usize>), FerricError> {
    let (boo, col_of) = boo_direct(system, spaces, maps, dcfg)?;
    Ok((whiten_boo(system, &boo)?, col_of))
}

/// The global whitening of [`boo_direct`]'s `(P|ik)`: `(ik|jl) = Boõᵀ Boõ` from
/// one consistent whitened factor. Gated columns are exactly zero, so this
/// stays an exact Gram.
///
/// # Errors
///
/// A metric that cannot be formed or inverted.
pub fn whiten_boo(
    (_, dfbs, op): (&PreparedBasis, &PreparedBasis, Operator),
    boo: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
    Ok(ferric_mo::metric::metric_inverse_sqrt(&v2c, op)?.dot(boo))
}

/// `(P|ik)` over the global aux basis for the ordered occupied pairs the pair
/// gate keeps, and the column of each `(i, k)` (`usize::MAX` when dropped).
///
/// # Errors
///
/// An integral engine that cannot be built.
pub fn boo_direct(
    (obs, dfbs, op): (&PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    (eps, pair_gate_cal): (f64, Option<f64>),
    dcfg: &DirectConfig,
) -> Result<(Array2<f64>, Vec<usize>), FerricError> {
    let _timing = ferric_core::timing::Stage::scope("local direct: occupied Gram");
    let no = spaces.no;
    let naux = dfbs.nbasis();
    let nao = obs.nbasis();
    let (col_of, cols) = boo_columns(spaces, eps, pair_gate_cal);
    // the occupieds without their tails, as in the ov strips
    let (c_occ, occ_supp) = without_tails(obs, &spaces.c_locc, dcfg);
    let u_shells = sorted_union(occ_supp.iter().map(|s| s.iter().copied()));
    let u_funcs = shell_funcs(obs, &u_shells);
    let nuf = u_funcs.len();
    let mut u_pos = vec![usize::MAX; nao];
    for (k, &f) in u_funcs.iter().enumerate() {
        u_pos[f] = k;
    }
    let dims_obs = obs.shell_dims();
    let offs_obs = obs.shell_offsets();
    let dims_df = dfbs.shell_dims();
    // support-masked occupied coefficients on the compact AO axis
    let mut c_m = Array2::<f64>::zeros((nuf, no));
    for (i, supp) in occ_supp.iter().enumerate() {
        for &sh in supp {
            for f in 0..dims_obs[sh] {
                let g = offs_obs[sh] + f;
                c_m[(u_pos[g], i)] = c_occ[(g, i)];
            }
        }
    }
    // slab ALL aux shells under the scratch budget (full aux rows — the
    // global whitening below is exact, not domain-truncated)
    let mut boo = Array2::<f64>::zeros((naux, cols.len()));
    let mut eng = Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION)?;
    let per_func = nuf.max(1) * nuf.max(1) * 8;
    // the slab and the columns it fills share the scratch budget
    let slab_budget = dcfg.scratch_budget_bytes.saturating_sub(8 * boo.len());
    let max_funcs = (slab_budget / per_func).max(1);
    let nsh_df = dfbs.nshells();
    let mut slab_start = 0usize;
    while slab_start < nsh_df {
        let mut slab_end = slab_start;
        let mut nfuncs = 0usize;
        while slab_end < nsh_df {
            let add = dims_df[slab_end];
            if nfuncs > 0 && nfuncs + add > max_funcs {
                break;
            }
            nfuncs += add;
            slab_end += 1;
        }
        let slab: Vec<usize> = (slab_start..slab_end).collect();
        let p_funcs = shell_funcs(dfbs, &slab);
        let t_slab = eri3_slab(
            &mut eng,
            (obs, dfbs),
            &slab,
            &p_funcs,
            (&u_shells, &u_pos, nuf),
        );
        boo_transform_slab(&mut boo, &t_slab, &p_funcs, &c_m, &cols);
        slab_start = slab_end;
    }
    Ok((boo, col_of))
}

/// What an integral-direct ladder tensor takes, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectBytes {
    /// Held while the amplitudes are solved.
    pub stored: usize,
    /// The most its construction holds beside `stored`, on one worker and with
    /// the smallest integral slab.
    pub build: usize,
    /// What one worker holds to apply it to one pair.
    pub apply: usize,
    /// The part of `stored` that may go to scratch disk (the half factors of
    /// [`PpFitted`]).
    pub movable: usize,
    /// The largest piece of `movable` that is read or written at once.
    pub largest: usize,
    /// The part of `build` that accumulates while it runs and is returned (each
    /// pair's `(ia|jb)` and `(ij|ab)`): no scratch of the fits may use it.
    pub retained: usize,
}

/// What [`assemble_boo_direct`] will take, before any integral: the bytes of
/// its Gram, and of the half-transformed columns, the metric and one integral
/// slab while it is built.
pub fn boo_direct_bytes(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    spaces: &LocalizedSpaces,
    eps: f64,
    pair_gate_cal: Option<f64>,
    dcfg: &DirectConfig,
) -> DirectBytes {
    let (col_of, cols) = boo_columns(spaces, eps, pair_gate_cal);
    let (_, occ_supp) = without_tails(obs, &spaces.c_locc, dcfg);
    let u_shells = sorted_union(occ_supp.iter().map(|s| s.iter().copied()));
    let nuf = shell_funcs(obs, &u_shells).len();
    let (naux, ncols) = (dfbs.nbasis(), cols.len());
    let shell = dfbs.shell_dims().iter().copied().max().unwrap_or(0);
    let slab = naux * ncols + shell * nuf * nuf;
    let whitening = 2 * (naux * ncols + naux * naux);
    DirectBytes {
        movable: 0,
        largest: 0,
        retained: 0,
        stored: 8 * ncols * ncols + std::mem::size_of_val(&col_of[..]),
        build: 8 * slab.max(whitening),
        apply: 0,
    }
}

/// Bytes of the `(P|ik)` of [`boo_direct`].
pub fn boo_factor_bytes(
    dfbs: &PreparedBasis,
    spaces: &LocalizedSpaces,
    eps: f64,
    pair_gate_cal: Option<f64>,
) -> usize {
    8 * dfbs.nbasis() * boo_columns(spaces, eps, pair_gate_cal).1.len()
}

/// Bytes of one listed hole-hole entry that stay: its source and `(ik|jl)`.
pub const HH_LISTED_BYTES: usize = std::mem::size_of::<u32>() + std::mem::size_of::<f64>();

/// What [`whitened_boo_direct`] and `listed` hole-hole coefficients on an
/// [`HhSources`](crate::ladders::HhSources) take: the list and its `(ik|jl)`
/// stay; the build is that of [`boo_direct_bytes`], or the whitened columns
/// beside one worker of the products, whichever is more.
pub fn boo_listed_bytes(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    spaces: &LocalizedSpaces,
    (eps, pair_gate_cal): (f64, Option<f64>),
    dcfg: &DirectConfig,
    listed: usize,
) -> DirectBytes {
    let dense = boo_direct_bytes(obs, dfbs, spaces, eps, pair_gate_cal, dcfg);
    let (_, cols) = boo_columns(spaces, eps, pair_gate_cal);
    let naux = dfbs.nbasis();
    let products =
        8 * naux * cols.len() + crate::ladders::HhSources::gram_worker_bytes(naux, spaces.no);
    DirectBytes {
        stored: listed.saturating_mul(HH_LISTED_BYTES),
        build: dense.build.max(products),
        ..dense
    }
}

/// The compact columns of the occupied Gram: for each ordered `(i, k)` its
/// column (`usize::MAX` when the pair gate drops it), and the `(i, k)`,
/// `i <= k`, of each column.
fn boo_columns(
    spaces: &LocalizedSpaces,
    eps: f64,
    pair_gate_cal: Option<f64>,
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let no = spaces.no;
    let (keep, _) = match pair_gate_cal {
        Some(cal) => pair_gate_keep(&spaces.occ_centers, &spaces.occ_spreads, no, eps, cal),
        None => (vec![true; no * no], 0),
    };
    let mut col_of = vec![usize::MAX; no * no];
    let mut cols: Vec<(usize, usize)> = Vec::new();
    for i in 0..no {
        for k in i..no {
            if keep[i * no + k] {
                col_of[i * no + k] = cols.len();
                col_of[k * no + i] = cols.len();
                cols.push((i, k));
            }
        }
    }
    (col_of, cols)
}

/// The label of the half factors of [`PpFitted`] in plans and on scratch disk.
pub const PP_FACTORS: &str = "particle-particle factors of the pair fits";

/// FITTED pp-ladder factors for the integral-direct LinLCCD Full tier and
/// local CCD: the block of pair `(i, j)`, rows (a,c) ∈ Da², cols (b,d) ∈ Db²,
/// is the domain-local same-kernel fit
/// `(ac|bd)_fit = Σ_{P,Q ∈ D_ij} (ac|P) [V_DD⁻¹]_PQ (Q|bd) = Σ_R B_acR B_bdR`
/// with the half factor `B_acR = Σ_P [L⁻¹]_RP (P|ac)`, `V_DD = L Lᵀ`.
///
/// `B` depends on the pair only through its aux domain, so it is stored once
/// per domain group, one row per unordered couple `{a, c}` that a pair of the
/// group reads. A pair holds the row numbers of its couples; the ladder
/// ([`crate::ladders`]) gathers them a run of aux functions at a time and
/// applies the block from `B`, without forming `(ac|bd)`
/// ([`PpFitted::block`] forms one block).
///
/// The `B` are in memory or, as a [`PpPlace`] says, on scratch disk in a
/// [`RaggedStore`], one row per group, and read back in panels of whole groups
/// ([`PpPlace`]). The numbers read are the numbers written, so
/// the ladder is the same on both.
///
/// PSD LICENSE (empirical, measured — NOT an algebraic Gram identity):
/// one V_DD per pair domain means these blocks are NOT submatrices of one
/// consistent whitened Gram; the ragged-CG SPD contract for them was
/// MEASURED, not derived — `scripts/queue/proto_linlccd_pp_psd.py`
/// (anchors A1-A4, mutation arms M1-M2, radius/eps/system sweeps).
/// The measurement also showed the LICENSED (global whitened Gram) block
/// is itself slightly indefinite under erfc — the operative license for
/// both constructions is bounded indefiniteness ≪ the Fock denominator
/// floor. In 6-31G the lowest eigenvalue found over all arms was −5.9e-3
/// (C4H10, erfc ω = 1, ε = 1e-4, radius 4 Bohr) against a floor of 2.38 Ha; at
/// radii of 6 Bohr and more the pattern-restricted value moves by ≤ 2e-6 at
/// ε = 1e-3 from the global-fit one. The rows are in
/// `scripts/queue/out/linlccd_pp_psd.txt`. Do not extend this construction
/// to new operators or regimes without re-running that measurement.
#[derive(Debug)]
pub struct PpFitted {
    /// `B` of each domain group, `(couples, d)`.
    half: HalfFactors,
    /// `(couples, d)` of each group.
    dims: Vec<(usize, usize)>,
    /// Per stored pair of the ragged system.
    pairs: Vec<PpPair>,
}

/// Where the half factors of a [`PpFitted`] are.
#[derive(Debug)]
enum HalfFactors {
    Memory(Vec<Array2<f64>>),
    Disk {
        /// Row `g` is `B` of group `g`, row-major.
        store: Box<RaggedStore<'static>>,
        /// The groups `(g0, g1)` of each read.
        panels: Vec<(usize, usize)>,
        /// Elements of the largest panel.
        largest: usize,
    },
}

/// Where the half factors of a [`PpFitted`] are to be built. The ladder is the
/// same on either tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpPlace {
    /// Memory or scratch disk.
    pub tier: Tier,
    /// On disk, the most elements of one read; a read holds at least one group.
    pub panel_elems: usize,
}

impl PpPlace {
    /// All the half factors in memory.
    pub const MEMORY: Self = Self {
        tier: Tier::Memory,
        panel_elems: usize::MAX,
    };

    /// The tier as results record it.
    pub fn name(self) -> &'static str {
        match self.tier {
            Tier::Memory => "memory",
            Tier::Disk => "disk",
            Tier::Recompute => "recompute",
        }
    }
}

/// Pairs whose half factors are in memory together
/// ([`PpFitted::for_each_batch`]).
pub(crate) struct PpBatch<'a> {
    pub(crate) pairs: Vec<usize>,
    first_group: usize,
    /// `B` of the groups from `first_group` on.
    half: Vec<ArrayView2<'a, f64>>,
}

/// Where one pair's couples are in its group's `B`.
#[derive(Debug, Clone)]
struct PpPair {
    group: usize,
    /// Rows of `(a, c)` over `Da²`.
    rows_a: Vec<u32>,
    /// Rows of `(b, d)` over `Db²`; `None` when `Db` is `Da`.
    rows_b: Option<Vec<u32>>,
    /// Rows of `(i, a)`, then of `(j, a)`, over `Da` ([`FitBlocks::Singles`]).
    rows_ov: Vec<u32>,
}

impl PpFitted {
    /// `(ac|bd)` of stored pair `p`, rows `(a, c)`, columns `(b, d)`. On disk
    /// this reads the pair's group; the ladder reads whole panels
    /// (`for_each_batch`).
    ///
    /// # Errors
    ///
    /// The half factor could not be read from scratch disk.
    pub fn block(&self, p: usize) -> Result<Array2<f64>, FerricError> {
        let g = self.pairs[p].group;
        match &self.half {
            HalfFactors::Memory(half) => Ok(self.block_of(p, half[g].view())),
            HalfFactors::Disk { store, .. } => {
                let mut buf = Vec::new();
                store.with_row(g, &mut buf, |v| {
                    self.group_view(g, v).map(|half| self.block_of(p, half))
                })?
            }
        }
    }

    /// [`Self::block`] from the `B` of the pair's group.
    fn block_of(&self, p: usize, half: ArrayView2<'_, f64>) -> Array2<f64> {
        let pair = &self.pairs[p];
        let gather = |rows: &[u32]| {
            let mut out = Array2::<f64>::zeros((rows.len(), half.ncols()));
            for (mut to, &r) in out.rows_mut().into_iter().zip(rows) {
                to.assign(&half.row(r as usize));
            }
            out
        };
        let a = gather(&pair.rows_a);
        match &pair.rows_b {
            Some(rows) => a.dot(&gather(rows).t()),
            None => a.dot(&a.t()),
        }
    }

    fn group_view<'a>(&self, g: usize, v: &'a [f64]) -> Result<ArrayView2<'a, f64>, FerricError> {
        ArrayView2::from_shape(self.dims[g], v)
            .map_err(|e| FerricError::General(format!("local pair fit: half factor {g}: {e}")))
    }

    /// `f` on batches that together hold every stored pair of `range` once,
    /// with the `B` of their groups. In memory there is one batch, in pair
    /// order; on disk one per panel of groups that a pair of `range` reads, the
    /// next panel read ahead.
    ///
    /// # Errors
    ///
    /// Of the reads.
    pub(crate) fn for_each_batch(
        &self,
        range: std::ops::Range<usize>,
        mut f: impl FnMut(&PpBatch<'_>),
    ) -> Result<(), FerricError> {
        match &self.half {
            HalfFactors::Memory(half) => {
                f(&PpBatch {
                    pairs: range.collect(),
                    first_group: 0,
                    half: half.iter().map(|b| b.view()).collect(),
                });
                Ok(())
            }
            HalfFactors::Disk { store, panels, .. } => {
                // the pairs of the range in each panel of groups
                let mut of_panel = vec![Vec::new(); panels.len()];
                for p in range {
                    let g = self.pairs[p].group;
                    of_panel[panels.partition_point(|&(_, g1)| g1 <= g)].push(p);
                }
                let (spans, pairs): (Vec<_>, Vec<_>) = panels
                    .iter()
                    .copied()
                    .zip(of_panel)
                    .filter(|(_, pairs)| !pairs.is_empty())
                    .unzip();
                let mut pairs = pairs.into_iter();
                store.for_each_span(&spans, true, |k, g0, flat| {
                    let base = store.row_offset(g0);
                    let half = (g0..spans[k].1)
                        .map(|g| {
                            let at = store.row_offset(g) - base;
                            self.group_view(g, &flat[at..at + store.row_len(g)])
                        })
                        .collect::<Result<_, _>>()?;
                    f(&PpBatch {
                        pairs: pairs.next().unwrap_or_default(),
                        first_group: g0,
                        half,
                    });
                    Ok(())
                })
            }
        }
    }

    /// `B` of the group of pair `p` of `batch`, and the rows of the pair's
    /// couples in it: over `Da²`, and over `Db²` unless `Db` is `Da`.
    pub(crate) fn half_in<'a>(
        &'a self,
        batch: &'a PpBatch<'_>,
        p: usize,
    ) -> (ArrayView2<'a, f64>, &'a [u32], Option<&'a [u32]>) {
        let pair = &self.pairs[p];
        let half = batch.half[pair.group - batch.first_group];
        (half, &pair.rows_a, pair.rows_b.as_deref())
    }

    /// Whether `B_ia` of every pair's occupieds is stored too.
    pub fn has_occupied_virtual(&self) -> bool {
        self.pairs.iter().all(|p| !p.rows_ov.is_empty())
    }

    /// The rows of `(i, a)` and of `(j, a)` of pair `p` in
    /// [`Self::half_in`]'s factor.
    pub(crate) fn occupied_virtual_rows(&self, p: usize) -> (&[u32], &[u32]) {
        let rows = &self.pairs[p].rows_ov;
        rows.split_at(rows.len() / 2)
    }

    /// Aux functions in the fit domain of stored pair `p`.
    pub fn aux_len(&self, p: usize) -> usize {
        self.dims[self.pairs[p].group].1
    }

    /// Where the half factors are.
    pub fn tier(&self) -> Tier {
        match &self.half {
            HalfFactors::Memory(_) => Tier::Memory,
            HalfFactors::Disk { store, .. } => store.tier(),
        }
    }

    /// Bytes resident beside the scratch file: the pairs' row numbers, and the
    /// half factors in memory or the two panels a disk pass holds.
    pub fn heap_bytes(&self) -> usize {
        let rows: usize = self
            .pairs
            .iter()
            .map(|p| p.rows_a.len() + p.rows_b.as_ref().map_or(0, Vec::len) + p.rows_ov.len())
            .sum();
        let half = match &self.half {
            HalfFactors::Memory(half) => half.iter().map(Array2::len).sum::<usize>(),
            HalfFactors::Disk { store, largest, .. } => {
                largest.saturating_mul(2).min(store.total())
            }
        };
        8 * half + 4 * rows
    }
}

/// What the fits of [`fit_pair_groups`] make for each pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FitBlocks {
    /// The ladder factors only.
    Ladder,
    /// And `(ia|jb)` and `(ij|ab)` ([`CcdPairFitted`]).
    Doubles,
    /// And `B_ia`, beside the ladder factors, and `(ki|jb)`
    /// ([`InternalBlocks`]), for the singles.
    Singles,
}

impl FitBlocks {
    fn with_occupied(self) -> bool {
        self >= Self::Doubles
    }

    /// Elements of the blocks made for the pair `pb`.
    fn elems(self, pb: &PairBlock, no: usize) -> usize {
        let doubles = 2 * pb.da.len().pow(2);
        match self {
            Self::Ladder => 0,
            Self::Doubles => doubles,
            Self::Singles => doubles + InternalBlocks::elems(no, pb.da.len(), pb.i == pb.j),
        }
    }
}

/// The occupied-virtual rows one domain group stores after its couples, and
/// each of its pairs' row numbers among them.
struct OccupiedVirtualRows {
    /// `(i, a)`, one per stored row.
    list: Vec<(usize, usize)>,
    /// `(i, a)` then `(j, a)` over the domain of each pair.
    pairs: Vec<Vec<u32>>,
}

impl OccupiedVirtualRows {
    /// Of the pairs `pxs`, the rows numbered from `start`; none unless `make`
    /// is [`FitBlocks::Singles`].
    fn of(rg: &Ragged, pxs: &[usize], start: usize, make: FitBlocks) -> Self {
        if make != FitBlocks::Singles {
            return Self {
                list: Vec::new(),
                pairs: vec![Vec::new(); pxs.len()],
            };
        }
        let of_pair = |&px: &usize| {
            let pb = &rg.pairs[px];
            [pb.i, pb.j]
                .into_iter()
                .flat_map(|i| pb.da.iter().map(move |&a| (i, a)))
                .collect::<Vec<_>>()
        };
        let list = sorted_union(pxs.iter().map(of_pair));
        let number = |x: &(usize, usize)| {
            (start + list.binary_search(x).expect("every row is in the union")) as u32
        };
        let pairs = (pxs.iter())
            .map(|px| of_pair(px).iter().map(number).collect())
            .collect();
        Self { list, pairs }
    }
}

/// The couples of virtuals one domain group stores, and each of its pairs'
/// row numbers among them.
struct Couples {
    /// `(a, c)`, global virtual indices, one per stored row.
    list: Vec<(usize, usize)>,
    /// `(rows_a, rows_b)` of each pair, in the group's pair order.
    pairs: Vec<(Vec<u32>, Option<Vec<u32>>)>,
}

impl Couples {
    /// The length of [`Self::of`]'s list from one bit per couple, without the
    /// square row map: for the size estimate, which runs before the plan that
    /// admits the fits.
    fn count(rg: &Ragged, pxs: &[usize], virtuals: &[usize], nv: usize) -> usize {
        let n_own = virtuals.len();
        let mut own = vec![usize::MAX; nv];
        for (k, &a) in virtuals.iter().enumerate() {
            own[a] = k;
        }
        let mut seen = vec![0u64; (n_own * (n_own + 1) / 2).div_ceil(64)];
        let mut mark = |domain: &[usize]| {
            for (x, &a) in domain.iter().enumerate() {
                for &c in &domain[..=x] {
                    let (a, c) = (own[a].max(own[c]), own[a].min(own[c]));
                    let at = a * (a + 1) / 2 + c;
                    seen[at / 64] |= 1 << (at % 64);
                }
            }
        };
        for &px in pxs {
            let pb = &rg.pairs[px];
            mark(&pb.da);
            mark(&pb.db);
        }
        seen.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// `virtuals`: the union of the pairs' virtuals
    /// ([`GroupOrbitals::virtuals`]); the couple map covers them only.
    fn of(rg: &Ragged, pxs: &[usize], virtuals: &[usize], nv: usize) -> Self {
        let n_own = virtuals.len();
        let mut own = vec![usize::MAX; nv];
        for (k, &a) in virtuals.iter().enumerate() {
            own[a] = k;
        }
        let mut row = vec![u32::MAX; n_own * n_own];
        let mut list = Vec::new();
        let mut rows_of = |domain: &[usize]| -> Vec<u32> {
            let n = domain.len();
            (0..n * n)
                .map(|ac| {
                    let (a, c) = (domain[ac / n], domain[ac % n]);
                    let (a, c) = (a.max(c), a.min(c));
                    let at = own[a] * n_own + own[c];
                    if row[at] == u32::MAX {
                        row[at] = list.len() as u32;
                        list.push((a, c));
                    }
                    row[at]
                })
                .collect()
        };
        let pairs = pxs
            .iter()
            .map(|&px| {
                let pb = &rg.pairs[px];
                let rows_b = (pb.db != pb.da).then(|| rows_of(&pb.db));
                (rows_of(&pb.da), rows_b)
            })
            .collect();
        Couples { list, pairs }
    }
}

/// The stored pairs of `rg` grouped by aux domain: (aux shells, pair slots).
fn pair_fit_groups(
    mol: &Molecule,
    dfbs: &PreparedBasis,
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    dcfg: &DirectConfig,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let occ_xyz = rows_as_points(spaces.occ_centers.view());
    let aux_dom = aux_shell_domains(mol, dfbs, &occ_xyz, dcfg.aux_radius_bohr);
    let unique: Vec<(usize, usize)> = rg.pairs.iter().map(|pb| (pb.i, pb.j)).collect();
    group_by_domain(pair_domains(&unique, &aux_dom))
}

/// The orbitals the fit of one aux-domain group transforms: the group's
/// occupieds (only `with_occupied`) and the virtuals of its pairs.
struct GroupOrbitals {
    occupied: Vec<usize>,
    virtuals: Vec<usize>,
}

impl GroupOrbitals {
    fn of(rg: &Ragged, pxs: &[usize], with_occupied: bool) -> Self {
        let virtuals = sorted_union(pxs.iter().map(|&px| {
            let pb = &rg.pairs[px];
            pb.da
                .iter()
                .copied()
                .chain(pb.db.iter().copied())
                .collect::<Vec<_>>()
        }));
        let occupied = match with_occupied {
            true => sorted_union(pxs.iter().map(|&px| {
                let pb = &rg.pairs[px];
                [pb.i, pb.j]
            })),
            false => Vec::new(),
        };
        Self { occupied, virtuals }
    }

    /// Their AO coefficients, occupieds first.
    fn coefficients(&self, spaces: &LocalizedSpaces) -> Array2<f64> {
        ndarray::concatenate![
            Axis(1),
            spaces.c_locc.select(Axis(1), &self.occupied),
            spaces.c_vloc.select(Axis(1), &self.virtuals)
        ]
    }
}

/// What the fit of one group holds while it runs: `(fixed, slab)`, the planes
/// whose size is given and the smallest integral slab (one aux shell). The
/// stored factor is not in it.
fn group_fit_bytes(
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    (dsh, pxs): &(Vec<usize>, Vec<usize>),
    (dcfg, blocks): (&DirectConfig, FitBlocks),
) -> (usize, usize) {
    let dims_df = dfbs.shell_dims();
    let d: usize = dsh.iter().map(|&sh| dims_df[sh]).sum();
    let shell = dsh.iter().map(|&sh| dims_df[sh]).max().unwrap_or(0);
    let orbitals = GroupOrbitals::of(rg, pxs, blocks.with_occupied());
    let (_, v_supp) = without_tails(obs, &orbitals.coefficients(spaces), dcfg);
    let v_shells = sorted_union(v_supp.iter().map(|s| s.iter().copied()));
    let nvf = shell_funcs(obs, &v_shells).len();
    let nu = orbitals.occupied.len() + orbitals.virtuals.len();
    let couples = stored_rows(rg, pxs, spaces.nv, blocks);
    // the couple map of the group's virtuals
    let map = 4 * orbitals.virtuals.len().pow(2);
    // (ac|P) of one pair, for its (ij|ab)
    let widest = pxs.iter().map(|&px| rg.pairs[px].da.len()).max();
    let make = match (blocks, widest) {
        (FitBlocks::Ladder, _) | (_, None) => 0,
        (FitBlocks::Doubles, Some(n)) => n * n * (d + 1) + n * d,
        // or (P|ki) of one occupied with (jb|P) and its fit
        (FitBlocks::Singles, Some(n)) => (n * n * (d + 1) + n * d).max((spaces.no + 2 * n) * d),
    };
    // V_DD, its inverse and factor; (pq|P); (P|ac) beside its reordered copy
    let fixed = 3 * d * d + d * nu * nu + d * couples + nvf * nu + make;
    (8 * fixed + map, 8 * shell * nvf * nvf)
}

/// The rows of the half factor of one group.
fn stored_rows(rg: &Ragged, pxs: &[usize], nv: usize, make: FitBlocks) -> usize {
    let virtuals = GroupOrbitals::of(rg, pxs, false).virtuals;
    Couples::count(rg, pxs, &virtuals, nv) + OccupiedVirtualRows::of(rg, pxs, 0, make).list.len()
}

/// What the [`PpFitted`] of `rg` will take, before any integral; `build` counts
/// the blocks `make` of each pair too.
pub fn pp_fitted_bytes(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    dcfg: &DirectConfig,
    make: FitBlocks,
) -> DirectBytes {
    let dims_df = dfbs.shell_dims();
    let mut total = DirectBytes::default();
    let mut blocks = 0usize;
    for group in pair_fit_groups(mol, dfbs, spaces, rg, dcfg) {
        let d: usize = group.0.iter().map(|&sh| dims_df[sh]).sum();
        let (fixed, slab) = group_fit_bytes((obs, dfbs), spaces, rg, &group, (dcfg, make));
        total.build = total.build.max(fixed + slab);
        let half = 8 * stored_rows(rg, &group.1, spaces.nv, make) * d;
        total.stored += half;
        total.movable += half;
        total.largest = total.largest.max(half);
        for &px in &group.1 {
            let pb = &rg.pairs[px];
            let (na, nb) = (pb.da.len(), pb.db.len());
            // the row numbers of `Couples::of`
            let rows = na * na
                + if pb.db == pb.da { 0 } else { nb * nb }
                + if make == FitBlocks::Singles {
                    2 * na
                } else {
                    0
                };
            total.stored += 4 * rows;
            let apply = crate::ladders::pp_apply_bytes(d, na, nb, pb.db == pb.da);
            total.apply = total.apply.max(apply);
            blocks += 8 * make.elems(pb, spaces.no);
        }
    }
    total.build += blocks;
    total.retained = blocks;
    total
}

/// Gathered V_DD for one aux-shell domain, evaluated shell pair by shell
/// pair (no global metric).
fn vdd_for_domain(
    dfbs: &PreparedBasis,
    op: Operator,
    dsh: &[usize],
    d: usize,
) -> Result<Array2<f64>, FerricError> {
    let dims_df = dfbs.shell_dims();
    let mut eng = Engine::new_2center(op, dfbs, DF_ERI_PRECISION)?;
    let mut loc_off = Vec::with_capacity(dsh.len());
    let mut acc = 0usize;
    for &sh in dsh {
        loc_off.push(acc);
        acc += dims_df[sh];
    }
    let mut vdd = Array2::<f64>::zeros((d, d));
    for (bx, &sp) in dsh.iter().enumerate() {
        for (by, &sq) in dsh.iter().enumerate().take(bx + 1) {
            let vals = eng.compute_eri2(dfbs, sp, sq);
            for p in 0..dims_df[sp] {
                for q in 0..dims_df[sq] {
                    let v = vals[p * dims_df[sq] + q];
                    vdd[(loc_off[bx] + p, loc_off[by] + q)] = v;
                    vdd[(loc_off[by] + q, loc_off[bx] + p)] = v;
                }
            }
        }
    }
    Ok(vdd)
}

/// One domain group's `(pq|P)` tensor over the orbitals `c_union` (nao, n):
/// `avv[(pl, u1, u2)]` with `pl` local to `dfuncs`, evaluated slab by slab
/// over the domain's aux shells under the scratch budget share.
#[allow(clippy::too_many_arguments)]
fn avv_for_group(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    c_union: &Array2<f64>,
    dsh: &[usize],
    dcfg: &DirectConfig,
    budget_bytes: usize,
) -> Result<Array3<f64>, FerricError> {
    let nao = obs.nbasis();
    let naux = dfbs.nbasis();
    let dims_obs = obs.shell_dims();
    let offs_obs = obs.shell_offsets();
    let dims_df = dfbs.shell_dims();
    let offs_df = dfbs.shell_offsets();
    let nu = c_union.ncols();
    // the orbitals without their tails, as in the strips
    let (c_union, v_supp) = without_tails(obs, c_union, dcfg);
    let v_shells = sorted_union(v_supp.iter().map(|s| s.iter().copied()));
    let v_funcs = shell_funcs(obs, &v_shells);
    let nvf = v_funcs.len();
    let mut v_pos = vec![usize::MAX; nao];
    for (k, &f) in v_funcs.iter().enumerate() {
        v_pos[f] = k;
    }
    let mut c_v = Array2::<f64>::zeros((nvf, nu));
    for (ux, supp) in v_supp.iter().enumerate() {
        for &sh in supp {
            for f in 0..dims_obs[sh] {
                let g = offs_obs[sh] + f;
                c_v[(v_pos[g], ux)] = c_union[(g, ux)];
            }
        }
    }
    let dfuncs = shell_funcs(dfbs, dsh);
    let d = dfuncs.len();
    let mut p_loc = vec![usize::MAX; naux];
    for (k, &f) in dfuncs.iter().enumerate() {
        p_loc[f] = k;
    }
    let mut avv = Array3::<f64>::zeros((d, nu, nu));
    let mut eng = Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION)?;
    let per_func = nvf.max(1) * nvf.max(1) * 8;
    let max_funcs = (budget_bytes / per_func).max(1);
    let mut slab_start = 0usize;
    while slab_start < dsh.len() {
        let mut slab_end = slab_start;
        let mut nfuncs = 0usize;
        while slab_end < dsh.len() {
            let add = dims_df[dsh[slab_end]];
            if nfuncs > 0 && nfuncs + add > max_funcs {
                break;
            }
            nfuncs += add;
            slab_end += 1;
        }
        let slab = &dsh[slab_start..slab_end];
        let mut sl_loc = vec![usize::MAX; naux];
        let mut nps = 0usize;
        for &sp in slab {
            for f in 0..dims_df[sp] {
                sl_loc[offs_df[sp] + f] = nps;
                nps += 1;
            }
        }
        let mut t_slab = Array3::<f64>::zeros((nps, nvf, nvf));
        for &sp in slab {
            for (ux, &ua) in v_shells.iter().enumerate() {
                for &ub in &v_shells[..=ux] {
                    if let Some(block) = eng.compute_eri3(obs, dfbs, sp, ua, ub) {
                        let (n1, n2) = (dims_obs[ua], dims_obs[ub]);
                        for p in 0..dims_df[sp] {
                            let pl = sl_loc[offs_df[sp] + p];
                            for fa in 0..n1 {
                                let ga = offs_obs[ua] + fa;
                                for fb in 0..n2 {
                                    let gb = offs_obs[ub] + fb;
                                    let val = block[(p * n1 + fa) * n2 + fb];
                                    t_slab[(pl, v_pos[ga], v_pos[gb])] = val;
                                    t_slab[(pl, v_pos[gb], v_pos[ga])] = val;
                                }
                            }
                        }
                    }
                }
            }
            for f in 0..dims_df[sp] {
                let gp = offs_df[sp] + f;
                let tv = t_slab.index_axis(Axis(0), sl_loc[gp]);
                let m = c_v.t().dot(&tv).dot(&c_v); // (nu, nu)
                avv.index_axis_mut(Axis(0), p_loc[gp]).assign(&m);
            }
        }
        slab_start = slab_end;
    }
    Ok(avv)
}

/// Assemble the FITTED pp-ladder factors for every pair of an
/// already-assembled ragged system (pattern-derived Da/Db), grouped by
/// pair aux domain exactly like stage 5 of
/// [`assemble_ragged_direct_local`]. See [`PpFitted`] for the license.
///
/// The domain of a pair is cut sharply at the radius, so the LinLCCD energy has a step
/// where an atom crosses it: 2.7e-8 Ha for a carbon of n-hexane (6-31G, ε = 1e-3, at 9.5
/// Bohr).
pub fn assemble_pp_fitted_direct(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    dcfg: &DirectConfig,
) -> Result<PpFitted, FerricError> {
    let system = (mol, obs, dfbs, op);
    assemble_pp_fitted_direct_at(system, spaces, rg, (dcfg, PpPlace::MEMORY))
}

/// [`assemble_pp_fitted_direct`] with the half factors at `place`.
///
/// # Errors
///
/// A fit that fails, or a write to scratch disk.
pub fn assemble_pp_fitted_direct_at(
    system: (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    under: (&DirectConfig, PpPlace),
) -> Result<PpFitted, FerricError> {
    Ok(fit_pair_groups(system, spaces, rg, under, FitBlocks::Ladder, |_| ())?.1)
}

/// The blocks of one pair on its virtual domain that the local CCD intermediates
/// need beside its amplitudes, fitted in the pair's aux domain.
#[derive(Debug, Clone)]
pub struct CcdPairFitted {
    /// `(ia|jb)` over all of the domain, on and off the amplitude pattern.
    pub v: Array2<f64>,
    /// `(ij|ab)`.
    pub j: Array2<f64>,
}

/// [`assemble_pp_fitted_direct`] with each pair's `(ia|jb)` and `(ij|ab)` from the
/// same fit. As the aux radius grows and `ao_tail` goes to zero all three go to
/// the global RI values.
pub fn assemble_ccd_fitted_direct(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    dcfg: &DirectConfig,
) -> Result<(Vec<CcdPairFitted>, PpFitted), FerricError> {
    let system = (mol, obs, dfbs, op);
    assemble_ccd_fitted_direct_at(system, spaces, rg, (dcfg, PpPlace::MEMORY))
}

/// [`assemble_ccd_fitted_direct`] with the half factors at `place`.
///
/// # Errors
///
/// As [`assemble_pp_fitted_direct_at`].
pub fn assemble_ccd_fitted_direct_at(
    system: (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    under: (&DirectConfig, PpPlace),
) -> Result<(Vec<CcdPairFitted>, PpFitted), FerricError> {
    fit_pair_groups(system, spaces, rg, under, FitBlocks::Doubles, |f| {
        f.doubles()
    })
}

/// `(P|ik)` over the global aux basis and the column of each `(i, k)`
/// ([`boo_direct`]).
pub type OccupiedFactor<'a> = (&'a Array2<f64>, &'a [usize]);

/// [`assemble_ccd_fitted_direct_at`] with what the singles of local CCSD-type
/// methods need: the half factors hold `B_ia` of each pair's occupieds too, and
/// each pair has its `(ki|jb)` for every `k` whose `(P|ki)` is in `occupied`.
///
/// # Errors
///
/// As [`assemble_pp_fitted_direct_at`].
pub fn assemble_ccsd_fitted_direct_at(
    system: (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    under: (&DirectConfig, PpPlace),
    occupied: OccupiedFactor<'_>,
) -> Result<(Vec<(CcdPairFitted, InternalBlocks)>, PpFitted), FerricError> {
    fit_pair_groups(system, spaces, rg, under, FitBlocks::Singles, |f| {
        (f.doubles(), f.internal(occupied))
    })
}

/// What one pair's fit is made from: the group's `(pq|P)` and `V_DD⁻¹`.
struct PairFit<'a> {
    pair: &'a PairBlock,
    /// `(P, p, q)`, `p` and `q` over the group's occupieds, then its virtuals.
    pqp: &'a Array3<f64>,
    v_inverse: &'a Array2<f64>,
    /// The aux functions of the domain.
    functions: &'a [usize],
    /// Column of each occupied and each virtual in `pqp`.
    occupied: &'a [usize],
    virtuals: &'a [usize],
}

impl PairFit<'_> {
    /// `(ia|jb)` and `(ij|ab)` on the pair's domain.
    fn doubles(&self) -> CcdPairFitted {
        let (da, i, j) = (&self.pair.da, self.pair.i, self.pair.j);
        let of_j = self.v_inverse.dot(&self.occupied_rows(j, da).t());
        let v = self.occupied_rows(i, da).dot(&of_j);
        let occupied = self.occupied_pair(i, j);
        let joined = (self.virtual_rows(da)).dot(&self.v_inverse.dot(&occupied));
        let n = da.len();
        let coulomb = Array2::from_shape_fn((n, n), |(a, b)| joined[a * n + b]);
        CcdPairFitted { v, j: coulomb }
    }

    /// `(ki|jb)` and `(kj|ib)` for all `k`, zero where `columns` has none.
    fn internal(&self, (boo, columns): OccupiedFactor<'_>) -> InternalBlocks {
        let (da, i, j) = (&self.pair.da, self.pair.i, self.pair.j);
        let no = columns.len().isqrt();
        let block = |i: usize, j: usize| {
            let of_k = Array2::from_shape_fn((no, self.functions.len()), |(k, p)| {
                let column = columns[k * no + i];
                match column == usize::MAX {
                    true => 0.0,
                    false => boo[(self.functions[p], column)],
                }
            });
            of_k.dot(&self.v_inverse.dot(&self.occupied_rows(j, da).t()))
        };
        InternalBlocks {
            ij: block(i, j),
            ji: match i == j {
                true => Array2::zeros((0, 0)),
                false => block(j, i),
            },
        }
    }

    /// `(ac|P)`, rows `(a, c)` over `idx²`.
    fn virtual_rows(&self, idx: &[usize]) -> Array2<f64> {
        let (n, d) = (idx.len(), self.v_inverse.nrows());
        Array2::from_shape_fn((n * n, d), |(ac, r)| {
            let (a, c) = (idx[ac / n], idx[ac % n]);
            self.pqp[(r, self.virtuals[a], self.virtuals[c])]
        })
    }

    /// `(ia|P)`, rows `a` over `idx`.
    fn occupied_rows(&self, i: usize, idx: &[usize]) -> Array2<f64> {
        let d = self.v_inverse.nrows();
        Array2::from_shape_fn((idx.len(), d), |(a, r)| {
            self.pqp[(r, self.occupied[i], self.virtuals[idx[a]])]
        })
    }

    /// `(ij|P)`.
    fn occupied_pair(&self, i: usize, j: usize) -> ndarray::Array1<f64> {
        let (p, q) = (self.occupied[i], self.occupied[j]);
        self.pqp.slice(ndarray::s![.., p, q]).to_owned()
    }
}

/// `B = L⁻¹ (P|pq)`, `(rows, d)`, with `V_DD = L Lᵀ`; `rows` are columns
/// `(p, q)` of `pqp`.
fn half_factor(
    vdd: &Array2<f64>,
    pqp: &Array3<f64>,
    rows: &[(usize, usize)],
) -> Result<Array2<f64>, ndarray_linalg::error::LinalgError> {
    use ndarray_linalg::{Cholesky, Diag, SolveTriangularInto, UPLO};
    let l = vdd.cholesky(UPLO::Lower)?;
    let three = Array2::from_shape_fn((vdd.nrows(), rows.len()), |(r, k)| {
        let (p, q) = rows[k];
        pqp[(r, p, q)]
    });
    let half = l.solve_triangular_into(UPLO::Lower, Diag::NonUnit, three)?;
    Ok(half.t().as_standard_layout().into_owned())
}

/// The [`PpFitted`] of `rg` and `make` of every stored pair, the pairs grouped
/// by aux domain; `blocks` says what `make` needs.
fn fit_pair_groups<T: Send>(
    (mol, obs, dfbs, op): (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    (dcfg, place): (&DirectConfig, PpPlace),
    blocks: FitBlocks,
    make: impl Fn(PairFit<'_>) -> T + Sync,
) -> Result<(Vec<T>, PpFitted), FerricError> {
    let _timing = ferric_core::timing::Stage::scope("local direct: pair fits");
    use ndarray_linalg::InverseC;
    let group_list = pair_fit_groups(mol, dfbs, spaces, rg, dcfg);
    // surface construction errors serially
    Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION)?;
    // as many groups at once as the scratch budget holds, each with an equal
    // share of what is left for its integral slab
    const WHAT: &str = "local pair fits";
    let (fixed, slab) = group_list
        .iter()
        .map(|g| group_fit_bytes((obs, dfbs), spaces, rg, g, (dcfg, blocks)))
        .fold((0, 0), |m, g| (m.0.max(g.0), m.1.max(g.1)));
    let width = WorkerWidth::beside(fixed + slab, 0, dcfg.scratch_budget_bytes);
    let n_workers = width.live_workers(WHAT, group_list.len());
    let budget_share = (dcfg.scratch_budget_bytes / n_workers)
        .saturating_sub(fixed)
        .max(1);
    // (couples, d) of each group: the shape of its B
    let dims_df = dfbs.shell_dims();
    let dims: Vec<(usize, usize)> = group_list
        .iter()
        .map(|(dsh, pxs)| {
            let rows = stored_rows(rg, pxs, spaces.nv, blocks);
            (rows, dsh.iter().map(|&sh| dims_df[sh]).sum())
        })
        .collect();
    let lens: Vec<usize> = dims.iter().map(|&(c, d)| c * d).collect();
    let store = match place.tier {
        Tier::Memory => None,
        tier => Some(Mutex::new(RaggedStore::new(&lens, 1, PP_FACTORS, tier)?)),
    };
    type Group<T> = (Array2<f64>, Vec<(usize, T, PpPair)>);
    let one_group = |group: usize, (dsh, pxs): &(Vec<usize>, Vec<usize>)| {
        let (i0, j0) = (rg.pairs[pxs[0]].i, rg.pairs[pxs[0]].j);
        let failed = |what: &str, e: ndarray_linalg::error::LinalgError| {
            FerricError::General(format!(
                "local pair fit: V_DD {what} (group of pair ({i0},{j0})): {e}"
            ))
        };
        let dfuncs = shell_funcs(dfbs, dsh);
        let d = dfuncs.len();
        if d == 0 {
            return Err(FerricError::General(format!(
                "local pair fit: empty aux domain for pair ({i0},{j0}) at radius {} Bohr",
                dcfg.aux_radius_bohr
            )));
        }
        let vdd = vdd_for_domain(dfbs, op, dsh, d)?;
        let vdd_inv = vdd.invc().map_err(|e| failed("Cholesky inverse", e))?;
        let of_group = GroupOrbitals::of(rg, pxs, blocks.with_occupied());
        let (occupied, uvirt) = (&of_group.occupied, &of_group.virtuals);
        let mut occupied_column = vec![usize::MAX; spaces.no];
        for (k, &i) in occupied.iter().enumerate() {
            occupied_column[i] = k;
        }
        let mut virtual_column = vec![usize::MAX; spaces.nv];
        for (k, &a) in uvirt.iter().enumerate() {
            virtual_column[a] = occupied.len() + k;
        }
        let orbitals = of_group.coefficients(spaces);
        let pqp = avv_for_group(obs, dfbs, op, &orbitals, dsh, dcfg, budget_share)?;
        let couples = Couples::of(rg, pxs, uvirt, spaces.nv);
        let ov = OccupiedVirtualRows::of(rg, pxs, couples.list.len(), blocks);
        let virtuals = (couples.list.iter()).map(|&(a, c)| (virtual_column[a], virtual_column[c]));
        let mixed = (ov.list.iter()).map(|&(i, a)| (occupied_column[i], virtual_column[a]));
        let rows: Vec<(usize, usize)> = virtuals.chain(mixed).collect();
        let mut half = half_factor(&vdd, &pqp, &rows).map_err(|e| failed("half factor", e))?;
        if let Some(store) = &store {
            let values = half
                .as_slice()
                .ok_or_else(|| FerricError::General(format!("{PP_FACTORS}: not contiguous")))?;
            store
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .write_row(group, values)?;
            half = Array2::zeros((0, 0));
        }
        let out = pxs
            .iter()
            .zip(couples.pairs)
            .zip(ov.pairs)
            .map(|((&px, (rows_a, rows_b)), rows_ov)| {
                let made = make(PairFit {
                    pair: &rg.pairs[px],
                    pqp: &pqp,
                    v_inverse: &vdd_inv,
                    functions: &dfuncs,
                    occupied: &occupied_column,
                    virtuals: &virtual_column,
                });
                let pair = PpPair {
                    group,
                    rows_a,
                    rows_b,
                    rows_ov,
                };
                (px, made, pair)
            })
            .collect();
        Ok((half, out))
    };
    let mut group_out: Vec<Option<Result<Group<T>, FerricError>>> =
        group_list.iter().map(|_| None).collect();
    let jobs: Vec<_> = group_out.iter_mut().zip(&group_list).enumerate().collect();
    width.for_each_tile(WHAT, jobs, |(group, (out, g))| {
        *out = Some(one_group(group, g));
    });
    let mut halves = Vec::with_capacity(group_out.len());
    let mut slots: Vec<Option<(T, PpPair)>> = (0..rg.pairs.len()).map(|_| None).collect();
    for r in group_out {
        let (half, out) = r.expect("every group was run")?;
        halves.push(half);
        for (px, made, pair) in out {
            slots[px] = Some((made, pair));
        }
    }
    let mut made = Vec::with_capacity(slots.len());
    let mut pairs = Vec::with_capacity(slots.len());
    for (px, slot) in slots.into_iter().enumerate() {
        let (m, pair) = slot.ok_or_else(|| {
            FerricError::General(format!("local pair fit: pair slot {px} never filled"))
        })?;
        made.push(m);
        pairs.push(pair);
    }
    let half = match store {
        None => HalfFactors::Memory(halves),
        Some(store) => {
            let mut store = store.into_inner().unwrap_or_else(PoisonError::into_inner);
            store.finish_writes()?;
            let panels = row_panels(lens.iter().copied(), place.panel_elems);
            let largest = panels
                .iter()
                .map(|&(g0, g1)| lens[g0..g1].iter().sum())
                .max()
                .unwrap_or(0);
            HalfFactors::Disk {
                store: Box::new(store),
                panels,
                largest,
            }
        }
    };
    let pp = PpFitted { half, dims, pairs };
    Ok((made, pp))
}

/// [`amplitude_lmp2_direct`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// `op` is the correlation operator (the system's Coulomb operator
/// unless the caller attenuates it).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn amplitude_lmp2_direct_on(
    aux: &PreparedAux<'_>,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
    dcfg: &DirectConfig,
) -> Result<(AmplitudeLmp2Result, DirectStats), FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    amplitude_lmp2_direct(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        op,
        rhf,
        cfg,
        dcfg,
    )
}

/// Integral-direct amplitude-threshold LMP2 driver — the direct-path
/// sibling of [`crate::lmp2_amplitude::amplitude_lmp2`]. `cfg.fit_radius_bohr`
/// and `cfg.aux_tail_frac` are ignored (the direct path's locality lives in
/// `dcfg`); everything else means the same thing.
///
/// `cfg.compute_reference` (default false) opts in to the canonical
/// `ri_mp2` reference, which DOES form the global `(naux, no·nv)` tensor
/// this path otherwise never builds — leave it off for a reduced-cost run.
#[allow(clippy::too_many_arguments)]
pub fn amplitude_lmp2_direct(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &ferric_core::basis::BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
    dcfg: &DirectConfig,
) -> Result<(AmplitudeLmp2Result, DirectStats), FerricError> {
    check_direct_request(rhf, cfg)?;
    mem_trace("entry", &[]);
    // Under a rank stripe every rank localizes and builds its strips from
    // rank 0's reference, bit for bit (the one shared-reference hand-off of
    // the distributed correlated stages).
    let shared;
    let rhf = match dcfg.mpi.filter(|c| c.reduces()) {
        Some(c) => {
            shared = crate::mpi_rimp2::share_reference(&c, rhf);
            &shared
        }
        None => rhf,
    };
    agree_on_stripe(
        dcfg,
        "the early memory check",
        crate::lmp2_amplitude::lmp2_memory_check(
            (mol, dfbs, rhf),
            cfg,
            crate::lmp2_amplitude::LocalMp2Memory::direct(cfg.eps),
        ),
    )?;
    // The virtual space is built on each rank alone and can fail on one
    // (its full-space check is an environment read per process), while the
    // strip build that follows is collective: agreed first.
    let (mut vvhv, t_spaces_s, report) = agree_on_stripe(
        dcfg,
        "the virtual space",
        checked_vvhv_with(mol, obs, obs_bs, rhf, "lmp2_direct", &cfg.virtual_space),
    )?;
    // Every rank takes rank 0's orbitals: a last-bit difference between ranks
    // can move a centroid across a curve cell and so relabel the virtuals.
    if let Some(c) = dcfg.mpi.filter(|c| c.size > 1) {
        let flat = vvhv.c_vloc.as_slice_mut();
        c.broadcast_from_root(flat.expect("sorted virtuals are row-major"));
    }
    mem_trace("vvhv", &[]);
    let (mut r, st) =
        amplitude_lmp2_direct_with_virtuals(mol, obs, dfbs, op, rhf, cfg, dcfg, &vvhv)?;
    r.timings.t_spaces_s = t_spaces_s;
    r.virtual_space = report;
    eprintln!("lmp2_direct: {}", r.virtual_space.log_line(&r.timings));
    Ok((r, st))
}

/// What the direct path refuses before any work: a reference that is not
/// Hartree-Fock, and the mask certificate ([`crate::lmp2_mask_certificate`]),
/// which needs the integrals on the near set and the RI Gram of the global
/// 3-index tensor this path never forms, and would not see the error its
/// locality maps make in the integrals.
fn check_direct_request(rhf: &ScfResult, cfg: &AmplitudeLmp2Config) -> Result<(), FerricError> {
    crate::lmp2_amplitude::require_hf_reference(rhf, "lmp2_direct")?;
    cfg.cutoff().validate("amplitude LMP2")?;
    if cfg.mask_certificate {
        return Err(FerricError::General(
            "lmp2_direct: mask_certificate is available on the in-core local MP2 only: it \
             needs the global 3-index tensor this path never forms, and it would not bound \
             the error of the integral-direct locality maps"
                .into(),
        ));
    }
    Ok(())
}

/// [`amplitude_lmp2_direct`] with a caller-supplied virtual space (the
/// mutation-test entry point, mirroring the global path).
#[allow(clippy::too_many_arguments)]
pub fn amplitude_lmp2_direct_with_virtuals(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
    dcfg: &DirectConfig,
    vvhv: &VvHv,
) -> Result<(AmplitudeLmp2Result, DirectStats), FerricError> {
    check_direct_request(rhf, cfg)?;
    let t0 = Instant::now();
    // Rank-local (each rank localizes alone) before the strip build's
    // collectives: agreed first.
    let spaces = agree_on_stripe(
        dcfg,
        "the localized spaces",
        localized_spaces_lambda(mol, obs, rhf, cfg.frozen_core, vvhv, cfg.lambda_boys_spec()),
    )?;
    let t_loc_s = t0.elapsed().as_secs_f64();
    mem_trace("localized", &[]);
    let (no, nv) = (spaces.no, spaces.nv);
    let budget_bytes = ferric_mo::mo_stream::eri3_budget_bytes(cfg.eri3_budget_bytes);
    let (rg, n_pairs_gated, mut dstats) = assemble_gated(
        mol,
        obs,
        dfbs,
        op,
        &spaces,
        cfg.cutoff(),
        1.0,
        cfg.pair_gate_cal,
        dcfg,
        AssemblyBudget {
            bytes: budget_bytes,
            gated: true,
            block_ceiling: None,
        },
        cfg.fock_screen,
    )?;
    // The exact solve footprint, now that the blocks exist (the charge gate
    // already bounded it; this is the authority the solve runs under).
    // Under a stripe it is this rank's share: one rank can refuse alone, so
    // the verdict is voted before the solve's first reduction.
    let resident = crate::ragged::solve_least_bytes(&rg, cfg.cg_max_iter);
    let fits = if injected(FailPoint::Solve) {
        Err(injected_error(FailPoint::Solve))
    } else if resident > budget_bytes {
        let est = DirectMemoryEstimate {
            pair_block_bytes: rg.heap_bytes(),
            pcg_vector_bytes: crate::ragged::amplitude_vector_bytes(&rg),
            pcg_vectors: crate::ragged::pcg_least_vectors(rg.share.is_some()),
            matvec_worker_bytes: crate::pair_product::worker_bytes(&rg),
            exact: true,
            ..dstats.memory
        };
        Err(memory_refusal(
            &est,
            budget_bytes,
            "refused before the solve",
        ))
    } else {
        Ok(())
    };
    let t_assembly_s = t0.elapsed().as_secs_f64();
    dstats.t_loc_s = t_loc_s;

    // The optional canonical RI-MP2 reference runs on each rank alone (no
    // collective) before the solve's first reduction, so its outcome is
    // settled in the solve's memory vote with the memory check.
    let t0 = Instant::now();
    let e_ref = if cfg.compute_reference {
        ri_mp2(
            mol,
            obs,
            dfbs,
            op,
            rhf,
            &RiMp2Config {
                frozen_core: cfg.frozen_core,
                memory_budget_bytes: cfg.eri3_budget_bytes,
                ..Default::default()
            },
        )
        .map(|r| r.mp2_corr)
    } else {
        Ok(f64::NAN)
    };
    let t_reference_s = if cfg.compute_reference {
        t0.elapsed().as_secs_f64()
    } else {
        0.0
    };
    let e_ref = agree_on_stripe(
        dcfg,
        "the solve's memory check and the reference",
        fits.and(e_ref),
    )?;

    mem_trace(
        "pre-solve",
        &[
            ("ragged", rg.heap_bytes()),
            (
                "pcg_vectors",
                dstats.memory.pcg_vectors * crate::ragged::amplitude_vector_bytes(&rg),
            ),
        ],
    );
    let t0 = Instant::now();
    let mut r = solve_and_count(
        &rg,
        &spaces.f_oo,
        &spaces.f_vv,
        rhf.energy,
        cfg,
        vvhv,
        no,
        nv,
        "lmp2_direct",
    )?;
    mem_trace("solved", &[]);
    r.e_corr_canonical_ri = e_ref;
    r.n_pairs_gated = n_pairs_gated;
    r.aux_dom_mean = dstats.strip_rows_mean;
    r.aux_dom_max = dstats.strip_rows_max;
    r.lambda_boys = spaces.lambda_boys;
    r.timings = StageTimings {
        t_spaces_s: 0.0,
        t_loc_s,
        t_assembly_s,
        t_solve_s: t0.elapsed().as_secs_f64(),
        t_reference_s,
    };
    Ok((r, dstats))
}

#[cfg(test)]
mod stage_b_tests {
    use super::*;
    use crate::lmp2_amplitude::checked_vvhv;
    use crate::lmp2_amplitude::localized_spaces;
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    /// The metric pair set as a BTreeSet over every occupied: the oracle of the
    /// bitmap version.
    fn metric_need_oracle(rows: &[Vec<usize>], domains: &[Vec<usize>]) -> Vec<(usize, usize)> {
        let mut need = std::collections::BTreeSet::new();
        for (rows, domain) in rows.iter().zip(domains) {
            for &p in rows {
                need.extend(domain.iter().map(|&q| (p.max(q), p.min(q))));
            }
        }
        need.into_iter().collect()
    }

    /// Every other shell of each list.
    fn every_other(lists: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let half = |l: &Vec<usize>| l.iter().copied().step_by(2).collect();
        lists.iter().map(half).collect()
    }

    /// B2 anchor: the bitmap pair list is exactly the BTreeSet oracle's
    /// (same pairs, same order, so the same `n_metric_shell_pairs` and the
    /// same evaluation order) on overlapping random sorted domains, with
    /// diagonal and boundary shells present.
    #[test]
    fn metric_bitmap_matches_btreeset_oracle() {
        let nsh = 37;
        let mut seed = 11u64;
        let mut rnd = |m: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % m
        };
        let aux_ext: Vec<Vec<usize>> = (0..9)
            .map(|_| {
                let lo = rnd(nsh);
                let len = 1 + rnd(nsh - lo);
                let mut v: Vec<usize> = (lo..lo + len).filter(|_| rnd(4) > 0).collect();
                v.push(nsh - 1);
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        let domains = every_other(&aux_ext);
        let want = metric_need_oracle(&aux_ext, &domains);
        assert_eq!(metric_need_pairs((&aux_ext, &domains), nsh).to_vec(), want);
        assert!(want.iter().any(|&(p, q)| p == q) && want.len() > 50);
    }

    /// The pre-B4 slab fill: every `u_shells²` pair re-tested per aux shell,
    /// in loop order (the Stage-A loop) — the oracle of the sorted list.
    #[allow(clippy::too_many_arguments)]
    fn fill_slab_unsorted_oracle(
        ctx: &BatchCtx<'_>,
        ax: &BatchAxes,
        _pairs: &[NeedPair],
        eng: &mut Engine,
        slab: &[usize],
        p_local: &[usize],
        t_slab: &mut Array3<f64>,
        _tm: &mut BatchTimers,
    ) -> (u64, u64) {
        let (obs, dfbs) = (ctx.obs, ctx.dfbs);
        let (dims_obs, offs_obs) = (obs.shell_dims(), obs.shell_offsets());
        let (dims_df, offs_df) = (dfbs.shell_dims(), dfbs.shell_offsets());
        let (mut n_triples, mut n_skipped) = (0u64, 0u64);
        for &sp in slab {
            for (ux, &ua) in ax.u_shells.iter().enumerate() {
                for &ub in &ax.u_shells[..=ux] {
                    let need_ab = ax.in_s[ua] && ax.in_n[ub];
                    let need_ba = ax.in_s[ub] && ax.in_n[ua];
                    if !(need_ab || need_ba) {
                        continue;
                    }
                    if let Some((q, qp_shell)) = ctx.qpair {
                        if qp_shell[sp] * q[(ua, ub)] < ctx.schwarz_skip {
                            n_skipped += 1;
                            continue;
                        }
                    }
                    n_triples += 1;
                    let Some(block) = eng.compute_eri3(obs, dfbs, sp, ua, ub) else {
                        continue;
                    };
                    let (n1, n2) = (dims_obs[ua], dims_obs[ub]);
                    for p in 0..dims_df[sp] {
                        let pl = p_local[offs_df[sp] + p];
                        for fa in 0..n1 {
                            let ga = offs_obs[ua] + fa;
                            for fb in 0..n2 {
                                let gb = offs_obs[ub] + fb;
                                let val = block[(p * n1 + fa) * n2 + fb];
                                if need_ab {
                                    t_slab[(pl, ax.s_pos[ga], ax.n_pos[gb])] = val;
                                }
                                if need_ba {
                                    t_slab[(pl, ax.s_pos[gb], ax.n_pos[ga])] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
        (n_triples, n_skipped)
    }

    struct AuxCase {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        spaces: LocalizedSpaces,
    }

    fn aux_case(nc: usize) -> AuxCase {
        let mol = Molecule::load_xyz(&format!(
            "{}/../../testdata/molecules/alkane_{nc}.xyz",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let obs_bs = ferric_core::basis::bundled("6-31g").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let cfg = RhfConfig::default().with_energy_conv(1e-10);
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            Operator::coulomb(),
            &bounds,
            &cfg,
        )
        .unwrap();
        let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "test").unwrap();
        let spaces = localized_spaces(&mol, &obs, &rhf, nc, &vvhv).unwrap();
        AuxCase {
            mol,
            obs,
            dfbs,
            spaces,
        }
    }

    fn aux_strips(
        c: &AuxCase,
        op: Operator,
        cal: f64,
        dcfg: &DirectConfig,
    ) -> (Vec<Strip>, DirectStats) {
        let mut st = DirectStats::default();
        let pre = strips_and_metric(
            &c.mol,
            &c.obs,
            &c.dfbs,
            op,
            &c.spaces,
            Cutoff::from(1e-4),
            Some(cal),
            dcfg,
            ungated_budget(None),
            &mut st,
        )
        .unwrap();
        (pre.strips, st)
    }

    fn production(pass: Eri3Pass, batch_merge: usize) -> DirectConfig {
        DirectConfig {
            aux_radius_bohr: 10.0,
            virt_radius_bohr: Some(12.0),
            ao_tail: 1e-3,
            schwarz_skip: 1e-5,
            batch_merge,
            eri3_pass: pass,
            smooth_maps: false,
            ..Default::default()
        }
    }

    /// Largest strip-element difference over the largest element.
    fn strip_rel_diff(a: &[Strip], b: &[Strip]) -> f64 {
        let (mut d, mut m) = (0f64, 0f64);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_eq!((&x.rows, &x.cols), (&y.rows, &y.cols));
            for (u, v) in x.values().iter().zip(y.values().iter()) {
                d = d.max((u - v).abs());
                m = m.max(u.abs());
            }
        }
        d / m
    }

    /// Independent construction: the aux-major strips equal the batch pass's
    /// element by element, at production maps, for both operators and both
    /// sizes, while evaluating strictly fewer triples than merged batches.
    #[test]
    fn aux_major_strips_match_batches() {
        for nc in [4, 8] {
            let c = aux_case(nc);
            for (op, cal) in [(Operator::coulomb(), 0.7), (Operator::erfc(1.0), 0.02)] {
                let (a, sa) = aux_strips(&c, op, cal, &production(Eri3Pass::AuxMajor, 1));
                let (b, sb) = aux_strips(&c, op, cal, &production(Eri3Pass::Batches, 4));
                let rel = strip_rel_diff(&a, &b);
                eprintln!(
                    "C{nc} {:?}: rel {rel:.2e}, triples aux {} batches {}",
                    op.kind, sa.n_eri3_shell_triples, sb.n_eri3_shell_triples
                );
                assert!(rel <= 1e-13, "C{nc} strips differ: {rel:e}");
                assert!(sa.n_eri3_shell_triples < sb.n_eri3_shell_triples);
                // a slab per shell, and a task for the shells of one atom
                assert!(3 * sa.n_batches < sa.n_eri3_slabs);
            }
        }
    }

    /// The results depend on neither the thread count nor the budget: both set
    /// concurrency only, so the strips are bitwise equal. A budget of one byte
    /// must drop to one task at a time; an ample one must not.
    #[test]
    fn aux_major_strips_ignore_threads_and_budget() {
        let c = aux_case(4);
        let op = Operator::coulomb();
        let run = |threads: usize, budget: usize| {
            let dcfg = DirectConfig {
                scratch_budget_bytes: budget,
                ..production(Eri3Pass::AuxMajor, 1)
            };
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| aux_strips(&c, op, 0.7, &dcfg))
        };
        let ample = 1usize << 32;
        let (base, st) = run(4, ample);
        assert_eq!(st.aux_major_concurrency, 4);
        assert!(st.aux_major_task_bytes_max > 0 && st.aux_major_coeff_bytes > 0);
        for (threads, budget, want) in [(1, ample, 1), (4, 1, 1), (3, ample, 3)] {
            let (s, st) = run(threads, budget);
            assert_eq!(st.aux_major_concurrency, want);
            assert_eq!(strip_rel_diff(&base, &s), 0.0, "t={threads} b={budget}");
        }
    }

    /// The batch slab is sized with every buffer beside it (PR #716
    /// review): 2 MiB per worker, `nsf = nnf = 64`, 16 occupieds, 64
    /// virtual columns. Triples and `H` alone let 51 functions in and leave
    /// 8,192 B, while one occupied's selected `H` rows over all 51 need
    /// 26,112 B; counted in full, the slab and all its buffers fit.
    #[test]
    fn batch_slab_and_its_buffers_fit_the_worker_budget() {
        let budget = 2usize << 20;
        let d = SlabDims {
            nsf: 64,
            nnf: 64,
            n_occ: 16,
            max_cols: 64,
            naux: 1000,
        };
        let funcs = d.max_funcs(budget);
        assert!(funcs > 1, "the example must block");
        assert!(d.live_bytes(funcs) <= budget);
        assert!(d.live_bytes(funcs + 1) > budget);
        // the triples + H sizing of the earlier code: 51 functions, and the
        // selected rows alone overrun what it left
        let old_row = 8 * d.nnf * (d.nsf + d.n_occ);
        let old = budget / old_row;
        assert_eq!(old, 51);
        assert_eq!(budget - old * old_row, 8192);
        assert_eq!(8 * old * d.nnf, 26_112);
        assert!(d.live_bytes(old) > budget);
    }

    /// The batch pass's strips do not depend on the slab cap beyond rounding:
    /// an ample cap (one slab per batch), the production default, a cap a few
    /// slabs wide and a one-byte cap (one aux shell per slab) give the same
    /// strips, through strictly more slabs as the cap shrinks. Not bitwise:
    /// the virtual GEMM's row count follows the slab, so BLAS blocks the
    /// k-sums differently (measured here: at most a few 1e-16 relative,
    /// printed below); 1e-13 is the aux-major-vs-batches bar of
    /// `aux_major_strips_match_batches`, and a misplaced row or a lost slab
    /// is O(1). The scratch cap bounds the slab cap from above, so a
    /// one-byte scratch cap is a one-byte slab cap too.
    #[test]
    fn batch_strips_ignore_the_slab_cap() {
        let c = aux_case(4);
        let op = Operator::coulomb();
        let run = |slab: usize, scratch: usize| {
            let dcfg = DirectConfig {
                slab_budget_bytes: slab,
                scratch_budget_bytes: scratch,
                ..production(Eri3Pass::Batches, 4)
            };
            aux_strips(&c, op, 0.7, &dcfg)
        };
        let ample = 1usize << 40;
        let (base, s_ample) = run(ample, ample);
        assert_eq!(s_ample.n_eri3_slabs, s_ample.n_batches);
        let few = SLAB_WORKERS * s_ample.eri3_slab_bytes_max / 3;
        let mut prev = s_ample.n_eri3_slabs;
        for (slab, scratch) in [
            (DIRECT_DEFAULT_SLAB_BUDGET_BYTES, ample),
            (few, ample),
            (1, ample),
            (ample, 1),
        ] {
            let (s, st) = run(slab, scratch);
            let rel = strip_rel_diff(&base, &s);
            eprintln!(
                "slab {slab} scratch {scratch}: {} slabs, rel {rel:.2e}",
                st.n_eri3_slabs
            );
            assert!(rel <= 1e-13, "slab {slab} scratch {scratch}: rel {rel:e}");
            assert!(
                st.n_eri3_slabs >= prev,
                "slab {slab}: {} slabs",
                st.n_eri3_slabs
            );
            if slab == few || slab == 1 {
                assert!(
                    st.n_eri3_slabs > prev,
                    "slab {slab}: blocking never engaged"
                );
            }
            prev = st.n_eri3_slabs;
        }
    }

    /// Catches: a slab cap divided by the live worker count, which moved the
    /// strips' last bits between pools. At a cap of two largest slabs the
    /// one-thread share would not block at all and the eight-thread share
    /// would, so the two pools must agree on a blocked partition.
    #[test]
    fn batch_strips_ignore_the_thread_count() {
        let c = aux_case(4);
        let run = |threads: usize, slab: usize| {
            let dcfg = DirectConfig {
                slab_budget_bytes: slab,
                ..production(Eri3Pass::Batches, 1)
            };
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| aux_strips(&c, Operator::coulomb(), 0.7, &dcfg))
        };
        let (_, ample) = run(1, 1usize << 30);
        assert_eq!(ample.n_eri3_slabs, ample.n_batches, "one slab per batch");
        assert!(
            ample.n_batches >= 8,
            "vacuous: eight threads would not share"
        );
        let cap = 2 * ample.eri3_slab_bytes_max;
        let (one, st) = run(1, cap);
        assert!(st.n_eri3_slabs > st.n_batches, "blocking never engaged");
        let (eight, st8) = run(8, cap);
        assert_eq!(st8.n_eri3_slabs, st.n_eri3_slabs);
        assert_eq!(strip_rel_diff(&one, &eight), 0.0);
    }

    /// The node's slab budget is split over the ranks sharing the node: the
    /// launcher's local count when it sets one, every rank otherwise.
    #[test]
    fn slab_budget_splits_over_ranks_on_the_node() {
        assert_eq!(ranks_sharing_node(1, None), 1);
        assert_eq!(ranks_sharing_node(1, Some(4)), 1);
        assert_eq!(ranks_sharing_node(4, None), 4);
        assert_eq!(ranks_sharing_node(4, Some(2)), 2);
        assert_eq!(ranks_sharing_node(4, Some(8)), 4);
        assert_eq!(ranks_sharing_node(4, Some(0)), 1);
        let dcfg = |size: usize| DirectConfig {
            slab_budget_bytes: 1200,
            mpi: Some(ParallelContext::for_rank(0, size)),
            ..DirectConfig::default()
        };
        // one rank, or no context: the whole budget, capped by the scratch
        assert_eq!(batch_slab_cap(&dcfg(1), usize::MAX), 1200);
        assert_eq!(
            batch_slab_cap(
                &DirectConfig {
                    mpi: None,
                    ..dcfg(1)
                },
                500
            ),
            500
        );
        let local = launcher_local_ranks();
        assert_eq!(
            batch_slab_cap(&dcfg(3), usize::MAX),
            1200 / ranks_sharing_node(3, local)
        );
    }

    /// The budget limits the tasks really in flight, not just the number the
    /// pass computes. The ample run must exceed one task, or this test could not
    /// see a limit being ignored.
    #[test]
    fn aux_major_budget_limits_tasks_in_flight() {
        let c = aux_case(4);
        let op = Operator::coulomb();
        let run = |budget: usize| {
            let dcfg = DirectConfig {
                scratch_budget_bytes: budget,
                ..production(Eri3Pass::AuxMajor, 1)
            };
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap()
                .install(|| aux_strips(&c, op, 0.7, &dcfg))
                .1
        };
        let ample = run(1usize << 32);
        assert_eq!(ample.aux_major_concurrency, 4);
        assert!(ample.aux_major_in_flight_peak > 1 && ample.aux_major_in_flight_peak <= 4);
        let one = run(1);
        assert_eq!(one.aux_major_in_flight_peak, 1);
        let two = run(2 * ample.aux_major_task_bytes_max);
        assert_eq!(two.aux_major_concurrency, 2);
        assert!(
            two.aux_major_in_flight_peak <= 2,
            "{}",
            two.aux_major_in_flight_peak
        );
    }

    #[test]
    fn eri3_pass_parser_is_strict() {
        assert_eq!(
            Eri3Pass::parse_config_str("aux-major"),
            Ok(Eri3Pass::AuxMajor)
        );
        assert_eq!(Eri3Pass::parse_config_str("batches"), Ok(Eri3Pass::Batches));
        for bad in ["", "Aux-Major", "aux_major", "auxmajor", "batch", "BATCHES"] {
            assert!(Eri3Pass::parse_config_str(bad).is_err(), "{bad:?}");
        }
        for p in [Eri3Pass::AuxMajor, Eri3Pass::Batches] {
            assert_eq!(Eri3Pass::parse_config_str(p.as_config_str()), Ok(p));
        }
    }

    #[test]
    fn production_is_aux_major_and_resolution_follows_it() {
        let p = DirectConfig::production();
        assert_eq!((p.eri3_pass, p.batch_merge), (Eri3Pass::AuxMajor, 1));
        // The exactness-anchor config is unchanged.
        let d = DirectConfig::default();
        assert_eq!((d.eri3_pass, d.batch_merge), (Eri3Pass::Batches, 1));
        assert_eq!(
            DirectConfig::resolve_pass(None, None),
            Ok((Eri3Pass::AuxMajor, 1))
        );
        assert_eq!(
            DirectConfig::resolve_pass(Some("aux-major"), Some(1)),
            Ok((Eri3Pass::AuxMajor, 1))
        );
        assert_eq!(
            DirectConfig::resolve_pass(Some("batches"), None),
            Ok((Eri3Pass::Batches, DIRECT_DEFAULT_BATCH_MERGE))
        );
        assert_eq!(DIRECT_DEFAULT_BATCH_MERGE, 4);
        assert_eq!(
            DirectConfig::resolve_pass(Some("batches"), Some(2)),
            Ok((Eri3Pass::Batches, 2))
        );
        assert!(DirectConfig::resolve_pass(Some("bogus"), None).is_err());
        assert!(DirectConfig::resolve_pass(Some("batches"), Some(0)).is_err());
    }

    #[test]
    fn resolve_pass_rejects_batch_merge_with_aux_major() {
        for pass in [None, Some("aux-major")] {
            let e = DirectConfig::resolve_pass(pass, Some(4)).unwrap_err();
            assert!(e.contains("eri3_pass = \"batches\""), "{e}");
        }
    }

    #[test]
    fn aux_major_rejects_batch_merge() {
        let c = aux_case(2);
        let mut st = DirectStats::default();
        let r = strips_and_metric(
            &c.mol,
            &c.obs,
            &c.dfbs,
            Operator::coulomb(),
            &c.spaces,
            Cutoff::from(1e-4),
            Some(0.7),
            &production(Eri3Pass::AuxMajor, 2),
            ungated_budget(None),
            &mut st,
        );
        assert!(r.is_err());
    }

    /// Integral-work counters for the aux-major idea (plan stage F0): what the
    /// shipped merged batches evaluate, how many of those triples are distinct,
    /// and what one evaluation per aux shell over the union of its occupieds'
    /// supports would evaluate and transform. Integral-free. The batch row is
    /// the check on the counter: it must reproduce the bench's triples and
    /// transform flops. FERRIC_LMP2_COUNT_SIZES selects the alkanes.
    #[test]
    #[ignore = "counter probe: one SCF per size, minutes"]
    fn aux_major_counter_probe() {
        let sizes = std::env::var("FERRIC_LMP2_COUNT_SIZES").unwrap_or_else(|_| "32,48".into());
        for nc in sizes.split(',').map(|t| t.parse::<usize>().unwrap()) {
            let mol = Molecule::load_xyz(&format!(
                "{}/../../testdata/molecules/alkane_{nc}.xyz",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap();
            let obs_bs = ferric_core::basis::bundled("6-31g").unwrap();
            let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
            let dfbs =
                PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap())
                    .unwrap();
            let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
            let cfg = RhfConfig::default().with_energy_conv(1e-10);
            let rhf = solve_rhf(
                &ParallelContext::default(),
                &mol,
                &obs,
                Operator::coulomb(),
                &bounds,
                &cfg,
            )
            .unwrap();
            let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "probe").unwrap();
            let spaces = localized_spaces(&mol, &obs, &rhf, nc, &vvhv).unwrap();
            let dcfg = DirectConfig {
                aux_radius_bohr: 10.0,
                virt_radius_bohr: Some(12.0),
                ao_tail: 1e-3,
                schwarz_skip: 1e-5,
                batch_merge: 4,
                smooth_maps: false,
                ..Default::default()
            };
            for (name, op, cal) in [
                ("coul", Operator::coulomb(), 0.7),
                ("erfc1", Operator::erfc(1.0), 0.02),
            ] {
                let qpair = schwarz_triple_factors(op, &obs, &dfbs, &spaces, &dcfg)
                    .unwrap()
                    .unwrap();
                for eps in [1e-3, 1e-4] {
                    let maps =
                        build_locality_maps(&mol, &obs, &dfbs, &spaces, eps, Some(cal), &dcfg);
                    count_row(
                        nc,
                        name,
                        eps,
                        &obs,
                        &dfbs,
                        &spaces,
                        &maps,
                        &qpair,
                        dcfg.skip_floor(),
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn count_row(
        nc: usize,
        name: &str,
        eps: f64,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        spaces: &LocalizedSpaces,
        maps: &LocalityMaps,
        qpair: &(Array2<f64>, Vec<f64>),
        skip: f64,
    ) {
        let (q, qp) = qpair;
        let (dobs, ddf) = (obs.shell_dims(), dfbs.shell_dims());
        let (nsh, nshdf) = (obs.nshells(), dfbs.nshells());
        let funcs = |shs: &[usize]| shs.iter().map(|&s| dobs[s]).sum::<usize>() as f64;
        let mark = |shs: &[usize]| {
            let mut v = vec![false; nsh];
            shs.iter().for_each(|&s| v[s] = true);
            v
        };
        let own_n: Vec<Vec<usize>> = maps
            .virt_ext
            .iter()
            .map(|vs| sorted_union(vs.iter().map(|&a| maps.virt_supp[a].iter().copied())))
            .collect();
        let npairs = ferric_integrals::shell_pairs::packed_len(nsh);
        let mut seen = vec![false; npairs * nshdf];
        // triples, integrals, (for each map) in order
        let (mut t_b, mut i_b, mut t_u, mut i_u, mut fl_b) = (0u64, 0f64, 0u64, 0f64, 0f64);
        for (_, is) in &maps.batches {
            let ss = sorted_union(is.iter().map(|&i| maps.occ_supp[i].iter().copied()));
            let nn = sorted_union(is.iter().map(|&i| own_n[i].iter().copied()));
            let ps = sorted_union(is.iter().map(|&i| maps.aux_ext[i].iter().copied()));
            let (ins, inn) = (mark(&ss), mark(&nn));
            let (nsf, nnf) = (funcs(&ss), funcs(&nn));
            for &i in is {
                let rows: usize = maps.aux_ext[i].iter().map(|&p| ddf[p]).sum();
                fl_b += rows as f64 * (2.0 * nsf * nnf + 2.0 * nnf * maps.virt_ext[i].len() as f64);
            }
            for ua in 0..nsh {
                for ub in 0..=ua {
                    if !((ins[ua] && inn[ub]) || (ins[ub] && inn[ua])) {
                        continue;
                    }
                    let id = ferric_integrals::shell_pairs::packed_index(ua, ub);
                    for &sp in &ps {
                        if qp[sp] * q[(ua, ub)] >= skip {
                            let w = (ddf[sp] * dobs[ua] * dobs[ub]) as f64;
                            t_b += 1;
                            i_b += w;
                            if !seen[id * nshdf + sp] {
                                seen[id * nshdf + sp] = true;
                                t_u += 1;
                                i_u += w;
                            }
                        }
                    }
                }
            }
        }
        let (mut t_p, mut i_p, mut fl_p, mut fl_po) = (0u64, 0f64, 0f64, 0f64);
        let (mut mx_s, mut mx_n) = (0f64, 0f64);
        for sp in 0..nshdf {
            let is: Vec<usize> = (0..spaces.no)
                .filter(|&i| maps.aux_ext[i].binary_search(&sp).is_ok())
                .collect();
            if is.is_empty() {
                continue;
            }
            let ss = sorted_union(is.iter().map(|&i| maps.occ_supp[i].iter().copied()));
            let nn = sorted_union(is.iter().map(|&i| own_n[i].iter().copied()));
            let (ins, inn) = (mark(&ss), mark(&nn));
            let (nsf, nnf) = (funcs(&ss), funcs(&nn));
            mx_s = mx_s.max(nsf);
            mx_n = mx_n.max(nnf);
            for &i in &is {
                let nv = maps.virt_ext[i].len() as f64;
                fl_p += ddf[sp] as f64 * (2.0 * nsf * nnf + 2.0 * nnf * nv);
                let (ni, nni) = (funcs(&maps.occ_supp[i]), funcs(&own_n[i]));
                fl_po += ddf[sp] as f64 * (2.0 * ni * nni + 2.0 * nni * nv);
            }
            for ua in 0..nsh {
                for ub in 0..=ua {
                    if ((ins[ua] && inn[ub]) || (ins[ub] && inn[ua]))
                        && qp[sp] * q[(ua, ub)] >= skip
                    {
                        t_p += 1;
                        i_p += (ddf[sp] * dobs[ua] * dobs[ub]) as f64;
                    }
                }
            }
        }
        println!(
            "COUNT c={nc} op={name} eps={eps:.0e} batches={} batch_Mt={:.2} batch_Mi={:.0} uniq_Mt={:.2} \
             uniq_Mi={:.0} pmajor_Mt={:.2} pmajor_Mi={:.0} batch_tG={:.1} pmajor_tG={:.1} pmajor_own_tG={:.1} \
             pmajor_max_nsf={mx_s} pmajor_max_nnf={mx_n}",
            maps.batches.len(),
            t_b as f64 / 1e6,
            i_b / 1e6,
            t_u as f64 / 1e6,
            i_u / 1e6,
            t_p as f64 / 1e6,
            i_p / 1e6,
            fl_b / 1e9,
            fl_p / 1e9,
            fl_po / 1e9,
        );
    }

    /// REGRESSION (2026-11-25, aug-cc-pVDZ n-C12H26 91 mHa below canonical):
    /// the production Schwarz cut must bound what a dropped triple does to
    /// the TRANSFORMED entries, not only its raw value. For every triple the
    /// production factors drop, each function pair's contribution to any
    /// `(P|ia)`, `|(P|μν)|·(|C_μi||C_νa| + |C_νi||C_μa|)` with
    /// function-level (not shell-level) coefficient maxima, must stay below
    /// the skip, and no triple the raw-value cut keeps may be dropped (the
    /// weight's floor at 1). A cut on `|(P|μν)|` alone fails the first
    /// wherever |C| > 1
    /// (mutation: drop the coefficient weight in `schwarz_triple_factors`).
    /// n-C4H10 / aug-cc-pVDZ keeps it CI-sized (water is too compact: the
    /// cut drops nothing there); its diffuse virtuals have max |C| ~ 69.
    #[test]
    fn schwarz_cut_bounds_the_transformed_entries() {
        let mol = Molecule::load_xyz(&format!(
            "{}/../../testdata/molecules/alkane_4.xyz",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let obs_bs = ferric_core::basis::bundled("aug-cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(
            &mol,
            &ferric_core::basis::bundled("aug-cc-pvdz-ri").unwrap(),
        )
        .unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let cfg = RhfConfig::default().with_energy_conv(1e-10);
        let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
        let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "test").unwrap();
        let spaces = localized_spaces(&mol, &obs, &rhf, 4, &vvhv).unwrap();
        let fmax = |c: &Array2<f64>| -> Vec<f64> {
            c.rows()
                .into_iter()
                .map(|r| r.iter().fold(0.0f64, |m, x| m.max(x.abs())))
                .collect()
        };
        let (co, cv) = (fmax(&spaces.c_locc), fmax(&spaces.c_vloc));
        // The production skip, and a looser one: the bound must hold at any
        // skip, and at C4 the production skip drops only nearby triples (the
        // raw-value cut passes there; it broke at C10-C12, where the large
        // coefficients sit on distant diffuse shells).
        for skip in [DIRECT_DEFAULT_SCHWARZ_SKIP, 1e-3] {
            let dcfg = DirectConfig {
                schwarz_skip: skip,
                smooth_maps: false,
                ..Default::default()
            };
            let (q, qp) = schwarz_triple_factors(op, &obs, &dfbs, &spaces, &dcfg)
                .unwrap()
                .unwrap();
            let (n_dropped, n_looser, worst) = dropped_transformed_worst(
                &obs,
                &dfbs,
                op,
                &CutFactors {
                    q_raw: &bounds.q,
                    q: &q,
                    qp: &qp,
                    co: &co,
                    cv: &cv,
                },
                skip,
            );
            eprintln!(
                "transformed Schwarz bound: skip {skip:.0e}: {n_dropped} triples dropped, worst \
                 dropped contribution {worst:.3e}; max |C_v| {:.2}",
                cv.iter().fold(0.0f64, |m, &x| m.max(x))
            );
            assert!(
                n_dropped > 100,
                "cut dropped only {n_dropped} triples — test vacuous"
            );
            assert_eq!(
                n_looser, 0,
                "{n_looser} triples dropped that the raw-value cut keeps (weight floor lost)"
            );
            assert!(
                worst <= skip,
                "a dropped triple moves a transformed (P|ia) by {worst:.3e} > skip {skip:.0e}"
            );
        }
    }

    /// For the triples `(qp, q)` drop at `skip`: (count, count the raw-value
    /// factors `q_raw` keep, worst function-level transformed contribution
    /// `|(P|μν)|·(cᵒ_μ cᵛ_ν + cᵒ_ν cᵛ_μ)`).
    /// The cut factors `dropped_transformed_worst` compares: the old raw
    /// pair factors, the new weighted ones, the aux factors, and the
    /// per-function largest occupied / virtual coefficients.
    struct CutFactors<'a> {
        q_raw: &'a Array2<f64>,
        q: &'a Array2<f64>,
        qp: &'a [f64],
        co: &'a [f64],
        cv: &'a [f64],
    }

    fn dropped_transformed_worst(
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        f: &CutFactors,
        skip: f64,
    ) -> (usize, usize, f64) {
        let CutFactors {
            q_raw,
            q,
            qp,
            co,
            cv,
        } = *f;
        let (dobs, oobs) = (obs.shell_dims(), obs.shell_offsets());
        let mut eng = Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION).unwrap();
        let (mut n_dropped, mut n_looser, mut worst) = (0usize, 0usize, 0.0f64);
        for sp in 0..dfbs.nshells() {
            let np = dfbs.shell_dims()[sp];
            for ua in 0..obs.nshells() {
                for ub in 0..=ua {
                    if qp[sp] * q[(ua, ub)] >= skip {
                        continue;
                    }
                    if qp[sp] * q_raw[(ua, ub)] >= skip {
                        n_looser += 1;
                    }
                    n_dropped += 1;
                    let Some(block) = eng.compute_eri3(obs, dfbs, sp, ua, ub) else {
                        continue;
                    };
                    let (n1, n2) = (dobs[ua], dobs[ub]);
                    for p in 0..np {
                        for fa in 0..n1 {
                            let mu = oobs[ua] + fa;
                            for fb in 0..n2 {
                                let nu = oobs[ub] + fb;
                                let w = co[mu] * cv[nu] + co[nu] * cv[mu];
                                worst = worst.max(block[(p * n1 + fa) * n2 + fb].abs() * w);
                            }
                        }
                    }
                }
            }
        }
        (n_dropped, n_looser, worst)
    }

    /// B4 anchor: on C4/6-31G with production maps (gate on, Schwarz cut
    /// 1e-5, merged batches, a scratch share small enough to force several
    /// slabs per batch), the Q-sorted pair list with the binary-searched
    /// cut evaluates exactly the oracle's triples (same evaluated and
    /// skipped counts per batch) and builds bitwise-identical strips.
    /// What the sharp `ao_tail` and `schwarz_skip` keep is whole in the smooth
    /// maps of the same keys, and the smooth ones still drop something.
    #[test]
    fn the_smooth_maps_keep_what_the_sharp_ones_keep() {
        let c = aux_case(4);
        let smooth = DirectConfig {
            ao_tail: 3e-4,
            schwarz_skip: 1e-4,
            ..Default::default()
        };
        let sharp = DirectConfig {
            smooth_maps: false,
            ..smooth.clone()
        };
        let (dims, offs) = (c.obs.shell_dims(), c.obs.shell_offsets());
        let mut gone = 0;
        for orbitals in [&c.spaces.c_locc, &c.spaces.c_vloc] {
            let (kept, read) = without_tails(&c.obs, orbitals, &smooth);
            let (_, sharp) = without_tails(&c.obs, orbitals, &sharp);
            for (k, shells) in sharp.iter().enumerate() {
                for f in shells.iter().flat_map(|&sh| offs[sh]..offs[sh] + dims[sh]) {
                    assert_eq!(kept[(f, k)], orbitals[(f, k)], "function {f} of {k}");
                }
                gone += dims.len() - read[k].len();
            }
        }
        assert!(gone > 0, "no tail is dropped");
        let op = Operator::coulomb();
        let of = |dcfg| schwarz_triple_factors(op, &c.obs, &c.dfbs, &c.spaces, dcfg).unwrap();
        let ((q, p), (q_sharp, p_sharp)) = (of(&smooth).unwrap(), of(&sharp).unwrap());
        let cut = smooth.skip_window().unwrap();
        let (mut whole, mut skipped) = (0, 0);
        for (p, p_sharp) in p.iter().zip(&p_sharp) {
            for (q, q_sharp) in q.iter().zip(&q_sharp) {
                if q_sharp * p_sharp >= sharp.schwarz_skip {
                    assert_eq!(cut.weight(q * p), 1.0);
                    whole += 1;
                }
                skipped += usize::from(q * p < smooth.skip_floor());
            }
        }
        assert!(whole > 0 && skipped > 0, "{whole} whole, {skipped} skipped");
    }

    /// Butane's (6-31G, cc-pVDZ-RI, Coulomb) stage-3 batch inputs: the
    /// locality maps (merge 2) and the Schwarz factors of the triple cut.
    struct BatchFixture {
        c: AuxCase,
        maps: LocalityMaps,
        qpair: Option<(Array2<f64>, Vec<f64>)>,
        schwarz_skip: f64,
    }

    impl BatchFixture {
        fn butane() -> Self {
            let c = aux_case(4);
            let dcfg = DirectConfig {
                aux_radius_bohr: 10.0,
                virt_radius_bohr: Some(12.0),
                ao_tail: 1e-3,
                schwarz_skip: 1e-5,
                batch_merge: 2,
                smooth_maps: false,
                ..Default::default()
            };
            let maps =
                build_locality_maps(&c.mol, &c.obs, &c.dfbs, &c.spaces, 1e-4, Some(0.7), &dcfg);
            let op = Operator::coulomb();
            let qpair = schwarz_triple_factors(op, &c.obs, &c.dfbs, &c.spaces, &dcfg).unwrap();
            Self {
                c,
                maps,
                qpair,
                schwarz_skip: dcfg.schwarz_skip,
            }
        }

        fn ctx(&self, worker_budget: usize) -> BatchCtx<'_> {
            BatchCtx {
                op: Operator::coulomb(),
                obs: &self.c.obs,
                dfbs: &self.c.dfbs,
                nv: self.c.spaces.nv,
                c_occ: &self.c.spaces.c_locc,
                c_virt: &self.c.spaces.c_vloc,
                aux_ext: &self.maps.aux_ext,
                virt_ext: &self.maps.virt_ext,
                occ_supp: &self.maps.occ_supp,
                virt_supp: &self.maps.virt_supp,
                qpair: self.qpair.as_ref(),
                schwarz_skip: self.schwarz_skip,
                skip_window: None,
                worker_budget,
                split_timers: false,
            }
        }
    }

    /// The batch worker's MEASURED peak (every buffer live while a slab is
    /// transformed: `p_local`, the triples, `H`, one occupied's selected
    /// rows, their product and its index lists) stays inside the worker
    /// budget (PR #716 review). Each batch gets the budget at which the
    /// earlier sizing, triples and `H` only, would take every aux function
    /// in one slab: exactly full, so the rows, product and maps beside it
    /// overran. The control is that this budget still blocks the batch.
    #[test]
    fn batch_transform_live_bytes_fit_the_worker_budget() {
        let fx = BatchFixture::butane();
        let dims_df = fx.c.dfbs.shell_dims();
        let mut n_blocked = 0usize;
        for (_, is) in &fx.maps.batches {
            let probe = fx.ctx(usize::MAX);
            let virts = sorted_union(is.iter().map(|&i| probe.virt_ext[i].iter().copied()));
            let ax = BatchAxes::new(&probe, is, &virts);
            let p_shells = sorted_union(is.iter().map(|&i| probe.aux_ext[i].iter().copied()));
            let nps: usize = p_shells.iter().map(|&sp| dims_df[sp]).sum();
            let budget = 8 * nps * ax.nnf * (ax.nsf + is.len());
            let (_, _, _, tm) = eval_batch(&fx.ctx(budget), is, fill_slab);
            assert!(
                tm.slab_bytes_max <= budget,
                "batch {is:?}: live {} B over the {budget} B worker budget",
                tm.slab_bytes_max
            );
            n_blocked += usize::from(tm.n_slabs > 1);
        }
        assert!(n_blocked > 0, "no batch blocked: the test is vacuous");
    }

    /// The striped aux-major pass charges the coefficient blocks before it
    /// builds them: the map-only size is the built block's, occupied by
    /// occupied.
    #[test]
    fn own_coeffs_bytes_match_the_built_blocks() {
        let fx = BatchFixture::butane();
        let ctx = fx.ctx(usize::MAX);
        let mut total = 0usize;
        for i in 0..ctx.c_occ.ncols() {
            let built = own_coeffs(&ctx, i);
            assert_eq!(
                own_coeffs_bytes(&ctx, i),
                built.heap_bytes(),
                "occupied {i}"
            );
            assert!(!built.c_virt.is_empty(), "occupied {i}: an empty block");
            total += built.heap_bytes();
        }
        let mut stats = DirectStats::default();
        let _ = aux_own_coeffs(&ctx, &mut stats);
        assert!(
            total > stats.aux_major_coeff_bytes,
            "values plus index vectors"
        );
    }

    #[test]
    fn sorted_pair_list_matches_unsorted_scan() {
        let fx = BatchFixture::butane();
        let maps = &fx.maps;
        let ctx = fx.ctx(2 << 20);
        let (mut tot_trip, mut tot_skip) = (0u64, 0u64);
        for (_, is) in &maps.batches {
            let (sa, ta, ka, _) = eval_batch(&ctx, is, fill_slab);
            let (sb, tb, kb, _) = eval_batch(&ctx, is, fill_slab_unsorted_oracle);
            assert_eq!((ta, ka), (tb, kb), "triple/skip counters differ");
            for ((ia, a), (ib, b)) in sa.iter().zip(&sb) {
                assert_eq!(ia, ib);
                assert_eq!((&a.rows, &a.cols), (&b.rows, &b.cols));
                assert!(
                    a.values()
                        .iter()
                        .zip(b.values().iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "strip {ia} not bitwise identical"
                );
            }
            tot_trip += ta;
            tot_skip += ka;
        }
        eprintln!("sorted pair list: {tot_trip} triples, {tot_skip} skipped");
        assert!(
            tot_skip > 0 && tot_trip > 0,
            "cut inactive: test is vacuous"
        );
    }
}

#[cfg(test)]
mod stage_c_tests {
    use super::*;

    use crate::lmp2_amplitude::checked_vvhv;
    use crate::lmp2_amplitude::localized_spaces;
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    /// RHF + localized spaces of an n-alkane / 6-31G / cc-pVDZ-RI, carbon
    /// cores frozen.
    struct Setup {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        spaces: LocalizedSpaces,
    }

    fn setup(xyz: &str, fc: usize) -> Setup {
        let mol = Molecule::load_xyz(&format!(
            "{}/../../testdata/molecules/{xyz}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let obs_bs = ferric_core::basis::bundled("6-31g").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let cfg = RhfConfig::default().with_energy_conv(1e-10);
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            Operator::coulomb(),
            &bounds,
            &cfg,
        )
        .unwrap();
        let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "test").unwrap();
        let spaces = localized_spaces(&mol, &obs, &rhf, fc, &vvhv).unwrap();
        Setup {
            mol,
            obs,
            dfbs,
            spaces,
        }
    }

    /// Production maps (Schwarz cut, k = 4 batches) with screen `kappa`.
    fn production_maps(kappa: Option<f64>) -> DirectConfig {
        DirectConfig {
            aux_radius_bohr: 10.0,
            virt_radius_bohr: Some(12.0),
            ao_tail: 1e-3,
            schwarz_skip: 1e-5,
            batch_merge: 4,
            virt_schwarz_kappa: kappa,
            smooth_maps: false,
            ..Default::default()
        }
    }

    /// Stages 1–4 at ε with the calibrated gate `cal`.
    fn pre_of(su: &Setup, op: Operator, eps: f64, cal: f64) -> StripsAndMetric {
        pre_with(su, op, eps, Some(cal), &production_maps(None)).0
    }

    const OPEN: AssemblyBudget = AssemblyBudget {
        bytes: usize::MAX,
        gated: false,
        block_ceiling: None,
    };

    /// Stages 1–4 at ε under `dcfg` (gate `cal`, `None` = every pair), with
    /// their counters.
    fn pre_with(
        su: &Setup,
        op: Operator,
        eps: f64,
        cal: Option<f64>,
        dcfg: &DirectConfig,
    ) -> (StripsAndMetric, DirectStats) {
        let (mut st, cut) = (DirectStats::default(), eps.into());
        let pre = strips_and_metric(
            &su.mol, &su.obs, &su.dfbs, op, &su.spaces, cut, cal, dcfg, OPEN, &mut st,
        )
        .unwrap();
        (pre, st)
    }

    fn fit(
        su: &Setup,
        pre: &StripsAndMetric,
        eps: f64,
        dcfg: &DirectConfig,
    ) -> (Ragged, DirectStats) {
        let mut st = DirectStats::default();
        let r = fit_pairs(input(su, pre, eps, dcfg), OPEN.bytes, &mut st).unwrap();
        (r, st)
    }

    /// What stage 5 of `pre` reads, without the Fock screen.
    fn input<'a>(
        su: &'a Setup,
        pre: &'a StripsAndMetric,
        eps: f64,
        dcfg: &'a DirectConfig,
    ) -> PairFitInput<'a> {
        PairFitInput {
            pre,
            dfbs: &su.dfbs,
            spaces: &su.spaces,
            cut: eps.into(),
            scale: 1.0,
            dcfg,
            gate: None,
            fock_screen: None,
        }
    }

    /// The slots one simulated rank fits from its own strips (no gather: a
    /// rank-pinned context has no MPI world).
    fn rank_slots(
        su: &Setup,
        pre: &StripsAndMetric,
        eps: f64,
        dcfg: &DirectConfig,
    ) -> Vec<crate::ragged_transport::Slot> {
        let mut st = DirectStats::default();
        let input = input(su, pre, eps, dcfg);
        robust::pair_slots(input, OPEN.bytes, &mut st).unwrap().0
    }

    /// Largest elementwise difference between two blocks' arrays, after
    /// requiring the same pair, index lists and mask.
    fn block_diff(a: &PairBlock, b: &PairBlock) -> f64 {
        assert_eq!((a.i, a.j), (b.i, b.j));
        assert_eq!((&a.da, &a.db), (&b.da, &b.db), "pair ({}, {})", a.i, a.j);
        assert_eq!((&a.pos_da, &a.pos_db), (&b.pos_da, &b.pos_db));
        assert_eq!(a.pat, b.pat, "pair ({}, {}) mask", a.i, a.j);
        let energies = |pb: &PairBlock| {
            let d = &pb.denom;
            let all = d.row.iter().chain(&d.col).chain(&d.occ);
            Array2::from_shape_vec((1, d.row.len() + d.col.len() + 2), all.copied().collect())
                .unwrap()
        };
        [(&a.j_blk, &b.j_blk), (&energies(a), &energies(b))]
            .iter()
            .flat_map(|(x, y)| x.iter().zip(y.iter()).map(|(p, q)| (p - q).abs()))
            .fold(0.0, f64::max)
    }

    /// The rank stripe partitions the assembly. For 2, 3 and 5 simulated
    /// ranks, each building only its own strips: every slot is fitted by
    /// exactly one rank, the union of the ranks' slots is the serial ragged
    /// system (same index lists and masks, values to rounding: a strip over
    /// fewer partners goes through differently shaped GEMMs), and no rank
    /// holds more strip bytes than the serial run. One rank is the serial
    /// path bit for bit. The gate is off, as in the CLI default, so every
    /// occupied pairs with every other and a strip shrinks only because it
    /// covers this rank's partners.
    #[test]
    fn rank_stripes_union_to_the_serial_blocks() {
        use ferric_core::parallel::ParallelContext;
        // octane: long enough that the pair domains differ, so there are
        // several domain groups to stripe (butane has one).
        let su = setup("alkane_8.xyz", 8);
        let (eps, op) = (1e-4, Operator::coulomb());
        let dcfg = production_maps(None);
        let (pre, st_pre) = pre_with(&su, op, eps, None, &dcfg);
        let (serial, _) = fit(&su, &pre, eps, &dcfg);
        let one = DirectConfig {
            mpi: Some(ParallelContext::for_rank(0, 1)),
            ..dcfg.clone()
        };
        let (pre_one, _) = pre_with(&su, op, eps, None, &one);
        assert!(pre_one.stripe.is_none(), "one rank is the serial path");
        let (one_rank, _) = fit(&su, &pre_one, eps, &one);
        for (a, b) in one_rank.pairs.iter().zip(&serial.pairs) {
            assert_eq!(block_diff(a, b), 0.0);
        }
        let scale = serial
            .pairs
            .iter()
            .flat_map(|pb| pb.j_blk.iter())
            .fold(0.0f64, |m, v| m.max(v.abs()));
        for size in [2usize, 3, 5] {
            let mut strip_bytes = Vec::new();
            let per_rank: Vec<_> = (0..size)
                .map(|rank| {
                    let striped = DirectConfig {
                        mpi: Some(ParallelContext::for_rank(rank, size)),
                        ..dcfg.clone()
                    };
                    let (pre_r, st_r) = pre_with(&su, op, eps, None, &striped);
                    strip_bytes.push(st_r.strip_bytes_total);
                    rank_slots(&su, &pre_r, eps, &striped)
                })
                .collect();
            let n_slots = per_rank[0].len();
            let mut union: Vec<PairBlock> = Vec::new();
            for px in 0..n_slots {
                let owners: Vec<usize> = (0..size).filter(|&r| per_rank[r][px].is_some()).collect();
                assert_eq!(owners.len(), 1, "size {size}: slot {px} owners {owners:?}");
                union.extend(per_rank[owners[0]][px].clone().unwrap());
            }
            assert_eq!(union.len(), serial.pairs.len(), "size {size}");
            let worst = union
                .iter()
                .zip(&serial.pairs)
                .map(|(a, b)| block_diff(a, b))
                .fold(0.0, f64::max);
            eprintln!(
                "[stripe] size {size}: max block diff {worst:.2e} (scale {scale:.2e}); strip \
                 bytes per rank {strip_bytes:?} vs serial {}",
                st_pre.strip_bytes_total
            );
            assert!(worst <= 1e-11 * scale.max(1.0), "size {size}: {worst:.3e}");
            // No rank did all of the work, and more than one did some. (A
            // group is never split, and most of octane's pairs share one
            // domain, so at 5 ranks some get no group.)
            let working = per_rank
                .iter()
                .filter(|s| s.iter().flatten().count() > 0)
                .count();
            assert!(
                working >= 2,
                "size {size}: {working} rank(s) fitted anything"
            );
            for (rank, s) in per_rank.iter().enumerate() {
                let n = s.iter().flatten().count();
                assert!(n < n_slots, "size {size}: rank {rank} fitted everything");
                assert!(
                    strip_bytes[rank] <= st_pre.strip_bytes_total,
                    "size {size}: rank {rank} holds {} strip bytes, serial {}",
                    strip_bytes[rank],
                    st_pre.strip_bytes_total
                );
            }
            assert!(
                strip_bytes.iter().any(|&b| b < st_pre.strip_bytes_total),
                "size {size}: no rank's strips shrank"
            );
        }
    }

    /// A rank-pinned context has no MPI world to gather over, so the full
    /// driver must refuse rather than return a partial ragged system.
    #[test]
    fn a_stripe_without_a_world_is_refused() {
        use ferric_core::parallel::ParallelContext;
        let su = setup("alkane_8.xyz", 8);
        let eps = 1e-4;
        let striped = DirectConfig {
            mpi: Some(ParallelContext::for_rank(0, 2)),
            ..production_maps(None)
        };
        let (pre, _) = pre_with(&su, Operator::coulomb(), eps, Some(0.7), &striped);
        let mut st = DirectStats::default();
        let err = fit_pairs(input(&su, &pre, eps, &striped), OPEN.bytes, &mut st).unwrap_err();
        assert!(format!("{err}").contains("never filled"), "{err}");
    }

    /// The trivial limit of the split solve: a share that owns every block (one
    /// rank, no MPI world) runs the same PCG as no share at all, so the
    /// amplitudes, the energy and the true residual are bit for bit the plain
    /// solve's.
    #[test]
    fn a_share_owning_every_block_is_the_plain_solve() {
        let su = setup("alkane_4.xyz", 4);
        let pre = pre_of(&su, Operator::coulomb(), 1e-4, 0.7);
        let (plain, _) = fit(&su, &pre, 1e-4, &production_maps(None));
        solves_as_a_share(&plain, &su.spaces.f_oo);
    }

    /// `plain` and a share of it that owns every block solve bit for bit alike.
    fn solves_as_a_share(plain: &Ragged, f_oo: &Array2<f64>) {
        use crate::lmp2_amplitude::hylleraas_energy_and_residual;
        use crate::ragged::{solve_ragged_with, RaggedShare};
        use ferric_core::parallel::ParallelContext;
        let mut shared = plain.clone();
        shared.share = Some(RaggedShare {
            ctx: ParallelContext::for_rank(0, 1),
            owned: vec![true; shared.pairs.len()],
        });
        let a = solve_ragged_with(plain, f_oo, 1e-9, 200, 0.0).unwrap();
        let b = solve_ragged_with(&shared, f_oo, 1e-9, 200, 0.0).unwrap();
        assert_eq!(a.decision, b.decision);
        assert!(a.solve.converged && a.solve.iterations > 3);
        assert_eq!(a.solve.iterations, b.solve.iterations);
        assert_eq!(a.solve.relres.to_bits(), b.solve.relres.to_bits());
        for (x, y) in a.solve.t.iter().zip(&b.solve.t) {
            assert!(x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()));
        }
        let ea = hylleraas_energy_and_residual(plain, f_oo, a.plan(), &a.solve.t).unwrap();
        let eb = hylleraas_energy_and_residual(&shared, f_oo, b.plan(), &b.solve.t).unwrap();
        assert_eq!(ea.0.to_bits(), eb.0.to_bits());
        assert_eq!(ea.1.to_bits(), eb.1.to_bits());
        assert!(ea.0 < -0.1, "a real correlation energy, got {}", ea.0);
    }

    /// A chain of `no` occupieds one Bohr apart whose aux domain is the
    /// `2·reach + 1` shells around it (one function per shell), every pair
    /// kept: the integral-free inputs of [`rank_stripe`].
    fn chain(no: usize, reach: usize) -> (Vec<bool>, Vec<Vec<usize>>, Vec<[f64; 3]>) {
        let dom = (0..no)
            .map(|i| (i.saturating_sub(reach)..(i + reach + 1).min(no)).collect())
            .collect();
        let xyz = (0..no).map(|i| [0.0, i as f64, 0.0]).collect();
        (vec![true; no * no], dom, xyz)
    }

    /// The stripe plan on a synthetic chain: the ranks' pairs partition the
    /// surviving pairs, an occupied is needed exactly when it is in one of
    /// the rank's pairs, its partners are exactly the occupieds it shares
    /// those pairs with (and itself), and the pair work is split within a
    /// factor of two of even.
    #[test]
    fn rank_stripe_partitions_pairs_and_names_their_partners() {
        use ferric_core::parallel::ParallelContext;
        let (no, reach) = (40usize, 3usize);
        let (keep, dom, xyz) = chain(no, reach);
        let dims = vec![1usize; no];
        let unique = kept_pairs(&keep, no);
        for size in [2usize, 3, 4, 7] {
            let mut owners = vec![0usize; unique.len()];
            for rank in 0..size {
                let ctx = ParallelContext::for_rank(rank, size);
                let (s, partners) = rank_stripe(ctx, &keep, &dom, &dom, &xyz, &dims);
                let mut want: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); no];
                for (px, &(i, j)) in unique.iter().enumerate() {
                    if s.mine[px] {
                        owners[px] += 1;
                        want[i].extend([i, j]);
                        want[j].extend([i, j]);
                    }
                }
                for i in 0..no {
                    assert_eq!(
                        s.needed[i],
                        !want[i].is_empty(),
                        "size {size} rank {rank} i {i}"
                    );
                    let got: BTreeSet<usize> = partners[i].iter().copied().collect();
                    assert_eq!(got, want[i], "size {size} rank {rank} i {i}");
                }
                let share = s.mine.iter().filter(|&&m| m).count() as f64 / unique.len() as f64;
                assert!(
                    share > 0.5 / size as f64 && share < 2.0 / size as f64,
                    "size {size} rank {rank}: {share:.3} of the pairs"
                );
            }
            assert!(owners.iter().all(|&n| n == 1), "size {size}: {owners:?}");
        }
    }

    /// Why the cut follows the molecule: on the chain, the partner-domain
    /// rows a rank's strips need (`Σ_i |∪_{j ∈ partners(i)} D_j|`, the strip
    /// row count) fall with the rank count, while an every-`size`-th-group
    /// split leaves each rank needing most of them. The bounds are the
    /// measured fractions (0.60, 0.40, 0.30 at 2, 4, 8 ranks) with margin:
    /// the rank at the low end of the chain holds a strip for every occupied.
    #[test]
    fn a_contiguous_stripe_shrinks_the_strip_rows_a_modulo_one_does_not() {
        use ferric_core::parallel::ParallelContext;
        let (no, reach) = (60usize, 3usize);
        let (keep, dom, xyz) = chain(no, reach);
        let dims = vec![1usize; no];
        let rows = |partners: &[Vec<usize>]| -> usize {
            partners
                .iter()
                .map(|p| sorted_union(p.iter().map(|&j| dom[j].iter().copied())).len())
                .sum()
        };
        let serial = rows(&vec![(0..no).collect::<Vec<usize>>(); no]);
        let unique = kept_pairs(&keep, no);
        let groups = group_by_domain(pair_domains(&unique, &dom));
        for (size, bound) in [(2usize, 0.65), (4, 0.45), (8, 0.35)] {
            let worst = (0..size)
                .map(|rank| {
                    let ctx = ParallelContext::for_rank(rank, size);
                    rows(&rank_stripe(ctx, &keep, &dom, &dom, &xyz, &dims).1)
                })
                .max()
                .unwrap();
            let modulo = (0..size)
                .map(|rank| {
                    let mut partners: Vec<Vec<usize>> = vec![Vec::new(); no];
                    for (_, pxs) in groups.iter().skip(rank).step_by(size) {
                        for &px in pxs {
                            let (i, j) = unique[px];
                            partners[i].extend([i, j]);
                            partners[j].extend([i, j]);
                        }
                    }
                    rows(&partners)
                })
                .max()
                .unwrap();
            let (c, m) = (worst as f64 / serial as f64, modulo as f64 / serial as f64);
            eprintln!("[stripe rows] size {size}: contiguous {c:.3}, modulo {m:.3} of serial");
            assert!(c < bound, "size {size}: contiguous {c:.3}");
            assert!(m > 0.75, "size {size}: modulo {m:.3}");
        }
    }

    /// Stage 5 of `pre` under its pair-skip mode, with the Fock screen on.
    fn fit_skip(
        su: &Setup,
        pre: &StripsAndMetric,
        eps: f64,
        dcfg: &DirectConfig,
    ) -> (Ragged, DirectStats) {
        let mut st = DirectStats::default();
        let input = PairFitInput {
            fock_screen: Some(DIRECT_FOCK_SCREEN_KAPPA),
            ..input(su, pre, eps, dcfg)
        };
        let r = fit_pairs(input, OPEN.bytes, &mut st).unwrap();
        (r, st)
    }

    /// Bit-for-bit equality of two ragged systems: pair identity, index
    /// lists and masks, then every array's shape and the `to_bits` of every
    /// element, so `-0.0` against `0.0` or a NaN differs.
    fn same_ragged(a: &Ragged, b: &Ragged) -> bool {
        let same_bits = |x: &Array2<f64>, y: &Array2<f64>| {
            x.dim() == y.dim() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
        };
        a.pairs.len() == b.pairs.len()
            && a.pairs.iter().zip(&b.pairs).all(|(x, y)| {
                (x.i, x.j, &x.da, &x.db, &x.pos_da, &x.pos_db, &x.pat)
                    == (y.i, y.j, &y.da, &y.db, &y.pos_da, &y.pos_db, &y.pat)
                    && same_bits(&x.j_blk, &y.j_blk)
                    && x.denom == y.denom
            })
    }

    /// The pair skip under an attenuated kernel (exactness anchor + rigor
    /// audit, CLAUDE.md protocol). Octane, short aux radius so the bound
    /// reaches pairs at this size, gate off (every pair fitted), Fock screen
    /// on. `On` skips pairs AND builds the bit-identical ragged system of
    /// `Off`; `Audit` finds every fitted pair below its bound (ratio ≤ 1) and
    /// no proved-empty pair with a block; the weakened-bound mutant breaks
    /// both.
    #[test]
    fn pair_skip_is_bitwise_and_its_audit_holds_under_erfc() {
        let su = setup("alkane_8.xyz", 8);
        // octane is short (pair distances up to ~19 Bohr), so the anchor runs
        // at a loose eps where the bound reaches pairs; the reach at
        // production settings needs chains of C20 and longer
        for (op, eps) in [(Operator::erfc(2.0), 1e-2), (Operator::erfc(1.0), 1e-2)] {
            let dcfg = DirectConfig {
                aux_radius_bohr: 4.0,
                ..production_maps(None)
            };
            // the fits use up the strips, so each run makes its own
            let run = |pair_skip, bound_mutant| {
                let (mut pre, _) = pre_with(&su, op, eps, None, &dcfg);
                (pre.pair_skip, pre.bound_mutant) = (pair_skip, bound_mutant);
                fit_skip(&su, &pre, eps, &dcfg)
            };
            let (r_off, s_off) = run(PairSkip::Off, 1.0);
            let (r_aud, s_aud) = run(PairSkip::Audit, 1.0);
            let (r_on, s_on) = run(PairSkip::On, 1.0);
            let w = op.omega;
            assert!(
                same_ragged(&r_off, &r_aud),
                "w={w}: audit changed the system"
            );
            assert!(same_ragged(&r_off, &r_on), "w={w}: skip changed the system");
            assert!(
                s_on.n_pairs_proved_empty > 0,
                "w={w}: the skip reaches no pair (vacuous)"
            );
            assert_eq!(s_on.n_pairs_proved_empty, s_aud.n_pairs_proved_empty);
            assert!(
                s_on.n_pairs_proved_empty <= s_off.n_pairs_empty,
                "w={w}: more proved than empty"
            );
            assert!(s_aud.pair_skip_audit_n > 0);
            assert_eq!(s_aud.pair_skip_audit_violations, 0, "w={w}");
            assert!(
                s_aud.pair_skip_audit_max_ratio <= 1.0,
                "w={w}: {}",
                s_aud.pair_skip_audit_max_ratio
            );
            assert!(s_aud.pair_skip_audit_gate_max_ratio <= 1.0, "w={w}");
            assert!(s_aud.pair_skip_audit_max_ratio > 0.0);
            // a bound 1e6 times too small "proves" kept pairs empty: `On` must
            // change the system and the audit must count them
            let (r_mut, _) = run(PairSkip::On, 1e-6);
            let (_, s_mut) = run(PairSkip::Audit, 1e-6);
            assert!(!same_ragged(&r_off, &r_mut), "w={w}: skipped nothing kept");
            assert!(s_mut.pair_skip_audit_violations > 0, "w={w}");
            assert!(s_mut.pair_skip_audit_max_ratio > 1.0, "w={w}");
        }
    }

    /// Coulomb: the bound still holds (audit) but proves nothing at octane.
    #[test]
    fn pair_skip_audit_holds_for_coulomb() {
        let su = setup("alkane_8.xyz", 8);
        let eps = 1e-4;
        let dcfg = DirectConfig {
            aux_radius_bohr: 4.0,
            ..production_maps(None)
        };
        let (mut pre, _) = pre_with(&su, Operator::coulomb(), eps, None, &dcfg);
        pre.pair_skip = PairSkip::Audit;
        let (_, st) = fit_skip(&su, &pre, eps, &dcfg);
        assert_eq!(st.pair_skip_audit_violations, 0);
        assert!(
            st.pair_skip_audit_max_ratio <= 1.0,
            "{}",
            st.pair_skip_audit_max_ratio
        );
    }
}

/// The memory gate of the direct LMP2 path: the pre-flight is exact at ε = 0,
/// an over-budget run refuses with a typed error (up front at ε = 0, during the
/// pair fits at ε > 0), an ample budget is bit-identical to the ungated
/// assembly, and the stage-3 slab blocking the budget drives leaves the energy
/// unchanged. Every test runs on a pinned 2-worker pool.
#[cfg(test)]
mod memory_gate_tests {
    use super::*;
    use crate::lmp2_amplitude::{checked_vvhv, solve_and_count, CgEnergyTarget};
    use crate::local_memory::with_storage_policy;
    use crate::ragged::amplitude_vector_bytes;
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    use ferric_tensors::store::{trace, StoragePolicy};

    struct Case {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        rhf: ScfResult,
        vvhv: VvHv,
        nc: usize,
    }

    fn case(nc: usize) -> Case {
        let mol = Molecule::load_xyz(&format!(
            "{}/../../testdata/molecules/alkane_{nc}.xyz",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        case_of(mol, "6-31g", nc)
    }

    fn case_of(mol: Molecule, basis: &str, nc: usize) -> Case {
        let obs_bs = ferric_core::basis::bundled(basis).unwrap();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let rcfg = RhfConfig::default().with_energy_conv(1e-10);
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            Operator::coulomb(),
            &bounds,
            &rcfg,
        )
        .unwrap();
        let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "test").unwrap();
        Case {
            mol,
            obs,
            dfbs,
            rhf,
            vvhv,
            nc,
        }
    }

    /// Production-like maps with a virtual radius short enough that the
    /// candidate sets differ between pairs (so the ε > 0 bound is loose).
    fn maps() -> DirectConfig {
        DirectConfig {
            aux_radius_bohr: 10.0,
            virt_radius_bohr: Some(8.0),
            ao_tail: 1e-3,
            schwarz_skip: 1e-5,
            ..Default::default()
        }
    }

    /// [`maps`] with a 1 MiB stage-3 slab cap. Under a gate the slab cap is
    /// also bounded by what the budget leaves beside the strips, and slab
    /// blocking changes the strips at round-off; a cap below every budget
    /// these tests use keeps the stage-3 blocking, and so the bits, the same
    /// across budgets, so a bit-identity check isolates the stage-5 schedule.
    fn fixed_slab_maps() -> DirectConfig {
        DirectConfig {
            slab_budget_bytes: 1 << 20,
            ..maps()
        }
    }

    fn lcfg(c: &Case, eps: f64, budget: usize) -> AmplitudeLmp2Config {
        AmplitudeLmp2Config {
            eps,
            frozen_core: c.nc,
            eri3_budget_bytes: Some(budget),
            ..Default::default()
        }
    }

    fn pinned<T: Send>(f: impl FnOnce() -> T + Send) -> T {
        on_threads(2, f)
    }

    fn on_threads<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(f)
    }

    fn run(
        c: &Case,
        eps: f64,
        budget: usize,
        dcfg: &DirectConfig,
    ) -> Result<(AmplitudeLmp2Result, DirectStats), FerricError> {
        run_under(StoragePolicy::Auto, c, eps, budget, dcfg)
    }

    fn run_under(
        policy: StoragePolicy,
        c: &Case,
        eps: f64,
        budget: usize,
        dcfg: &DirectConfig,
    ) -> Result<(AmplitudeLmp2Result, DirectStats), FerricError> {
        run_recorded(policy, c, eps, budget, dcfg).0
    }

    /// [`run_under`] with the stores it put off memory.
    #[allow(clippy::type_complexity)]
    fn run_recorded(
        policy: StoragePolicy,
        c: &Case,
        eps: f64,
        budget: usize,
        dcfg: &DirectConfig,
    ) -> (
        Result<(AmplitudeLmp2Result, DirectStats), FerricError>,
        Vec<trace::Placed>,
    ) {
        let go = || {
            amplitude_lmp2_direct_with_virtuals(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &c.rhf,
                &lcfg(c, eps, budget),
                dcfg,
                &c.vvhv,
            )
        };
        pinned(|| trace::record(|| with_storage_policy(policy, go)))
    }

    /// A budget between the solve with its PCG vectors on disk and the one
    /// with all of them in memory: the default policy runs it, off memory and
    /// with the same bits, and `storage = "memory"` refuses it.
    #[test]
    fn a_budget_below_the_in_memory_solve_runs_with_the_vectors_on_disk() {
        let c = case(6);
        let d = fixed_slab_maps();
        let (r0, st) = run(&c, 0.0, AMPLE, &d).unwrap();
        let (_, held) = run_under(StoragePolicy::Memory, &c, 0.0, AMPLE, &d).unwrap();
        let (least, whole) = (st.memory.resident_peak(), held.memory.resident_peak());
        assert!(least < whole, "{least} vs {whole}");
        let between = least + (whole - least) / 2;
        let (r1, placed) = run_recorded(StoragePolicy::Auto, &c, 0.0, between, &d);
        let (r1, _) = r1.unwrap();
        assert_eq!(r1.e_corr.to_bits(), r0.e_corr.to_bits());
        assert!(
            placed
                .iter()
                .any(|p| p.what.contains("ragged PCG residual")),
            "{placed:?}"
        );
        exhausted(run_under(StoragePolicy::Memory, &c, 0.0, between, &d));
    }

    /// The strips and the fits in memory, on disk, in parts, or the fits made again:
    /// the energy of the smooth cutoff is the same, in the in-core path too when the
    /// maps drop nothing. Pairs the skip proves empty are empty.
    #[test]
    fn the_occupied_gate_does_not_depend_on_where_its_strips_are() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::choices::{snapshot, Choice};
        use ferric_core::memory::pool;
        use ferric_tensors::store::scratch::with_free_bytes;
        let c = case(4);
        let smooth = |budget: usize| AmplitudeLmp2Config {
            switch_ratio: 2.0,
            fock_screen: Some(1.0),
            cg_energy_target: CgEnergyTarget::Ha(1e-12),
            ..lcfg(&c, 1e-3, budget)
        };
        let go_with = |free: u64, policy: StoragePolicy, budget: usize, dcfg: &DirectConfig| {
            let cfg = smooth(budget);
            let run = || {
                amplitude_lmp2_direct_with_virtuals(
                    &c.mol,
                    &c.obs,
                    &c.dfbs,
                    Operator::coulomb(),
                    &c.rhf,
                    &cfg,
                    dcfg,
                    &c.vvhv,
                )
            };
            pinned(|| with_free_bytes(free, || with_storage_policy(policy, run)))
        };
        let go = |policy, budget, dcfg: &DirectConfig| go_with(1 << 40, policy, budget, dcfg);
        let close = |x: f64, y: f64, what: &str| assert!((x - y).abs() < 1e-10, "{what}: {x} {y}");
        for pass in [Eri3Pass::AuxMajor, Eri3Pass::Batches] {
            let d = DirectConfig {
                eri3_pass: pass,
                ..maps()
            };
            let (r0, st) = go(StoragePolicy::Auto, AMPLE, &d).unwrap();
            let (e0, m) = (r0.e_corr, st.memory);
            assert_eq!((st.n_strip_passes, st.strips_on_disk), (1, false));
            let (disk, on_disk) = go(StoragePolicy::Disk, AMPLE, &d).unwrap();
            assert_eq!((on_disk.n_strip_passes, on_disk.strips_on_disk), (1, true));
            assert_eq!(
                disk.e_corr.to_bits(),
                e0.to_bits(),
                "the same pass, on disk"
            );
            // Too small for two sets of strips and the slabs of one pass. The gate
            // needs no set of its own, so one pass makes them all.
            let small = 2 * m.strips_bytes + 2 * m.metric_bytes + m.strips_bytes / 4 * 3;
            let (tight, two) = go(StoragePolicy::Auto, small, &d).unwrap();
            close(tight.e_corr, e0, "under a small budget");
            assert_eq!((two.n_strip_passes, two.strips_on_disk), (1, true));
            assert_eq!(two.n_eri3_shell_triples, st.n_eri3_shell_triples);
            // `memory` uses no disk, and a full disk stops no run under `auto`
            // (a named `disk` needs room for the PCG vectors): the one set of strips
            // fits in memory, the fits are made again, and the record says so. The budget is
            // below `small`, which has room for all fits beside strips that are not counted.
            let tighter = 2 * m.metric_bytes + m.strips_bytes / 4 * 7;
            for (policy, free, why) in [
                (StoragePolicy::Memory, 1 << 40, "storage = \"memory\""),
                (StoragePolicy::Auto, 0, "the scratch disk failed"),
            ] {
                let pool = pool::MemoryPool::with_capacity_bytes(AMPLE);
                pool::install_global(pool);
                let run = go_with(free, policy, tighter, &d);
                let record = snapshot();
                pool::clear_global();
                let (over, st) = run.unwrap();
                assert_eq!((st.n_strip_passes, st.strips_on_disk), (1, false));
                assert!(!st.fits_kept);
                close(over.e_corr, e0, why);
                let said = |c: Choice| c.site == robust::FITS_SITE && c.chosen.contains(why);
                assert!(record.into_iter().any(said), "not recorded: {why}");
            }
            let skipping = DirectConfig {
                pair_skip: PairSkip::On,
                ..d.clone()
            };
            let (skip, _) = go(StoragePolicy::Auto, AMPLE, &skipping).unwrap();
            close(skip.e_corr, e0, "with proved pairs skipped");
        }
        let open = DirectConfig {
            aux_radius_bohr: 1e6,
            exact_gate: true,
            ..Default::default()
        };
        let (direct, _) = go(StoragePolicy::Auto, AMPLE, &open).unwrap();
        let in_core = pinned(|| {
            crate::lmp2_amplitude::amplitude_lmp2_with_virtuals(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &c.rhf,
                &smooth(AMPLE),
                &c.vvhv,
            )
        })
        .unwrap();
        close(direct.e_corr, in_core.e_corr, "in core");
    }

    #[test]
    fn the_occupied_gate_of_hexane_does_not_depend_on_the_tier() {
        let c = case(6);
        let smooth = |budget: usize| AmplitudeLmp2Config {
            switch_ratio: 2.0,
            fock_screen: Some(1.0),
            cg_energy_target: CgEnergyTarget::Ha(1e-12),
            ..lcfg(&c, LOOSE, budget)
        };
        let go = |policy: StoragePolicy, budget: usize, dcfg: &DirectConfig| {
            let cfg = smooth(budget);
            let run = || {
                amplitude_lmp2_direct_with_virtuals(
                    &c.mol,
                    &c.obs,
                    &c.dfbs,
                    Operator::coulomb(),
                    &c.rhf,
                    &cfg,
                    dcfg,
                    &c.vvhv,
                )
            };
            pinned(|| with_storage_policy(policy, run))
        };
        let close = |x: f64, y: f64, what: &str| assert!((x - y).abs() < 1e-10, "{what}: {x} {y}");
        for pass in [Eri3Pass::AuxMajor, Eri3Pass::Batches] {
            let d = DirectConfig {
                eri3_pass: pass,
                ..near_fit()
            };
            let (r0, st) = go(StoragePolicy::Auto, AMPLE, &d).unwrap();
            let (e0, m) = (r0.e_corr, st.memory);
            assert_eq!((st.n_strip_passes, st.strips_on_disk), (1, false));
            let (disk, on_disk) = go(StoragePolicy::Disk, AMPLE, &d).unwrap();
            assert_eq!((on_disk.n_strip_passes, on_disk.strips_on_disk), (1, true));
            assert_eq!(
                disk.e_corr.to_bits(),
                e0.to_bits(),
                "the same pass, on disk"
            );
            let (again, made) = go(StoragePolicy::Recompute, AMPLE, &d).unwrap();
            assert!(st.fits_kept && on_disk.fits_kept && !made.fits_kept);
            assert_eq!(again.e_corr.to_bits(), e0.to_bits(), "fits made again");
            // too small for the strips
            let small = m.strips_bytes - 1;
            let (tight, two) = go(StoragePolicy::Auto, small, &d).unwrap();
            close(tight.e_corr, e0, "under a small budget");
            // a pass takes up to half of the budget, so strips that are over it by one
            // byte take more than two; here the 19 orbitals go 5 at a time
            assert_eq!((two.n_strip_passes, two.strips_on_disk), (4, true));
            // each pass evaluates only what its own strips need
            let (one, all) = (st.n_eri3_shell_triples, two.n_eri3_shell_triples);
            assert!(all <= two.n_strip_passes as u64 * one, "{one} {all}");
            let skipping = DirectConfig {
                pair_skip: PairSkip::On,
                ..d.clone()
            };
            let (skip, _) = go(StoragePolicy::Auto, AMPLE, &skipping).unwrap();
            close(skip.e_corr, e0, "with proved pairs skipped");
        }
        let open = DirectConfig {
            aux_radius_bohr: 1e6,
            exact_gate: true,
            ..Default::default()
        };
        let (direct, _) = go(StoragePolicy::Auto, AMPLE, &open).unwrap();
        let in_core = pinned(|| {
            crate::lmp2_amplitude::amplitude_lmp2_with_virtuals(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &c.rhf,
                &smooth(AMPLE),
                &c.vvhv,
            )
        })
        .unwrap();
        close(direct.e_corr, in_core.e_corr, "in core");
    }

    /// With [`near_fit`], a threshold at which hexane's strips are larger than its pair
    /// blocks, the metric and one pair's scratch together: a budget below the strips
    /// then runs.
    const LOOSE: f64 = 1e-2;

    /// [`maps`] with small fits.
    fn near_fit() -> DirectConfig {
        DirectConfig {
            aux_radius_bohr: 5.0,
            ..maps()
        }
    }

    /// [`maps`] with every integral of the occupied gate.
    fn exact_maps() -> DirectConfig {
        DirectConfig {
            exact_gate: true,
            ..maps()
        }
    }

    /// One run of the smooth cutoff at `eps` under `policy` and `budget`.
    fn smooth_run(
        c: &Case,
        policy: StoragePolicy,
        budget: usize,
        eri3_pass: Eri3Pass,
    ) -> Result<(AmplitudeLmp2Result, DirectStats), FerricError> {
        smooth_run_at(c, (1e-3, maps()), policy, budget, eri3_pass)
    }

    fn smooth_run_at(
        c: &Case,
        (eps, maps): (f64, DirectConfig),
        policy: StoragePolicy,
        budget: usize,
        eri3_pass: Eri3Pass,
    ) -> Result<(AmplitudeLmp2Result, DirectStats), FerricError> {
        let cfg = AmplitudeLmp2Config {
            switch_ratio: 2.0,
            fock_screen: Some(1.0),
            ..lcfg(c, eps, budget)
        };
        let dcfg = DirectConfig { eri3_pass, ..maps };
        let op = Operator::coulomb();
        with_storage_policy(policy, || {
            amplitude_lmp2_direct_with_virtuals(
                &c.mol, &c.obs, &c.dfbs, op, &c.rhf, &cfg, &dcfg, &c.vvhv,
            )
        })
    }

    /// Where the strips are changes no bit at budgets that hold neither all strips
    /// nor the scratch the stages ask for: the slabs, the fits and the tiles of the gate
    /// follow from the shapes and the budget.
    #[test]
    fn the_place_of_the_strips_moves_no_bit_at_a_tight_budget() {
        let c = case(4);
        let mut compared = 0;
        for pass in [Eri3Pass::AuxMajor, Eri3Pass::Batches] {
            let (_, st) = pinned(|| smooth_run(&c, StoragePolicy::Auto, AMPLE, pass)).unwrap();
            let m = st.memory;
            for quarters in [9, 11, 13, 16, 20, 26, 34, 50] {
                let budget = 2 * m.metric_bytes + m.strips_bytes / 4 * quarters;
                let run = |policy| pinned(|| smooth_run(&c, policy, budget, pass));
                let (disk, on) = run(StoragePolicy::Disk).unwrap();
                assert!(on.strips_on_disk);
                let (mem, off) = match run(StoragePolicy::Memory) {
                    // the vectors of the solve do not fit in memory there
                    Err(FerricError::MemoryExhausted(_)) => continue,
                    r => r.unwrap(),
                };
                assert!(!off.strips_on_disk);
                let what = format!("{pass:?}, {quarters}/4 of the strips");
                assert_eq!(on.n_strip_passes, off.n_strip_passes, "{what}");
                assert_eq!(on.n_eri3_slabs, off.n_eri3_slabs, "{what}");
                assert_eq!(disk.e_corr.to_bits(), mem.e_corr.to_bits(), "{what}");
                compared += 1;
            }
        }
        assert!(compared >= 12, "{compared} budgets compared");
    }

    /// A scratch disk that has room when it is asked and fails when the strips are
    /// written, or whose folder cannot be written to, ends no run: the strips stay in
    /// memory with the same bits, and the record has it.
    #[test]
    fn a_scratch_disk_that_fails_leaves_the_strips_in_memory() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::choices::snapshot;
        use ferric_core::memory::pool;
        use ferric_tensors::store::scratch::{set_scratch_dir, with_room_for_writes};
        let c = case(4);
        let pass = Eri3Pass::AuxMajor;
        let (_, st) = pinned(|| smooth_run(&c, StoragePolicy::Auto, AMPLE, pass)).unwrap();
        let (m, plain) = (st.memory, st.strip_bytes_total as u64);
        let small = m.strips_bytes + 2 * m.metric_bytes + m.strips_bytes / 4 * 3;
        // Both budgets hold the vectors of the solve in memory but not the strips beside
        // the bound of the pair blocks, nor all fits beside the integrals of the pairs.
        for budget in [small + m.strips_bytes / 4, small] {
            let policy = StoragePolicy::Auto;
            let go = |room: u64| {
                pool::install_global(pool::MemoryPool::with_capacity_bytes(AMPLE));
                let r =
                    pinned(|| with_room_for_writes(room, || smooth_run(&c, policy, budget, pass)));
                let said = snapshot().into_iter().find(|c| c.site == robust::FITS_SITE);
                pool::clear_global();
                let (r, st) = r.unwrap();
                assert_eq!((st.n_strip_passes, st.fits_kept), (1, said.is_none()));
                let why = said.map(|c| c.chosen);
                (r.e_corr.to_bits(), st.strips_on_disk, why)
            };
            let (want, on_disk, why) = go(u64::MAX);
            assert!(on_disk && why.is_none());
            // nothing can be written, or the strips but not the fits
            for (room, some_on_disk) in [(0, false), (plain, true)] {
                let (bits, on_disk, why) = go(room);
                assert_eq!(bits, want, "{budget} bytes, room for {room} bytes");
                assert_eq!(
                    on_disk, some_on_disk,
                    "{budget} bytes, room for {room} bytes"
                );
                let why = why.unwrap();
                assert!(why.contains("the scratch disk failed"), "{why}");
            }
            set_scratch_dir(Some("/nonexistent-scratch".into()));
            let (bits, on_disk, why) = go(u64::MAX);
            set_scratch_dir(None);
            assert_eq!((bits, on_disk, why.is_some()), (want, false, true));
        }
    }

    /// So small a virtual radius leaves no virtual to any pair: nothing to correlate, and
    /// no shell of virtual functions for the integrals.
    #[test]
    fn no_virtual_in_reach_gives_no_energy() {
        let c = case(4);
        let maps = DirectConfig {
            virt_radius_bohr: Some(1e-12),
            ..near_fit()
        };
        for pass in [Eri3Pass::AuxMajor, Eri3Pass::Batches] {
            let maps = (1e-4, maps.clone());
            let (r, _) = smooth_run_at(&c, maps, StoragePolicy::Auto, AMPLE, pass).unwrap();
            assert_eq!(r.e_corr, 0.0, "{pass:?}");
        }
    }

    #[test]
    fn a_scratch_disk_that_fails_leaves_hexane_in_memory() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::choices::{snapshot, OVER_BUDGET_SITE};
        use ferric_core::memory::pool;
        use ferric_tensors::store::scratch::{set_scratch_dir, with_room_for_writes};
        let c = case(6);
        let pass = Eri3Pass::AuxMajor;
        let near = |exact_gate| DirectConfig {
            exact_gate,
            ..near_fit()
        };
        let (_, st) =
            pinned(|| smooth_run_at(&c, (LOOSE, near(true)), StoragePolicy::Auto, AMPLE, pass))
                .unwrap();
        let (m, all_strips) = (st.memory, st.strip_bytes_total);
        // the budget of a run whose strips do not fit, and of one whose fits do not; the
        // estimates of the default gate need more than those also with a disk that works
        for (budget, one_pass, exact) in [
            (m.strips_bytes - 1, false, true),
            (m.strips_bytes + 1, true, true),
            (7_000_000, true, false),
        ] {
            let go = |room: u64| {
                pool::install_global(pool::MemoryPool::with_capacity_bytes(AMPLE));
                let run =
                    || smooth_run_at(&c, (LOOSE, near(exact)), StoragePolicy::Auto, budget, pass);
                let r = pinned(|| with_room_for_writes(room, run));
                let said = snapshot().into_iter().find(|c| c.site == OVER_BUDGET_SITE);
                pool::clear_global();
                let (r, st) = r.unwrap();
                assert_eq!(st.n_strip_passes == 1, one_pass);
                // wherever they are, and made in parts or not
                assert_eq!(st.strip_bytes_total, all_strips);
                let why = said.and_then(|c| c.fitted);
                (r.e_corr.to_bits(), st.strips_on_disk, why)
            };
            let (want, on_disk, why) = go(u64::MAX);
            assert!(on_disk && why.is_none());
            let failed = |(bits, on_disk, why): (u64, bool, Option<String>)| {
                assert_eq!((bits, on_disk), (want, false), "one pass: {one_pass}");
                assert!(why.is_some_and(|w| w.contains("the scratch disk failed")));
            };
            failed(go(0));
            set_scratch_dir(Some("/nonexistent-scratch".into()));
            let r = go(u64::MAX);
            set_scratch_dir(None);
            failed(r);
        }
    }

    /// The ungated assembly (the historical code path) and its ragged system.
    fn ungated(c: &Case, eps: f64) -> (Ragged, f64) {
        pinned(|| {
            // the production localization (λ-Boys at the config's λ)
            let lam = lcfg(c, eps, AMPLE).lambda_boys_spec();
            let spaces =
                localized_spaces_lambda(&c.mol, &c.obs, &c.rhf, c.nc, &c.vvhv, lam).unwrap();
            let (rg, _, _) = assemble_ragged_direct_local(
                &c.mol,
                &c.obs,
                &c.dfbs,
                Operator::coulomb(),
                &spaces,
                lcfg(c, eps, AMPLE).cutoff(),
                1.0,
                None,
                &maps(),
            )
            .unwrap();
            let r = solve_and_count(
                &rg,
                &spaces.f_oo,
                &spaces.f_vv,
                c.rhf.energy,
                &lcfg(c, eps, AMPLE),
                &c.vvhv,
                spaces.no,
                spaces.nv,
                "test",
            )
            .unwrap();
            (rg, r.e_corr)
        })
    }

    const AMPLE: usize = 1 << 40;

    fn exhausted(r: Result<(AmplitudeLmp2Result, DirectStats), FerricError>) -> String {
        match r {
            Err(FerricError::MemoryExhausted(m)) => m,
            Err(e) => panic!("expected MemoryExhausted, got {e}"),
            Ok((r, _)) => panic!("expected MemoryExhausted, ran to E = {}", r.e_corr),
        }
    }

    /// ε = 0: the pre-flight's PCG vector is the solve's to the byte and its
    /// pair-block bytes are the ragged system's to within the index maps and
    /// Vec capacity slack; an ample budget is bit-identical to the ungated
    /// assembly.
    #[test]
    fn eps_zero_estimate_is_exact_and_ample_budget_is_inert() {
        let c = case(6);
        let (rg, e_ungated) = ungated(&c, 0.0);
        let (r, st) = run(&c, 0.0, AMPLE, &maps()).unwrap();
        let est = st.memory;
        assert!(est.exact);
        assert_eq!(est.pcg_vector_bytes, amplitude_vector_bytes(&rg));
        let worker = crate::pair_product::worker_bytes(&rg);
        assert_eq!(est.matvec_worker_bytes, worker);
        let heap = rg.heap_bytes();
        let rel = (heap as f64 - est.pair_block_bytes as f64).abs() / heap as f64;
        eprintln!(
            "C6 eps=0: est pair blocks {} vs heap {heap} (rel {rel:.2e}), vector {}, peak {}",
            est.pair_block_bytes,
            est.pcg_vector_bytes,
            est.resident_peak()
        );
        assert!(rel < 0.02, "pair-block estimate off by {rel:.3e}");
        assert_eq!(r.e_corr.to_bits(), e_ungated.to_bits());
    }

    /// The level shift of a smooth cutoff is part of the blocks and of their bound.
    #[test]
    fn a_level_shift_is_part_of_the_pair_block_bound() {
        let (smooth, _) = ungated(&case(6), 1e-4);
        assert!(smooth.shift_bytes() > 0);
        for pb in &smooth.pairs {
            let held = std::mem::size_of::<PairBlock>() + pb.heap_bytes();
            let n = pb.da.len();
            assert!(held <= pair_bytes(n, smooth.f_vv.nrows(), n * (n + 1) / 2));
            assert!(pb.denom.shift.len() <= n * (n + 1) / 2);
        }
    }

    /// The stage-5 strips on scratch disk (storage policy `disk`, and
    /// `recompute`, which stores what it cannot regenerate) give the in-memory
    /// energy to the bit, at ε = 0 and ε > 0 (every strip read goes
    /// through the disk store: the κ screen, the pair-skip tables and the
    /// fits).
    #[test]
    fn strips_on_disk_give_the_in_memory_energy_bitwise() {
        let c = case(6);
        for eps in [0.0, 1e-3] {
            let go = |policy| {
                pinned(|| {
                    with_storage_policy(policy, || {
                        let before = STRIPS_STORED.with(std::cell::Cell::get);
                        let r = amplitude_lmp2_direct_with_virtuals(
                            &c.mol,
                            &c.obs,
                            &c.dfbs,
                            Operator::coulomb(),
                            &c.rhf,
                            &lcfg(&c, eps, AMPLE),
                            &maps(),
                            &c.vvhv,
                        )
                        .unwrap();
                        (
                            r.0.e_corr,
                            STRIPS_STORED.with(std::cell::Cell::get) - before,
                        )
                    })
                })
            };
            let (e_mem, n_mem) = go(StoragePolicy::Memory);
            assert_eq!(n_mem, 0, "eps {eps}: strips left memory");
            // The strips are not recomputable, so `recompute` stores them on disk.
            for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
                let (e, n) = go(policy);
                assert_eq!(n, 1, "eps {eps}, {policy:?}: strips not on disk");
                assert_eq!(e_mem.to_bits(), e.to_bits(), "eps {eps}, {policy:?}");
            }
        }
    }

    /// ε > 0 under an ample budget: bit-identical to the ungated assembly.
    #[test]
    fn finite_eps_ample_budget_is_bit_identical_to_ungated() {
        let c = case(6);
        let (_, e_ungated) = ungated(&c, 1e-3);
        let (r, _) = run(&c, 1e-3, AMPLE, &maps()).unwrap();
        assert_eq!(r.e_corr.to_bits(), e_ungated.to_bits());
    }

    /// Under the least budget, with the strips on disk, the local fits made for one pair
    /// at a time and a budget-sized part of the strips per pass, the energy is that of
    /// the ample budget to rounding, and the same to the bit on any number of threads.
    /// Under a budget that does not hold the fits each is made once where scratch disk
    /// takes them. With `storage = "memory"` they are made again, and the record says
    /// so.
    #[test]
    fn fits_are_made_once_unless_the_disk_is_ruled_out() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::choices::snapshot;
        use ferric_core::memory::pool;
        let c = case(4);
        let pass = Eri3Pass::AuxMajor;
        let (_, st) = pinned(|| smooth_run(&c, StoragePolicy::Auto, AMPLE, pass)).unwrap();
        // the valence orbitals of butane
        let once = 13;
        assert_eq!((st.n_fit_solves, st.fits_kept), (once, true));
        let m = st.memory;
        let budget = m.strips_bytes / 4 * 9 + 2 * m.metric_bytes;
        let go = |policy| {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(AMPLE));
            let r = pinned(|| smooth_run(&c, policy, budget, pass));
            let said = snapshot().into_iter().any(|c| c.site == robust::FITS_SITE);
            pool::clear_global();
            let (r, st) = r.unwrap();
            (r.e_corr.to_bits(), st, said)
        };
        let (bits, st, said) = go(StoragePolicy::Auto);
        assert_eq!((st.n_fit_solves, st.fits_kept, said), (once, true, false));
        // the strips on disk leave room for more than one product of pairs at a time
        assert!(st.strips_on_disk && st.pair_products_at_once > 1);
        let (again, st, said) = go(StoragePolicy::Memory);
        assert!(!st.fits_kept && st.n_fit_solves > once && said);
        assert_eq!(again, bits);
    }

    /// The blocks of every pair of butane against the equations of the book (section
    /// 13.8) written out on whole matrices: `X_i` the explicit inverse of
    /// `γVγ + u V_0` over every aux function, `c_i = γ X_i γ B_i` and
    /// `J_ij = c_iᵀ B_j + B_iᵀ c_j − c_iᵀ V c_j`, with the distances, the switch, the
    /// metric and the integrals taken from no code of the local fit.
    #[test]
    fn the_blocks_of_a_molecule_are_the_robust_fit_by_explicit_inverse() {
        use ferric_integrals::threeindex::{coulomb_metric_2c, eri3_tensor};
        use ndarray::{Array1, Axis};
        use ndarray_linalg::Inverse;
        const NEAR: f64 = 5.0;
        const BAR: f64 = 1e-12;
        let c = case(4);
        let op = Operator::coulomb();
        let cfg = lcfg(&c, 0.0, AMPLE);
        let spaces = localized_spaces_lambda(
            &c.mol,
            &c.obs,
            &c.rhf,
            c.nc,
            &c.vvhv,
            cfg.lambda_boys_spec(),
        )
        .unwrap();
        let v = coulomb_metric_2c(op, &c.dfbs).unwrap();
        let ao = eri3_tensor(op, &c.obs, &c.dfbs).unwrap();
        let (naux, nao) = (v.nrows(), c.obs.nbasis());
        let (dims, offs, atom) = (
            c.dfbs.shell_dims(),
            c.dfbs.shell_offsets(),
            c.dfbs.shell_to_atom(),
        );
        let mut in_window = 0;
        let fits: Vec<(Array2<f64>, Array2<f64>)> = (0..spaces.no)
            .map(|i| {
                let ci = spaces.c_locc.column(i);
                let half = ao.map_axis(Axis(1), |row| row.dot(&ci));
                assert_eq!(half.dim(), (naux, nao));
                let b = half.dot(&spaces.c_vloc);
                let mut gamma = Array1::<f64>::zeros(naux);
                let mut block = Array2::<f64>::zeros((naux, naux));
                for (p, &a) in atom.iter().enumerate() {
                    let a = &c.mol.atoms[a];
                    let to = [a.x, a.y, a.zpos];
                    let r2: f64 = (0..3)
                        .map(|k| (to[k] - spaces.occ_centers[(i, k)]).powi(2))
                        .sum();
                    let x = ((r2.sqrt() - NEAR) / (0.3 * NEAR)).clamp(0.0, 1.0);
                    let u = (x.powi(3) * (10.0 - 15.0 * x + 6.0 * x * x)).powi(2);
                    in_window += usize::from(u > 0.0 && u < 1.0);
                    let of = offs[p]..offs[p] + dims[p];
                    gamma
                        .slice_mut(s![of.clone()])
                        .fill((1.0 - u).max(0.0).sqrt());
                    let own = &v.slice(s![of.clone(), of.clone()]) * u;
                    block.slice_mut(s![of.clone(), of]).assign(&own);
                }
                let scaled = |m: &Array2<f64>| m * &gamma.view().insert_axis(Axis(1));
                let gvg = scaled(&v) * &gamma;
                let x = (gvg + block).inv().unwrap();
                (scaled(&x.dot(&scaled(&b))), b)
            })
            .collect();
        assert!(in_window > 0, "no shell lies in a window");
        let maps = DirectConfig {
            aux_radius_bohr: NEAR,
            ..Default::default()
        };
        let (mut rg, _, _) = pinned(|| {
            assemble_ragged_direct_local(
                &c.mol,
                &c.obs,
                &c.dfbs,
                op,
                &spaces,
                cfg.cutoff(),
                1.0,
                None,
                &maps,
            )
        })
        .unwrap();
        assert_eq!(rg.pairs.len(), spaces.no * (spaces.no + 1) / 2);
        let off = |pair: &PairBlock| {
            assert_eq!(pair.j_blk.dim(), (spaces.nv, spaces.nv));
            let ((ci, bi), (cj, bj)) = (&fits[pair.i], &fits[pair.j]);
            let want = ci.t().dot(bj) + bi.t().dot(cj) - ci.t().dot(&v).dot(cj);
            let d = &pair.j_blk - &want;
            d.iter().fold(0.0f64, |m, x| m.max(x.abs()))
        };
        let largest = rg.pairs.iter().map(off).fold(0.0, f64::max);
        eprintln!("largest deviation of a pair: {largest:.1e}");
        assert!(largest < BAR, "{largest:.1e}");
        // one wrong element of one pair is caught, and in that pair alone
        let wrong = rg.pairs.len() / 3;
        rg.pairs[wrong].j_blk[(1, 2)] += 10.0 * BAR;
        let caught: Vec<usize> = (0..rg.pairs.len())
            .filter(|&p| off(&rg.pairs[p]) >= BAR)
            .collect();
        assert_eq!(caught, [wrong]);
    }

    /// With `storage = "memory"` the integrals of the pairs are made row by row and kept, so
    /// the fits are made again for each block of occupieds and not for every tile and pair:
    /// 1045 times at the smallest of these budgets before. The energy has the bits of the
    /// run at the same budget that may use the disk, where each is made once. The estimates of
    /// the sketched gate read every fit twice before.
    #[test]
    fn rows_of_integrals_need_few_fits_and_move_no_bit() {
        let c = case(6);
        let pass = Eri3Pass::AuxMajor;
        let runs = [
            (10_486_000, 190, exact_maps()),
            (13_000_000, 57, exact_maps()),
            (20_000_000, 19, exact_maps()),
            (10_486_000, 38 + 190, maps()),
            (13_000_000, 38 + 57, maps()),
            (20_000_000, 38 + 19, maps()),
        ];
        for (budget, most, maps) in runs {
            let at = |policy| smooth_run_at(&c, (1e-3, maps.clone()), policy, budget, pass);
            let go = |policy| pinned(|| at(policy)).unwrap();
            let (want, disk) = go(StoragePolicy::Auto);
            let (got, st) = go(StoragePolicy::Memory);
            eprintln!(
                "[rows] {budget}: {} fits, disk {}",
                st.n_fit_solves, disk.n_fit_solves
            );
            assert_eq!(
                got.e_corr.to_bits(),
                want.e_corr.to_bits(),
                "{budget} bytes"
            );
            assert_eq!((disk.n_fit_solves, st.strips_on_disk), (19, false));
            assert!(
                st.n_fit_solves <= most,
                "{} fits at {budget} bytes",
                st.n_fit_solves
            );
            assert_eq!(st.fits_kept, st.n_fit_solves == 19);
            // a disk that takes nothing leaves the strips in memory, and the same order
            let full = || at(StoragePolicy::Auto);
            let full = || ferric_tensors::store::scratch::with_room_for_writes(0, full);
            let (got, full) = pinned(full).unwrap();
            assert_eq!(
                got.e_corr.to_bits(),
                want.e_corr.to_bits(),
                "{budget}, no disk"
            );
            assert!(
                full.n_fit_solves <= most,
                "{} fits, no disk",
                full.n_fit_solves
            );
        }
    }

    /// The integrals left out by their estimated norms move the energy by less than 1e-7
    /// Hartree, and it has the same bits wherever they and the fits are and on any number of
    /// threads: in memory, on scratch disk, and made again for every reader.
    #[test]
    fn the_sketched_gate_has_one_energy_in_every_place() {
        let c = case(6);
        let go = |policy, budget, threads, exact_gate| {
            let maps = DirectConfig {
                exact_gate,
                ..fixed_slab_maps()
            };
            let pass = Eri3Pass::AuxMajor;
            let run = || smooth_run_at(&c, (1e-4, maps), policy, budget, pass);
            on_threads(threads, run).unwrap().0.e_corr
        };
        let exact = go(StoragePolicy::Auto, AMPLE, 2, true);
        let want = go(StoragePolicy::Memory, AMPLE, 2, false);
        eprintln!("sketched - exact {:.1e} Ha", want - exact);
        assert_ne!(want.to_bits(), exact.to_bits(), "nothing was left out");
        assert!((want - exact).abs() < 1e-7);
        for policy in [
            StoragePolicy::Memory,
            StoragePolicy::Disk,
            StoragePolicy::Recompute,
        ] {
            for threads in [1, 3] {
                let e = go(policy, AMPLE, threads, false);
                assert_eq!(e.to_bits(), want.to_bits(), "{policy:?}, {threads}");
            }
        }
    }

    /// The largest step of the sketched minus the exact gate along a path of 13 points, and
    /// the largest second difference of the sketched gate minus canonical RI-MP2.
    fn largest_steps(eps: f64, at: impl Fn(f64) -> Case) -> (f64, f64) {
        let energies = |step: usize| {
            let c = at(0.002 * step as f64);
            let go = |exact_gate: bool| {
                let cfg = AmplitudeLmp2Config {
                    compute_reference: !exact_gate,
                    cg_rtol: Some(1e-10),
                    ..AmplitudeLmp2Config::production(eps, c.nc, Some(AMPLE))
                };
                let maps = DirectConfig {
                    exact_gate,
                    ..DirectConfig::production()
                };
                let op = Operator::coulomb();
                let run = || {
                    amplitude_lmp2_direct_with_virtuals(
                        &c.mol, &c.obs, &c.dfbs, op, &c.rhf, &cfg, &maps, &c.vvhv,
                    )
                };
                pinned(run).unwrap().0
            };
            let (new, exact) = (go(false), go(true));
            (
                new.e_corr - exact.e_corr,
                new.e_corr - new.e_corr_canonical_ri,
            )
        };
        let of: Vec<(f64, f64)> = (0..13).map(energies).collect();
        let step = of.windows(2).map(|w| (w[1].0 - w[0].0).abs());
        let bend = of
            .windows(3)
            .map(|w| (w[2].1 - 2.0 * w[1].1 + w[0].1).abs());
        let out = (step.fold(0.0, f64::max), bend.fold(0.0, f64::max));
        eprintln!(
            "eps {eps:.0e}: sketched - exact, second difference {:.1e} {:.1e} Ha",
            out.0, out.1
        );
        out
    }

    /// Ethane in cc-pVDZ along its C-C bond at ε = 2e-5: no step above 1e-7 Hartree. Every
    /// row of so small a molecule is above the cut; see the next test for rows that cross it.
    #[test]
    fn the_sketched_gate_makes_no_step_as_ethane_stretches() {
        let (step, bend) = largest_steps(2e-5, |d| {
            let half = 0.5 * (1.52 + d);
            let mut xyz = format!("8\nethane\nC 0 0 {half}\nC 0 0 {}\n", -half);
            for h in 0..6 {
                let (side, turn) = if h < 3 { (1.0, 0.0) } else { (-1.0, 1.0) };
                let phi = std::f64::consts::FRAC_PI_3 * (2.0 * h as f64 + turn);
                let (x, y) = (1.018 * phi.cos(), 1.018 * phi.sin());
                xyz += &format!("H {x} {y} {}\n", side * (half + 0.394));
            }
            case_of(Molecule::parse_xyz(&xyz, 0, 1).unwrap(), "cc-pvdz", 2)
        });
        assert!(step < 1e-7 && bend < 1e-7, "{step:.1e} {bend:.1e}");
    }

    /// Butane in 6-31G along its central bond at ε = 1e-3, where rows of integrals cross the
    /// cut.
    #[test]
    fn rows_that_cross_the_cut_make_no_step_as_butane_stretches() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/alkane_4.xyz"
        );
        let text = std::fs::read_to_string(path).unwrap();
        let (step, bend) = largest_steps(1e-3, |d| {
            let mut mol = Molecule::parse_xyz(&text, 0, 1).unwrap();
            let bohr = d * ferric_core::units::ANGSTROM_TO_BOHR;
            for a in mol.atoms.iter_mut().filter(|a| a.x > 3.5) {
                a.x += 0.8165 * bohr;
                a.y -= 0.5774 * bohr;
            }
            case_of(mol, "6-31g", 4)
        });
        assert!(step > 0.0, "nothing crossed the cut");
        assert!(step < 1e-7 && bend < 1e-7, "{step:.1e} {bend:.1e}");
    }

    /// A budget that holds the metric and the largest pair but no tile of the occupied gate:
    /// the run goes on, and its record says why it is over. The least budget of the sketched
    /// gate is not above that of the exact one.
    #[test]
    fn a_tile_the_budget_does_not_hold_is_recorded() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::choices::{snapshot, OVER_BUDGET_SITE};
        use ferric_core::memory::pool;
        let c = case(4);
        let run = |budget: usize, exact_gate: bool| {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(AMPLE));
            let maps = DirectConfig {
                exact_gate,
                ..near_fit()
            };
            let at = (LOOSE, maps);
            let go = || smooth_run_at(&c, at, StoragePolicy::Disk, budget, Eri3Pass::AuxMajor);
            let r = pinned(go);
            let said = snapshot().into_iter().find(|c| c.site == OVER_BUDGET_SITE);
            pool::clear_global();
            (r.map(|r| r.0.e_corr.to_bits()), said.and_then(|c| c.fitted))
        };
        let least = [true, false].map(|exact| {
            let (want, said) = run(AMPLE, exact);
            assert_eq!(said, None);
            // the least budget of the run, to 1 %
            let (mut lo, mut hi) = (1e5, 1e7);
            while hi / lo > 1.01 {
                let mid = f64::sqrt(lo * hi);
                match run(mid as usize, exact).0 {
                    Ok(_) => hi = mid,
                    Err(_) => lo = mid,
                }
            }
            let (got, said) = run(hi as usize, exact);
            eprintln!("[least] exact {exact}: {hi:.0}, {said:?}");
            let off = f64::from_bits(got.unwrap()) - f64::from_bits(want.unwrap());
            assert!(off.abs() < 1e-10, "{off:.1e}");
            (hi, said)
        });
        let said = least[0].1.as_ref();
        assert!(said.is_some_and(|w| w.contains("a tile of its occupied gate")));
        assert!(least[1].0 <= least[0].0 * 1.001, "{least:?}");
    }

    /// The bounds of the pair skip read every fit. Where none stays, the integrals of the
    /// pairs make each a second time, in one block too.
    #[test]
    fn fits_made_for_the_pair_bounds_count_as_made() {
        let c = case(4);
        let go = |pair_skip| {
            let maps = DirectConfig {
                pair_skip,
                ..exact_maps()
            };
            let run = || {
                let policy = StoragePolicy::Memory;
                smooth_run_at(&c, (1e-3, maps), policy, 6_100_000, Eri3Pass::AuxMajor)
            };
            let st = pinned(run).unwrap().1;
            (st.n_fit_solves, st.fits_kept)
        };
        assert_eq!(go(PairSkip::Off), (13, true));
        assert_eq!(go(PairSkip::On), (26, false));
    }

    /// The strips in memory go with the last pair or row of integrals that reads them, so a
    /// run that keeps them there needs less than all strips and all blocks: budgets below
    /// that sum still run, to the same bits. The larger one holds the integrals of the pairs
    /// in place of the strips, under the smaller one the pairs read the strips.
    #[test]
    fn strips_in_memory_go_with_their_last_pair() {
        let c = case(6);
        let pass = Eri3Pass::AuxMajor;
        let at = |budget| {
            let policy = StoragePolicy::Memory;
            smooth_run_at(&c, (1e-3, exact_maps()), policy, budget, pass)
        };
        let go = |budget| pinned(|| at(budget)).unwrap();
        let (want, _) = go(AMPLE);
        let blocks = ungated(&c, 1e-3).0.heap_bytes();
        for (budget, rows) in [(10_486_000, true), (9_800_000, false)] {
            let (got, st) = go(budget);
            assert!(!st.strips_on_disk);
            assert_eq!(st.n_fit_solves < 200, rows, "{} fits", st.n_fit_solves);
            let m = st.memory;
            let all = m.strips_bytes + m.metric_bytes + st.pair_scratch_bytes_max + blocks;
            assert!(all > budget, "{all} bytes for everything");
            assert_eq!(got.e_corr.to_bits(), want.e_corr.to_bits());
        }
        let strip = Strip::zeros(vec![0, 1], vec![0, 1, 2], 2, 3);
        assert_eq!((strip.forget(), strip.values().len()), (48, 0));
        assert!(strip.with_b(|_| ()).is_err());
        assert!(Strip::columns(&[&strip], &[vec![0]], Pass::Pair).is_err());
    }

    #[test]
    fn the_least_budget_gives_the_same_energy() {
        let c = case(6);
        for (eps, fock_screen) in [(0.0, None), (1e-3, None), (1e-3, Some(1.0))] {
            let go = |budget: usize| {
                let cfg = AmplitudeLmp2Config {
                    fock_screen,
                    ..lcfg(&c, eps, budget)
                };
                let run = || {
                    amplitude_lmp2_direct_with_virtuals(
                        &c.mol,
                        &c.obs,
                        &c.dfbs,
                        Operator::coulomb(),
                        &c.rhf,
                        &cfg,
                        &near_fit(),
                        &c.vvhv,
                    )
                };
                with_storage_policy(StoragePolicy::Auto, run)
            };
            let (r0, s0) = pinned(|| go(AMPLE)).unwrap();
            assert!(s0.fits_kept && !s0.strips_on_disk && s0.n_strip_passes == 1);
            let (r1, _) = on_threads(3, || go(AMPLE)).unwrap();
            assert_eq!(
                r1.e_corr.to_bits(),
                r0.e_corr.to_bits(),
                "eps {eps}: threads"
            );
            let (est, blocks) = (s0.memory, ungated(&c, eps).0.heap_bytes());
            let fits = est.fits_peak() - est.pair_block_bytes + blocks;
            // the solve's vectors are bounds at ε > 0
            let least = match eps > 0.0 {
                false => fits.max(est.solve_peak()),
                true => fits,
            };
            let budget = least / 20 * 21;
            let energies = [1, 3].map(|threads| {
                let (r, s) = on_threads(threads, || go(budget)).unwrap();
                // at eps = 0 the solve needs more than the strips
                let solve = eps == 0.0;
                assert!(
                    s.strips_on_disk || solve,
                    "eps {eps}: {budget} B hold the strips"
                );
                r.e_corr
            });
            let dev = (energies[0] - r0.e_corr).abs();
            eprintln!("eps {eps}: {budget} B, {dev:.1e} Ha off");
            assert!(dev < 1e-11, "eps {eps}: {dev:.1e} Ha off");
            let bits = energies.map(f64::to_bits);
            assert_eq!(bits, [bits[0]; 2], "eps {eps}: the thread count");
        }
    }

    /// ε = 0 one byte under the exact estimate refuses before any integral; 2% over it
    /// (the estimate's slack against the heap count) still runs, to round-off: the
    /// strips are made in parts.
    #[test]
    fn eps_zero_over_budget_refuses_up_front() {
        let c = case(6);
        let (r0, st) = run(&c, 0.0, AMPLE, &maps()).unwrap();
        let peak = st.memory.resident_peak();
        let msg = exhausted(run(&c, 0.0, st.memory.resident_peak() - 1, &maps()));
        assert!(msg.contains("before any integral"), "{msg}");
        assert!(msg.contains("budget_gb") && msg.contains("eps"), "{msg}");
        let (tight, _) = run(&c, 0.0, peak + peak / 50, &maps()).unwrap();
        let dev = (tight.e_corr - r0.e_corr).abs();
        assert!(dev < 1e-13, "tight budget {dev:.1e} Eh off");
    }

    /// ε > 0: the candidate bound is loose, so the pre-flight must NOT refuse
    /// on it (a budget at the true footprint runs) and the charge-as-built
    /// gate must stop a budget under the true footprint.
    #[test]
    fn finite_eps_charge_gate_refuses_only_the_true_overshoot() {
        // `solve_resident_bytes` is the in-memory solve's, so the gate must
        // charge that one too.
        let run = |c: &Case, eps, budget, d: &DirectConfig| {
            run_under(StoragePolicy::Memory, c, eps, budget, d)
        };
        let c = case(6);
        let maps = fixed_slab_maps();
        let (r0, st) = run(&c, 1e-3, AMPLE, &maps).unwrap();
        let est = st.memory;
        assert!(!est.exact);
        let base = est.strips_bytes + est.metric_bytes;
        // Everything the gate charges, at its true size: an upper bound on
        // both the stage-5 resident set and the solve's.
        let truth = base + st.pair_scratch_bytes_max + r0.solve_resident_bytes;
        assert!(
            est.resident_peak() > truth,
            "the bound {} must be loose against the true footprint {truth} for this test \
             to reach the charge gate",
            est.resident_peak()
        );
        let (r1, _) = run(&c, 1e-3, truth, &maps).unwrap();
        assert_eq!(r1.e_corr.to_bits(), r0.e_corr.to_bits());
        let solve_only = r0.solve_resident_bytes;
        let tight = base.max(solve_only / 2);
        let msg = exhausted(run(&c, 1e-3, tight, &maps));
        assert!(msg.contains("during the pair fits"), "{msg}");
    }

    /// The stage-3 slab blocking: a one-byte scratch cap (one aux shell per
    /// slab) gives the energy of the default cap, through more slabs.
    #[test]
    fn stage3_slab_blocking_matches_unblocked() {
        let c = case(6);
        let (r0, s0) = run(&c, 1e-3, AMPLE, &maps()).unwrap();
        let tiny = DirectConfig {
            scratch_budget_bytes: 1,
            ..maps()
        };
        let (r1, s1) = run(&c, 1e-3, AMPLE, &tiny).unwrap();
        eprintln!(
            "slabs: default {} vs tiny {}",
            s0.n_eri3_slabs, s1.n_eri3_slabs
        );
        assert!(s1.n_eri3_slabs > s0.n_eri3_slabs, "blocking never engaged");
        assert!(
            (r1.e_corr - r0.e_corr).abs() <= 1e-10,
            "blocked {:.15} vs unblocked {:.15}",
            r1.e_corr,
            r0.e_corr
        );
    }

    /// The budget lowers the stage-3 scratch to what it leaves beside the
    /// strips, and never raises it.
    #[test]
    fn stage3_scratch_follows_the_budget() {
        assert_eq!(stage3_scratch(2 << 30, AMPLE, 1000), 2 << 30);
        assert_eq!(stage3_scratch(2 << 30, 5000, 1000), 4000);
        assert_eq!(stage3_scratch(2 << 30, 500, 1000), 1);
    }
}
