//! Memory-budgeted aux-blocked 3-index (P|μν) integral source.
//!
//! Serves RAW (un-dressed) 3-center integrals in aux-blocks under a fixed byte
//! budget. In-core when the full tensor fits the budget; disk-spill otherwise.
//! Consumers apply their own metric (V^{-1} for J, V^{-1/2} for K).

pub mod dressed_packed;
pub mod f32_store;
pub mod jk_storage;
pub mod pair_screen;
pub use dressed_packed::{DressedLayout, DressedRows, PackedDressOutcome};
pub use f32_store::{
    local_f32_vote, F32Declined, F32Outcome, F32Rounding, F32Vote, F32_UNDERFLOW_ABS,
};
pub use jk_storage::{jk_storage, set_jk_storage, validate_jk_storage, JkStorage};
pub use pair_screen::PairScreen;

use crate::basis_bridge::PreparedBasis;
use crate::operator::Operator;
use crate::shell_pairs::packed_len;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::BudgetResolution;
use ferric_core::FerricError;
use ferric_tensors::store::{self, scratch, SlabFile};
use ndarray::{Array2, Array3, ArrayView3};

/// A 3-index tensor that did not get the storage the budget alone would give
/// it: a dressed band that fits the budget but not beside what is resident
/// (spilled), or a raw tensor no memory tier holds (spilled or recomputed
/// every pass). These change only cost, never a number a converged run
/// reports beyond the reassociation floor, but a run that is slow for this
/// reason must be able to say so after the fact, so each is handed to the
/// [`set_tier_drop_hook`] (the SCF writes it to the run log) besides stderr.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierDrop {
    /// Which tensor (`"raw (P|mn)"`, `"dressed B[P,mn]"`).
    pub tensor: &'static str,
    /// The tier taken (`Tier::name`).
    pub tier: &'static str,
    /// Bytes the tensor would hold in core.
    pub bytes: usize,
    /// The budget it was decided against.
    pub budget_bytes: usize,
    /// Why (`"budget"`: no memory tier fits the budget; `"pool"`: fits the
    /// budget, not beside what is resident).
    pub reason: &'static str,
}

static TIER_DROP_HOOK: std::sync::OnceLock<fn(&TierDrop)> = std::sync::OnceLock::new();

/// Install the process-wide receiver of [`TierDrop`]s (first call wins). The
/// integrals crate cannot see the SCF's run log, so the SCF installs this.
pub fn set_tier_drop_hook(hook: fn(&TierDrop)) {
    let _ = TIER_DROP_HOOK.set(hook);
}

/// Hand a [`TierDrop`] to the hook, if one is installed.
fn report_tier_drop(drop: TierDrop) {
    if let Some(hook) = TIER_DROP_HOOK.get() {
        hook(&drop);
    }
}

/// `FERRIC_OOC_TRACE` descriptor: 3-index in-core/spill decision trace (env-only
/// debug toggle). `=0`/`false`/`off` disable it (any other value enables it).
static OOC_TRACE: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_OOC_TRACE",
    default: false,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};
fn ooc_trace() -> bool {
    OOC_TRACE.toggle()
}

/// Largest number of aux rows whose (block_naux × nao × nao × 8) bytes fit the
/// budget; at least 1 (a single aux row must always be representable).
fn block_naux_for(budget_bytes: usize, nao: usize) -> usize {
    let row_bytes = nao.saturating_mul(nao).saturating_mul(8).max(1);
    (budget_bytes / row_bytes).max(1)
}

/// Spill-path block size honoring the double-buffered pipeline: the compute
/// thread holds one block (N+1) while the write thread holds another (N), so at
/// most TWO blocks are resident at once. Sizing each block to *half* the budget
/// keeps that pair inside the ceiling. The `scratch` read-back buffer allocated
/// for `DiskSpill` is one block of the same size, so a later streaming pass
/// (one live scratch block) also stays well within budget.
fn spill_block_naux_for(budget_bytes: usize, nao: usize) -> usize {
    block_naux_for(budget_bytes / 2, nao)
}

/// What the shared pool has free; without a pool, no bound.
fn pool_room() -> usize {
    ferric_core::memory::pool::global_available_bytes().unwrap_or(usize::MAX)
}

/// Aux rows per fold of a consumer that sums over the aux index with one GEMM
/// per piece ([`ThreeIndexSource::for_each_block_on_grid`]).
pub const AUX_FOLD_GRID: usize = 64;

/// What one read-back pass of a spilled source holds at `rows` aux rows per
/// block ([`stream_spill`]): the unpacked block and the packed rows it is
/// unpacked from.
fn spill_read_bytes(rows: usize, nao: usize) -> usize {
    let row = nao.saturating_mul(nao).saturating_add(packed_len(nao));
    rows.saturating_mul(row).saturating_mul(8)
}

/// What the spill build holds: the unpacked block being written and the one
/// being computed, or the whole band when that is less.
fn spill_build_bytes(band: usize, block_naux: usize, nao: usize) -> usize {
    band.min(block_naux.saturating_mul(2))
        .saturating_mul(nao.saturating_mul(nao))
        .saturating_mul(8)
}

/// [`spill_block_naux_for`], at most `rows`, for a spill or recompute source
/// about to run at that width over `rows` aux rows: a collapse to one aux row per block is
/// reported ([`ferric_core::memory::warn_width_collapsed`]). Probes and plans
/// call [`spill_block_naux_for`] itself.
///
/// Sized from what the pool has free as well as from the budget: the tier is
/// often this one BECAUSE other tensors hold the pool. The width reaches no
/// result: the integrals are written once per element, and every consumer that
/// folds over aux rows does so on a grid of its own
/// ([`ThreeIndexSource::for_each_block_on_grid`]).
fn running_spill_block_naux(budget_bytes: usize, nao: usize, rows: usize) -> usize {
    let budget_bytes = budget_bytes.min(pool_room());
    let block = spill_block_naux_for(budget_bytes, nao);
    if block == 1 && rows > 1 {
        ferric_core::memory::warn_width_collapsed(
            "DF 3-index spill/recompute block",
            block,
            rows,
            budget_bytes,
            "one auxiliary row per block, every pass",
        );
    }
    block.min(rows.max(1))
}

/// The tier [`ThreeIndexSource::build_band`] takes for a band of `band` aux
/// rows under `budget_bytes`, and the most bytes that tier holds resident at
/// once, build included.
///
/// `build_band_screened` reads its tier from here, so a caller that plans
/// with this function sees the tier the build takes. The packed test also
/// reads the shared pool's free bytes (`packed_in_core_fits`), so plan after
/// the planes that stay resident across the build have been reserved.
///
/// ```text
///   tier          resident peak
///   InCore        band·nao²·8
///   InCorePacked  band·nao(nao+1)/2·8 + step·nao²·8   (one unpacked block)
///   Spill         2·block·nao²·8                      (build double buffer)
/// ```
///
/// The spill read-back holds one unpacked block plus one packed read buffer,
/// 1.5 blocks, below the build's two.
pub fn planned_residency(
    nao: usize,
    band: usize,
    budget_bytes: usize,
) -> (jk_storage::Tier, usize) {
    let tier = jk_storage::memory_tier(nao, band, budget_bytes).unwrap_or(jk_storage::Tier::Spill);
    let row = nao.saturating_mul(nao).saturating_mul(8);
    let bytes = match tier {
        jk_storage::Tier::InCore => band.saturating_mul(row),
        jk_storage::Tier::InCorePacked => {
            let packed = band.saturating_mul(packed_len(nao)).saturating_mul(8);
            let step = packed_scratch_rows(packed, nao, budget_bytes).min(band.max(1));
            packed.saturating_add(step.saturating_mul(row))
        }
        jk_storage::Tier::Spill | jk_storage::Tier::Recompute => {
            let block = spill_block_naux_for(budget_bytes, nao).min(band.max(1));
            block.saturating_mul(row).saturating_mul(2)
        }
    };
    (tier, bytes)
}

/// Largest unpacked scratch block (bytes) a packed in-core source unpacks into
/// for a `for_each_block` consumer. Bounded so that a budget with a large
/// headroom does not allocate gigabytes for a block that only the dressing
/// loops read.
const PACKED_SCRATCH_CAP_BYTES: usize = 512 * 1024 * 1024;

/// Unpacked aux rows of headroom a packed in-core source must leave for a
/// `for_each_block` consumer: the widest J chunk (`chunk_width` is clamped to
/// 64 rows), so the dressing GEMM never degenerates to single-row blocks.
const PACKED_MIN_SCRATCH_ROWS: usize = 64;

/// Does the packed band, plus [`PACKED_MIN_SCRATCH_ROWS`] unpacked rows of
/// scratch (capped at [`PACKED_SCRATCH_CAP_BYTES`]), fit BOTH the budget and
/// what the shared memory pool has FREE right now?
///
/// The pool check matters because the packed tensor is hard-charged
/// (`charge_three_index`): a second packed-eligible source built while the
/// first is resident (an RSH J/K pair, or `df_j_aux != df_k_aux`) is admitted
/// against `budget_bytes` alone, then refused by the pool it never consulted.
/// With the check it falls to the soft-charged spill/recompute tiers instead.
/// With no pool installed there is nothing to consult.
fn packed_in_core_fits(packed_bytes: usize, nao: usize, budget_bytes: usize) -> bool {
    packed_in_core_fits_within(packed_bytes, nao, budget_bytes, pool_free_bytes())
}

/// What the shared pool has free right now; `usize::MAX` with no pool.
fn pool_free_bytes() -> usize {
    ferric_core::memory::pool::global_available_bytes().unwrap_or(usize::MAX)
}

/// [`packed_in_core_fits`] against an explicit `pool_free` (pure).
fn packed_in_core_fits_within(
    packed_bytes: usize,
    nao: usize,
    budget_bytes: usize,
    pool_free: usize,
) -> bool {
    let row = nao.saturating_mul(nao).saturating_mul(8);
    let head = row
        .saturating_mul(PACKED_MIN_SCRATCH_ROWS)
        .min(PACKED_SCRATCH_CAP_BYTES);
    let need = packed_bytes.saturating_add(head);
    need <= budget_bytes && need <= pool_free
}

/// Aux rows per unpacked scratch block for a packed in-core source: the
/// headroom left after the packed tensor, capped at
/// [`PACKED_SCRATCH_CAP_BYTES`], at least one row.
fn packed_scratch_rows(packed_bytes: usize, nao: usize, budget_bytes: usize) -> usize {
    let head = budget_bytes
        .saturating_sub(packed_bytes)
        .min(PACKED_SCRATCH_CAP_BYTES);
    block_naux_for(head, nao)
}

/// Pure decision + report for the blocked dressing into an in-core output: the
/// band, plus the GEMM result and its operand at `block_naux` rows each.
///
/// Returns `Some(report)` when the plan does not fit the budget, `None` when it
/// does. Pure (explicit shape arguments, no disk I/O, no `PreparedBasis`) so the
/// warn-unconditionally behaviour can be pinned in milliseconds.
fn blocked_dressing_overshoot_report(
    budget_bytes: usize,
    in_core: bool,
    band: usize,
    block_naux: usize,
    nao: usize,
) -> Option<String> {
    let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, "DF dressing (blocked)");
    if in_core {
        plan.reserve(
            "dressed band B[P,mu,nu]",
            band * nao * nao,
            Lifetime::Resident,
        );
    }
    plan.reserve(
        "dressing accum block",
        block_naux * nao * nao,
        Lifetime::Resident,
    );
    plan.reserve(
        "dressing GEMM contrib block",
        block_naux * nao * nao,
        Lifetime::Resident,
    );
    if plan.check().is_err() {
        Some(plan.report())
    } else {
        None
    }
}

#[doc(hidden)]
pub fn blocked_dressing_overshoot_report_for_test(
    budget_bytes: usize,
    in_core: bool,
    band: usize,
    block_naux: usize,
    nao: usize,
) -> Option<String> {
    blocked_dressing_overshoot_report(budget_bytes, in_core, band, block_naux, nao)
}

/// The aux-row grid of the dressing: a spilled dressing's passes and GEMMs (and
/// DF-K's read-back) start on it. The in-core dressing's GEMMs span the whole
/// band (see [`DRESS_COL_BLOCK`]); a spilled one's do where the budget holds the
/// band's accumulator, else a fraction of it ([`dress_gemm_rows`]).
///
/// A COMPILE-TIME constant, and an EVEN one, on purpose. Splitting a GEMM's
/// output rows is only bit-identical to the unsplit product when the row count
/// keeps OpenBLAS's inner accumulation on the same vector lanes. Measured on
/// this box (a (558,558)x(558,2000) product, split every `blk` rows, comparing
/// against the single GEMM):
///   blk = 63 -> 15005 elements differ | 64 -> 0 | 65 -> 14979 differ
///   blk = 127 -> 7459 differ          | 128 -> 0 | 129 -> 7405 differ
///   blk = 279 -> 3732 differ          | 280 -> 0
/// i.e. EVERY odd block size perturbs the result (~7e-15) and every even one is
/// exact — a 2-wide SIMD accumulation effect, not a k-blocking effect as first
/// assumed. So a thread-derived block count (`band / nthreads`) would silently
/// change the dressed tensor, and hence the SCF energy, whenever it landed on an
/// odd value. 64 is even (and was the in-core GEMM height until the dressing
/// moved to band-tall column tiles).
///
/// `dressed_tensor_bitidentical_across_thread_counts` pins this; it deliberately
/// forces an ODD split to stay mutation-sensitive.
const DRESS_ROW_BLOCK: usize = 64;

/// Q (k-dimension) rows accumulated per partial GEMM in the dressing.
///
/// An ACCURACY knob as much as a determinism one. Summing the k axis in
/// fixed-size blocks and accumulating the partials is a coarse pairwise
/// summation: partial sums stay smaller, so less magnitude is lost to rounding
/// than in one full-k reduction. Every dressing route uses it, the in-core
/// fast path included: there each [`DRESS_COL_BLOCK`]-column tile sweeps Q in
/// ascending blocks of this many rows (`dress_resident_into_packed`).
///
/// Both axes measured; 128 is the knee, not a guess:
/// ```text
///   k-block | DfK::new (benzene/aTZ, 12 thr) | RMS err vs fsum ref
///   full-k  |  2157 ms                       | 1.00x (baseline)
///   279     |  2232 ms                       | 1.19x better
///   128     |  2494 ms  (+16%)               | 1.42x better   <- chosen
///   64      |  3144 ms  (+46%)               | 1.82x better
///   32      |  4072 ms  (+89%)               | 2.02x better
/// ```
/// Cross-checked on ferric's REAL dressing operands (benzene/def2-SVP, versus a
/// Kahan-compensated reference over the same integrals): full-k 1.18e-16 RMS vs
/// k-blocked 3.07e-17 — 3.9x better. The SCF energy shifts by ~5e-9 Ha when this
/// changes, and that shift is TOWARD the reference, not away.
const DRESS_K_BLOCK: usize = 128;

/// Split `width` output rows into pieces of `step` rows, `step` rounded down to
/// a multiple of [`DRESS_ROW_BLOCK`] (at least one).
///
/// Every piece starts on the [`DRESS_ROW_BLOCK`] grid the in-core fast path
/// uses, which is what lets the spilled path reproduce its GEMMs exactly.
fn dress_row_edges(width: usize, step: usize) -> Vec<(usize, usize)> {
    let step = (step / DRESS_ROW_BLOCK).max(1) * DRESS_ROW_BLOCK;
    (0..width)
        .step_by(step)
        .map(|l| (l, (l + step).min(width)))
        .collect()
}

/// DF-K's aux-chunk width. It lives here because the read-back width must be a
/// multiple of it: a block boundary inside a chunk would change the chunk's
/// GEMM, and so K's bits.
pub fn df_chunk_width(nao: usize) -> usize {
    (4096 / nao.max(1)).clamp(4, 64)
}

/// The most DF-K's chunk reduction holds, from `reduce::resolve_band_bytes`:
/// a quarter of the budget, capped at its 512 MiB default.
fn df_k_band_bytes(budget_bytes: usize) -> usize {
    (budget_bytes / 4).min(512 * 1024 * 1024)
}

/// Read-back block width for a spilled dressed tensor, so the block, its packed
/// read buffer and [`k_phase_fixed_bytes`] fit `budget_bytes` beside whatever raw
/// keeps resident. DF-J's stream is not in this sum: J and K run in sequence and DF-K
/// frees its block after each pass, which also lets range-separated K instances
/// share the budget.
///
/// Never reads the thread count. `raw_resident` is raw, or all the pool holds when
/// that is more, so the width follows the free memory; K's bits do not follow it.
/// A multiple of twice the DF-K chunk, so chunks fall exactly as they do in core
/// and each is its own GEMM whatever the width. The floor can overshoot a very small budget, and the
/// caller reports it.
fn spilled_read_rows(
    budget_bytes: usize,
    raw_resident: usize,
    (naux, nao): (usize, usize),
    band: usize,
) -> usize {
    let per_row = (nao * nao + packed_len(nao)).saturating_mul(8).max(1);
    let grain = 2 * df_chunk_width(nao);
    let rows = budget_bytes
        .saturating_sub(raw_resident)
        .saturating_sub(k_phase_fixed_bytes(budget_bytes, naux, nao))
        / per_row;
    (rows / grain * grain).max(grain).min(band.max(1))
}

/// Workers assumed when sizing the read-back width. A named constant, because
/// that width must not read the thread count; a run with more workers is warned
/// about separately. Same reasoning as `laplace.rs`'s `NOMINAL_TASK_WORKERS`.
const NOMINAL_K_WORKERS: usize = 8;

/// What the DF-K phase holds besides its block and read buffer: DF-J's factored
/// metric, DF-K's reduction band, and three chunks of scratch per worker. That
/// scratch can exceed the band it is notionally taken out of, so it counts here.
fn k_phase_fixed_bytes(budget_bytes: usize, naux: usize, nao: usize) -> usize {
    let scratch = NOMINAL_K_WORKERS * 3 * df_chunk_width(nao) * nao * nao * 8;
    (naux * naux * 8)
        .saturating_add(df_k_band_bytes(budget_bytes))
        .saturating_add(scratch)
}

/// Output rows the spilled dressing may accumulate at once beside `overhead`
/// bytes. Never below one [`DRESS_ROW_BLOCK`]; the caller reports a floor that
/// does not fit.
fn spilled_accum_rows(budget_bytes: usize, overhead: usize, nao: usize) -> usize {
    let packed_row = packed_len(nao).saturating_mul(8).max(1);
    let rows = budget_bytes.saturating_sub(overhead) / packed_row;
    (rows / DRESS_ROW_BLOCK * DRESS_ROW_BLOCK).max(DRESS_ROW_BLOCK)
}

/// Output rows per GEMM of a spilled dressing of `band` rows: the band cut in as
/// few equal parts (of whole [`DRESS_ROW_BLOCK`]s) as leave each at most `room`
/// rows, at least one block. A lower GEMM is slower: 64, 128 and 192 of 1000 rows
/// take 22, 11 and 8 percent longer than all of them.
fn dress_gemm_rows(band: usize, room: usize) -> usize {
    let blocks = band.div_ceil(DRESS_ROW_BLOCK).max(1);
    let most = (room / DRESS_ROW_BLOCK).max(1);
    blocks.div_ceil(blocks.div_ceil(most)) * DRESS_ROW_BLOCK
}

/// Rows per GEMM and per pass of a spilled dressing whose accumulator may hold
/// `live_rows` rows, of `band` rows from `raw`. The GEMM height can move the last
/// digits, so it comes from the shape and the numeric `budget`, which is taken to
/// hold the raw tensor too where that fits; only where memory does not hold one
/// GEMM's rows is it lower, and that is recorded. A pass is as many GEMMs as fit.
fn dress_pass_rows(
    live_rows: usize,
    budget: BudgetResolution,
    (naux, nao, band): (usize, usize, usize),
) -> (usize, usize) {
    use ferric_core::memory::choices;
    const SITE: &str = "ri-k-spilled-dressing";
    let raw = naux.saturating_mul(packed_len(nao)).saturating_mul(8);
    let raw = if raw <= budget.bytes { raw } else { 0 };
    let stream = 3 * DRESS_K_BLOCK.min(naux) * packed_len(nao) * 8;
    let overhead = dressing_overhead_bytes(raw.saturating_add(stream), naux * naux * 16, naux, nao);
    let whole = dress_gemm_rows(band, usize::MAX);
    let want = dress_gemm_rows(band, spilled_accum_rows(budget.bytes, overhead, nao));
    let rows = dress_gemm_rows(band, live_rows.min(want));
    let chosen = format!("products of {} of {band} rows", rows.min(band));
    if rows < want {
        let why = format!("there is no room for {} rows", want.min(band));
        choices::record_changed(SITE, chosen, budget, why);
    } else if want < whole {
        choices::record_narrowed(SITE, chosen, budget, format!("{band} rows do not fit"));
    } else {
        choices::record(SITE, chosen, budget);
    }
    (rows, (live_rows / rows).max(1).saturating_mul(rows))
}

/// Bytes the dressing itself needs beside its packed accumulator: the raw
/// stream, one unpacked Q block, one `contrib`, and the metric.
fn dressing_overhead_bytes(raw_held: usize, m_bytes: usize, naux: usize, nao: usize) -> usize {
    let row = nao.saturating_mul(nao).saturating_mul(8);
    raw_held
        .saturating_add(m_bytes)
        .saturating_add(DRESS_K_BLOCK.min(naux).saturating_mul(row))
        .saturating_add(DRESS_ROW_BLOCK.min(naux).saturating_mul(row))
}

/// Passes over the raw tensor a spilled dressing of `band` rows will make, when
/// raw is itself spilled. One piece of the accumulator takes one pass, so this
/// is the cost of honouring the budget. [`jk_storage::recompute_is_cheaper`]
/// needs it because a recomputed pass costs far more than a re-read.
pub(crate) fn spilled_dress_passes(
    budget_bytes: usize,
    naux: usize,
    band: usize,
    nao: usize,
) -> usize {
    let stream = 3 * DRESS_K_BLOCK.min(naux) * packed_len(nao) * 8;
    let overhead = dressing_overhead_bytes(stream, naux * naux * 16, naux, nao);
    band.div_ceil(spilled_accum_rows(budget_bytes, overhead, nao).max(1))
}

/// Above this many passes over raw, say so: each one re-reads or recomputes the
/// whole tensor.
const DRESS_PASS_WARN: usize = 8;

/// What each extra pass over `raw` costs, for the warning; `None` when a pass
/// reads memory and so costs little.
fn dress_pass_cost(raw: &ThreeIndexSource, passes: usize) -> Option<String> {
    let bytes = passes * raw.naux() * packed_len(raw.nao()) * 8;
    match raw.backend {
        Backend::DiskSpill { .. } => Some(format!("~{:.1} GB of IO", bytes as f64 / 1e9)),
        Backend::Recompute { .. } => Some(format!("{passes} rebuilds of the integrals")),
        Backend::InCore(_)
        | Backend::InCorePacked { .. }
        | Backend::InCorePairScreened { .. }
        | Backend::InCoreF32 { .. }
        | Backend::RoundedF32(_) => None,
    }
}

/// What each phase of a spilled dressed tensor holds; `Some(report)` for every
/// phase that does not fit `budget_bytes`. A phase is reported only when the
/// sizing floors could not bring it in.
fn spilled_dressing_report(
    budget_bytes: usize,
    (raw_resident, raw_stream, m_bytes): (usize, usize, usize),
    (accum_rows, read_rows, df_j_stream): (usize, usize, usize),
    (naux, nao): (usize, usize),
) -> Option<String> {
    let pair = packed_len(nao);
    let bytes_as_elems = |b: usize| b / 8;
    let mut dress = MemoryPlan::with_budget_bytes(budget_bytes, "DF dressing (spilled)");
    dress.reserve(
        "raw tensor resident",
        bytes_as_elems(raw_resident),
        Lifetime::Resident,
    );
    dress.reserve(
        "raw packed stream",
        bytes_as_elems(raw_stream),
        Lifetime::Resident,
    );
    dress.reserve(
        "dressing metric",
        bytes_as_elems(m_bytes),
        Lifetime::Resident,
    );
    dress.reserve(
        "unpacked Q block",
        DRESS_K_BLOCK.min(naux) * nao * nao,
        Lifetime::Resident,
    );
    dress.reserve(
        "dressing GEMM contrib",
        DRESS_ROW_BLOCK.min(naux) * nao * nao,
        Lifetime::Resident,
    );
    dress.reserve(
        "dressing packed accum",
        accum_rows * pair,
        Lifetime::Resident,
    );
    let mut j = MemoryPlan::with_budget_bytes(budget_bytes, "DF-J stream in the SCF");
    j.reserve(
        "raw tensor resident",
        bytes_as_elems(raw_resident),
        Lifetime::Resident,
    );
    j.reserve(
        "DF-J packed stream",
        bytes_as_elems(df_j_stream),
        Lifetime::Resident,
    );
    let mut k = MemoryPlan::with_budget_bytes(budget_bytes, "DF-K read-back in the SCF");
    k.reserve(
        "raw tensor resident",
        bytes_as_elems(raw_resident),
        Lifetime::Resident,
    );
    k.reserve(
        "DF-K read-back block",
        read_rows * nao * nao,
        Lifetime::Resident,
    );
    k.reserve(
        "DF-K packed read buffer",
        read_rows * pair,
        Lifetime::Resident,
    );
    k.reserve(
        "DF-J metric, DF-K reduction and worker scratch",
        bytes_as_elems(k_phase_fixed_bytes(budget_bytes, naux, nao)),
        Lifetime::Resident,
    );
    let mut out = String::new();
    for plan in [&dress, &j, &k] {
        if plan.check().is_err() {
            out.push_str(&plan.report());
        }
    }
    (!out.is_empty()).then_some(out)
}

#[doc(hidden)]
pub fn spilled_dressing_report_for_test(
    budget_bytes: usize,
    raw: (usize, usize, usize),
    rows: (usize, usize, usize),
    shape: (usize, usize),
) -> Option<String> {
    spilled_dressing_report(budget_bytes, raw, rows, shape)
}

/// `Σ_Q m[P,Q] raw[Q,μν]` for `P` in `[p0, p1)`, returned as the packed lower
/// triangle `(p1 - p0, pair)`.
///
/// The GEMMs are the in-core fast path's ([`dress_tile`]: [`DRESS_COL_BLOCK`]
/// packed columns by [`DRESS_K_BLOCK`] Q rows, accumulated in ascending Q, on
/// the same grids), so each element sees the identical term sequence and the
/// spilled tensor is bitwise the in-core one at one BLAS thread where the GEMM's
/// row count does not move a bit (see [`DRESS_COL_BLOCK`]). The pass height
/// `p1 - p0` follows the free memory, so every `gemm_rows` rows are a GEMM of
/// their own ([`dress_pass_rows`]) and no pass height can move a bit on any
/// kernel.
fn dress_rows_packed(
    raw: &mut ThreeIndexSource,
    m: &Array2<f64>,
    (p0, p1): (usize, usize),
    (band_p0, gemm_rows): (usize, usize),
) -> Result<Array2<f64>, FerricError> {
    let pair = packed_len(raw.nao());
    let _charge = charge_three_index_soft(
        "DF dressing accumulator",
        (p1 - p0).saturating_mul(pair).saturating_mul(8),
    );
    let mut accum = Array2::<f64>::zeros((p1 - p0, pair));
    debug_assert_eq!((p0 - band_p0) % gemm_rows, 0);
    raw.for_each_dress_k_block_packed(|q0, rblk| {
        dress_packed_q_block(m, (p0, q0), &rblk, accum.view_mut(), gemm_rows);
        Ok(())
    })?;
    Ok(accum)
}

/// Can the in-core fast path hold the band plus its per-worker scratch? The
/// dressing accumulates in place, so its real per-worker scratch is the
/// gathered Q panel of a dense `raw` (`naux × DRESS_COL_BLOCK`). The charge is
/// the larger of that and the `DRESS_ROW_BLOCK × nao²` `contrib` an earlier
/// dressing held, an overestimate kept so the choice of path (and of storage
/// tier, which shares these figures) does not move. Reads the thread count,
/// which is safe only because the choice it steers does not move a bit at one
/// BLAS thread: see [`dress_rows_packed`].
fn fast_path_plan(
    budget_bytes: usize,
    (band, naux): (usize, usize),
    n_blocks: usize,
    nao: usize,
) -> MemoryPlan {
    // Concurrency is bounded by the number of blocks as well as by the pool:
    // charging `nthreads` copies when there are only 3 blocks would over-count.
    let workers = rayon::current_num_threads().max(1).min(n_blocks.max(1));
    let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, "DF dressing (in-core)");
    plan.reserve(
        "dressed band B[P,mu,nu]",
        band * nao * nao,
        Lifetime::Resident,
    );
    let contrib = DRESS_ROW_BLOCK.min(band.max(1)) * nao * nao;
    let panel = naux * DRESS_COL_BLOCK.min(packed_len(nao));
    plan.reserve_per_worker(
        "dressing GEMM scratch (per worker)",
        contrib.max(panel),
        workers,
    );
    plan
}

/// Packed μν columns per dressing GEMM, and per parallel task.
///
/// The dressing works on the packed lower μν triangle (`(P|μν)` is exactly
/// symmetric). A task owns `DRESS_COL_BLOCK` packed columns of every output row
/// and sweeps Q in ascending [`DRESS_K_BLOCK`] blocks, one GEMM
/// `rows × DRESS_K_BLOCK × DRESS_COL_BLOCK` per block accumulated straight into
/// the output (`β = 1`). Every route (in-core fast path, blocked in-core output,
/// spill) issues these GEMMs on these column and Q grids, and the grids are
/// compile-time constants, so no thread count or budget can move a bit.
///
/// The GEMM's row count is the band (in core) or a spill pass's rows, so it is
/// NOT the same across routes. MEASURED not to matter: on sulfamethoxazole /
/// def2-SVP (naux 1538, nao 297) the dressed tensor is bitwise identical for
/// GEMM row counts 64..1538 and column widths 128..1024, and bitwise identical
/// to the earlier dressing (one GEMM per 64 rows and per μ over `ν ∈ 0..=μ`);
/// `spilled_dressed_tensor_is_bitwise_the_in_core_one` (several pass heights)
/// and `dressed_tensor_bitidentical_across_thread_counts` pin it. Even, as
/// [`DRESS_ROW_BLOCK`] is.
///
/// 512 is the measured knee (6 threads, same system): the per-μ dressing it
/// replaced took 1.74 s (narrow GEMMs re-reading the whole raw tensor once per
/// 64 output rows); band-tall GEMMs take 1.25 s at 256 columns, 1.16 s at 512,
/// and 1.21 s at 1024 with 1024-row tiles; see wiki/notes/dfk-dress-2026-11-07.
const DRESS_COL_BLOCK: usize = 512;

/// `out += m_rows · panel` as ONE GEMM (see [`DRESS_COL_BLOCK`] for why its row
/// count is free), skipping the leading rows of `m_rows` that are exactly zero.
///
/// A lower-triangular metric factor (DF-K's Cholesky `L⁻¹`) has `m[P, Q] = 0`
/// for every `Q > P`, so the Q block `[qa, qb)` contributes nothing to rows
/// `P < qa`: those rows are skipped, which halves the dressing's flops (the
/// flop count of a triangular solve; the measured wall-time saving is 20–35%,
/// the dressing being partly memory bound). The skipped products are exact
/// zeros and the kept rows see the same term sequence, so the result is the
/// dense GEMM's: only the GEMM's row count changes, which does not move a
/// bit on the CI kernel (`OPENBLAS_CORETYPE=Haswell`; see [`DRESS_COL_BLOCK`]
/// for what is measured, and other kernels may differ). A dense (symmetric)
/// factor has a nonzero first row and is dressed exactly as before.
///
/// The streamed routes still read every Q block of `raw`, including those
/// past the last output row, whose GEMMs this skips; not streaming them is a
/// follow-up.
fn dress_tile(
    m_rows: &ndarray::ArrayView2<'_, f64>,
    panel: &ndarray::ArrayView2<'_, f64>,
    out: &mut ndarray::ArrayViewMut2<'_, f64>,
) {
    let r0 = leading_zero_rows(m_rows);
    if r0 == m_rows.nrows() {
        return;
    }
    if r0 == 0 {
        ndarray::linalg::general_mat_mul(1.0, m_rows, panel, 1.0, out);
    } else {
        ndarray::linalg::general_mat_mul(
            1.0,
            &m_rows.slice(ndarray::s![r0.., ..]),
            panel,
            1.0,
            &mut out.slice_mut(ndarray::s![r0.., ..]),
        );
    }
}

/// How many leading rows of `m` are exactly zero (stops at the first nonzero).
fn leading_zero_rows(m: &ndarray::ArrayView2<'_, f64>) -> usize {
    m.outer_iter()
        .position(|row| row.iter().any(|&x| x != 0.0))
        .unwrap_or(m.nrows())
}

/// Split a packed accumulator `(rows, pair)` into disjoint column tiles of
/// [`DRESS_COL_BLOCK`] packed columns over all its rows, each with its first
/// column.
fn packed_tiles<T>(
    acc: ndarray::ArrayViewMut2<'_, T>,
) -> Vec<(usize, ndarray::ArrayViewMut2<'_, T>)> {
    let mut tiles = Vec::new();
    let (mut col_rest, mut c0) = (acc, 0usize);
    while col_rest.ncols() > 0 && col_rest.nrows() > 0 {
        let w = DRESS_COL_BLOCK.min(col_rest.ncols());
        let (tile, rest) = col_rest.split_at(ndarray::Axis(1), w);
        col_rest = rest;
        tiles.push((c0, tile));
        c0 += w;
    }
    tiles
}

/// `acc += m[p0.., q0..q1] · rblk` for one packed Q block `rblk` `(q, pair)`,
/// tile-parallel over the rayon pool (one-thread BLAS per tile). `acc` row 0 is
/// global aux row `p0`, and every `rows` rows of it are one GEMM. The routes
/// that stream `raw` (spilled, recomputed or packed) call this once per Q block
/// in ascending Q.
fn dress_packed_q_block(
    m: &Array2<f64>,
    (p0, q0): (usize, usize),
    rblk: &ndarray::ArrayView2<'_, f64>,
    acc: ndarray::ArrayViewMut2<'_, f64>,
    rows: usize,
) {
    use rayon::prelude::*;
    let q1 = q0 + rblk.nrows();
    packed_tiles(acc).into_par_iter().for_each(|(c0, mut t)| {
        let (h, w) = t.dim();
        let rows = rows.clamp(1, h);
        let panel = rblk.slice(ndarray::s![.., c0..c0 + w]);
        let blocks = t.axis_chunks_iter_mut(ndarray::Axis(0), rows);
        for (k, mut out) in blocks.enumerate() {
            let r0 = p0 + k * rows;
            let m_rows = m.slice(ndarray::s![r0..r0 + out.nrows(), q0..q1]);
            dress_tile(&m_rows, &panel, &mut out);
        }
    });
}

/// The contiguous runs `(square offset, panel offset, length)` of packed columns
/// `[c0, c1)` within a square `nao × nao` row: one run per μ the range touches.
fn packed_column_runs(c0: usize, c1: usize, nao: usize) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut mu = 0usize;
    while packed_len(mu + 1) <= c0 {
        mu += 1;
    }
    let mut c = c0;
    while c < c1 && mu < nao {
        let row_start = packed_len(mu);
        let row_end = packed_len(mu + 1).min(c1);
        let nu = c - row_start;
        runs.push((mu * nao + nu, c - c0, row_end - c));
        c = row_end;
        mu += 1;
    }
    runs
}

/// The fast path: `raw` resident (dense or packed) and the output's packed
/// accumulator `acc` `(band, pair)` resident, so each tile sweeps all Q in
/// ascending [`DRESS_K_BLOCK`] blocks with its Q panel held once: from a packed
/// `raw` a view, from a dense one gathered into a per-worker buffer. Tiles are
/// independent, so this runs over the rayon pool, at most `wave` tiles at once;
/// every element sees the same GEMMs as on the streamed routes ([`dress_packed_q_block`]).
fn dress_resident_into_packed(
    raw: &ThreeIndexSource,
    m: &Array2<f64>,
    band_p0: usize,
    acc: ndarray::ArrayViewMut2<'_, f64>,
    wave: usize,
) -> Result<(), FerricError> {
    let (naux, nao) = (raw.band_naux(), raw.nao());
    let dense = raw.incore_flat();
    let packed = raw.packed_flat();
    if dense.is_none() && packed.is_none() {
        return Err(FerricError::General(
            "dress: the fast path needs a dense or packed in-core raw".into(),
        ));
    }
    ferric_core::worker_width::tile_waves(
        packed_tiles(acc),
        wave,
        Vec::<f64>::new,
        |buf: &mut Vec<f64>, (c0, mut t): (usize, ndarray::ArrayViewMut2<'_, f64>)| {
            let (h, w) = t.dim();
            let panel = match (&packed, &dense) {
                (Some(p), _) => p.slice(ndarray::s![.., c0..c0 + w]),
                (None, Some(d)) => {
                    buf.resize(naux * w, 0.0);
                    let runs = packed_column_runs(c0, c0 + w, nao);
                    for (q, dst) in buf.chunks_exact_mut(w).enumerate() {
                        let src = d.row(q);
                        let src = src.as_slice().expect("dense raw rows are contiguous");
                        for &(s0, d0, len) in &runs {
                            dst[d0..d0 + len].copy_from_slice(&src[s0..s0 + len]);
                        }
                    }
                    ndarray::ArrayView2::from_shape((naux, w), &buf[..])
                        .expect("panel buffer sized naux x w")
                }
                (None, None) => unreachable!("checked above"),
            };
            let m_rows = m.slice(ndarray::s![band_p0..band_p0 + h, ..]);
            for qa in (0..naux).step_by(DRESS_K_BLOCK) {
                let qb = (qa + DRESS_K_BLOCK).min(naux);
                dress_tile(
                    &m_rows.slice(ndarray::s![.., qa..qb]),
                    &panel.slice(ndarray::s![qa..qb, ..]),
                    &mut t,
                );
            }
            Ok(())
        },
    )
}

/// Copy the lower μν triangle of each `nao × nao` row of `rows` onto its upper
/// triangle (in square tiles, so both the reads and the writes stay in cache).
fn mirror_lower_to_upper(rows: &mut [f64], nao: usize) {
    const T: usize = 32;
    for sq in rows.chunks_exact_mut(nao * nao) {
        for i0 in (0..nao).step_by(T) {
            for j0 in (0..=i0).step_by(T) {
                for i in i0..(i0 + T).min(nao) {
                    for j in j0..(j0 + T).min(i) {
                        sq[j * nao + i] = sq[i * nao + j];
                    }
                }
            }
        }
    }
}

/// One packed lower-triangle row `src` into the full symmetric square `dst`.
fn expand_packed_row(src: &[f64], dst: &mut [f64], nao: usize) {
    for mu in 0..nao {
        let s = packed_len(mu);
        dst[mu * nao..=mu * nao + mu].copy_from_slice(&src[s..=s + mu]);
    }
    mirror_lower_to_upper(dst, nao);
}

/// Expand `rows` packed rows held at the FRONT of `buf` (row `P` at `P·pair`)
/// into full symmetric squares (row `P` at `P·nao²`), in place, so the dressing
/// can accumulate packed in the output's own storage and needs no second band.
///
/// A row's square slot never starts below its packed one, so rows move from the
/// last down. They move in waves `[lo, hi)` with `lo·nao² ≥ hi·pair`: every
/// source of the wave then lies below its first destination, and no unmoved
/// row's source lies at or above it, so a wave's rows run over the rayon pool.
/// Each wave roughly halves `hi`; the last few rows go one at a time through a
/// copy of the row.
fn expand_packed_front_in_place(buf: &mut [f64], rows: usize, nao: usize) {
    use rayon::prelude::*;
    let (pair, sq) = (packed_len(nao), nao * nao);
    if rows == 0 || nao == 0 {
        return;
    }
    assert!(
        buf.len() >= rows * sq,
        "expand: buffer holds fewer than {rows} squares"
    );
    let mut hi = rows;
    while hi > 0 {
        let lo = (hi * pair).div_ceil(sq);
        if lo >= hi {
            break;
        }
        let (src, dst) = buf.split_at_mut(lo * sq);
        dst[..(hi - lo) * sq]
            .par_chunks_mut(sq)
            .enumerate()
            .for_each(|(i, row)| {
                let p = lo + i;
                expand_packed_row(&src[p * pair..(p + 1) * pair], row, nao);
            });
        hi = lo;
    }
    let mut tmp = vec![0.0; pair];
    for p in (0..hi).rev() {
        tmp.copy_from_slice(&buf[p * pair..(p + 1) * pair]);
        expand_packed_row(&tmp, &mut buf[p * sq..(p + 1) * sq], nao);
    }
}

/// Memory is why a refused band is spilling at all, so when the disk then refuses
/// too, say so, and let a guess give way as it would to the memory failure itself.
fn spill_refusal(e: FerricError, memory_refused: bool) -> FerricError {
    if memory_refused {
        FerricError::MemoryExhausted(format!(
            "DF dressed tensor fits neither the memory pool nor the spill directory: {e}"
        ))
    } else {
        e
    }
}

/// Decide in core or spill for a dressed band. Returns the charge when admitted,
/// and whether memory alone refused a band that fits the budget.
///
/// `raw` stays resident (DF-J keeps it), so a band can fit the budget once and
/// not twice, or be refused by the fast path's own per-worker plan. Spilling
/// then costs IO, not bits, so that dependence on the live pool cannot reach a
/// result at one BLAS thread.
fn admit_dressed_in_core(
    needed: usize,
    budget_bytes: usize,
    fast_path_fits: bool,
) -> (Option<ferric_core::memory::pool::Reservation>, bool) {
    if needed > budget_bytes {
        return (None, false);
    }
    let charge = fast_path_fits
        .then(|| {
            ferric_core::memory::pool::try_reserve_global(
                "DF 3-index dressed B[P,mn] in-core",
                needed,
            )
        })
        .flatten();
    if charge.is_none() {
        eprintln!(
            "[ferric] DF dressed tensor ({:.3} GB) fits the budget but not beside what is \
             already resident; spilling it to disk",
            needed as f64 / 1e9,
        );
        report_tier_drop(TierDrop {
            tensor: "dressed B[P,mn]",
            tier: jk_storage::Tier::Spill.name(),
            bytes: needed,
            budget_bytes,
            reason: "pool",
        });
    }
    let refused = charge.is_none();
    (charge, refused)
}

/// Dress `raw` into the zeroed in-core output band `arr` `(band, nao, nao)`.
///
/// The packed accumulator `(band, pair)` lives at the front of `arr`'s own
/// storage and is expanded to full squares in place at the end, so no second
/// band is ever held. A resident `raw` (dense or packed) takes the tile-parallel
/// fast path ([`dress_resident_into_packed`]); a spilled or recomputed one is
/// streamed once, each Q block tile-parallel ([`dress_packed_q_block`]). Both
/// issue the same GEMMs as [`dress_rows_packed`], so at one BLAS thread the
/// routes agree bitwise, and the fixed tiles make each independent of the
/// thread count.
fn dress_band_in_core(
    raw: &mut ThreeIndexSource,
    m: &Array2<f64>,
    arr: &mut Array3<f64>,
    band_p0: usize,
) -> Result<(), FerricError> {
    let (band, nao) = (arr.shape()[0], raw.nao());
    let pair = packed_len(nao);
    let rows = arr
        .as_slice_mut()
        .ok_or_else(|| FerricError::General("dress out: non-contiguous output band".into()))?;
    {
        let mut acc = ndarray::ArrayViewMut2::from_shape((band, pair), &mut rows[..band * pair])
            .map_err(|e| FerricError::General(format!("dress accumulator: {e}")))?;
        let t_st = ferric_core::timing::Stage::start("dfk:dress-gemm");
        if raw.incore_flat().is_some() || raw.packed_flat().is_some() {
            dress_resident_into_packed(raw, m, band_p0, acc, usize::MAX)?;
        } else {
            raw.for_each_dress_k_block_packed(|q0, rblk| {
                dress_packed_q_block(m, (band_p0, q0), &rblk, acc.view_mut(), usize::MAX);
                Ok(())
            })?;
        }
        t_st.end();
    }
    let t_st = ferric_core::timing::Stage::start("dfk:dress-expand");
    expand_packed_front_in_place(rows, band, nao);
    t_st.end();
    Ok(())
}

/// Write the dressed band to `file` in the packed spill format.
///
/// PACKED, matching the raw spill path: both are read back by the same
/// `for_each_block` arm, so the formats must agree. Valid for the same reason as
/// the raw path: `m` does not touch μν, so a μν-symmetric tensor stays symmetric.
///
/// Each `accum_rows` piece (whole GEMMs of `gemm_rows`) streams `raw` once. One
/// pass cannot feed more pieces, because every output row needs every Q, so all
/// rows of a pass are co-resident.
fn dress_band_to_spill(
    raw: &mut ThreeIndexSource,
    m: &Array2<f64>,
    file: &mut SlabFile,
    (band_p0, band_p1): (usize, usize),
    (gemm_rows, accum_rows): (usize, usize),
) -> Result<(), FerricError> {
    for (a0, a1) in dress_row_edges(band_p1 - band_p0, accum_rows) {
        let packed = dress_rows_packed(raw, m, (band_p0 + a0, band_p0 + a1), (band_p0, gemm_rows))?;
        let slice = packed
            .as_slice()
            .ok_or_else(|| FerricError::General("dress out: non-contiguous".into()))?;
        file.write_rows(a0, slice)?;
        // The cgroup-charged page cache must not hold the whole (>budget) file.
        file.drop_written_pages()?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Disk-spill preflight.
//
// The spill machinery below (double-buffered producer/writer, rendezvous
// channel, half-budget block sizing) is sound. What was missing was any check
// that the destination could HOLD the write, and any notice to the caller that
// they had crossed a performance cliff.
//
// Measured consequences of the missing check: at alkane_32/def2-TZVP the
// spilled tensor is ~55 GB and `DfK::build` re-reads the WHOLE thing every SCF
// iteration (~6 minutes of pure IO per iteration). A C48/def2-TZVP run would
// write ~185 GB and a C32/def2-QZVP run ~415 GB — the latter being 2x the free
// space on the partition this was measured on, which sat at 94-95% full for the
// duration of that campaign. `cosx_k::check_budget` refuses a comparable
// overcommit with a typed error naming the requirement; this path silently
// degraded instead. That asymmetry is what is fixed here.
// ---------------------------------------------------------------------------

// The headroom rule (2 GB floor, 2 % of free space) and the free-space probe
// are the tensor store's (`ferric_tensors::store::scratch`), shared with every
// other file-backed tensor; only the 3-index messages and remedies live here.

/// Once-latch for the "you are now spilling to disk" warning. The spill loop
/// runs once per aux BLOCK (thousands of times on a large tensor), so the
/// warning must be latched or it becomes the output. Same idiom as
/// `ferric_gw::cohsex`'s `M_PROJ_WARNED`.
static SPILL_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Once-latch for the RI-K spill warning, separate from [`SPILL_WARNED`] so a
/// raw tensor that spilled first (RI-J's, or a post-SCF B tensor) cannot
/// suppress the one warning that names the exact-K remedy.
static RI_K_SPILL_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Label of the raw AO 3-index tensor's scratch file, as
/// [`ferric_tensors::store::trace`] records it.
pub const AO_SPILL_LABEL: &str = "DF 3-index (P|mn) spill";

/// Which tensor a spill writes, so the messages name only remedies that apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpillKind {
    /// A raw `(P|mn)` tensor: RI-J's, the shared RI-JK raw, or a post-SCF
    /// (RI-MP2/RPA/GW/TDDFT) B tensor. No exchange-specific remedy applies.
    Raw,
    /// RI-K's V^{-1/2}-dressed tensor (`build_dressed_band`, whose only
    /// production caller is `DfK`): `df_k_aux = ""` would not build it.
    RiKDressed,
}

/// The directory the spill file is created in: the tensor store's scratch
/// directory (`[memory] scratch_dir`, then `FERRIC_SCRATCH_DIR`, then
/// `TMPDIR`), so the preflight stats exactly the directory the writer uses.
fn spill_dir() -> std::path::PathBuf {
    scratch::scratch_dir()
}

/// The spill preflight: refuse a write that the destination cannot hold with
/// headroom to spare.
///
/// Split out as a PURE function of `(needed, free, dir)` so it is testable
/// without filling a real disk — the live path supplies `free` from
/// [`scratch::free_bytes`]. The message names the size, the free space and the path,
/// and lists every remedy, so a user never has to read this file to understand
/// the refusal (the standard `cosx_k::check_budget` sets).
fn check_spill_disk(needed: u64, free: u64, dir: &std::path::Path) -> Result<(), FerricError> {
    check_spill_disk_kind(needed, free, dir, SpillKind::Raw)
}

/// [`check_spill_disk`] with the remedy list for a spill of `kind`. Recomputing
/// each pass (`jk_storage = "direct"`) applies to a raw tensor only: the RI-K
/// dressed band is spilled by its own builder regardless of `jk_storage`.
fn check_spill_disk_kind(
    needed: u64,
    free: u64,
    dir: &std::path::Path,
    kind: SpillKind,
) -> Result<(), FerricError> {
    if scratch::disk_fits(needed, free) {
        return Ok(());
    }
    let headroom = scratch::headroom_bytes(free);
    Err(FerricError::General(format!(
        "3-index disk spill needs {:.2} GB in {} but only {:.2} GB is free there \
         (a {:.2} GB safety margin is reserved so the spill cannot fill the partition \
         out from under the rest of the system). Remedies: raise the in-core ceiling so \
         the tensor never spills ([memory] budget_gb / FERRIC_MEM_BUDGET_GB); point the \
         spill elsewhere ([memory] scratch_dir / FERRIC_SCRATCH_DIR=/path/with/room); \
         {}use a smaller auxiliary basis.",
        needed as f64 / 1e9,
        dir.display(),
        free as f64 / 1e9,
        headroom as f64 / 1e9,
        match kind {
            SpillKind::Raw =>
                "recompute the integrals each pass instead of writing them \
                               (jk_storage = \"direct\"); or ",
            SpillKind::RiKDressed => "or ",
        },
    )))
}

/// [`check_spill_disk`] for a spill of `kind`: an RI-K refusal also names
/// [`exact_k_remedy`]; a raw one is unchanged.
fn check_spill_disk_for(
    needed: u64,
    free: u64,
    dir: &std::path::Path,
    kind: SpillKind,
) -> Result<(), FerricError> {
    match (check_spill_disk_kind(needed, free, dir, kind), kind) {
        (Err(FerricError::General(m)), SpillKind::RiKDressed) => Err(FerricError::General(
            format!("{m}{}", exact_k_remedy(needed)),
        )),
        (r, _) => r,
    }
}

/// The exact-exchange memory remedy an RI-K spill names, as a sentence
/// appended to the warning or refusal ([`SpillKind::RiKDressed`] only).
///
/// For HF or a global hybrid whose exchange is density-fitted (RI-K: the
/// Kohn–Sham default, or a named `df_k_aux`), the SCF holds RI-K's
/// V^{-1/2}-dressed tensor beside RI-J's raw one. `df_k_aux = ""` selects
/// exact four-centre K, which builds no three-index tensor for exchange;
/// `k_builder` only takes effect once RI-K is off. `needed` is the size of
/// the dressed band being spilled (this rank's band under MPI). A
/// range-separated functional keeps its long-range band fitted on every
/// route; `rsh_sr_exchange = "link"` drops only the short-range tensor.
fn exact_k_remedy(needed: u64) -> String {
    format!(
        " If exchange is density-fitted for HF or a global hybrid (RI-K, the default for \
         hybrid functionals), df_k_aux = \"\" selects exact four-centre K, which does not \
         build RI-K's tensor (the {:.2} GB being spilled; k_builder has no effect while RI-K \
         is active). A range-separated functional always fits its long-range band; \
         rsh_sr_exchange = \"link\" builds the short-range band exactly and drops its tensor.",
        needed as f64 / 1e9,
    )
}

/// The text of the spill warning. Pure so its content is testable; emitted by
/// [`warn_spill_once_for`]. The cost line depends on who reads the tensor: an
/// RI-K tensor is re-read by `DfK::build` on every SCF iteration; a raw tensor
/// is RI-J's (also every iteration) or a post-SCF stage's B tensor, read once
/// per pass of that stage.
fn spill_warning_text(needed: u64, dir: &std::path::Path, kind: SpillKind) -> String {
    let (reader, unit) = match kind {
        SpillKind::RiKDressed => (
            "DfK::build re-reads the ENTIRE spilled tensor on every SCF iteration, so each \
             iteration pays",
            "iteration",
        ),
        SpillKind::Raw => (
            "every pass over it (each SCF iteration for RI-J, each read of a post-SCF \
             stage) re-reads the ENTIRE spilled tensor, so each pass pays",
            "pass",
        ),
    };
    format!(
        "[ferric] warning: 3-index tensor ({:.2} GB) exceeds the memory budget and is being \
         spilled to disk in {}. This is a performance cliff, not just a memory tradeoff: \
         {reader} roughly (tensor size / disk bandwidth) in pure IO on top of its compute — \
         at {:.2} GB and ~150 MB/s that is ~{:.0} min per {unit}. Raise [memory] budget_gb / \
         FERRIC_MEM_BUDGET_GB to keep it in core, or use a smaller auxiliary basis.",
        needed as f64 / 1e9,
        dir.display(),
        needed as f64 / 1e9,
        (needed as f64 / 150e6) / 60.0,
    )
}

/// Emit the spill warning for a spill of `kind` at most once per process.
/// Returns whether it fired (the return value is what makes the once-ness
/// testable). An RI-K spill warns under its
/// own latch, [`RI_K_SPILL_WARNED`], so a raw tensor that spilled first (RI-J's,
/// or a post-SCF B tensor) cannot swallow the one warning that names
/// [`exact_k_remedy`].
fn warn_spill_once_for(needed: u64, dir: &std::path::Path, kind: SpillKind) -> bool {
    warn_spill_once_with(needed, dir, kind, &SPILL_WARNED, &RI_K_SPILL_WARNED)
}

/// [`warn_spill_once_for`] against the given latches: `raw` for
/// [`SpillKind::Raw`], `ri_k` for [`SpillKind::RiKDressed`]. Tests pass local
/// latches, so a spill elsewhere in the process cannot flip them.
fn warn_spill_once_with(
    needed: u64,
    dir: &std::path::Path,
    kind: SpillKind,
    raw: &std::sync::atomic::AtomicBool,
    ri_k: &std::sync::atomic::AtomicBool,
) -> bool {
    let latch = match kind {
        SpillKind::Raw => raw,
        SpillKind::RiKDressed => ri_k,
    };
    if latch.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let mut text = spill_warning_text(needed, dir, kind);
    if kind == SpillKind::RiKDressed {
        text += &exact_k_remedy(needed);
    }
    eprintln!("{text}");
    true
}

/// The full preflight run by both spill sites: warn once, and refuse if the
/// destination cannot hold `needed` bytes.
///
/// Called ONLY from inside a spill branch — the in-core path must not stat
/// anything (an unwritable `TMPDIR` has no bearing on a job that never touches
/// disk, and `in_core_path_never_touches_the_spill_directory` pins that).
fn preflight_spill(needed_bytes: usize, kind: SpillKind) -> Result<(), FerricError> {
    let dir = spill_dir();
    let needed = needed_bytes as u64;
    warn_spill_once_for(needed, &dir, kind);
    match scratch::free_bytes(&dir) {
        Some(free) => check_spill_disk_for(needed, free, &dir, kind),
        // Could not measure: proceed (the pre-existing behaviour) rather than
        // refuse a job on an unreadable statvfs. The warning above already told
        // the user a large write is starting.
        None => Ok(()),
    }
}

/// Pack `src` (b, nao, nao) into `dst` (b * packed_len(nao)) lower
/// triangle, row-major in (μ, ν≤μ) order.
///
/// A pure copy, one aux row per rayon task, like [`unpack_lower_triangle`]:
/// it ran serially, and on the RI-MP2 packed in-core build of a 96-atom
/// water chain (def2-SVP / def2-SVP-RIFIT, 768 bf) the `3c AO (P|mn)` phase
/// ran at 2.05 threads busy of 4 (MEASURED 2026-12-20). Each packed row is
/// filled from its own source plane only, so the result does not depend on
/// the thread count.
fn pack_lower_triangle(src: &ArrayView3<'_, f64>, nao: usize, dst: &mut [f64]) {
    use rayon::prelude::*;
    let pair = packed_len(nao);
    let plane = nao * nao;
    let b = src.shape()[0];
    assert!(dst.len() >= b * pair);
    if plane == 0 {
        return;
    }
    let flat = src.as_slice().expect("pack source is standard layout");
    dst[..b * pair]
        .par_chunks_exact_mut(pair)
        .zip(flat[..b * plane].par_chunks_exact(plane))
        .for_each(|(packed, row)| pack_plane(row, nao, packed));
}

/// One aux row of [`pack_lower_triangle`]: the `(μ, ν ≤ μ)` values of the
/// `nao × nao` plane `row` into `packed`.
fn pack_plane(row: &[f64], nao: usize, packed: &mut [f64]) {
    let mut k = 0usize;
    for mu in 0..nao {
        for nu in 0..=mu {
            packed[k] = row[mu * nao + nu];
            k += 1;
        }
    }
}

/// [`pack_lower_triangle`] over `blk`'s own storage, returning the packed length.
/// Each row is packed to its own front (a packed element's index never exceeds
/// its source's, so the ascending walk only overwrites what it has read), then
/// the rows move down in ascending order.
fn pack_lower_triangle_in_place(blk: &mut Array3<f64>, nao: usize) -> Result<usize, FerricError> {
    use rayon::prelude::*;
    let (b, pair, plane) = (blk.shape()[0], packed_len(nao), nao * nao);
    let flat = blk
        .as_slice_mut()
        .ok_or_else(|| FerricError::General("pack: non-contiguous block".into()))?;
    if plane == 0 {
        return Ok(0);
    }
    flat.par_chunks_exact_mut(plane).for_each(|row| {
        let mut k = 0usize;
        for mu in 0..nao {
            for nu in 0..=mu {
                row[k] = row[mu * nao + nu];
                k += 1;
            }
        }
    });
    for p in 1..b {
        flat.copy_within(p * plane..p * plane + pair, p * pair);
    }
    Ok(b * pair)
}

/// Inverse of [`pack_lower_triangle`]: expand `src` back into the full
/// symmetric `(b, nao, nao)` block, writing BOTH `(μν)` and `(νμ)`.
///
/// This is what keeps the packing a pure STORAGE change: `for_each_block`
/// already hands out a view of `scratch`, so unpacking here means every
/// consumer still sees the identical `(b, nao, nao)` values it saw before.
///
/// A pure copy, one aux row per rayon task: it ran serially and was ~9% of
/// the wall time of a 920-bf rs-mp2-rpa scan (MEASURED 2026-12-14). Each row
/// is filled from its own packed row only, so the result does not depend on
/// the thread count.
fn unpack_lower_triangle(src: &[f64], nao: usize, b: usize, dst: &mut Array3<f64>) {
    use rayon::prelude::*;
    let pair = packed_len(nao);
    let plane = nao * nao;
    assert!(src.len() >= b * pair && dst.len() >= b * plane);
    if plane == 0 {
        return;
    }
    let flat = dst
        .as_slice_mut()
        .expect("unpack scratch is standard layout");
    flat[..b * plane]
        .par_chunks_exact_mut(plane)
        .zip(src[..b * pair].par_chunks_exact(pair))
        .for_each(|(row, packed)| unpack_plane(packed, nao, row));
}

/// One aux row of [`unpack_lower_triangle`]: the packed `(μ, ν ≤ μ)` values
/// into both triangles of the `nao × nao` plane `row`.
fn unpack_plane(packed: &[f64], nao: usize, row: &mut [f64]) {
    let mut k = 0usize;
    for mu in 0..nao {
        for nu in 0..=mu {
            let v = packed[k];
            row[mu * nao + nu] = v;
            row[nu * nao + mu] = v;
            k += 1;
        }
    }
}

/// One aux-block of raw (P|μν) in the PACKED lower-μν layout: `data` is
/// `(b, nao(nao+1)/2)`, rows `[p0, p0+b)`, columns in `(μ, ν≤μ)` row-major order.
#[derive(Debug)]
pub struct PackedBlock<'a> {
    pub p0: usize,
    pub data: ndarray::ArrayView2<'a, f64>,
}

/// Upper bound on the bytes of one packed read block streamed from the spill
/// file or rebuilt by the recompute backend. Large requests are what a SATA
/// SSD needs to approach its sequential rate (MEASURED on the dev box: 1 MiB
/// direct reads 278 MB/s, 64 MiB reads 515 MB/s).
const PACKED_STREAM_BLOCK_CAP_BYTES: usize = 256 * 1024 * 1024;

/// One aux-block of raw (P|μν), rows `[p0, p0+data.shape()[0])`.
#[derive(Debug)]
pub struct AuxBlock<'a> {
    pub p0: usize,
    pub data: ArrayView3<'a, f64>,
}

enum Backend {
    InCore(Array3<f64>),
    /// The whole band resident as the PACKED lower μν triangle, one row of
    /// `packed_len(nao)` per aux function. Half the footprint of
    /// [`Backend::InCore`] because `(P|μν)` is symmetric in μν.
    ///
    /// `for_each_block` unpacks one block at a time into `scratch` (allocated on
    /// the first streaming pass, so a consumer that reads the packed rows
    /// directly through [`ThreeIndexSource::packed_flat`] never pays for it).
    InCorePacked {
        packed: Array2<f64>,
        scratch: Option<Array3<f64>>,
    },
    DiskSpill {
        /// One row per aux function of the band, each the packed μν triangle.
        file: SlabFile,
        scratch: Array3<f64>,
    },
    /// The whole band resident, but only the AO pairs that survive a Schwarz
    /// screen: `(band_naux, screen.ncols())`, columns in
    /// [`PairScreen::cols`] order. RI-J only: it is read through
    /// [`ThreeIndexSource::pair_screened`], never streamed or unpacked, so a
    /// consumer that needs every pair (DF-K dressing) cannot be handed one.
    InCorePairScreened {
        data: Array2<f64>,
        screen: std::sync::Arc<PairScreen>,
    },
    /// RI-J only, opt-in (`dfj-f32`): the band resident as f32, one rounding of
    /// each f64 integral ([`f32_store`]). `screen` None: the packed lower
    /// triangle, `(band_naux, nao(nao+1)/2)`; `Some`: the kept pairs, columns in
    /// [`PairScreen::cols`] order. Read through [`ThreeIndexSource::ri_j_f32`],
    /// never streamed, unpacked or dressed.
    InCoreF32 {
        data: Array2<f32>,
        screen: Option<std::sync::Arc<PairScreen>>,
    },
    /// RI-J only: the f32 tier's values without its tensor. An f64 source
    /// whose rows are rounded to f32 as they are read
    /// ([`ThreeIndexSource::read_as_ri_j_f32`]), for when the f32 tensor does
    /// not fit in memory.
    RoundedF32(Box<f32_store::RoundedStream>),
    /// Rebuild each aux block on demand instead of storing the tensor.
    ///
    /// The middle ground between the two other modes -- whole tensor
    /// resident, or whole tensor on disk -- without which a budget either
    /// admits an allocation up to 100% of itself or falls off the cliff
    /// [`spill_warning_text`] describes: `DfK::build` re-reads the ENTIRE
    /// spilled tensor on every SCF iteration.
    ///
    /// Recompute has the SAME one-block footprint as the spill path but writes
    /// nothing and re-reads nothing, trading integral recompute for that IO.
    ///
    /// ```text
    ///   backend      resident        disk    per-pass cost
    ///   InCore       naux·nao²·8     none    none
    ///   Recompute    block·nao²·8    NONE    recompute integrals
    ///   DiskSpill    block·nao²·8    full    re-read the whole file
    /// ```
    ///
    /// Holds `Arc<PreparedBasis>` rather than borrowing, deliberately. A
    /// borrow forces a lifetime onto `ThreeIndexSource`, and
    /// `fock_assembly::build_df_jk` builds its `dfbs` as a LOCAL and returns
    /// the `DfJ`/`DfK` that hold the source — so a borrowing backend cannot
    /// outlive it, on exactly the SCF J/K path that benefits most. An `Arc`
    /// owns the base, keeps it alive, and leaves every existing call site and
    /// struct field untouched. `PreparedBasis` is already `Send + Sync` with a
    /// proper `Drop`, so this needs no new unsafe.
    Recompute {
        op: Operator,
        obs: std::sync::Arc<PreparedBasis>,
        dfbs: std::sync::Arc<PreparedBasis>,
        scratch: Array3<f64>,
        /// QQR-3 screen, carried so a rebuilt block skips exactly the triples
        /// the original build skipped. Held by `Arc` for the same reason the
        /// bases are: the backend must outlive any borrow of the caller's
        /// bounds. Purity depends on this being the SAME bounds+threshold for
        /// the source's whole lifetime — see `eri3_block_screened`.
        screen: Option<(std::sync::Arc<crate::qqr3::QqrBounds3>, f64)>,
    },
}

impl std::fmt::Debug for ThreeIndexSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreeIndexSource")
            .field("naux", &self.naux)
            .field("nao", &self.nao)
            .field("block_naux", &self.block_naux)
            .field("band", &(self.band_p0..self.band_p1))
            .finish_non_exhaustive()
    }
}

/// Memory-managed source for 3-index integrals (P|μν), supporting blocked I/O.
pub struct ThreeIndexSource {
    /// GLOBAL number of aux functions (full tensor height), NOT the band height.
    /// Consumers slice a (naux, naux) metric / (naux,) coefficient vector with the
    /// GLOBAL aux index reported by `for_each_block`, so this stays global even
    /// when only a band `[band_p0, band_p1)` is resident.
    naux: usize,
    nao: usize,
    block_naux: usize,
    /// GLOBAL aux range this source actually holds: `[band_p0, band_p1)`.
    /// For a non-banded (full) source this is `0..naux`. `for_each_block` reports
    /// GLOBAL aux indices (`blk.p0 ∈ [band_p0, band_p1)`); the underlying storage
    /// is band-local (height `band_p1 - band_p0`).
    band_p0: usize,
    band_p1: usize,
    backend: Backend,
    /// The shared-memory-pool charge for whatever this source actually holds
    /// resident, held for the source's whole LIFETIME.
    ///
    /// This is the DF 3-index plane -- one of the two planes that together
    /// OOM-killed the 27-atom def2-SVP B3LYP RI-JK case at MAXRSS 6.04 GiB
    /// under a 4.72 GiB budget without a single gate failing. It is charged
    /// HERE, on the owner, rather than at the gate, because an SCF holds this
    /// tensor across every iteration: a guard dropped when the build function
    /// returns would credit the bytes back while the tensor is still resident
    /// and let the grid AO cache be admitted against the same bytes a second
    /// time. `DfJ`/`DfK` own the source and the SCF owns them, so this field's
    /// drop is the tensor's drop.
    ///
    /// Charged on the bytes RESIDENT, not the bytes the full tensor would
    /// need: in-core charges the whole band, while the spill and recompute
    /// backends charge only their one/two live blocks, which is what they
    /// actually hold.
    ///
    /// Inert when no pool is installed -- the trivial limit that keeps the
    /// unbudgeted path bit-identical.
    _charge: ferric_core::memory::pool::Reservation,
}

/// Debit the process-global pool for a 3-index plane, or hand back an inert
/// guard when no pool is installed.
///
/// Deliberately `reserve` (hard error), not `try_reserve`: by the time this is
/// called the in-core-vs-spill decision has ALREADY been made from
/// `budget_bytes`, and the storage is about to be (or has just been)
/// allocated. There is no fallback left to take, so a pool that cannot cover
/// it must refuse the job up front with an occupancy breakdown naming the
/// dominant plane -- which is the entire acceptance criterion -- rather than
/// let the process proceed to an OOM kill.
///
/// The raw tensor's in-core decision stays on `budget_bytes`: it selects a code
/// path whose summation order differs (in-core GEMM vs blocked accumulation),
/// and the pool ADMITS-or-REFUSES it here. The DRESSED tensor differs: raw is
/// held co-resident by design, so a pool refusal there is the expected outcome
/// of a band that fits the budget once but not twice, and `build_dressed_band`
/// spills instead. That moves no result, since every run it reroutes would
/// otherwise end in this error.
fn charge_three_index(
    label: &str,
    bytes: usize,
) -> Result<ferric_core::memory::pool::Reservation, FerricError> {
    ferric_core::memory::pool::reserve_global(label, bytes)
}

/// Charge a plane that has no fallback left: debit if it fits, and if it does
/// not, record nothing rather than refuse.
///
/// Soft because the spill path holds two sources co-resident by construction:
/// `DfK::from_raw` borrows `raw` while `build_dressed*` allocates the dressed
/// source's own block. Hard-charging that refused jobs that run correctly: the
/// 27-atom terpinyl cation at `budget_gb = 0.10` (6-31G/PBE/RI-JK) errored with
/// `memory pool exhausted: "DF 3-index dressed B[P,mn] spill scratch"`.
///
/// The widths are sized to what the budget and the pool leave, so a charge is
/// skipped only where the least width does not fit. No width here reaches a
/// result except the dressing's GEMM height, which is recorded
/// ([`dress_pass_rows`]).
/// In-core planes stay hard-gated.
fn charge_three_index_soft(label: &str, bytes: usize) -> ferric_core::memory::pool::Reservation {
    ferric_core::memory::pool::try_reserve_global(label, bytes)
        .unwrap_or_else(|| ferric_core::memory::pool::Reservation::inert(label))
}

impl ThreeIndexSource {
    /// `budget_bytes` is the hard ceiling for the resident raw 3-index footprint.
    /// Builds the FULL aux range `[0, naux)`.
    /// Like [`Self::build`], but RECOMPUTES over-budget blocks instead of
    /// spilling them to disk.
    ///
    /// In-core when the tensor fits the budget — byte-identical to
    /// [`Self::build`] in that case. When it does not fit, this holds one
    /// block and rebuilds each from `eri3_block` as `for_each_block` walks the
    /// tensor, so it writes nothing and re-reads nothing.
    ///
    /// # Which to call
    ///
    /// Prefer this wherever the source is streamed more than once — an SCF
    /// J/K build streams it every iteration, so the spill path pays its whole
    /// file in IO per iteration (11.4 min/iteration at danuglipron/def2-TZVP
    /// scale even after the μν packing). Recompute pays integrals instead.
    ///
    /// [`Self::build`] remains for callers that stream ONCE, where reading a
    /// spilled file back is cheaper than recomputing integrals, and for the
    /// DRESSED path, which cannot be rebuilt from the bases alone (it needs
    /// the metric).
    ///
    /// Takes `Arc`s rather than references so the source can outlive the
    /// caller's bases. A borrow would force a lifetime onto
    /// `ThreeIndexSource`, and `fock_assembly::build_df_jk` builds its `dfbs`
    /// as a LOCAL and returns the `DfJ`/`DfK` that hold the source — so a
    /// borrowing backend cannot outlive it, on exactly the SCF J/K path that
    /// benefits most. An `Arc` owns the base and keeps it alive, which is also
    /// why every existing call site and struct field is untouched.
    /// `PreparedBasis` is already `Send + Sync` with a proper `Drop`, so this
    /// needs no new unsafe.
    pub fn build_recomputing(
        op: Operator,
        obs: std::sync::Arc<PreparedBasis>,
        dfbs: std::sync::Arc<PreparedBasis>,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        let nao = obs.nbasis();
        let needed = naux
            .saturating_mul(nao)
            .saturating_mul(nao)
            .saturating_mul(8);
        if needed <= budget_bytes {
            // Fits: identical to `build`'s in-core branch.
            let _charge = charge_three_index("DF 3-index (P|mn) in-core", needed)?;
            let eri = crate::threeindex::eri3_block(op, &obs, &dfbs, 0, naux)?;
            return Ok(Self {
                naux,
                nao,
                block_naux: naux.max(1),
                band_p0: 0,
                band_p1: naux,
                backend: Backend::InCore(eri),
                _charge,
            });
        }
        // Over budget: one resident block, rebuilt per pass. `spill_block_naux_for`
        // is reused for the width; only ONE block is live here (versus two on the
        // spill pipeline), so that sizing is conservative for this backend.
        let block_naux = running_spill_block_naux(budget_bytes, nao, naux);
        // Charge only the ONE live block this backend holds -- not the full
        // tensor, which it never materialises.
        let _charge = charge_three_index_soft(
            "DF 3-index (P|mn) recompute block",
            block_naux
                .saturating_mul(nao)
                .saturating_mul(nao)
                .saturating_mul(8),
        );
        let scratch = unallocated_block(nao);
        Ok(Self {
            naux,
            nao,
            block_naux,
            band_p0: 0,
            band_p1: naux,
            // No screen: `build_recompute` has no screened entry point yet.
            // If one is added it MUST store the same bounds+threshold here that
            // the original build used, or rebuilt blocks diverge from in-core.
            backend: Backend::Recompute {
                op,
                obs,
                dfbs,
                scratch,
                screen: None,
            },
            _charge,
        })
    }

    pub fn build(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        Self::build_band(op, obs, dfbs, budget_bytes, 0, naux)
    }

    /// Build only the GLOBAL aux band `[band_p0, band_p1)` of the raw (P|μν)
    /// tensor. The resulting source holds ONLY that band in memory (or spilled),
    /// so its resident footprint is `(band_p1 - band_p0) · nao² · 8`, not the full
    /// tensor — this is the memory lever for MPI aux-band striping: each rank
    /// builds/holds its own band. `for_each_block` reports GLOBAL aux indices.
    ///
    /// `naux()` still returns the GLOBAL count so consumers can size and slice the
    /// full (naux, naux) metric with the global aux index.
    pub fn build_band(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        band_p0: usize,
        band_p1: usize,
    ) -> Result<Self, FerricError> {
        Self::build_band_screened(op, obs, dfbs, budget_bytes, band_p0, band_p1, None)
    }

    /// [`Self::build_band`] with an optional QQR-3 distance screen applied to
    /// every 3-index block this source builds (in-core AND spilled).
    ///
    /// The screen must stay FIXED for the source's lifetime: `for_each_block`
    /// may rebuild a block, and a rebuilt block must skip exactly the triples
    /// the original skipped. See `threeindex::eri3_block_screened`'s purity
    /// contract.
    pub fn build_band_screened(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        band_p0: usize,
        band_p1: usize,
        screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
    ) -> Result<Self, FerricError> {
        Self::build_band_beside(op, (obs, dfbs), budget_bytes, (band_p0, band_p1), screen, 0)
    }

    /// [`Self::build`] for a raw tensor that DF-K dresses into a band of
    /// `dressed_beside` bytes held in core beside it (0: exactly
    /// [`Self::build`]). The unpacked in-core tier is taken only when the raw
    /// tensor AND that band fit the budget and the pool; otherwise the raw
    /// tensor is held packed when that fits, so a dressed band that fits
    /// beside a packed raw tensor is not pushed to disk by an unpacked one
    /// twice its size. Every value is the unpacked tier's (`eri3_block` is
    /// pure, and the dressing reads both layouts bitwise alike).
    pub fn build_beside(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        dressed_beside: usize,
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        Self::build_band_beside(
            op,
            (obs, dfbs),
            budget_bytes,
            (0, naux),
            None,
            dressed_beside,
        )
    }

    /// [`Self::build_band_screened`] with the tier chosen beside a dressed
    /// band of `dressed_beside` bytes ([`Self::build_beside`]).
    fn build_band_beside(
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        budget_bytes: usize,
        (band_p0, band_p1): (usize, usize),
        screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
        dressed_beside: usize,
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        let nao = obs.nbasis();
        assert!(
            band_p0 <= band_p1 && band_p1 <= naux,
            "invalid aux band [{band_p0},{band_p1}) for naux={naux}"
        );
        let band = band_p1 - band_p0;
        let needed = band
            .saturating_mul(nao)
            .saturating_mul(nao)
            .saturating_mul(8);
        let packed_bytes = band.saturating_mul(packed_len(nao)).saturating_mul(8);
        let (tier, _) = planned_residency(nao, band, budget_bytes);
        let tier = jk_storage::tier_beside(tier, (nao, band), budget_bytes, dressed_beside);
        if tier == jk_storage::Tier::Spill {
            let budget_alone = jk_storage::memory_tier_within(nao, band, budget_bytes, usize::MAX);
            report_tier_drop(TierDrop {
                tensor: "raw (P|mn)",
                tier: tier.name(),
                bytes: packed_bytes,
                budget_bytes,
                reason: if budget_alone.is_some() {
                    "pool"
                } else {
                    "budget"
                },
            });
        }
        if ooc_trace() {
            eprintln!(
                "[OOC build] naux={naux} band=[{band_p0},{band_p1}) nao={nao} needed={:.2}GB packed={:.2}GB budget={:.2}GB -> {}",
                needed as f64 / 1e9,
                packed_bytes as f64 / 1e9,
                budget_bytes as f64 / 1e9,
                tier.name(),
            );
        }
        Self::build_band_tier(
            op,
            obs,
            dfbs,
            budget_bytes,
            (band_p0, band_p1),
            screen,
            tier,
        )
    }

    /// Build the band `[band_p0, band_p1)` in the given storage `tier`. The
    /// recompute tier owns its bases and is built by
    /// [`Self::build_recompute_band`] instead.
    pub(crate) fn build_band_tier(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        (band_p0, band_p1): (usize, usize),
        screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
        tier: jk_storage::Tier,
    ) -> Result<Self, FerricError> {
        match tier {
            jk_storage::Tier::InCore => {
                Self::build_unpacked_in_core(op, obs, dfbs, (band_p0, band_p1), screen)
            }
            jk_storage::Tier::InCorePacked => {
                Self::build_packed_in_core(op, obs, dfbs, budget_bytes, (band_p0, band_p1), screen)
            }
            jk_storage::Tier::Spill => {
                Self::build_spilled(op, obs, dfbs, budget_bytes, (band_p0, band_p1), screen)
            }
            jk_storage::Tier::Recompute => Err(FerricError::General(
                "the recompute tier owns its bases: use build_recompute_band".into(),
            )),
        }
    }

    /// In-core: build exactly the band (global rows [band_p0, band_p1)).
    /// `eri3_block` returns a (band, nao, nao) tensor indexed band-locally.
    fn build_unpacked_in_core(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        (band_p0, band_p1): (usize, usize),
        screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
    ) -> Result<Self, FerricError> {
        let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
        let band = band_p1 - band_p0;
        let needed = band
            .saturating_mul(nao)
            .saturating_mul(nao)
            .saturating_mul(8);
        let _charge = charge_three_index("DF 3-index (P|mn) in-core", needed)?;
        let eri = crate::threeindex::eri3_block_screened(op, obs, dfbs, band_p0, band_p1, screen)?;
        Ok(Self {
            naux,
            nao,
            block_naux: band.max(1),
            band_p0,
            band_p1,
            backend: Backend::InCore(eri),
            _charge,
        })
    }

    /// Spill the packed band to a temporary file, double-buffered.
    fn build_spilled(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        (band_p0, band_p1): (usize, usize),
        screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
    ) -> Result<Self, FerricError> {
        let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
        let band = band_p1 - band_p0;
        // Double-buffered spill: a producer thread computes block N+1 (via the
        // rayon-parallel `eri3_block`) while this thread writes block N to
        // disk, so compute and I/O overlap instead of serializing. A rendezvous
        // `sync_channel(0)` bounds the pipeline to exactly TWO live blocks at
        // any instant (one being written, one being computed) — the producer's
        // `send` blocks until the writer takes the previous block, so it never
        // runs more than one block ahead. `spill_block_naux_for` sizes each
        // block to half the budget so that pair stays inside the ceiling
        // (budget-honest). The write thread does pure I/O — no rayon here.
        //
        // Block content is byte-identical to a serial loop: `eri3_block`
        // is write-once per element (see threeindex.rs) and blocks are written
        // in the same p0-ascending order, so the on-disk file — and thus the
        // read-back path in `for_each_block` — is unchanged.
        // Preflight BEFORE creating the file or computing a single block:
        // refuse a spill the destination cannot hold, and announce the
        // per-SCF-iteration re-read cost the caller did not ask for.
        // `needed` is the UNPACKED band size, used for the in-core decision
        // above. What this branch actually WRITES is the packed triangle,
        // ~half that -- so preflight the packed figure or the disk guard
        // refuses spills that would comfortably fit, and the warning quotes
        // a size and an IO time that are both 2x too large.
        let spill_bytes = (band as u64)
            .saturating_mul(packed_len(nao) as u64)
            .saturating_mul(8);
        preflight_spill(spill_bytes as usize, SpillKind::Raw)?;
        let block_naux = running_spill_block_naux(budget_bytes, nao, band);
        let pair = packed_len(nao);
        let build_charge = charge_three_index_soft(
            "DF 3-index (P|mn) spill build blocks",
            spill_build_bytes(band, block_naux, nao),
        );
        let mut file = SlabFile::create_preflighted(band, pair, AO_SPILL_LABEL)?;
        store::trace::note(AO_SPILL_LABEL, store::Tier::Disk, band, block_naux);

        // Channel carries either a computed block or a producer-side error.
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Array3<f64>, FerricError>>(0);

        std::thread::scope(|s| -> Result<(), FerricError> {
            // Producer: compute blocks in ascending GLOBAL p0 order over the
            // band [band_p0, band_p1), hand each off. Only band rows are ever
            // computed or spilled — the on-disk file holds exactly the band.
            s.spawn(move || {
                let mut p0 = band_p0;
                while p0 < band_p1 {
                    let p1 = (p0 + block_naux).min(band_p1);
                    let blk = crate::threeindex::eri3_block_screened(op, obs, dfbs, p0, p1, screen);
                    let is_err = blk.is_err();
                    // If the receiver hung up (writer hit an I/O error and
                    // returned early), stop producing.
                    if tx.send(blk).is_err() || is_err {
                        return;
                    }
                    p0 = p1;
                }
            });

            // Consumer (this thread): write each block as it arrives. Pure I/O.
            let mut row = 0usize;
            for blk in rx.iter() {
                let mut blk = blk?;
                // Store the PACKED μν triangle: half the bytes written, and
                // half the bytes re-read on every subsequent streaming pass
                // (which for DfK is every SCF iteration -- the cost the
                // spill warning quantifies). Packed in place, because a separate
                // buffer would be a third live block beside the two this
                // pipeline is sized for.
                let b = blk.shape()[0];
                let n = pack_lower_triangle_in_place(&mut blk, nao)?;
                debug_assert_eq!(n, b * pair);
                let flat = blk
                    .as_slice()
                    .ok_or_else(|| FerricError::General("spill: non-contiguous block".into()))?;
                file.write_rows(row, &flat[..n])?;
                row += b;
                // Evict just-written pages so the cgroup-charged page cache does
                // not accumulate the whole (>budget) file.
                file.drop_written_pages()?;
            }
            Ok(())
        })?;

        file.finish_writes()?;
        drop(build_charge);
        // The spilled tensor lives on DISK; what is RESIDENT is what a
        // read-back pass holds, so that is what is charged.
        let _charge = charge_three_index_soft(
            "DF 3-index (P|mn) spill scratch",
            spill_read_bytes(block_naux, nao),
        );
        let scratch = unallocated_block(nao);
        Ok(Self {
            naux,
            nao,
            block_naux,
            band_p0,
            band_p1,
            backend: Backend::DiskSpill { file, scratch },
            _charge,
        })
    }

    /// Build the band `[band_p0, band_p1)` directly into the packed in-core
    /// backend. The unpacked tensor is NEVER materialised whole (that is the
    /// footprint this tier exists to avoid): blocks of at most
    /// `packed_scratch_rows` aux rows are computed and packed in turn.
    ///
    /// `eri3_block_screened` is a pure, write-once-per-element function of its
    /// row range, so the packed values are bit-identical to packing the
    /// one-shot tensor.
    fn build_packed_in_core(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        band: (usize, usize),
        screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
    ) -> Result<Self, FerricError> {
        let (band_p0, band_p1) = band;
        let naux = dfbs.nbasis();
        let nao = obs.nbasis();
        let rows = band_p1 - band_p0;
        let pair = packed_len(nao);
        let packed_bytes = rows.saturating_mul(pair).saturating_mul(8);
        let _charge = charge_three_index("DF 3-index (P|mn) in-core packed", packed_bytes)?;
        let step = packed_scratch_rows(packed_bytes, nao, budget_bytes).min(rows.max(1));
        let mut packed = Array2::<f64>::zeros((rows, pair));
        let mut p0 = band_p0;
        while p0 < band_p1 {
            let p1 = (p0 + step).min(band_p1);
            let blk = crate::threeindex::eri3_block_screened(op, obs, dfbs, p0, p1, screen)?;
            let dst = packed
                .slice_mut(ndarray::s![p0 - band_p0..p1 - band_p0, ..])
                .into_slice()
                .ok_or_else(|| FerricError::General("packed rows not contiguous".into()))?;
            pack_lower_triangle(&blk.view(), nao, dst);
            p0 = p1;
        }
        Ok(Self {
            naux,
            nao,
            block_naux: step,
            band_p0,
            band_p1,
            backend: Backend::InCorePacked {
                packed,
                scratch: None,
            },
            _charge,
        })
    }

    /// This source with an unpacked in-core tensor packed in place into the
    /// packed in-core tier: the same values, half the memory and pool charge,
    /// and the reads of the tier a smaller budget holds, so what is computed
    /// from it does not depend on which of the two fitted. Its unpack scratch
    /// is sized to `budget_bytes` as a built one's. Any other tier is returned
    /// as it is.
    pub fn into_packed(mut self, budget_bytes: usize) -> Result<Self, FerricError> {
        let empty = Backend::InCore(unallocated_block(self.nao));
        let mut eri = match std::mem::replace(&mut self.backend, empty) {
            Backend::InCore(eri) => eri,
            other => {
                self.backend = other;
                return Ok(self);
            }
        };
        let (rows, pair) = (eri.shape()[0], packed_len(self.nao));
        let len = pack_lower_triangle_in_place(&mut eri, self.nao)?;
        let (mut data, offset) = eri.into_raw_vec_and_offset();
        if offset.unwrap_or(0) != 0 {
            return Err(FerricError::General(
                "pack: the in-core tensor does not start at its allocation".into(),
            ));
        }
        data.truncate(len);
        data.shrink_to_fit();
        let packed = Array2::from_shape_vec((rows, pair), data)
            .map_err(|e| FerricError::General(format!("pack: {e}")))?;
        let bytes = len.saturating_mul(8);
        self._charge.shrink_to(bytes);
        self.block_naux = packed_scratch_rows(bytes, self.nao, budget_bytes).min(rows.max(1));
        self.backend = Backend::InCorePacked {
            packed,
            scratch: None,
        };
        Ok(self)
    }

    /// A band of the packed `(P|μν)` tensor, or of DF-K's dressed one,
    /// filled outside this module (the RI-JK fill spread over MPI ranks,
    /// `ferric_scf::df_aux_dist`): `packed` holds the rows `band` of the
    /// `naux`-row tensor, one row of `packed_len(nao)` per aux function in
    /// `(μ, ν ≤ μ)` row-major order, exactly what [`Self::packed_flat`] returns
    /// of a packed in-core build. Held as that tier, hard-charged to the
    /// pool under `label`; its unpack scratch is sized to `budget_bytes` as a
    /// built one's.
    pub fn from_packed_band(
        packed: Array2<f64>,
        (naux, nao): (usize, usize),
        (band_p0, band_p1): (usize, usize),
        budget_bytes: usize,
        label: &'static str,
    ) -> Result<Self, FerricError> {
        Self::check_packed_band(packed.dim(), (naux, nao), (band_p0, band_p1))?;
        let rows = band_p1 - band_p0;
        let packed_bytes = packed.len().saturating_mul(8);
        let _charge = charge_three_index(label, packed_bytes)?;
        let step = packed_scratch_rows(packed_bytes, nao, budget_bytes).min(rows.max(1));
        Ok(Self {
            naux,
            nao,
            block_naux: step,
            band_p0,
            band_p1,
            backend: Backend::InCorePacked {
                packed,
                scratch: None,
            },
            _charge,
        })
    }

    /// [`Self::from_packed_band`] of DF-K's dressed band stored as f32: each
    /// value rounded once by `rounding`, the tier `build_dressed_band_packed`
    /// builds for `DressedLayout::PackedF32`. `Ok(Err(..))` hands the f64 band
    /// back, with the `(row, col, value)` of a value beyond the f32 range, so
    /// the caller keeps it at f64.
    #[allow(clippy::type_complexity)]
    pub fn from_packed_band_f32(
        packed: Array2<f64>,
        (naux, nao): (usize, usize),
        (band_p0, band_p1): (usize, usize),
        rounding: F32Rounding,
        label: &'static str,
    ) -> Result<Result<Self, (Array2<f64>, (usize, usize, f64))>, FerricError> {
        Self::check_packed_band(packed.dim(), (naux, nao), (band_p0, band_p1))?;
        let bad = packed.indexed_iter().find_map(|((r, c), &x)| {
            (x.is_finite() && !rounding.round(x).is_finite()).then_some((band_p0 + r, c, x))
        });
        if let Some(at) = bad {
            return Ok(Err((packed, at)));
        }
        let _charge = charge_three_index(label, packed.len().saturating_mul(4))?;
        let mut data = Array2::<f32>::zeros(packed.dim());
        {
            use rayon::prelude::*;
            let src = packed
                .as_slice()
                .ok_or_else(|| FerricError::General("packed band not contiguous".into()))?;
            data.as_slice_mut()
                .expect("a fresh array is contiguous")
                .par_iter_mut()
                .zip(src.par_iter())
                .for_each(|(d, &x)| *d = rounding.round(x));
        }
        drop(packed);
        Ok(Ok(Self {
            naux,
            nao,
            block_naux: (band_p1 - band_p0).max(1),
            band_p0,
            band_p1,
            backend: Backend::InCoreF32 { data, screen: None },
            _charge,
        }))
    }

    fn check_packed_band(
        dim: (usize, usize),
        (naux, nao): (usize, usize),
        (band_p0, band_p1): (usize, usize),
    ) -> Result<(), FerricError> {
        if band_p0 > band_p1 || band_p1 > naux || dim != (band_p1 - band_p0, packed_len(nao)) {
            return Err(FerricError::General(format!(
                "packed band: {dim:?} for rows [{band_p0}, {band_p1}) of a {naux}-row tensor \
                 on {nao} basis functions"
            )));
        }
        Ok(())
    }

    /// Bytes the pair-screened tier stores for a band of `band` aux rows.
    pub fn pair_screened_bytes(band: usize, screen: &PairScreen) -> usize {
        band.saturating_mul(screen.ncols()).saturating_mul(8)
    }

    /// Build the band `[band_p0, band_p1)` as the pair-screened in-core tier:
    /// only `screen`'s kept pairs, computed straight into the compressed layout
    /// (no unpacked block, no scratch). Hard-charged like the packed tier.
    pub fn build_pair_screened_in_core(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        (band_p0, band_p1): (usize, usize),
        screen: std::sync::Arc<PairScreen>,
    ) -> Result<Self, FerricError> {
        pair_screen::check_band(dfbs, (band_p0, band_p1))?;
        let rows = band_p1 - band_p0;
        let _charge = charge_three_index(
            "DF 3-index (P|mn) in-core packed, pair-screened",
            Self::pair_screened_bytes(rows, &screen),
        )?;
        let mut data = Array2::<f64>::zeros((rows, screen.ncols()));
        pair_screen::fill_eri3_pairs(op, obs, dfbs, (band_p0, band_p1), &screen, &mut data)?;
        Ok(Self {
            naux: dfbs.nbasis(),
            nao: obs.nbasis(),
            block_naux: rows.max(1),
            band_p0,
            band_p1,
            backend: Backend::InCorePairScreened { data, screen },
            _charge,
        })
    }

    /// Build a DRESSED source: `out[P,:,:] = Σ_Q m[P,Q] · raw[Q,:,:]`, honoring budget.
    /// `raw` is consumed (streamed) and `m` is (naux, naux). Produces the FULL
    /// aux range `[0, naux)`.
    pub fn build_dressed(
        raw: &mut ThreeIndexSource,
        m: &Array2<f64>,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        let naux = raw.naux();
        Self::build_dressed_band(raw, m, budget_bytes, 0, naux)
    }

    /// Build a DRESSED source restricted to the GLOBAL aux band `[band_p0,
    /// band_p1)`:  `out[P,:,:] = Σ_Q m[P,Q] · raw[Q,:,:]`  for P ∈ `[band_p0,
    /// band_p1)`. The dressing SUM runs over ALL Q, so `raw` MUST be the FULL
    /// `[0, naux)` source (it is streamed block-by-block; `raw` may itself be
    /// budget-bounded / disk-spilled so its full footprint need not be resident).
    /// The OUTPUT holds only the band — this is the memory lever for MPI DF-K:
    /// each rank dresses/holds only its own aux-band of `B[P,μ,ν]`.
    pub fn build_dressed_band(
        raw: &mut ThreeIndexSource,
        m: &Array2<f64>,
        budget_bytes: usize,
        band_p0: usize,
        band_p1: usize,
    ) -> Result<Self, FerricError> {
        let numeric = ferric_core::memory::resolve_numeric_budget(None);
        Self::build_dressed_band_at(raw, m, (budget_bytes, numeric), (band_p0, band_p1))
    }

    /// [`build_dressed_band`](Self::build_dressed_band) for a caller with a
    /// numeric budget of its own (an explicit one, or a share): `live` bytes
    /// decide what is held, `numeric` the height of a spilled dressing's matrix
    /// products.
    pub fn build_dressed_band_at(
        raw: &mut ThreeIndexSource,
        m: &Array2<f64>,
        (budget_bytes, numeric): (usize, BudgetResolution),
        (band_p0, band_p1): (usize, usize),
    ) -> Result<Self, FerricError> {
        let naux = raw.naux();
        assert!(
            raw.band_p0 == 0 && raw.band_p1 == naux,
            "build_dressed_band requires a FULL raw source (all Q); got raw band [{},{})",
            raw.band_p0,
            raw.band_p1,
        );
        assert!(
            band_p0 <= band_p1 && band_p1 <= naux,
            "invalid aux band [{band_p0},{band_p1}) for naux={naux}"
        );
        let nao = raw.nao();
        let band = band_p1 - band_p0;
        // Sizing is on the BAND footprint (what this rank actually holds), not the
        // full tensor — so a rank's budget applies to ITS band.
        let needed = band
            .saturating_mul(nao)
            .saturating_mul(nao)
            .saturating_mul(8);
        let block_naux = block_naux_for(budget_bytes, nao);
        // Admit against what the pool has FREE, atomically with the debit. `raw`
        // is resident throughout (DF-J keeps it for the whole SCF), so a band
        // that fits the budget once can still not fit it twice. Asking only the
        // budget admitted those, built the whole tensor, and then died in the
        // charge. Every run this reroutes would die there, so no result moves;
        // with no pool the reservation is inert and this is the budget test.
        let fast_path_fits = !raw.is_incore()
            || fast_path_plan(
                budget_bytes,
                (band, naux),
                band.div_ceil(DRESS_ROW_BLOCK),
                nao,
            )
            .check()
            .is_ok();
        let (in_core_charge, memory_refused) =
            admit_dressed_in_core(needed, budget_bytes, fast_path_fits);
        let in_core = in_core_charge.is_some();
        if memory_refused && jk_storage() == JkStorage::Memory {
            return Err(FerricError::General(format!(
                "jk_storage = \"memory\": the dressed 3-index tensor ({:.3} GB) fits the budget \
                 but not beside what is already resident. Raise [memory] budget_gb or use \
                 jk_storage = \"auto\", \"disk\" or \"direct\".",
                needed as f64 / 1e9,
            )));
        }
        if ooc_trace() {
            eprintln!(
                "[OOC dress] naux={naux} band=[{band_p0},{band_p1}) nao={nao} needed={:.2}GB budget={:.2}GB block_naux={block_naux} -> {}",
                needed as f64 / 1e9, budget_bytes as f64 / 1e9,
                if in_core { "InCore" } else { "Spill" },
            );
        }
        // Output storage is band-local (height `band`), addressed by (P - band_p0).
        let mut out_incore: Option<Array3<f64>> = if in_core {
            Some(ferric_core::memory::zeros_huge_paged((band, nao, nao)))
        } else {
            None
        };
        let mut file: Option<SlabFile> = if in_core {
            None
        } else {
            // Same preflight as the raw path, and for the same reason
            // sized on the PACKED figure: `needed` is the unpacked band
            // (used for the in-core decision above), but what is written is
            // the μν triangle -- roughly half. Preflighting the unpacked
            // number would refuse spills that fit and overstate the IO time
            // in the warning by 2x.
            let spill_bytes = band.saturating_mul(packed_len(nao)).saturating_mul(8);
            preflight_spill(spill_bytes, SpillKind::RiKDressed)
                .map_err(|e| spill_refusal(e, memory_refused))?;
            Some(SlabFile::create_preflighted(
                band,
                packed_len(nao),
                "DF-K dressed 3-index spill",
            )?)
        };
        // FAST PATH: raw and output both fully in core. The dressing is
        // ~107 GFLOP at benzene/aug-cc-pVTZ and BLAS is pinned to one thread
        // under rayon, so it runs tile-parallel over the pool
        // ([`dress_band_in_core`]). Every GEMM column and Q boundary is a
        // compile-time constant (`DRESS_COL_BLOCK`, `DRESS_K_BLOCK`), never
        // `block_naux` (budget-derived) or the thread count: re-chunking
        // the output rows by `nthreads` once moved the benzene/aTZ SCF energy
        // by 2.9e-6 Ha and made it vary with RAYON_NUM_THREADS
        // (`dressed_tensor_bitidentical_across_thread_counts` pins it). Peak
        // residency is the one output band (the packed accumulator lives in
        // its storage) plus a Q panel per worker, both charged above.
        if in_core && raw.is_incore() {
            let arr = out_incore.as_mut().expect("in_core implies Some");
            dress_band_in_core(raw, m, arr, band_p0)?;
            return Ok(Self {
                naux,
                nao,
                block_naux: band.max(1),
                band_p0,
                band_p1,
                backend: Backend::InCore(out_incore.expect("in_core implies Some")),
                _charge: in_core_charge.expect("in_core implies a charge"),
            });
        }

        // SEQUENTIAL path accounting. Two consumers read these widths: the
        // dressing below, and DF-K through `read_rows`, its only reader.
        //
        // The in-core branch holds a Q block and a `contrib` over `out_incore`;
        // only a spilled, packed or recomputed `raw` reaches it. Reported rather
        // than enforced, printed unconditionally on a failed `check()`. Pure, so
        // `blocked_dressing_overshoot_report_for_test` pins it.
        let raw_resident = raw.tensor_resident_bytes();
        let raw_stream = raw.dress_stream_bytes();
        let df_j_stream = raw.df_j_stream_bytes();
        // Twice: `DfK` keeps the metric alive beside its inverse root `m` here.
        let m_bytes = m.len().saturating_mul(16);
        // What is held beside this path: raw, or everything in the pool when that
        // is more. Neither width below reaches a result: the read-back keeps
        // DF-K's chunks whole and a pass is whole GEMMs ([`dress_pass_rows`]).
        let held = raw_resident.max(budget_bytes.saturating_sub(pool_room()));
        let read_rows = spilled_read_rows(budget_bytes, held, (naux, nao), band);
        if let Some(arr) = out_incore.as_mut() {
            let grid_rows = DRESS_K_BLOCK.min(band);
            if let Some(report) =
                blocked_dressing_overshoot_report(budget_bytes, in_core, band, grid_rows, nao)
            {
                eprintln!(
                    "[ferric] WARNING: DF dressing (blocked, in-core output) exceeds the byte \
                     budget:\n{report}"
                );
            }
            dress_band_in_core(raw, m, arr, band_p0)?;
        } else if let Some(f) = file.as_mut() {
            let overhead =
                dressing_overhead_bytes(held.saturating_add(raw_stream), m_bytes, naux, nao);
            let live_rows = spilled_accum_rows(budget_bytes, overhead, nao);
            let (gemm_rows, accum_rows) = dress_pass_rows(live_rows, numeric, (naux, nao, band));
            let passes = band.div_ceil(accum_rows);
            if let Some(cost) = dress_pass_cost(raw, passes).filter(|_| passes > DRESS_PASS_WARN) {
                eprintln!(
                    "[ferric] WARNING: holding the DF dressing to the memory budget takes {passes} \
                     passes over the raw 3-index tensor ({cost}). Raise [memory] budget_gb to \
                     reduce it."
                );
            }
            if let Some(report) = spilled_dressing_report(
                budget_bytes,
                (held, raw_stream, m_bytes),
                (accum_rows, read_rows, df_j_stream),
                (naux, nao),
            ) {
                eprintln!(
                    "[ferric] WARNING: the spilled DF J/K path cannot fit the byte budget in the \
                     phases below, even at its minimum widths:\n{report}"
                );
            }
            if rayon::current_num_threads() > NOMINAL_K_WORKERS {
                eprintln!(
                    "[ferric] note: the spilled DF-K read-back is sized for {NOMINAL_K_WORKERS} \
                     workers; with {} its per-worker scratch can overshoot the byte budget.",
                    rayon::current_num_threads(),
                );
            }
            dress_band_to_spill(raw, m, f, (band_p0, band_p1), (gemm_rows, accum_rows))?;
        }
        let backend = match (out_incore, file) {
            (Some(arr), _) => Backend::InCore(arr),
            (None, Some(mut f)) => {
                f.finish_writes()?;
                Backend::DiskSpill {
                    file: f,
                    scratch: unallocated_block(nao),
                }
            }
            _ => unreachable!(),
        };
        Ok(Self {
            naux,
            nao,
            block_naux: if in_core { band.max(1) } else { read_rows },
            band_p0,
            band_p1,
            backend,
            // In-core: the whole dressed band is resident, already debited at
            // the decision. Spilled: the band is on disk and only what a
            // read-back pass holds is resident.
            _charge: match in_core_charge {
                Some(charge) => charge,
                None => charge_three_index_soft(
                    "DF 3-index dressed B[P,mn] spill scratch",
                    spill_read_bytes(read_rows, nao),
                ),
            },
        })
    }

    /// Bytes of the tensor itself that stay resident in this source (0 for
    /// the spill and recompute backends, which hold only a block).
    pub fn tensor_resident_bytes(&self) -> usize {
        match &self.backend {
            Backend::RoundedF32(s) => s.source().tensor_resident_bytes(),
            Backend::InCore(a) => a.len().saturating_mul(8),
            Backend::InCorePacked { packed, .. } => packed.len().saturating_mul(8),
            Backend::InCorePairScreened { data, .. } => data.len().saturating_mul(8),
            Backend::InCoreF32 { data, .. } => data.len().saturating_mul(4),
            Backend::DiskSpill { .. } | Backend::Recompute { .. } => 0,
        }
    }

    /// Bytes a packed stream of `rows` rows holds beyond the tensor.
    fn packed_stream_bytes(&self, rows: usize) -> usize {
        let pair = packed_len(self.nao);
        match &self.backend {
            Backend::RoundedF32(s) => s.source().packed_stream_bytes(rows),
            Backend::DiskSpill { .. } => 3 * rows * pair * 8,
            Backend::Recompute { .. } => rows * (self.nao * self.nao + pair) * 8,
            Backend::InCore(_)
            | Backend::InCorePacked { .. }
            | Backend::InCorePairScreened { .. }
            | Backend::InCoreF32 { .. } => 0,
        }
    }

    /// What the dressing's stream of this source holds beyond the tensor.
    fn dress_stream_bytes(&self) -> usize {
        self.packed_stream_bytes(DRESS_K_BLOCK)
    }

    /// What DF-J's packed stream of this source holds, once it owns it.
    fn df_j_stream_bytes(&self) -> usize {
        self.packed_stream_bytes(self.packed_stream_rows(df_chunk_width(self.nao)))
    }

    /// Stream the tensor as PACKED `(q, pair)` blocks of [`DRESS_K_BLOCK`] rows
    /// on the dressing's Q grid, whatever the backend: a dense in-core source
    /// packs each block into one reused scratch block, the packed, spilled and
    /// recomputed ones hand out their own rows (plus a short read-ahead).
    fn for_each_dress_k_block_packed(
        &mut self,
        mut f: impl FnMut(usize, ndarray::ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (nao, band) = (self.nao, self.band_naux());
        let pair = packed_len(nao);
        if let Some(flat) = self.incore_flat() {
            use rayon::prelude::*;
            let mut scratch = vec![0.0f64; DRESS_K_BLOCK.min(band) * pair];
            for q0 in (0..band).step_by(DRESS_K_BLOCK) {
                let b = DRESS_K_BLOCK.min(band - q0);
                scratch[..b * pair]
                    .par_chunks_mut(pair.max(1))
                    .enumerate()
                    .for_each(|(l, dst)| {
                        let src = flat.row(q0 + l);
                        let src = src.as_slice().expect("dense raw rows are contiguous");
                        for mu in 0..nao {
                            let s = packed_len(mu);
                            dst[s..=s + mu].copy_from_slice(&src[mu * nao..=mu * nao + mu]);
                        }
                    });
                let blk = ndarray::ArrayView2::from_shape((b, pair), &scratch[..b * pair])
                    .map_err(|e| FerricError::General(format!("raw pack: {e}")))?;
                f(q0, blk)?;
            }
            return Ok(());
        }
        self.for_each_packed_rows(DRESS_K_BLOCK, |blk| {
            let rows = blk.data.nrows();
            for l in (0..rows).step_by(DRESS_K_BLOCK) {
                let b = DRESS_K_BLOCK.min(rows - l);
                f(blk.p0 + l, blk.data.slice(ndarray::s![l..l + b, ..]))?;
            }
            Ok(())
        })
    }

    /// True when the tensor is held in memory in any layout (dense, packed,
    /// pair-screened or f32), i.e. neither spilled to disk nor recomputed.
    pub fn is_resident(&self) -> bool {
        match &self.backend {
            Backend::DiskSpill { .. } | Backend::Recompute { .. } => false,
            Backend::RoundedF32(s) => s.source().is_resident(),
            _ => true,
        }
    }

    /// True when the whole band is resident (no disk spill).
    pub fn is_incore(&self) -> bool {
        matches!(self.backend, Backend::InCore(_))
    }

    /// The resident tensor as a flat `(band_naux, nao*nao)` view; `None` when
    /// spilled. Rows are band-local (global P maps to `P - band_p0`).
    pub fn incore_flat(&self) -> Option<ndarray::ArrayView2<'_, f64>> {
        match &self.backend {
            Backend::InCore(eri) => {
                let (b, n1, n2) = eri.dim();
                eri.view().into_shape_with_order((b, n1 * n2)).ok()
            }
            _ => None,
        }
    }

    /// The resident packed lower-μν triangle as a `(band_naux, nao(nao+1)/2)`
    /// view, rows band-local, columns in `(μ, ν≤μ)` row-major order; `None`
    /// unless this source is the packed in-core tier.
    ///
    /// A consumer contracting a μν-symmetric quantity (RI-J) reads these rows
    /// directly and moves half the bytes of the unpacked tensor.
    pub fn packed_flat(&self) -> Option<ndarray::ArrayView2<'_, f64>> {
        match &self.backend {
            Backend::InCorePacked { packed, .. } => Some(packed.view()),
            _ => None,
        }
    }

    /// The resident pair-screened tensor `(band_naux, screen.ncols())` and its
    /// column layout; `None` unless this source is the pair-screened tier.
    /// Rows are band-local, columns in [`PairScreen::cols`] order.
    pub fn pair_screened(&self) -> Option<(ndarray::ArrayView2<'_, f64>, &PairScreen)> {
        match &self.backend {
            Backend::InCorePairScreened { data, screen } => Some((data.view(), screen.as_ref())),
            _ => None,
        }
    }

    /// Bytes of an f64 tensor held whole and unscreened in memory (the
    /// unpacked or the packed in-core tier, i.e. every `(P|μν)` of the band
    /// as `eri3_block` wrote it), or `None` for any other tier: spilled,
    /// recomputed, pair-screened or f32. Only such a source can stand in for
    /// a fresh `eri3_block` ([`Self::rows_f64`]).
    pub fn resident_f64_bytes(&self) -> Option<usize> {
        match &self.backend {
            Backend::InCore(eri) => Some(eri.len() * 8),
            Backend::InCorePacked { packed, .. } => Some(packed.len() * 8),
            _ => None,
        }
    }

    /// Bytes of an f64 tensor held in memory that a gradient can read: the
    /// tiers of [`Self::resident_f64_bytes`] plus the pair-screened tier
    /// ([`Self::pair_screened`]); `None` for spilled, recomputed and f32.
    pub fn kept_f64_bytes(&self) -> Option<usize> {
        match &self.backend {
            Backend::InCorePairScreened { data, .. } => Some(data.len() * 8),
            _ => self.resident_f64_bytes(),
        }
    }

    /// The GLOBAL aux rows `[p0, p1)` as a `(p1 - p0, nao, nao)` view with the
    /// values `eri3_block(op, obs, dfbs, p0, p1)` returns (the packed tier
    /// stores the lower triangle of that exactly symmetric block, so
    /// unpacking restores it bit for bit). The unpacked tier is viewed in
    /// place; the packed tier is unpacked into `scratch` (resized to fit).
    /// Errors unless [`Self::resident_f64_bytes`] is `Some` and the rows lie
    /// in the band.
    pub fn rows_f64<'a>(
        &'a self,
        p0: usize,
        p1: usize,
        scratch: &'a mut Array3<f64>,
    ) -> Result<ArrayView3<'a, f64>, FerricError> {
        if p0 > p1 || p0 < self.band_p0 || p1 > self.band_p1 {
            return Err(FerricError::General(format!(
                "rows_f64: rows [{p0}, {p1}) outside the band [{}, {})",
                self.band_p0, self.band_p1
            )));
        }
        let (l0, l1, nao) = (p0 - self.band_p0, p1 - self.band_p0, self.nao);
        match &self.backend {
            Backend::InCore(eri) => Ok(eri.slice(ndarray::s![l0..l1, .., ..])),
            Backend::InCorePacked { packed, .. } => {
                if scratch.dim() != (l1 - l0, nao, nao) || !scratch.is_standard_layout() {
                    *scratch = Array3::zeros((l1 - l0, nao, nao));
                }
                let rows = packed.slice(ndarray::s![l0..l1, ..]);
                let src = rows.as_slice().ok_or_else(|| {
                    FerricError::General("rows_f64: packed rows are not contiguous".into())
                })?;
                unpack_lower_triangle(src, nao, l1 - l0, scratch);
                Ok(scratch.view())
            }
            _ => Err(FerricError::General(
                "rows_f64 needs the unpacked or packed f64 in-core tier".into(),
            )),
        }
    }

    /// Can [`Self::for_each_packed_block`] serve this source? True for the
    /// packed in-core tier, the disk spill and the recompute backend; false for
    /// the unpacked in-core tensor, which has no packed rows to hand out, and
    /// for the pair-screened tier, whose rows lack the dropped pairs.
    pub fn supports_packed_stream(&self) -> bool {
        streams_packed(&self.backend)
    }

    /// Aux rows per packed block for a streamed backend: a third of the
    /// unpacked block this source was sized for (three blocks can be live: one
    /// being consumed, one queued, one being read), capped at
    /// [`PACKED_STREAM_BLOCK_CAP_BYTES`], floored at `align` rows and rounded
    /// DOWN to a multiple of `align`.
    fn packed_stream_rows(&self, align: usize) -> usize {
        let pair_bytes = packed_len(self.nao) * 8;
        let unpacked = self.block_naux * self.nao * self.nao * 8;
        let target = (unpacked / 3).min(PACKED_STREAM_BLOCK_CAP_BYTES);
        let rows = (target / pair_bytes.max(1)).max(align);
        (rows / align * align).max(align)
    }

    /// Stream the band as PACKED blocks, in ascending order, without ever
    /// unpacking. `p0` is the GLOBAL aux index of the block's first row.
    ///
    /// Every block except the last has a row count that is a multiple of
    /// `align`, so a consumer that folds fixed `align`-row chunks gets the SAME
    /// chunks, in the same order, whatever the backend or block size -- which
    /// is what keeps a chunked reduction bit-identical across backends.
    ///
    /// The spill backend reads blocks on a helper thread so the disk read of
    /// block N+1 overlaps the consumer's work on block N. Errors if the source
    /// is the unpacked in-core tensor (see [`Self::supports_packed_stream`]).
    pub fn for_each_packed_block(
        &mut self,
        align: usize,
        f: impl FnMut(PackedBlock<'_>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let align = align.max(1);
        let rows = self.packed_stream_rows(align);
        self.for_each_packed_rows(rows, f)
    }

    /// [`Self::for_each_packed_block`] at an explicit block height.
    fn for_each_packed_rows(
        &mut self,
        rows: usize,
        f: impl FnMut(PackedBlock<'_>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (band, band_p0, nao) = (self.band_naux(), self.band_p0, self.nao);
        // The read-ahead pipeline holds up to three blocks (one consumed, one
        // queued, one being read) and the recompute backend one unpacked block
        // plus its packed copy; neither is part of the tensor's own charge.
        let _charge = match &self.backend {
            Backend::DiskSpill { .. } => Some(charge_three_index_soft(
                "DF 3-index packed read-ahead blocks",
                3 * rows * packed_len(nao) * 8,
            )),
            Backend::Recompute { .. } => Some(charge_three_index_soft(
                "DF 3-index packed recompute block",
                rows * (nao * nao + packed_len(nao)) * 8,
            )),
            _ => None,
        };
        match &mut self.backend {
            Backend::InCore(_)
            | Backend::InCorePairScreened { .. }
            | Backend::InCoreF32 { .. }
            | Backend::RoundedF32(_) => Err(FerricError::General(
                "packed streaming needs a packed, spilled or recompute source".into(),
            )),
            Backend::InCorePacked { packed, .. } => stream_packed_whole(packed, band_p0, f),
            Backend::DiskSpill { file, .. } => {
                stream_spill_packed(file, packed_len(nao), (band_p0, rows), f)
            }
            Backend::Recompute {
                op,
                obs,
                dfbs,
                screen,
                ..
            } => {
                let scr = screen.as_ref().map(|(b, t)| (b.as_ref(), *t));
                stream_recompute_packed((*op, obs, dfbs, scr), (band, band_p0, rows), f)
            }
        }
    }

    /// Free the unpacked scratch block a packed in-core source allocated for
    /// `for_each_block`. The next `for_each_block` allocates it again, so this is
    /// safe at any point; a consumer that streams once (the DF-K dressing) calls
    /// it so the block is not held for the rest of the SCF. A no-op for every
    /// other tier.
    pub fn release_scratch(&mut self) {
        drop_stream_block(&mut self.backend, self.nao);
    }

    /// Bytes of the unpacked scratch block currently held (0 until a source has
    /// streamed with `for_each_block`, and again after `release_scratch`).
    pub fn scratch_bytes(&self) -> usize {
        stream_block_bytes(&self.backend)
    }

    /// Is this source the packed in-core tier? Test hook, paired with
    /// [`Self::is_spilled_for_test`].
    #[doc(hidden)]
    pub fn is_packed_incore_for_test(&self) -> bool {
        matches!(self.backend, Backend::InCorePacked { .. })
    }

    /// GLOBAL `[q0, q1)` aux ranges that [`Self::for_each_block`] yields, in the
    /// same ascending order. Callers that replace `for_each_block` with their own
    /// loop MUST sweep these exact edges to keep floating-point accumulation
    /// order (and hence bit-identity) unchanged.
    pub fn block_edges(&self) -> Vec<(usize, usize)> {
        let band = self.band_naux();
        let step = self.block_naux.max(1);
        let mut v = Vec::with_capacity(band.div_ceil(step));
        let mut l0 = 0;
        while l0 < band {
            let l1 = (l0 + step).min(band);
            v.push((self.band_p0 + l0, self.band_p0 + l1));
            l0 = l1;
        }
        v
    }

    /// Is this source backed by on-demand recompute?
    ///
    /// Test hook, paired with [`Self::is_spilled_for_test`]: a contract that
    /// cannot see WHICH backend it got cannot distinguish "recomputed
    /// correctly" from "silently still spilling".
    #[doc(hidden)]
    pub fn is_recompute_for_test(&self) -> bool {
        matches!(self.backend, Backend::Recompute { .. })
    }

    /// Is this source backed by the disk spill?
    ///
    /// Test hook. A reachability guard that cannot see which backend it got
    /// asserts nothing — a "spilled" source that silently stayed in core makes
    /// every downstream contract vacuous.
    #[doc(hidden)]
    pub fn is_spilled_for_test(&self) -> bool {
        matches!(self.backend, Backend::DiskSpill { .. })
    }

    /// GLOBAL number of aux functions (full tensor height), regardless of band.
    pub fn naux(&self) -> usize {
        self.naux
    }
    /// Number of AO basis functions.
    pub fn nao(&self) -> usize {
        self.nao
    }
    /// The GLOBAL aux range `[p0, p1)` this source actually holds. `0..naux` for
    /// a full (non-banded) source.
    pub fn band(&self) -> (usize, usize) {
        (self.band_p0, self.band_p1)
    }
    /// Number of aux rows resident in THIS source's band (`band_p1 - band_p0`).
    pub fn band_naux(&self) -> usize {
        self.band_p1 - self.band_p0
    }
    /// Number of aux-blocks in this source's band.
    pub fn n_blocks(&self) -> usize {
        self.band_naux().div_ceil(self.block_naux.max(1))
    }
    /// Aux rows per block (last block may be smaller).
    pub fn block_naux(&self) -> usize {
        self.block_naux
    }

    /// Primary iteration API. Calls `f` once per aux-block, in order, over the
    /// resident band. `blk.p0` is the GLOBAL aux index of the block's first row
    /// (∈ [band_p0, band_p1)); the block data is the band-local storage sliced to
    /// that block. Consumers slice a (naux, naux) metric / (naux,) coefficient
    /// vector with `blk.p0` (global), so J/K contributions are placed correctly
    /// whether the source is full or a per-rank band.
    pub fn for_each_block(
        &mut self,
        f: impl FnMut(AuxBlock<'_>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        self.for_each_block_of(self.block_naux.max(1), f)
    }

    /// [`Self::for_each_block`] in pieces of exactly `grid` rows from the start
    /// of the band (the last may be shorter), whatever the tier and its block
    /// height. For a consumer that sums over the aux index with one GEMM per
    /// piece: its result then does not follow the memory. Holds at least `grid`
    /// unpacked rows where the tier is not dense in core.
    pub fn for_each_block_on_grid(
        &mut self,
        grid: usize,
        mut f: impl FnMut(AuxBlock<'_>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let grid = grid.max(1);
        let step = (self.block_naux / grid).max(1) * grid;
        self.for_each_block_of(step.min(self.band_naux().max(1)), |blk| {
            for (k, data) in blk
                .data
                .axis_chunks_iter(ndarray::Axis(0), grid)
                .enumerate()
            {
                f(AuxBlock {
                    p0: blk.p0 + k * grid,
                    data,
                })?;
            }
            Ok(())
        })
    }

    /// [`Self::for_each_block`] at an explicit block height.
    fn for_each_block_of(
        &mut self,
        step: usize,
        f: impl FnMut(AuxBlock<'_>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let band = self.band_naux();
        let band_p0 = self.band_p0;
        let nao = self.nao;
        // Never a block larger than the band: the scratch is allocated at `step`.
        let step = step.clamp(1, band.max(1));
        match &mut self.backend {
            Backend::InCore(eri) => stream_in_core(eri, band, band_p0, step, f),
            Backend::InCorePairScreened { .. } => Err(FerricError::General(
                "a pair-screened source has no unpacked blocks: read it through pair_screened()"
                    .into(),
            )),
            Backend::InCoreF32 { .. } | Backend::RoundedF32(_) => Err(FerricError::General(
                "the f32 RI-J tier has no f64 blocks: read it through for_each_ri_j_f32_block()"
                    .into(),
            )),
            Backend::InCorePacked { packed, scratch } => {
                if scratch.as_ref().is_some_and(|s| s.shape()[0] < step) {
                    *scratch = None;
                }
                // The unpacked block is allocated on this first pass; charge it
                // while the pass runs (soft: the packed tensor already holds the
                // hard charge). `release_scratch` frees it afterwards.
                let _charge = scratch.is_none().then(|| {
                    charge_three_index_soft(
                        "DF 3-index packed unpack scratch",
                        step * nao * nao * 8,
                    )
                });
                stream_packed(packed, scratch, nao, band, band_p0, step, f)
            }
            Backend::Recompute {
                op,
                obs,
                dfbs,
                scratch,
                screen,
            } => {
                let scr = screen.as_ref().map(|(b, t)| (b.as_ref(), *t));
                ensure_block(scratch, step, nao);
                stream_recompute((*op, obs, dfbs, scr), scratch, band, band_p0, step, f)
            }
            Backend::DiskSpill { file, scratch } => {
                ensure_block(scratch, step, nao);
                stream_spill(file, scratch, nao, band, band_p0, step, f)
            }
        }
    }
}

/// [`ThreeIndexSource::supports_packed_stream`] for a backend.
fn streams_packed(backend: &Backend) -> bool {
    !matches!(
        backend,
        Backend::InCore(_)
            | Backend::InCorePairScreened { .. }
            | Backend::InCoreF32 { .. }
            | Backend::RoundedF32(_)
    )
}

/// A block not yet allocated: `for_each_block` makes it on first use, so a consumer
/// of the packed stream never pays for it and `release_scratch` can hand it back.
fn unallocated_block(nao: usize) -> Array3<f64> {
    Array3::zeros((0, nao, nao))
}

fn drop_stream_block(backend: &mut Backend, nao: usize) {
    match backend {
        Backend::InCorePacked { scratch, .. } => *scratch = None,
        Backend::DiskSpill { scratch, .. } | Backend::Recompute { scratch, .. } => {
            *scratch = unallocated_block(nao);
        }
        Backend::RoundedF32(s) => s.release_scratch(),
        Backend::InCore(_) | Backend::InCorePairScreened { .. } | Backend::InCoreF32 { .. } => {}
    }
}

fn stream_block_bytes(backend: &Backend) -> usize {
    match backend {
        Backend::InCorePacked {
            scratch: Some(s), ..
        } => s.len() * 8,
        Backend::DiskSpill { scratch, .. } | Backend::Recompute { scratch, .. } => {
            scratch.len() * 8
        }
        Backend::RoundedF32(s) => s.source().scratch_bytes(),
        _ => 0,
    }
}

fn ensure_block(scratch: &mut Array3<f64>, step: usize, nao: usize) {
    if scratch.shape()[0] < step {
        *scratch = Array3::zeros((step, nao, nao));
    }
}

/// `for_each_block` over the unpacked in-core tensor: borrowed slices, no copy.
fn stream_in_core(
    eri: &Array3<f64>,
    band: usize,
    band_p0: usize,
    step: usize,
    mut f: impl FnMut(AuxBlock<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    for i in 0..band.div_ceil(step) {
        // local rows into the band-local storage; global p0 reported.
        let l0 = i * step;
        let l1 = (l0 + step).min(band);
        let view = eri.slice(ndarray::s![l0..l1, .., ..]);
        f(AuxBlock {
            p0: band_p0 + l0,
            data: view,
        })?;
    }
    Ok(())
}

/// `for_each_block` over the packed in-core tier: each block is unpacked into
/// the lazily allocated scratch, so consumers see the usual `(b, nao, nao)`.
fn stream_packed(
    packed: &Array2<f64>,
    scratch: &mut Option<Array3<f64>>,
    nao: usize,
    band: usize,
    band_p0: usize,
    step: usize,
    mut f: impl FnMut(AuxBlock<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let scratch = scratch.get_or_insert_with(|| Array3::<f64>::zeros((step, nao, nao)));
    for i in 0..band.div_ceil(step) {
        let l0 = i * step;
        let l1 = (l0 + step).min(band);
        let b = l1 - l0;
        let rows = packed.slice(ndarray::s![l0..l1, ..]);
        let src = rows
            .to_slice()
            .ok_or_else(|| FerricError::General("packed rows not contiguous".into()))?;
        unpack_lower_triangle(src, nao, b, scratch);
        let view = scratch.slice(ndarray::s![0..b, .., ..]);
        f(AuxBlock {
            p0: band_p0 + l0,
            data: view,
        })?;
    }
    Ok(())
}

/// The packed in-core tensor as ONE block.
fn stream_packed_whole(
    packed: &Array2<f64>,
    band_p0: usize,
    mut f: impl FnMut(PackedBlock<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    f(PackedBlock {
        p0: band_p0,
        data: packed.view(),
    })
}

/// Packed streaming over the spill file through the tensor store's
/// [`SlabFile::stream`]: a helper thread reads large sequential blocks (direct IO
/// when the filesystem allows it) while the consumer works on the previous one,
/// and every row is checked to arrive.
fn stream_spill_packed(
    file: &SlabFile,
    pair: usize,
    (band_p0, rows): (usize, usize),
    mut f: impl FnMut(PackedBlock<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    file.stream(rows, |l0, s| {
        let data = ndarray::ArrayView2::from_shape((s.len() / pair, pair), s)
            .map_err(|e| FerricError::General(format!("packed block shape: {e}")))?;
        f(PackedBlock {
            p0: band_p0 + l0,
            data,
        })
    })
}

/// Packed streaming for the recompute backend: rebuild each block, pack it.
fn stream_recompute_packed(
    (op, obs, dfbs, screen): (
        Operator,
        &PreparedBasis,
        &PreparedBasis,
        Option<(&crate::qqr3::QqrBounds3, f64)>,
    ),
    (band, band_p0, rows): (usize, usize, usize),
    mut f: impl FnMut(PackedBlock<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let nao = obs.nbasis();
    let pair = packed_len(nao);
    let mut buf: Vec<f64> = Vec::new();
    let mut l0 = 0usize;
    while l0 < band {
        let b = rows.min(band - l0);
        let (p0, p1) = (band_p0 + l0, band_p0 + l0 + b);
        let blk = crate::threeindex::eri3_block_screened(op, obs, dfbs, p0, p1, screen)?;
        buf.resize(b * pair, 0.0);
        pack_lower_triangle(&blk.view(), nao, &mut buf);
        let data = ndarray::ArrayView2::from_shape((b, pair), &buf[..b * pair])
            .map_err(|e| FerricError::General(format!("packed block shape: {e}")))?;
        f(PackedBlock { p0, data })?;
        l0 += b;
    }
    Ok(())
}

/// `for_each_block` for the recompute backend: rebuild each block from the
/// bases rather than reading it back.
///
/// BIT-IDENTICAL to what the in-core backend would have stored:
/// `eri3_block` is a pure function of (op, obs, dfbs, p0, p1) and write-once
/// per element, and nothing is summed across blocks here, so there is no
/// reassociation to worry about. Pinned by `mwe_recompute_backend_avoids_disk.rs`
/// CONTRACT 1. The screen is the one the source was built with -- see the
/// purity contract on `eri3_block_screened`: a rebuilt block must skip exactly
/// the triples the original build skipped.
fn stream_recompute(
    (op, obs, dfbs, screen): (
        Operator,
        &PreparedBasis,
        &PreparedBasis,
        Option<(&crate::qqr3::QqrBounds3, f64)>,
    ),
    scratch: &mut Array3<f64>,
    band: usize,
    band_p0: usize,
    step: usize,
    mut f: impl FnMut(AuxBlock<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    for i in 0..band.div_ceil(step) {
        let l0 = i * step;
        let l1 = (l0 + step).min(band);
        let p0 = band_p0 + l0;
        let b = l1 - l0;
        let mut rows = scratch.slice_mut(ndarray::s![0..b, .., ..]);
        let out = rows.as_slice_mut().expect("leading rows are contiguous");
        crate::threeindex::eri3_block_into((op, obs, dfbs), p0, screen, out)?;
        let view = scratch.slice(ndarray::s![0..b, .., ..]);
        f(AuxBlock { p0, data: view })?;
    }
    Ok(())
}

/// `for_each_block` for the disk spill: the file holds the PACKED triangle;
/// read that, then expand into `scratch` so the yielded view keeps its
/// historical `(b, nao, nao)` shape and every consumer is untouched.
/// Unpacked streaming over the spill file. Synchronous (no read-ahead): the
/// charged footprint is the one unpacked block plus its packed read buffer, and a
/// read-ahead block would be a third. Each read drops its pages from the cache.
fn stream_spill(
    file: &SlabFile,
    scratch: &mut Array3<f64>,
    nao: usize,
    band: usize,
    band_p0: usize,
    step: usize,
    mut f: impl FnMut(AuxBlock<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    for i in 0..band.div_ceil(step) {
        let l0 = i * step;
        let l1 = (l0 + step).min(band);
        let b = l1 - l0;
        unpack_lower_triangle(file.read_block(l0, b)?.rows(), nao, b, scratch);
        let view = scratch.slice(ndarray::s![0..b, .., ..]);
        f(AuxBlock {
            p0: band_p0 + l0,
            data: view,
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis_bridge::PreparedBasis;
    use crate::operator::Operator;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    fn water() -> (Molecule,) {
        (Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap(),)
    }

    /// A spilled dressing's GEMMs are the whole band where its accumulator fits,
    /// else equal parts of it, in no more passes than the room asks for. Catches:
    /// 64 rows at any budget, and a height that follows the room above the band.
    #[test]
    fn spilled_dressing_gemms_are_as_high_as_the_room_allows() {
        assert_eq!(dress_gemm_rows(1000, usize::MAX), 1024);
        assert_eq!(dress_gemm_rows(1000, 1024), 1024);
        assert_eq!(dress_gemm_rows(1000, 1023), 512);
        assert_eq!(dress_gemm_rows(1000, 0), 64);
        assert_eq!(dress_gemm_rows(40, 0), 64);
        for band in [1usize, 64, 65, 558, 1000, 3001] {
            let blocks = band.div_ceil(DRESS_ROW_BLOCK);
            for room in (0..4000).step_by(64) {
                let rows = dress_gemm_rows(band, room);
                assert!(rows <= room.max(DRESS_ROW_BLOCK), "{band}, {room}: {rows}");
                let passes = blocks.div_ceil((room / DRESS_ROW_BLOCK).max(1));
                assert_eq!(band.div_ceil(rows), passes, "{band}, {room}: {rows}");
                // The height found is its own answer, so a pinned one stays.
                assert_eq!(dress_gemm_rows(band, rows), rows);
            }
        }
    }

    /// The pass height follows the free memory, the GEMM height does not: at one
    /// GEMM height every pass height gives the same bits, odd heights included,
    /// which do move bits against the whole band.
    #[test]
    fn a_spilled_pass_height_moves_no_bit_at_one_gemm_height() {
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let n = aux.nbasis();
        let mut raw = ThreeIndexSource::build(Operator::coulomb(), &obs, &aux, usize::MAX).unwrap();
        let m = Array2::from_shape_fn((n, n), |(i, j)| ((3 * i + 7 * j) as f64).sin());
        let mut run = |gemm_rows: usize, pass: usize| -> Vec<u64> {
            let mut bits = Vec::new();
            for p0 in (0..n).step_by(pass) {
                let rows = (p0, (p0 + pass).min(n));
                let part = dress_rows_packed(&mut raw, &m, rows, (0, gemm_rows)).unwrap();
                bits.extend(part.iter().map(|x| x.to_bits()));
            }
            bits
        };
        let whole = run(n, n);
        let mut moved = false;
        for gemm_rows in [7, 13, 16] {
            let one = run(gemm_rows, gemm_rows * n.div_ceil(gemm_rows));
            for passes in [1, 2, 3] {
                let got = run(gemm_rows, passes * gemm_rows);
                assert!(got == one, "GEMMs of {gemm_rows}, passes of {passes}");
            }
            moved |= one != whole;
        }
        if !moved {
            eprintln!("note: with this BLAS no GEMM height moves a bit");
        }
    }

    /// The full-square dressing (`contrib = msub·raw; acc += contrib` over
    /// the same row and Q blocks): the reference for the triangle dressing.
    fn full_square_reference(raw: &ThreeIndexSource, m: &Array2<f64>) -> Array3<f64> {
        let (naux, nao) = (raw.naux(), raw.nao());
        let q_edges = raw.block_edges();
        let raw_flat = raw.incore_flat().expect("in-core");
        let raw_p0 = raw.band().0;
        let mut expect = Array3::<f64>::zeros((naux, nao, nao));
        let mut l = 0usize;
        while l < naux {
            let r = (l + DRESS_ROW_BLOCK).min(naux);
            let b = r - l;
            let mut acc = Array2::<f64>::zeros((b, nao * nao));
            for &(q0, q1) in q_edges.iter() {
                let mut qa = q0;
                while qa < q1 {
                    let qb = (qa + DRESS_K_BLOCK).min(q1);
                    let msub = m.slice(ndarray::s![l..l + b, qa..qb]);
                    let rblk = raw_flat.slice(ndarray::s![qa - raw_p0..qb - raw_p0, ..]);
                    let contrib: Array2<f64> = msub.dot(&rblk);
                    acc += &contrib;
                    qa = qb;
                }
            }
            expect
                .slice_mut(ndarray::s![l..l + b, .., ..])
                .into_shape_with_order((b, nao * nao))
                .unwrap()
                .assign(&acc);
            l = r;
        }
        expect
    }

    /// The in-place expansion against an out-of-place unpack of a copy, on
    /// every row count up to 40 and on `nao` 1 (packed = square, serial tail
    /// only), 2, 3, 7 and 24 (waves): bitwise, since both only move values.
    /// Catches: a wave whose destinations overlap an unmoved row's source (a
    /// `lo` rounded down), rows moved in ascending order, a tail row expanded
    /// from its own half-overwritten source, and a missing mirror.
    #[test]
    fn packed_rows_expand_in_place_to_the_squares_an_out_of_place_unpack_gives() {
        for nao in [1usize, 2, 3, 7, 24] {
            let (pair, sq) = (packed_len(nao), nao * nao);
            for rows in 0..=40usize {
                let packed: Vec<f64> = (0..rows * pair)
                    .map(|i| (i as f64 + 0.25) * if i % 3 == 0 { -1.0 } else { 1.0 })
                    .collect();
                let mut want = Array3::<f64>::zeros((rows, nao, nao));
                unpack_lower_triangle(&packed, nao, rows, &mut want);
                let mut buf = vec![f64::NAN; rows * sq];
                buf[..rows * pair].copy_from_slice(&packed);
                expand_packed_front_in_place(&mut buf, rows, nao);
                let want = want.as_slice().unwrap();
                let moved = (0..rows * sq)
                    .filter(|&i| buf[i].to_bits() != want[i].to_bits())
                    .count();
                assert_eq!(moved, 0, "nao {nao}, rows {rows}: {moved} elements differ");
            }
        }
    }

    /// The triangle dressing against the full-square one it replaced, on odd and
    /// even `nao` and on band sizes that leave a partial last row block, for both
    /// raw constructors the SCF uses: the tensor is EXACTLY symmetric in μν, and
    /// each element is within the summation bound of the reference. Both sum
    /// the same Q terms in the same `DRESS_K_BLOCK` blocks, each block a dot of
    /// depth ≤ `kb` and the blocks added in order, so each is within
    /// `γ_{kb+nb}·S` of the exact value (Higham §3.1, `S = Σ_Q |m_PQ||raw_Q,μν|`,
    /// `nb` blocks) and the two within `2·γ_{kb+nb}·S` of each other. Not
    /// bitwise: OpenBLAS (ndarray's `blas` feature is on workspace-wide) forms a
    /// GEMM's k-sum differently for different operand shapes, and the packed
    /// tiles are not the full rows. Catches: a missing mirror, a tile or panel
    /// of the wrong length or offset (the water cases span 2 and 4 column
    /// blocks), a dropped Q block, and an upper triangle computed separately
    /// (not mirrored).
    #[test]
    fn triangle_dressing_is_symmetric_and_within_the_bound_of_the_full_square_one() {
        let water = "3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n";
        let cases: [(&str, usize, &str); 6] = [
            (water, 1, "cc-pvdz"),
            (water, 1, "sto-3g"),
            (water, 1, "aug-cc-pvdz"),
            (water, 1, "def2-svp"),
            ("1\nO\nO 0 0 0\n", 3, "cc-pvdz"),
            ("1\nH\nH 0 0 0\n", 2, "cc-pvdz"),
        ];
        for (xyz, mult, ob) in cases {
            let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
            let obs = PreparedBasis::new(&mol, &basis::bundled(ob).unwrap()).unwrap();
            let dfbs =
                PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
            let op = Operator::coulomb();
            let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
            // A dense metric-like m with full-precision entries of both signs.
            let m = Array2::<f64>::from_shape_fn((naux, naux), |(p, q)| {
                let x = ((p * 31 + q * 17) % 101) as f64 / 101.0 - 0.5;
                if p == q {
                    1.0 + x
                } else {
                    0.03 * x / (1.0 + (p as f64 - q as f64).abs()).sqrt()
                }
            });
            let budget = usize::MAX / 4;
            for jk in [false, true] {
                let mut raw = if jk {
                    ThreeIndexSource::build_for_jk(op, &mol, &obs, &dfbs, budget, (0, naux), true)
                        .unwrap()
                } else {
                    ThreeIndexSource::build(op, &obs, &dfbs, budget).unwrap()
                };
                let expect = full_square_reference(&raw, &m);
                let dressed = ThreeIndexSource::build_dressed(&mut raw, &m, budget).unwrap();
                let Backend::InCore(ref got) = dressed.backend else {
                    panic!("expected the in-core fast path");
                };
                let raw_flat = raw.incore_flat().unwrap();
                let s_abs = m.mapv(f64::abs).dot(&raw_flat.mapv(f64::abs));
                let kb = DRESS_K_BLOCK.min(naux);
                let nb = naux.div_ceil(DRESS_K_BLOCK);
                let kk = (kb + nb) as f64 * f64::EPSILON / 2.0;
                let eps = 2.0 * kk / (1.0 - kk);
                let (mut worst, mut asym) = (0.0f64, 0usize);
                for p in 0..naux {
                    for i in 0..nao {
                        for j in 0..nao {
                            let (x, y) = (got[(p, i, j)], expect[(p, i, j)]);
                            let bound = eps * s_abs[(p, i * nao + j)] + f64::MIN_POSITIVE;
                            worst = worst.max((x - y).abs() / bound);
                            if x.to_bits() != got[(p, j, i)].to_bits() {
                                asym += 1;
                            }
                        }
                    }
                }
                assert_eq!(asym, 0, "{ob} (nao {nao}, jk {jk}): not exactly symmetric");
                assert!(
                    worst <= 1.0,
                    "{ob} (nao {nao}, naux {naux}, jk {jk}): |Δ|/bound = {worst:.3}"
                );
            }
        }
    }

    /// The dressed tensor must not depend on RAYON_NUM_THREADS.
    ///
    /// `build_dressed_band`'s parallel fast path splits the work across workers
    /// (now by packed column tiles of the compile-time `DRESS_COL_BLOCK`). An
    /// odd split of the OUTPUT aux rows changes OpenBLAS's accumulation, so
    /// deriving row boundaries from the thread count (or from the
    /// budget-derived `block_naux`) silently changes the result per machine.
    /// That regression shifted the benzene/aug-cc-pVTZ SCF energy by 2.9e-6 Ha
    /// and only appeared at RAYON=2 and 12; this test pins that it stays gone.
    #[test]
    fn dressed_tensor_bitidentical_across_thread_counts() {
        // Benzene/def2-SVP with the JK-fit aux: naux = 558, so DRESS_ROW_BLOCK
        // gives 9 blocks and each dressing GEMM is large enough that BLAS's
        // internal k-blocking genuinely differs with the operand row count.
        // SMALLER SYSTEMS DO NOT WORK: at methane/aug-cc-pVDZ the band is only
        // 147 and the rounding does not diverge, so the test passes even with
        // thread-derived boundaries (verified by mutation). If this test is ever
        // made cheaper, re-run that mutation check.
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let aux =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let naux = aux.nbasis();
        // A non-trivial, deterministic metric (symmetric, well-conditioned).
        let mut m = Array2::<f64>::zeros((naux, naux));
        for i in 0..naux {
            for j in 0..naux {
                m[(i, j)] = if i == j {
                    1.5
                } else {
                    0.01 / ((i as f64 - j as f64).abs() + 1.0)
                };
            }
        }
        let budget = usize::MAX / 4; // force the in-core fast path

        let dress_with = |threads: usize| -> Array3<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut raw = ThreeIndexSource::build(op, &obs, &aux, budget).unwrap();
                let d = ThreeIndexSource::build_dressed(&mut raw, &m, budget).unwrap();
                match d.backend {
                    Backend::InCore(arr) => arr,
                    _ => panic!("expected in-core dressed source"),
                }
            })
        };

        let a = dress_with(1);
        for threads in [2usize, 3, 5, 8] {
            let b = dress_with(threads);
            assert_eq!(a.dim(), b.dim());
            // BIT-identical, not approximately equal — that is the invariant.
            let differing = a
                .iter()
                .zip(b.iter())
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "dressed tensor differs at {differing} elements between 1 and {threads} threads"
            );
        }

        // The invariant above holds because DRESS_ROW_BLOCK is EVEN (see its
        // doc: odd row splits perturb OpenBLAS's vectorized accumulation by
        // ~7e-15). Guard the property directly — a thread-derived block count
        // would land on odd values and reintroduce the drift, and the loop above
        // cannot catch that on its own because the thread counts it happens to
        // exercise may all yield even blocks.
        assert_eq!(
            DRESS_ROW_BLOCK % 2,
            0,
            "DRESS_ROW_BLOCK must be EVEN: an odd output-row split changes \
             OpenBLAS's accumulation order and makes the dressed tensor (and the \
             SCF energy) machine-dependent"
        );
    }

    /// The spilled dressed tensor must stay within a few ulp of the in-core one,
    /// and the deviation must NOT grow as the budget shrinks.
    ///
    /// # What this covers that the sibling test does not
    ///
    /// `dressed_tensor_bitidentical_across_thread_counts` sets
    /// `budget = usize::MAX / 4` with the comment "force the in-core fast path",
    /// so the whole spill path — including the band width
    /// [`spill_block_naux_for`] derives straight from the budget — is outside
    /// its coverage.
    ///
    /// # Why the bar here is ulp-bounded and not bit-identity
    ///
    /// Bit-identity is the right bar ACROSS THREAD COUNTS (the sibling test)
    /// because the thread count must not change the arithmetic at all. It is
    /// the wrong bar across BUDGETS on this path: a spilled tensor is
    /// necessarily assembled in different-sized pieces than an in-core one, so
    /// the k-axis summation is grouped differently, and [`DRESS_K_BLOCK`]'s doc
    /// documents that k-blocking is deliberately an accuracy knob here (its
    /// measured table shows blocked summation is 1.19-3.9x MORE accurate than
    /// full-k, and moves the SCF energy ~5e-9 Ha TOWARD a Kahan reference).
    ///
    /// Measured (benzene/cc-pVDZ, cc-pVDZ-RI): the spilled tensor differs from
    /// in-core at ~4.26M of 5.46M elements, max abs 1.24e-14 against a largest
    /// element of 9.96 — **1.25e-15 relative, 5.6 ulp**. That is ordinary
    /// reassociation.
    ///
    /// # The property that actually matters, and is asserted
    ///
    /// The deviation must be BOUNDED and must not DRIFT with the budget. A
    /// budget-derived band that degraded the tensor progressively — or that
    /// tripped a genuine construction bug at some width — would show up as a
    /// growing or width-correlated error, and that is what this pins.
    ///
    /// # The mechanism, RESOLVED 2026-09-10
    ///
    /// The deviation is introduced entirely by the DRESSING, and its cause is
    /// that [`DRESS_K_BLOCK`] is defeated by the source's block boundaries.
    ///
    /// The k-axis sweep is `for (q0, q1) in q_edges { split at DRESS_K_BLOCK }`,
    /// and `q_edges` comes from `block_edges()`, which steps by
    /// `self.block_naux` — the whole band for an in-core source, but
    /// `spill_block_naux_for(budget/2, nao)` for a spilled one. The fixed
    /// 128-wide split is then CLIPPED at every block boundary, so the number of
    /// partial sums is budget-derived. Measured at benzene/cc-pVDZ (naux = 420):
    ///
    /// ```text
    ///   in-core  band = 420  ->   4 partial sums (128/128/128/36)
    ///   spilled  band =  52  ->   9 partial sums
    ///   spilled  band =  21  ->  20 partial sums
    ///   spilled  band =  10  ->  42 partial sums
    /// ```
    ///
    /// `DRESS_K_BLOCK`'s doc says it "pins the summation order"; on a spilled
    /// source it does not, because the outer edges move underneath it.
    ///
    /// The RAW (undressed) spill path is BIT-IDENTICAL to in-core at every band
    /// width — 0 of 5,458,320 elements differ, verified by
    /// `probe_raw_spilled_tensor_vs_in_core`. So there is no second spill-path
    /// difference upstream; the dressing is the whole of it.
    ///
    /// # Why this is not fixed here
    ///
    /// Making the sum budget-independent needs the k-blocks to span source
    /// blocks, i.e. buffering `DRESS_K_BLOCK` raw Q-rows before each GEMM. That
    /// buffer is `128 * nao^2 * 8` — 13 MB at benzene/cc-pVDZ, 502 MB at
    /// danuglipron/def2-SVP, 2.6 GB at def2-TZVP — held ON TOP of the spill
    /// band, on the path that exists precisely because memory is short. At the
    /// benzene/2 MB budget that buffer is 6.6x the entire budget. Trading the
    /// memory the spill path is there to save, to remove a few ulp, is the
    /// wrong trade.
    ///
    /// A partial measure (sub-blocking each source block at `DRESS_K_BLOCK`)
    /// was implemented and MEASURED INERT: whenever the spill band is narrower
    /// than 128 — which is the entire interesting regime — it splits nothing
    /// and the deviation is unchanged at 5.62 ulp. It was reverted rather than
    /// left in as a fix-shaped no-op.
    ///
    /// So the reassociation is inherent to streaming here, and the honest
    /// engineering answer is the bound this test asserts.
    ///
    /// # The SCF-level number: RESOLVED — it is benzene/PBE, not the spill
    ///
    /// Low-memory validation showed a 1.6e-5 Ha spread in the benzene/cc-pVDZ
    /// **PBE** energy across spilled budgets (identical at every in-core budget
    /// from 0.2 to 8 GiB) — ~1e9x the tensor deviation bounded here. Three
    /// explanations were proposed and tested; the first three all failed, which
    /// is worth recording so nobody re-runs them:
    ///
    /// 1. *Convergence-tolerance artifact.* REFUTED: at `energy_conv = 1e-8`
    ///    the gap is 4.5e-6 Ha and does not move between `density_conv` 1e-6
    ///    and 1e-7, while iteration counts diverge (60 in-core vs 35 spilled).
    /// 2. *A second spill difference upstream of the dressing.* REFUTED: the
    ///    RAW spilled tensor is BIT-IDENTICAL to in-core at every band width
    ///    (0 of 5,458,320 elements differ — `probe_raw_spilled_tensor_vs_in_core`).
    ///    The dressing is the whole of the tensor deviation.
    /// 3. *DIIS amplifying the ulp difference.* REFUTED: shrinking `diis_size`
    ///    8 -> 2 leaves the gap the same order (6.5e-6 -> 2.3e-6), and the
    ///    IN-CORE energy alone moves 3.2e-6 Ha across that change.
    ///
    ///    Do NOT extend that sweep to `diis_size = 1` and read it as more of
    ///    the same: it converges to -222.04 Ha, ~10 Ha from the -231.95 every
    ///    other setting reaches — a DIFFERENT electronic state. Its
    ///    in-core/spilled gap (1.4e-5 Ha) is therefore not comparable and says
    ///    nothing here. Measured, and recorded so the row is not mistaken for
    ///    supporting data.
    ///
    /// The discriminating sweep — same molecule, same basis, same spilled
    /// tensor, varying only the method:
    ///
    /// ```text
    ///   benzene/cc-pVDZ, in-core (0.2 GB) vs spilled (0.002 GB)
    ///     RHF    -230.7261263707  vs  -230.7261263690    gap 1.7e-09 Ha
    ///     BLYP   -232.1531991510  vs  -232.1531991550    gap 4.0e-09 Ha
    ///     PBE    -231.9508313583  vs  -231.9508248546    gap 6.5e-06 Ha
    /// ```
    ///
    /// **BLYP is a GGA on the same Becke-Lebedev grid and is 1600x tighter than
    /// PBE.** So this is not "DFT grid amplification" (an earlier draft of this
    /// note said that, on the RHF row alone, before the BLYP row landed — it was
    /// wrong). RHF and BLYP both show that the 5.6-ulp tensor deviation is worth
    /// ~2-4e-9 Ha, i.e. negligible, exactly as this test's bound implies.
    ///
    /// What is left is a benzene/**PBE**-specific SCF sensitivity: that
    /// particular surface is ill-conditioned enough that two trajectories from
    /// ulp-different starting tensors converge ~6e-6 Ha apart. The `diis_size`
    /// evidence corroborates it — the in-core PBE energy alone moves 3.2e-6 Ha
    /// on a pure solver-setting change, while RHF and BLYP do not.
    ///
    /// Practical reading: the spill path is sound. A method whose own SCF is
    /// well-conditioned reproduces to ~1e-9 Ha across the in-core/spilled
    /// boundary. If a specific system/functional shows more, suspect that SCF,
    /// not the tensor — and check it in-core by perturbing `diis_size` first.
    ///
    /// A spilled raw source with an output that fits in core takes the blocked
    /// in-core path (`jk_storage = "disk"` reaches it). It forms the fast path's
    /// GEMMs, so it must agree with it exactly.
    #[test]
    fn blocked_in_core_dressing_agrees_with_the_fast_path() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let (naux, nao) = (aux.nbasis(), obs.nbasis());
        let budget = 8 * naux * nao * nao * 8;
        let m = Array2::<f64>::from_shape_fn((naux, naux), |(i, j)| {
            if i == j {
                1.5
            } else {
                0.01 / ((i as f64 - j as f64).abs() + 1.0)
            }
        });
        let read = |s: &mut ThreeIndexSource| {
            let mut out = Array3::<f64>::zeros((naux, nao, nao));
            s.for_each_block(|blk| {
                let b = blk.data.shape()[0];
                out.slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                    .assign(&blk.data);
                Ok(())
            })
            .unwrap();
            out
        };
        let mut raw_mem = ThreeIndexSource::build(op, &obs, &aux, budget).unwrap();
        assert!(raw_mem.is_incore());
        let mut fast = ThreeIndexSource::build_dressed(&mut raw_mem, &m, budget).unwrap();
        let tier = jk_storage::Tier::Spill;
        let spill_budget = 20 * nao * nao * 8 * 2;
        let mut raw_disk =
            ThreeIndexSource::build_band_tier(op, &obs, &aux, spill_budget, (0, naux), None, tier)
                .unwrap();
        assert!(raw_disk.is_spilled_for_test());
        let mut blocked = ThreeIndexSource::build_dressed(&mut raw_disk, &m, budget).unwrap();
        assert!(blocked.is_incore(), "the output must fit in core");
        let (a, b) = (read(&mut fast), read(&mut blocked));
        let big = a.iter().fold(0.0f64, |x, y| x.max(y.abs()));
        let worst = a
            .iter()
            .zip(&b)
            .fold(0.0f64, |x, (p, q)| x.max((p - q).abs()));
        assert!(big > 1.0, "the dressed tensor must not be ~zero");
        assert_eq!(
            worst, 0.0,
            "the blocked route must match the fast path exactly"
        );
    }

    #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
    #[test]
    fn spilled_dressed_tensor_stays_within_a_few_ulp_of_in_core() {
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let naux = aux.nbasis();
        let nao = obs.nbasis();
        let mut m = Array2::<f64>::zeros((naux, naux));
        for i in 0..naux {
            for j in 0..naux {
                m[(i, j)] = if i == j {
                    1.5
                } else {
                    0.01 / ((i as f64 - j as f64).abs() + 1.0)
                };
            }
        }

        let dress_at = |budget: usize| -> (Array3<f64>, bool) {
            let mut raw = ThreeIndexSource::build(op, &obs, &aux, budget).unwrap();
            let mut d = ThreeIndexSource::build_dressed(&mut raw, &m, budget).unwrap();
            let spilled = matches!(d.backend, Backend::DiskSpill { .. });
            let mut out = Array3::<f64>::zeros((naux, nao, nao));
            d.for_each_block(&mut |blk: AuxBlock| {
                let n = blk.data.shape()[0];
                out.slice_mut(ndarray::s![blk.p0..blk.p0 + n, .., ..])
                    .assign(&blk.data);
                Ok(())
            })
            .unwrap();
            (out, spilled)
        };

        let row_bytes = nao * nao * 8;
        let (reference, ref_spilled) = dress_at(usize::MAX / 4);
        assert!(!ref_spilled, "the reference must be the in-core backend");
        let max_elem = reference.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        assert!(
            max_elem > 1.0,
            "sanity: the dressed tensor should not be ~zero"
        );

        // 64 ulp of the largest element: an order of magnitude above the 5.6 ulp
        // measured, so ordinary BLAS variation across machines passes, while a
        // real construction defect (which shows up at 1e-3 relative or worse,
        // not 1e-14) fails loudly.
        let tol = 64.0 * f64::EPSILON * max_elem;

        let mut seen: Vec<(usize, f64)> = Vec::new();
        for band in [10usize, 11, 12, 20, 21, 51, 52] {
            let budget = (band * row_bytes + row_bytes / 2) * 2;
            let (got, spilled) = dress_at(budget);
            if !spilled {
                continue;
            }
            let max_abs = reference
                .iter()
                .zip(got.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            let differing = reference
                .iter()
                .zip(got.iter())
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            eprintln!(
                "DRESSED band={band} differing={differing}/{} max_abs={max_abs:.3e} ({:.2} ulp)",
                reference.len(),
                if max_elem > 0.0 {
                    max_abs / (f64::EPSILON * max_elem)
                } else {
                    0.0
                },
            );
            assert!(
                max_abs <= tol,
                "spilled dressed tensor (band={band}) deviates {max_abs:.3e} from in-core \
                 ({:.1} ulp of the largest element {max_elem:.3e}), above the {:.1}-ulp bar. \
                 A few ulp is expected reassociation; this much is a construction defect.",
                max_abs / (f64::EPSILON * max_elem),
                tol / (f64::EPSILON * max_elem)
            );
            seen.push((band, max_abs));
        }

        // Reachability: if nothing spilled, this asserted nothing.
        assert!(
            seen.len() >= 3,
            "only {} budgets forced a spill, too few to see a trend — re-derive them from \
             spill_block_naux_for",
            seen.len()
        );

        // The deviation must not DRIFT with the band width. A narrower band means
        // more partial sums, so a progressive degradation would show as a
        // monotone rise; a construction bug keyed to some width would show as an
        // outlier. Require the spread across widths to stay inside the same bar.
        let worst = seen.iter().map(|&(_, e)| e).fold(0.0f64, f64::max);
        let best = seen.iter().map(|&(_, e)| e).fold(f64::INFINITY, f64::min);
        assert!(
            worst <= tol,
            "worst spilled deviation {worst:.3e} exceeds the {tol:.3e} bar: {seen:?}"
        );
        assert!(
            worst / best.max(f64::MIN_POSITIVE) < 1e3,
            "the deviation varies by {:.1e}x across band widths ({seen:?}), which suggests a \
             width-dependent construction error rather than uniform reassociation",
            worst / best.max(f64::MIN_POSITIVE)
        );
    }

    /// DIAGNOSTIC: is the RAW (undressed) spilled tensor bit-identical to in-core?
    ///
    /// Discriminates H2 for the unresolved spill/SCF question recorded on
    /// `spilled_dressed_tensor_stays_within_a_few_ulp_of_in_core`: if the RAW
    /// spill path already differs, the 5.6-ulp dressed deviation is downstream
    /// of a more basic difference and the search moves there. If the raw path
    /// is bit-identical, the deviation is introduced by the DRESSING, which is
    /// where the k-blocking lives.
    #[test]
    #[ignore = "diagnostic: prints, no assertions; run with --ignored --nocapture"]
    fn probe_raw_spilled_tensor_vs_in_core() {
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let naux = aux.nbasis();
        let nao = obs.nbasis();

        let raw_at = |budget: usize| -> (Array3<f64>, bool) {
            let mut r = ThreeIndexSource::build(op, &obs, &aux, budget).unwrap();
            let spilled = matches!(r.backend, Backend::DiskSpill { .. });
            let mut out = Array3::<f64>::zeros((naux, nao, nao));
            r.for_each_block(&mut |blk: AuxBlock| {
                let n = blk.data.shape()[0];
                out.slice_mut(ndarray::s![blk.p0..blk.p0 + n, .., ..])
                    .assign(&blk.data);
                Ok(())
            })
            .unwrap();
            (out, spilled)
        };

        let row_bytes = nao * nao * 8;
        let (reference, ref_spilled) = raw_at(usize::MAX / 4);
        assert!(!ref_spilled, "reference must be in-core");
        let max_elem = reference.iter().fold(0.0f64, |a, &x| a.max(x.abs()));

        for band in [10usize, 21, 52] {
            let budget = (band * row_bytes + row_bytes / 2) * 2;
            let (got, spilled) = raw_at(budget);
            let differing = reference
                .iter()
                .zip(got.iter())
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            let max_abs = reference
                .iter()
                .zip(got.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            eprintln!(
                "RAW band={band} spilled={spilled} differing={differing}/{} max_abs={max_abs:.3e} \
                 ({:.2} ulp of max|elem|={max_elem:.3e})",
                reference.len(),
                if max_elem > 0.0 {
                    max_abs / (f64::EPSILON * max_elem)
                } else {
                    0.0
                },
            );
        }
    }

    /// Defect A, the accounting half: the in-core dressing gate must refuse a
    /// band that does not fit AND name the term in the breakdown.
    ///
    /// A gate comparing only `band·nao²·8` against the budget cannot
    /// fail here for the right reason. Both directions are
    /// checked: a budget that genuinely cannot hold the band is refused, and an
    /// ample budget still runs (an over-estimating guard that refuses a job
    /// which would have fit is as much a defect as an under-estimate).
    #[test]
    fn a_band_the_fast_path_plan_refuses_spills_and_ample_budget_stays_in_core() {
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let naux = dfbs.nbasis();
        let nao = obs.nbasis();
        let mut m = Array2::<f64>::zeros((naux, naux));
        for p in 0..naux {
            m[(p, p)] = 1.0;
        }

        // AMPLE: the band plus every worker's contrib comfortably fits.
        let ample = usize::MAX / 4;
        let mut raw = ThreeIndexSource::build(op, &obs, &dfbs, ample).unwrap();
        assert!(
            ThreeIndexSource::build_dressed(&mut raw, &m, ample).is_ok(),
            "an ample budget must still run — over-counting refuses jobs that fit"
        );

        // TIGHT-BUT-FAST-PATH: a budget that admits the band itself (so the
        // in-core fast path is entered) but cannot also hold the per-worker
        // GEMM scratch that gate ignores entirely.
        let band_bytes = naux * nao * nao * 8;
        let mut raw2 = ThreeIndexSource::build(op, &obs, &dfbs, ample).unwrap();
        let dressed = ThreeIndexSource::build_dressed(&mut raw2, &m, band_bytes)
            .expect("a band the fast path cannot hold spills instead of refusing");
        assert!(dressed.is_spilled_for_test(), "must have spilled");
    }

    /// The read-back width at the measured C48/6-31G 6 GiB shape: what K holds must
    /// fit, J's stream must fit on its own turn, and the width must not read the
    /// thread count.
    #[test]
    fn read_width_fits_the_budget_and_ignores_threads() {
        let (nao, naux) = (628usize, 5370usize);
        let budget = 6_442_450_944usize;
        let pair = packed_len(nao);
        let df_j = 3 * ((PACKED_STREAM_BLOCK_CAP_BYTES / (pair * 8)) / 6 * 6) * pair * 8;
        let rows = spilled_read_rows(budget, 0, (naux, nao), naux);
        let held = rows * (nao * nao + pair) * 8 + k_phase_fixed_bytes(budget, naux, nao);
        assert!(held <= budget, "read-back holds {held} of {budget}");
        assert!(
            (budget - held) < 2 * df_chunk_width(nao) * (nao * nao + pair) * 8,
            "the width must be as wide as fits, or it is not what makes this pass"
        );
        assert_eq!(
            rows % (2 * df_chunk_width(nao)),
            0,
            "chunks must fall as in core"
        );
        assert!(
            spilled_read_rows(budget, budget / 2, (naux, nao), naux) < rows,
            "resident raw must narrow the block"
        );
        let report = spilled_dressing_report(
            budget,
            (0, 3 * DRESS_K_BLOCK * pair * 8, naux * naux * 16),
            (64, rows, df_j),
            (naux, nao),
        );
        assert!(report.is_none(), "{report:?}");

        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let w = pool.install(|| spilled_read_rows(budget, 0, (naux, nao), naux));
            assert_eq!(w, rows, "width moved at {threads} threads");
        }
    }

    /// The warning must name what a pass really costs, and stay quiet when a pass
    /// only reads memory.
    #[test]
    fn dress_pass_cost_names_the_real_cost_by_backend() {
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let (naux, nao) = (aux.nbasis(), obs.nbasis());
        let row = nao * nao * 8;
        let build = |tier| {
            ThreeIndexSource::build_band_tier(op, &obs, &aux, row * 40, (0, naux), None, tier)
                .unwrap()
        };
        use jk_storage::Tier;
        assert!(dress_pass_cost(&build(Tier::Spill), 9)
            .unwrap()
            .contains("IO"));
        assert!(dress_pass_cost(&build(Tier::InCore), 9).is_none());
        assert!(dress_pass_cost(&build(Tier::InCorePacked), 9).is_none());
    }

    /// A shape that cannot fit, even at the floors, must say so.
    #[test]
    fn a_budget_below_the_floor_is_reported_in_both_phases() {
        let (nao, naux) = (628usize, 5370usize);
        let row = nao * nao * 8;
        let budget = row; // one row of the tensor
        let rows = spilled_read_rows(budget, 0, (naux, nao), naux);
        assert_eq!(rows, 2 * df_chunk_width(nao), "the floor is what is left");
        let report = spilled_dressing_report(budget, (0, 0, 0), (64, rows, 0), (naux, nao))
            .expect("must be reported");
        assert!(report.contains("DF dressing (spilled)"), "{report}");
        assert!(report.contains("read-back"), "{report}");
    }

    /// InCore raw held beside a spilled dressed tensor is a real overshoot and
    /// must be counted, as must the metric.
    #[test]
    fn the_report_counts_resident_raw_and_the_metric() {
        let (nao, naux) = (100usize, 200usize);
        let row = nao * nao * 8;
        let budget = 4000 * row;
        let fits = spilled_dressing_report(budget, (0, 0, 0), (64, 10, 0), (naux, nao));
        assert!(fits.is_none(), "{fits:?}");
        let raw = spilled_dressing_report(budget, (budget + 8, 0, 0), (64, 10, 0), (naux, nao));
        let raw = raw.expect("resident raw must be reported");
        assert!(raw.contains("DF dressing (spilled)"), "{raw}");
        assert!(raw.contains("DF-K read-back"), "{raw}");
        assert!(raw.contains("DF-J stream"), "{raw}");
        let metric = spilled_dressing_report(budget, (0, 0, budget), (64, 10, 0), (naux, nao));
        assert!(metric.is_some_and(|r| r.contains("dressing metric")));
    }

    // ------------------------------------------------------------------
    // Disk-spill preflight anchors.
    //
    // What these pin: `build_band` must not choose in-core vs spill with a
    // bare `if needed <= budget_bytes`, with NO disk-space check and NO warning.
    // A C48/def2-TZVP job writes ~185 GB and a C32/def2-QZVP job ~415 GB into
    // `std::env::temp_dir()`; without a free-space check the run
    // fills the partition instead of refusing. `cosx_k::check_budget` refuses
    // with a diagnosis in the same situation.
    // ------------------------------------------------------------------

    /// (a) REFUSAL FIRES. The spill preflight must return a typed error naming
    /// the tensor size, the free space AND the path when the write cannot fit.
    ///
    /// Free space is INJECTED (the `free` argument), never produced by actually
    /// filling a disk: the check is a pure function of (needed, free, dir) so it
    /// can be exercised deterministically. `check_spill_disk` is the seam the
    /// live path calls with a real `statvfs` result.
    ///
    /// MUTATION: delete the `needed + SPILL_HEADROOM_BYTES > free` branch from
    /// `check_spill_disk` and this goes RED (`expect_err` panics).
    #[test]
    fn spill_refused_when_free_space_cannot_hold_the_tensor() {
        let dir = std::path::Path::new("/tmp/ferric-spill-anchor");
        // 100 GB wanted, 1 GB free.
        let needed = 100_000_000_000u64;
        let free = 1_000_000_000u64;
        let err = check_spill_disk(needed, free, dir)
            .expect_err("a 100 GB spill into 1 GB of free space must be refused");
        let msg = err.to_string();
        // The three facts a user needs without reading source.
        assert!(
            msg.contains("100.00 GB"),
            "must name the tensor size: {msg}"
        );
        assert!(msg.contains("1.00 GB"), "must name the free space: {msg}");
        assert!(
            msg.contains("/tmp/ferric-spill-anchor"),
            "must name the spill directory: {msg}"
        );
        // The actionable remedies.
        assert!(
            msg.contains("budget_gb"),
            "must name the budget knob: {msg}"
        );
        assert!(
            msg.contains("FERRIC_SCRATCH_DIR"),
            "must name the spill-dir override: {msg}"
        );
    }

    /// The refusal names `df_k_aux = ""` with the band's size only for the
    /// RI-K dressed spill; a raw spill (RI-J, a post-SCF B tensor) has no
    /// RI-K to drop.
    #[test]
    fn spill_refusal_names_exact_k_only_for_the_ri_k_band() {
        let dir = std::path::Path::new("/tmp");
        let refuse = |kind| {
            check_spill_disk_for(100_000_000_000, 1_000_000_000, dir, kind)
                .expect_err("100 GB into 1 GB free must be refused")
                .to_string()
        };
        assert_no_exact_k_remedy(&refuse(SpillKind::Raw));
        let rik = refuse(SpillKind::RiKDressed);
        assert_names_exact_k_remedy(&rik, "100.00 GB");
        // Range-separated functionals: the short-range band is the lever.
        assert!(rik.contains("rsh_sr_exchange = \"link\""), "{rik}");
        // jk_storage = "direct" recomputes the raw tensor only; the RI-K band
        // spills regardless, so its refusal must not offer it.
        assert!(refuse(SpillKind::Raw).contains("jk_storage = \"direct\""));
        let rik = refuse(SpillKind::RiKDressed);
        assert!(
            !rik.contains("jk_storage"),
            "RI-K refusal offered jk_storage: {rik}"
        );
    }

    /// A raw spill must not offer `df_k_aux = ""`: the tensor may be RI-J's
    /// or an RI-MP2/RPA/GW B tensor on an exact-SCF reference, where no RI-K
    /// exists and the size would be the wrong tensor's.
    ///
    /// MUTATION: make `check_spill_disk_for` append the remedy for
    /// `SpillKind::Raw` too (the pre-fix unconditional remedy) and
    /// `spill_refusal_names_exact_k_only_for_the_ri_k_band` goes RED.
    fn assert_no_exact_k_remedy(msg: &str) {
        assert!(
            !msg.contains("df_k_aux"),
            "raw spill named the RI-K remedy: {msg}"
        );
        assert!(!msg.contains("RI-K"), "raw spill named RI-K: {msg}");
    }

    /// Both spill messages name `df_k_aux = ""` (exact K) as the memory
    /// remedy for a density-fitted hybrid, with the RI-K tensor size it saves,
    /// and say `k_builder` does nothing while RI-K is active: the knob a
    /// reader reaches for first and the one that is inert here.
    ///
    /// MUTATION: drop `exact_k_remedy` from either message and this goes RED.
    fn assert_names_exact_k_remedy(msg: &str, size: &str) {
        assert!(msg.contains("df_k_aux = \"\""), "must name exact K: {msg}");
        assert!(
            msg.contains(&format!("RI-K's tensor (the {size} being spilled")),
            "must name the RI-K tensor size it saves: {msg}"
        );
        assert!(
            msg.contains("k_builder has no effect while RI-K is active"),
            "must not point at k_builder as a lever: {msg}"
        );
    }

    /// (a′) The refusal must NOT fire when the write genuinely fits — an
    /// over-refusing guard rejects jobs that would have run, which is as much a
    /// defect as no guard at all (cf.
    /// `dressed_over_budget_is_refused_and_named_ample_budget_still_runs`).
    #[test]
    fn spill_allowed_when_free_space_is_ample() {
        let dir = std::path::Path::new("/tmp");
        assert!(
            check_spill_disk(1_000_000_000, 500_000_000_000, dir).is_ok(),
            "1 GB into 500 GB free must be allowed"
        );
    }

    /// (4) THE HEADROOM MARGIN. A write that fits arithmetically but would leave
    /// the partition essentially full must still be refused.
    ///
    /// MUTATION: set `SPILL_HEADROOM_BYTES` to 0 and `SPILL_HEADROOM_FRACTION`
    /// to 0.0 and this goes RED — `needed == free` then passes.
    #[test]
    fn spill_refused_when_it_would_leave_no_headroom() {
        let dir = std::path::Path::new("/tmp");
        // Exactly fills the partition: arithmetically OK, operationally fatal.
        assert!(
            check_spill_disk(100_000_000_000, 100_000_000_000, dir).is_err(),
            "a write that consumes 100% of free space must be refused"
        );
        // Just inside the absolute floor (2 GB) — still refused.
        assert!(
            check_spill_disk(99_000_000_000, 100_000_000_000, dir).is_err(),
            "leaving 1 GB free is below the absolute headroom floor"
        );
        // The percentage arm bites on a large partition where 2 GB would not:
        // 10 TB free, want 9.95 TB → leaves 50 GB, which is under 2% of free.
        assert!(
            check_spill_disk(9_950_000_000_000, 10_000_000_000_000, dir).is_err(),
            "leaving <2% of a large partition must be refused"
        );
        // And the same partition with a comfortable remainder is fine.
        assert!(
            check_spill_disk(5_000_000_000_000, 10_000_000_000_000, dir).is_ok(),
            "leaving 50% of the partition must be allowed"
        );
    }

    /// (d) THE WARNING FIRES ONCE, NOT PER BLOCK.
    ///
    /// Entering the spill path is a performance cliff (`DfK::build` re-reads the
    /// whole tensor every SCF iteration), so it must be announced — but the spill
    /// loop runs once per aux BLOCK, and a per-block warning would emit thousands
    /// of lines. `spill_warning_text` is pure (returns the line) and
    /// `SPILL_WARNED` is the once-latch; this asserts the latch admits exactly
    /// one caller and that the line names the re-read cost.
    ///
    /// MUTATION: remove the latch `swap` guard from `warn_spill_once_with` (or
    /// make it always return true) and this goes RED.
    #[test]
    fn spill_warning_is_emitted_once_and_names_the_per_iteration_reread() {
        let dir = std::path::Path::new("/tmp/ferric-spill-anchor");
        let text = spill_warning_text(55_000_000_000, dir, SpillKind::RiKDressed);
        assert!(
            text.starts_with("[ferric] warning:"),
            "must match ferric's warning convention: {text}"
        );
        assert!(
            text.contains("55.00 GB"),
            "must name the tensor size: {text}"
        );
        assert!(
            text.contains("/tmp/ferric-spill-anchor"),
            "must name the spill dir: {text}"
        );
        assert!(
            text.contains("every SCF iteration"),
            "the point of the warning is the per-iteration re-read cost: {text}"
        );
        assert_no_exact_k_remedy(&text);
        // A raw tensor may be a post-SCF B tensor, which DfK::build never reads.
        let raw = spill_warning_text(55_000_000_000, dir, SpillKind::Raw);
        assert!(
            !raw.contains("DfK::build") && raw.contains("min per pass"),
            "raw spill text must not claim the DF-K per-iteration re-read: {raw}"
        );

        // The once-latch: a fresh latch admits exactly one caller.
        let latch = std::sync::atomic::AtomicBool::new(false);
        let fired: usize = (0..1000)
            .filter(|_| !latch.swap(true, std::sync::atomic::Ordering::Relaxed))
            .count();
        assert_eq!(fired, 1, "the spill warning must fire once, not per block");
        // That the LIVE latch is actually consulted is a separate, behavioural
        // claim — see `spill_warning_latch_is_consulted`.
    }

    /// (d′) BEHAVIOURAL: the live `warn_spill_once_for` must consult the latch. Runs
    /// the real function twice against a locally-reset latch and asserts the
    /// second call reports "already warned".
    ///
    /// MUTATION: make `warn_spill_once_with` unconditional and this goes RED.
    #[test]
    fn spill_warning_latch_is_consulted() {
        let _g = SPILL_LATCH_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        SPILL_WARNED.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(
            warn_spill_once_for(1_000, std::path::Path::new("/tmp"), SpillKind::Raw),
            "first call must warn"
        );
        assert!(
            !warn_spill_once_for(1_000, std::path::Path::new("/tmp"), SpillKind::Raw),
            "second call must be suppressed by the once-latch"
        );
        SPILL_WARNED.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// Serializes the tests that reset or set the process-wide spill latches.
    static SPILL_LATCH_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A raw spill that warned first must not swallow the RI-K warning, the
    /// only one naming the exact-K remedy: it has its own latch.
    ///
    /// The latches are test-local, so a concurrent spill in another test
    /// cannot set them between the asserts.
    ///
    /// Mutation: route `SpillKind::RiKDressed` through the raw latch and the
    /// first assert fails.
    #[test]
    fn ri_k_spill_warning_has_its_own_latch() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = std::path::Path::new("/tmp");
        let raw = AtomicBool::new(true);
        let ri_k = AtomicBool::new(false);
        assert!(warn_spill_once_with(
            1_000,
            dir,
            SpillKind::RiKDressed,
            &raw,
            &ri_k
        ));
        assert!(!warn_spill_once_with(
            1_000,
            dir,
            SpillKind::RiKDressed,
            &raw,
            &ri_k
        ));
        assert!(!warn_spill_once_with(
            1_000,
            dir,
            SpillKind::Raw,
            &raw,
            &ri_k
        ));
        assert!(raw.load(Ordering::Relaxed) && ri_k.load(Ordering::Relaxed));
    }

    /// (b) IN-CORE IS UNTOUCHED. When the tensor fits the budget the new code
    /// must not run, warn, or perturb a single bit.
    ///
    /// The bit-identity half is already carried by
    /// `in_core_block_equals_dense_eri3`; what this adds is that the in-core
    /// decision NEVER consults the disk. A stat call on the in-core path would be
    /// a behaviour change (and would make an unwritable TMPDIR fail an in-core
    /// job), so the guard is asserted to live strictly inside the spill branch:
    /// the source builds fine with TMPDIR pointed at a nonexistent path.
    #[test]
    fn in_core_path_never_touches_the_spill_directory() {
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();

        // In-core (huge budget): must succeed and be bit-identical to dense.
        let mut src = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        assert!(src.is_incore(), "usize::MAX budget must stay in core");
        let mut reassembled = ndarray::Array3::<f64>::zeros(dense.dim());
        src.for_each_block(|blk| {
            reassembled
                .slice_mut(ndarray::s![blk.p0..blk.p0 + blk.data.shape()[0], .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();
        let n_diff = reassembled
            .iter()
            .zip(dense.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            n_diff, 0,
            "the disk guard must not perturb the in-core tensor"
        );
    }

    /// (c) SPILL STILL WORKS WHEN IT LEGITIMATELY FITS.
    ///
    /// A tiny budget forces the spill path on a tensor of a few MB; the real
    /// `/tmp` has room, so the preflight must pass and the streamed tensor must
    /// still equal the dense build bit-for-bit. (This duplicates
    /// `spill_blocks_equal_dense_eri3`'s content check on purpose: that test is
    /// the pre-existing green one this change must not break, and this one
    /// states the intent — "the guard admits a legitimate small spill" —
    /// explicitly.)
    #[test]
    fn small_legitimate_spill_passes_the_disk_guard() {
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let (naux, nao, _) = dense.dim();
        let tiny = nao * nao * 8 * 3;
        let mut src = ThreeIndexSource::build(op, &obs, &dfbs, tiny)
            .expect("a few-MB spill must pass the disk preflight on a normal /tmp");
        assert!(!src.is_incore(), "tiny budget must have spilled");
        let mut reassembled = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        src.for_each_block(|blk| {
            let b = blk.data.shape()[0];
            reassembled
                .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();
        let n_diff = reassembled
            .iter()
            .zip(dense.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(n_diff, 0, "a legitimate spill must still be bit-exact");
    }

    /// The free-space probe must return a plausible answer for a real directory
    /// and `None` (never a panic, never a bogus 0 that would refuse every spill)
    /// for a path that does not exist.
    #[test]
    fn free_space_probe_reports_real_paths_and_declines_missing_ones() {
        let tmp = std::env::temp_dir();
        let free = scratch::free_bytes(&tmp).expect("the temp dir must report free space");
        assert!(free > 0, "{} reported 0 bytes free", tmp.display());
        assert_eq!(
            scratch::free_bytes(std::path::Path::new("/nonexistent-ferric-anchor-path")),
            None,
            "a missing path must decline (None), not fabricate a free-space figure"
        );
    }

    #[test]
    fn block_naux_respects_budget() {
        // nao=10 → one aux row is 10*10*8 = 800 bytes.
        // budget 4000 bytes → block_naux = 4000/800 = 5.
        assert_eq!(block_naux_for(4000, 10), 5);
        // budget smaller than one row → at least 1.
        assert_eq!(block_naux_for(500, 10), 1);
    }

    #[test]
    fn spill_block_sizing_counts_both_live_blocks() {
        // Double-buffered spill holds two blocks at once (one computing, one
        // writing): the pair must fit the budget. nao=10 → row = 800 bytes.
        // budget 4000 → 2 × (2 rows × 800) = 3200 ≤ 4000. block_naux_for
        // would have said 5 rows (4000 bytes), whose pair would bust the budget.
        assert_eq!(spill_block_naux_for(4000, 10), 2);
        // Degenerate floor: even a budget below one row yields 1 (a single aux
        // row must always be representable) — pre-existing behavior.
        assert_eq!(spill_block_naux_for(500, 10), 1);
    }

    /// A spill or recompute source whose budget allows one aux row per block
    /// says so; one that allows more does not change the width.
    #[test]
    fn a_spill_block_collapsed_to_one_row_is_reported() {
        assert_eq!(running_spill_block_naux(4000, 10, 50), 2);
        assert_eq!(running_spill_block_naux(500, 10, 50), 1);
        assert!(ferric_core::memory::width_collapse_was_reported(
            "DF 3-index spill/recompute block"
        ));
    }

    #[test]
    fn spill_single_row_blocks_equal_dense_eri3() {
        // Degenerate pipeline: budget below one aux row forces block_naux = 1,
        // maximizing producer/consumer handoffs (one rendezvous per aux row).
        // Content must still be bit-identical to the dense build.
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let (naux, nao, _) = dense.dim();
        let mut src = ThreeIndexSource::build(op, &obs, &dfbs, 1).unwrap();
        assert_eq!(
            src.n_blocks(),
            naux,
            "budget=1 byte should force 1-row blocks"
        );
        let mut reassembled = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        src.for_each_block(|blk| {
            let b = blk.data.shape()[0];
            reassembled
                .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();
        let n_diff = reassembled
            .iter()
            .zip(dense.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            n_diff, 0,
            "1-row spill blocks differ bitwise from dense eri3"
        );
    }

    #[test]
    fn spill_blocks_equal_dense_eri3() {
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let (naux, nao, _) = dense.dim();
        // Tiny budget → force spill into several blocks.
        let tiny = nao * nao * 8 * 3; // ~3 aux rows per block
        let mut src = ThreeIndexSource::build(op, &obs, &dfbs, tiny).unwrap();
        assert!(
            src.n_blocks() > 1,
            "expected spill into >1 block, got {}",
            src.n_blocks()
        );
        let mut reassembled = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        src.for_each_block(|blk| {
            let b = blk.data.shape()[0];
            reassembled
                .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();
        let maxdiff = (&reassembled - &dense)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            maxdiff == 0.0,
            "spill blocks != dense eri3, maxdiff={maxdiff}"
        );
    }

    /// A molecule large enough that the packed in-core tier is admissible: the
    /// packed tensor plus 64 unpacked rows of scratch must fit below the
    /// unpacked tensor (propane / def2-SVP: nao 82, 3.4 MB of scratch against a
    /// 19 MB packed and 38 MB unpacked tensor).
    fn packed_eligible_molecule() -> Molecule {
        Molecule::load_xyz("../../testdata/molecules/alkane_3.xyz").unwrap()
    }

    #[test]
    fn packed_in_core_tier_is_chosen_by_packed_size_and_equals_dense_eri3() {
        let mol = packed_eligible_molecule();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let (naux, nao, _) = dense.dim();
        let unpacked = naux * nao * nao * 8;
        let packed = naux * packed_len(nao) * 8;
        assert!(packed < unpacked);
        // Between the packed footprint (plus a scratch row) and the unpacked one.
        let budget = (packed + unpacked) / 2;
        let mut src = ThreeIndexSource::build(op, &obs, &dfbs, budget).unwrap();
        assert!(src.is_packed_incore_for_test(), "must pick the packed tier");
        assert!(!src.is_incore() && !src.is_spilled_for_test());
        let pk = src.packed_flat().unwrap().to_owned();
        assert_eq!(pk.dim(), (naux, packed_len(nao)));
        let mut reassembled = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        src.for_each_block(|blk| {
            let b = blk.data.shape()[0];
            reassembled
                .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();
        assert!(
            reassembled == dense,
            "unpacked packed-tier blocks != dense eri3"
        );
        // The unpacked tier packed in place is the packed tier.
        let held = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        assert!(held.is_incore());
        let held = held.into_packed(usize::MAX).unwrap();
        assert!(held.is_packed_incore_for_test());
        assert_eq!(held.resident_f64_bytes(), Some(packed));
        assert!(held.packed_flat().unwrap() == pk, "packed in place");
        // Just under the packed footprint (+ scratch row) it must spill.
        let src = ThreeIndexSource::build(op, &obs, &dfbs, packed).unwrap();
        assert!(src.is_spilled_for_test());
    }

    #[test]
    fn packed_streaming_agrees_across_backends_and_read_modes() {
        let mol = packed_eligible_molecule();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let (naux, nao, _) = dense.dim();
        let pair = packed_len(nao);
        let mut want = vec![0.0; naux * pair];
        pack_lower_triangle(&dense.view(), nao, &mut want);

        let collect = |src: &mut ThreeIndexSource, align: usize| -> Vec<f64> {
            let mut got = vec![f64::NAN; naux * pair];
            src.for_each_packed_block(align, |blk| {
                let b = blk.data.nrows();
                assert!(
                    b % align == 0 || blk.p0 + b == naux,
                    "block rows break alignment"
                );
                let dst = &mut got[blk.p0 * pair..(blk.p0 + b) * pair];
                dst.copy_from_slice(blk.data.as_slice().unwrap());
                Ok(())
            })
            .unwrap();
            got
        };
        let tiny = nao * nao * 8 * 7;
        let mut spilled = ThreeIndexSource::build(op, &obs, &dfbs, tiny).unwrap();
        assert!(spilled.is_spilled_for_test());
        assert!(
            collect(&mut spilled, 5) == want,
            "direct/default spill stream != packed dense"
        );

        // The same blocks through the store's positional reads (direct IO when
        // the spill directory allows it; the store's own tests cover both legs).
        if let Backend::DiskSpill { file, .. } = &spilled.backend {
            for (l0, b) in [(0, 5), (5, 17), (naux - 3, 3)] {
                let r = file.read_block(l0, b).unwrap();
                assert!(r.rows() == &want[l0 * pair..(l0 + b) * pair]);
                let mut out = vec![0.0; b * pair];
                file.read_rows(l0, &mut out).unwrap();
                assert!(out[..] == want[l0 * pair..(l0 + b) * pair]);
            }
        } else {
            unreachable!();
        }

        let mut recomputed = ThreeIndexSource::build_recomputing(
            op,
            std::sync::Arc::new(
                PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap(),
            ),
            std::sync::Arc::new(
                PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap(),
            ),
            tiny,
        )
        .unwrap();
        assert!(recomputed.is_recompute_for_test());
        assert!(
            collect(&mut recomputed, 5) == want,
            "recompute stream != packed dense"
        );

        let unpacked = naux * nao * nao * 8;
        let packed = naux * pair * 8;
        let mut inc = ThreeIndexSource::build(op, &obs, &dfbs, (unpacked + packed) / 2).unwrap();
        assert!(
            collect(&mut inc, 5) == want,
            "packed in-core stream != packed dense"
        );
        let mut full = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        assert!(!full.supports_packed_stream());
        assert!(full.for_each_packed_block(5, |_| Ok(())).is_err());
    }

    // The read-ahead pipeline's ordering and error paths are tested where it
    // lives, in `ferric_tensors::store::slab_file`.

    #[test]
    fn a_truncated_spill_file_is_an_error_not_a_short_contraction() {
        let mol = packed_eligible_molecule();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let nao = obs.nbasis();
        let mut src =
            ThreeIndexSource::build(Operator::coulomb(), &obs, &dfbs, nao * nao * 8 * 6).unwrap();
        assert!(src.is_spilled_for_test());
        if let Backend::DiskSpill { file, .. } = &src.backend {
            let len = file.file().metadata().unwrap().len();
            file.file().set_len(len / 2).unwrap();
        }
        let err = src
            .for_each_packed_block(4, |_| Ok(()))
            .expect_err("a truncated spill must fail loudly");
        assert!(err.to_string().contains("scratch read"), "{err}");
    }

    #[test]
    fn bands_reassemble_to_full_raw_tensor() {
        // The MPI aux-band striping invariant: building disjoint bands
        // [0,k), [k,naux) and concatenating them (each block reports its GLOBAL
        // p0) must reproduce the full dense (P|μν) tensor bit-for-bit. This is
        // what makes summing per-rank partials equal the serial result.
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let (naux, nao, _) = dense.dim();
        let k = naux / 2;

        let mut reassembled = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        for &(p0, p1) in &[(0usize, k), (k, naux)] {
            let mut src =
                ThreeIndexSource::build_band(op, &obs, &dfbs, usize::MAX, p0, p1).unwrap();
            assert_eq!(src.band(), (p0, p1));
            assert_eq!(src.band_naux(), p1 - p0);
            // naux stays GLOBAL even for a band.
            assert_eq!(src.naux(), naux);
            src.for_each_block(|blk| {
                let b = blk.data.shape()[0];
                // blk.p0 is the GLOBAL aux index.
                assert!(blk.p0 >= p0 && blk.p0 + b <= p1);
                reassembled
                    .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                    .assign(&blk.data);
                Ok(())
            })
            .unwrap();
        }
        let n_diff = reassembled
            .iter()
            .zip(dense.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            n_diff, 0,
            "reassembled bands differ bitwise from dense eri3"
        );
    }

    #[test]
    fn dressed_bands_reassemble_to_full_dressed_tensor() {
        // Same invariant for the DRESSED (V^{-1/2}-mixed) source used by DF-K:
        // each rank dresses only its band (summing over ALL Q of the full raw
        // source), and concatenating the bands reproduces the full dressed
        // tensor bit-for-bit.
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let naux = dfbs.nbasis();
        let nao = obs.nbasis();

        // A deterministic non-trivial (naux, naux) mixing matrix (stand-in for
        // V^{-1/2}); the invariant is purely algebraic so any m works.
        let mut m = Array2::<f64>::zeros((naux, naux));
        for p in 0..naux {
            for q in 0..naux {
                m[(p, q)] =
                    0.001 * (((p * 7 + q * 3) % 13) as f64) + if p == q { 1.0 } else { 0.0 };
            }
        }

        // Full dressed tensor (reference).
        let mut raw_full = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        let mut full = ThreeIndexSource::build_dressed(&mut raw_full, &m, usize::MAX).unwrap();
        let mut full_dense = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        full.for_each_block(|blk| {
            let b = blk.data.shape()[0];
            full_dense
                .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();

        // Banded dressed tensors, concatenated.
        let k = naux / 3;
        let mut reassembled = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        for &(p0, p1) in &[(0usize, k), (k, naux)] {
            let mut raw = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
            let mut band =
                ThreeIndexSource::build_dressed_band(&mut raw, &m, usize::MAX, p0, p1).unwrap();
            assert_eq!(band.band(), (p0, p1));
            band.for_each_block(|blk| {
                let b = blk.data.shape()[0];
                reassembled
                    .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                    .assign(&blk.data);
                Ok(())
            })
            .unwrap();
        }
        // The dressing is a GEMM `out[P,:] = Σ_Q m[P,Q] raw[Q,:]`. BLAS may pick
        // a different internal tiling for a band's smaller M dimension than for
        // the full M, so the result is NOT guaranteed bit-for-bit across a
        // band-vs-full split (only the RAW integral band reassembly is bitwise —
        // see `bands_reassemble_to_full_raw_tensor`). What MUST hold is numerical
        // equivalence to machine precision: each output row P is the same linear
        // combination of the same raw rows. The end-to-end MPI correctness bar
        // (2-rank ≡ 1-rank ≤ 1e-12 Ha on real SCF energies) is verified
        // separately in tests/mpi_dfjk_banding.rs.
        let maxdiff = (&reassembled - &full_dense)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            maxdiff < 1e-12,
            "reassembled dressed bands differ from full dressed tensor: maxdiff={maxdiff}"
        );
    }

    #[test]
    fn banded_spill_reassembles_to_full() {
        // Band + disk-spill together: a band built under a tiny budget must
        // stream-reassemble bit-for-bit into the dense tensor's band. Exercises
        // the global-index reporting on the spill read-back path.
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let (naux, nao, _) = dense.dim();
        let (p0, p1) = (naux / 4, naux); // an off-zero band
        let tiny = nao * nao * 8 * 2; // ~2 aux rows per block → forces spill
        let mut src = ThreeIndexSource::build_band(op, &obs, &dfbs, tiny, p0, p1).unwrap();
        assert!(src.n_blocks() > 1, "expected spill into >1 block");
        let mut reassembled = ndarray::Array3::<f64>::zeros((naux, nao, nao));
        src.for_each_block(|blk| {
            let b = blk.data.shape()[0];
            assert!(blk.p0 >= p0 && blk.p0 + b <= p1);
            reassembled
                .slice_mut(ndarray::s![blk.p0..blk.p0 + b, .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();
        let band_diff = (&reassembled.slice(ndarray::s![p0..p1, .., ..])
            - &dense.slice(ndarray::s![p0..p1, .., ..]))
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert_eq!(band_diff, 0.0, "spilled band != dense eri3 band");
    }

    #[test]
    fn in_core_block_equals_dense_eri3() {
        let (mol,) = water();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = crate::threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        // Huge budget → single in-core block, raw (un-dressed).
        let mut src = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        assert_eq!(src.n_blocks(), 1);
        let mut reassembled = ndarray::Array3::<f64>::zeros(dense.dim());
        src.for_each_block(|blk| {
            reassembled
                .slice_mut(ndarray::s![blk.p0..blk.p0 + blk.data.shape()[0], .., ..])
                .assign(&blk.data);
            Ok(())
        })
        .unwrap();
        let maxdiff = (&reassembled - &dense)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            maxdiff == 0.0,
            "in-core raw block != dense eri3, maxdiff={maxdiff}"
        );
    }
}
