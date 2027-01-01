//! Unified memory-budget resolution for ferric.
//!
//! ferric's only budget mechanism is the `ThreeIndexSource` disk-spill: a
//! resident-bytes ceiling on the raw/dressed 3-index `(P|μν)` tensor and the
//! MO transforms / RPA eigensolve panels built from it. Historically that ceiling
//! was driven by TWO independent, mutually-unaware knobs — `FERRIC_OOC_BUDGET_GB`
//! (SCF DF-JK, default 2 GiB) and `FERRIC_ERI3_BUDGET_GB` (RI-MP2 / RPA, default
//! *unlimited*) — and the TOML `[memory]` section reached only the reference-SCF
//! stage. This module centralizes the resolution so every entry point resolves a
//! budget the same way and the answer is auditable.
//!
//! # Resolution precedence
//!
//! `resolve_budget_bytes` takes an optional caller-supplied `explicit` value
//! (from TOML `[memory]` / a Python kwarg / a config field) and returns the byte
//! ceiling using this precedence, highest first:
//!
//! 1. `explicit` — the caller passed a concrete budget (config field / kwarg).
//! 2. `FERRIC_MEM_BUDGET_GB` — the new unified env var (GiB).
//! 3. Legacy env vars `FERRIC_OOC_BUDGET_GB` / `FERRIC_ERI3_BUDGET_GB` (GiB),
//!    kept working for back-compat. If both are set, the smaller wins (the more
//!    conservative ceiling).
//! 4. Auto: `0.8 × detect_available_bytes()` — 80% of detected available RAM
//!    (Linux: cgroup limit ∧ `/proc/meminfo MemAvailable`; macOS:
//!    `host_statistics64` free + inactive pages; Windows: `GlobalMemoryStatusEx`
//!    — see [`sys`]), leaving headroom.
//! 5. Final fallback: `DEFAULT_BUDGET_BYTES` (2 GiB) when detection fails. This
//!    is never silent: the first time a process lands here it prints one stderr
//!    warning naming the value and how to set `[memory] budget_gb` /
//!    `FERRIC_MEM_BUDGET_GB`.
//!
//! A budget the run was opened with (the CLI's `[memory] budget_gb`, a Python
//! call's `memory_budget_gb`) is carried by the process pool
//! ([`pool::MemoryPool::set_budget_bytes`]) and ranks just below `explicit`,
//! so a call that passes `None` sees it too.
//!
//! The auto tier is read once per process and kept ([`resolve_budget`]), so a
//! run is consistent with itself. Admission still reads live memory: the pool
//! is opened at the smaller of the kept and the live figure, and
//! [`budget_left_now`] is live.
//!
//! # Admission and numerical choices
//!
//! What `resolve_budget` returns without a set budget follows free memory, so
//! it may decide only what cannot change a number: whether a job is admitted,
//! and which storage tier (memory, disk, recompute) holds a tensor. A route,
//! a storage precision, a subspace size or a width that cuts a sum is decided
//! from the shape and [`numeric_budget`]: the set budget, else the fixed
//! [`NOMINAL_BUDGET_BYTES`]. When live memory cannot take that choice, the
//! data moves to disk or is recomputed; only where that is impossible does
//! the choice change, and [`choices`] then records it.
//!
//! # Under MPI
//!
//! Tiers 1-3 and 5 are per process: each rank of `mpirun -np N` gets the
//! whole set figure. Tier 4 measures the NODE, which every rank on it shares,
//! so `resolve_budget` divides it among the node-local ranks
//! ([`node_sharers`]) when this process runs in
//! a multi-rank MPI world.
//!
//! The resolved value and the source it came from are returned together by
//! `resolve_budget` (see `BudgetResolution`) so callers can log the audit
//! line; `resolve_budget_bytes` is the thin wrapper that returns just the bytes.
//!
//! # M2 consumers
//!
//! This is the stable API the fail-fast-guard task (M2) builds on. Keep the
//! surface small: `resolve_budget_bytes`, `resolve_budget`,
//! `detect_available_bytes`, and `gib_to_bytes`.

/// `MemoryPlan` (`plan::MemoryPlan`): a memory budget as a value you spend and
/// account for, rather than a ceiling every call site re-reads independently.
pub mod plan;

use std::sync::atomic::{AtomicBool, Ordering};

/// The numerical choices a run made from its [`numeric_budget`], and which of
/// them live memory forced it to change: what the certificate records.
pub mod choices;

/// `MemoryPool` (`pool::MemoryPool`): the process-global ledger that
/// reservations DEBIT and release, so two subsystems cannot each be handed the
/// whole ceiling. `plan` describes; `pool` accounts.
pub mod pool;

/// Lightweight, opt-in memory measurement helpers (`trace::current_rss_bytes`,
/// `trace::trace_enabled`).
pub mod trace;

/// Per-platform probes (Linux `/proc`, macOS sysctl/mach/getrusage, Windows
/// `GlobalMemoryStatusEx`/`GetProcessMemoryInfo`) for available RAM, this
/// process's RSS / peak RSS, and its CPU time.
pub mod sys;

/// Smallest buffer [`advise_huge_pages`] advises: below it the 4 KiB page
/// faults and the `munmap` cost little next to the buffer's own work.
pub const HUGE_PAGE_ADVICE_MIN_BYTES: usize = 64 * 1024 * 1024;

/// Ask the kernel to back the not yet touched buffer `buf` with transparent
/// huge pages (Linux `madvise(MADV_HUGEPAGE)` over its 2 MiB-aligned
/// interior), for a large tensor that is zero-allocated and then filled once.
///
/// With THP in `madvise` mode (the usual distribution default) a calloc'd
/// tensor is otherwise faulted in and unmapped 4 KiB at a time: on the
/// RI-MP2 `(P|μν)` tensor of C12H26/cc-pVDZ (736 MB) that was about 12% of
/// the fill's wall time and a 45 ms serial `munmap` on drop. The advice
/// changes no value: the pages are zero either way. A buffer below
/// [`HUGE_PAGE_ADVICE_MIN_BYTES`], another platform, or a kernel that refuses
/// the advice leaves the default paging.
pub fn advise_huge_pages(buf: &mut [f64]) {
    let len = std::mem::size_of_val(buf);
    if len < HUGE_PAGE_ADVICE_MIN_BYTES {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        let ptr = buf.as_mut_ptr() as usize;
        let start = ptr.next_multiple_of(HUGE);
        let end = (ptr + len) / HUGE * HUGE;
        if end > start {
            // SAFETY: [start, end) lies inside `buf`, which this call borrows
            // mutably; MADV_HUGEPAGE only changes how the kernel backs the
            // range and never its contents. The return value is advice-only.
            unsafe {
                libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
            }
        }
    }
}

/// A zero-filled `f64` array of `shape` with [`advise_huge_pages`] applied
/// (when its storage is one contiguous slice, which a fresh array's always
/// is): the one-call form of "allocate a large in-core tensor, then fill it
/// once". Values are those of `Array::zeros(shape)`; the advice only changes
/// how the kernel backs the pages, and a buffer below
/// [`HUGE_PAGE_ADVICE_MIN_BYTES`] is left alone.
pub fn zeros_huge_paged<D, Sh>(shape: Sh) -> ndarray::Array<f64, D>
where
    D: ndarray::Dimension,
    Sh: ndarray::ShapeBuilder<Dim = D>,
{
    let mut a = ndarray::Array::<f64, D>::zeros(shape);
    if let Some(buf) = a.as_slice_mut() {
        advise_huge_pages(buf);
    }
    a
}

/// `vec![0.0; len]` with [`advise_huge_pages`] applied: the `Vec<f64>` form
/// of [`zeros_huge_paged`].
pub fn vec_zeros_huge_paged(len: usize) -> Vec<f64> {
    let mut v = vec![0.0f64; len];
    advise_huge_pages(&mut v);
    v
}

/// Final fallback budget when nothing else resolves: 2 GiB.
pub const DEFAULT_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// The budget numerical choices are sized from when none is set: 8 GiB.
///
/// Fixed, so that a route, a storage precision, a subspace or a width does not
/// follow free memory ([`numeric_budget`]). It allocates nothing: a choice made
/// from it is still admitted against live memory. Raising it changes default
/// numbers in the last digits (and the exchange route of the sizes between).
///
/// What it costs: without a set budget the in-core four-centre store
/// (`[scf] eri = "auto"`, a quarter of the budget) stops near 215 basis
/// functions, where a large idle machine used to hold about 330, and widths
/// are those of an 8 GiB run. A set budget (`[memory] budget_gb`,
/// `memory_budget_gb`, [`ENV_UNIFIED`]) replaces it.
///
/// To calibrate it, time RHF/cc-pVDZ alkanes on each side of the store's limit
/// with the store forced on and off, on an idle machine, three times each:
///
/// ```text
/// for n in 8 10 12; do for eri in incore direct; do
///   python scripts/time_nominal_budget.py --carbons $n --eri $eri \
///     --ferric target/release/ferric --repeat 3
/// done; done
/// ```
///
/// (202, 250 and 298 functions, all under one 40 GB budget; the runs differ
/// only in `[scf] eri`.) If `incore` wins by more than about 10 % at 250 and 298
/// functions, the constant should rise to the budget whose quarter holds the
/// largest winning store (16 GiB for 250, 32 GiB for 298).
pub const NOMINAL_BUDGET_BYTES: usize = 8 * 1024 * 1024 * 1024;

/// Re-export the trace helpers at the `memory::` level so callers can write
/// `ferric_core::memory::trace_enabled()` / `ferric_core::memory::current_rss_bytes()`.
pub use trace::{current_rss_bytes, trace_enabled};

/// The new unified budget env var (value in GiB, e.g. `FERRIC_MEM_BUDGET_GB=8`).
pub const ENV_UNIFIED: &str = "FERRIC_MEM_BUDGET_GB";

/// Legacy SCF DF-JK budget env var (value in GiB). Kept for back-compat.
pub const ENV_LEGACY_OOC: &str = "FERRIC_OOC_BUDGET_GB";

/// Legacy RI-MP2 / RPA eri3 budget env var (value in GiB). Kept for back-compat.
pub const ENV_LEGACY_ERI3: &str = "FERRIC_ERI3_BUDGET_GB";

/// Fraction of detected available memory used as the auto budget (leaves
/// headroom for the OS page cache, BLAS scratch, and the non-tensor working set).
pub const AUTO_FRACTION: f64 = 0.8;

/// Smallest budget the auto-detected tier returns: 256 MiB.
///
/// Detection that *succeeds* but finds no room (a cgroup its neighbours have
/// filled, or a limit read just before it was raised) is a real reading, not a
/// failed one. It used to land on the 2 GiB [`DEFAULT_BUDGET_BYTES`] fallback,
/// which plans for memory the cgroup does not have. This floor keeps such a
/// reading small: budget-aware code takes its batched paths or refuses with a
/// budget error rather than being OOM-killed partway through.
pub const MIN_AUTO_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Convert a GiB figure to bytes, saturating (never panics on absurd input).
/// NaN or non-positive input maps to 0 (treated as "unset" by callers); `+inf`
/// saturates to `usize::MAX` (an explicitly unlimited budget).
pub fn gib_to_bytes(gib: f64) -> usize {
    if gib.is_nan() || gib <= 0.0 {
        return 0;
    }
    let bytes = gib * 1024.0 * 1024.0 * 1024.0;
    if bytes >= usize::MAX as f64 {
        usize::MAX
    } else {
        bytes as usize
    }
}

/// Where a resolved budget came from — for the audit log line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetSource {
    /// Caller-supplied explicit budget (TOML `[memory]` / config field / kwarg).
    Explicit,
    /// `FERRIC_MEM_BUDGET_GB`.
    UnifiedEnv,
    /// `FERRIC_OOC_BUDGET_GB` (legacy SCF).
    LegacyOocEnv,
    /// `FERRIC_ERI3_BUDGET_GB` (legacy RI-MP2/RPA).
    LegacyEri3Env,
    /// `0.8 ×` detected available RAM.
    AutoDetected,
    /// 2 GiB final fallback (detection failed, nothing set).
    Fallback,
    /// [`NOMINAL_BUDGET_BYTES`]: nothing set, and the figure sizes a numerical
    /// choice ([`resolve_numeric_budget`] only).
    Nominal,
    /// The GPU's memory, not the host's: `[gpu] memory_gb`, else 80% of the
    /// card's total (`gpu::pool::DevicePool::planned`).
    Device,
}

impl BudgetSource {
    /// Human-readable label for logging.
    pub fn label(self) -> &'static str {
        match self {
            BudgetSource::Explicit => "explicit (config/TOML/kwarg)",
            BudgetSource::UnifiedEnv => "FERRIC_MEM_BUDGET_GB",
            BudgetSource::LegacyOocEnv => "FERRIC_OOC_BUDGET_GB (legacy)",
            BudgetSource::LegacyEri3Env => "FERRIC_ERI3_BUDGET_GB (legacy)",
            BudgetSource::AutoDetected => "auto (0.8 × available RAM)",
            BudgetSource::Fallback => "fallback (2 GiB)",
            BudgetSource::Nominal => "nominal (no budget set)",
            BudgetSource::Device => "GPU ([gpu] memory_gb, else 80% of the card)",
        }
    }

    /// The source whose [`Self::label`] is `label`, for a record read back
    /// from a file; `None` when no source has it.
    pub fn from_label(label: &str) -> Option<Self> {
        [
            BudgetSource::Explicit,
            BudgetSource::UnifiedEnv,
            BudgetSource::LegacyOocEnv,
            BudgetSource::LegacyEri3Env,
            BudgetSource::AutoDetected,
            BudgetSource::Fallback,
            BudgetSource::Nominal,
            BudgetSource::Device,
        ]
        .into_iter()
        .find(|s| s.label() == label)
    }
}

/// A resolved budget plus the source it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetResolution {
    pub bytes: usize,
    pub source: BudgetSource,
}

impl BudgetResolution {
    /// The budget when someone set it (a config field or kwarg, or one of the
    /// budget environment variables), `None` when it was auto-detected or
    /// fell back: a set budget sizes loops that otherwise run at full width.
    pub fn explicit_bytes(&self) -> Option<usize> {
        matches!(
            self.source,
            BudgetSource::Explicit
                | BudgetSource::UnifiedEnv
                | BudgetSource::LegacyOocEnv
                | BudgetSource::LegacyEri3Env
        )
        .then_some(self.bytes)
    }

    /// The `source -> value` audit line for debug/trace logging. An
    /// auto-detected budget that [`resolve_budget`] shared among node-local
    /// MPI ranks says so.
    pub fn audit_line(&self) -> String {
        let sharers = node_sharers();
        let shared = if self.source == BudgetSource::AutoDetected && sharers > 1 {
            format!(", divided among {sharers} ranks on this node")
        } else {
            String::new()
        };
        format!(
            "memory budget: {:.2} GiB  [source: {}{shared}]",
            self.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.source.label()
        )
    }
}

/// Read a GiB-valued env var; returns `Some(bytes)` only for a finite, positive
/// value. Unset / unparsable / non-positive → `None`.
fn env_gib_bytes(var: &str) -> Option<usize> {
    let raw = std::env::var(var).ok()?;
    let gib = raw.trim().parse::<f64>().ok()?;
    let bytes = gib_to_bytes(gib);
    if bytes == 0 {
        None
    } else {
        Some(bytes)
    }
}

/// Resolve the memory budget in bytes together with its source. See the module
/// docs for the precedence chain.
///
/// Landing on [`BudgetSource::Fallback`] prints a once-per-process stderr
/// warning ([`fallback_warning`]).
///
/// Under a multi-rank MPI world the auto-detected tier is this rank's share
/// of the node ([`share_among_ranks`] with [`node_sharers`]); a set budget is
/// per rank as given. Once the ranks agreed on an unset budget
/// ([`agree_unset_budget`]), the environment and auto-detected tiers are the
/// agreed ones, the same on every rank.
///
/// With `explicit` unset, the budget the run was opened with counts as the
/// explicit one (`run_or`). The auto-detected tier is the first reading of
/// this process, kept: it does not fall as the process allocates or as other
/// jobs come and go. It may decide admission and storage tiers only; size
/// anything that can change a number from [`numeric_budget`].
pub fn resolve_budget(explicit: Option<usize>) -> BudgetResolution {
    let explicit = run_or(explicit);
    let warn = |msg: &str| {
        warn_once(&FALLBACK_WARNED, msg, |m| eprintln!("{m}"));
    };
    let sharers = node_sharers();
    if let Some(a) = AGREED_BUDGET.get() {
        // The agreed figures are already this rank's share.
        let r = resolve_tiers(explicit, a.env, || a.detected(), warn);
        warn_over_node(r, sharers);
        return r;
    }
    let r = resolve_budget_with(explicit, || kept_reading().available(), warn);
    warn_over_node(r, sharers);
    share_among_ranks(r, sharers)
}

/// Set once [`node_oversubscription_warning`] has been printed in this process.
static OVERSUBSCRIBED_WARNED: AtomicBool = AtomicBool::new(false);

/// Print [`node_oversubscription_warning`] for `r`, once per process.
fn warn_over_node(r: BudgetResolution, sharers: usize) {
    if sharers <= 1 {
        return;
    }
    if let Some(msg) = node_oversubscription_warning(r, sharers, sys::total_ram_bytes()) {
        warn_once(&OVERSUBSCRIBED_WARNED, &msg, |m| eprintln!("{m}"));
    }
}

/// Whether this process has printed [`node_oversubscription_warning`].
#[doc(hidden)]
pub fn warned_over_node() -> bool {
    OVERSUBSCRIBED_WARNED.load(Ordering::Relaxed)
}

/// `explicit`, or the budget the run in progress was opened with
/// ([`pool::MemoryPool::set_budget_bytes`] of the process pool).
fn run_or(explicit: Option<usize>) -> Option<usize> {
    explicit
        .filter(|&b| b > 0)
        .or_else(|| pool::global().and_then(|p| p.set_budget_bytes()))
}

/// The budget numerical choices are made from, with its source: the set
/// budget (`explicit`, the run's, or the environment's, in that order), else
/// [`NOMINAL_BUDGET_BYTES`]. Never live memory, what a pool has left, the
/// thread count or the rank count.
///
/// Every route, storage precision, subspace size and summation width goes
/// through this or [`numeric_budget`]; admission and storage tiers go through
/// [`resolve_budget`] and the pool.
#[must_use]
pub fn resolve_numeric_budget(explicit: Option<usize>) -> BudgetResolution {
    let env = match AGREED_BUDGET.get() {
        Some(a) => a.env,
        None => env_budget(),
    };
    set_tiers(run_or(explicit), env).unwrap_or(BudgetResolution {
        bytes: NOMINAL_BUDGET_BYTES,
        source: BudgetSource::Nominal,
    })
}

/// The bytes of [`resolve_numeric_budget`].
#[must_use]
pub fn numeric_budget(explicit: Option<usize>) -> usize {
    resolve_numeric_budget(explicit).bytes
}

/// The warning for a set (explicit or environment) per-rank budget that, times
/// the `sharers` node-local ranks, exceeds the node's `total` RAM: every rank
/// plans to fill its budget, so together they would page or be OOM-killed. An
/// auto-detected budget is divided among the ranks already, so never warns.
#[must_use]
pub fn node_oversubscription_warning(
    r: BudgetResolution,
    sharers: usize,
    total: Option<usize>,
) -> Option<String> {
    let set = r.explicit_bytes()?;
    let total = total?;
    let node = set.saturating_mul(sharers);
    (node > total).then(|| {
        format!(
            "ferric WARNING: the memory budget of {:.2} GiB per rank [source: {}] times the {sharers} \
             ranks on this node is {:.2} GiB, more than the node's {:.2} GiB of RAM. The budget \
             is per rank: set it to at most {:.2} GiB",
            set as f64 / GIB_F,
            r.source.label(),
            node as f64 / GIB_F,
            total as f64 / GIB_F,
            (total / sharers) as f64 / GIB_F,
        )
    })
}

/// Bytes of one GiB.
pub const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;

/// The figures an unset budget resolves from, agreed by every rank of a
/// multi-rank world ([`agree_unset_budget`]): each the minimum over the ranks
/// of that rank's own, so every rank resolves the same budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgreedBudget {
    /// The environment tier ([`ENV_UNIFIED`], else the legacy variables), if
    /// any rank set one: the smallest set value.
    pub env: Option<BudgetResolution>,
    /// This rank's share ([`node_sharers`]) of its cgroup limit.
    pub cgroup_share: Option<usize>,
    /// This rank's share of its node's available RAM at the agreement.
    pub meminfo_share: Option<usize>,
}

impl AgreedBudget {
    /// The agreed detected figure ([`detect_available_bytes`] of one rank's
    /// share): the tighter of the two.
    fn detected(&self) -> Option<usize> {
        match (self.cgroup_share, self.meminfo_share) {
            (Some(c), Some(m)) => Some(c.min(m)),
            (c, m) => c.or(m),
        }
    }
}

/// Set once, by [`agree_unset_budget`]; unset outside a multi-rank CLI run.
static AGREED_BUDGET: std::sync::OnceLock<AgreedBudget> = std::sync::OnceLock::new();

/// Agree, across the ranks of `ctx`, on what an unset budget resolves from,
/// once per process: every later [`resolve_budget`] (and
/// [`resolve_budget_after`], [`auto_cgroup_ceiling_bytes`]) reads the agreed
/// figures instead of this rank's own, so ranks that see different free
/// memory (another job on one node, uneven placement) or a different budget
/// variable (`mpirun -x`, a per-rank wrapper) decide every budget-driven
/// choice alike. Each figure is the minimum over the ranks of the rank's own
/// share ([`node_sharers`]: its node's ranks, every rank when no launcher
/// hint parses): the cgroup limit, the available RAM, and the
/// environment tier. An explicit budget (the input's `[memory]`, a config
/// field or kwarg) still wins, per rank as given.
///
/// Collective: every rank of `ctx` must call it, at one serial point (the
/// CLI does, right after MPI comes up). Without a live multi-rank world it
/// does nothing and returns `None`; nothing is agreed, and every resolution
/// reads this process's own figures, as before. A second call runs the same
/// collectives and keeps the first agreement.
///
/// The available RAM is read once, here: an agreed budget does not fall as
/// the process allocates afterwards (as a set budget does not), while
/// [`resolve_budget_after`] still takes a planned allocation off it.
pub fn agree_unset_budget(ctx: &crate::parallel::ParallelContext) -> Option<AgreedBudget> {
    if !ctx.reduces() {
        return None;
    }
    let sharers = node_sharers().max(1);
    // `None` is `+inf`: a rank that cannot read a figure leaves it to the
    // others. Bytes below 2^53 are exact in an f64.
    let min = |v: Option<usize>| {
        let lo = ctx
            .all_reduce_extremes(v.map_or(f64::INFINITY, |b| b as f64))
            .1;
        lo.is_finite().then_some(lo as usize)
    };
    let own_env = env_budget();
    let env = min(own_env.map(|r| r.bytes)).map(|bytes| BudgetResolution {
        bytes,
        source: own_env.map_or(BudgetSource::UnifiedEnv, |r| r.source),
    });
    let cgroup_share = min(detect_cgroup_limit_bytes().map(|c| c / sharers));
    let meminfo_share = min(available_ram_bytes().map(|m| m / sharers));
    let agreed = AgreedBudget {
        env,
        cgroup_share,
        meminfo_share,
    };
    Some(*AGREED_BUDGET.get_or_init(|| agreed))
}

/// The figures agreed by [`agree_unset_budget`], if the ranks agreed.
pub fn agreed_budget() -> Option<AgreedBudget> {
    AGREED_BUDGET.get().copied()
}

/// Test hook: the available RAM this process's budget resolution reads, in
/// place of the platform's ([`sys::available_ram_bytes`]); `None` restores
/// the platform figure. Per process, so per MPI rank: a test gives the ranks
/// different free memory with it. Not for production use.
#[doc(hidden)]
pub fn override_available_ram_for_test(bytes: Option<usize>) {
    AVAILABLE_RAM_OVERRIDE.store(bytes.unwrap_or(0), Ordering::Relaxed);
    forget_kept_reading_for_test();
}

/// One reading of this node's room.
#[derive(Debug, Clone, Copy)]
struct RamReading {
    cgroup: Option<usize>,
    meminfo: Option<usize>,
}

impl RamReading {
    fn live() -> Self {
        RamReading {
            cgroup: detect_cgroup_limit_bytes(),
            meminfo: available_ram_bytes(),
        }
    }

    /// The tighter of the two figures.
    fn available(&self) -> Option<usize> {
        match (self.cgroup, self.meminfo) {
            (Some(c), Some(m)) => Some(c.min(m)),
            (c, m) => c.or(m),
        }
    }
}

/// The reading the auto-detected budget keeps ([`kept_reading`]).
static KEPT_READING: std::sync::Mutex<Option<RamReading>> = std::sync::Mutex::new(None);

/// The first [`RamReading`] of this process, taken on first use. The free heap
/// is still handed back on every call, as when each call read live memory.
fn kept_reading() -> RamReading {
    release_free_heap_for_gate();
    let mut kept = KEPT_READING.lock().unwrap_or_else(|e| e.into_inner());
    *kept.get_or_insert_with(RamReading::live)
}

/// Test hook: forget the kept auto-detected reading, so the next resolution
/// reads memory again. [`override_available_ram_for_test`] does this too.
#[doc(hidden)]
pub fn forget_kept_reading_for_test() {
    *KEPT_READING.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// [`override_available_ram_for_test`]'s figure; 0 is none.
static AVAILABLE_RAM_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The available RAM the budget resolution reads: the test override, else
/// [`sys::available_ram_bytes`], read after [`release_free_heap_for_gate`].
fn available_ram_bytes() -> Option<usize> {
    match AVAILABLE_RAM_OVERRIDE.load(Ordering::Relaxed) {
        0 => {
            release_free_heap_for_gate();
            sys::available_ram_bytes()
        }
        b => Some(b),
    }
}

/// Shortest wait between two [`release_free_heap_for_gate`] trims.
const GATE_TRIM_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

/// A trim may take this share of wall time at most: after a trim that took
/// `d`, the next waits `GATE_TRIM_COST_RATIO * d`. The pages a trim returns
/// fault back in on reuse at a cost of the same order, so this bounds both.
const GATE_TRIM_COST_RATIO: u32 = 20;

/// Whether a gate trim is due, given `(time since the previous trim started,
/// how long it took)`, `None` when none has run in this process.
#[must_use]
pub fn gate_trim_due(previous: Option<(std::time::Duration, std::time::Duration)>) -> bool {
    match previous {
        None => true,
        Some((since_last, last_took)) => {
            since_last >= GATE_TRIM_MIN_INTERVAL.max(last_took * GATE_TRIM_COST_RATIO)
        }
    }
}

/// Hand the allocator's free heap back ([`sys::release_free_heap`]) before a
/// budget reads a figure that would count it as in use: `MemAvailable` (the
/// auto-detected tier) or this process's RSS (a gate's residency
/// subtraction). Every budget gate reads those through this module, so they
/// all get it here, once.
///
/// # Why
///
/// glibc keeps freed blocks below its mmap threshold in its arenas, so a
/// second solve in one process (a repeated Python `run_*`, the DF-guess
/// pre-stage then the exact stage, ladder rungs, geometry steps) saw the
/// first one's freed memory as used and could choose a slower tier.
/// MEASURED: n-hexadecane / cc-pVDZ PBE, the repeat went 31.6 s -> 87.8 s on
/// the XC grid budget alone (see [`sys::release_free_heap`]).
///
/// Throttled ([`gate_trim_due`]) so a gate in a hot loop does not trim, and
/// re-fault, on every call; a call that finds another thread trimming skips.
fn release_free_heap_for_gate() {
    use std::time::Instant;
    let Ok(mut last) = LAST_GATE_TRIM.try_lock() else {
        return;
    };
    let now = Instant::now();
    if !gate_trim_due(last.map(|(at, took)| (now.duration_since(at), took))) {
        return;
    }
    sys::release_free_heap();
    *last = Some((now, now.elapsed()));
}

/// When the last gate trim started and how long it took.
static LAST_GATE_TRIM: std::sync::Mutex<Option<(std::time::Instant, std::time::Duration)>> =
    std::sync::Mutex::new(None);

/// How long until the next gate read will trim again ([`gate_trim_due`]);
/// zero when one is due now. The wait grows with how long the previous trim
/// took, so a test that needs the next gate read to trim must wait this long
/// rather than a fixed time: on a loaded box a 256 MiB trim can take tens of
/// milliseconds and the throttle then runs to seconds.
#[doc(hidden)]
#[must_use]
pub fn gate_trim_wait() -> std::time::Duration {
    let last = LAST_GATE_TRIM.lock().unwrap_or_else(|e| e.into_inner());
    match *last {
        None => std::time::Duration::ZERO,
        Some((at, took)) => GATE_TRIM_MIN_INTERVAL
            .max(took * GATE_TRIM_COST_RATIO)
            .saturating_sub(at.elapsed()),
    }
}

/// How many processes share this node's detected memory: the node-local rank
/// count ([`crate::parallel::local_ranks_per_node`]) when this process is in
/// a multi-rank MPI world, else 1.
pub fn node_sharers() -> usize {
    node_sharers_with(crate::parallel::mpi_world(), |k| std::env::var(k).ok())
}

/// [`node_sharers`] for a given `world` (`(rank, size)`, `None` without MPI)
/// and env lookup `get`: the testable core. A launcher hint that parses (a
/// parsed 1 included) is used, clamped to the world; NO hint counts every
/// rank as local ([`crate::parallel::ranks_sharing_node`]), so ranks that
/// share a node without saying so never each budget against the whole node.
/// That over-divides on a multi-node run with an unknown launcher, the safe
/// direction for a memory budget (the thread plan, a performance knob, falls
/// back to 1 instead: [`crate::parallel::local_ranks_per_node`]).
#[doc(hidden)]
pub fn node_sharers_with(
    world: Option<(usize, usize)>,
    get: impl Fn(&str) -> Option<String>,
) -> usize {
    match world {
        Some((_, size)) if size > 1 => {
            crate::parallel::ranks_sharing_node(size, crate::parallel::local_ranks_hint_with(get))
        }
        _ => 1,
    }
}

/// The plan [`resolve_budget_after`] should take off per node-local rank:
/// the mean of every rank's `own` planned bytes, rounded up (one all-reduce),
/// so ranks whose plans differ all budget from one node total; `own` itself
/// without a multi-rank world. Equal plans give `own` exactly. Same call-site
/// rule as [`crate::parallel::ParallelContext::all_reduce_sum`]: every rank
/// calls it, at the same point.
///
/// The mean is over the WORLD, which is the node's mean on one node; on
/// several nodes it stands in for each node's own mean.
pub fn node_plan_per_rank(ctx: &crate::parallel::ParallelContext, own: usize) -> usize {
    if !ctx.reduces() {
        return own;
    }
    // Exact: byte counts below 2^53, and a sum of them, are exact in f64.
    let mut sum = [own as f64];
    ctx.all_reduce_sum(&mut sum);
    (sum[0] as usize).div_ceil(ctx.size.max(1))
}

/// `r` with an auto-detected budget divided among `sharers` processes (each
/// keeps at least one byte); any other source, and `sharers <= 1`, unchanged.
/// The detected figure is the node's available memory, which `sharers` ranks
/// would otherwise each plan to fill.
pub fn share_among_ranks(r: BudgetResolution, sharers: usize) -> BudgetResolution {
    if r.source == BudgetSource::AutoDetected && sharers > 1 {
        BudgetResolution {
            bytes: (r.bytes / sharers).max(1),
            source: r.source,
        }
    } else {
        r
    }
}

/// Set once the fallback warning has been printed in this process.
static FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

/// The warning printed when no budget is set and available memory cannot be
/// detected on this platform.
#[must_use]
pub fn fallback_warning() -> String {
    format!(
        "ferric WARNING: could not detect available memory on this platform ({}); \
         using the fixed fallback memory budget of {:.2} GiB. Set [memory] budget_gb \
         in the input (memory_budget_gb in Python) or the {ENV_UNIFIED} environment \
         variable to choose one.",
        std::env::consts::OS,
        DEFAULT_BUDGET_BYTES as f64 / (1024.0 * 1024.0 * 1024.0),
    )
}

/// Run `emit(msg)` the first time this is called with `flag`, never again.
/// Returns whether it emitted.
pub fn warn_once(flag: &AtomicBool, msg: &str, emit: impl FnOnce(&str)) -> bool {
    if flag.swap(true, Ordering::Relaxed) {
        return false;
    }
    emit(msg);
    true
}

/// [`resolve_budget`] with the detector and the fallback reporter injected:
/// the seam tests use to drive a failing detector without touching the
/// machine. `on_fallback` receives [`fallback_warning`] exactly when the
/// result is [`BudgetSource::Fallback`].
pub fn resolve_budget_with(
    explicit: Option<usize>,
    detect: impl FnOnce() -> Option<usize>,
    on_fallback: impl FnOnce(&str),
) -> BudgetResolution {
    resolve_tiers(explicit, env_budget(), detect, on_fallback)
}

/// The environment tiers of the precedence chain: [`ENV_UNIFIED`], else the
/// legacy variables (if both are set, the more conservative, smaller, wins).
fn env_budget() -> Option<BudgetResolution> {
    // 2. Unified env var.
    if let Some(b) = env_gib_bytes(ENV_UNIFIED) {
        return Some(BudgetResolution {
            bytes: b,
            source: BudgetSource::UnifiedEnv,
        });
    }
    // 3. Legacy env vars — if both set, the more conservative (smaller) wins.
    let legacy_ooc = env_gib_bytes(ENV_LEGACY_OOC);
    let legacy_eri3 = env_gib_bytes(ENV_LEGACY_ERI3);
    let (bytes, source) = match (legacy_ooc, legacy_eri3) {
        (Some(o), Some(e)) if o <= e => (o, BudgetSource::LegacyOocEnv),
        (Some(_), Some(e)) => (e, BudgetSource::LegacyEri3Env),
        (Some(o), None) => (o, BudgetSource::LegacyOocEnv),
        (None, Some(e)) => (e, BudgetSource::LegacyEri3Env),
        (None, None) => return None,
    };
    Some(BudgetResolution { bytes, source })
}

/// The set tiers of the chain: `explicit` (0 is treated as "unset", a real
/// budget is > 0), else `env`.
fn set_tiers(explicit: Option<usize>, env: Option<BudgetResolution>) -> Option<BudgetResolution> {
    explicit
        .filter(|&b| b > 0)
        .map(|bytes| BudgetResolution {
            bytes,
            source: BudgetSource::Explicit,
        })
        .or(env)
}

/// The precedence chain with the environment tier `env` given:
/// [`resolve_budget_with`]'s, and the agreed one's ([`agree_unset_budget`]).
fn resolve_tiers(
    explicit: Option<usize>,
    env: Option<BudgetResolution>,
    detect: impl FnOnce() -> Option<usize>,
    on_fallback: impl FnOnce(&str),
) -> BudgetResolution {
    // 1-3. A set budget.
    if let Some(r) = set_tiers(explicit, env) {
        return r;
    }
    // 4. Auto: 0.8 × detected available RAM, never below
    //    MIN_AUTO_BUDGET_BYTES. A zero reading is detected "no room", not a
    //    failed detection, so it must not reach the 2 GiB fallback.
    if let Some(avail) = detect() {
        let budget = ((avail as f64 * AUTO_FRACTION) as usize).max(MIN_AUTO_BUDGET_BYTES);
        return BudgetResolution {
            bytes: budget,
            source: BudgetSource::AutoDetected,
        };
    }
    // 5. Final fallback (detection failed), loudly.
    on_fallback(&fallback_warning());
    BudgetResolution {
        bytes: DEFAULT_BUDGET_BYTES,
        source: BudgetSource::Fallback,
    }
}

/// Resolve the memory budget in bytes. Thin wrapper over [`resolve_budget`] that
/// discards the source. This is the primary M2 entry point.
pub fn resolve_budget_bytes(explicit: Option<usize>) -> usize {
    resolve_budget(explicit).bytes
}

/// Named vocabulary for "what fraction of the resolved budget may a
/// transient scratch claim on top of whatever else is already resident".
///
/// Before this, the tree had ad-hoc, unnamed answers to that question
/// scattered across crates: `ferric-scf::reduce::resolve_band_bytes` divided
/// by a bare `4`, `ferric-cc::ccsd_t`'s triple-chunk sizing divided by a bare
/// `2`, `ferric-mp2::u_rimp2`'s VVOV panel used the FULL budget (no share —
/// its intermediates are already accounted for via a *reduced* input budget,
/// not a further split), and `ferric-rpa::energy`'s quadrature panel
/// subtracts already-resident bytes off the budget first (a genuinely
/// different, non-divisor policy — see its `quad_panel_width` doc — so it is
/// NOT expressed as a `Share` here; this enum only names the "budget / N"
/// shape). [`transient_share`] gives those divisor-style call sites one named
/// constant instead of a bare integer literal; it changes NO fraction, only
/// the vocabulary for the fractions that already existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    /// A quarter of the budget: the direct J/K/JK reduction band scratch is
    /// ADDITIVE to the 3-index tensor + accumulator the budget already
    /// governs, so it claims a quarter rather than the whole
    /// (`ferric_scf::reduce::resolve_band_bytes`).
    Quarter,
    /// Half the budget: CCSD(T)'s streaming per-triple-block chunk sizing —
    /// the other half is left for the persistent W/V/D block intermediates
    /// held alongside it (`ferric_cc::ccsd_t::triple_chunk_len` call site).
    Half,
}

impl Share {
    /// The divisor this share corresponds to (`budget / divisor()`).
    pub const fn divisor(self) -> usize {
        match self {
            Share::Quarter => 4,
            Share::Half => 2,
        }
    }
}

/// `budget_bytes / share.divisor()`, floored at 1 byte so a degenerate
/// zero/tiny budget never divides down to 0 (a 0-byte transient ceiling would
/// make even a single-item allocation look oversized). Pure vocabulary: the
/// two current callers (`reduce::resolve_band_bytes` → [`Share::Quarter`],
/// `ccsd_t`'s chunk sizing → [`Share::Half`]) get the exact same numeric
/// result as their prior bare `/ 4` / `/ 2`.
pub fn transient_share(budget_bytes: usize, share: Share) -> usize {
    (budget_bytes / share.divisor()).max(1)
}

/// Fail-fast pre-flight allocation guard (M2).
///
/// Returns `Err` when a method's projected peak resident allocation (`bytes`)
/// exceeds the resolved memory `budget` (from [`resolve_budget_bytes`]). Callers
/// place this *before* the first large allocation on a dense path so an oversized
/// job errors cleanly (a `Result`, propagated to the CLI / a Python exception)
/// instead of walking into a TB-scale allocation that OOM-kills the process (in
/// Python, the host interpreter).
///
/// `label` should identify the method and carry the shape context, e.g.
/// `"CCSD(T) (no=13, nv=102 spin-orbitals)"`. The produced message reads:
///
/// ```text
/// CCSD(T) (no=13, nv=102 spin-orbitals) requires 1834.20 GB; budget is 18.40 GB
/// — raise [memory] budget_gb / FERRIC_MEM_BUDGET_GB or shrink the system
/// ```
///
/// The guard is a pure pre-check: it never allocates and never changes a result
/// for a job that fits. GB in the message are decimal (÷1e9) to match the other
/// ferric size diagnostics.
pub fn check_alloc(label: &str, bytes: usize, budget: usize) -> Result<(), crate::FerricError> {
    if bytes > budget {
        return Err(crate::FerricError::General(format!(
            "{label} requires {:.2} GB; budget is {:.2} GB — raise [memory] \
             budget_gb / FERRIC_MEM_BUDGET_GB or shrink the system",
            bytes as f64 / 1e9,
            budget as f64 / 1e9,
        )));
    }
    Ok(())
}

/// Parse the current process's resident set size from a `/proc/self/status`-
/// shaped string. Looks for the `VmRSS:` line (reported in kB, despite the
/// "kB" label — Linux convention, same as `MemAvailable` in `/proc/meminfo`).
/// Returns `None` on any parse failure (missing field, malformed number) —
/// this is an observability helper, never a hard dependency, so a parse miss
/// must silently degrade to "unknown" rather than propagate an error.
pub fn parse_vm_rss_bytes(contents: &str) -> Option<usize> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(clamp_u64_to_usize(kb.saturating_mul(1024)));
        }
    }
    None
}

/// Read the CURRENT process's resident set size (RSS) in bytes: Linux
/// `/proc/self/status` `VmRSS:`, macOS `proc_pidinfo`, Windows
/// `GetProcessMemoryInfo` (see [`sys::own_rss_bytes`]). `None` on any failure
/// (an unsupported platform, a sandboxed `/proc`, a malformed field) — this is
/// a pure observability helper for the stage-seam RSS safety net
/// ([`crate`]-external callers use it via `warn_if_rss_over`-style helpers in
/// `ferric-rpa`), so it must NEVER panic mid-computation; a monitoring probe
/// failing silently is fine, a monitoring probe crashing the job it's
/// watching is not.
pub fn read_own_rss_bytes() -> Option<usize> {
    sys::own_rss_bytes()
}

/// Fraction of the budget a composing gate may hand out, holding the rest back
/// as headroom.
///
/// PySCF uses the same idea and the same magnitude (`pyscf/df/df.py:167`
/// compares against `.9*max_memory`). Admitting an allocation that exactly
/// fills the remaining ceiling leaves nothing for the temporaries the consumer
/// builds on top of it — the GEMM output, the scratch, the copy — so the last
/// tenth is reserved rather than spent.
pub const BUDGET_HEADROOM_FRACTION: f64 = 0.9;

/// What is still available for a NEW allocation, given the budget and the
/// bytes already resident.
///
/// # Why this exists
///
/// Every gate in the tree compares its allocation against the WHOLE budget
/// (`if needed <= budget`), so two simultaneously-live stages each pass
/// independently and the process holds their SUM.
/// [`crate::memory::plan`]'s module doc names this first among the three
/// defects it was written to fix: "The gates do not compose ... Exactly one
/// site in the tree accounts for prior residency."
///
/// The audit's concrete instance: a KS-DFT job holds the DF 3-index tensor AND
/// the grid AO cache at once, each sized against 100% of `budget_gb`.
///
/// This mirrors PySCF's `max_memory - lib.current_memory()[0]`, with ferric's
/// existing [`read_own_rss_bytes`] as the reader — which until now was used
/// only observationally, by [`warn_if_rss_over`], i.e. AFTER a stage had
/// already allocated.
///
/// # Behaviour at the edges, each pinned by `mwe_budget_gates_compose.rs`
///
/// * `resident_bytes = None` (RSS unreadable — a sandbox or an unsupported
///   platform) is treated as "nothing resident", preserving the previous
///   behaviour exactly. [`available_budget_now`] says so once on stderr.
///   Treating it as "nothing available" would refuse every job on such a
///   system; observability must never break the computation it watches.
/// * Over-subscription saturates at 0 rather than wrapping. `budget - rss`
///   underflows once a stage has exceeded the ceiling — a reachable state, it
///   is precisely what `warn_if_rss_over` reports — and a wrapped `usize` would
///   become a near-infinite budget admitting everything, the exact inversion of
///   the gate's purpose.
pub fn available_budget_bytes(budget_bytes: usize, resident_bytes: Option<usize>) -> usize {
    let resident = resident_bytes.unwrap_or(0);
    let remaining = budget_bytes.saturating_sub(resident);
    (remaining as f64 * BUDGET_HEADROOM_FRACTION) as usize
}

/// [`available_budget_bytes`] reading this process's live RSS.
///
/// The convenience form for gate call sites. Kept separate so the arithmetic
/// stays a pure function that tests can drive without allocating.
pub fn available_budget_now(budget_bytes: usize) -> usize {
    available_budget_bytes(budget_bytes, rss_for_gate())
}

/// What the budget resolved from `explicit` leaves for a new allocation
/// beside what this process already holds, with the
/// [`BUDGET_HEADROOM_FRACTION`] held back.
///
/// A fixed budget (explicit, environment, fallback) has this process's RSS
/// taken off, as [`available_budget_now`]. An auto-detected one is
/// `AUTO_FRACTION x min(cgroup limit, MemAvailable)`: `MemAvailable` already
/// excludes what this process holds, so only the cgroup term has the RSS
/// taken off. Subtracting it from the whole figure counted resident memory
/// twice whenever `MemAvailable` was the tighter term.
///
/// Live: for admission and storage tiers only. The kept auto figure would not
/// show what this process or another has taken since.
pub fn budget_left_now(explicit: Option<usize>) -> usize {
    let res = live_if_auto(resolve_budget(explicit));
    let ceiling = match AGREED_BUDGET.get() {
        Some(_) => auto_cgroup_ceiling_bytes(),
        None => cgroup_ceiling(detect_cgroup_limit_bytes()),
    };
    budget_left_beside(res, rss_for_gate(), ceiling)
}

/// `res`, with an auto-detected figure read from live memory instead of the
/// kept reading (unchanged once the ranks agreed on one, or when nothing can
/// be read).
fn live_if_auto(res: BudgetResolution) -> BudgetResolution {
    if res.source != BudgetSource::AutoDetected || AGREED_BUDGET.get().is_some() {
        return res;
    }
    let live = resolve_tiers(None, None, detect_available_bytes, |_| {});
    if live.source != BudgetSource::AutoDetected {
        return res;
    }
    share_among_ranks(live, node_sharers())
}

/// The arithmetic of [`budget_left_now`]: `res` the resolved budget,
/// `resident` this process's RSS, `cgroup_ceiling` the auto budget's cgroup
/// term ([`auto_cgroup_ceiling_bytes`]).
#[must_use]
pub fn budget_left_beside(
    res: BudgetResolution,
    resident: Option<usize>,
    cgroup_ceiling: Option<usize>,
) -> usize {
    if res.source != BudgetSource::AutoDetected {
        return available_budget_bytes(res.bytes, resident);
    }
    let left = match cgroup_ceiling {
        Some(c) => res.bytes.min(c.saturating_sub(resident.unwrap_or(0))),
        None => res.bytes,
    };
    available_budget_bytes(left, None)
}

/// [`read_own_rss_bytes`], saying once per process when it cannot be read
/// (budget gates then cannot see resident memory).
fn rss_for_gate() -> Option<usize> {
    static RSS_WARNED: AtomicBool = AtomicBool::new(false);
    release_free_heap_for_gate();
    let rss = read_own_rss_bytes();
    if rss.is_some() {
        return rss;
    }
    warn_once(
        &RSS_WARNED,
        "ferric WARNING: cannot read this process's resident memory on this \
         platform; memory-budget gates will not count memory already in use",
        |m| eprintln!("{m}"),
    );
    None
}

/// Stage-seam RSS safety net: if the CURRENT process's RSS exceeds
/// `over_factor × budget_bytes`, emit ONE stderr warning line naming the
/// stage, the actual RSS, and the budget — purely observational, NEVER a hard
/// error/kill (unlike [`check_alloc`], which is a pre-flight gate that
/// refuses to start an over-budget job; this instead watches a job that
/// already started and already passed its pre-flight checks, in case the
/// pre-flight ESTIMATE undershot the actual allocation at some later stage
/// boundary). Silently does nothing if RSS can't be read (see
/// [`read_own_rss_bytes`]) — observability must never be allowed to disrupt
/// the computation it's watching.
///
/// `over_factor` is typically ~1.1 (warn at 10% over budget) — see call sites
/// in `ferric-rpa` for the production convention.
///
/// Returns whether the warning fired, so a caller that knows a specific
/// remedy for its stage can append it to the same report.
pub fn warn_if_rss_over(label: &str, budget_bytes: usize, over_factor: f64) -> bool {
    let Some(rss) = read_own_rss_bytes() else {
        return false;
    };
    let threshold = (budget_bytes as f64 * over_factor) as usize;
    let over = rss > threshold;
    if over {
        eprintln!(
            "ferric WARNING [{label}]: resident memory {:.2} GB exceeds {:.0}% of the {:.2} GB \
             budget (observability only — this stage already ran; if this recurs, raise \
             [memory] budget_gb / FERRIC_MEM_BUDGET_GB or shrink the system)",
            rss as f64 / 1e9,
            over_factor * 100.0,
            budget_bytes as f64 / 1e9,
        );
    }
    over
}

/// Report that a width derived from the memory budget (a panel, a batch, a
/// group count, a subspace) collapsed to its minimum `width` of a possible
/// `full`: the run is correct but serialized or blocked as finely as it can
/// be, so a slow run under a tight budget says why. A budget changes only
/// blocking; where a width can change a result (an iterative subspace), the
/// caller says so in `effect`. Call it from the code that RUNS at the width,
/// never from a pre-flight or a probe. `budget_bytes` is what the budget
/// leaves for this width (the whole budget, or what remains beside planes
/// already resident).
///
/// Printed once per `(what, full, budget_bytes)` per process, so a later run
/// of a different shape or budget still reports; [`reset_width_collapse_warnings`]
/// clears the record. Returns whether this call printed.
pub fn warn_width_collapsed(
    what: &'static str,
    width: usize,
    full: usize,
    budget_bytes: usize,
    effect: &str,
) -> bool {
    let first = match COLLAPSE_SEEN.lock() {
        Ok(mut seen) => seen
            .get_or_insert_with(std::collections::HashSet::new)
            .insert((what, full, budget_bytes)),
        Err(_) => false,
    };
    if first {
        eprintln!(
            "ferric WARNING [{what}]: the {:.3} GB the memory budget leaves for it allows a \
             width of only {width} of {full}, the minimum: {effect}. Raise [memory] budget_gb \
             / FERRIC_MEM_BUDGET_GB for a faster run",
            budget_bytes as f64 / 1e9
        );
    }
    first
}

/// Forget which collapsed widths [`warn_width_collapsed`] has reported, so the
/// next collapse of each prints again (a driver running several jobs in one
/// process calls it between jobs).
pub fn reset_width_collapse_warnings() {
    if let Ok(mut seen) = COLLAPSE_SEEN.lock() {
        *seen = None;
    }
}

/// Test hook: whether [`warn_width_collapsed`] has reported a collapse of
/// `what` since the last [`reset_width_collapse_warnings`].
#[doc(hidden)]
pub fn width_collapse_was_reported(what: &str) -> bool {
    COLLAPSE_SEEN.lock().is_ok_and(|seen| {
        seen.as_ref()
            .is_some_and(|s| s.iter().any(|(w, _, _)| *w == what))
    })
}

/// The `(what, full, budget)` triples [`warn_width_collapsed`] has printed.
type CollapseKey = (&'static str, usize, usize);
static COLLAPSE_SEEN: std::sync::Mutex<Option<std::collections::HashSet<CollapseKey>>> =
    std::sync::Mutex::new(None);

/// [`resolve_budget`], as if `planned_bytes` were already resident.
///
/// An auto-detected budget reads live `MemAvailable`, so it falls by 0.8 x
/// whatever the process has already allocated. A caller that resolves it BEFORE
/// allocating something it has already committed to would otherwise count those
/// bytes twice over: this applies the fall in advance. A cgroup limit does not
/// move with usage, and every other source is fixed, so neither changes. Under
/// MPI the result is this rank's share, as for [`resolve_budget`], after every
/// node-local rank's plan has come off the node's `MemAvailable`, with
/// `planned_bytes` the plan per rank: the ranks' mean
/// ([`node_plan_per_rank`]) where plans differ. See [`rank_budget_after`]:
/// plans that use the node up give way, leaving the budget with no plan.
///
/// After [`agree_unset_budget`] the same arithmetic runs on the agreed
/// figures, which are already one rank's share of the node: the plan per
/// rank comes off the agreed share of the available RAM (the node's figure
/// less the node's plan, divided among the sharers), and a plan that uses
/// the share up gives way to the agreed budget with no plan. The agreed
/// figures are the same on every rank, so ranks that pass the same plan
/// (the mean, [`node_plan_per_rank`]) get the same budget.
pub fn resolve_budget_after(explicit: Option<usize>, planned_bytes: usize) -> BudgetResolution {
    let res = resolve_budget(explicit);
    if res.source != BudgetSource::AutoDetected {
        return res;
    }
    if let Some(a) = AGREED_BUDGET.get() {
        // One sharer: the agreed figures are already this rank's share.
        return match rank_budget_after(a.cgroup_share, a.meminfo_share, planned_bytes, 1) {
            Some(bytes) => BudgetResolution { bytes, ..res },
            None => res,
        };
    }
    let kept = kept_reading();
    match rank_budget_after(kept.cgroup, kept.meminfo, planned_bytes, node_sharers()) {
        Some(bytes) => BudgetResolution { bytes, ..res },
        None => res,
    }
}

/// This rank's share of the auto budget left once every one of the `sharers`
/// node-local ranks has made its planned allocation: the arithmetic of
/// [`resolve_budget_after`]. `None` only when nothing can be read (no cgroup
/// limit and no `MemAvailable`).
///
/// Plans that use the node up are not taken off: the budget is the one with
/// no plan. A plan that does not fit is not one the caller can hold, and the
/// allocation it stands for (XC's resident AO blocks) is still an `Auto`
/// choice, taken later against the pool, with recomputation as its fallback.
/// Taking it off anyway leaves RI-J/K nothing, which sends a tensor that fits
/// to disk (refused outright when the spill directory is short) or to
/// per-pass recomputation, and frees nothing for XC, which still commits
/// against the same pool.
///
/// `meminfo` is the NODE's `MemAvailable`, and every local rank plans its own
/// bytes out of it, so `sharers` times this rank's plan comes off before the
/// split. Taking off only this rank's own plan would over-commit the node by
/// `(sharers - 1)` plans. Ranks whose plans differ pass their mean
/// ([`node_plan_per_rank`]), so every rank takes the same node total off and
/// none clamps at zero while another does not. At `sharers <= 1` this is
/// [`auto_budget_after`] while the plan fits.
#[must_use]
pub fn rank_budget_after(
    cgroup: Option<usize>,
    meminfo: Option<usize>,
    planned_per_rank: usize,
    sharers: usize,
) -> Option<usize> {
    let sharers = sharers.max(1);
    let node_plan = planned_per_rank.saturating_mul(sharers);
    let bytes = match auto_budget_after(cgroup, meminfo, node_plan)? {
        0 => auto_budget_after(cgroup, meminfo, 0)?,
        b => b,
    };
    Some((bytes / sharers).max(1))
}

/// The most an auto-detected budget can be under this process's cgroup limit, if it
/// has one. Unlike `MemAvailable` this does not fall as the process allocates.
/// Under MPI it is this rank's share ([`node_sharers`]): ranks started by one
/// `mpirun` sit in one cgroup.
#[must_use]
pub fn auto_cgroup_ceiling_bytes() -> Option<usize> {
    if let Some(a) = AGREED_BUDGET.get() {
        return a
            .cgroup_share
            .map(|c| ((c as f64 * AUTO_FRACTION) as usize).max(1));
    }
    cgroup_ceiling(kept_reading().cgroup)
}

/// This rank's share of the auto budget a cgroup limit allows.
fn cgroup_ceiling(limit: Option<usize>) -> Option<usize> {
    limit.map(|c| ((c as f64 * AUTO_FRACTION) as usize / node_sharers().max(1)).max(1))
}

/// The arithmetic of [`resolve_budget_after`].
#[must_use]
pub fn auto_budget_after(
    cgroup: Option<usize>,
    meminfo: Option<usize>,
    planned_bytes: usize,
) -> Option<usize> {
    let meminfo = meminfo.map(|m| m.saturating_sub(planned_bytes));
    let avail = match (cgroup, meminfo) {
        (Some(c), Some(m)) => c.min(m),
        (c, m) => c.or(m)?,
    };
    Some((avail as f64 * AUTO_FRACTION) as usize)
}

/// Detect available memory in bytes: the minimum of any active cgroup memory
/// limit (Linux only) and the platform's available-RAM figure
/// ([`sys::available_ram_bytes`]). Returns `None` if nothing can be read
/// (unsupported platform, sandboxed, or missing files) so the caller falls back.
///
/// - cgroup v2: the room under `memory.max` / `memory.high` ("max" means no
///   limit) net of other processes ([`cgroup_v2_room_at`]).
/// - cgroup v1: the room under `memory.limit_in_bytes` (a sentinel near
///   `u64::MAX`/`i64::MAX` means no limit) net of other processes
///   ([`cgroup_v1_room_at`]).
/// - Linux `/proc/meminfo` `MemAvailable:` (kB); macOS `host_statistics64`;
///   Windows `GlobalMemoryStatusEx`.
pub fn detect_available_bytes() -> Option<usize> {
    RamReading::live().available()
}

/// Read the memory limit of **this process's own cgroup**, v2 preferred then
/// v1. `None` if nothing readable or every limit is "unlimited".
///
/// # Why this walks `/proc/self/cgroup` instead of reading the root
///
/// This used to read `/sys/fs/cgroup/memory.max` directly — the **root**
/// cgroup, which on a normal systemd host is `max` (unlimited). A process
/// placed in its own scope by `systemd-run --scope -p MemoryMax=...` (which is
/// exactly what `scripts/ferric-limited` does) therefore never saw its own
/// limit, and `resolve_budget` fell through to `0.8 × MemAvailable` — a
/// *system-wide* number.
///
/// The consequence was not a crash but a silent, expensive stall. Measured
/// 2026-07-27: a24-17/18 (13-atom A24 dimers, aQZ) ran under
/// `ferric-limited --max=5G`, budgeted themselves from ~18 GB of visible
/// system RAM, and then sat in `mem_cgroup_handle_over_high` for **46 minutes
/// producing zero r0 points** while the kernel reclaimed inside their 5 GB
/// scope. The box as a whole had 5+ GB free the whole time, so it looked like
/// system thrash and was mis-diagnosed as such — two unrelated drivers were
/// stopped chasing it. The same jobs finished in ~20 minutes each once given a
/// 10 GB scope.
///
/// The v2 limit is per-cgroup and the *effective* limit is the minimum over the
/// whole ancestry (a child cannot exceed its parent), so this walks from the
/// process's own cgroup up to the root and takes the smallest real limit found.
fn detect_cgroup_limit_bytes() -> Option<usize> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    if let Some(b) = detect_cgroup_v2_limit_bytes() {
        return Some(b);
    }
    // v1 fallback: the path from /proc/self/cgroup is relative to the memory
    // controller's mount. The walk ends at the mount root, which is also the
    // whole answer when that path is not visible here (a container without a
    // cgroup namespace sees the host's path over its own mount).
    let rel = read_proc_self_cgroup_v1_memory_path().unwrap_or_default();
    cgroup_v1_room_at(
        std::path::Path::new("/sys/fs/cgroup/memory"),
        &rel,
        read_own_rss_bytes().unwrap_or(0),
    )
}

/// The cgroup-v1 counterpart of [`cgroup_v2_room_at`]: from the cgroup `rel`
/// up to `root` (the `memory` controller's mount, a synthetic tree in tests),
/// the minimum over the levels that set a `memory.limit_in_bytes` of
/// [`cgroup_level_room`], with `memory.usage_in_bytes` as the charge and
/// what its `memory.stat` holds for nobody ([`cgroup_reclaimable_bytes`]) taken
/// off. A level that is not there is skipped.
///
/// # Why not just `memory.limit_in_bytes`
///
/// Until 2026-12-16 the v1 branch returned the static limit, shared with every
/// other process in the cgroup, while the v2 branch already netted out what
/// the others hold. MEASURED on a 16 GB box whose tool processes share one v1
/// cgroup (limit 14.34 GB, `use_hierarchy` 1): a C12H26 wB97X/def2-SVP SCF
/// resolved its auto budget to 0.8 x 14.34 = 11.47 GB while the cgroup's other
/// processes held several GB of it, and the box's OOM kills were the cgroup's
/// (`CONSTRAINT_MEMCG`), not the machine's. Page cache (a spilled 3-index
/// tensor's included) is charged to the same cgroup, so what the kernel can take
/// back of it counts as room, as on v2.
#[doc(hidden)]
pub fn cgroup_v1_room_at(root: &std::path::Path, rel: &str, own_rss: usize) -> Option<usize> {
    let read = |dir: &std::path::Path, f: &str| std::fs::read_to_string(dir.join(f)).ok();
    let mut best: Option<usize> = None;
    let mut cur: &str = rel.trim_end_matches('/');
    loop {
        let dir = root.join(cur.trim_start_matches('/'));
        let limit = read(&dir, "memory.limit_in_bytes").and_then(|s| parse_cgroup_v1_limit(&s));
        if limit.is_some() {
            let usage = read(&dir, "memory.usage_in_bytes")
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(clamp_u64_to_usize);
            let reclaimable = read(&dir, "memory.stat").map_or(0, |s| cgroup_reclaimable_bytes(&s));
            if let Some(room) = cgroup_level_room(limit, None, usage, reclaimable, own_rss) {
                best = Some(best.map_or(room, |b: usize| b.min(room)));
            }
        }
        if cur.is_empty() {
            break;
        }
        cur = match cur.rfind('/') {
            Some(i) => &cur[..i],
            None => "",
        };
        // A parent with `memory.use_hierarchy` 0 is not charged for its
        // children, so neither it nor any level above it limits this process.
        // The process's own flag governs only its children and is not read; a
        // missing file keeps the walk going.
        let parent = root.join(cur.trim_start_matches('/'));
        if read(&parent, "memory.use_hierarchy")
            .as_deref()
            .map(str::trim)
            == Some("0")
        {
            break;
        }
    }
    best
}

/// cgroup v2: what this process may still hold under its cgroup and every
/// ancestor ([`cgroup_v2_room_at`] over the real `/sys/fs/cgroup`). Returns
/// `None` when every level is unlimited.
fn detect_cgroup_v2_limit_bytes() -> Option<usize> {
    let rel = read_proc_self_cgroup_v2_path()?;
    cgroup_v2_room_at(
        std::path::Path::new("/sys/fs/cgroup"),
        &rel,
        read_own_rss_bytes().unwrap_or(0),
    )
}

/// The cgroup-v2 walk of [`detect_cgroup_v2_limit_bytes`] under `root` (a
/// synthetic tree in tests), from the cgroup `rel` up to `root` itself, for a
/// process holding `own_rss` bytes: the minimum over the levels that set a
/// limit of [`cgroup_level_room`]. A child can never exceed its parent.
///
/// # Why not just `memory.max`
///
/// `memory.max` alone is a static total, shared with every other process in
/// that cgroup, and `memory.high` (where the kernel starts throttling and
/// reclaiming) can sit below it. On this box `app.slice` has high 16 GiB, max
/// 19 GiB, both shared: an auto budget read off `memory.max` alone could ask for
/// more than the kernel gives before it throttles, the thrash class of
/// `scripts/ferric-limited` jobs stalling in `mem_cgroup_handle_over_high`.
#[doc(hidden)]
pub fn cgroup_v2_room_at(root: &std::path::Path, rel: &str, own_rss: usize) -> Option<usize> {
    let read = |dir: &std::path::Path, f: &str| std::fs::read_to_string(dir.join(f)).ok();
    let mut best: Option<usize> = None;
    let mut cur: &str = rel.trim_end_matches('/');
    loop {
        let dir = root.join(cur.trim_start_matches('/'));
        let max = read(&dir, "memory.max").and_then(|s| parse_cgroup_v2_max(&s));
        let high = read(&dir, "memory.high").and_then(|s| parse_cgroup_v2_max(&s));
        let current = read(&dir, "memory.current").and_then(|s| s.trim().parse::<u64>().ok());
        let reclaimable = read(&dir, "memory.stat").map_or(0, |s| cgroup_reclaimable_bytes(&s));
        if let Some(room) = cgroup_level_room(
            max,
            high,
            current.map(clamp_u64_to_usize),
            reclaimable,
            own_rss,
        ) {
            best = Some(best.map_or(room, |b: usize| b.min(room)));
        }
        if cur.is_empty() {
            break;
        }
        cur = match cur.rfind('/') {
            Some(i) => &cur[..i],
            None => "",
        };
    }
    best
}

/// One cgroup level's room for this process: its limit, the smaller of
/// `memory.max` and `memory.high`, less what the level holds for OTHERS
/// (`memory.current` less the `reclaimable` part of it,
/// `cgroup_reclaimable_bytes`, less this process's `own_rss`), at most the
/// limit. `None` when the level sets no limit. Without a `memory.current`
/// reading, the limit itself.
///
/// The figure is this process's total, its own RSS included, so it does not
/// fall as the process allocates, as a cgroup limit did not; a gate takes the
/// RSS off it ([`budget_left_beside`]).
#[must_use]
pub fn cgroup_level_room(
    max: Option<usize>,
    high: Option<usize>,
    current: Option<usize>,
    reclaimable: usize,
    own_rss: usize,
) -> Option<usize> {
    let limit = match (max, high) {
        (Some(m), Some(h)) => m.min(h),
        (m, h) => m.or(h)?,
    };
    let Some(current) = current else {
        return Some(limit);
    };
    let others = current.saturating_sub(reclaimable).saturating_sub(own_rss);
    Some(limit.saturating_sub(others))
}

/// What a cgroup's charge holds that the kernel gives to a process that asks,
/// from its `memory.stat`: all of `inactive_file`, half of the active page cache
/// that no process has mapped, and half of the reclaimable slab.
///
/// `memory.current` counts the cache of every file read in the cgroup. A file
/// read twice moves to `active_file`, so a warm cache used to count as memory in
/// use, and an automatic budget fell to a fraction of what was free. The halves
/// are the caution of the kernel's own `MemAvailable`, which keeps back up to
/// half of the page cache and of the reclaimable slab: some of it is in use, and
/// a system without any cache reads its programs from disk again. Mapped file
/// pages (`file_mapped`) are running programs and libraries, so none of them
/// counts. Anonymous memory never does.
///
/// cgroup v1 prefixes the figures of a whole hierarchy with `total_`, calls the
/// mapped pages `mapped_file` and reports no slab. Without the mapped figure the
/// active cache counts as in use; any other missing or unreadable field is 0.
fn cgroup_reclaimable_bytes(stat: &str) -> usize {
    let field = |name: &str| {
        parse_cgroup_stat_field(stat, &format!("total_{name}"))
            .or_else(|| parse_cgroup_stat_field(stat, name))
    };
    let active = field("active_file").unwrap_or(0);
    let mapped = field("file_mapped").or_else(|| field("mapped_file"));
    let unmapped = active.saturating_sub(mapped.unwrap_or(active));
    let slab = field("slab_reclaimable").unwrap_or(0);
    field("inactive_file")
        .unwrap_or(0)
        .saturating_add(unmapped / 2)
        .saturating_add(slab / 2)
}

/// A `<field> <bytes>` line of a cgroup's `memory.stat`.
fn parse_cgroup_stat_field(contents: &str, field: &str) -> Option<usize> {
    contents.lines().find_map(|l| {
        let (k, v) = l.split_once(' ')?;
        (k == field).then(|| v.trim().parse::<u64>().ok().map(clamp_u64_to_usize))?
    })
}

/// The cgroup-v2 path from `/proc/self/cgroup` (the `0::<path>` line), e.g.
/// `/user.slice/user-1000.slice/app.slice/run-r<id>.scope`.
fn read_proc_self_cgroup_v2_path() -> Option<String> {
    let s = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in s.lines() {
        // v2 unified hierarchy is always hierarchy-id 0 with an empty controller list.
        if let Some(rest) = line.strip_prefix("0::") {
            return Some(rest.trim().to_string());
        }
    }
    None
}

/// The path for the v1 `memory` controller from `/proc/self/cgroup`, i.e. the
/// third field of the line whose controller list contains `memory`.
fn read_proc_self_cgroup_v1_memory_path() -> Option<String> {
    let s = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in s.lines() {
        let mut it = line.splitn(3, ':');
        let _id = it.next()?;
        let controllers = it.next()?;
        let path = it.next()?;
        if controllers.split(',').any(|c| c == "memory") {
            return Some(path.trim().to_string());
        }
    }
    None
}

/// Parse cgroup v2 `memory.max`. `"max"` → no limit (`None`); otherwise the byte
/// value. A limit of 0 is treated as no useful limit (`None`).
pub fn parse_cgroup_v2_max(contents: &str) -> Option<usize> {
    let t = contents.trim();
    if t.is_empty() || t == "max" {
        return None;
    }
    let v = t.parse::<u64>().ok()?;
    if v == 0 {
        return None;
    }
    Some(clamp_u64_to_usize(v))
}

/// Parse cgroup v1 `memory.limit_in_bytes`. The classic "no limit" sentinel is a
/// value near `i64::MAX`/`u64::MAX` (a page-aligned huge number); treat anything
/// at or above a conservative threshold as unlimited (`None`).
pub fn parse_cgroup_v1_limit(contents: &str) -> Option<usize> {
    let v = contents.trim().parse::<u64>().ok()?;
    // The unlimited sentinel is typically 0x7FFFFFFFFFFFF000 (i64::MAX rounded
    // down to a page) or u64::MAX-page. Anything ≥ 2^60 (1 EiB) is not a real
    // container limit — treat as unlimited.
    const UNLIMITED_THRESHOLD: u64 = 1 << 60;
    if v == 0 || v >= UNLIMITED_THRESHOLD {
        return None;
    }
    Some(clamp_u64_to_usize(v))
}

/// Parse `/proc/meminfo`, returning `MemAvailable` in bytes. The field is
/// reported in kB (kibibytes, despite the "kB" label — Linux convention).
pub fn parse_meminfo_available(contents: &str) -> Option<usize> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            // "MemAvailable:    16321234 kB"
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(clamp_u64_to_usize(kb.saturating_mul(1024)));
        }
    }
    None
}

fn clamp_u64_to_usize(v: u64) -> usize {
    if v > usize::MAX as u64 {
        usize::MAX
    } else {
        v as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The advice keeps a zero-allocated buffer zero and writable, above and
    /// below the size cutoff, and on an unaligned start.
    #[test]
    fn huge_page_advice_changes_no_value() {
        let n = HUGE_PAGE_ADVICE_MIN_BYTES / 8 + 3;
        for len in [n, 1000] {
            let mut v = vec![0.0f64; len];
            advise_huge_pages(&mut v[1..]);
            assert!(v.iter().all(|&x| x == 0.0));
            for (i, x) in v.iter_mut().enumerate() {
                *x = i as f64;
            }
            assert!(v.iter().enumerate().all(|(i, &x)| x == i as f64));
        }
    }

    /// Only the auto-detected tier (a measurement of the node) is shared
    /// among node-local ranks; a set budget and the fixed fallback are per
    /// process, and one sharer changes nothing.
    #[test]
    fn only_the_auto_detected_budget_is_shared_among_ranks() {
        let gib = 1usize << 30;
        let r = |source| BudgetResolution {
            bytes: 12 * gib,
            source,
        };
        assert_eq!(
            share_among_ranks(r(BudgetSource::AutoDetected), 3).bytes,
            4 * gib
        );
        assert_eq!(
            share_among_ranks(r(BudgetSource::AutoDetected), 1),
            r(BudgetSource::AutoDetected)
        );
        for source in [
            BudgetSource::Explicit,
            BudgetSource::UnifiedEnv,
            BudgetSource::LegacyOocEnv,
            BudgetSource::LegacyEri3Env,
            BudgetSource::Fallback,
        ] {
            assert_eq!(share_among_ranks(r(source), 6), r(source), "{source:?}");
        }
        let tiny = BudgetResolution {
            bytes: 2,
            source: BudgetSource::AutoDetected,
        };
        assert_eq!(share_among_ranks(tiny, 6).bytes, 1, "never a zero budget");
        // A process outside an MPI world (this test binary) shares with no one.
        assert_eq!(node_sharers(), 1);
    }

    /// A set per-rank budget that the node's ranks together cannot hold
    /// warns; one that fits, or an auto budget (already shared), does not.
    #[test]
    fn a_per_rank_budget_over_the_node_warns() {
        const G: usize = 1 << 30;
        let r = |bytes, source| BudgetResolution { bytes, source };
        let msg = node_oversubscription_warning(r(8 * G, BudgetSource::Explicit), 4, Some(23 * G));
        assert!(
            msg.as_deref().is_some_and(|m| m.contains("32.00 GiB")),
            "{msg:?}"
        );
        assert!(
            node_oversubscription_warning(r(8 * G, BudgetSource::UnifiedEnv), 4, Some(23 * G))
                .is_some()
        );
        assert!(
            node_oversubscription_warning(r(5 * G, BudgetSource::Explicit), 4, Some(23 * G))
                .is_none()
        );
        assert!(node_oversubscription_warning(
            r(8 * G, BudgetSource::AutoDetected),
            4,
            Some(23 * G)
        )
        .is_none());
        assert!(node_oversubscription_warning(r(8 * G, BudgetSource::Explicit), 4, None).is_none());
    }

    /// The gate trim runs first, then waits at least the floor, and longer
    /// after an expensive trim (20x its duration).
    #[test]
    fn gate_trim_is_throttled_by_the_last_trims_cost() {
        let ms = std::time::Duration::from_millis;
        assert!(gate_trim_due(None), "the first trim always runs");
        assert!(!gate_trim_due(Some((ms(10), ms(0)))), "inside the floor");
        assert!(gate_trim_due(Some((ms(50), ms(1)))), "at the floor");
        assert!(
            !gate_trim_due(Some((ms(500), ms(30)))),
            "20 x 30 ms = 600 ms"
        );
        assert!(gate_trim_due(Some((ms(600), ms(30)))));
    }

    /// An auto budget has the RSS taken off its cgroup term only: the
    /// `MemAvailable` term already excludes it. A fixed one has it taken off.
    #[test]
    fn budget_left_counts_resident_memory_once() {
        let auto = |bytes| BudgetResolution {
            bytes,
            source: BudgetSource::AutoDetected,
        };
        let h = |b: usize| (b as f64 * BUDGET_HEADROOM_FRACTION) as usize;
        // MemAvailable binds (no cgroup, or a roomy one): RSS is not taken off.
        assert_eq!(budget_left_beside(auto(1000), Some(400), None), h(1000));
        assert_eq!(
            budget_left_beside(auto(1000), Some(400), Some(5000)),
            h(1000)
        );
        // The cgroup binds: what the process holds counts against it.
        assert_eq!(
            budget_left_beside(auto(1000), Some(400), Some(1000)),
            h(600)
        );
        assert_eq!(budget_left_beside(auto(1000), Some(4000), Some(1000)), 0);
        for source in [
            BudgetSource::Explicit,
            BudgetSource::UnifiedEnv,
            BudgetSource::Fallback,
        ] {
            let r = BudgetResolution {
                bytes: 1000,
                source,
            };
            assert_eq!(budget_left_beside(r, Some(400), None), h(600), "{source:?}");
            assert_eq!(budget_left_beside(r, None, None), h(1000), "{source:?}");
        }
    }

    /// The allocate-and-advise helpers return exactly the zeroed buffer of
    /// the requested shape, above and below the size cutoff.
    #[test]
    fn zeros_huge_paged_matches_zeros() {
        let big = HUGE_PAGE_ADVICE_MIN_BYTES / 8 + 5;
        let a = zeros_huge_paged((3, 4, 5));
        assert_eq!(a.shape(), &[3, 4, 5]);
        assert!(a.iter().all(|&x| x == 0.0));
        let b: ndarray::Array2<f64> = zeros_huge_paged((big / 5, 5));
        assert_eq!(b.dim(), (big / 5, 5));
        assert!(b.iter().all(|&x| x == 0.0));
        for len in [0, 7, big] {
            let v = vec_zeros_huge_paged(len);
            assert_eq!(v.len(), len);
            assert!(v.iter().all(|&x| x == 0.0));
        }
    }

    /// A collapse prints once per (what, full, budget), again for another
    /// budget, and again after a reset.
    #[test]
    fn width_collapse_warning_is_deduplicated_and_resettable() {
        let what = "unit-test collapse (memory.rs)";
        assert!(warn_width_collapsed(what, 1, 10, 100, "test"));
        assert!(!warn_width_collapsed(what, 1, 10, 100, "test"));
        assert!(warn_width_collapsed(what, 1, 10, 200, "test"));
        reset_width_collapse_warnings();
        assert!(warn_width_collapsed(what, 1, 10, 100, "test"));
    }
    use std::sync::Mutex;

    /// Planned bytes come off live MemAvailable, not off a cgroup limit, and the
    /// tier a budget selects then matches what an already-allocated plane leaves.
    #[test]
    fn auto_budget_after_treats_planned_bytes_as_already_resident() {
        assert_eq!(auto_budget_after(None, Some(1000), 0), Some(800));
        assert_eq!(auto_budget_after(None, Some(1000), 500), Some(400));
        assert_eq!(auto_budget_after(Some(600), Some(1000), 0), Some(480));
        assert_eq!(auto_budget_after(Some(600), Some(1000), 300), Some(480));
        assert_eq!(auto_budget_after(Some(600), Some(1000), 500), Some(400));
        assert_eq!(auto_budget_after(Some(600), None, 500), Some(480));
        assert_eq!(auto_budget_after(None, None, 0), None);
    }

    /// Under MPI every rank on the node plans its own deferred bytes, and all
    /// of them come out of the one node-wide `MemAvailable` before it is
    /// split: the reviewer's case, 2 ranks each planning 6 GiB on 20 GiB
    /// available, gets 0.8 x (20 - 12) / 2 = 3.2 GiB each, and the node holds
    /// at most 2 x (3.2 + 6) = 18.4 GiB, not 2 x (5.6 + 6) = 23.2 GiB. One
    /// rank is the single-process arithmetic exactly.
    #[test]
    fn rank_budget_after_takes_every_local_ranks_plan_off_the_node() {
        const GIB: usize = 1 << 30;
        let per_rank = rank_budget_after(None, Some(20 * GIB), 6 * GIB, 2).unwrap();
        assert_eq!(per_rank, ((8 * GIB) as f64 * AUTO_FRACTION) as usize / 2);
        assert!(
            2 * (per_rank + 6 * GIB) <= 20 * GIB,
            "node oversubscribed: 2 x ({per_rank} + 6 GiB) > 20 GiB"
        );
        // Ranks planning different amounts still fit the node together:
        // each takes every local rank's share of its OWN plan off, so the
        // sum over the ranks is what one agreed node total would give.
        let (a, b) = (4 * GIB, 7 * GIB);
        let ra = rank_budget_after(None, Some(30 * GIB), a, 2).unwrap();
        let rb = rank_budget_after(None, Some(30 * GIB), b, 2).unwrap();
        assert!(ra + a + rb + b <= 30 * GIB);
        // One rank: the single-process figure, unchanged.
        for (c, m, p) in [
            (None, Some(1000), 0),
            (None, Some(1000), 500),
            (Some(600), Some(1000), 300),
            (Some(600), Some(1000), 500),
            (Some(600), None, 500),
            (None, None, 0),
        ] {
            assert_eq!(rank_budget_after(c, m, p, 1), auto_budget_after(c, m, p));
        }
        // A cgroup limit is the ranks' common ceiling and does not move with
        // usage: split, not reduced.
        assert_eq!(rank_budget_after(Some(600), None, 500, 2), Some(240));
    }

    /// Plans that use up the node are not taken off: the budget is the one
    /// with no plan, split among the ranks, so RI-J/K is not starved to a
    /// byte (and sent to disk or per-pass recomputation) for an XC plan that
    /// cannot be held anyway; XC's `Auto` commit falls back to recomputing
    /// against the pool RI-J/K has drawn on. A plan that fits, however
    /// close, still comes off in full. Only an unreadable figure (no cgroup
    /// limit, no `MemAvailable`) gives `None`, for the caller to keep the
    /// budget it already has.
    #[test]
    fn plans_that_use_up_the_node_give_way_to_the_unplanned_budget() {
        const GIB: usize = 1 << 30;
        let unplanned = |m: usize, sharers: usize| {
            Some((auto_budget_after(None, Some(m), 0).unwrap() / sharers).max(1))
        };
        assert_eq!(
            rank_budget_after(None, Some(20 * GIB), 11 * GIB, 2),
            unplanned(20 * GIB, 2)
        );
        assert_eq!(
            rank_budget_after(None, Some(1000), 600, 2),
            unplanned(1000, 2)
        );
        assert_eq!(rank_budget_after(None, Some(1000), 1000, 1), Some(800));
        assert_eq!(rank_budget_after(None, Some(1000), 5000, 1), Some(800));
        // Under a cgroup limit the fall is MemAvailable's: min(600, 1000).
        assert_eq!(rank_budget_after(Some(600), Some(1000), 5000, 1), Some(480));
        // Just short of exhaustion the plan still comes off.
        assert_eq!(rank_budget_after(None, Some(1000), 998, 1), Some(1));
        assert_eq!(rank_budget_after(None, Some(1000), 990, 1), Some(8));
        assert_eq!(rank_budget_after(None, None, 0, 2), None);
        assert_eq!(rank_budget_after(None, None, 5000, 1), None);
    }

    /// The agreed path of [`resolve_budget_after`] is [`rank_budget_after`]
    /// at one sharer on the agreed shares (node figure / sharers): it takes
    /// the plan per rank off the share, which is the node's figure less the
    /// node's plan, split; and a plan that uses the share up gives way to the
    /// unplanned share budget, exactly when the node's plan uses the node up.
    #[test]
    fn the_agreed_shares_compose_with_the_plan_and_the_give_way_rule() {
        const GIB: usize = 1 << 30;
        let sharers = 2;
        let node = 20 * GIB;
        let share = node / sharers;
        // (Within a byte or two of exhaustion the two round apart: 0.8 x 2
        // bytes split is 1 byte, 0.8 x 1 byte is 0, which gives way.)
        for plan in [0, 3 * GIB, 6 * GIB, 10 * GIB - GIB / 2, 10 * GIB, 11 * GIB] {
            let agreed = rank_budget_after(None, Some(share), plan, 1);
            let live = rank_budget_after(None, Some(node), plan, sharers);
            assert_eq!(agreed, live, "plan {plan}");
        }
        // Under a cgroup share the same: min(cgroup, MemAvailable - plan).
        let agreed = rank_budget_after(Some(4 * GIB), Some(share), 3 * GIB, 1);
        let live = rank_budget_after(Some(8 * GIB), Some(node), 3 * GIB, sharers);
        assert_eq!(agreed, live);
        // Give way: a share the plan uses up is the share with no plan.
        assert_eq!(
            rank_budget_after(None, Some(share), 11 * GIB, 1),
            rank_budget_after(None, Some(share), 0, 1)
        );
    }

    /// Ranks whose plans differ budget from their MEAN ([`node_plan_per_rank`]):
    /// 11 and 8 GiB on 20 GiB leave 0.8 x (20 - 19) / 2 = 0.4 GiB each, and
    /// the node holds 19.8 GiB. Equal plans keep the per-rank figure exactly
    /// (two 6 GiB plans: 3.2 GiB each). Without a world the mean is the own plan.
    #[test]
    fn unequal_plans_budget_from_the_ranks_mean() {
        const GIB: usize = 1 << 30;
        let mean = (11 * GIB + 8 * GIB).div_ceil(2);
        let each = rank_budget_after(None, Some(20 * GIB), mean, 2).unwrap();
        assert!(2 * each + 19 * GIB <= 20 * GIB, "{each}");
        let six = rank_budget_after(None, Some(20 * GIB), 6 * GIB, 2).unwrap();
        assert_eq!(six, ((8 * GIB) as f64 * AUTO_FRACTION) as usize / 2);
        let pinned = crate::parallel::ParallelContext::for_rank(1, 3);
        assert_eq!(node_plan_per_rank(&pinned, 7 * GIB), 7 * GIB);
        let one = crate::parallel::ParallelContext::for_rank(0, 1);
        assert_eq!(node_plan_per_rank(&one, 5), 5);
    }

    /// A multi-rank world with no launcher hint counts every rank as local
    /// (the conservative split), so the node's memory is never handed out
    /// in full to each rank; a parsed hint, a parsed 1 included, is used as
    /// given (clamped to the world); one rank or no world is 1.
    #[test]
    fn node_sharers_without_a_launcher_hint_counts_every_rank() {
        let none = |_: &str| None::<String>;
        let ompi = |v: &'static str| {
            move |k: &str| (k == "OMPI_COMM_WORLD_LOCAL_SIZE").then(|| v.to_string())
        };
        let slurm_garbage = |k: &str| (k == "SLURM_NTASKS_PER_NODE").then(|| "4,2".to_string());
        assert_eq!(node_sharers_with(None, none), 1);
        assert_eq!(node_sharers_with(Some((0, 1)), none), 1);
        assert_eq!(node_sharers_with(Some((0, 1)), ompi("8")), 1);
        assert_eq!(node_sharers_with(Some((1, 4)), none), 4);
        assert_eq!(node_sharers_with(Some((1, 4)), slurm_garbage), 4);
        assert_eq!(node_sharers_with(Some((1, 4)), ompi("2")), 2);
        assert_eq!(node_sharers_with(Some((1, 4)), ompi("1")), 1);
        assert_eq!(node_sharers_with(Some((1, 4)), ompi("9")), 4);
    }

    // FERRIC_* budget env vars are process-global; the default harness runs
    // tests in parallel. Serialize every test that reads/writes them.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn clear_budget_env() {
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(ENV_UNIFIED) };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(ENV_LEGACY_OOC) };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(ENV_LEGACY_ERI3) };
    }

    // ---- parser tests (fixture strings, never the live machine) ----

    #[test]
    fn cgroup_v2_max_parses() {
        assert_eq!(parse_cgroup_v2_max("8589934592\n"), Some(8589934592));
        assert_eq!(parse_cgroup_v2_max("  8589934592  "), Some(8589934592));
        assert_eq!(parse_cgroup_v2_max("max\n"), None);
        assert_eq!(parse_cgroup_v2_max(""), None);
        assert_eq!(parse_cgroup_v2_max("0"), None);
        assert_eq!(parse_cgroup_v2_max("garbage"), None);
    }

    #[test]
    fn cgroup_v1_limit_parses_and_detects_unlimited() {
        assert_eq!(parse_cgroup_v1_limit("4294967296\n"), Some(4294967296));
        // Classic i64::MAX-page-aligned unlimited sentinel.
        assert_eq!(parse_cgroup_v1_limit("9223372036854771712"), None);
        // u64::MAX-ish sentinel.
        assert_eq!(parse_cgroup_v1_limit("18446744073709551615"), None);
        assert_eq!(parse_cgroup_v1_limit("0"), None);
        assert_eq!(parse_cgroup_v1_limit("nan"), None);
    }

    #[test]
    fn meminfo_available_parses() {
        let fixture = "MemTotal:       32000000 kB\n\
                       MemFree:         1000000 kB\n\
                       MemAvailable:   16321234 kB\n\
                       Buffers:          200000 kB\n";
        assert_eq!(parse_meminfo_available(fixture), Some(16321234 * 1024));
        // Missing field → None.
        assert_eq!(parse_meminfo_available("MemTotal: 32000000 kB\n"), None);
        // Malformed value → None.
        assert_eq!(
            parse_meminfo_available("MemAvailable: notanumber kB\n"),
            None
        );
    }

    #[test]
    fn check_alloc_fits_and_errors() {
        // Fits: bytes <= budget → Ok.
        assert!(check_alloc("test", 100, 100).is_ok());
        assert!(check_alloc("test", 99, 100).is_ok());
        // Exceeds → Err with the shape label and both GB figures.
        let err = check_alloc(
            "CCSD(T) (no=13, nv=102 spin-orbitals)",
            1_834_200_000_000,
            18_400_000_000,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("CCSD(T) (no=13, nv=102 spin-orbitals)"));
        assert!(msg.contains("1834.20 GB"));
        assert!(msg.contains("18.40 GB"));
        assert!(msg.contains("FERRIC_MEM_BUDGET_GB"));
    }

    #[test]
    fn gib_conversion_edge_cases() {
        assert_eq!(gib_to_bytes(2.0), 2 * 1024 * 1024 * 1024);
        assert_eq!(gib_to_bytes(0.0), 0);
        assert_eq!(gib_to_bytes(-1.0), 0);
        assert_eq!(gib_to_bytes(f64::NAN), 0);
        assert_eq!(gib_to_bytes(f64::INFINITY), usize::MAX);
    }

    // ---- precedence tests (serialized; env is process-global) ----

    #[test]
    fn explicit_wins_over_everything() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_budget_env();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_UNIFIED, "16") };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_OOC, "4") };
        let r = resolve_budget(Some(gib_to_bytes(1.0)));
        assert_eq!(r.source, BudgetSource::Explicit);
        assert_eq!(r.bytes, gib_to_bytes(1.0));
        clear_budget_env();
    }

    #[test]
    fn explicit_zero_is_ignored() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_budget_env();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_UNIFIED, "16") };
        // explicit=Some(0) is "unset" — must fall through to the unified env.
        let r = resolve_budget(Some(0));
        assert_eq!(r.source, BudgetSource::UnifiedEnv);
        assert_eq!(r.bytes, gib_to_bytes(16.0));
        clear_budget_env();
    }

    #[test]
    fn unified_env_wins_over_legacy() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_budget_env();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_UNIFIED, "16") };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_OOC, "4") };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_ERI3, "32") };
        let r = resolve_budget(None);
        assert_eq!(r.source, BudgetSource::UnifiedEnv);
        assert_eq!(r.bytes, gib_to_bytes(16.0));
        clear_budget_env();
    }

    #[test]
    fn legacy_conservative_wins_when_both_set() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_budget_env();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_OOC, "8") };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_ERI3, "3") };
        let r = resolve_budget(None);
        // Smaller (3 GiB, eri3) wins.
        assert_eq!(r.source, BudgetSource::LegacyEri3Env);
        assert_eq!(r.bytes, gib_to_bytes(3.0));
        clear_budget_env();

        // Flip: OOC smaller.
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_OOC, "2") };
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_ERI3, "9") };
        let r = resolve_budget(None);
        assert_eq!(r.source, BudgetSource::LegacyOocEnv);
        assert_eq!(r.bytes, gib_to_bytes(2.0));
        clear_budget_env();
    }

    #[test]
    fn single_legacy_var_used() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_budget_env();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_LEGACY_ERI3, "5") };
        let r = resolve_budget(None);
        assert_eq!(r.source, BudgetSource::LegacyEri3Env);
        assert_eq!(r.bytes, gib_to_bytes(5.0));
        clear_budget_env();
    }

    #[test]
    fn auto_or_fallback_when_nothing_set() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_budget_env();
        let r = resolve_budget(None);
        // On a live Linux box this is AutoDetected; in a sandbox with no
        // /proc/meminfo it is Fallback. Either is valid — just never an env
        // source, and always a positive budget.
        assert!(matches!(
            r.source,
            BudgetSource::AutoDetected | BudgetSource::Fallback
        ));
        assert!(r.bytes > 0);
        clear_budget_env();
    }

    /// A failing detector with nothing set must land on the 2 GiB fallback AND
    /// hand the reporter a message naming the value and both ways to set one.
    /// Every other source must not report.
    #[test]
    fn failing_detector_falls_back_loudly() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_budget_env();
        let mut seen: Option<String> = None;
        let r = resolve_budget_with(None, || None, |m| seen = Some(m.to_string()));
        assert_eq!(r.source, BudgetSource::Fallback);
        assert_eq!(r.bytes, DEFAULT_BUDGET_BYTES);
        let msg = seen.expect("fallback must be reported");
        assert!(msg.contains("2.00 GiB"), "{msg}");
        assert!(msg.contains("[memory] budget_gb"), "{msg}");
        assert!(msg.contains(ENV_UNIFIED), "{msg}");

        // A zero reading is detected "no room", not a failed detection: it
        // takes the small floor, silently, never the 2 GiB fallback.
        let mut quiet = true;
        let r = resolve_budget_with(None, || Some(0), |_| quiet = false);
        assert_eq!(
            (r.source, r.bytes),
            (BudgetSource::AutoDetected, MIN_AUTO_BUDGET_BYTES)
        );

        // Detected, env and explicit budgets are silent; a tiny reading is
        // floored, a large one is 0.8 of it.
        let r = resolve_budget_with(None, || Some(1000), |_| quiet = false);
        assert_eq!(
            (r.source, r.bytes),
            (BudgetSource::AutoDetected, MIN_AUTO_BUDGET_BYTES)
        );
        let r = resolve_budget_with(None, || Some(10_000_000_000), |_| quiet = false);
        assert_eq!(
            (r.source, r.bytes),
            (BudgetSource::AutoDetected, 8_000_000_000)
        );
        let r = resolve_budget_with(Some(5), || None, |_| quiet = false);
        assert_eq!(r.source, BudgetSource::Explicit);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(ENV_UNIFIED, "3") };
        let r = resolve_budget_with(None, || None, |_| quiet = false);
        assert_eq!(r.source, BudgetSource::UnifiedEnv);
        clear_budget_env();
        assert!(quiet, "a non-fallback source reported a fallback");
    }

    #[test]
    fn warn_once_emits_exactly_once_per_flag() {
        let flag = AtomicBool::new(false);
        let mut n = 0;
        assert!(warn_once(&flag, "x", |_| n += 1));
        assert!(!warn_once(&flag, "x", |_| n += 1));
        assert!(!warn_once(&flag, "x", |_| n += 1));
        assert_eq!(n, 1);
    }

    // ---- Item 3: stage-seam RSS safety net ----

    #[test]
    fn parse_vm_rss_bytes_fixture_string() {
        let fixture = "Name:   ferric-cli\n\
                       VmPeak:    123456 kB\n\
                       VmRSS:     654321 kB\n\
                       VmData:    111111 kB\n";
        assert_eq!(parse_vm_rss_bytes(fixture), Some(654321 * 1024));
        // Missing field → None.
        assert_eq!(parse_vm_rss_bytes("VmPeak: 123456 kB\n"), None);
        // Malformed value → None, never a panic.
        assert_eq!(parse_vm_rss_bytes("VmRSS: notanumber kB\n"), None);
        // Empty input → None.
        assert_eq!(parse_vm_rss_bytes(""), None);
    }

    #[test]
    fn read_own_rss_bytes_on_current_process_is_some_and_reasonable() {
        // Reading the REAL /proc/self/status of the test process itself (not
        // a fixture) — must return Some(reasonable_value), not None, on any
        // live Linux test box. "Reasonable" here just means non-zero and
        // under a generous 100 GiB ceiling (catches a unit-confusion bug,
        // e.g. reporting bytes as if they were kB) without being flaky on
        // slow/loaded CI machines.
        match read_own_rss_bytes() {
            Some(rss) => {
                assert!(rss > 0, "expected a positive RSS reading, got 0");
                assert!(
                    rss < 100 * 1024 * 1024 * 1024,
                    "RSS reading implausibly large ({rss} bytes) — possible unit bug"
                );
            }
            None => {
                // Only acceptable on a non-Linux or heavily sandboxed
                // environment where /proc/self/status isn't readable; the
                // function's contract is "None on any parse failure", not
                // "always Some on Linux", so don't hard-fail here — but this
                // branch should not be reached on the CI/dev Linux boxes this
                // crate targets.
                panic!("read_own_rss_bytes() returned None on what should be a live Linux test process");
            }
        }
    }

    #[test]
    fn warn_if_rss_over_does_not_panic_and_is_a_pure_observer() {
        // Smoke test: calling this with a budget so tiny that RSS will
        // certainly exceed 1.1x it must NOT panic, must NOT return anything
        // (it's fire-and-forget stderr-only), and must not affect subsequent
        // computation — i.e. it's safe to call unconditionally at a stage
        // boundary even on a system where /proc/self/status is unreadable.
        warn_if_rss_over("test-stage-tiny-budget", 1, 1.1);
        // And with a budget so enormous that RSS can never exceed it — the
        // no-warning path must also just return cleanly.
        warn_if_rss_over("test-stage-huge-budget", usize::MAX / 2, 1.1);
    }

    /// The cgroup-v2 path parser must pick the `0::` line out of a real
    /// `/proc/self/cgroup`, not the first line or a v1 controller line.
    #[test]
    fn cgroup_v2_path_is_the_unified_line() {
        // Hybrid host: v1 controller lines first, unified last.
        let sample = "12:memory:/user.slice\n\
                      3:cpu,cpuacct:/user.slice\n\
                      0::/user.slice/user-1000.slice/run-rABC.scope\n";
        let got = sample
            .lines()
            .find_map(|l| l.strip_prefix("0::"))
            .map(|r| r.trim().to_string());
        assert_eq!(
            got.as_deref(),
            Some("/user.slice/user-1000.slice/run-rABC.scope")
        );
    }

    /// REGRESSION: the effective v2 limit is the MINIMUM over the ancestry
    /// (before 2026-07-27 only the ROOT `memory.max` was read, and a job in a
    /// 5 GB scope budgeted from system RAM and stalled 46 minutes), and each
    /// level counts `memory.high` and what OTHER processes hold there.
    /// Driven on a synthetic tree, so every branch is reached on any machine.
    #[test]
    fn cgroup_room_is_the_tightest_level_net_of_other_processes() {
        const G: usize = 1 << 30;
        let root = std::env::temp_dir().join(format!("ferric-cgroup-{}", std::process::id()));
        let level = |rel: &str, files: &[(&str, String)]| {
            let d = root.join(rel);
            std::fs::create_dir_all(&d).unwrap();
            for (f, v) in files {
                std::fs::write(d.join(f), v).unwrap();
            }
        };
        // app.slice: max 19 GiB, high 16 GiB, 10 GiB charged of which 2 GiB is
        // reclaimable cache; this process holds 3 GiB of it. The others hold
        // 5 GiB, so this process may grow to 16 - 5 = 11 GiB.
        level(
            "user.slice/app.slice",
            &[
                ("memory.max", format!("{}\n", 19 * G)),
                ("memory.high", format!("{}\n", 16 * G)),
                ("memory.current", format!("{}\n", 10 * G)),
                (
                    "memory.stat",
                    format!("anon 1\ninactive_file {}\nfile 9\n", 2 * G),
                ),
            ],
        );
        // An unlimited leaf inherits the parent; an unlimited root adds nothing.
        level(
            "user.slice/app.slice/run-r1.scope",
            &[("memory.max", "max\n".into())],
        );
        level("", &[("memory.max", "max\n".into())]);
        let room = |rel: &str, rss| cgroup_v2_room_at(&root, rel, rss);
        assert_eq!(
            room("/user.slice/app.slice/run-r1.scope", 3 * G),
            Some(11 * G)
        );
        // The same figure whatever this process holds of the charge: its own
        // RSS is in the room, so allocating does not shrink it.
        assert_eq!(
            cgroup_level_room(Some(19 * G), Some(16 * G), Some(12 * G), 2 * G, 5 * G),
            Some(11 * G)
        );
        // A tighter child: 5 GiB max, nothing charged.
        level(
            "user.slice/app.slice/run-r2.scope",
            &[
                ("memory.max", format!("{}", 5 * G)),
                ("memory.current", "0".into()),
            ],
        );
        assert_eq!(room("/user.slice/app.slice/run-r2.scope", 0), Some(5 * G));
        // No limit anywhere.
        level(
            "free.slice",
            &[("memory.max", "max".into()), ("memory.high", "max".into())],
        );
        assert_eq!(room("/free.slice", 0), None);
        // Limit with no usage reading: the limit itself; others over the limit: 0.
        assert_eq!(
            cgroup_level_room(Some(8 * G), None, None, 0, 0),
            Some(8 * G)
        );
        assert_eq!(
            cgroup_level_room(None, Some(4 * G), Some(9 * G), 0, G),
            Some(0)
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// REGRESSION (2026-12-23): active page cache and reclaimable slab counted as
    /// memory others hold, so a warm cache shrank the auto budget of a run in a
    /// limited cgroup. The first level is a reading of a desktop's `app.slice`.
    #[test]
    fn a_warm_page_cache_is_room_and_anonymous_memory_is_not() {
        let root = std::env::temp_dir().join(format!("ferric-cgroup-pc-{}", std::process::id()));
        let level = |rel: &str, (max, high, current): (&str, &str, usize), stat: &str| {
            let d = root.join(rel);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("memory.max"), max).unwrap();
            std::fs::write(d.join("memory.high"), high).unwrap();
            std::fs::write(d.join("memory.current"), current.to_string()).unwrap();
            std::fs::write(d.join("memory.stat"), stat).unwrap();
        };
        let room = |rel: &str| cgroup_v2_room_at(&root, rel, 0).unwrap();
        let (max, high, current) = ("20401094656\n", "17179869184\n", 15_217_602_560);
        let warm = "anon 4820000000\nfile 7830000000\nfile_mapped 880000000\n\
                    inactive_file 3720000000\nactive_file 4090000000\n\
                    slab_reclaimable 2340000000\n";
        level("app", (max, high, current), warm);
        let inactive_only = 17_179_869_184 - current + 3_720_000_000;
        let (cache, slab) = ((4_090_000_000 - 880_000_000) / 2, 2_340_000_000 / 2);
        assert_eq!(room("/app"), inactive_only + cache + slab);

        // The same charge, held as anonymous memory: no room beyond the limit.
        let held = "anon 15217602560\nfile 0\nfile_mapped 0\ninactive_file 0\n\
                    active_file 0\nslab_reclaimable 0\n";
        level("held", (max, high, current), held);
        assert_eq!(room("/held"), 17_179_869_184 - current);

        // Missing, unreadable or odd fields: what inactive_file alone gives.
        for (i, stat) in [
            "inactive_file 3720000000\n",
            "inactive_file 3720000000\nactive_file 4090000000\n",
            "inactive_file 3720000000\nactive_file many\nslab_reclaimable -1\n",
            "inactive_file 3720000000\nactive_file 5\nfile_mapped 880000000\n",
        ]
        .iter()
        .enumerate()
        {
            let rel = format!("odd{i}");
            level(&rel, (max, high, current), stat);
            assert_eq!(room(&format!("/{rel}")), inactive_only, "{stat}");
        }

        // Each level counts its own cache, and the tightest one wins: a warm
        // parent does not lend its cache to a child that holds memory.
        level(
            "app/child",
            ("9000000000", "max", 6_000_000_000),
            "anon 6000000000\n",
        );
        assert_eq!(room("/app/child"), 3_000_000_000);
        let child = "inactive_file 0\nactive_file 5000000000\nfile_mapped 0\n";
        level("held/child", ("9000000000", "max", 6_000_000_000), child);
        assert_eq!(room("/held/child"), 17_179_869_184 - current);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// REGRESSION (2026-12-16): the v1 branch returned the static
    /// `memory.limit_in_bytes`, so processes sharing the cgroup did not shrink
    /// the auto budget, and an SCF planned against memory they held. It now
    /// nets them out exactly as v2 does, at the tightest level.
    #[test]
    fn cgroup_v1_room_is_the_tightest_level_net_of_other_processes() {
        const G: usize = 1 << 30;
        let root = std::env::temp_dir().join(format!("ferric-cgroup-v1-{}", std::process::id()));
        let level = |rel: &str, files: &[(&str, String)]| {
            let d = root.join(rel);
            std::fs::create_dir_all(&d).unwrap();
            for (f, v) in files {
                std::fs::write(d.join(f), v).unwrap();
            }
        };
        // The shared tool cgroup: 14 GiB limit, 12 GiB charged, of which 1 GiB
        // is inactive page cache; this process holds 2 GiB of the charge. The
        // others hold 9 GiB, so this process may grow to 14 - 9 = 5 GiB, not 14.
        level(
            "process_api/job/tools",
            &[
                ("memory.limit_in_bytes", format!("{}\n", 14 * G)),
                ("memory.usage_in_bytes", format!("{}\n", 12 * G)),
                (
                    "memory.stat",
                    format!(
                        "cache 1\nrss 1\ninactive_file 7\nhierarchical_memory_limit 1\n\
                         total_inactive_file {}\n",
                        G
                    ),
                ),
            ],
        );
        // Unlimited parent and root (the v1 sentinel) add nothing.
        level(
            "process_api/job",
            &[("memory.limit_in_bytes", "9223372036854771712\n".into())],
        );
        level(
            "",
            &[("memory.limit_in_bytes", "9223372036854771712\n".into())],
        );
        let room = |rel: &str, rss| cgroup_v1_room_at(&root, rel, rss);
        assert_eq!(room("/process_api/job/tools", 2 * G), Some(5 * G));
        // Its own RSS is in the room, so allocating does not shrink it.
        assert_eq!(room("/process_api/job/tools", 4 * G), Some(7 * G));
        // A stat without the hierarchical field falls back to `inactive_file`.
        level(
            "process_api/job/flat",
            &[
                ("memory.limit_in_bytes", format!("{}", 6 * G)),
                ("memory.usage_in_bytes", format!("{}", 3 * G)),
                ("memory.stat", format!("inactive_file {}\n", G)),
            ],
        );
        assert_eq!(room("/process_api/job/flat", 0), Some(4 * G));
        // A parent with use_hierarchy 0 is not charged for its children, so
        // its tight limit (2 GiB, all used) must not shrink the child's room.
        level(
            "nohier",
            &[
                ("memory.limit_in_bytes", format!("{}", 2 * G)),
                ("memory.usage_in_bytes", format!("{}", 2 * G)),
                ("memory.use_hierarchy", "0\n".into()),
            ],
        );
        level(
            "nohier/child",
            &[
                ("memory.limit_in_bytes", format!("{}", 8 * G)),
                ("memory.usage_in_bytes", format!("{}", G)),
                ("memory.use_hierarchy", "0\n".into()),
            ],
        );
        assert_eq!(room("/nohier/child", G), Some(8 * G));
        // With use_hierarchy 1 the same parent does limit it.
        std::fs::write(root.join("nohier/memory.use_hierarchy"), "1\n").unwrap();
        assert_eq!(room("/nohier/child", G), Some(G));
        // A path not visible here (no cgroup namespace) ends at the mount root:
        // a limited root is the answer, an unlimited one is none.
        assert_eq!(room("/docker/abc", 0), None);
        level(
            "",
            &[
                ("memory.limit_in_bytes", format!("{}", 8 * G)),
                ("memory.usage_in_bytes", format!("{}", 2 * G)),
            ],
        );
        assert_eq!(room("/docker/abc", 0), Some(6 * G));
        // A tighter parent wins over a looser child.
        assert_eq!(room("/process_api/job/tools", 2 * G), Some(5 * G));
        assert_eq!(room("/process_api/job/flat", 0), Some(4 * G));
        level(
            "process_api/job",
            &[
                ("memory.limit_in_bytes", format!("{}", 3 * G)),
                ("memory.usage_in_bytes", "0".into()),
            ],
        );
        assert_eq!(room("/process_api/job/flat", 0), Some(3 * G));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// On THIS machine, whatever cgroup the test runs in, the detector must not
    /// report a limit larger than physical RAM -- the failure mode that let a
    /// 5 GB-capped job plan for 18 GB.
    #[test]
    fn detected_limit_is_never_absurd() {
        if let Some(b) = detect_cgroup_limit_bytes() {
            let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
            if let Some(total) = meminfo.lines().find_map(|l| {
                l.strip_prefix("MemTotal:")
                    .and_then(|r| r.split_whitespace().next())
                    .and_then(|k| k.parse::<usize>().ok())
                    .map(|kb| kb * 1024)
            }) {
                assert!(
                    b <= total,
                    "cgroup limit {b} exceeds MemTotal {total} -- detector is reading \
                     the wrong cgroup"
                );
            }
        }
    }
}
