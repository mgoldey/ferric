//! [`crate::memory::plan::MemoryPlan`]: a memory budget as a *value* you spend, not a place you read.
//!
//! # Why this exists
//!
//! `resolve_budget_bytes` (`super::resolve_budget_bytes`) answers "what is the
//! ceiling?". It does that well. But it hands the *whole* ceiling to every
//! caller that asks, and on the tree at `0e876a75` there were 121 such callers
//! across 48 files, against 32 `check_alloc` (`super::check_alloc`) gates. Three
//! consequences, all observed in this repo:
//!
//! 1. **The gates do not compose.** Two stages that each independently pass
//!    `check_alloc` still OOM when run back to back, because neither subtracts
//!    what the other left resident. Exactly one site in the tree accounts for
//!    prior residency (`ferric_rpa::energy::quad_panel_width`, which does
//!    `budget.saturating_sub(y_bytes)`); everywhere else the
//!    `Share` (`super::Share`) enum stands in with an author-time guess
//!    (`budget/4`, `budget/2`). A constant fraction cannot track what is
//!    actually resident at run time.
//!
//! 2. **Estimators drift from allocators.** Every method carries a hand-written
//!    second implementation of its own allocation shapes —
//!    `ferric_rpa::budget::estimate_peak_bytes` says so in its own docs
//!    ("Mirrors `properties::accumulate_atom_centred_dipoles`"). Kept in sync by
//!    hand, they drift by construction, and the drift is silent until it is an
//!    OOM: the LNO-coupled path predicted 0.055 GB and peaked at 7.3 GB, and the
//!    2026-07-13 RPA incident was an estimator missing a grid term that "would
//!    have passed a 16-17 GB job as fitting a 10 GB budget".
//!
//! 3. **The budget is ambient mutable state.** Because it is read from env vars
//!    at arbitrary call depth, tests that want to observe it must `set_var` and
//!    hold a serialization mutex (see `ferric_scf::rhf` and `ferric_dft::ks`).
//!
//! # The shape of the fix
//!
//! A plan is inert data describing the allocations a method *will* make. You
//! declare shapes up front, ask the plan whether they fit, and then allocate
//! **through** the plan:
//!
//! ```
//! use ferric_core::memory::plan::{MemoryPlan, Lifetime};
//!
//! let mut plan = MemoryPlan::with_budget_bytes(64 * 1024 * 1024, "RI-MP2");
//! plan.reserve("B(P|ia)", 100 * 20 * 200, Lifetime::Resident);
//! plan.reserve_per_worker("t2 scratch", 20 * 200, 4);
//! plan.check()?;                                   // fail fast, with a breakdown
//! let b = plan.alloc2("B(P|ia)", (100, 20 * 200))?; // shape-checked against the reservation
//! # assert_eq!(b.shape(), &[100, 4000]);
//! # Ok::<(), ferric_core::FerricError>(())
//! ```
//!
//! `MemoryPlan::alloc2` is the part that kills defect (2): an array can only
//! be allocated under a label that was declared, and its element count is
//! checked against the declaration. A forgotten term becomes a loud failure at
//! the allocation site instead of a silent underestimate found later by the OOM
//! killer. The estimate and the allocation are the same expression, so they
//! cannot disagree.
//!
//! `MemoryPlan::remaining` and `MemoryPlan::sub_plan` address defect (1):
//! what is left is a real subtraction over what has been declared, not a
//! fraction chosen when the code was written.
//!
//! # Cost
//!
//! Reservations happen once per stage, not once per loop iteration, so the
//! bookkeeping is a handful of integer adds on a path that is about to touch
//! hundreds of megabytes. `MemoryPlan::alloc2` allocates exactly what
//! `Array2::zeros` would; the plan adds a `HashMap` lookup.

use std::collections::HashMap;

use ndarray::{Array1, Array2, Array3};

use super::choices;
use super::pool::{MemoryPool, Reservation as PoolReservation};
use crate::FerricError;

/// Bytes per `f64` — the element type of every large ferric tensor.
pub const F64_BYTES: usize = 8;

/// The admissible widths of a panel, chunk or band: `min..=max`, multiples of
/// `align` (a `min` that is not a multiple stays admissible as the floor).
///
/// A width that k-blocks an accumulation changes the last bits, so a width
/// must be a function of the shape and the bytes it may use, never of the
/// thread count or the storage tier. Those bytes must come from
/// [`numeric_budget`](super::numeric_budget), not from live memory or what a
/// pool has left; a kernel that can hold a fixed block cuts its sum with
/// [`SumBlocks`] instead, and the budget then moves no bits at all. Every width helper goes through
/// [`width_within`](WidthRule::width_within) (or [`widest_fitting`] when its
/// cost is not linear in the width) so the rule is stated once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WidthRule {
    /// Smallest width, returned when even it does not fit.
    pub min: usize,
    /// Largest width (the full extent, or a cap past which width buys nothing).
    pub max: usize,
    /// Widths are rounded down to a multiple of this.
    pub align: usize,
}

impl WidthRule {
    /// Widths `1..=max`, any alignment.
    pub fn up_to(max: usize) -> Self {
        WidthRule {
            min: 1,
            max: max.max(1),
            align: 1,
        }
    }

    /// The widest admissible width `w` with `w × per_unit_bytes ≤ avail_bytes`,
    /// or `min` when none fits.
    pub fn width_within(self, avail_bytes: usize, per_unit_bytes: usize) -> usize {
        let raw = avail_bytes
            .checked_div(per_unit_bytes)
            .unwrap_or(usize::MAX);
        let clamped = raw.max(self.min).min(self.max.max(self.min));
        let align = self.align.max(1);
        (clamped - clamped % align).max(self.min)
    }

    /// The width at `site` of something that has no other storage tier (a
    /// Krylov subspace, a block of right-hand sides): the one
    /// `budget_share` bytes of the numeric budget `budget` hold, recorded, or
    /// the smaller one `live` bytes hold, recorded as a change
    /// ([`choices`]). `unit` names what is counted.
    #[must_use]
    pub fn for_site(
        self,
        site: &'static str,
        (budget, budget_share): (super::BudgetResolution, usize),
        live: usize,
        per_unit_bytes: usize,
        unit: &str,
    ) -> usize {
        let at = |bytes: usize| self.width_within(bytes, per_unit_bytes);
        let (want, have, full) = (at(budget_share), at(live), at(usize::MAX));
        if have < want {
            let why = format!("{:.3} GB free do not hold {want}", live as f64 / 1e9);
            choices::record_changed(site, format!("{have} {unit}"), budget, why);
            return have;
        }
        let chosen = format!("{want} {unit}");
        if want < full {
            choices::record_narrowed(site, chosen, budget, format!("{full} do not fit"));
        } else {
            choices::record(site, chosen, budget);
        }
        want
    }
}

/// Terms per block of a long accumulated sum: a GEMM whose contracted
/// dimension is this runs near full speed, and a sum of block sums has a
/// smaller rounding bound than one long sum.
pub const SUM_BLOCK: usize = 256;

/// [`SUM_BLOCK`] for a sum whose every term adds a whole occupied index to
/// the contracted dimension (`Σ_P Σ_j`): 32 terms contract over `32·nocc`, and
/// the intermediates, which carry a virtual pair per term, stay small enough
/// for ordinary budgets to hold a whole block.
pub const PAIR_SUM_BLOCK: usize = 32;

/// How a sum over `0..n` is cut: into blocks of `block` terms at multiples of
/// `block`, added in order, of which `outer` terms' worth are held at a time.
///
/// `block` decides the bits and is a constant of the kernel, so every budget
/// that holds one block gives the same bits; `outer`, a multiple of it (or
/// `n`), sets only memory and I/O. A budget too small for one block narrows
/// the block itself: that run differs in the last digits and must say so
/// ([`SumBlocks::narrowed_from`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SumBlocks {
    /// Terms per block, at least 1.
    pub block: usize,
    /// Terms held at a time: a multiple of `block`, or `n`.
    pub outer: usize,
}

impl SumBlocks {
    /// The cut of `0..n` into blocks of `block` terms (all of `n` when that is
    /// fewer) whose `outer` terms of `per_term_bytes` each fit `avail_bytes`.
    #[must_use]
    pub fn within(n: usize, block: usize, avail_bytes: usize, per_term_bytes: usize) -> Self {
        let n = n.max(1);
        let block = block.clamp(1, n);
        let fit = WidthRule::up_to(n).width_within(avail_bytes, per_term_bytes);
        if fit < block {
            return SumBlocks {
                block: fit,
                outer: fit,
            };
        }
        SumBlocks {
            block,
            outer: if fit == n { n } else { fit - fit % block },
        }
    }

    /// [`within`](Self::within) for `site`, from one `share`-th of
    /// [`numeric_budget`](super::numeric_budget)`(explicit)`, admitted against
    /// what the process pool has free (the resolved budget without one).
    ///
    /// A block the numeric budget does not hold narrows, printed and recorded
    /// ([`choices::record_narrowed`]). Live memory normally moves `outer` only;
    /// where not even one block is free the block narrows too, and that is
    /// recorded as a change ([`choices::record_changed`]).
    #[must_use]
    pub fn for_site(
        site: &'static str,
        n: usize,
        block: usize,
        (explicit, share): (Option<usize>, usize),
        per_term_bytes: usize,
    ) -> Self {
        let budget = super::resolve_numeric_budget(explicit);
        let mut cut = Self::within(n, block, budget.bytes / share.max(1), per_term_bytes);
        let text = |b: usize| format!("sum of {n} terms in blocks of {b}");
        if let Some(nominal) = cut.narrowed_from(n, block) {
            choices::record_narrowed(
                site,
                text(cut.block),
                budget,
                format!("a block of {nominal} does not fit"),
            );
        } else {
            choices::record(site, text(cut.block), budget);
        }
        let room = super::pool::global_available_bytes()
            .unwrap_or_else(|| super::resolve_budget_bytes(explicit));
        let live = Self::within(n, cut.block, room, per_term_bytes);
        if live.block < cut.block {
            choices::record_changed(
                site,
                text(live.block),
                budget,
                format!(
                    "{:.3} GB free, a block of {} needs {:.3} GB",
                    room as f64 / 1e9,
                    cut.block,
                    cut.block.saturating_mul(per_term_bytes) as f64 / 1e9
                ),
            );
            return live;
        }
        cut.outer = cut.outer.min(live.outer);
        cut
    }

    /// The nominal block (`block`, or `n` when that is fewer) if the budget
    /// did not hold it and this cut is narrower.
    #[must_use]
    pub fn narrowed_from(&self, n: usize, block: usize) -> Option<usize> {
        let nominal = block.clamp(1, n.max(1));
        (self.block < nominal).then_some(nominal)
    }

    /// The outer spans `[p0, p1)` of `0..n`.
    pub fn spans(&self, n: usize) -> impl Iterator<Item = (usize, usize)> {
        let outer = self.outer.max(1);
        (0..n).step_by(outer).map(move |p| (p, (p + outer).min(n)))
    }

    /// The blocks inside `[p0, p1)`, cut at multiples of `block` counted from
    /// zero, so any span of whole blocks gives the same blocks.
    pub fn blocks_in(&self, p0: usize, p1: usize) -> impl Iterator<Item = (usize, usize)> {
        sum_blocks(self.block, p0, p1)
    }
}

/// `[p0, p1)` cut at the multiples of `block` counted from zero.
pub fn sum_blocks(block: usize, p0: usize, p1: usize) -> impl Iterator<Item = (usize, usize)> {
    let block = block.max(1);
    let mut lo = p0;
    std::iter::from_fn(move || {
        if lo >= p1 {
            return None;
        }
        let hi = ((lo / block + 1) * block).min(p1);
        let out = (lo, hi);
        lo = hi;
        Some(out)
    })
}

/// The widest `w` in `1..=max` for which `fits(w)` holds, or 1 when even
/// `fits(1)` does not (the caller's plan check then refuses, naming its
/// terms). `fits` must be monotone: true up to some width, false past it.
///
/// For a plan whose peak is not linear in the width (several transients, a
/// panel whose rows shrink with the index), this bisects the plan's own
/// accept/refuse decision instead of re-deriving its byte sum.
pub fn widest_fitting(max: usize, fits: impl Fn(usize) -> bool) -> usize {
    let max = max.max(1);
    if fits(max) {
        return max;
    }
    if !fits(1) {
        return 1;
    }
    let (mut lo, mut hi) = (1usize, max); // fits(lo), !fits(hi)
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// How long an allocation stays live, which determines how it contributes to
/// the peak.
///
/// The distinction matters because summing everything as if it were resident
/// over-estimates badly on streaming paths (and an over-estimating guard is
/// also a bug — it refuses jobs that would have fit), while summing everything
/// as if it were transient under-estimates and OOMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifetime {
    /// Live for the whole method. Sums into the peak unconditionally.
    ///
    /// The 3-index tensor, MO coefficients, converged amplitudes.
    Resident,
    /// Live only within one stage, then dropped before the next stage
    /// allocates. Only the *largest* transient counts toward the peak, since
    /// they do not coexist.
    ///
    /// Per-stage scratch: a transform buffer, a panel, a chunk.
    Transient,
    /// Held concurrently by every rayon worker. Contributes
    /// `workers × bytes` — this is the multiplier the 2026-07-13 RPA incident
    /// missed, and the shape behind the LNO-coupled breach.
    PerWorker,
}

/// One declared allocation: a label, a shape, and how it counts toward peak.
#[derive(Debug, Clone)]
pub struct Reservation {
    /// Human-readable identity, e.g. `"B(P|ia)"`. Also the key used by
    /// [`MemoryPlan::alloc2`] and friends.
    pub label: String,
    /// Element count (not bytes).
    pub elems: usize,
    /// Bytes per element. [`F64_BYTES`] for the usual dense tensors.
    pub elem_bytes: usize,
    /// How this contributes to the peak.
    pub lifetime: Lifetime,
    /// Concurrent holders, for [`Lifetime::PerWorker`]. Always 1 otherwise.
    pub workers: usize,
}

impl Reservation {
    /// Total bytes this reservation contributes, including the worker
    /// multiplier. Saturating: a nonsense shape reports `usize::MAX` rather
    /// than wrapping to a small number that would pass a check.
    pub fn bytes(&self) -> usize {
        self.elems
            .saturating_mul(self.elem_bytes)
            .saturating_mul(self.workers)
    }
}

/// A memory budget together with everything declared against it.
///
/// Construct one per method entry point (or derive a child with
/// [`sub_plan`](MemoryPlan::sub_plan)), declare the large allocations, call
/// [`check`](MemoryPlan::check) once, then allocate through it.
#[derive(Debug, Clone)]
pub struct MemoryPlan {
    budget_bytes: usize,
    label: String,
    reservations: Vec<Reservation>,
    index: HashMap<String, usize>,
    /// The shared ledger this plan's peak is charged against, if any.
    ///
    /// `None` is the historical behaviour exactly: `check()` compares the
    /// projected peak against `budget_bytes` and nothing is debited anywhere.
    /// `Some(pool)` makes [`MemoryPlan::commit`] available, which debits the
    /// peak from the pool and hands back an RAII guard — so a second plan
    /// built elsewhere in the process sees a smaller pool, which is the
    /// non-composition defect this whole module exists to fix.
    pool: Option<MemoryPool>,
}

impl MemoryPlan {
    /// A plan against an explicit byte ceiling.
    ///
    /// `label` names the method for diagnostics, e.g. `"RI-MP2"`.
    pub fn with_budget_bytes(budget_bytes: usize, label: impl Into<String>) -> Self {
        Self {
            budget_bytes,
            label: label.into(),
            reservations: Vec::new(),
            index: HashMap::new(),
            pool: None,
        }
    }

    /// A plan whose ceiling comes from the standard resolution chain
    /// (explicit config → `FERRIC_MEM_BUDGET_GB` → legacy env → cgroup/RAM
    /// auto-detect → default). See [`resolve_budget`](super::resolve_budget).
    ///
    /// Call this **once**, at an entry point (CLI arm, Python binding, driver),
    /// and thread the resulting plan down. Resolving deep in the call stack is
    /// the ambient-state defect this type exists to retire.
    pub fn resolve(explicit: Option<usize>, label: impl Into<String>) -> Self {
        Self::with_budget_bytes(super::resolve_budget_bytes(explicit), label)
    }

    /// A plan whose ceiling is what `pool` currently has LEFT, and whose
    /// [`commit`](MemoryPlan::commit) debits that pool.
    ///
    /// This is the composing constructor. Two plans built this way against the
    /// same pool cannot both be committed if their peaks sum past the
    /// capacity — the property a bare `resolve` cannot provide, because it
    /// hands each caller the whole ceiling.
    pub fn from_pool(pool: &MemoryPool, label: impl Into<String>) -> Self {
        let mut p = Self::with_budget_bytes(pool.available_bytes(), label);
        p.pool = Some(pool.clone());
        p
    }

    /// A plan against the process-global pool if one is installed, else
    /// against the resolved ceiling exactly as [`resolve`](MemoryPlan::resolve)
    /// would give it.
    ///
    /// The `None` branch is the trivial limit: unbudgeted behaviour is
    /// unchanged.
    pub fn from_global_pool(explicit: Option<usize>, label: impl Into<String>) -> Self {
        match super::pool::global() {
            // An EXPLICIT caller budget still binds: see `with_pool` for why a
            // pool may only ever narrow a ceiling, never widen one.
            Some(pool) => {
                let label = label.into();
                match explicit {
                    Some(_) => Self::resolve(explicit, label).with_pool(&pool),
                    None => Self::from_pool(&pool, label),
                }
            }
            None => Self::resolve(explicit, label),
        }
    }

    /// Attach a pool to an existing plan, re-basing the ceiling on what that
    /// pool has left -- but never RAISING it.
    ///
    /// # Why this is a `min` and not an assignment
    ///
    /// Until 2026-09-18 this was `self.budget_bytes = pool.available_bytes()`,
    /// which silently discarded a caller's deliberately narrow budget. A user
    /// who set `[memory] budget_gb = 1` on a box whose pool had 20 GB free got
    /// 20 GB of headroom: their explicit limit was ignored precisely when it
    /// mattered. A budget a caller sets is a CEILING they are asking to be held
    /// to, and a pool is a second, independent ceiling; the plan has to respect
    /// whichever binds harder.
    ///
    /// This direction is also the safe one for the pool's purpose. The pool
    /// exists so co-resident planes cannot each re-read the same headroom;
    /// taking the min can only ever refuse EARLIER than the old code, never
    /// later, so it cannot reintroduce the overcommit this module was built to
    /// stop.
    ///
    /// Found while reviewing the ferric-cc migration, whose author flagged the
    /// override as a behaviour change rather than letting it pass silently.
    /// Eight call sites in that crate alone go through this method.
    pub fn with_pool(mut self, pool: &MemoryPool) -> Self {
        self.budget_bytes = self.budget_bytes.min(pool.available_bytes());
        self.pool = Some(pool.clone());
        self
    }

    /// The pool this plan charges, if any.
    pub fn pool(&self) -> Option<&MemoryPool> {
        self.pool.as_ref()
    }

    /// [`check`](MemoryPlan::check), then DEBIT the projected peak from the
    /// attached pool, returning an RAII guard that credits it back on drop.
    ///
    /// With no pool attached this is `check()` plus an inert guard — so a
    /// migrated call site behaves exactly as it did before whenever the budget
    /// is unconfigured.
    ///
    /// Charging `peak_bytes()` (not the sum of every reservation) is
    /// deliberate: transients do not coexist, and an over-estimating guard is
    /// also a bug — it refuses jobs that would have fit.
    pub fn commit(&self) -> Result<PoolReservation, FerricError> {
        self.check()?;
        match &self.pool {
            Some(pool) => pool.reserve(&self.label, self.peak_bytes()),
            None => Ok(PoolReservation::inert(self.label.clone())),
        }
    }

    /// The ceiling, in bytes.
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// The method label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Everything declared so far.
    pub fn reservations(&self) -> &[Reservation] {
        &self.reservations
    }

    /// Declare an allocation of `elems` `f64`s.
    ///
    /// Re-declaring an existing label **replaces** it rather than
    /// double-counting, so a routine that refines an estimate as shapes become
    /// known (e.g. after truncation determines the retained rank) stays
    /// correct.
    pub fn reserve(&mut self, label: &str, elems: usize, lifetime: Lifetime) -> &mut Self {
        self.reserve_sized(label, elems, F64_BYTES, lifetime, 1)
    }

    /// Declare a per-worker allocation of `elems` `f64`s held concurrently by
    /// `workers` rayon threads. Contributes `workers × elems × 8` bytes.
    ///
    /// Pass `rayon::current_num_threads().max(1)` unless the fan-out is
    /// explicitly bounded to something smaller.
    pub fn reserve_per_worker(&mut self, label: &str, elems: usize, workers: usize) -> &mut Self {
        self.reserve_sized(label, elems, F64_BYTES, Lifetime::PerWorker, workers.max(1))
    }

    /// Declare an allocation with a non-`f64` element size (e.g. `usize`
    /// index lists, `Complex64` frequency data).
    pub fn reserve_sized(
        &mut self,
        label: &str,
        elems: usize,
        elem_bytes: usize,
        lifetime: Lifetime,
        workers: usize,
    ) -> &mut Self {
        let r = Reservation {
            label: label.to_string(),
            elems,
            elem_bytes,
            lifetime,
            workers: workers.max(1),
        };
        match self.index.get(label) {
            Some(&i) => self.reservations[i] = r,
            None => {
                self.index
                    .insert(label.to_string(), self.reservations.len());
                self.reservations.push(r);
            }
        }
        self
    }

    /// Projected peak bytes: every [`Resident`](Lifetime::Resident) and
    /// [`PerWorker`](Lifetime::PerWorker) reservation, plus the single largest
    /// [`Transient`](Lifetime::Transient) one (transients do not coexist).
    pub fn peak_bytes(&self) -> usize {
        let mut fixed: usize = 0;
        let mut largest_transient: usize = 0;
        for r in &self.reservations {
            match r.lifetime {
                Lifetime::Resident | Lifetime::PerWorker => fixed = fixed.saturating_add(r.bytes()),
                Lifetime::Transient => largest_transient = largest_transient.max(r.bytes()),
            }
        }
        fixed.saturating_add(largest_transient)
    }

    /// Budget minus projected peak, floored at zero: what a further allocation
    /// may still claim.
    ///
    /// This replaces the [`Share`](super::Share) fractions. Instead of guessing
    /// that scratch may have a quarter of the budget, declare what is resident
    /// and ask what is left.
    pub fn remaining(&self) -> usize {
        self.budget_bytes.saturating_sub(self.peak_bytes())
    }

    /// The largest `k` for which `k × per_unit_elems × 8 × workers` still fits
    /// in [`remaining`](MemoryPlan::remaining).
    ///
    /// This is the one calculation every panel/chunk/band-width helper in the
    /// tree open-codes (`quad_panel_width`, `resolve_band_bytes`,
    /// `triple_chunk_len`, `dipole_band_width`, `MO_STREAM_CHUNK` sizing).
    /// Returns at least 1: a width of zero cannot make progress, and a caller
    /// that genuinely does not fit should be failing
    /// [`check`](MemoryPlan::check), not silently looping forever on
    /// zero-width panels.
    pub fn fit_width(&self, per_unit_elems: usize, workers: usize) -> usize {
        let per_unit = per_unit_elems
            .saturating_mul(F64_BYTES)
            .saturating_mul(workers.max(1));
        if per_unit == 0 {
            return 1;
        }
        (self.remaining() / per_unit).max(1)
    }

    /// [`fit_width`](MemoryPlan::fit_width) for one worker under a
    /// [`WidthRule`]: the widest width in the rule's range, a multiple of its
    /// alignment, whose `width × per_unit_elems` f64 fit in
    /// [`remaining`](MemoryPlan::remaining).
    pub fn fit_width_aligned(&self, per_unit_elems: usize, rule: WidthRule) -> usize {
        rule.width_within(self.remaining(), per_unit_elems.saturating_mul(F64_BYTES))
    }

    /// Fail fast if the declared peak exceeds the budget, with a
    /// per-reservation breakdown.
    ///
    /// The breakdown is the point: a bare "needs 41 GB, have 10 GB" tells you
    /// nothing about *which* term blew up, which is why the historical
    /// incidents took so long to diagnose.
    pub fn check(&self) -> Result<(), FerricError> {
        let peak = self.peak_bytes();
        if peak <= self.budget_bytes {
            return Ok(());
        }
        Err(FerricError::MemoryExhausted(format!(
            "{} requires {:.2} GB; budget is {:.2} GB — raise [memory] budget_gb / \
             FERRIC_MEM_BUDGET_GB or shrink the system\n{}",
            self.label,
            peak as f64 / 1e9,
            self.budget_bytes as f64 / 1e9,
            self.report(),
        )))
    }

    /// A human-readable breakdown, largest contributor first.
    pub fn report(&self) -> String {
        let mut rows: Vec<&Reservation> = self.reservations.iter().collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.bytes()));
        let mut s = format!(
            "  memory plan [{}]: peak {:.3} GB of {:.3} GB budget\n",
            self.label,
            self.peak_bytes() as f64 / 1e9,
            self.budget_bytes as f64 / 1e9,
        );
        for r in rows {
            let kind = match r.lifetime {
                Lifetime::Resident => "resident".to_string(),
                Lifetime::Transient => "transient".to_string(),
                Lifetime::PerWorker => format!("per-worker x{}", r.workers),
            };
            s.push_str(&format!(
                "    {:>10.3} GB  {:<12}  {}\n",
                r.bytes() as f64 / 1e9,
                kind,
                r.label,
            ));
        }
        s
    }

    /// The `source -> value` audit line, for logging the budget once at the
    /// entry point.
    pub fn audit_line(&self) -> String {
        format!(
            "memory budget: {:.2} GiB  [plan: {}]",
            self.budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.label,
        )
    }

    /// A child plan limited to what this plan has left, for a sub-computation
    /// whose own allocations should not be able to exceed the parent's
    /// remaining headroom.
    ///
    /// This is how nested methods compose (SCF inside a gradient, RI-MP2 inside
    /// a double hybrid) without each one assuming it owns the whole box.
    pub fn sub_plan(&self, label: impl Into<String>) -> Self {
        let mut child = Self::with_budget_bytes(self.remaining(), label);
        child.pool = self.pool.clone();
        child
    }

    /// Look up a declared reservation and verify `elems` matches it.
    ///
    /// This is the drift guard: allocating a shape that was never declared, or
    /// a different shape than was declared, is an error rather than a silent
    /// discrepancy between the estimate and reality.
    fn checked(&self, label: &str, elems: usize) -> Result<(), FerricError> {
        let Some(&i) = self.index.get(label) else {
            return Err(FerricError::General(format!(
                "memory plan [{}]: allocation \"{label}\" was never reserved — declare it with \
                 reserve() before allocating, so the pre-flight estimate accounts for it",
                self.label,
            )));
        };
        let r = &self.reservations[i];
        if r.elems != elems {
            return Err(FerricError::General(format!(
                "memory plan [{}]: allocation \"{label}\" reserved {} elements but allocated {} \
                 — the estimate has drifted from the allocation; fix the reserve() call",
                self.label, r.elems, elems,
            )));
        }
        Ok(())
    }

    /// Allocate a declared 1-D array, shape-checked against its reservation.
    pub fn alloc1(&self, label: &str, n: usize) -> Result<Array1<f64>, FerricError> {
        self.checked(label, n)?;
        Ok(Array1::zeros(n))
    }

    /// Allocate a declared 2-D array, shape-checked against its reservation.
    pub fn alloc2(&self, label: &str, dim: (usize, usize)) -> Result<Array2<f64>, FerricError> {
        self.checked(label, dim.0.saturating_mul(dim.1))?;
        Ok(Array2::zeros(dim))
    }

    /// Allocate a declared 3-D array, shape-checked against its reservation.
    pub fn alloc3(
        &self,
        label: &str,
        dim: (usize, usize, usize),
    ) -> Result<Array3<f64>, FerricError> {
        self.checked(label, dim.0.saturating_mul(dim.1).saturating_mul(dim.2))?;
        Ok(Array3::zeros(dim))
    }

    /// Allocate a declared `Vec<f64>`, length-checked against its reservation.
    pub fn alloc_vec(&self, label: &str, n: usize) -> Result<Vec<f64>, FerricError> {
        self.checked(label, n)?;
        Ok(vec![0.0; n])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::pool::MemoryPool;

    const GB: usize = 1_000_000_000;

    #[test]
    fn width_within_clamps_aligns_and_floors() {
        let r = WidthRule {
            min: 32,
            max: 256,
            align: 2,
        };
        assert_eq!(r.width_within(1000, 10), 100);
        assert_eq!(r.width_within(1010, 10), 100); // 101 rounds down to even
        assert_eq!(r.width_within(10, 10), 32); // below the floor
        assert_eq!(r.width_within(usize::MAX, 10), 256); // capped
        assert_eq!(r.width_within(5, 0), 256); // free units: widest
        let u = WidthRule::up_to(7);
        assert_eq!(u.width_within(0, 8), 1);
        assert_eq!(u.width_within(40, 8), 5);
    }

    #[test]
    fn widest_fitting_bisects_a_monotone_predicate() {
        for cut in 0..=20 {
            let w = widest_fitting(17, |w| w <= cut);
            assert_eq!(w, cut.clamp(1, 17), "cut {cut}");
        }
        assert_eq!(widest_fitting(0, |_| true), 1);
    }

    #[test]
    fn fit_width_aligned_uses_the_remaining_bytes() {
        let mut p = MemoryPlan::with_budget_bytes(1000 * F64_BYTES, "t");
        p.reserve("resident", 400, Lifetime::Resident);
        assert_eq!(p.fit_width_aligned(10, WidthRule::up_to(1000)), 60);
        let r = WidthRule {
            min: 1,
            max: 1000,
            align: 8,
        };
        assert_eq!(p.fit_width_aligned(10, r), 56);
    }

    #[test]
    fn peak_sums_resident_and_takes_largest_transient() {
        let mut p = MemoryPlan::with_budget_bytes(10 * GB, "t");
        p.reserve("resident_a", 1_000_000, Lifetime::Resident); // 8 MB
        p.reserve("resident_b", 2_000_000, Lifetime::Resident); // 16 MB
        p.reserve("scratch_small", 1_000_000, Lifetime::Transient); // 8 MB
        p.reserve("scratch_big", 5_000_000, Lifetime::Transient); // 40 MB
                                                                  // 8 + 16 resident, plus only the LARGEST transient (40), not both.
        assert_eq!(
            p.peak_bytes(),
            (1_000_000 + 2_000_000 + 5_000_000) * F64_BYTES
        );
    }

    #[test]
    fn per_worker_multiplies_by_worker_count() {
        // The 2026-07-13 RPA incident shape: scratch that is budget-blind
        // until you multiply by the fan-out.
        let mut one = MemoryPlan::with_budget_bytes(10 * GB, "t");
        one.reserve_per_worker("scratch", 1_000_000, 1);
        let mut twelve = MemoryPlan::with_budget_bytes(10 * GB, "t");
        twelve.reserve_per_worker("scratch", 1_000_000, 12);
        assert_eq!(twelve.peak_bytes(), 12 * one.peak_bytes());
    }

    #[test]
    fn check_fails_over_budget_and_names_the_largest_term() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "RI-MP2");
        p.reserve("small", 1_000, Lifetime::Resident);
        p.reserve("the_huge_one", 500_000_000, Lifetime::Resident); // 4 GB
        let err = p.check().unwrap_err().to_string();
        assert!(err.contains("RI-MP2"), "{err}");
        assert!(
            err.contains("the_huge_one"),
            "breakdown must name the term: {err}"
        );
        // Largest first, so the culprit is the first row of the breakdown.
        let huge = err.find("the_huge_one").unwrap();
        let small = err.find("small").unwrap();
        assert!(huge < small, "largest contributor must sort first: {err}");
    }

    #[test]
    fn check_passes_when_it_fits() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("a", 1_000_000, Lifetime::Resident); // 8 MB
        assert!(p.check().is_ok());
    }

    #[test]
    fn remaining_subtracts_what_is_declared() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        assert_eq!(p.remaining(), GB);
        p.reserve("a", 100_000_000 / F64_BYTES, Lifetime::Resident); // 100 MB
        assert_eq!(p.remaining(), GB - 100_000_000);
    }

    #[test]
    fn remaining_floors_at_zero_rather_than_wrapping() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("a", 10 * GB, Lifetime::Resident);
        assert_eq!(p.remaining(), 0, "must not wrap around to a huge budget");
    }

    #[test]
    fn fit_width_solves_the_panel_width() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("resident", 100_000_000 / F64_BYTES, Lifetime::Resident); // 100 MB
                                                                            // 900 MB left; each unit is 1000 f64 = 8000 bytes, 1 worker.
        assert_eq!(p.fit_width(1000, 1), 900_000_000 / 8000);
        // Doubling the workers halves the width.
        assert_eq!(p.fit_width(1000, 2), 900_000_000 / 16000);
    }

    #[test]
    fn fit_width_never_returns_zero() {
        let mut p = MemoryPlan::with_budget_bytes(1000, "t");
        p.reserve("hog", 10_000, Lifetime::Resident);
        assert_eq!(p.remaining(), 0);
        assert_eq!(
            p.fit_width(1_000_000, 8),
            1,
            "a zero width cannot make progress"
        );
    }

    #[test]
    fn alloc_rejects_an_undeclared_label() {
        let p = MemoryPlan::with_budget_bytes(GB, "t");
        let err = p
            .alloc2("never_reserved", (10, 10))
            .unwrap_err()
            .to_string();
        assert!(err.contains("never reserved"), "{err}");
    }

    #[test]
    fn alloc_rejects_a_shape_that_drifted_from_the_reservation() {
        // The LNO-coupled / RPA-incident defect class, made impossible: the
        // code allocates more than it declared, and says so at the site.
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("b_tensor", 100, Lifetime::Resident);
        let err = p.alloc2("b_tensor", (100, 100)).unwrap_err().to_string();
        assert!(err.contains("drifted"), "{err}");
        assert!(
            err.contains("reserved 100 elements but allocated 10000"),
            "{err}"
        );
    }

    #[test]
    fn alloc_succeeds_and_zeroes_when_the_shape_matches() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("m", 12, Lifetime::Resident);
        let a = p.alloc2("m", (3, 4)).unwrap();
        assert_eq!(a.shape(), &[3, 4]);
        assert!(a.iter().all(|&x| x == 0.0));

        p.reserve("v", 5, Lifetime::Resident);
        assert_eq!(p.alloc1("v", 5).unwrap().len(), 5);
        assert_eq!(p.alloc_vec("v", 5).unwrap().len(), 5);

        p.reserve("t3", 24, Lifetime::Resident);
        assert_eq!(p.alloc3("t3", (2, 3, 4)).unwrap().shape(), &[2, 3, 4]);
    }

    #[test]
    fn re_reserving_replaces_rather_than_double_counting() {
        // A routine that refines an estimate once truncation is known must not
        // be punished for it.
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("x", 1_000_000, Lifetime::Resident);
        p.reserve("x", 2_000_000, Lifetime::Resident);
        assert_eq!(p.peak_bytes(), 2_000_000 * F64_BYTES);
        assert_eq!(p.reservations().len(), 1);
    }

    #[test]
    fn sub_plan_inherits_only_the_remaining_headroom() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "outer");
        p.reserve("resident", 100_000_000 / F64_BYTES, Lifetime::Resident); // 100 MB
        let child = p.sub_plan("inner");
        assert_eq!(child.budget_bytes(), GB - 100_000_000);
        assert_eq!(child.label(), "inner");
    }

    #[test]
    fn sub_plan_check_fails_for_a_child_that_would_breach_the_parent() {
        // Two stages that each "fit" in isolation must not both pass.
        let mut p = MemoryPlan::with_budget_bytes(GB, "outer");
        p.reserve("resident", 900_000_000 / F64_BYTES, Lifetime::Resident); // 900 MB
        let mut child = p.sub_plan("inner");
        child.reserve("scratch", 500_000_000 / F64_BYTES, Lifetime::Resident); // 500 MB
        assert!(
            child.check().is_err(),
            "500 MB must not fit in the 100 MB the parent left"
        );
    }

    #[test]
    fn bytes_saturate_instead_of_wrapping_on_absurd_shapes() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("absurd", usize::MAX / 2, Lifetime::Resident);
        assert_eq!(
            p.peak_bytes(),
            usize::MAX,
            "must saturate, not wrap to something small"
        );
        assert!(p.check().is_err());
    }

    #[test]
    fn reserve_sized_honours_a_non_f64_element_size() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve_sized("idx", 1_000, 4, Lifetime::Resident, 1);
        assert_eq!(p.peak_bytes(), 4_000);
    }

    #[test]
    fn commit_without_a_pool_is_check_plus_an_inert_guard() {
        // TRIVIAL LIMIT: a plan with no pool behaves exactly as before.
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve("a", 1_000, Lifetime::Resident);
        let g = p.commit().expect("fits");
        assert!(g.is_inert());
        assert_eq!(g.bytes(), 0);

        let mut over = MemoryPlan::with_budget_bytes(1_000, "t");
        over.reserve("hog", 1_000_000, Lifetime::Resident);
        assert!(over.commit().is_err(), "commit must still enforce check()");
    }

    #[test]
    fn two_plans_against_one_pool_cannot_both_commit() {
        // THE property the pre-pool tree lacked. Two subsystems, one 4 GB
        // pool, 3 GB each: both `check()` (each was handed the whole ceiling)
        // but only one may `commit()`.
        let pool = MemoryPool::with_capacity_bytes(4 * GB);
        let mut a = MemoryPlan::from_pool(&pool, "DF 3-index");
        a.reserve("B(P|mn)", 3 * GB / F64_BYTES, Lifetime::Resident);
        let held = a.commit().expect("the first 3 GB fits a 4 GB pool");

        let mut b = MemoryPlan::from_pool(&pool, "KS grid AO cache");
        b.reserve("chi+dchi", 3 * GB / F64_BYTES, Lifetime::Resident);
        // from_pool already re-based b's ceiling on what is LEFT, so even
        // check() now refuses it.
        let err = b.commit().unwrap_err().to_string();
        assert!(err.contains("KS grid AO cache"), "{err}");

        // ...and once the first plane releases, the second fits.
        drop(held);
        let mut b2 = MemoryPlan::from_pool(&pool, "KS grid AO cache");
        b2.reserve("chi+dchi", 3 * GB / F64_BYTES, Lifetime::Resident);
        assert!(b2.commit().is_ok());
    }

    #[test]
    fn a_committed_plan_releases_its_bytes_on_drop() {
        let pool = MemoryPool::with_capacity_bytes(4 * GB);
        {
            let mut p = MemoryPlan::from_pool(&pool, "transient stage");
            p.reserve("scratch", 3 * GB / F64_BYTES, Lifetime::Transient);
            let _g = p.commit().unwrap();
            assert_eq!(pool.outstanding_bytes(), 3 * GB);
        }
        assert_eq!(pool.outstanding_bytes(), 0);
    }

    #[test]
    fn commit_charges_the_peak_not_the_sum_of_every_reservation() {
        // Transients do not coexist; charging their sum would be an
        // over-estimating guard, which is also a bug.
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let mut p = MemoryPlan::from_pool(&pool, "t");
        p.reserve("resident", GB / F64_BYTES, Lifetime::Resident);
        p.reserve("scratch_a", 2 * GB / F64_BYTES, Lifetime::Transient);
        p.reserve("scratch_b", 3 * GB / F64_BYTES, Lifetime::Transient);
        let _g = p.commit().unwrap();
        assert_eq!(
            pool.outstanding_bytes(),
            4 * GB,
            "1 resident + largest transient (3), not 1+2+3"
        );
    }

    #[test]
    fn from_pool_bases_the_ceiling_on_what_is_left_not_the_capacity() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let _held = pool.reserve("incumbent", 7 * GB).unwrap();
        let p = MemoryPlan::from_pool(&pool, "latecomer");
        assert_eq!(p.budget_bytes(), 3 * GB);
    }

    #[test]
    fn sub_plan_inherits_the_pool_so_a_child_commit_still_debits() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let mut parent = MemoryPlan::from_pool(&pool, "outer");
        parent.reserve("resident", GB / F64_BYTES, Lifetime::Resident);
        let mut child = parent.sub_plan("inner");
        assert!(child.pool().is_some(), "the pool must survive sub_plan");
        child.reserve("scratch", 2 * GB / F64_BYTES, Lifetime::Resident);
        let _g = child.commit().unwrap();
        assert_eq!(pool.outstanding_bytes(), 2 * GB);
    }

    #[test]
    fn zero_workers_is_treated_as_one() {
        let mut p = MemoryPlan::with_budget_bytes(GB, "t");
        p.reserve_per_worker("s", 1_000, 0);
        assert_eq!(p.peak_bytes(), 1_000 * F64_BYTES);
    }
}
