//! [`crate::memory::pool::MemoryPool`]: one process-global pool of bytes that allocations are
//! **debited** against, rather than a ceiling every call site re-reads.
//!
//! # Why this is not just `MemoryPlan`
//!
//! [`crate::memory::plan::MemoryPlan`] is the right *description* of a method's
//! allocations — named reservations, lifetimes, a breakdown report — and this
//! module deliberately does not reinvent any of that. But a plan is inert,
//! per-method, `Clone`, and mutated through `&mut self`. Three things it
//! structurally cannot do:
//!
//! 1. **Compose across subsystems.** Two plans built in two different crates
//!    against the same ceiling both pass `check()`. `sub_plan` composes only
//!    when one caller can hand the child to the other, which is exactly the
//!    threading that has not happened at ~50 sites.
//! 2. **Be shared across rayon workers.** `&mut self` reservations cannot come
//!    from worker threads.
//! 3. **Release.** A plan's reservation lives as long as the plan value. A
//!    transient buffer inside an SCF iteration has to give its bytes back, or
//!    an 80-iteration loop exhausts the pool on iteration two.
//!
//! So the pool is the *ledger* (atomic, shared, RAII) and the plan stays the
//! *description*. A `MemoryPlan` gains an optional handle to a pool
//! ([`crate::memory::plan::MemoryPlan::with_pool`]); when it has one, `check()` debits
//! the pool for the plan's projected peak and hands back a
//! [`crate::memory::pool::Reservation`] guard. When it has none, behaviour is exactly what it is
//! today — that is the trivial limit, and it is pinned by
//! `tests/mwe_pool_no_budget_is_a_noop.rs`.
//!
//! # The measured defect this fixes
//!
//! A 27-atom def2-SVP B3LYP RI-JK single point printed
//! `memory budget: 4.72 GiB [source: auto (0.8 × available RAM)]` and then
//! died at `MAXRSS 6.04 GiB` to a global (`CONSTRAINT_NONE`) OOM kill. Not one
//! gate had failed: the DF 3-index tensor asked "do I fit in 4.72 GiB?" (yes),
//! the grid AO cache asked "do I fit in 4.72 GiB?" (yes), and the process held
//! the sum. With a pool, whichever of those two asks second sees only what the
//! first left.
//!
//! # Cost
//!
//! One `fetch_update` on a single `AtomicUsize` per reservation, and one
//! `fetch_sub` on drop. Reservations happen per stage (and per batch at the
//! finest), not per loop iteration inside a GEMM, so this is not on a hot path
//! — but it is cheap enough to be. The per-plane name map is behind a `Mutex`
//! that is touched only on reserve/release, never on the fast path, and never
//! while the atomic is being updated.
//!
//! # Global vs threaded
//!
//! The pool is threaded explicitly wherever a config already carries a budget,
//! and is *additionally* installed in a process-global slot
//! ([`crate::memory::pool::install_global`]) by the CLI entry point. The global is what lets leaf
//! gates like `ferric_integrals::ao_grid::check_ao_grid_budget` — which take
//! no budget argument and are called from five crates — debit the same ledger
//! without threading a parameter through every intermediate signature. That is
//! a deliberate, bounded use of ambient state: the ambient thing is now a
//! *debited* ledger rather than a re-readable ceiling, so reading it twice
//! cannot hand out the same bytes twice.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::FerricError;

/// A process-global pool of budgeted bytes that reservations debit and
/// release.
///
/// Cheap to clone (`Arc` inside). Every clone refers to the same ledger.
#[derive(Debug, Clone)]
pub struct MemoryPool {
    inner: Arc<PoolInner>,
}

#[derive(Debug)]
struct PoolInner {
    /// The ceiling. Never changes for the life of the pool.
    capacity: usize,
    /// The budget the caller set for the run this pool serves, if one was.
    set_budget: Option<usize>,
    /// The numerical choices of the run ([`super::choices`]).
    choices: Mutex<Vec<super::choices::Choice>>,
    /// Bytes currently outstanding across all live reservations.
    outstanding: AtomicUsize,
    /// High-water mark of `outstanding`, for the end-of-run report.
    peak: AtomicUsize,
    /// label -> currently outstanding bytes under that label. Only touched on
    /// reserve/release, never on a compute path.
    by_label: Mutex<HashMap<String, usize>>,
    /// The part of `outstanding` held by evictable reservations
    /// ([`MemoryPool::reserve_evictable`]).
    evictable_bytes: AtomicUsize,
    /// Live evictable reservations, oldest first.
    evictable: Mutex<Vec<EvictEntry>>,
    /// Id source for evictable reservations.
    next_evict_id: AtomicUsize,
    /// The part of `outstanding` debited by [`MemoryPool::count`].
    counted: AtomicUsize,
    /// The most a run that went on over the capacity needed; 0 for none.
    over: AtomicUsize,
}

/// One live evictable reservation: what to call to free its data.
struct EvictEntry {
    id: usize,
    label: String,
    bytes: usize,
    evict: Box<dyn FnOnce() + Send>,
}

impl std::fmt::Debug for EvictEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvictEntry")
            .field("id", &self.id)
            .field("label", &self.label)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// An RAII handle to bytes debited from a [`MemoryPool`] for data that can
/// be recomputed: a cache.
///
/// The bytes count as outstanding, so the ledger stays honest, and as
/// available, so no sizing or admission decision sees less room than it would
/// without the cache. A [`MemoryPool::reserve`] that does not fit otherwise
/// evicts such reservations, oldest first: it calls their `evict` closure,
/// which frees the data, and then credits the bytes. Dropping the handle
/// credits the bytes without calling `evict`.
#[derive(Debug)]
pub struct EvictableReservation {
    pool: Option<MemoryPool>,
    id: usize,
    bytes: usize,
}

impl EvictableReservation {
    /// A handle against no pool (nothing installed): holds and evicts nothing.
    pub fn inert() -> Self {
        Self {
            pool: None,
            id: 0,
            bytes: 0,
        }
    }

    /// Bytes debited (0 when inert or already evicted).
    pub fn bytes(&self) -> usize {
        match self.pool.as_ref() {
            Some(p) if p.holds_evictable(self.id) => self.bytes,
            _ => 0,
        }
    }
}

impl Drop for EvictableReservation {
    fn drop(&mut self) {
        let Some(pool) = self.pool.take() else {
            return;
        };
        let entry = pool.take_evictable_entry(self.id);
        if let Some(e) = entry {
            pool.credit_evictable(&e.label, e.bytes);
        }
    }
}

/// An RAII handle to bytes debited from a [`crate::memory::pool::MemoryPool`].
///
/// Dropping it returns the bytes to the pool. This is the property a plain
/// ceiling check cannot have: a transient buffer inside an SCF iteration
/// releases when it goes out of scope, so an 80-iteration loop does not
/// exhaust the pool.
///
/// A reservation made against a pool-less (unbudgeted) context is *inert*: it
/// holds no pool, debits nothing, and releases nothing. That is the trivial
/// limit — see [`Reservation::is_inert`].
#[derive(Debug)]
pub struct Reservation {
    pool: Option<MemoryPool>,
    label: String,
    bytes: usize,
    /// Debited by [`MemoryPool::count`].
    counted: bool,
}

impl MemoryPool {
    /// A pool with an explicit capacity in bytes.
    pub fn with_capacity_bytes(capacity: usize) -> Self {
        Self::new(capacity, None)
    }

    fn new(capacity: usize, set_budget: Option<usize>) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                capacity,
                set_budget,
                choices: Mutex::new(Vec::new()),
                outstanding: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                by_label: Mutex::new(HashMap::new()),
                evictable_bytes: AtomicUsize::new(0),
                evictable: Mutex::new(Vec::new()),
                next_evict_id: AtomicUsize::new(1),
                counted: AtomicUsize::new(0),
                over: AtomicUsize::new(0),
            }),
        }
    }

    /// A pool whose capacity comes from the standard resolution chain
    /// (explicit config → `FERRIC_MEM_BUDGET_GB` → legacy env → cgroup/RAM
    /// auto-detect → 2 GiB fallback). See [`super::resolve_budget`].
    ///
    /// Call this **once**, at a process entry point, and
    /// [`crate::memory::pool::install_global`] it.
    pub fn resolve(explicit: Option<usize>) -> Self {
        Self::with_capacity_bytes(super::resolve_budget_bytes(explicit))
    }

    /// The ceiling, in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.inner.capacity
    }

    /// The budget the caller set for this run (an input file's or a keyword's),
    /// `None` when the capacity was auto-detected, came from the environment
    /// or was given as a bare number. While this pool is the process pool it
    /// is what [`super::resolve_budget`]`(None)` and
    /// [`super::numeric_budget`]`(None)` see, so a set budget reaches code
    /// that carries no configuration.
    pub fn set_budget_bytes(&self) -> Option<usize> {
        self.inner.set_budget
    }

    /// Run `f` on the run's recorded numerical choices.
    pub(super) fn with_choices<R>(
        &self,
        f: impl FnOnce(&mut Vec<super::choices::Choice>) -> R,
    ) -> R {
        f(&mut self.inner.choices.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Bytes currently held by live reservations.
    pub fn outstanding_bytes(&self) -> usize {
        self.inner.outstanding.load(Ordering::Acquire)
    }

    /// High-water mark of [`outstanding_bytes`](Self::outstanding_bytes) over
    /// the life of the pool.
    pub fn peak_bytes(&self) -> usize {
        self.inner.peak.load(Ordering::Acquire)
    }

    /// Capacity minus what is outstanding, floored at zero.
    ///
    /// This is the number a gate should compare against — NOT
    /// [`capacity_bytes`](Self::capacity_bytes), which is the whole point of
    /// the pool.
    ///
    /// Bytes held by evictable reservations count as available: a reservation
    /// that needs them evicts them ([`EvictableReservation`]).
    pub fn available_bytes(&self) -> usize {
        self.inner
            .capacity
            .saturating_sub(self.inner.outstanding.load(Ordering::Acquire))
            .saturating_add(self.inner.evictable_bytes.load(Ordering::Acquire))
            .min(self.inner.capacity)
    }

    /// Debit `bytes` under `label` for recomputable data, if they fit in what
    /// is free without evicting anything; `None` otherwise. `evict` frees the
    /// data when a later [`reserve`](Self::reserve) needs the bytes; it runs
    /// on that caller's thread, without any pool lock held.
    pub fn reserve_evictable(
        &self,
        label: &str,
        bytes: usize,
        evict: Box<dyn FnOnce() + Send>,
    ) -> Option<EvictableReservation> {
        let cap = self.inner.capacity;
        let id = self.inner.next_evict_id.fetch_add(1, Ordering::AcqRel);
        // The entry is listed before the bytes are debited, under the list
        // lock, so a concurrent eviction never credits bytes not yet debited.
        let mut list = self
            .inner
            .evictable
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        #[allow(deprecated)]
        let outcome =
            self.inner
                .outstanding
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    let next = cur.saturating_add(bytes);
                    (next <= cap).then_some(next)
                });
        let prev = outcome.ok()?;
        self.inner
            .evictable_bytes
            .fetch_add(bytes, Ordering::AcqRel);
        self.inner
            .peak
            .fetch_max(prev.saturating_add(bytes), Ordering::AcqRel);
        if let Ok(mut m) = self.inner.by_label.lock() {
            *m.entry(label.to_string()).or_insert(0) += bytes;
        }
        list.push(EvictEntry {
            id,
            label: label.to_string(),
            bytes,
            evict,
        });
        Some(EvictableReservation {
            pool: Some(self.clone()),
            id,
            bytes,
        })
    }

    /// Bytes currently held by evictable reservations.
    pub fn evictable_bytes(&self) -> usize {
        self.inner.evictable_bytes.load(Ordering::Acquire)
    }

    fn holds_evictable(&self, id: usize) -> bool {
        self.inner
            .evictable
            .lock()
            .map(|l| l.iter().any(|e| e.id == id))
            .unwrap_or(false)
    }

    fn take_evictable_entry(&self, id: usize) -> Option<EvictEntry> {
        let mut list = self
            .inner
            .evictable
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let i = list.iter().position(|e| e.id == id)?;
        Some(list.remove(i))
    }

    /// Credit an evictable reservation's bytes back.
    fn credit_evictable(&self, label: &str, bytes: usize) {
        self.inner
            .evictable_bytes
            .fetch_sub(bytes, Ordering::AcqRel);
        self.release(label, bytes);
    }

    /// Evict the oldest evictable reservations until `need` bytes are free or
    /// none is left. Returns whether anything was evicted.
    fn evict_for(&self, need: usize, cap: usize) -> bool {
        let victims: Vec<EvictEntry> = {
            let mut list = self
                .inner
                .evictable
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let free = cap.saturating_sub(self.inner.outstanding.load(Ordering::Acquire));
            let held: usize = list.iter().map(|e| e.bytes).sum();
            if free.saturating_add(held) < need {
                // Evicting everything would not make room: keep the caches.
                return false;
            }
            let mut freed = 0usize;
            let mut n = 0;
            while n < list.len() && free.saturating_add(freed) < need {
                freed = freed.saturating_add(list[n].bytes);
                n += 1;
            }
            list.drain(..n).collect()
        };
        let any = !victims.is_empty();
        for e in victims {
            (e.evict)();
            self.credit_evictable(&e.label, e.bytes);
        }
        any
    }

    /// Debit `bytes` under `label`, returning an RAII guard that credits them
    /// back on drop.
    ///
    /// Fails with a typed error naming the plane, the shortfall, and the
    /// current occupancy breakdown when the pool cannot cover the request.
    /// Never panics, never truncates silently.
    ///
    /// Thread-safe: concurrent callers contend on one `fetch_update`, so two
    /// workers each asking for 3 GiB of a 4.72 GiB pool cannot both succeed.
    ///
    /// When the request does not fit, evictable reservations are evicted
    /// (oldest first) and the request is tried again.
    ///
    /// Bytes under [`count`](Self::count) are not held against the request: a
    /// run is not refused because of them.
    pub fn reserve(&self, label: &str, bytes: usize) -> Result<Reservation, FerricError> {
        let excused = self.counted_bytes();
        self.reserve_below(label, bytes, self.inner.capacity.saturating_add(excused))
    }

    /// [`reserve`](Self::reserve) with everything outstanding, the request
    /// included, held to `cap`.
    fn reserve_below(
        &self,
        label: &str,
        bytes: usize,
        cap: usize,
    ) -> Result<Reservation, FerricError> {
        match self.reserve_once(label, bytes, cap) {
            Err(e) if self.evict_for(bytes, cap) => {
                self.reserve_once(label, bytes, cap).map_err(|_| e)
            }
            r => r,
        }
    }

    /// Debit `bytes` under `label` whatever is left, for memory the run holds
    /// either way: refusing it would end a run that completes, leaving it out
    /// would hide it.
    ///
    /// The bytes are outstanding, so they show in
    /// [`peak_bytes`](Self::peak_bytes) and lower
    /// [`available_bytes`](Self::available_bytes): whatever can go to disk or run
    /// narrower decides with them, and [`try_reserve`](Self::try_reserve)
    /// declines because of them. [`reserve`](Self::reserve) does not refuse
    /// because of them. When the total passes the capacity the run goes on, and
    /// says so ([`super::choices::go_on_over_budget`]).
    pub fn count(&self, label: &str, bytes: usize) -> Reservation {
        // Excused before it is outstanding, so that no concurrent `reserve` is
        // refused because of it.
        self.inner.counted.fetch_add(bytes, Ordering::AcqRel);
        let prev = self.inner.outstanding.fetch_add(bytes, Ordering::AcqRel);
        self.debited(label, bytes, prev, true)
    }

    /// The part of [`outstanding_bytes`](Self::outstanding_bytes) under
    /// [`count`](Self::count).
    pub fn counted_bytes(&self) -> usize {
        self.inner.counted.load(Ordering::Acquire)
    }

    /// What a [`reserve`](Self::reserve) can still take:
    /// [`available_bytes`](Self::available_bytes) without the counted bytes held
    /// against it. For a choice that refuses, or that moves the last digits.
    pub fn reservable_bytes(&self) -> usize {
        let held = self
            .outstanding_bytes()
            .saturating_sub(self.counted_bytes())
            .saturating_sub(self.evictable_bytes());
        self.inner.capacity.saturating_sub(held)
    }

    /// The most the run needed when it went on over the capacity
    /// ([`count`](Self::count)); `None` when it never did.
    pub fn over_budget_bytes(&self) -> Option<usize> {
        Some(self.inner.over.load(Ordering::Acquire)).filter(|&b| b > 0)
    }

    /// Note a need of `bytes` over the capacity. Returns the one noted before
    /// (0 for none), or `None` when that was no smaller.
    pub(super) fn note_over(&self, bytes: usize) -> Option<usize> {
        let before = self.inner.over.fetch_max(bytes, Ordering::AcqRel);
        (bytes > before).then_some(before)
    }

    /// The books of a debit already added to `outstanding`, which was `prev`.
    fn debited(&self, label: &str, bytes: usize, prev: usize, counted: bool) -> Reservation {
        let now = prev.saturating_add(bytes);
        self.inner.peak.fetch_max(now, Ordering::AcqRel);
        if let Ok(mut m) = self.inner.by_label.lock() {
            *m.entry(label.to_string()).or_insert(0) += bytes;
        }
        let held = now.saturating_sub(self.evictable_bytes());
        if held > self.inner.capacity {
            super::choices::pool_went_over(self, held);
        }
        Reservation {
            pool: Some(self.clone()),
            label: label.to_string(),
            bytes,
            counted,
        }
    }

    fn reserve_once(
        &self,
        label: &str,
        bytes: usize,
        cap: usize,
    ) -> Result<Reservation, FerricError> {
        // REFUSE when the request would exceed the ceiling. `Some(next)`
        // unconditionally (the shape this had while it was being written)
        // makes `fetch_update` always succeed, which makes the `Err` arm below
        // dead code and the pool purely advisory -- the exact defect this type
        // exists to fix. The CAS loop is what makes the check atomic against
        // concurrent reservations from rayon workers: two threads that each
        // fit individually cannot both commit past the ceiling.
        // `fetch_update` is deprecated in favour of `try_update` on newer Rust;
        // keep the old name so older toolchains still build.
        #[allow(deprecated)]
        let outcome =
            self.inner
                .outstanding
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    let next = cur.saturating_add(bytes);
                    (next <= cap).then_some(next)
                });
        match outcome {
            Ok(prev) => Ok(self.debited(label, bytes, prev, false)),
            Err(cur) => Err(FerricError::MemoryExhausted(format!(
                "memory pool exhausted: \"{label}\" needs {:.3} GB but only {:.3} GB of the \
                 {:.3} GB pool is free (short by {:.3} GB) — raise [memory] budget_gb / \
                 FERRIC_MEM_BUDGET_GB, or shrink the system\n{}",
                bytes as f64 / 1e9,
                cap.saturating_sub(cur) as f64 / 1e9,
                self.inner.capacity as f64 / 1e9,
                bytes.saturating_sub(cap.saturating_sub(cur)) as f64 / 1e9,
                self.occupancy_report(),
            ))),
        }
    }

    /// [`reserve`](Self::reserve) that returns `None` instead of an error when
    /// the request does not fit.
    ///
    /// For gates that have a legitimate fallback (batch the grid, spill the
    /// tensor to disk) rather than a hard failure. Counted bytes
    /// ([`count`](Self::count)) are held against it.
    pub fn try_reserve(&self, label: &str, bytes: usize) -> Option<Reservation> {
        self.reserve_below(label, bytes, self.inner.capacity).ok()
    }

    /// The largest `k` for which `k × per_unit_bytes` fits in what is
    /// currently available. At least 1 — a zero width cannot make progress,
    /// and a caller that genuinely does not fit should be failing
    /// [`reserve`](Self::reserve), not looping forever on empty batches.
    pub fn fit_units(&self, per_unit_bytes: usize) -> usize {
        if per_unit_bytes == 0 {
            return 1;
        }
        (self.available_bytes() / per_unit_bytes).max(1)
    }

    /// Who is holding what, largest first.
    pub fn occupancy_report(&self) -> String {
        let mut s = format!(
            "  memory pool: {:.3} GB outstanding of {:.3} GB (peak {:.3} GB)\n",
            self.outstanding_bytes() as f64 / 1e9,
            self.inner.capacity as f64 / 1e9,
            self.peak_bytes() as f64 / 1e9,
        );
        let Ok(m) = self.inner.by_label.lock() else {
            s.push_str("    <occupancy map poisoned>\n");
            return s;
        };
        let mut rows: Vec<(&String, &usize)> = m.iter().filter(|&(_, &b)| b > 0).collect();
        rows.sort_by_key(|(l, b)| (std::cmp::Reverse(**b), (*l).clone()));
        for (label, bytes) in rows {
            s.push_str(&format!(
                "    {:>10.3} GB  {}\n",
                *bytes as f64 / 1e9,
                label
            ));
        }
        s
    }

    fn release(&self, label: &str, bytes: usize) {
        // saturating_sub, not wrapping: a double-release (which the type
        // system makes hard but not impossible across a mem::forget) must not
        // wrap the ledger to a near-infinite occupancy that refuses everything.
        // `fetch_update` is deprecated in favour of `try_update` on newer Rust;
        // keep the old name so older toolchains still build.
        #[allow(deprecated)]
        let _ = self
            .inner
            .outstanding
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(bytes))
            });
        if let Ok(mut m) = self.inner.by_label.lock() {
            if let Some(e) = m.get_mut(label) {
                *e = e.saturating_sub(bytes);
                if *e == 0 {
                    m.remove(label);
                }
            }
        }
    }
}

impl Reservation {
    /// A reservation that holds nothing, against no pool. Dropping it does
    /// nothing. This is what every gate produces when no pool is installed,
    /// and it is what makes the unbudgeted path bit-identical to today.
    pub fn inert(label: impl Into<String>) -> Self {
        Self {
            pool: None,
            label: label.into(),
            bytes: 0,
            counted: false,
        }
    }

    /// True when this reservation is not backed by a pool.
    pub fn is_inert(&self) -> bool {
        self.pool.is_none()
    }

    /// Bytes debited (0 when inert).
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The plane name this was reserved under.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Credit `bytes` of this debit to `pool`, the one it came from.
    fn credit(&self, pool: &MemoryPool, bytes: usize) {
        pool.release(&self.label, bytes);
        if self.counted {
            pool.inner.counted.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    /// Keep `bytes` of the reservation and give the rest back: the plane
    /// shrank in place. Never grows it.
    pub fn shrink_to(&mut self, bytes: usize) {
        if let Some(pool) = &self.pool {
            let freed = self.bytes.saturating_sub(bytes);
            self.credit(pool, freed);
            self.bytes -= freed;
        }
    }

    /// Give the bytes back now rather than at end of scope. Idempotent.
    pub fn release_now(&mut self) {
        if let Some(pool) = self.pool.take() {
            self.credit(&pool, self.bytes);
            self.bytes = 0;
        }
    }
}

impl Drop for Reservation {
    /// Credit the reservation back to THE POOL IT CAME FROM.
    ///
    /// `self.pool` is a clone holding its own `Arc<PoolInner>`, so this
    /// releases into the originating pool even if the process-global slot has
    /// since been cleared or replaced. That is the semantics
    /// `an_installed_pool_does_not_leak_capacity_across_clears` asserts: a
    /// guard must never credit an unrelated pool.
    ///
    /// An `inert` reservation (no pool installed) has `pool: None` and is a
    /// no-op here, which is what keeps the no-budget path bit-identical.
    ///
    /// This body was EMPTY while the type was being written, so nothing was
    /// ever credited back: `outstanding` only ever grew, and a long SCF loop
    /// would exhaust the pool on transient buffers that had already been
    /// freed. Measured by its own test -- dropping a 3 GB guard left
    /// `outstanding_bytes()` at 3_000_000_000 instead of 0.
    fn drop(&mut self) {
        let Some(pool) = self.pool.take() else {
            return;
        };
        let bytes = self.bytes;
        // saturating_sub, not wrapping: a double-release would otherwise wrap
        // to a huge outstanding value and lock the pool out permanently.
        // `fetch_update` is deprecated in favour of `try_update` on newer Rust;
        // keep the old name so older toolchains still build.
        #[allow(deprecated)]
        let _ = pool
            .inner
            .outstanding
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(bytes))
            });
        if self.counted {
            pool.inner.counted.fetch_sub(bytes, Ordering::AcqRel);
        }
        // Scoped so the MutexGuard is released before `pool` goes out of
        // scope at the end of this body.
        if let Ok(mut m) = pool.inner.by_label.lock() {
            if let Some(slot) = m.get_mut(&self.label) {
                *slot = slot.saturating_sub(bytes);
                if *slot == 0 {
                    m.remove(&self.label);
                }
            }
            drop(m);
        }
        // `peak` is deliberately NOT decremented: it is a high-water mark for
        // the end-of-run report, not a live gauge.
        drop(pool);
    }
}

/// The process-global pool slot.
///
/// `RwLock<Option<..>>` rather than `OnceLock<..>` so tests can install and
/// clear a pool; production installs once at the entry point and never
/// touches it again. The `OnceLock` wrapper makes first access lock-free-ish
/// and avoids a `lazy_static` dependency.
fn global_slot() -> &'static RwLock<Option<MemoryPool>> {
    static SLOT: OnceLock<RwLock<Option<MemoryPool>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(None))
}

/// Install `pool` as the process-global pool, returning whatever was there.
///
/// Call this ONCE, at the entry point (CLI arm, Python binding, driver).
pub fn install_global(pool: MemoryPool) -> Option<MemoryPool> {
    match global_slot().write() {
        Ok(mut g) => g.replace(pool),
        Err(_) => None,
    }
}

/// Remove the process-global pool, returning it. After this, every gate is
/// back to its unbudgeted (inert) behaviour.
pub fn clear_global() -> Option<MemoryPool> {
    match global_slot().write() {
        Ok(mut g) => g.take(),
        Err(_) => None,
    }
}

/// The process-global pool, if one has been installed.
pub fn global() -> Option<MemoryPool> {
    global_slot().read().ok().and_then(|g| g.clone())
}

/// Debit the process-global pool if one is installed; otherwise return an
/// inert reservation.
///
/// This is the shape every migrated gate uses. With no pool installed it is a
/// pure no-op that cannot fail, which is the trivial-limit anchor.
pub fn reserve_global(label: &str, bytes: usize) -> Result<Reservation, FerricError> {
    match global() {
        Some(pool) => pool.reserve(label, bytes),
        None => Ok(Reservation::inert(label)),
    }
}

/// [`reserve_global`] with a fallback: `None` when a pool is installed and the
/// request does not fit; `Some(inert)` when no pool is installed.
///
/// For gates whose over-budget answer is "batch it", not "fail".
pub fn try_reserve_global(label: &str, bytes: usize) -> Option<Reservation> {
    match global() {
        Some(pool) => pool.try_reserve(label, bytes),
        None => Some(Reservation::inert(label)),
    }
}

/// [`MemoryPool::count`] against the process-global pool; inert without one.
pub fn count_global(label: &str, bytes: usize) -> Reservation {
    global().map_or_else(|| Reservation::inert(label), |p| p.count(label, bytes))
}

/// [`MemoryPool::reservable_bytes`] of the global pool, `None` without one.
pub fn global_reservable_bytes() -> Option<usize> {
    global().map(|p| p.reservable_bytes())
}

/// [`MemoryPool::reserve_evictable`] against the process-global pool. With no
/// pool installed, an inert handle (the data is kept unbudgeted, as every other
/// plane is then).
pub fn reserve_evictable_global(
    label: &str,
    bytes: usize,
    evict: Box<dyn FnOnce() + Send>,
) -> Option<EvictableReservation> {
    match global() {
        Some(pool) => pool.reserve_evictable(label, bytes, evict),
        None => Some(EvictableReservation::inert()),
    }
}

/// What the global pool has left, or `None` when no pool is installed.
///
/// A gate that needs to *size* something (a batch width) rather than admit it
/// uses this; `None` means "unbudgeted, keep doing what you did before".
pub fn global_available_bytes() -> Option<usize> {
    global().map(|p| p.available_bytes())
}

impl MemoryPool {
    /// True when `self` and `other` are the same ledger (clones of one pool).
    pub fn same_pool(&self, other: &MemoryPool) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Resolve the budget from `explicit` (the standard chain, see
/// [`super::resolve_budget`]), install a pool of exactly that capacity as the
/// process-global pool, and return the resolution (for the audit line).
///
/// The one install path of a run (the CLI, and the Python bindings through
/// [`PoolScope`]), so the printed ceiling and the enforced ledger come from
/// the same resolution. The pool carries a budget the caller set
/// ([`MemoryPool::set_budget_bytes`]). An auto-detected capacity is the
/// smaller of the process's kept reading and live memory, so a long session
/// admits no more than is free now.
pub fn install_resolved_global(explicit: Option<usize>) -> (super::BudgetResolution, MemoryPool) {
    let mut resolution = super::resolve_budget(explicit);
    resolution.bytes = resolution.bytes.min(super::live_if_auto(resolution).bytes);
    let set = (resolution.source == super::BudgetSource::Explicit).then_some(resolution.bytes);
    let pool = MemoryPool::new(resolution.bytes, set);
    install_global(pool.clone());
    (resolution, pool)
}

/// How many [`PoolScope`]s are live, and the pool the outermost one installed
/// (`None` when it joined a pool someone else installed, e.g. the CLI's).
#[derive(Default)]
struct ScopeState {
    live: usize,
    ours: Option<MemoryPool>,
}

fn scope_state() -> &'static Mutex<ScopeState> {
    static STATE: OnceLock<Mutex<ScopeState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(ScopeState::default()))
}

/// A scoped installation of the process-global pool, for library entry points
/// (the Python bindings) that, unlike the CLI, are not a whole process.
///
/// # Semantics
///
/// There is ONE ledger per process, because the gates that debit it run on
/// rayon workers shared by every caller (a thread-local pool could not reach
/// them).
///
/// - **Outermost scope, no pool installed:** resolves `explicit` through the
///   standard chain ([`install_resolved_global`], the CLI's path) and installs
///   that pool. When the last live scope drops, the slot is cleared again,
///   provided it still holds this pool.
/// - **A pool is already installed** (a scope is live on this or another
///   thread, or the CLI / a test installed one): the new scope JOINS it. It
///   installs nothing, its own `explicit` does not resize the ledger, and its
///   reservations debit the shared pool. So a nested call (a driver calling
///   another driver, the free-atom SCFs inside a property, a `fock_hook`
///   callback that calls back into ferric) and concurrent calls from several
///   threads together never hold more than the first scope's capacity. The
///   joiner's own budget still bounds every allocation sized from its method
///   config.
/// - Entering and leaving take a mutex for the bookkeeping only; nothing is
///   held while the caller computes, so nesting cannot deadlock.
///
/// Dropping a scope never touches a pool it did not install, and a
/// [`Reservation`] still credits the pool it came from after the slot is
/// cleared.
#[derive(Debug)]
#[must_use = "the pool is uninstalled when the scope is dropped"]
pub struct PoolScope {
    pool: MemoryPool,
    installed: bool,
}

impl PoolScope {
    /// Enter a scope; see the type docs for the join-or-install rule.
    pub fn enter(explicit: Option<usize>) -> Self {
        let mut st = scope_state().lock().unwrap_or_else(|e| e.into_inner());
        let (pool, installed) = match global() {
            Some(p) => (p, false),
            None => {
                let (_, p) = install_resolved_global(explicit);
                // A slot emptied under a live scope (a test's
                // `clear_global`) is refilled; the new pool becomes the one
                // the last scope clears.
                st.ours = Some(p.clone());
                (p, true)
            }
        };
        st.live += 1;
        Self { pool, installed }
    }

    /// The ledger this scope debits.
    pub fn pool(&self) -> &MemoryPool {
        &self.pool
    }

    /// True when this scope installed the pool (rather than joining one).
    pub fn installed(&self) -> bool {
        self.installed
    }
}

impl Drop for PoolScope {
    fn drop(&mut self) {
        let mut st = scope_state().lock().unwrap_or_else(|e| e.into_inner());
        st.live = st.live.saturating_sub(1);
        let mut closed = false;
        if st.live == 0 {
            if let Some(ours) = st.ours.take() {
                // Clear only our own pool: one installed since by someone
                // else (the CLI, a test) is theirs to remove.
                let mut slot = match global_slot().write() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                if slot.as_ref().is_some_and(|p| p.same_pool(&ours)) {
                    *slot = None;
                }
                closed = true;
            }
        }
        drop(st);
        if closed {
            // The entry point is over and its reservations are released, but
            // glibc keeps the freed blocks below its mmap threshold (the XC
            // grid's AO batches, most of the per-build scratch) in its arenas,
            // uncharged to any pool. A budget gate trims them only when it
            // reads RSS or `MemAvailable`, which an explicit budget never
            // does, so the next call in this Python process held them beside
            // its own whole budget. MEASURED, C12H26 wB97X/def2-SVP
            // (rsh_sr_exchange="link", memory_budget_gb=4) three times in one
            // process: RSS 0.76 GB after each call with nothing reserved, peak
            // 1.54 GB on the first call and 2.20 GB on the second. One trim per
            // call costs ~50 ms per GB released.
            super::sys::release_free_heap();
            SCOPE_CLOSE_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

static SCOPE_CLOSE_TRIMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many times closing the outermost [`PoolScope`] that installed its pool
/// handed the free heap back. Test hook.
#[doc(hidden)]
pub fn scope_close_trims_for_test() -> usize {
    SCOPE_CLOSE_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Number of live [`PoolScope`]s (0 when none is open). For tests and
/// diagnostics.
pub fn live_scopes() -> usize {
    scope_state().lock().unwrap_or_else(|e| e.into_inner()).live
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: usize = 1_000_000_000;

    #[test]
    fn two_reservations_summing_past_the_pool_cannot_both_succeed() {
        // THE property the pre-pool code lacked: a 4.72 GiB pool, two
        // subsystems asking 3 GiB each. Both passed before; the second must
        // fail now.
        let pool = MemoryPool::with_capacity_bytes(4_720 * GB / 1000);
        let _a = pool.reserve("DF 3-index", 3 * GB).expect("first fits");
        let err = pool.reserve("KS grid AO cache", 3 * GB).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("KS grid AO cache"), "{msg}");
        assert!(msg.contains("short by"), "{msg}");
        // The breakdown names the incumbent, so the report says WHICH plane is
        // dominant.
        assert!(msg.contains("DF 3-index"), "{msg}");
    }

    #[test]
    fn a_shrunk_reservation_holds_and_then_releases_what_it_kept() {
        let pool = MemoryPool::with_capacity_bytes(4 * GB);
        let mut r = pool.reserve("tensor", 3 * GB).unwrap();
        r.shrink_to(GB);
        assert_eq!((r.bytes(), pool.available_bytes()), (GB, 3 * GB));
        r.shrink_to(2 * GB);
        assert_eq!(r.bytes(), GB, "never grows");
        drop(r);
        assert_eq!(pool.available_bytes(), 4 * GB);
    }

    #[test]
    fn a_reservation_releases_on_drop() {
        let pool = MemoryPool::with_capacity_bytes(4 * GB);
        {
            let _r = pool.reserve("transient", 3 * GB).unwrap();
            assert_eq!(pool.outstanding_bytes(), 3 * GB);
            assert!(pool.reserve("other", 3 * GB).is_err());
        }
        assert_eq!(pool.outstanding_bytes(), 0);
        // Same request now succeeds — a long SCF loop is not spuriously
        // exhausted.
        assert!(pool.reserve("other", 3 * GB).is_ok());
    }

    #[test]
    fn peak_records_the_high_water_mark_after_release() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        {
            let _a = pool.reserve("a", 3 * GB).unwrap();
            let _b = pool.reserve("b", 4 * GB).unwrap();
            assert_eq!(pool.outstanding_bytes(), 7 * GB);
        }
        assert_eq!(pool.outstanding_bytes(), 0);
        assert_eq!(pool.peak_bytes(), 7 * GB, "peak must survive the release");
    }

    #[test]
    fn concurrent_reservations_do_not_oversubscribe() {
        use std::sync::atomic::AtomicUsize;
        // 8 threads each asking for a fifth of the pool: at most 5 can win,
        // and the ledger must never exceed capacity.
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let granted = Arc::new(AtomicUsize::new(0));
        let held: Mutex<Vec<Reservation>> = Mutex::new(Vec::new());
        rayon::scope(|s| {
            for i in 0..8 {
                let pool = pool.clone();
                let granted = granted.clone();
                let held = &held;
                s.spawn(move |_| {
                    if let Ok(r) = pool.reserve(&format!("w{i}"), 2 * GB) {
                        granted.fetch_add(1, Ordering::SeqCst);
                        held.lock().unwrap().push(r);
                    }
                });
            }
        });
        let n = granted.load(Ordering::SeqCst);
        assert_eq!(n, 5, "exactly capacity/request may be granted, got {n}");
        assert!(
            pool.outstanding_bytes() <= pool.capacity_bytes(),
            "ledger oversubscribed: {} > {}",
            pool.outstanding_bytes(),
            pool.capacity_bytes()
        );
        drop(held);
        assert_eq!(pool.outstanding_bytes(), 0);
    }

    #[test]
    fn an_inert_reservation_debits_nothing_and_cannot_fail() {
        let r = Reservation::inert("nothing");
        assert!(r.is_inert());
        assert_eq!(r.bytes(), 0);
        drop(r);
    }

    #[test]
    fn available_is_capacity_minus_outstanding_not_capacity() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        assert_eq!(pool.available_bytes(), 10 * GB);
        let _a = pool.reserve("a", 6 * GB).unwrap();
        assert_eq!(
            pool.available_bytes(),
            4 * GB,
            "available must be DEBITED, not re-read as the ceiling"
        );
    }

    #[test]
    fn fit_units_shrinks_as_the_pool_fills_and_never_returns_zero() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        assert_eq!(pool.fit_units(GB), 10);
        let _a = pool.reserve("a", 7 * GB).unwrap();
        assert_eq!(pool.fit_units(GB), 3);
        let _b = pool.reserve("b", 3 * GB).unwrap();
        assert_eq!(pool.available_bytes(), 0);
        assert_eq!(pool.fit_units(GB), 1, "a zero width cannot make progress");
    }

    #[test]
    fn release_now_is_idempotent() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let mut r = pool.reserve("a", 5 * GB).unwrap();
        r.release_now();
        assert_eq!(pool.outstanding_bytes(), 0);
        r.release_now();
        assert_eq!(
            pool.outstanding_bytes(),
            0,
            "double release must not wrap the ledger"
        );
    }

    #[test]
    fn an_over_capacity_request_fails_rather_than_saturating() {
        let pool = MemoryPool::with_capacity_bytes(GB);
        let err = pool.reserve("absurd", usize::MAX).unwrap_err().to_string();
        assert!(err.contains("absurd"), "{err}");
        assert_eq!(
            pool.outstanding_bytes(),
            0,
            "a failed reserve debits nothing"
        );
    }

    #[test]
    fn try_reserve_returns_none_instead_of_erroring() {
        let pool = MemoryPool::with_capacity_bytes(GB);
        // Bind the guard: a temporary would drop (and credit) immediately,
        // making the second request fit and the test vacuous.
        let _held = pool.try_reserve("fits", GB / 2).expect("half fits");
        assert!(pool.try_reserve("does not", GB).is_none());
    }

    #[test]
    fn occupancy_report_sorts_the_dominant_plane_first() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let _small = pool.reserve("small_plane", GB).unwrap();
        let _big = pool.reserve("dominant_plane", 5 * GB).unwrap();
        let rep = pool.occupancy_report();
        let big = rep.find("dominant_plane").unwrap();
        let small = rep.find("small_plane").unwrap();
        assert!(big < small, "dominant plane must sort first:\n{rep}");
    }

    #[test]
    fn same_label_twice_accumulates_and_unwinds() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let a = pool.reserve("batch", GB).unwrap();
        let b = pool.reserve("batch", 2 * GB).unwrap();
        assert!(pool.occupancy_report().contains("3.000 GB  batch"));
        drop(b);
        assert_eq!(pool.outstanding_bytes(), GB);
        drop(a);
        assert_eq!(pool.outstanding_bytes(), 0);
        assert!(!pool.occupancy_report().contains("batch"));
    }

    /// An evictable reservation is debited (the ledger is honest) but counts
    /// as available, so a decision made against `available_bytes` is the one
    /// it would be without the cache. FAILS if `available_bytes` stops adding
    /// the evictable bytes back.
    #[test]
    fn evictable_bytes_are_debited_but_count_as_available() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let _firm = pool.reserve("firm", 4 * GB).unwrap();
        let before = pool.available_bytes();
        let h = pool
            .reserve_evictable("cache", 3 * GB, Box::new(|| {}))
            .expect("fits");
        assert_eq!(pool.outstanding_bytes(), 7 * GB);
        assert_eq!(pool.evictable_bytes(), 3 * GB);
        assert_eq!(pool.available_bytes(), before);
        assert_eq!(h.bytes(), 3 * GB);
        drop(h);
        assert_eq!(pool.outstanding_bytes(), 4 * GB);
        assert_eq!(pool.evictable_bytes(), 0);
    }

    /// A reservation that fits only without the cache evicts it: the evict
    /// closure runs (the data is freed) before the bytes are handed out.
    /// FAILS if `reserve` does not evict (the request errors) or credits the
    /// bytes without calling `evict`.
    #[test]
    fn a_reservation_that_needs_the_bytes_evicts_the_cache() {
        use std::sync::atomic::AtomicBool;
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let freed = Arc::new(AtomicBool::new(false));
        let f = freed.clone();
        let h = pool
            .reserve_evictable(
                "cache",
                6 * GB,
                Box::new(move || f.store(true, Ordering::SeqCst)),
            )
            .unwrap();
        let r = pool
            .reserve("big", 8 * GB)
            .expect("fits once the cache is evicted");
        assert!(freed.load(Ordering::SeqCst), "evict was not called");
        assert_eq!(pool.outstanding_bytes(), 8 * GB);
        assert_eq!(pool.evictable_bytes(), 0);
        assert_eq!(h.bytes(), 0, "an evicted handle holds nothing");
        drop(h); // credits nothing a second time
        assert_eq!(pool.outstanding_bytes(), 8 * GB);
        drop(r);
        assert_eq!(pool.outstanding_bytes(), 0);
    }

    /// A request that fits without evicting, or would not fit even after
    /// evicting everything, leaves the cache in place.
    #[test]
    fn eviction_happens_only_when_it_makes_room() {
        use std::sync::atomic::AtomicBool;
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let freed = Arc::new(AtomicBool::new(false));
        let f = freed.clone();
        let _h = pool
            .reserve_evictable(
                "cache",
                2 * GB,
                Box::new(move || f.store(true, Ordering::SeqCst)),
            )
            .unwrap();
        let small = pool.reserve("small", 5 * GB).unwrap();
        assert!(
            !freed.load(Ordering::SeqCst),
            "evicted although the request fit"
        );
        assert!(pool.reserve("huge", 9 * GB).is_err());
        assert!(
            !freed.load(Ordering::SeqCst),
            "evicted for a request that cannot fit"
        );
        drop(small);
        assert!(pool
            .reserve_evictable("too big", 9 * GB, Box::new(|| {}))
            .is_none());
    }

    /// Counted bytes are in the peak, turn a request with a fallback away and
    /// refuse none without one. Planted mistakes: `reserve` in place of `count`
    /// refuses `firm`; leaving the bytes out of `outstanding` loses the peak.
    #[test]
    fn counted_bytes_show_and_refuse_nothing() {
        let pool = MemoryPool::with_capacity_bytes(10 * GB);
        let mut held = pool.count("vectors", 4 * GB);
        assert_eq!(pool.outstanding_bytes(), 4 * GB);
        assert_eq!(pool.available_bytes(), 6 * GB);
        assert_eq!(pool.reservable_bytes(), 10 * GB);
        assert!(pool.try_reserve("soft", 7 * GB).is_none());

        let firm = pool.reserve("firm", 9 * GB).expect("fits without them");
        assert_eq!(pool.peak_bytes(), 13 * GB);
        assert_eq!(pool.over_budget_bytes(), Some(13 * GB));
        assert!(pool.reserve("more", 2 * GB).is_err());
        drop(firm);

        held.shrink_to(GB);
        assert_eq!((pool.counted_bytes(), pool.available_bytes()), (GB, 9 * GB));
        held.release_now();
        drop(held);
        assert_eq!((pool.counted_bytes(), pool.outstanding_bytes()), (0, 0));
        assert!(pool.reserve("whole", 10 * GB).is_ok());
    }

    /// Going over the capacity is one entry in the pool's record, and it keeps
    /// the largest need.
    #[test]
    fn the_record_keeps_the_largest_need() {
        let pool = MemoryPool::with_capacity_bytes(2 * GB);
        let _a = pool.count("a", GB);
        assert!(pool.over_budget_bytes().is_none());
        assert_eq!(pool.with_choices(|c| c.len()), 0);
        let b = pool.count("b", 2 * GB);
        drop(b);
        let _c = pool.count("c", 4 * GB);
        let _d = pool.count("small", 1);
        let entries = pool.with_choices(|c| c.clone());
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].site, crate::memory::choices::OVER_BUDGET_SITE);
        let why = entries[0].fitted.clone().unwrap();
        assert!(
            why.contains("5.000 GB") && why.contains("2.000 GB"),
            "{why}"
        );
        assert_eq!(pool.over_budget_bytes(), Some(5 * GB + 1));
    }
}
