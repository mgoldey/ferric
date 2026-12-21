//! In-process progress callbacks for long solves.
//!
//! # Why this exists
//!
//! One SCF on a large system can run for hours. The JSON run log
//! (`ferric_scf::runlog`) records every iteration as it happens, but it is a
//! process-wide file sink that only the CLI installs. A caller that runs a
//! solve in-process (a workflow engine writing its own heartbeat, a notebook
//! showing live progress) could see nothing until the call returned. This
//! module is that missing channel: the caller installs an observer for the
//! duration of a scope, and the solvers hand it the values they already log.
//!
//! ```
//! use ferric_core::progress::{ProgressEvent, ProgressScope};
//!
//! let _scope = ProgressScope::enter(|event: &ProgressEvent<'_>| {
//!     if let ProgressEvent::ScfIteration(it) = event {
//!         eprintln!("{} iter {} E = {:.10}", it.method, it.iter, it.energy);
//!     }
//! });
//! // ... run a solve on this thread; the scope ends when `_scope` drops.
//! ```
//!
//! # Observation, never participation
//!
//! The same contract as the run log. Every event carries values the solver
//! already computed for its own convergence decision; nothing is computed for
//! the observer and nothing it does is read back. An observer returns `()`, so
//! it cannot steer a solve, and the SCF energy is bit-identical with an
//! observer installed or not (`progress_observer_does_not_move_the_energy` in
//! `ferric-scf`).
//!
//! An observer runs on the solver's own thread, between iterations, so a slow
//! observer slows the solve. Keep it cheap (record a timestamp, write a small
//! file) and hand anything heavy to another thread.
//!
//! # Scope: per thread
//!
//! Observers are installed on the calling thread (a thread-local stack), not
//! process-wide. Two solves started from different threads (a Python
//! `ThreadPoolExecutor`, which works because the bindings release the GIL)
//! each see only their own events. The SCF iteration loop runs on the thread
//! that called the solver (rayon parallelises inside each Fock build, never
//! across iterations), and that is where events are emitted. Under MPI only
//! rank 0 emits, matching the run log.
//!
//! Every observer on the stack sees every event, outermost first, so a
//! library's heartbeat and a user's own printer can both listen. While the
//! observers run they are taken off the stack, so a solve started from inside
//! an observer is not reported to them (and cannot re-enter them); delivery
//! resumes when the observer returns. A scope that drops while an event is
//! being delivered gets no further call, not even for that event.
//!
//! # Coverage
//!
//! SCF: RHF/UHF/ROHF and their KS-DFT counterparts and every ladder rung, the
//! molecular SCF only. The free-atom SCFs of the SAD/MINAO guess run on
//! worker threads and are not reported (the run log keeps them as
//! `guess_scf_iter`). Post-SCF solvers do not emit yet;
//! [`ProgressEvent`](crate::progress::ProgressEvent) is `#[non_exhaustive]`
//! so they can be added without breaking an observer.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;

/// One SCF iteration, as the run log's `scf_iter` record reports it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfIteration<'a> {
    /// `rhf`, `uhf`, `rohf`, or their KS counterparts `rks`, `uks`, `roks`.
    pub method: &'a str,
    /// The convergence-ladder rung this iteration belongs to, if the solve
    /// runs inside the ladder. Iteration counts restart on each rung.
    pub rung: Option<usize>,
    /// Iteration number within the current SCF (and rung).
    pub iter: usize,
    /// Total energy at this iteration, Hartree.
    pub energy: f64,
    /// Energy change from the previous iteration, Hartree.
    pub de: f64,
    /// RMS density change; infinite on the first iteration of each SCF.
    pub dp_rms: f64,
    /// Largest density change; infinite on the first iteration of each SCF.
    pub dp_max: f64,
    /// Largest element of the DIIS commutator (a diagnostic, not a gate).
    pub err_max: f64,
    /// RMS of the DIIS commutator, where the solver forms one.
    pub grad_rms: Option<f64>,
}

/// Something a long solve reports while it runs.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ProgressEvent<'a> {
    /// One SCF iteration finished.
    ScfIteration(ScfIteration<'a>),
}

type Observer = Box<dyn FnMut(&ProgressEvent<'_>)>;

thread_local! {
    /// Installed observers of this thread, outermost first, each tagged with
    /// the id of the [`ProgressScope`] that owns it.
    static OBSERVERS: RefCell<Vec<(u64, Observer)>> = const { RefCell::new(Vec::new()) };
    /// Scopes dropped while their observer was taken off the stack by
    /// [`emit`]; their observers are discarded when the stack is restored.
    static DROPPED: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static NEXT_ID: Cell<u64> = const { Cell::new(0) };
}

/// Keeps an observer installed on this thread until it drops.
///
/// Not `Send`: the observer lives on the thread that entered the scope, so the
/// scope must end there too.
#[must_use = "the observer is removed as soon as the scope drops"]
pub struct ProgressScope {
    id: u64,
    _not_send: PhantomData<*const ()>,
}

impl ProgressScope {
    /// Install `observer` on this thread until the returned scope drops.
    pub fn enter(observer: impl FnMut(&ProgressEvent<'_>) + 'static) -> Self {
        let id = NEXT_ID.with(|n| {
            let id = n.get();
            n.set(id + 1);
            id
        });
        OBSERVERS.with(|o| o.borrow_mut().push((id, Box::new(observer))));
        Self {
            id,
            _not_send: PhantomData,
        }
    }
}

impl Drop for ProgressScope {
    fn drop(&mut self) {
        // `try_with`: a scope owned by an observer can drop while the
        // thread-locals themselves are being torn down at thread exit.
        let removed = OBSERVERS.try_with(|o| {
            let mut stack = o.borrow_mut();
            let at = stack.iter().position(|(id, _)| *id == self.id);
            at.map(|i| stack.remove(i))
        });
        match removed {
            // Destroyed only now, with the stack released: the observer may
            // own another scope, whose own drop borrows the stack.
            Ok(Some(entry)) => drop(entry),
            // Dropped from inside an observer, while `emit` holds the stack.
            Ok(None) => {
                let _ = DROPPED.try_with(|d| d.borrow_mut().push(self.id));
            }
            Err(_) => {}
        }
    }
}

/// Whether any observer is installed on this thread. Lets an emit site skip
/// building an event nobody would see.
#[must_use]
pub fn is_observed() -> bool {
    OBSERVERS.with(|o| !o.borrow().is_empty())
}

/// Hand `event` to every observer installed on this thread, outermost first.
/// A no-op when none is installed.
pub fn emit(event: &ProgressEvent<'_>) {
    let taken = OBSERVERS.with(|o| std::mem::take(&mut *o.borrow_mut()));
    if taken.is_empty() {
        return;
    }
    // Put the observers back even if one panics, so a caught panic does not
    // silently uninstall every scope on this thread.
    let mut restore = Restore(taken);
    for (id, observer) in restore.0.iter_mut() {
        // An earlier observer may have ended this one's scope just now.
        if DROPPED.with(|d| d.borrow().contains(id)) {
            continue;
        }
        observer(event);
    }
}

/// Puts taken observers back on the stack, ahead of any installed while they
/// ran, minus any whose scope dropped meanwhile.
struct Restore(Vec<(u64, Observer)>);

impl Drop for Restore {
    fn drop(&mut self) {
        let mut restored = std::mem::take(&mut self.0);
        // Apply only this emission's pending removals. A nested emission (an
        // observer that runs a solve) must leave the ones that belong to the
        // emission around it, whose observers it never held.
        let mut discarded = Vec::new();
        DROPPED.with(|d| {
            d.borrow_mut()
                .retain(|id| match restored.iter().position(|(r, _)| r == id) {
                    Some(i) => {
                        discarded.push(restored.remove(i));
                        false
                    }
                    None => true,
                });
        });
        OBSERVERS.with(|o| {
            let mut stack = o.borrow_mut();
            let added = std::mem::take(&mut *stack);
            *stack = restored;
            stack.extend(added);
        });
        // Destroyed last, with both stacks released: a discarded observer may
        // own another scope, whose drop needs them.
        drop(discarded);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    fn iteration(iter: usize) -> ProgressEvent<'static> {
        ProgressEvent::ScfIteration(ScfIteration {
            method: "rhf",
            rung: None,
            iter,
            energy: -1.0,
            de: 0.0,
            dp_rms: f64::INFINITY,
            dp_max: f64::INFINITY,
            err_max: 0.0,
            grad_rms: None,
        })
    }

    fn counter() -> (Rc<Cell<usize>>, impl FnMut(&ProgressEvent<'_>) + 'static) {
        let n = Rc::new(Cell::new(0));
        let m = Rc::clone(&n);
        (n, move |_: &ProgressEvent<'_>| m.set(m.get() + 1))
    }

    #[test]
    fn emit_without_an_observer_is_a_no_op() {
        assert!(!is_observed());
        emit(&iteration(1));
        assert!(!is_observed());
    }

    #[test]
    fn an_observer_sees_events_only_while_its_scope_lives() {
        let (n, f) = counter();
        {
            let _scope = ProgressScope::enter(f);
            assert!(is_observed());
            emit(&iteration(1));
            emit(&iteration(2));
        }
        emit(&iteration(3));
        assert_eq!(n.get(), 2);
        assert!(!is_observed());
    }

    #[test]
    fn nested_scopes_both_listen_outermost_first() {
        let order = Rc::new(RefCell::new(Vec::new()));
        let (a, b) = (Rc::clone(&order), Rc::clone(&order));
        let _outer =
            ProgressScope::enter(move |_: &ProgressEvent<'_>| a.borrow_mut().push("outer"));
        {
            let _inner =
                ProgressScope::enter(move |_: &ProgressEvent<'_>| b.borrow_mut().push("inner"));
            emit(&iteration(1));
        }
        emit(&iteration(2));
        assert_eq!(*order.borrow(), ["outer", "inner", "outer"]);
    }

    #[test]
    fn scopes_may_drop_out_of_order() {
        let (n, f) = counter();
        let (m, g) = counter();
        let first = ProgressScope::enter(f);
        let second = ProgressScope::enter(g);
        drop(first);
        emit(&iteration(1));
        drop(second);
        emit(&iteration(2));
        assert_eq!((n.get(), m.get()), (0, 1));
    }

    #[test]
    fn a_solve_inside_an_observer_is_not_reported_to_it() {
        let (n, f) = counter();
        let calls = Rc::clone(&n);
        let mut f = f;
        let _scope = ProgressScope::enter(move |e: &ProgressEvent<'_>| {
            f(e);
            if calls.get() == 1 {
                // Stands in for a solve started by the observer itself.
                emit(&iteration(99));
            }
        });
        emit(&iteration(1));
        emit(&iteration(2));
        assert_eq!(n.get(), 2);
    }

    #[test]
    fn a_scope_entered_and_dropped_inside_an_observer_leaves_the_stack_intact() {
        let (n, f) = counter();
        let mut f = f;
        let _scope = ProgressScope::enter(move |e: &ProgressEvent<'_>| {
            f(e);
            let _inner = ProgressScope::enter(|_: &ProgressEvent<'_>| {});
        });
        emit(&iteration(1));
        emit(&iteration(2));
        assert_eq!(n.get(), 2);
        OBSERVERS.with(|o| assert_eq!(o.borrow().len(), 1));
    }

    #[test]
    fn a_scope_entered_inside_an_observer_and_kept_stays_installed() {
        let kept: Rc<RefCell<Option<ProgressScope>>> = Rc::new(RefCell::new(None));
        let (n, g) = counter();
        let slot = Rc::clone(&kept);
        let mut g = Some(g);
        let outer = ProgressScope::enter(move |_: &ProgressEvent<'_>| {
            if let Some(g) = g.take() {
                *slot.borrow_mut() = Some(ProgressScope::enter(g));
            }
        });
        emit(&iteration(1));
        emit(&iteration(2));
        assert_eq!(n.get(), 1);
        drop(outer);
        kept.borrow_mut().take();
        assert!(!is_observed());
    }

    #[test]
    fn a_panicking_observer_does_not_uninstall_the_others() {
        let (n, f) = counter();
        let _keep = ProgressScope::enter(f);
        let panicky = ProgressScope::enter(|_: &ProgressEvent<'_>| panic!("observer bug"));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| emit(&iteration(1))));
        assert!(caught.is_err());
        drop(panicky);
        emit(&iteration(2));
        assert_eq!(n.get(), 2);
    }

    #[test]
    fn an_observer_may_own_another_scope() {
        let (n, f) = counter();
        let a = ProgressScope::enter(f);
        // B's observer owns A, so dropping B destroys A's scope too.
        let b = ProgressScope::enter(move |_: &ProgressEvent<'_>| {
            let _ = &a;
        });
        emit(&iteration(1));
        drop(b);
        assert!(!is_observed());
        emit(&iteration(2));
        assert_eq!(n.get(), 1);
    }

    #[test]
    fn a_scope_dropped_by_an_earlier_observer_misses_the_current_event() {
        let later: Rc<RefCell<Option<ProgressScope>>> = Rc::new(RefCell::new(None));
        let slot = Rc::clone(&later);
        let _first = ProgressScope::enter(move |_: &ProgressEvent<'_>| {
            slot.borrow_mut().take();
        });
        let (n, f) = counter();
        *later.borrow_mut() = Some(ProgressScope::enter(f));
        emit(&iteration(1));
        emit(&iteration(2));
        assert_eq!(n.get(), 0);
        OBSERVERS.with(|o| assert_eq!(o.borrow().len(), 1));
    }

    #[test]
    fn a_nested_emission_does_not_bring_back_a_dropped_scope() {
        // A drops B, installs C and runs a nested emission, all from inside
        // one event; B must stay gone after both emissions restore.
        let b_slot: Rc<RefCell<Option<ProgressScope>>> = Rc::new(RefCell::new(None));
        let c_slot: Rc<RefCell<Option<ProgressScope>>> = Rc::new(RefCell::new(None));
        let (slot_b, slot_c) = (Rc::clone(&b_slot), Rc::clone(&c_slot));
        let mut first = true;
        let _a = ProgressScope::enter(move |_: &ProgressEvent<'_>| {
            if std::mem::take(&mut first) {
                slot_b.borrow_mut().take();
                *slot_c.borrow_mut() = Some(ProgressScope::enter(|_: &ProgressEvent<'_>| {}));
                emit(&iteration(99));
            }
        });
        let (n, f) = counter();
        *b_slot.borrow_mut() = Some(ProgressScope::enter(f));
        emit(&iteration(1));
        emit(&iteration(2));
        assert_eq!(n.get(), 0);
        OBSERVERS.with(|o| assert_eq!(o.borrow().len(), 2));
        c_slot.borrow_mut().take();
        OBSERVERS.with(|o| assert_eq!(o.borrow().len(), 1));
        DROPPED.with(|d| assert!(d.borrow().is_empty()));
    }

    #[test]
    fn observers_are_per_thread() {
        let (n, f) = counter();
        let _scope = ProgressScope::enter(f);
        let other_thread_saw_one = std::thread::spawn(|| {
            let seen = is_observed();
            emit(&iteration(1));
            seen
        })
        .join()
        .unwrap();
        assert!(!other_thread_saw_one);
        assert_eq!(n.get(), 0);
    }
}
