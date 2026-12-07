//! The in-process progress channel (`ferric_core::progress`) as the SCF
//! drivers feed it.
//!
//! The same contract as the run log (`tests/runlog_bit_identity.rs`): an
//! observer is OBSERVATION, never PARTICIPATION, so installing one must not
//! move a single bit of a single energy. And it must actually be fed: every
//! iteration of every driver, with the values the run log records.
//!
//! Observers are thread-local, so unlike the run log these tests need no
//! one-test-per-binary discipline: cargo's concurrent test threads cannot see
//! each other's observers (`observers_are_per_thread` in ferric-core pins
//! that).

use std::cell::RefCell;
use std::rc::Rc;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::progress::{ProgressEvent, ProgressScope};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{solve_rohf, solve_uhf};

/// One observed SCF iteration, owned.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    method: String,
    rung: Option<usize>,
    guess: bool,
    iter: usize,
    energy: f64,
}

/// What one SCF returned, and what the observer saw while it ran.
struct Run {
    energy: u64,
    iterations: usize,
    converged: bool,
    seen: Vec<Seen>,
}

fn observe(solve: impl FnOnce() -> (f64, usize, bool)) -> Run {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let sink = Rc::clone(&seen);
    let scope = ProgressScope::enter(move |event: &ProgressEvent<'_>| {
        if let ProgressEvent::ScfIteration(it) = event {
            sink.borrow_mut().push(Seen {
                method: it.method.to_string(),
                rung: it.rung,
                guess: it.guess,
                iter: it.iter,
                energy: it.energy,
            });
        }
    });
    let (energy, iterations, converged) = solve();
    drop(scope);
    let seen = seen.borrow().clone();
    Run {
        energy: energy.to_bits(),
        iterations,
        converged,
        seen,
    }
}

fn water() -> (Molecule, basis::BasisSet) {
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    (mol, basis::bundled("sto-3g").unwrap())
}

fn oh_doublet() -> (Molecule, basis::BasisSet) {
    let mol = Molecule::parse_xyz("2\nOH\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n", 0, 2).unwrap();
    (mol, basis::bundled("sto-3g").unwrap())
}

/// The four SCF channels, each run once unobserved and once observed.
/// Returns `(label, unobserved energy bits, observed run)`.
fn all_channels() -> Vec<(&'static str, u64, Run)> {
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    let mut out = Vec::new();

    let (mol, bs) = water();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let hf = RhfConfig::default();
    let mut lda = RhfConfig::default();
    lda.xc = Some("LDA".to_string());
    for (label, cfg) in [("rhf", &hf), ("rks", &lda)] {
        let run = || {
            let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, cfg).unwrap();
            (r.energy, r.iterations, r.converged)
        };
        let plain = run().0.to_bits();
        out.push((label, plain, observe(run)));
    }

    let (omol, obs) = oh_doublet();
    let oprep = PreparedBasis::new(&omol, &obs).unwrap();
    let obounds = SchwarzBounds::compute(op, &oprep).unwrap();
    let cfg = RhfConfig::default();
    let uhf = || {
        let r = solve_uhf(&ctx, &omol, &oprep, &obounds, &cfg).unwrap();
        (r.energy, r.iterations, r.converged)
    };
    out.push(("uhf", uhf().0.to_bits(), observe(uhf)));
    let rohf = || {
        let r = solve_rohf(&ctx, &omol, &oprep, op, &obounds, &cfg).unwrap();
        (r.energy, r.iterations, r.converged)
    };
    out.push(("rohf", rohf().0.to_bits(), observe(rohf)));
    out
}

#[test]
fn progress_observer_does_not_move_the_energy_and_sees_every_iteration() {
    for (label, plain, run) in all_channels() {
        assert_eq!(
            plain, run.energy,
            "{label}: the energy changed with a progress observer installed; \
             an observer is observation, not participation"
        );
        assert!(run.converged, "{label}: reference SCF did not converge");

        let molecular: Vec<&Seen> = run.seen.iter().filter(|s| !s.guess).collect();
        assert!(
            !molecular.is_empty(),
            "{label}: the observer saw no molecular SCF iteration"
        );
        assert!(
            molecular.iter().all(|s| s.method == label),
            "{label}: an event carried another method label: {molecular:?}"
        );
        // Each SCF the driver runs (a ladder rung, a stability restart) counts
        // its iterations from 1, one at a time.
        let mut segments: Vec<Vec<&Seen>> = Vec::new();
        for s in &molecular {
            if s.iter == 1 {
                segments.push(Vec::new());
            }
            let seg = segments
                .last_mut()
                .unwrap_or_else(|| panic!("{label}: the first event was iteration {}", s.iter));
            if let Some(prev) = seg.last() {
                assert_eq!(s.iter, prev.iter + 1, "{label}: iterations not consecutive");
                assert_eq!(s.rung, prev.rung, "{label}: rung changed mid-SCF");
            }
            seg.push(s);
        }
        // The last SCF's iteration count is what the result reports.
        let last = segments.last().unwrap().len();
        assert_eq!(
            last, run.iterations,
            "{label}: observer saw {last} iterations in the final SCF, \
             the result reports {}",
            run.iterations
        );
        assert!(
            molecular.iter().all(|s| s.energy.is_finite()),
            "{label}: an observed energy was not finite"
        );
    }
}

#[test]
fn no_observer_no_events_and_the_scope_ends_cleanly() {
    // A scope that ends before the solve sees nothing from it.
    let seen = Rc::new(RefCell::new(0usize));
    let sink = Rc::clone(&seen);
    drop(ProgressScope::enter(move |_: &ProgressEvent<'_>| {
        *sink.borrow_mut() += 1;
    }));
    let ctx = ParallelContext::default();
    let (mol, bs) = water();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    assert!(r.converged);
    assert_eq!(*seen.borrow(), 0);
    assert!(!ferric_core::progress::is_observed());
}
