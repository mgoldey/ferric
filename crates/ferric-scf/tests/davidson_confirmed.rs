//! `davidson_lowest_confirmed`: what it does beyond `davidson_lowest_batched`
//! before it leaves a lowest root unconfirmed. The matrices have known spectra,
//! and the iteration limits are set so that the first ones are too small.

use ferric_core::FerricError;
use ferric_scf::stability::{
    davidson_lowest_batched, davidson_lowest_confirmed, davidson_lowest_to_tolerance,
    LimitExtension, LowestEigenpair, StabilityConfig, SubspaceGrowth,
};
use ferric_testkit::matrices::{hidden_lowest_root, spectrum, with_spectrum};
use ndarray::{Array2, ArrayView1};

const N: usize = 90;
const SEED: u64 = 0x9E3779B97F4A7C15;

fn images(a: &Array2<f64>, vs: &[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError> {
    Ok(vs
        .iter()
        .map(|v| a.dot(&ArrayView1::from(*v)).to_vec())
        .collect())
}

fn plain(a: &Array2<f64>, cfg: &StabilityConfig) -> LowestEigenpair {
    let diag = a.diag().to_vec();
    davidson_lowest_batched(diag.len(), |v: &[&[f64]]| images(a, v), &diag, cfg).unwrap()
}

fn confirmed(a: &Array2<f64>, cfg: &StabilityConfig) -> LowestEigenpair {
    grown(a, cfg, SubspaceGrowth::IfFits(None))
}

fn grown(a: &Array2<f64>, cfg: &StabilityConfig, growth: SubspaceGrowth<'_>) -> LowestEigenpair {
    let diag = a.diag().to_vec();
    davidson_lowest_confirmed(growth, diag.len(), |v: &[&[f64]]| images(a, v), &diag, cfg).unwrap()
}

/// `r²/gap` of the pair plus the rounding of a matrix of norm `norm`.
fn bar(tol: f64, gap: f64, norm: f64) -> f64 {
    2.0 * (tol * tol / gap + N as f64 * f64::EPSILON * norm)
}

/// Six roots 1e-3 apart below the rest: many iterations with a small subspace.
fn cluster() -> (Array2<f64>, Vec<f64>) {
    let w = spectrum(N, 6, |k| 0.2 + 1e-3 * k as f64, 0.4, 0.03);
    (with_spectrum(&w, 0.03, SEED), w)
}

/// With two iterations the lowest pair has converged on the wrong root. The
/// extension goes on and finds the hidden one.
#[test]
fn an_extension_finds_the_root_the_first_limits_missed() {
    let (a, lowest) = hidden_lowest_root();
    let cfg = StabilityConfig {
        max_iter: 2,
        ..StabilityConfig::default()
    };
    let missed = plain(&a, &cfg);
    assert!(missed.eigenvalue > lowest + 0.1 && !missed.lowest_confirmed);
    assert_eq!(missed.extension, None);

    let r = confirmed(&a, &cfg);
    assert!(r.converged && r.lowest_confirmed, "{r:?}");
    let err = (r.eigenvalue - lowest).abs();
    // The next root is 0.2 above; the largest eigenvalue is near 8.2.
    assert!(err <= bar(cfg.conv_thresh, 0.2, 8.2), "off by {err:e}");
    let want = LimitExtension {
        max_iter: 4,
        max_subspace: 60,
        held_by_budget: false,
    };
    assert_eq!(r.extension, Some(want));
    assert!(want.note().contains("extended once"), "{}", want.note());
}

/// Within the configured limits it is the same solve, bit for bit.
#[test]
fn a_solve_within_its_limits_is_unchanged() {
    let (a, _) = cluster();
    let cfg = StabilityConfig::default();
    let (p, c) = (plain(&a, &cfg), confirmed(&a, &cfg));
    assert!(p.lowest_confirmed && c.lowest_confirmed);
    assert_eq!(c.extension, None);
    assert_eq!(c.iterations, p.iterations);
    assert_eq!(c.eigenvalue.to_bits(), p.eigenvalue.to_bits());
    assert!(c
        .eigenvector
        .iter()
        .zip(&p.eigenvector)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
}

/// `davidson_lowest_to_tolerance` meets a tolerance below the 1e-8 cut on new
/// directions. With the cut fixed at 1e-8 (`plain`) the solve stops early with
/// a residual above it.
#[test]
fn a_tolerance_below_the_direction_cut_is_met() {
    // Gaps above 1, so that a correction is shorter than its residual.
    let w = spectrum(N, 1, |_| 0.2, 2.0, 0.1);
    let a = with_spectrum(&w, 0.03, SEED);
    for conv_thresh in [1e-9, 1e-11] {
        let cfg = StabilityConfig {
            conv_thresh,
            ..StabilityConfig::default()
        };
        let diag = a.diag().to_vec();
        let one = |v: &[f64]| Ok(a.dot(&ArrayView1::from(v)).to_vec());
        let r = davidson_lowest_to_tolerance(N, one, &diag, &cfg).unwrap();
        assert!(
            r.converged && r.residual < conv_thresh,
            "{conv_thresh:e}: {r:?}"
        );
        let fixed = plain(&a, &cfg);
        assert!(!fixed.converged, "{conv_thresh:e}: the fixed cut is enough");
    }
}

/// Missed by the extension too: still not confirmed, and it says it was tried.
#[test]
fn limits_missed_twice_leave_the_root_unconfirmed() {
    let (a, w) = cluster();
    let cfg = StabilityConfig {
        max_iter: 3,
        ..StabilityConfig::default()
    };
    let r = confirmed(&a, &cfg);
    assert!(!r.lowest_confirmed, "{r:?}");
    assert_eq!(r.iterations, 6);
    assert!(r.extension.is_some());
    assert!(r.eigenvalue >= w[0] - 1e-12, "not an upper bound");
}

/// A larger subspace that does not fit the budget is not taken, never refused:
/// the solve keeps its subspace, restarts more often, and records why. It can
/// still confirm the root, and can also fall short where the larger one would
/// not; the record is there in both cases.
#[test]
fn a_tight_budget_keeps_the_subspace_and_says_so() {
    let (a, w) = cluster();
    let solve = |max_iter: usize, budget: usize| {
        let cfg = StabilityConfig {
            max_iter,
            max_subspace: 12,
            memory_budget_bytes: Some(budget),
            ..StabilityConfig::default()
        };
        confirmed(&a, &cfg)
    };
    // One byte: nothing fits. A tebibyte: everything does.
    let (tight, roomy) = (1, 1usize << 40);
    let r = solve(10, roomy);
    assert!(r.lowest_confirmed, "{r:?}");
    let e = r
        .extension
        .expect("ten iterations were meant to be too few");
    assert_eq!(
        (e.max_iter, e.max_subspace, e.held_by_budget),
        (20, 24, false)
    );

    let r = solve(10, tight);
    assert!(!r.lowest_confirmed, "{r:?}");
    let e = r.extension.unwrap();
    assert_eq!(
        (e.max_iter, e.max_subspace, e.held_by_budget),
        (20, 12, true)
    );
    assert!(e.note().contains("memory budget"), "{}", e.note());

    let r = solve(20, tight);
    assert!(r.lowest_confirmed, "{r:?}");
    assert!(r.extension.unwrap().held_by_budget);
    assert!((r.eigenvalue - w[0]).abs() <= bar(1e-6, w[1] - w[0], w[N - 1]));
}

/// `SubspaceGrowth::Always` gives the same bits whatever the budget.
#[test]
fn growth_without_the_memory_question_ignores_the_budget() {
    let (a, _) = cluster();
    let solve = |budget: usize| {
        let cfg = StabilityConfig {
            max_iter: 10,
            max_subspace: 12,
            memory_budget_bytes: Some(budget),
            ..StabilityConfig::default()
        };
        grown(&a, &cfg, SubspaceGrowth::Always)
    };
    let (tight, roomy) = (solve(1), solve(1 << 40));
    let e = tight.extension.expect("ten iterations are too few");
    assert_eq!((e.max_subspace, e.held_by_budget), (24, false));
    assert!(tight.lowest_confirmed, "{tight:?}");
    assert_eq!(tight.eigenvalue.to_bits(), roomy.eigenvalue.to_bits());
    assert_eq!(tight.iterations, roomy.iterations);
}

/// Gaps of 2 Ha and more at a tolerance of 1e-8: the corrections of the last
/// block residuals are shorter than the fixed cut of 1e-8, and the plain solve
/// stalls there. With the cut scaled to the tolerance it converges.
#[test]
fn a_tight_tolerance_does_not_stall_on_the_null_direction_cut() {
    let w = spectrum(N, 6, |k| 2.0 + 0.5 * k as f64, 6.0, 0.2);
    let a = with_spectrum(&w, 0.03, SEED);
    let cfg = StabilityConfig {
        conv_thresh: 1e-8,
        ..StabilityConfig::default()
    };
    let stalled = plain(&a, &cfg);
    assert!(!stalled.lowest_confirmed, "{stalled:?}");
    assert!(stalled.iterations < cfg.max_iter, "the cap, not a stall");

    let r = confirmed(&a, &cfg);
    assert!(r.lowest_confirmed && r.extension.is_none(), "{r:?}");
    let err = (r.eigenvalue - w[0]).abs();
    assert!(err <= bar(cfg.conv_thresh, 0.5, w[N - 1]), "off by {err:e}");
}
