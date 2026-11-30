//! k-point open-shell range-separated hybrid (CAM-B3LYP UKS and ROKS, H3 doublet in the triclinic
//! cell, 1x1x2 mesh) on a RANGE-SPLIT RS-GDF build: force vs central FD of the split energy and the
//! split-only mutant. The closed-shell pair is `pbc_krsh_split.rs`, the Gamma point
//! `pbc_grsh_split.rs`; this closes the open-shell k-point combination the split gate would
//! otherwise admit untested. The stress is the strain of the same fit (UKS and ROKS, h3d cell).

mod common;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod rs;
#[path = "kuks_rsh_stress_support/mod.rs"]
mod ssup;
#[path = "kuks_rsh_rsgdf_force_support/mod.rs"]
mod support;

use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::kgrad::KGradMutation;
use support::*;

const LINDEP: f64 = 1e-6;

fn case(spin: Spin) {
    rs::SPLIT.with(|s| s.set(Some(1.0)));
    let x = ExxDiv::Ewald;
    let ks = ks_open(cell_of(Lat::Tri, 2, &H3D), spin, CAM, Some(LINDEP), x);
    let g = ks_open_force(&ks);
    let mut worst = 0.0_f64;
    for (a, c) in [(0, 2), (2, 2)] {
        let fd = ks_open_fd(
            (Lat::Tri, 2),
            &H3D,
            (a, c, 1e-4),
            spin,
            CAM,
            Some(LINDEP),
            x,
        );
        assert!(
            g.grad[(a, c)].abs() > 1e-4,
            "({a},{c}) is a vacuous component"
        );
        let miss = (g.grad[(a, c)] - fd).abs();
        eprintln!(
            "{spin:?} ({a},{c}): analytic {:+.10e} FD {fd:+.10e} miss {miss:.2e}",
            g.grad[(a, c)]
        );
        worst = worst.max(miss);
    }
    assert!(worst < 5e-8, "{spin:?}: {worst:e}");
    let m = ks_open_force_m(&ks, Some(KGradMutation::SplitNoSmoothOverlap), None).unwrap();
    let moved_by = diff(&m.grad, &g.grad);
    eprintln!("{spin:?}: SplitNoSmoothOverlap moves the force by {moved_by:.2e}");
    assert!(
        moved_by > 1e-5,
        "the split did not reach the fit: {moved_by:e}"
    );
}

#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn k_uks_cam_split_force_matches_fd() {
    case(Spin::Uks);
}

#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn k_roks_cam_split_force_matches_fd() {
    case(Spin::Roks);
}

/// The k-point open-shell range-separated STRESS on the split fit vs FD of the strained split
/// energy (Richardson of h = 2e-4 and 1e-4), and the split-only stress terms move it.
fn stress_case(spin: ssup::Spin) {
    use ferric_pbc::kstress::KStressMutation;
    rs::SPLIT.with(|s| s.set(Some(1.0)));
    let x = ExxDiv::Ewald;
    let cell = ssup::h3d();
    let rs_spin = (ssup::Route::RsGdf, spin);
    let k = ssup::ks(cell.clone(), rs_spin, ssup::CAM, x);
    let s = ssup::ks_stress(&k);
    for (i, j) in [(2, 2), (0, 1)] {
        let f = |h: f64| ssup::ks_fd(&cell, (i, j, h), rs_spin, ssup::CAM, x);
        let (f1, f2) = (f(2e-4), f(1e-4));
        let rich = (4.0 * f2 - f1) / 3.0;
        let a = s.de_deps[i][j];
        eprintln!(
            "{spin:?} eps({i},{j}): analytic {a:+.9e} FD h {f2:+.9e} Richardson {rich:+.9e} miss {:.2e}",
            (a - rich).abs()
        );
        assert!(a.abs() > 1e-4, "vacuous component");
        assert!(
            (a - rich).abs() < 1e-7,
            "{spin:?} ({i},{j}): {:e}",
            (a - rich).abs()
        );
    }
    for m in [
        KStressMutation::SplitNoSmoothOverlap,
        KStressMutation::SplitNoSmoothPair,
    ] {
        let t = ssup::ks_stress_m(&k, Some(m), None).unwrap();
        let moved_by = ssup::mdiff(&t.de_deps, &s.de_deps);
        eprintln!("{spin:?}: {m:?} moves the stress by {moved_by:.2e}");
        assert!(moved_by > 1e-5, "{m:?}: {moved_by:e}");
    }
}

#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn k_uks_cam_split_stress_matches_fd() {
    stress_case(ssup::Spin::Uks);
}

#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn k_roks_cam_split_stress_matches_fd() {
    stress_case(ssup::Spin::Roks);
}
