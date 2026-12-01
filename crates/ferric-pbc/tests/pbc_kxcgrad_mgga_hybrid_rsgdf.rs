//! Force of the k-point closed-shell RKS energy for the global hybrid
//! meta-GGAs SCAN0 and TPSSh on the RS-GDF J/K (mgoldey/ferric#731).
//!
//! The dense-AFT force is anchored in `pbc_kxcgrad_mgga_hybrid.rs`; the gate
//! used to refuse the RS-GDF J/K by name ("validated on the dense-AFT J/K
//! only"). The code needed no change: the fit's `a * K` derivative (validated
//! for PBE0 / B3LYP against FD and the Gamma fit gradient,
//! `pbc_kxcgrad_hybrid.rs`) composes with the tau terms (validated for the
//! pure SCAN / r2SCAN / TPSS on RS-GDF, `pbc_kxcgrad_mgga.rs`). What was
//! missing is an anchor of the PAIR, which is what this file is:
//!
//! * the force against the central difference of ferric's own converged
//!   RS-GDF SCF energy (`exxdiv = ewald`, 1x1x3, atom grid), SCAN0 and TPSSh;
//! * two siblings that MUST differ: the dense-AFT force of the same functional
//!   (the fit error of the aux basis) and the RS-GDF force of the pure parent
//!   (a derivative that dropped the exact exchange would match the parent);
//! * the mutants that delete the K-derivative piece (the fit's exchange
//!   scaling, the Madelung term) or the tau piece (the tau AO term, its point
//!   motion, the tau Fock) must each miss the same FD;
//! * the gate admits the RKS pair on either J/K and still refuses UKS / ROKS.

mod common;
#[path = "kxcgrad_hybrid_support/mod.rs"]
mod s;

use s::*;

/// FD step and bar of the dense-AFT anchor of `pbc_kxcgrad_mgga_hybrid.rs`.
const H: f64 = 1e-4;
const N: [usize; 3] = [1, 1, 3];

fn fd_of(f: &str, a: usize, x: usize) -> f64 {
    let e = |h: f64| {
        scf(&moved(&H2, a, x, h), N, f, Jk::Gdf, ExxDiv::Ewald)
            .scf
            .energy
    };
    (e(H) - e(-H)) / (2.0 * H)
}

/// RS-GDF force vs the central FD of the RS-GDF SCF energy; the dense force of
/// the same functional and the pure parent's RS-GDF force are the siblings
/// that must differ.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_rsgdf_force_matches_fd_of_the_scf_energy() {
    for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
        let fx = fixture(&H2, N, f, Jk::Gdf, ExxDiv::Ewald);
        let g = force(&fx);
        let mut worst = 0.0_f64;
        for (a, x) in [(0, 0), (0, 2), (1, 1)] {
            let fd = fd_of(f, a, x);
            let r = (g.grad[(a, x)] - fd).abs();
            eprintln!(
                "{f} RS-GDF F({a},{x}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
                g.grad[(a, x)]
            );
            assert!(r.is_finite(), "{f}: non-finite residual");
            worst = worst.max(r);
        }
        eprintln!("{f}: RS-GDF analytic vs FD of the SCF energy worst {worst:.2e}");
        assert!(worst < FD_BAR, "{f}: {worst:e}");
        let fp = fixture(&H2, N, parent, Jk::Gdf, ExxDiv::Ewald);
        let sib = parts_diff(&force(&fp).grad, &g.grad);
        eprintln!("{f}: RS-GDF force vs {parent} differs by {sib:.2e}");
        assert!(sib > 1e-4, "{f}: parent sibling too close");
        let fd_ = fixture(&H2, N, f, Jk::Dense, ExxDiv::Ewald);
        let dense = parts_diff(&force(&fd_).grad, &g.grad);
        eprintln!("{f}: RS-GDF force vs the dense-AFT one differs by {dense:.2e}");
        assert!(dense > 1e-7, "{f}: dense sibling too close ({dense:e})");
    }
}

/// The mutants that delete the K-derivative piece or the tau piece of the
/// RS-GDF SCAN0 force each miss the FD of the SCF energy by far more than the
/// FD bar; the guard-skip control moves nothing.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_rsgdf_force_mutants_miss_the_fd() {
    use KGradMutation as G;
    let f = "SCAN0";
    let fx = fixture(&H2, N, f, Jk::Gdf, ExxDiv::Ewald);
    let (a, x) = (0, 2);
    let fd = fd_of(f, a, x);
    let base = force(&fx);
    assert!((base.grad[(a, x)] - fd).abs() < FD_BAR);
    let k_side = [
        G::ExchFitUnscaled,
        G::ExchScaledTwice,
        G::ExchSpinFactor,
        G::ExchJScaled,
        G::ExchMadelungUnscaled,
        G::FitNoMetric,
    ];
    for m in k_side {
        let g = force_mut(&fx, None, Some(m)).grad[(a, x)];
        let miss = (g - fd).abs();
        eprintln!("{m:?}: FD miss {miss:.2e}");
        assert!(miss > MUTANT_BAR, "{m:?} survives the FD: {miss:e}");
    }
    for m in [
        KXcMutation::TauNoAo,
        KXcMutation::TauDoubled,
        KXcMutation::TauNoPoint,
        KXcMutation::TauNoVxcUnguarded,
    ] {
        let g = force_mut(&fx, Some(m), None).grad[(a, x)];
        let miss = (g - fd).abs();
        eprintln!("{m:?}: FD miss {miss:.2e}");
        assert!(miss > MUTANT_BAR, "{m:?} survives the FD: {miss:e}");
    }
    let d0 = parts_diff(
        &force_mut(&fx, Some(KXcMutation::GuardSkippedOnly), None).grad,
        &base.grad,
    );
    assert_eq!(d0, 0.0, "the guard-skip control must not change the force");
}

/// The library gate (the one both bindings call): the SCAN0 / TPSSh pair is
/// admitted on every spin and either J/K since #731 (open shell:
/// `pbc_kopen_hybrid_mgga_derivs.rs`); the hybrid meta-GGAs without a derivative
/// anchor (M06-2X, r2SCAN0) stay refused with the specific diagnostic.
#[test]
fn hybrid_mgga_gate_admits_rsgdf_and_keeps_the_rest_refused() {
    use ferric_pbc::kxcgrad::{check_deriv_functional, DerivSpin};
    let spins = [
        DerivSpin::Restricted,
        DerivSpin::Unrestricted,
        DerivSpin::RestrictedOpen,
    ];
    for f in ["SCAN0", "TPSSh", "scan0"] {
        for spin in spins {
            for rsgdf in [false, true] {
                check_deriv_functional(spin, rsgdf, f)
                    .unwrap_or_else(|e| panic!("{f} {spin:?} rsgdf={rsgdf}: {e}"));
            }
        }
    }
    for f in ["M06-2X", "r2SCAN0"] {
        for (spin, label) in [
            (DerivSpin::Restricted, "RKS"),
            (DerivSpin::Unrestricted, "UKS"),
            (DerivSpin::RestrictedOpen, "ROKS"),
        ] {
            for rsgdf in [false, true] {
                let e = check_deriv_functional(spin, rsgdf, f)
                    .expect_err(f)
                    .to_string();
                assert!(
                    e.contains(&format!(
                        "{f}: the k-point {label} force and stress cover LDA, GGA"
                    )),
                    "{f}: {e}"
                );
            }
        }
    }
}
