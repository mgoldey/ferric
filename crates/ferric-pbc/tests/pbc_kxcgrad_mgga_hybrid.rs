//! Force and stress of the k-point closed-shell RKS energy for the global
//! hybrid meta-GGAs SCAN0 and TPSSh (issue #492), and the Gamma point as the
//! 1x1x1 mesh ([`ferric_pbc::gamma_mgga`]).
//!
//! The derivative code needed no change: `kpoint_rks_gradient` /
//! `kpoint_rks_stress` already compose the tau terms of a meta-GGA with the
//! `a * K` exchange derivative of a global hybrid (PBE0), and only the
//! `pure` clause of `check_deriv_functional` refused the combination. The
//! anchors are therefore the independent ones (nothing else validates a
//! hybrid's tau terms):
//!
//! * the force against the central difference of ferric's own converged SCF
//!   energy (`exxdiv = ewald`, the CLI default, so the Madelung shift of the
//!   exchange is in the energy being differenced), SCAN0 and TPSSh, atom grid;
//! * the stress against the central difference of the SCF energy under cell
//!   strain, uniform grid (the same fixture family as `pbc_kxcstress_mgga.rs`);
//! * the pure parent is the sibling that must differ (a derivative that
//!   dropped the exact exchange would match the parent, not the FD);
//! * the open-shell hybrid derivatives stay refused by name (the RS-GDF RKS
//!   ones are anchored in `pbc_kxcgrad_mgga_hybrid_rsgdf.rs`, #731).
//!
//! H2 (one occupied orbital per k) reaches SCAN's alpha ~ 0 only; the energy
//! pins on the four-hydrogen triclinic cell are in `pbc_mgga_hybrid.rs`.

mod common;
#[path = "kxcstress_mgga_support/mod.rs"]
mod support;

use ferric_pbc::kgrad::{KGradConfig, KGradJk};
use ferric_pbc::kxcgrad::{kpoint_rks_gradient, KRksGradConfig};
use support::*;

const FD_BAR: f64 = 1e-7;

fn force(fx: &Fx) -> Array2<f64> {
    let hcfg = PeriodicHcoreConfig::with_omega(OMEGA);
    let eri = KDenseAftEri::build(
        &fx.cell,
        &fx.prep,
        &fx.mesh,
        &fx.hk.s,
        fx.exxdiv,
        &Default::default(),
    )
    .unwrap();
    let cfg = KRksGradConfig {
        grad: KGradConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        grid: fx.grid.clone(),
        exxdiv: Some(fx.exxdiv),
        ..Default::default()
    };
    kpoint_rks_gradient(
        &fx.cell,
        &fx.prep,
        &fx.mesh,
        &hcfg,
        &fx.hk,
        KGradJk::Dense(&eri),
        &fx.res.scf,
        &fx.functional,
        &cfg,
    )
    .unwrap()
    .grad
}

fn moved(a: usize, x: usize, h: f64) -> Vec<[f64; 3]> {
    let mut p = H2.to_vec();
    p[a][x] += h;
    p
}

fn hybrid_stress(fx: &Fx) -> ferric_pbc::kxcstress::KRksStress {
    let mut cfg = scfg(&fx.grid, None);
    cfg.exxdiv = Some(fx.exxdiv);
    stress_cfg(fx, &cfg)
}

/// Force vs FD of the SCF energy, SCAN0 and TPSSh; the pure parent's force is
/// the sibling that differs (by far more than the bar).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_force_matches_fd_of_the_scf_energy() {
    let grid = atom_grid(20, 50, None);
    let n = [1, 1, 3];
    for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
        let fx = fixture_exx(cell_of(&H2), n, f, Jk::Dense, grid.clone(), ExxDiv::Ewald);
        let g = force(&fx);
        let h = 1e-4;
        let mut worst = 0.0_f64;
        for (a, x) in [(0, 0), (0, 2), (1, 1)] {
            let e = |s: f64| {
                scf_on(
                    &cell_of(&moved(a, x, s * h)),
                    n,
                    f,
                    Jk::Dense,
                    &grid,
                    ExxDiv::Ewald,
                )
                .scf
                .energy
            };
            let fd = (e(1.0) - e(-1.0)) / (2.0 * h);
            let resid = (g[(a, x)] - fd).abs();
            assert!(resid.is_finite(), "{f}: non-finite residual {resid}");
            worst = worst.max(resid);
        }
        eprintln!("{f}: analytic vs FD of the SCF energy worst {worst:.2e}");
        assert!(worst < FD_BAR, "{f}: {worst:e}");
        let fp = fixture_exx(
            cell_of(&H2),
            n,
            parent,
            Jk::Dense,
            grid.clone(),
            ExxDiv::Ewald,
        );
        let sib = (force(&fp) - &g)
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        eprintln!("{f}: force vs {parent} differs by {sib:.2e}");
        assert!(sib > 1e-4, "{f}: parent sibling too close");
    }
}

/// The library entry's own functional gate (`check_deriv_functional`, the
/// bindings' gate) must not newly refuse the validated dense-AFT SCAN0 / TPSSh
/// RKS force (#492 review): it still runs, finite and nonzero. The FD anchor
/// is `hybrid_mgga_force_matches_fd_of_the_scf_energy`.
#[test]
fn dense_scan0_rks_force_still_runs() {
    let grid = atom_grid(20, 50, None);
    for f in ["SCAN0", "TPSSh"] {
        let fx = fixture_exx(
            cell_of(&H2),
            [1, 1, 1],
            f,
            Jk::Dense,
            grid.clone(),
            ExxDiv::Ewald,
        );
        let g = force(&fx);
        assert!(
            g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 1e-4),
            "{f}: {g:?}"
        );
    }
}

/// Stress vs FD of the SCF energy under strain (uniform 24^3 grid, so the
/// grid does not move with the cell and the FD is smooth), SCAN0 and TPSSh.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_stress_matches_fd_of_the_scf_energy() {
    let grid = KXcGrid::Uniform([24, 24, 24]);
    let n = [1, 1, 3];
    for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
        let fx = fixture_exx(cell_of(&H2), n, f, Jk::Dense, grid.clone(), ExxDiv::Ewald);
        let s = hybrid_stress(&fx);
        let h = 1e-4;
        let mut worst = 0.0_f64;
        for (i, j) in [(0, 0), (2, 2)] {
            let e = |t: f64| {
                scf_on(
                    &strained(&fx.cell, i, j, t * h),
                    n,
                    f,
                    Jk::Dense,
                    &grid,
                    ExxDiv::Ewald,
                )
                .scf
                .energy
            };
            let fd = (e(1.0) - e(-1.0)) / (2.0 * h);
            let resid = (s.de_deps[i][j] - fd).abs();
            assert!(resid.is_finite(), "{f}: non-finite residual {resid}");
            worst = worst.max(resid);
        }
        eprintln!("{f}: stress vs FD of the SCF energy worst {worst:.2e}");
        assert!(worst < 5e-7, "{f}: {worst:e}");
        let fp = fixture_exx(
            cell_of(&H2),
            n,
            parent,
            Jk::Dense,
            grid.clone(),
            ExxDiv::Ewald,
        );
        let sib = mdiff(&hybrid_stress(&fp).de_deps, &s.de_deps);
        eprintln!("{f}: stress vs {parent} differs by {sib:.2e}");
        assert!(sib > 1e-4, "{f}: parent sibling too close");
    }
}

/// What stays refused, on the library gates the bindings share: the
/// open-shell hybrid derivatives and the other hybrid meta-GGAs. (The RKS
/// RS-GDF hybrid derivative was refused here until #731; it is anchored in
/// `pbc_kxcgrad_mgga_hybrid_rsgdf.rs` and admitted below.)
#[test]
fn open_shell_hybrid_mgga_derivatives_and_other_hybrids_stay_refused() {
    use ferric_pbc::kxcgrad::{check_deriv_functional, DerivSpin};
    for f in ["SCAN0", "TPSSh"] {
        check_deriv_functional(DerivSpin::Restricted, false, f).expect(f);
        check_deriv_functional(DerivSpin::Restricted, true, f).expect(f);
        for spin in [DerivSpin::Unrestricted, DerivSpin::RestrictedOpen] {
            let e = check_deriv_functional(spin, false, f)
                .expect_err(f)
                .to_string();
            assert!(e.contains("hybrid meta-GGA force and stress"), "{f}: {e}");
        }
    }
    for f in ["M06-2X", "r2SCAN0"] {
        let e = check_deriv_functional(DerivSpin::Restricted, false, f)
            .expect_err(f)
            .to_string();
        assert!(e.contains("meta-GGA"), "{f}: {e}");
    }
}
