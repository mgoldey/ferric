//! Gamma-point open-shell force and stress of the global hybrid meta-GGAs
//! SCAN0 and TPSSh on the dense-AFT J/K (issue #731):
//! `gamma_{uks,roks}_mgga_{gradient,stress}` routed into the 1x1x1 k-point
//! derivative, whose open-shell hybrid anchors are in
//! `pbc_kopen_hybrid_mgga_derivs.rs`.
//!
//! The oracles that test the ROUTE are constructions the k-point code does
//! not share (as `pbc_gamma_open_mgga_derivs.rs` for the pure functionals):
//!
//! * central FD of the GAMMA SCF energy (a fresh `gamma_uks` / `gamma_roks`
//!   per displaced atom / strained cell; real lattice-summed AOs, the Gamma
//!   J/K and polarized XC) against the routed force and stress;
//! * the routed force and stress equal those of a SEPARATELY converged
//!   1x1x1 k-point SCF on the same grid (the Gamma point IS that mesh);
//! * the mutation ledger through the Gamma route: the exact-exchange
//!   derivative dropped or scaled twice (`KGradConfig::mutation`,
//!   `xc_stress_mutation`), the tau terms dropped or doubled, must each move
//!   the routed result (FD-validated by the tests above) by more than
//!   `MUTANT_BAR`.

mod common;
#[path = "gamma_open_mgga_derivs_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::gamma_mgga::GammaMggaDerivConfig;
use ferric_pbc::kgrad::{KGradConfig, KGradMutation};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kuks::{solve_kuks_keep, KUksConfig};
use ferric_pbc::kuxcgrad::{kpoint_roks_gradient, kpoint_uks_gradient, KUksGradConfig};
use ferric_pbc::kuxcstress::{kpoint_roks_stress, kpoint_uks_stress, KUksStressConfig};
use ferric_pbc::kxcgrad::{KRksGradConfig, KXcGrid, KXcMutation};
use ferric_pbc::kxcstress::{KRksStressConfig, KXcStressMutation};
use support::*;

/// FD anchors: the routed force (two components) and stress (two strain
/// components) against the central FD of the Gamma SCF energy.
fn hybrid_fd(spin: Spin, f: &str) {
    let g = gamma(cell_of(&H3), f, spin);
    let an = force(&g, None);
    let fd = fd_force(f, spin, &FORCE_ROW);
    let w = worst_force(&an.grad, &fd, &FORCE_ROW);
    let s = stress(&g, None);
    let sfd = fd_stress(f, spin, &STRAIN_ROW);
    let sw = worst_stress(&s.de_deps, &sfd, &STRAIN_ROW);
    eprintln!("{spin:?} {f}: Gamma routed force vs FD {w:.2e}, dE/deps vs FD {sw:.2e}");
    assert!(w < FD_BAR, "{spin:?} {f} force: {w:e}");
    assert!(sw < STRESS_FD_BAR, "{spin:?} {f} stress: {sw:e}");
    let big = an
        .grad
        .iter()
        .fold(0.0_f64, |m, x| m.max(finite_residual(x.abs())));
    assert!(big > 1e-3, "{spin:?} {f}: max |F| {big:e}");
}

/// The exchange and tau mutation ledger through the Gamma route: each defect
/// must move the force and stress away from the (FD-validated above) routed
/// result by more than `MUTANT_BAR`.
fn hybrid_ledger(spin: Spin, f: &str) {
    let g = gamma(cell_of(&H3), f, spin);
    let an = force(&g, None);
    let s0 = stress(&g, None);
    for gm in [KGradMutation::ExchDropped, KGradMutation::ExchScaledTwice] {
        let c = GammaMggaDerivConfig {
            grad: KGradConfig {
                mutation: Some(gm),
                budget_bytes: Some(AMPLE),
                ..Default::default()
            },
            ..dcfg()
        };
        let m = diff(&force_with(&g, &c).unwrap().grad, &an.grad);
        eprintln!("  {spin:?} {f} {gm:?}: force miss {m:.2e}");
        assert!(m > MUTANT_BAR, "{spin:?} {f} {gm:?} survives: {m:e}");
    }
    for m in [KXcMutation::TauNoAo, KXcMutation::TauDoubled] {
        let miss = diff(&force(&g, Some(m)).grad, &an.grad);
        eprintln!("  {spin:?} {f} {m:?}: force miss {miss:.2e}");
        assert!(miss > MUTANT_BAR, "{spin:?} {f} {m:?} survives: {miss:e}");
    }
    for m in [
        KXcStressMutation::ExchDropped,
        KXcStressMutation::ExchScaledTwice,
        KXcStressMutation::NoTauStrain,
    ] {
        let bad = stress(&g, Some(m));
        let miss = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .fold(0.0_f64, |acc, (i, j)| {
                acc.max(finite_residual(
                    (bad.de_deps[i][j] - s0.de_deps[i][j]).abs(),
                ))
            });
        eprintln!("  {spin:?} {f} {m:?}: stress miss {miss:.2e}");
        assert!(miss > MUTANT_BAR, "{spin:?} {f} {m:?} survives: {miss:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan0_gamma_derivatives_match_fd() {
    hybrid_fd(Spin::Uks, "SCAN0");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan0_gamma_derivatives_match_fd() {
    hybrid_fd(Spin::Roks, "SCAN0");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_tpssh_gamma_derivatives_match_fd() {
    hybrid_fd(Spin::Uks, "TPSSh");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_tpssh_gamma_derivatives_match_fd() {
    hybrid_fd(Spin::Roks, "TPSSh");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan0_gamma_mutation_ledger_misses() {
    hybrid_ledger(Spin::Uks, "SCAN0");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan0_gamma_mutation_ledger_misses() {
    hybrid_ledger(Spin::Roks, "SCAN0");
}

/// GLUE: the routed Gamma force and stress equal the k-point derivative of a
/// SEPARATELY converged 1x1x1 SCF on the same grid and hcore.
fn glue(spin: Spin, f: &str) {
    use ferric_pbc::kroks::{solve_kroks_keep, KRoksConfig};
    let cell = cell_of(&H3);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 1]).unwrap();
    let rcfg = ferric_pbc::rsgdf::kpoint::KRsGdfConfig::default();
    let kcfg = KUksGradConfig {
        base: KRksGradConfig {
            grid: KXcGrid::Atom(grid()),
            exxdiv: Some(ExxDiv::Ewald),
            ..Default::default()
        },
        ..Default::default()
    };
    let skcfg = KUksStressConfig {
        base: KRksStressConfig {
            grid: KXcGrid::Atom(grid()),
            exxdiv: Some(ExxDiv::Ewald),
            ..Default::default()
        },
        ..Default::default()
    };
    let g = gamma(cell.clone(), f, spin);
    let (kf, ks, ke) = match spin {
        Spin::Uks => {
            let mut kc = KUksConfig::new(&cell, ExxDiv::Ewald, f);
            kc.kuhf.hcore = hcfg();
            kc.kuhf.scf.energy_conv = 1e-13;
            kc.kuhf.scf.grad_conv = 1e-10;
            kc.grid = grid();
            let (k, ret) = solve_kuks_keep(&cell, &prep, None, &mesh, &kc).unwrap();
            let jk = ret.grad_jk(None, &rcfg).unwrap();
            let kf =
                kpoint_uks_gradient(&cell, &prep, &mesh, &hcfg(), &ret.hk, jk, &k.scf, f, &kcfg)
                    .unwrap();
            let sjk = ret.stress_jk(None, &rcfg).unwrap();
            let ks = kpoint_uks_stress(
                &cell,
                &prep,
                &mesh,
                &hcfg(),
                &ret.hk,
                sjk,
                &k.scf,
                f,
                &skcfg,
            )
            .unwrap();
            (kf, ks, k.scf.energy)
        }
        Spin::Roks => {
            let mut kc = KRoksConfig::new(&cell, ExxDiv::Ewald, f);
            kc.rohf.hcore = hcfg();
            kc.rohf.scf.energy_conv = 1e-13;
            kc.rohf.scf.grad_conv = 1e-10;
            kc.grid = grid();
            let (k, ret) = solve_kroks_keep(&cell, &prep, None, &mesh, &kc).unwrap();
            let jk = ret.grad_jk(None, &rcfg).unwrap();
            let kf =
                kpoint_roks_gradient(&cell, &prep, &mesh, &hcfg(), &ret.hk, jk, &k.scf, f, &kcfg)
                    .unwrap();
            let sjk = ret.stress_jk(None, &rcfg).unwrap();
            let ks = kpoint_roks_stress(
                &cell,
                &prep,
                &mesh,
                &hcfg(),
                &ret.hk,
                sjk,
                &k.scf,
                f,
                &skcfg,
            )
            .unwrap();
            (kf, ks, k.scf.energy)
        }
    };
    let d = diff(&force(&g, None).grad, &kf.grad);
    let gs = stress(&g, None);
    let ds = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .fold(0.0_f64, |m, (i, j)| {
            m.max(finite_residual((gs.de_deps[i][j] - ks.de_deps[i][j]).abs()))
        });
    eprintln!(
        "{spin:?} {f}: Gamma routed vs 1x1x1 force {d:.2e}, dE/deps {ds:.2e}, dE {:.1e}",
        g.scf.energy - ke
    );
    assert!(d < GLUE_BAR, "{spin:?} {f} force: {d:e}");
    assert!(ds < GLUE_BAR, "{spin:?} {f} stress: {ds:e}");
    // Sibling that must differ: the pure parent's force on the same cell.
    let parent = if f == "SCAN0" { "SCAN" } else { "TPSS" };
    let gp = gamma(cell.clone(), parent, spin);
    let dp = diff(&force(&g, None).grad, &force(&gp, None).grad);
    eprintln!("  hybrid vs pure parent {parent}: {dp:.2e}");
    assert!(dp > 1e-4, "hybrid force equals its pure parent: {dp:e}");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_uks_hybrid_derivatives_are_the_one_point_mesh_ones() {
    glue(Spin::Uks, "SCAN0");
    glue(Spin::Uks, "TPSSh");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_roks_hybrid_derivatives_are_the_one_point_mesh_ones() {
    glue(Spin::Roks, "SCAN0");
    glue(Spin::Roks, "TPSSh");
}
