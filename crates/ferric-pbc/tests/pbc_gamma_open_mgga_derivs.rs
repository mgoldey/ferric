//! Gamma-point open-shell meta-GGA (SCAN / r2SCAN / TPSS) forces and stress (issue #492),
//! `ferric_pbc::gamma_mgga::{gamma_uks_mgga_gradient, gamma_uks_mgga_stress,
//! gamma_roks_mgga_gradient, gamma_roks_mgga_stress}`: the pure SCAN / r2SCAN /
//! TPSS Gamma SCF (`gamma_uks`, `gamma_roks`: real lattice-summed AOs, the Gamma J
//! and the polarized XC with per-spin tau) routed into the 1x1x1 k-point UKS /
//! ROKS force and stress.
//!
//! Because the derivative IS the k-point code (itself validated against FD and
//! PySCF, `pbc_kuxc_mgga.rs`, `pbc_kroks_mgga.rs`), the oracles that test the
//! ROUTE are constructions the k-point code does not share:
//!
//! * central FD of the GAMMA SCF energy (a fresh `gamma_uks` / `gamma_roks`
//!   per displaced atom / strained cell): physics hypothesis, the `h^2`
//!   truncation floor; artifact hypothesis, a glue slip (a spin density or
//!   Fock handed over swapped or unscaled, the hcore rebuilt from another
//!   config, a missing per-spin tau term) misses by `>= 1e-5`.
//! * the routed Gamma force equals the k-point force of a SEPARATELY converged
//!   `solve_kuks` / `solve_kroks` on a 1x1x1 mesh and the same atom-centred
//!   grid (the Gamma point IS that mesh): a GLUE check, the derivative code is
//!   shared.
//! * refusals and the Fock guard: a restricted result, a range-separated
//!   functional, a config that is not the SCF's, a ROKS result without spin
//!   Focks (stress), a raw meta-GGA component name.
//!
//! MUTATION LEDGER (per-spin tau, production-wired `KXcMutation` /
//! `KXcStressMutation` through the Gamma route; each must miss the FD of the
//! Gamma energy by more than `MUTANT_BAR`, asserted below; measured misses
//! 2026-11-30, SCAN): force `TauNoAo` 1.48e-2 (UKS, ROKS), `TauDoubled`
//! 1.48e-2, `NoWeightDeriv` 1.44e-1; stress `NoTauStrain` 2.17e-2 (UKS) /
//! 2.32e-2 (ROKS), `TauDoubled` 2.17e-2 / 2.32e-2, `NoWeightDeriv` 5.89e-1.
//! TPSS (measured 2026-11-30, same cell): force vs FD 4.7e-10 (UKS) / 5.3e-10
//! (ROKS), dE/deps vs FD 7.1e-8 / 7.0e-8; routed vs separately converged 1x1x1
//! force 2.6e-11 / 1.6e-12, dE/deps 1.1e-10 / 8.5e-12, energy 9e-16 / 2e-16.
//! Routed vs separately converged 1x1x1: force 3.6e-13 (UKS SCAN) / 2.6e-13
//! (ROKS SCAN) / 1.6e-11 (UKS r2SCAN) / 3.2e-13 (ROKS r2SCAN), UKS stress
//! 2.0e-12 (SCAN) / 7.7e-11 (r2SCAN), energy 1e-15.
//!
//! The h sweeps, r2SCAN stress, the third strain component and the wider
//! mutant list are weekly (`validation_pbc_gamma_open_mgga_derivs.rs`).
//!
//! NOT covered: the RS-GDF J (its own anchors: `pbc_gamma_open_mgga_rsgdf.rs`),
//! a caller-supplied grid, p/d shells. TPSS has no mutation ledger of its own
//! (the ledger hooks are functional-blind and are exercised on SCAN).

mod common;
#[path = "gamma_open_mgga_derivs_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::PeriodicGridConfig;
use ferric_pbc::gamma_mgga::{
    gamma_roks_mgga_gradient, gamma_roks_mgga_stress, gamma_uks_mgga_gradient,
    gamma_uks_mgga_stress,
};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kuks::{solve_kuks_keep, KUksConfig};
use ferric_pbc::kuxcgrad::{kpoint_roks_gradient, kpoint_uks_gradient, KUksGradConfig};
use ferric_pbc::kuxcstress::{kpoint_roks_stress, kpoint_uks_stress, KUksStressConfig};
use ferric_pbc::kxcgrad::{KRksGradConfig, KXcGrid};
use ferric_pbc::kxcstress::KRksStressConfig;
use support::*;

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan_gamma_force_matches_fd_of_the_gamma_energy() {
    force_case(Spin::Uks, "SCAN", &FORCE_MUTANTS);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan_gamma_force_matches_fd_of_the_gamma_energy() {
    force_case(Spin::Roks, "SCAN", &FORCE_MUTANTS);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan_gamma_stress_matches_fd_of_the_gamma_energy() {
    stress_case(Spin::Uks, "SCAN", &STRESS_MUTANTS);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan_gamma_stress_matches_fd_of_the_gamma_energy() {
    stress_case(Spin::Roks, "SCAN", &STRESS_MUTANTS);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_r2scan_gamma_force_matches_fd_of_the_gamma_energy() {
    force_case(Spin::Uks, "r2SCAN", &[]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_r2scan_gamma_force_matches_fd_of_the_gamma_energy() {
    force_case(Spin::Roks, "r2SCAN", &[]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_tpss_gamma_force_matches_fd_of_the_gamma_energy() {
    force_case(Spin::Uks, "TPSS", &[]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_tpss_gamma_stress_matches_fd_of_the_gamma_energy() {
    stress_case(Spin::Uks, "TPSS", &[]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_tpss_gamma_force_matches_fd_of_the_gamma_energy() {
    force_case(Spin::Roks, "TPSS", &[]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_tpss_gamma_stress_matches_fd_of_the_gamma_energy() {
    stress_case(Spin::Roks, "TPSS", &[]);
}

/// GLUE: the routed Gamma force and stress equal the k-point derivative of a
/// SEPARATELY converged 1x1x1 SCF on the same grid and hcore (the Gamma point
/// IS that mesh).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_gamma_derivatives_are_the_one_point_mesh_ones() {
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
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        // UKS force and stress.
        let g = gamma(cell.clone(), f, Spin::Uks);
        let mut kc = KUksConfig::new(&cell, ExxDiv::Ewald, f);
        kc.kuhf.hcore = hcfg();
        kc.kuhf.scf.energy_conv = 1e-13;
        kc.kuhf.scf.grad_conv = 1e-10;
        kc.grid = grid();
        let (k, ret) = solve_kuks_keep(&cell, &prep, None, &mesh, &kc).unwrap();
        let jk = ret.grad_jk(None, &rcfg).unwrap();
        let kf = kpoint_uks_gradient(&cell, &prep, &mesh, &hcfg(), &ret.hk, jk, &k.scf, f, &kcfg)
            .unwrap();
        let d = diff(&force(&g, None).grad, &kf.grad);
        eprintln!(
            "UKS {f}: Gamma routed vs 1x1x1 force {d:.2e}; dE {:.1e}",
            g.scf.energy - k.scf.energy
        );
        assert!(d < GLUE_BAR, "UKS {f} force: {d:e}");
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
        // One Gamma stress per functional, not one per component.
        let gs = stress(&g, None);
        let ds = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .fold(0.0_f64, |m, (i, j)| {
                m.max(finite_residual((gs.de_deps[i][j] - ks.de_deps[i][j]).abs()))
            });
        eprintln!("UKS {f}: Gamma routed vs 1x1x1 dE/deps {ds:.2e}");
        assert!(ds < GLUE_BAR, "UKS {f} stress: {ds:e}");

        // ROKS force.
        let g = gamma(cell.clone(), f, Spin::Roks);
        let mut kc = KRoksConfig::new(&cell, ExxDiv::Ewald, f);
        kc.rohf.hcore = hcfg();
        kc.rohf.scf.energy_conv = 1e-13;
        kc.rohf.scf.grad_conv = 1e-10;
        kc.grid = grid();
        let (k, ret) = solve_kroks_keep(&cell, &prep, None, &mesh, &kc).unwrap();
        let jk = ret.grad_jk(None, &rcfg).unwrap();
        let kf = kpoint_roks_gradient(&cell, &prep, &mesh, &hcfg(), &ret.hk, jk, &k.scf, f, &kcfg)
            .unwrap();
        let d = diff(&force(&g, None).grad, &kf.grad);
        eprintln!(
            "ROKS {f}: Gamma routed vs 1x1x1 force {d:.2e}; dE {:.1e}",
            g.scf.energy - k.scf.energy
        );
        assert!(d < GLUE_BAR, "ROKS {f} force: {d:e}");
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
        let gs = stress(&g, None);
        let ds = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .fold(0.0_f64, |m, (i, j)| {
                m.max(finite_residual((gs.de_deps[i][j] - ks.de_deps[i][j]).abs()))
            });
        eprintln!("ROKS {f}: Gamma routed vs 1x1x1 dE/deps {ds:.2e}");
        assert!(ds < GLUE_BAR, "ROKS {f} stress: {ds:e}");
    }
}

/// The route refuses what it cannot differentiate, by name: the wrong spin
/// result, a range-separated functional or kernel, a config that is not the
/// SCF's (Fock guard), a ROKS stress without spin Focks; and the library
/// request gates pass SCAN / r2SCAN / TPSS while a raw component name stays
/// refused.
#[test]
fn refusals_and_the_request_gates() {
    use ferric_pbc::dft::{check_gamma_roks_request, check_gamma_uks_request};
    use ferric_pbc::kxcgrad::Deriv;
    let gu = gamma(cell_of(&H3), "SCAN", Spin::Uks);
    let gr = gamma(cell_of(&H3), "SCAN", Spin::Roks);
    // Wrong spin.
    let e = gamma_roks_mgga_gradient(&gu.cell, &gu.prep, &hcfg(), &gu.scf, &gr.rcfg, &dcfg())
        .unwrap_err()
        .to_string();
    assert!(e.contains("restricted-open-shell"), "{e}");
    let e = gamma_uks_mgga_stress(&gr.cell, &gr.prep, &hcfg(), &gr.scf, &gu.ucfg, &dcfg())
        .unwrap_err()
        .to_string();
    assert!(e.contains("unrestricted"), "{e}");
    // Another functional than the SCF's: the Fock guard.
    let mut other = uks_cfg("r2SCAN");
    other.grid = gu.ucfg.grid.clone();
    let e = gamma_uks_mgga_gradient(&gu.cell, &gu.prep, &hcfg(), &gu.scf, &other, &dcfg())
        .unwrap_err()
        .to_string();
    assert!(e.contains("differs") || e.contains("Fock"), "{e}");
    // Another grid: the Fock guard.
    let mut coarse = uks_cfg("SCAN");
    coarse.grid = PeriodicGridConfig::with_size(12, 26);
    let e = gamma_uks_mgga_gradient(&gu.cell, &gu.prep, &hcfg(), &gu.scf, &coarse, &dcfg())
        .unwrap_err()
        .to_string();
    assert!(e.contains("differs") || e.contains("Fock"), "{e}");
    // A range-separated functional goes through gamma_rsh.
    let rsh = uks_cfg("HSE06");
    let e = gamma_uks_mgga_gradient(&gu.cell, &gu.prep, &hcfg(), &gu.scf, &rsh, &dcfg())
        .unwrap_err()
        .to_string();
    assert!(e.contains("range-separated"), "{e}");
    // The ROKS stress needs the spin Focks.
    let mut bare = gr.scf.clone();
    bare.rohf_spin_focks = None;
    let e = gamma_roks_mgga_stress(&gr.cell, &gr.prep, &hcfg(), &bare, &gr.rcfg, &dcfg())
        .unwrap_err()
        .to_string();
    assert!(e.contains("spin Focks"), "{e}");
    // Request gates: SCAN / r2SCAN / TPSS derivatives pass, raw names do not.
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        for d in [&[Deriv::Force][..], &[Deriv::Stress][..], &[][..]] {
            check_gamma_uks_request(f, d).unwrap_or_else(|e| panic!("UKS {f}: {e}"));
            check_gamma_roks_request(f, d).unwrap_or_else(|e| panic!("ROKS {f}: {e}"));
        }
    }
    for gate in [check_gamma_uks_request, check_gamma_roks_request] {
        let e = gate("MGGA_X_TPSS", &[Deriv::Force])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("unsupported at the Gamma-point"),
            "MGGA_X_TPSS: {e}"
        );
    }
    // The SCAN0 / TPSSh hybrids and the range-separated LC-TMLYP pass every
    // request since #731 (anchors: `pbc_gamma_open_hybrid_mgga_derivs.rs`);
    // other hybrid meta-GGAs and raw names are refused by name.
    for gate in [check_gamma_uks_request, check_gamma_roks_request] {
        for f in ["SCAN0", "TPSSh", "HYB_MGGA_XC_LC_TMLYP"] {
            for d in [&[][..], &[Deriv::Force][..], &[Deriv::Stress][..]] {
                gate(f, d).unwrap_or_else(|e| panic!("{f}: {e}"));
            }
        }
        for f in ["HYB_MGGA_X_M11", "MGGA_X_TPSS"] {
            let e = gate(f, &[Deriv::Force]).unwrap_err().to_string();
            assert!(e.contains("unsupported at the Gamma-point"), "{f}: {e}");
        }
    }
    // The J/K half: the pure open-shell meta-GGAs run on either J since #492 and
    // the SCAN0 / TPSSh hybrids since #731 (`pbc_gamma_open_mgga_rsgdf.rs`);
    // LC-TMLYP on RS-GDF stays refused.
    ferric_pbc::dft::check_gamma_open_mgga_jk("SCAN", "UKS", true).unwrap();
    ferric_pbc::dft::check_gamma_open_mgga_jk("SCAN0", "UKS", true).unwrap();
    let e = ferric_pbc::dft::check_gamma_open_mgga_jk("HYB_MGGA_XC_LC_TMLYP", "UKS", true)
        .unwrap_err()
        .to_string();
    assert!(e.contains("dense-AFT"), "{e}");
}
