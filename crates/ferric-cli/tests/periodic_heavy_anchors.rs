//! Issue #498, "fixtures beyond H/STO-3G": the CLI-vs-library anchors of the
//! wired periodic derivative routes, on a basis with p shells.
//!
//! Every #498 binding anchor before this file used bundled STO-3G H cells
//! (s functions only), so nothing in the binding-level suite touched an
//! l > 0 shell in a force or stress contraction. Here the cells of
//! `periodic_rsh_open_mgga_derivs.rs` (H2 closed shell, H3 doublet, cubic
//! a = 4 Bohr, dense-AFT J/K, exxdiv ewald, omega 0.8, XC grid 20x50 with a
//! 14 Bohr cutoff, 1x1x2 Gamma-centred mesh or the Gamma point) carry STO-3G
//! H plus one p shell (zeta 1.0, read through `[basis] path` as G94). The
//! extra shell keeps the dense-AFT G sphere of the H/STO-3G cells (it is set
//! by the tightest exponent), which is what keeps these per-commit.
//!
//! Routes here (CLI = library BIT FOR BIT, energy and force at the
//! optimizer's moved geometry): the closed-shell RSH force, k-point HSE06 and
//! Gamma CAM-B3LYP. Every other wired route (closed-shell RSH stress,
//! open-shell UKS SCAN / r2SCAN force and stress, k-point UKS HSE06 force,
//! Gamma UKS CAM-B3LYP force) takes 40-80 s per test on a p-shell cell and is
//! in `validation_periodic_heavy_anchors.rs`, with the d-shell cells and the
//! heavy-atom (LiH / LiH2, STO-3G) cells. The CLI has no Gamma stress; the
//! Gamma RSH stress is anchored in Python (test_pbc_heavy_anchors.py), which
//! also holds the physics check (a central FD of the binding's own energy)
//! for every route on the p-shell cells (nightly, non-blocking).
//!
//! What this file can and cannot see: CLI = library bit for bit catches any
//! glue defect on a p-shell cell (a dropped `[basis] path`, a config field
//! the CLI restates differently, a grid or exxdiv mismatch); the basis guard
//! (`nbasis = 8` printed by the CLI and `PreparedBasis::nbasis()` on the
//! library side) catches a fall-back to an s-only basis. It CANNOT see a
//! defect inside the library's l > 0 derivative contraction, because both
//! sides call the same library. That is the FD anchors' job: one runs here,
//! per commit and PR-gating (the library Gamma RKS CAM-B3LYP force on the
//! p-shell cell against a directional FD of the library energy); the rest are
//! in the Python file, which CI runs only in the nightly, non-blocking
//! coverage job and the validation tier.
//!
//! Measured (2026-10-26, test profile, one test at a time): bit-equal; k-point
//! HSE06 30 s, Gamma CAM-B3LYP 20 s; the FD anchor 9 s.
//!
//! Issue #498 (e) additions, same cells (release profile, 2026-11-30, a loaded
//! box: bit-equal, each with a sibling that must differ): k-point RKS TPSS
//! force 22 s and stress 32 s (SCAN sibling 2.0e-3 / 2.5e-5), Gamma RKS SCAN
//! force 27 s (TPSS sibling 2.3e-3), k-point RKS CAM-B3LYP force 25 s and
//! stress 39 s and Gamma RKS HSE06 force 28 s, all on RS-GDF (dense-AFT
//! sibling 5.3e-5 / 1.2e-6 / 7.4e-6). All use `max_steps = 0`.

// Both harnesses (`heavy_anchors_cli`, `open_rsh_cli`) include the same
// `support/cli_bin.rs`, each from its own module.
#![allow(clippy::duplicate_mod)]

mod heavy_anchors_cli;

use heavy_anchors_cli::*;

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_hse06_force_p_shell_equals_the_library_bit_for_bit() {
    force_anchor(
        "krks-hse-p",
        H2_SP,
        "rhf",
        "HSE06",
        "[1, 1, 2]",
        lib_krks_force,
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_cam_b3lyp_force_p_shell_equals_the_library_bit_for_bit() {
    force_anchor("grks-cam-p", H2_SP, "rhf", CAM, "", lib_gamma_rks_rsh_force);
}

/// The PR-gating PHYSICS anchor of the p-shell derivative path (the Python
/// FD anchors run only in the nightly, non-blocking coverage job and in the
/// validation tier): the library Gamma RKS CAM-B3LYP force on H2 + p (the
/// route the CLI anchor above pins to the CLI) against a central FD of the
/// library's own energy along [`generic_direction`], h = 1e-4 Bohr.
///
/// Mutant (`if ax > 0` -> `if ax > 1` at the x lowering term of the k-point
/// pair-FT derivative, crates/ferric-pbc/src/pair_ft/residues.rs, which the
/// Gamma range-separated force runs through; s shells are blind to it):
/// KILLED, miss 4.6e-5, while the two CLI = library anchors above pass under
/// it (both sides call the mutated library). Measured clean: miss 5.2e-10
/// (Prescott kernel 5.2e-10); axis shares of g . d 6.6e-3 / 1.3e-3 / 6.8e-2;
/// 9 s.
#[test]
fn gamma_rks_cam_b3lyp_force_p_shell_matches_fd_of_the_library_energy() {
    let x0: Vec<f64> = H2_SP.atoms.iter().flatten().copied().collect();
    let d = generic_direction(H2_SP.atoms.len());
    let (_, g) = lib_gamma_rks_rsh_force(&H2_SP, CAM, &x0);
    let moved = |s: f64| -> Vec<f64> { x0.iter().zip(&d).map(|(x, v)| x + s * v).collect() };
    let ep = lib_gamma_rks_rsh_energy(&H2_SP, CAM, &moved(FD_H));
    let em = lib_gamma_rks_rsh_energy(&H2_SP, CAM, &moved(-FD_H));
    let fd = (ep - em) / (2.0 * FD_H);
    let gd: f64 = g.iter().zip(&d).map(|(a, b)| a * b).sum();
    // Each Cartesian branch contributes: a defect in any one axis moves g . d.
    for axis in 0..3 {
        let share: f64 = (0..H2_SP.atoms.len())
            .map(|i| g[3 * i + axis] * d[3 * i + axis])
            .sum();
        eprintln!("axis {axis}: share of g.d {share:.3e}");
        assert!(
            share.abs() > 1e-4,
            "axis {axis}: share {share:e} is trivial"
        );
    }
    let miss = (gd - fd).abs();
    eprintln!("Gamma RKS CAM-B3LYP p-shell: g.d {gd:.12e} FD {fd:.12e} miss {miss:.2e}");
    assert!(miss < FD_BAR, "analytic g.d {gd} vs FD {fd}: miss {miss:e}");
}

const FD_H: f64 = 1e-4;
/// Measured miss 5.2e-10 (the h^2 floor of the H/STO-3G cells); bar ~100x
/// that and ~900x below the p-lowering mutant's 4.6e-5.
const FD_BAR: f64 = 5e-8;

// ───────────────── issue #498 (e): TPSS, Gamma SCAN, RS-GDF (p shell) ──
//
// CLI force / stress at the INPUT geometry (`max_steps = 0`) == library bit for
// bit, plus a SIBLING a mis-route would have produced (another functional or
// the dense-AFT J/K) that must differ. The ROKS, UKS-on-RS-GDF and heavier
// routes are in `validation_periodic_heavy_anchors.rs`.

mod open_rsh_cli;
use open_rsh_cli as rs;

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_tpss_force_p_shell_equals_the_library_bit_for_bit() {
    let tag = "krks-tpss-p";
    let (x, g) = force_anchor_steps(tag, H2_SP, "rhf", "TPSS", "[1, 1, 2]", lib_krks_force, 0);
    let (_, scan) = lib_krks_force(&H2_SP, "SCAN", &x);
    assert_sibling_differs(tag, "SCAN", &g, &scan, 1e-4);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_tpss_stress_p_shell_equals_the_library_bit_for_bit() {
    let tag = "krks-tpss-p-stress";
    let s = stress_anchor(tag, H2_SP, "rhf", "TPSS", lib_krks_stress);
    let (_, scan) = lib_krks_stress(&H2_SP, "SCAN");
    assert_sibling_differs(tag, "SCAN", &s, &scan, 1e-6);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_scan_force_p_shell_equals_the_library_bit_for_bit() {
    let tag = "grks-scan-p";
    let (x, g) = force_anchor_steps(tag, H2_SP, "rhf", "SCAN", "", lib_gamma_rks_mgga_force, 0);
    let (_, tpss) = lib_gamma_rks_mgga_force(&H2_SP, "TPSS", &x);
    assert_sibling_differs(tag, "TPSS", &g, &tpss, 1e-4);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_hse06_rsgdf_force_p_shell_equals_the_library_bit_for_bit() {
    let r = rs::Run {
        sp: true,
        rsgdf: true,
        kpoints: false,
        ..rs::Run::new("rs-grks-hse-f", rs::Spin::Rks, "HSE06", "optimize")
    };
    let c = rs::force_anchor(&r);
    let (_, dense) = rs::lib_force(&r.with("HSE06", false), Some(&c.1));
    assert_sibling_differs(r.tag, "dense-AFT J/K", &c.2, &dense, 1e-6);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_cam_b3lyp_rsgdf_force_p_shell_equals_the_library_bit_for_bit() {
    let tag = "rs-krks-cam-f";
    let (x, g) = force_anchor_cell(
        Input {
            tag,
            sys: H2_SP,
            kind: "rhf",
            functional: CAM,
            task: "optimize",
            kmesh: "[1, 1, 2]",
            steps: 0,
            cell_extra: RSGDF_KEYS,
        },
        lib_krks_force_rsgdf,
    );
    let (_, dense) = lib_krks_force(&H2_SP, CAM, &x);
    assert_sibling_differs(tag, "dense-AFT J/K", &g, &dense, 1e-6);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_cam_b3lyp_rsgdf_stress_p_shell_equals_the_library_bit_for_bit() {
    let tag = "rs-krks-cam-s";
    let s = stress_anchor_cell(tag, H2_SP, "rhf", CAM, lib_krks_stress_rsgdf, RSGDF_KEYS);
    let (_, dense) = lib_krks_stress(&H2_SP, CAM);
    assert_sibling_differs(tag, "dense-AFT J/K", &s, &dense, 1e-8);
}
