//! Issue #498, "fixtures beyond H/STO-3G" (validation tier): the slower
//! CLI-vs-library anchors of `periodic_heavy_anchors.rs` (see its module doc
//! for the cell, the settings and what a bit-equal anchor can and cannot see).
//!
//! * p shells (H + one p, zeta 1.0): the k-point RKS HSE06 stress, the
//!   k-point UKS SCAN force, SCAN / r2SCAN stress and HSE06 force, and the
//!   Gamma UKS CAM-B3LYP force; and (issue #498 (e)) the k-point ROKS SCAN /
//!   r2SCAN force and stress, ROKS HSE06 stress, the Gamma ROKS CAM-B3LYP
//!   force, and the RS-GDF range-separated stress (k-point UKS) and force
//!   (Gamma UKS). The cheaper (<= ~40 s) new p-shell anchors -- k-point RKS
//!   TPSS force and stress, Gamma RKS SCAN force, k-point RKS CAM-B3LYP force
//!   and stress and Gamma RKS HSE06 force on RS-GDF -- are per-commit tier
//!   tests in `periodic_heavy_anchors.rs`.
//! * d shells (H + p + pure d, zeta 1.0): k-point RKS HSE06 force and stress,
//!   k-point UKS SCAN force; k-point ROKS SCAN force, k-point RKS TPSS force,
//!   Gamma RKS SCAN force.
//! * A heavy atom, bundled STO-3G (Li 1s, 2s, 2p on a Z = 3 nucleus): the
//!   k-point RKS HSE06 force and stress on LiH, the k-point UKS SCAN force on
//!   the LiH2 doublet, the k-point ROKS SCAN force on LiH2 and the Gamma RKS
//!   SCAN force on LiH. Li's 1s exponent (16.1) sets a dense-AFT G sphere ~10x
//!   the H cells', so each derivative evaluation costs minutes, not seconds.
//!
//! Measured 2026-10-26 (test profile, one test at a time; the times are in
//! the ignore reasons): every CLI run and library call bit-equal. The #498 (e)
//! additions (2026-11-30, release profile, ~3.5 load average: the times carry
//! contention) are bit-equal too, each with a sibling that must differ: the
//! UKS state of the same doublet for ROKS (force 2.0e-3 to 2.5e-3, stress
//! 1.5e-5 to 1.0e-4), TPSS vs SCAN for the meta-GGAs, HSE06 for Gamma ROKS
//! CAM-B3LYP (2.3e-3), the dense-AFT J/K for RS-GDF (3.9e-7 to 8.8e-5).
//!
//! COST: the pre-#498 (e) anchors are ~42 min of summed test time locally
//! (~70 min on CI at the ~1.6x CI/local spread); the (e) additions in this
//! file add ~24 min locally (~39 min on CI): p shell ~10.5 min, d shell ~4 min,
//! Li ~10 min. Dealt by `count:K/4` (round-robin in name order, see the
//! validation job in ci.yml; `cargo nextest list --profile validation
//! --run-ignored only --partition count:K/4` on this binary), so the per-shard
//! split moves with every added name: re-list before trusting an older shard
//! breakdown. Shard 2 is the tier's tightest (ecp_gradient_ch2i_uhf; ci.yml's
//! timeout note). If the added Li tests (343 s and 249 s locally) do not fit
//! a shard's budget, they are the ones to move to an `exhaustive` tier.

// Both harnesses (`heavy_anchors_cli`, `open_rsh_cli`) include the same
// `support/cli_bin.rs`, each from its own module.
#![allow(clippy::duplicate_mod)]

mod heavy_anchors_cli;

use heavy_anchors_cli::*;

// ──────────────────────────────────────────────────────────── p shells ──

#[test]
#[ignore = "validation: p-shell k-point RKS HSE06 stress, ~40 s"]
fn kpoint_rks_hse06_stress_p_shell_equals_the_library_bit_for_bit() {
    stress_anchor("krks-hse-p-stress", H2_SP, "rhf", "HSE06", lib_krks_stress);
}

#[test]
#[ignore = "validation: p-shell k-point UKS SCAN force, ~60 s"]
fn kpoint_uks_scan_force_p_shell_equals_the_library_bit_for_bit() {
    force_anchor(
        "kuks-scan-p",
        H3_SP,
        "uhf",
        "SCAN",
        "[1, 1, 2]",
        lib_kuks_force,
    );
}

#[test]
#[ignore = "validation: p-shell Gamma UKS CAM-B3LYP force, ~55 s"]
fn gamma_uks_cam_b3lyp_force_p_shell_equals_the_library_bit_for_bit() {
    force_anchor("guks-cam-p", H3_SP, "uhf", CAM, "", lib_gamma_uks_rsh_force);
}

#[test]
#[ignore = "validation: p-shell k-point UKS SCAN stress, ~62 s"]
fn kpoint_uks_scan_stress_p_shell_equals_the_library_bit_for_bit() {
    stress_anchor("kuks-scan-p-stress", H3_SP, "uhf", "SCAN", lib_kuks_stress);
}

#[test]
#[ignore = "validation: p-shell k-point UKS r2SCAN stress, ~63 s"]
fn kpoint_uks_r2scan_stress_p_shell_equals_the_library_bit_for_bit() {
    stress_anchor(
        "kuks-r2scan-p-stress",
        H3_SP,
        "uhf",
        "r2SCAN",
        lib_kuks_stress,
    );
}

#[test]
#[ignore = "validation: p-shell k-point UKS HSE06 force, ~80 s"]
fn kpoint_uks_hse06_force_p_shell_equals_the_library_bit_for_bit() {
    force_anchor(
        "kuks-hse-p",
        H3_SP,
        "uhf",
        "HSE06",
        "[1, 1, 2]",
        lib_kuks_force,
    );
}

// ──────────────────────────────────────────────────────────── d shells ──

#[test]
#[ignore = "validation: d-shell k-point RKS HSE06 force, ~95 s"]
fn kpoint_rks_hse06_force_d_shell_equals_the_library_bit_for_bit() {
    force_anchor(
        "krks-hse-d",
        H2_SPD,
        "rhf",
        "HSE06",
        "[1, 1, 2]",
        lib_krks_force,
    );
}

#[test]
#[ignore = "validation: d-shell k-point RKS HSE06 stress, ~140 s"]
fn kpoint_rks_hse06_stress_d_shell_equals_the_library_bit_for_bit() {
    stress_anchor("krks-hse-d-stress", H2_SPD, "rhf", "HSE06", lib_krks_stress);
}

#[test]
#[ignore = "validation: d-shell k-point UKS SCAN force, ~190 s"]
fn kpoint_uks_scan_force_d_shell_equals_the_library_bit_for_bit() {
    force_anchor(
        "kuks-scan-d",
        H3_SPD,
        "uhf",
        "SCAN",
        "[1, 1, 2]",
        lib_kuks_force,
    );
}

// ───────────────────────────────────────────────────── heavy atom (Li) ──

#[test]
#[ignore = "validation: LiH k-point RKS HSE06 force (dense AFT, Li 1s G sphere), ~9 min"]
fn kpoint_rks_hse06_force_lih_equals_the_library_bit_for_bit() {
    force_anchor(
        "krks-hse-lih",
        LIH,
        "rhf",
        "HSE06",
        "[1, 1, 2]",
        lib_krks_force,
    );
}

#[test]
#[ignore = "validation: LiH k-point RKS HSE06 stress (dense AFT, Li 1s G sphere), ~13 min"]
fn kpoint_rks_hse06_stress_lih_equals_the_library_bit_for_bit() {
    stress_anchor("krks-hse-lih-stress", LIH, "rhf", "HSE06", lib_krks_stress);
}

#[test]
#[ignore = "validation: LiH2 k-point UKS SCAN force (dense AFT, Li 1s G sphere), ~8 min"]
fn kpoint_uks_scan_force_lih2_equals_the_library_bit_for_bit() {
    force_anchor(
        "kuks-scan-lih2",
        LIH2,
        "uhf",
        "SCAN",
        "[1, 1, 2]",
        lib_kuks_force,
    );
}

// ──────────────────────────────── beyond UKS / RKS: ROKS, TPSS, Gamma SCAN ──
//
// The routes below had a bit-equal CLI anchor on the H/STO-3G cells only
// (`periodic_kroks_mgga_derivs.rs`, `periodic_open_rsh_derivs.rs`,
// `periodic_kpoint_ks_optimize.rs`). Each takes the force at the INPUT
// geometry (`max_steps = 0`: one SCF and one derivative; every cell here sits
// off every symmetry axis) and, because a bit-equal pass cannot see a route
// that is wired to the wrong state, asserts a SIBLING the mis-route would have
// produced differs: the UKS state of the same doublet for ROKS, another
// functional for the meta-GGAs and the range-separated hybrids.

/// The sibling floors: forces in Ha/Bohr, stresses in Ha/Bohr^3.
const SIB_FORCE: f64 = 1e-5;
const SIB_STRESS: f64 = 1e-6;

fn kroks_force_case(tag: &str, sys: System, f: &str) {
    let (x, g) = force_anchor_steps(tag, sys, "rohf", f, "[1, 1, 2]", lib_kroks_force, 0);
    let (_, uks) = lib_kuks_force(&sys, f, &x);
    assert_sibling_differs(tag, "UKS, same functional", &g, &uks, SIB_FORCE);
}

fn kroks_stress_case(tag: &str, sys: System, f: &str) {
    let s = stress_anchor(tag, sys, "rohf", f, lib_kroks_stress);
    let (_, uks) = lib_kuks_stress(&sys, f);
    assert_sibling_differs(tag, "UKS, same functional", &s, &uks, SIB_STRESS);
}

#[test]
#[ignore = "validation: p-shell k-point ROKS SCAN force, ~52 s"]
fn kpoint_roks_scan_force_p_shell_equals_the_library_bit_for_bit() {
    kroks_force_case("kroks-scan-p", H3_SP, "SCAN");
}

#[test]
#[ignore = "validation: p-shell k-point ROKS r2SCAN force, ~51 s"]
fn kpoint_roks_r2scan_force_p_shell_equals_the_library_bit_for_bit() {
    kroks_force_case("kroks-r2scan-p", H3_SP, "r2SCAN");
}

#[test]
#[ignore = "validation: p-shell k-point ROKS SCAN stress, ~74 s"]
fn kpoint_roks_scan_stress_p_shell_equals_the_library_bit_for_bit() {
    kroks_stress_case("kroks-scan-p-stress", H3_SP, "SCAN");
}

#[test]
#[ignore = "validation: p-shell k-point ROKS r2SCAN stress, ~81 s"]
fn kpoint_roks_r2scan_stress_p_shell_equals_the_library_bit_for_bit() {
    kroks_stress_case("kroks-r2scan-p-stress", H3_SP, "r2SCAN");
}

#[test]
#[ignore = "validation: p-shell k-point ROKS HSE06 stress, ~129 s"]
fn kpoint_roks_hse06_stress_p_shell_equals_the_library_bit_for_bit() {
    kroks_stress_case("kroks-hse-p-stress", H3_SP, "HSE06");
}

#[test]
#[ignore = "validation: p-shell Gamma ROKS CAM-B3LYP force, ~73 s"]
fn gamma_roks_cam_b3lyp_force_p_shell_equals_the_library_bit_for_bit() {
    let tag = "groks-cam-p";
    let (x, g) = force_anchor_steps(tag, H3_SP, "rohf", CAM, "", lib_gamma_roks_rsh_force, 0);
    let (_, hse) = lib_gamma_roks_rsh_force(&H3_SP, "HSE06", &x);
    assert_sibling_differs(tag, "HSE06", &g, &hse, 1e-4);
}

// ─────────────────────────────────── RS-GDF J/K on the p-shell cell ──
//
// The range-separated hybrid derivatives on `jk = "rsgdf"` (cc-pVDZ-RI at the
// default gdf_omega, SR column rotation on). The open-shell and Gamma runs use
// the shared harness of `periodic_open_rsh_derivs.rs`, whose `Run { sp: true }`
// is this file's STO-3G + p cell; the k-point RKS ones are in
// `periodic_heavy_anchors.rs`. The basis size (8 functions for H2, 12 for the H3
// doublet) is asserted on both sides. Before this only the k-point UKS
// CAM-B3LYP force had a p-shell RS-GDF anchor. The sibling is the same
// functional on the dense-AFT J/K: a CLI that dropped the RS-GDF source would
// match it instead. The CLI has no Gamma stress; the Gamma RS-GDF stress is
// Python-only (test_pbc_heavy_anchors.py).

mod open_rsh_cli;
use open_rsh_cli as rs;

fn rs_p<'a>(tag: &'a str, spin: rs::Spin, f: &'a str, kpoints: bool, task: &'a str) -> rs::Run<'a> {
    rs::Run {
        sp: true,
        rsgdf: true,
        kpoints,
        ..rs::Run::new(tag, spin, f, task)
    }
}

fn rsgdf_force_case(r: &rs::Run) {
    let c = rs::force_anchor(r);
    let (_, dense) = rs::lib_force(&r.with(r.functional, false), Some(&c.1));
    assert_sibling_differs(r.tag, "dense-AFT J/K", &c.2, &dense, 1e-6);
}

fn rsgdf_stress_case(r: &rs::Run) {
    let (_, s) = rs::stress_anchor(r);
    let (_, dense) = rs::lib_stress(&r.with(r.functional, false));
    assert_sibling_differs(r.tag, "dense-AFT J/K", &s, &dense, 1e-8);
}

#[test]
#[ignore = "validation: p-shell k-point UKS CAM-B3LYP stress on RS-GDF, ~97 s"]
fn kpoint_uks_cam_b3lyp_rsgdf_stress_p_shell_equals_the_library_bit_for_bit() {
    let r = rs_p("rs-kuks-cam-s", rs::Spin::Uks, rs::CAM, true, "stress");
    rsgdf_stress_case(&r);
}

#[test]
#[ignore = "validation: p-shell Gamma UKS CAM-B3LYP force on RS-GDF, ~78 s"]
fn gamma_uks_cam_b3lyp_rsgdf_force_p_shell_equals_the_library_bit_for_bit() {
    let r = rs_p("rs-guks-cam-f", rs::Spin::Uks, rs::CAM, false, "optimize");
    rsgdf_force_case(&r);
}

// ───────────────────── d shells and Li: ROKS, TPSS and Gamma meta-GGA ──

#[test]
#[ignore = "validation: d-shell k-point ROKS SCAN force, ~147 s"]
fn kpoint_roks_scan_force_d_shell_equals_the_library_bit_for_bit() {
    kroks_force_case("kroks-scan-d", H3_SPD, "SCAN");
}

#[test]
#[ignore = "validation: d-shell k-point RKS TPSS force, ~52 s"]
fn kpoint_rks_tpss_force_d_shell_equals_the_library_bit_for_bit() {
    let tag = "krks-tpss-d";
    let (x, g) = force_anchor_steps(tag, H2_SPD, "rhf", "TPSS", "[1, 1, 2]", lib_krks_force, 0);
    let (_, scan) = lib_krks_force(&H2_SPD, "SCAN", &x);
    assert_sibling_differs(tag, "SCAN", &g, &scan, 1e-4);
}

#[test]
#[ignore = "validation: d-shell Gamma RKS SCAN force (routed 1x1x1), ~36 s"]
fn gamma_rks_scan_force_d_shell_equals_the_library_bit_for_bit() {
    let tag = "grks-scan-d";
    let (x, g) = force_anchor_steps(tag, H2_SPD, "rhf", "SCAN", "", lib_gamma_rks_mgga_force, 0);
    let (_, tpss) = lib_gamma_rks_mgga_force(&H2_SPD, "TPSS", &x);
    assert_sibling_differs(tag, "TPSS", &g, &tpss, 1e-4);
}

#[test]
#[ignore = "validation: LiH2 k-point ROKS SCAN force (dense AFT, Li 1s G sphere), ~343 s"]
fn kpoint_roks_scan_force_lih2_equals_the_library_bit_for_bit() {
    kroks_force_case("kroks-scan-lih2", LIH2, "SCAN");
}

#[test]
#[ignore = "validation: LiH Gamma RKS SCAN force (routed 1x1x1, Li 1s G sphere), ~249 s"]
fn gamma_rks_scan_force_lih_equals_the_library_bit_for_bit() {
    let tag = "grks-scan-lih";
    let (x, g) = force_anchor_steps(tag, LIH, "rhf", "SCAN", "", lib_gamma_rks_mgga_force, 0);
    let (_, tpss) = lib_gamma_rks_mgga_force(&LIH, "TPSS", &x);
    assert_sibling_differs(tag, "TPSS", &g, &tpss, 1e-4);
}

// Issue #498: the range-split RS-GDF derivatives (the library gate anchors the
// k-point RKS PBE0 force and stress) on a p-shell cell. CLI == library bit for
// bit on the SPLIT fit; the unsplit fit of the same cell is another set of
// bits within the split's truncation (a wiring that dropped the split on the
// derivative path would be bit-equal to it, and a derivative of the unsplit
// energy would not be the split one).
#[test]
#[ignore = "validation: p-shell k-point RKS PBE0 range-split RS-GDF force and stress"]
fn kpoint_rks_pbe0_range_split_p_shell_force_and_stress_equal_the_library_bit_for_bit() {
    let tag = "rs-krks-pbe0-split-f";
    let (x, g) = force_anchor_cell(
        Input {
            tag,
            sys: H2_SP,
            kind: "rhf",
            functional: "PBE0",
            task: "optimize",
            kmesh: "[1, 1, 2]",
            steps: 0,
            cell_extra: RSGDF_SPLIT_KEYS,
        },
        lib_krks_force_rsgdf_split,
    );
    let (_, off) = lib_krks_force_rsgdf(&H2_SP, "PBE0", &x);
    let d = max_diff(&g, &off);
    eprintln!("{tag}: split vs unsplit force differs by {d:.2e}");
    assert!(g != off, "{tag}: the split changed no bit");
    assert!(d < 1e-6, "{tag}: split force is not the unsplit one: {d:e}");

    let tag = "rs-krks-pbe0-split-s";
    let s = stress_anchor_cell(
        tag,
        H2_SP,
        "rhf",
        "PBE0",
        lib_krks_stress_rsgdf_split,
        RSGDF_SPLIT_KEYS,
    );
    let (_, off) = lib_krks_stress_rsgdf(&H2_SP, "PBE0");
    let d = max_diff(&s, &off);
    eprintln!("{tag}: split vs unsplit stress differs by {d:.2e}");
    assert!(s != off, "{tag}: the split changed no bit");
    assert!(
        d < 1e-6,
        "{tag}: split stress is not the unsplit one: {d:e}"
    );
}
