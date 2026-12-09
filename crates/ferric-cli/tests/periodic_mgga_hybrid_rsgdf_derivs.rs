//! Issue #731: the closed-shell SCAN0 / TPSSh hybrid meta-GGA force and stress
//! on the RS-GDF J/K through the CLI (`task = "optimize"` with `max_steps = 0`
//! and `[cell] stress = true`), on the p-shell H2 cell of
//! `periodic_heavy_anchors.rs` (cc-pVDZ-RI aux, SR column rotation on, exxdiv
//! ewald, XC grid 20x50, 1x1x2 mesh).
//!
//! The library gate (`check_deriv_functional`) was the only refusal ("validated
//! on the dense-AFT J/K only"), and both bindings call it, so lifting it there
//! flips the CLI. Each anchor is CLI = library BIT FOR BIT (energy, force or
//! stress; the library restated in `heavy_anchors_cli::lib_krks_*_rsgdf`) with
//! two siblings that must differ: the dense-AFT hybrid (another J/K) and the
//! pure parent on RS-GDF (a route that dropped the exact exchange). The physics
//! anchors (central FD of ferric's own RS-GDF energy, force and strain; the
//! trivial-aux exactness anchor; the K / tau mutants) are
//! `ferric-pbc/tests/pbc_kxcgrad_mgga_hybrid_rsgdf.rs`,
//! `pbc_kxcstress_mgga_hybrid_rsgdf.rs` and `pbc_krks_mgga_rsgdf.rs`.

#![allow(clippy::duplicate_mod)]

mod heavy_anchors_cli;

use heavy_anchors_cli::*;

const SIB_FORCE: f64 = 1e-6;
const SIB_STRESS: f64 = 1e-7;

fn kpoint_rsgdf_force(tag: &str, f: &str, parent: &str) {
    let (x, g) = force_anchor_cell(
        Input {
            tag,
            sys: H2_SP,
            kind: "rhf",
            functional: f,
            task: "optimize",
            kmesh: "[1, 1, 2]",
            steps: 0,
            cell_extra: RSGDF_KEYS,
        },
        lib_krks_force_rsgdf,
    );
    let (_, dense) = lib_krks_force(&H2_SP, f, &x);
    assert_sibling_differs(tag, "dense-AFT J/K", &g, &dense, SIB_FORCE);
    let (_, p) = lib_krks_force_rsgdf(&H2_SP, parent, &x);
    assert_sibling_differs(tag, parent, &g, &p, 1e-5);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan0_rsgdf_force_p_shell_equals_the_library_bit_for_bit() {
    kpoint_rsgdf_force("rs-krks-scan0-f", "SCAN0", "SCAN");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_tpssh_rsgdf_force_p_shell_equals_the_library_bit_for_bit() {
    kpoint_rsgdf_force("rs-krks-tpssh-f", "TPSSh", "TPSS");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan0_rsgdf_stress_p_shell_equals_the_library_bit_for_bit() {
    let tag = "rs-krks-scan0-s";
    let s = stress_anchor_cell(
        tag,
        H2_SP,
        "rhf",
        "SCAN0",
        lib_krks_stress_rsgdf,
        RSGDF_KEYS,
    );
    let (_, dense) = lib_krks_stress(&H2_SP, "SCAN0");
    assert_sibling_differs(tag, "dense-AFT J/K", &s, &dense, SIB_STRESS);
    let (_, p) = lib_krks_stress_rsgdf(&H2_SP, "SCAN");
    assert_sibling_differs(tag, "SCAN", &s, &p, 1e-6);
}

/// The range-split fit (item 4 of #731): the k-point RS-GDF SCAN0 force on the
/// SPLIT build (`[cell] range_split = true`, lambda 1) equals the library bit for
/// bit, and the unsplit RS-GDF force is another set of bits (the split moved
/// primitives; the dense-AFT force is the sibling that differs by the fit error). The physics is `ferric-pbc/tests/pbc_kmgga_hybrid_split.rs`.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan0_split_force_p_shell_equals_the_library_bit_for_bit() {
    let tag = "rs-krks-scan0-split-f";
    let (x, g) = force_anchor_cell(
        Input {
            tag,
            sys: H2_SP,
            kind: "rhf",
            functional: "SCAN0",
            task: "optimize",
            kmesh: "[1, 1, 2]",
            steps: 0,
            cell_extra: RSGDF_SPLIT_KEYS,
        },
        lib_krks_force_rsgdf_split,
    );
    // The split moves the result by the fit truncation only (5.6e-14 here): the
    // unsplit sibling must differ in the bits, the dense-AFT one by far more.
    let (_, unsplit) = lib_krks_force_rsgdf(&H2_SP, "SCAN0", &x);
    assert_ne!(
        bits(&g),
        bits(&unsplit),
        "{tag}: the unsplit force is the split one"
    );
    let (_, dense) = lib_krks_force(&H2_SP, "SCAN0", &x);
    assert_sibling_differs(tag, "dense-AFT J/K", &g, &dense, SIB_FORCE);
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan0_split_stress_p_shell_equals_the_library_bit_for_bit() {
    let tag = "rs-krks-scan0-split-s";
    let s = stress_anchor_cell(
        tag,
        H2_SP,
        "rhf",
        "SCAN0",
        lib_krks_stress_rsgdf_split,
        RSGDF_SPLIT_KEYS,
    );
    let (_, unsplit) = lib_krks_stress_rsgdf(&H2_SP, "SCAN0");
    assert_ne!(
        bits(&s),
        bits(&unsplit),
        "{tag}: the unsplit stress is the split one"
    );
    let (_, dense) = lib_krks_stress(&H2_SP, "SCAN0");
    assert_sibling_differs(tag, "dense-AFT J/K", &s, &dense, SIB_STRESS);
}
