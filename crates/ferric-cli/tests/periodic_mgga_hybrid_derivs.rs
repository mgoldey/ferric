//! Issue #492: the closed-shell SCAN0 / TPSSh hybrid meta-GGA force and stress
//! through the CLI, on the p-shell H2 cell of `periodic_heavy_anchors.rs`
//! (STO-3G H plus one p shell, cubic a = 4 Bohr, dense-AFT J/K, exxdiv ewald,
//! XC grid 20x50, 1x1x2 mesh or the Gamma point, `max_steps = 0`).
//!
//! The library gates (`check_deriv_functional`, `check_gamma_rks_request`)
//! were the only refusal, and both bindings call them, so lifting them there
//! flips the CLI; each anchor is CLI = library BIT FOR BIT (energy, force or
//! stress) with the pure parent as the sibling that must differ (a route that
//! silently ran the parent, or dropped the exact exchange, would match it).
//! The physics anchors (central FD of ferric's own energy, k-point and Gamma)
//! are `ferric-pbc/tests/pbc_kxcgrad_mgga_hybrid.rs` and
//! `pbc_gamma_mgga_hybrid_derivs.rs`; the open-shell hybrid derivatives stay
//! refused (`periodic_mgga_hybrid_open_energy.rs`).

#![allow(clippy::duplicate_mod)]

mod heavy_anchors_cli;

use heavy_anchors_cli::*;

const SIB_FORCE: f64 = 1e-5;
const SIB_STRESS: f64 = 1e-6;

fn kpoint_force(tag: &str, f: &str, parent: &str) {
    let (x, g) = force_anchor_steps(tag, H2_SP, "rhf", f, "[1, 1, 2]", lib_krks_force, 0);
    let (_, p) = lib_krks_force(&H2_SP, parent, &x);
    assert_sibling_differs(tag, parent, &g, &p, SIB_FORCE);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan0_force_p_shell_equals_the_library_bit_for_bit() {
    kpoint_force("krks-scan0-p", "SCAN0", "SCAN");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_tpssh_force_p_shell_equals_the_library_bit_for_bit() {
    kpoint_force("krks-tpssh-p", "TPSSh", "TPSS");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan0_stress_p_shell_equals_the_library_bit_for_bit() {
    let tag = "krks-scan0-p-stress";
    let s = stress_anchor(tag, H2_SP, "rhf", "SCAN0", lib_krks_stress);
    let (_, p) = lib_krks_stress(&H2_SP, "SCAN");
    assert_sibling_differs(tag, "SCAN", &s, &p, SIB_STRESS);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_scan0_force_p_shell_equals_the_library_bit_for_bit() {
    let tag = "grks-scan0-p";
    let (x, g) = force_anchor_steps(tag, H2_SP, "rhf", "SCAN0", "", lib_gamma_rks_mgga_force, 0);
    let (_, p) = lib_gamma_rks_mgga_force(&H2_SP, "SCAN", &x);
    assert_sibling_differs(tag, "SCAN", &g, &p, SIB_FORCE);
}
