//! Issue #731: the closed-shell range-separated meta-GGA `HYB_MGGA_XC_LC_TMLYP`
//! force and stress through the CLI (`task = "optimize"` with `max_steps = 0`,
//! the force at the input geometry, and `[cell] stress = true`), at a k-mesh
//! on the dense-AFT and RS-GDF J/K and at the Gamma point.
//!
//! The library gates (`check_deriv_functional`, `check_gamma_rks_request`) were
//! the only refusal, and both bindings call them, so lifting them there flips
//! the CLI. Each anchor is CLI = library BIT FOR BIT (energy and force or
//! stress; the library restated in `rsh_open_mgga_cli` / `heavy_anchors_cli`)
//! with the GGA hybrid CAM-B3LYP (another range-separated functional) as the
//! sibling that must differ, and, on RS-GDF, the dense-AFT LC-TMLYP force too
//! (a CLI that ignored `jk = "rsgdf"` would match it). The physics anchors
//! (central FD of ferric's own energy, force and strain, k-point and Gamma;
//! the range-separation and tau mutants) are
//! `ferric-pbc/tests/pbc_krsh_mgga_derivs.rs` and
//! `pbc_gamma_rsh_mgga_derivs.rs`; the open-shell derivatives stay refused.

#![allow(clippy::duplicate_mod)]

mod heavy_anchors_cli;
mod open_rsh_cli;
mod rsh_open_mgga_cli;

use heavy_anchors_cli as heavy;
use open_rsh_cli as gr;
use rsh_open_mgga_cli as sto;

const LC: &str = "HYB_MGGA_XC_LC_TMLYP";

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_lc_tmlyp_force_equals_the_library_bit_for_bit() {
    let tag = "krks-lctm-f0";
    let cli = sto::optimize_steps(tag, "rhf", LC, "[1, 1, 2]", "", 0);
    sto::force_anchor(tag, cli, sto::lib_krks_force, LC, sto::CAM);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_lc_tmlyp_rsgdf_force_equals_the_library_bit_for_bit() {
    let tag = "krks-lctm-gdf-f0";
    let cli = sto::optimize_steps(tag, "rhf", LC, "[1, 1, 2]", sto::RSGDF, 0);
    let (_, x, g) = sto::force_bits_anchor(tag, cli, &sto::lib_krks_force_rsgdf, LC);
    let (_, cam) = sto::lib_krks_force_rsgdf(sto::CAM, &x);
    let (_, dense) = sto::lib_krks_force(LC, &x);
    for (what, sib) in [("CAM-B3LYP", cam), ("dense-AFT J/K", dense)] {
        let d = g
            .iter()
            .zip(&sib)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("{tag}: {what} force differs by {d:.2e}");
        assert!(d > 1e-6, "{tag}: sibling {what} too close: {d:e}");
    }
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_lc_tmlyp_force_equals_the_library_bit_for_bit() {
    let tag = "grks-lctm-f0";
    let cli = sto::optimize_steps(tag, "rhf", LC, "", "", 0);
    sto::force_anchor(tag, cli, sto::lib_gamma_rks_rsh_force, LC, sto::CAM);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_lc_tmlyp_stress_p_shell_equals_the_library_bit_for_bit() {
    let tag = "krks-lctm-s";
    let s = heavy::stress_anchor(tag, heavy::H2_SP, "rhf", LC, heavy::lib_krks_stress);
    let (_, cam) = heavy::lib_krks_stress(&heavy::H2_SP, heavy::CAM);
    heavy::assert_sibling_differs(tag, "CAM-B3LYP", &s, &cam, 1e-6);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_lc_tmlyp_rsgdf_stress_p_shell_equals_the_library_bit_for_bit() {
    let tag = "krks-lctm-gdf-s";
    let s = heavy::stress_anchor_cell(
        tag,
        heavy::H2_SP,
        "rhf",
        LC,
        heavy::lib_krks_stress_rsgdf,
        heavy::RSGDF_KEYS,
    );
    let (_, dense) = heavy::lib_krks_stress(&heavy::H2_SP, LC);
    heavy::assert_sibling_differs(tag, "dense-AFT J/K", &s, &dense, 1e-7);
    let (_, cam) = heavy::lib_krks_stress_rsgdf(&heavy::H2_SP, heavy::CAM);
    heavy::assert_sibling_differs(tag, "CAM-B3LYP", &s, &cam, 1e-6);
}

/// Gamma RKS LC-TMLYP on the RS-GDF exchange (the `k = 0` attenuated fit,
/// `gamma_rks_rsh_{gradient,stress}`), p-shell H2: CLI = library bit for bit;
/// the sibling is the same run on the dense-AFT exchange.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_lc_tmlyp_rsgdf_force_p_shell_equals_the_library_bit_for_bit() {
    let r = gr::Run {
        sp: true,
        rsgdf: true,
        kpoints: false,
        ..gr::Run::new("rs-grks-lctm-f", gr::Spin::Rks, LC, "optimize")
    };
    let c = gr::force_anchor(&r);
    let (_, dense) = gr::lib_force(&r.with(LC, false), Some(&c.1));
    assert_ne!(
        gr::bits(&c.2),
        gr::bits(&dense),
        "the dense-AFT exchange must differ"
    );
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_lc_tmlyp_rsgdf_stress_p_shell_equals_the_library_bit_for_bit() {
    let r = gr::Run {
        sp: true,
        rsgdf: true,
        kpoints: false,
        ..gr::Run::new("rs-grks-lctm-s", gr::Spin::Rks, LC, "stress")
    };
    let c = gr::stress_anchor(&r);
    let (_, dense) = gr::lib_stress(&r.with(LC, false));
    assert_ne!(
        gr::bits(&c.1),
        gr::bits(&dense),
        "the dense-AFT exchange must differ"
    );
}
