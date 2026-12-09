//! Issue #498: the library routes wired to the CLI by it.
//!
//! * ROKS with range-separated hybrids (energy; library `solve_kroks`,
//!   `gamma_rsh::gamma_roks_any`) at a k-mesh and at the Gamma point.
//! * Closed-shell range-separated hybrid FORCES on the dense-AFT J/K
//!   (`task = "optimize"`; library `kpoint_rks_gradient`,
//!   `gamma_rsh::gamma_rks_rsh_gradient`) at a k-mesh and at the Gamma point.
//! * Open-shell UKS SCAN / r2SCAN forces on the dense-AFT J/K and (SCAN, RS-GDF)
//!   (`kpoint_uks_gradient`). The matching STRESS anchors (closed-shell
//!   HSE06, UKS SCAN, closed-shell CAM-B3LYP on RS-GDF) are cases of
//!   `periodic_kpoint_stress.rs`.
//! * Open-shell UKS range-separated hybrid FORCES on the dense-AFT J/K
//!   (`kpoint_uks_gradient` at a k-mesh, `gamma_rsh::gamma_uks_rsh_gradient`
//!   through `gamma_uks_any_keep` at the Gamma point).
//! * Closed-shell range-separated hybrid FORCES on the k-point RS-GDF J/K
//!   (`kpoint_rks_gradient` on the `KRsGdf::build_rsh` source the SCF kept).
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT): the CLI energy, and for an
//! optimize run the returned geometry and the gradient evaluated there, are
//! read at full precision from the run log's `run_end` record (serde_json
//! parses floats correctly rounded since #489). The library is then called
//! on the SAME cell (the logged Bohr positions written into the parsed
//! molecule), mesh, grid and configs (the CLI's own config builders restated
//! field by field), and every number must be identical to the last bit.
//! Fixtures: H2 (closed shell) and an H3 doublet in a 4 Bohr cubic cell,
//! STO-3G, dense AFT, exxdiv ewald, XC grid 20x50 with a 14 Bohr cutoff.
//!
//! Each anchor also checks its library value against a sibling that a
//! mis-routed CLI would have produced (the global hybrid PBE0 for HSE06, PBE
//! for SCAN): those differ by far more than one ulp, so a bit-equal pass
//! cannot come from the wrong route.
//!
//! Measured (2026-10-20, the UKS RSH and RS-GDF rows 2026-10-23): every
//! anchor bit-equal. Siblings at the same geometry: k ROKS HSE06 vs PBE0
//! 2.5e-4 Ha, Gamma ROKS CAM-B3LYP vs B3LYP 2.5e-2 Ha; force k HSE06 vs PBE0
//! 5.1e-4, Gamma CAM-B3LYP vs HSE06 2.0e-3, UKS SCAN vs PBE 4.9e-3, r2SCAN vs
//! SCAN 1.4e-3, k UKS HSE06 vs PBE0 4.2e-4, Gamma UKS CAM-B3LYP vs HSE06
//! 3.6e-3, k RKS CAM-B3LYP vs B3LYP on RS-GDF 5.7e-4 Ha/Bohr.
//!
//! Mutation ledger (applied to the CLI source, rebuilt, this file run, then
//! reverted), all KILLED:
//! * Gamma ROKS with `exxdiv = none` forced: CLI -1.11639 vs library -1.57434.
//! * k-point ROKS HSE06 grid `n_radial + 1`: CLI -1.62024 vs -1.62172.
//! * k-point force XC config with `exxdiv = none`; the Gamma RSH force given a
//!   config with `n_radial + 1`; the UKS force on a 110-point angular grid:
//!   each makes the CLI run fail (the library's exxdiv / Fock guards refuse
//!   the mismatched derivative), so the anchor test fails.
//! * The run log reporting the FIRST evaluated gradient instead of the one at
//!   the returned geometry: all four force anchors fail on the bits (e.g. k
//!   HSE06 z-force -1.74e-2 vs +5.2e-3).
//! * (2026-10-23) the Gamma UKS range-separated force given a config with
//!   `n_radial + 1`: the CLI run fails (the routed k-point Fock guard refuses
//!   it, fock_alpha off by 1.17e-3); the k-point UKS force run with the
//!   K-swap spin defect (`KUSpinMutation::PulayKSwap`): the HSE06 anchor fails
//!   on the bits (z-force of atom 0 0.142 vs 0.107).
//! * (periodic_kpoint_stress.rs) the k-point stress XC config with `exxdiv =
//!   none`: the HSE06 stress anchors fail (the CLI run errors); the SCAN /
//!   r2SCAN ones pass (no exact exchange: an equivalent mutant there).
//!
//! Refusals with exact wording: derivatives of an unvalidated
//! range-separated hybrid (wB97X; RKS and UKS, k and Gamma), UKS meta-GGA
//! derivatives on RS-GDF. The k-point ROKS SCAN / r2SCAN derivatives,
//! refused here before, are wired (#498, `periodic_kroks_mgga_derivs.rs`). The open-shell range-separated
//! derivatives and the Gamma ones on RS-GDF, refused here before, are wired
//! (#498) and anchored in `periodic_open_rsh_derivs.rs` and its validation
//! twin.
//!
//! TIERS. The four open-shell UKS force anchors with two optimizer steps and
//! a sibling check (k-point UKS HSE06 / SCAN / r2SCAN, Gamma UKS CAM-B3LYP;
//! 190-245 s each on CI) run weekly in
//! `validation_periodic_rsh_open_mgga_derivs.rs`. Per commit, each of those
//! routes keeps a CANARY here: the same CLI == library bit-for-bit force at
//! the INPUT geometry (`max_steps = 0`, one CLI SCF + gradient). The r2SCAN
//! canary also keeps its sibling check (the library SCAN force at the same
//! geometry must differ), so an r2SCAN -> SCAN mis-route stays visible per
//! commit; the HSE06 / SCAN / CAM-B3LYP canaries have no sibling.
//! The canaries still kill the K-swap spin defect and every config mismatch
//! of the ledger above; the "first gradient instead of the returned one"
//! mutant is killed per commit by the closed-shell two-step anchors below.
//! Shared harness: `rsh_open_mgga_cli/mod.rs`.

mod rsh_open_mgga_cli;
use rsh_open_mgga_cli::*;

// ───────────────────────────────────────────────────────── ROKS energies ──

#[test]
fn kpoint_roks_hse06_energy_equals_the_library_bit_for_bit() {
    let lib = lib_kroks_energy("HSE06");
    roks_energy_anchor(
        "kroks-hse",
        "HSE06",
        "[1, 1, 2]",
        lib,
        lib_kroks_energy("PBE0"),
    );
}

#[test]
fn gamma_roks_cam_b3lyp_energy_equals_the_library_bit_for_bit() {
    let lib = lib_gamma_roks_energy(CAM);
    roks_energy_anchor("groks-cam", CAM, "", lib, lib_gamma_roks_energy("B3LYP"));
}

// ──────────────────────────────────────────────────────────────── forces ──

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_hse06_force_equals_the_library_bit_for_bit() {
    let cli = optimize("krks-hse-opt", "rhf", "HSE06", "[1, 1, 2]");
    force_anchor("krks-hse-opt", cli, lib_krks_force, "HSE06", "PBE0");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_cam_b3lyp_force_equals_the_library_bit_for_bit() {
    let cli = optimize("grks-cam-opt", "rhf", CAM, "");
    force_anchor("grks-cam-opt", cli, lib_gamma_rks_rsh_force, CAM, "HSE06");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_cam_b3lyp_rsgdf_force_equals_the_library_bit_for_bit() {
    let cli = optimize_on("krks-cam-gdf-opt", "rhf", CAM, "[1, 1, 2]", RSGDF);
    force_anchor("krks-cam-gdf-opt", cli, lib_krks_force_rsgdf, CAM, "B3LYP");
}

/// Issue #492: the closed-shell k-point wB97X force (any libxc range-separated
/// GGA hybrid since the k-point allowlist widened), CLI == library bit for bit
/// after two optimizer steps, and not the HSE06 force at the same geometry.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_wb97x_force_equals_the_library_bit_for_bit() {
    let wb = "HYB_GGA_XC_WB97X";
    let cli = optimize("krks-wb97x-opt", "rhf", wb, "[1, 1, 2]");
    force_anchor("krks-wb97x-opt", cli, lib_krks_force, wb, "HSE06");
}

/// The same on the RS-GDF J/K (the attenuated fit of `KRsGdf::build_rsh` with
/// wB97X's `c_lr = 1`).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_wb97x_rsgdf_force_equals_the_library_bit_for_bit() {
    let wb = "HYB_GGA_XC_WB97X";
    let cli = optimize_on("krks-wb97x-gdf-opt", "rhf", wb, "[1, 1, 2]", RSGDF);
    force_anchor("krks-wb97x-gdf-opt", cli, lib_krks_force_rsgdf, wb, "HSE06");
}

/// CANARY of the weekly k-point UKS HSE06 force anchor: CLI == library bit
/// for bit at the input geometry (no optimizer step, no sibling). The
/// K-swap spin defect (`KUSpinMutation::PulayKSwap`) fails it on the bits.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_hse06_force_at_the_input_geometry_equals_the_library() {
    let tag = "kuks-hse-f0";
    let cli = optimize_steps(tag, "uhf", "HSE06", "[1, 1, 2]", "", 0);
    force_bits_anchor(tag, cli, &lib_kuks_force, "HSE06");
}

/// CANARY of the weekly k-point UKS SCAN / r2SCAN force anchors (the
/// open-shell meta-GGA tau terms): CLI == library bit for bit at the input
/// geometry.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_scan_force_at_the_input_geometry_equals_the_library() {
    let tag = "kuks-scan-f0";
    let cli = optimize_steps(tag, "uhf", "SCAN", "[1, 1, 2]", "", 0);
    force_bits_anchor(tag, cli, &lib_kuks_force, "SCAN");
}

/// CANARY of the weekly k-point UKS r2SCAN force anchor, WITH its sibling:
/// CLI == library bit for bit at the input geometry, and the library SCAN
/// force at that geometry must differ (measured 1.69e-3 Ha/Bohr here,
/// 2026-10-30; 1.4e-3 at the weekly test's two-step geometry). A CLI that routed "r2SCAN" to SCAN (the #355 swap
/// class) would match `lib("SCAN")` and fail the sibling check, which the
/// bit-equality alone cannot see when the library resolves the same name.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_r2scan_force_at_the_input_geometry_differs_from_scan() {
    let tag = "kuks-r2scan-f0";
    let cli = optimize_steps(tag, "uhf", "r2SCAN", "[1, 1, 2]", "", 0);
    force_anchor(tag, cli, lib_kuks_force, "r2SCAN", "SCAN");
}

/// Issue #498: the k-point UKS SCAN force on the RS-GDF J/K (library
/// `kpoint_uks_gradient` on the `KRsGdf` J/K the SCF kept; validated against
/// FD in `validation_pbc_kuks_mgga_rsgdf.rs`): CLI == library bit for bit at
/// the input geometry, and the dense-AFT library force there must differ (a
/// CLI that ignored `jk = "rsgdf"` would match it).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_scan_rsgdf_force_at_the_input_geometry_equals_the_library() {
    let tag = "kuks-scan-gdf-f0";
    let cli = optimize_steps(tag, "uhf", "SCAN", "[1, 1, 2]", RSGDF, 0);
    let (_, x, g) = &cli;
    let (_, gl) = lib_kuks_force_rsgdf("SCAN", x);
    assert_eq!(bits(g), bits(&gl), "CLI {g:?} != library {gl:?}");
    let (_, gd) = lib_kuks_force("SCAN", x);
    let d = g
        .iter()
        .zip(&gd)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("UKS SCAN force RS-GDF vs dense: max {d:.2e} Ha/Bohr");
    assert!(d > 1e-7, "RS-GDF force == dense force: {d:e}");
}

/// CANARY of the weekly Gamma UKS CAM-B3LYP force anchor (the Gamma UKS
/// range-separated route, `gamma_uks_any_keep` + `gamma_uks_rsh_gradient`):
/// CLI == library bit for bit at the input geometry.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_uks_cam_b3lyp_force_at_the_input_geometry_equals_the_library() {
    let tag = "guks-cam-f0";
    let cli = optimize_steps(tag, "uhf", CAM, "", "", 0);
    force_bits_anchor(tag, cli, &lib_gamma_uks_rsh_force, CAM);
}

// ────────────────────────────────────────────────────────────── refusals ──

#[test]
fn refusals_have_exact_wording() {
    // The closed- and open-shell RSH derivatives of HSE06 / CAM-B3LYP run on
    // either J/K at a k-mesh and at Gamma (anchored above, in
    // periodic_kpoint_stress.rs and in periodic_open_rsh_derivs.rs, #498); at a
    // k-mesh every libxc range-separated GGA hybrid does (wB97X, #492:
    // periodic_kopen_functionals.rs). Range-separated hybrids outside the
    // Gamma-point validation (wB97X) are refused by name for Gamma derivatives
    // (dense).
    let base = Input {
        tag: "",
        kind: "rhf",
        functional: "HYB_GGA_XC_WB97X",
        task: "optimize",
        kmesh: "",
        cell_extra: "",
        steps: 0,
    };
    let wb = "HYB_GGA_XC_WB97X: the range-separated hybrid force and stress are validated \
              for HSE06 / CAM-B3LYP (HYB_GGA_XC_CAM_B3LYP) only";
    let e = refused(&Input {
        tag: "wb-g-opt",
        kmesh: "",
        ..base
    });
    assert!(
        e.contains("method.task = \"optimize\" with [cell]: ") && e.contains(wb),
        "{e}"
    );
    // ... and for the open-shell UKS force at Gamma.
    let e = refused(&Input {
        tag: "wb-uks-g-opt",
        kind: "uhf",
        kmesh: "",
        ..base
    });
    assert!(e.contains("optimize") && e.contains(wb), "{e}");
}
