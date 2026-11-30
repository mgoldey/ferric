//! Issue #492: the k-point functional-coverage lifts wired to the CLI.
//!
//! * Open-shell TPSS (UKS and ROKS, dense-AFT and RS-GDF J/K): energy, force
//!   (`task = "optimize"`, zero steps) and stress (`[cell] stress = true`).
//! * ROKS SCAN / r2SCAN on the RS-GDF J/K: energy, force and stress.
//! * wB97X (`HYB_GGA_XC_WB97X`, and with it every libxc range-separated GGA
//!   hybrid) force and stress on UKS and ROKS, dense-AFT and RS-GDF J/K (the
//!   RKS rows are in `periodic_rsh_open_mgga_derivs.rs` and
//!   `periodic_kpoint_stress.rs`, whose harnesses carry the closed shell).
//!
//! The library gates are `ferric_pbc::kxcgrad::check_deriv_functional` and
//! `check_validated_rsh_deriv` (Gamma); this file checks that the CLI routes
//! reach them and the library entries unchanged.
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT): the CLI energy, gradient
//! and stress tensor are read from the run log's `run_end` record; the
//! library is called on the SAME cell with the CLI's configs restated
//! (`open_rsh_cli/mod.rs`, shared with `periodic_kroks_mgga_derivs.rs`).
//! SIBLING (the mis-route a bit-equal pass could hide): the same quantity of
//! a different functional or J/K, which must differ by far more than one
//! ulp. INDEPENDENT CONSTRUCTION: the CLI force (atom 1 z) and `sigma_zz`
//! against a central FD of the CLI's OWN energies.
//!
//! Fixture: the H3 doublet (H2 singlet for RKS) in a 4 Bohr cubic cell,
//! STO-3G, 1x1x2 mesh, exxdiv ewald, XC grid 20x50, cutoff 14 Bohr; RS-GDF is
//! cc-pVDZ-RI. MEASURED: the eprintln rows of each test (see the PR body).

mod open_rsh_cli;
use open_rsh_cli::*;

const H: f64 = 1e-4;
const FORCE_FD_BAR: f64 = 1e-7;
const STRESS_FD_BAR: f64 = 1e-8;
const SIBLING_BAR: f64 = 1e-5;
const JK_SIBLING_BAR: f64 = 1e-7;

fn label(spin: Spin) -> &'static str {
    match spin {
        Spin::Rks => "k RKS",
        Spin::Uks => "k UKS",
        Spin::Roks => "k ROKS",
    }
}

/// Force: CLI == library bit for bit, differs from `sibling`'s library force at
/// the same geometry, and matches a central FD of the CLI's own energy along
/// atom 1 z (RKS uses the H2 fixture: atom 1 z is its bond component).
fn force_case(r: Run, sibling: Run) {
    let (e, x, g) = force_anchor(&r);
    eprintln!(
        "{} {} run_end: E {e:?} g {g:?}",
        label(r.spin),
        r.functional
    );
    let sib = lib_force(&sibling, Some(&x));
    let d = max_diff(&g, &sib.1);
    eprintln!(
        "{} {}: force vs sibling ({} rsgdf {}) {d:.2e}",
        label(r.spin),
        r.functional,
        sibling.functional,
        sibling.rsgdf
    );
    // A J/K sibling differs by the RS-GDF fit error only (1e-7 .. 1e-5).
    let bar = if sibling.rsgdf != r.rsgdf {
        JK_SIBLING_BAR
    } else {
        SIBLING_BAR
    };
    assert!(d > bar, "indistinguishable from the sibling: {d:e}");
    let base = r.spin.atoms();
    let e_at = |dz: f64, tag: &str| {
        let mut at = base.to_vec();
        at[1][2] += dz;
        cli_energy(&Run {
            atoms: Some(&at),
            rsgdf: r.rsgdf,
            ..Run::new(tag, r.spin, r.functional, "energy")
        })
    };
    let (tp, tm) = (format!("{}-fd-p", r.tag), format!("{}-fd-m", r.tag));
    let fd = (e_at(H, &tp) - e_at(-H, &tm)) / (2.0 * H);
    let comp = 3 + 2;
    let miss = (fd - g[comp]).abs();
    eprintln!(
        "{} {} dE/dz(atom 1): CLI {:.12e} FD {fd:.12e} miss {miss:.2e}",
        label(r.spin),
        r.functional,
        g[comp]
    );
    assert!(g[comp].abs() > 1e-3, "trivial component");
    assert!(miss < FORCE_FD_BAR, "FD miss {miss:e}");
}

/// Stress: CLI == library bit for bit, differs from the sibling, and
/// `sigma_zz` matches a central FD of the CLI's own energy under a uniaxial
/// strain.
fn stress_case(r: Run, sibling: Run) {
    let (e, s) = stress_anchor(&r);
    eprintln!(
        "{} {} run_end: E {e:?} sigma {s:?}",
        label(r.spin),
        r.functional
    );
    let sib = lib_stress(&sibling);
    let d = max_diff(&s, &sib.1);
    eprintln!(
        "{} {}: stress vs sibling ({} rsgdf {}) {d:.2e}",
        label(r.spin),
        r.functional,
        sibling.functional,
        sibling.rsgdf
    );
    let bar = if sibling.rsgdf != r.rsgdf { 1e-9 } else { 1e-7 };
    assert!(d > bar, "indistinguishable from the sibling: {d:e}");
    let e_at = |eps: f64, tag: &str| {
        cli_energy(&Run {
            strain_zz: eps,
            rsgdf: r.rsgdf,
            ..Run::new(tag, r.spin, r.functional, "energy")
        })
    };
    let (tp, tm) = (format!("{}-sfd-p", r.tag), format!("{}-sfd-m", r.tag));
    let omega = A_BOHR.powi(3);
    let fd = (e_at(H, &tp) - e_at(-H, &tm)) / (2.0 * H) / omega;
    let miss = (fd - s[8]).abs();
    eprintln!(
        "{} {} sigma_zz: CLI {:.12e} FD {fd:.12e} miss {miss:.2e}",
        label(r.spin),
        r.functional,
        s[8]
    );
    assert!(s[8].abs() > 1e-5, "trivial component");
    assert!(miss < STRESS_FD_BAR, "FD miss {miss:e}");
}

fn run<'a>(tag: &'a str, spin: Spin, f: &'a str, task: &'a str, rsgdf: bool) -> Run<'a> {
    Run {
        rsgdf,
        ..Run::new(tag, spin, f, task)
    }
}

const WB: &str = "HYB_GGA_XC_WB97X";

// ------------------------------------------------------- open-shell TPSS

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_tpss_force_equals_the_library_and_matches_fd() {
    force_case(
        run("kuks-tpss-f", Spin::Uks, "TPSS", "optimize", false),
        run("kuks-tpss-f-sib", Spin::Uks, "SCAN", "optimize", false),
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_tpss_rsgdf_stress_equals_the_library_and_matches_fd() {
    stress_case(
        run("kuks-tpss-gdf-s", Spin::Uks, "TPSS", "stress", true),
        run("kuks-tpss-s-sib", Spin::Uks, "TPSS", "stress", false),
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_roks_tpss_stress_equals_the_library_and_matches_fd() {
    stress_case(
        run("kroks-tpss-s", Spin::Roks, "TPSS", "stress", false),
        run("kroks-tpss-s-sib", Spin::Uks, "TPSS", "stress", false),
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_roks_tpss_rsgdf_force_equals_the_library_and_matches_fd() {
    force_case(
        run("kroks-tpss-gdf-f", Spin::Roks, "TPSS", "optimize", true),
        run(
            "kroks-tpss-gdf-f-sib",
            Spin::Roks,
            "TPSS",
            "optimize",
            false,
        ),
    );
}

// ------------------------------------------------- ROKS SCAN on RS-GDF

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_roks_scan_rsgdf_force_equals_the_library_and_matches_fd() {
    force_case(
        run("kroks-scan-gdf-f", Spin::Roks, "SCAN", "optimize", true),
        run(
            "kroks-scan-gdf-f-sib",
            Spin::Roks,
            "SCAN",
            "optimize",
            false,
        ),
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_roks_r2scan_rsgdf_stress_equals_the_library_and_matches_fd() {
    stress_case(
        run("kroks-r2scan-gdf-s", Spin::Roks, "r2SCAN", "stress", true),
        run(
            "kroks-r2scan-gdf-s-sib",
            Spin::Roks,
            "r2SCAN",
            "stress",
            false,
        ),
    );
}

// ------------------------------------------------------------------ wB97X

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_wb97x_rsgdf_force_equals_the_library_and_matches_fd() {
    force_case(
        run("kuks-wb-gdf-f", Spin::Uks, WB, "optimize", true),
        run("kuks-wb-gdf-f-sib", Spin::Uks, WB, "optimize", false),
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_roks_wb97x_force_equals_the_library_and_matches_fd() {
    force_case(
        run("kroks-wb-f", Spin::Roks, WB, "optimize", false),
        run("kroks-wb-f-sib", Spin::Roks, "HSE06", "optimize", false),
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_wb97x_stress_equals_the_library_and_matches_fd() {
    stress_case(
        run("kuks-wb-s", Spin::Uks, WB, "stress", false),
        run("kuks-wb-s-sib", Spin::Uks, "HSE06", "stress", false),
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_roks_wb97x_rsgdf_stress_equals_the_library_and_matches_fd() {
    stress_case(
        run("kroks-wb-gdf-s", Spin::Roks, WB, "stress", true),
        run("kroks-wb-gdf-s-sib", Spin::Roks, WB, "stress", false),
    );
}

// ---------------------------------------------------------------- refusals

/// What stays refused, by name, before any integral: VV10 range-separated
/// hybrids, the Gamma-point wB97X derivatives (only HSE06 / CAM-B3LYP are
/// validated there) and a raw meta-GGA component at the Gamma-point open shell
/// (the pure SCAN / r2SCAN / TPSS have a Gamma force and stress since #492).
#[test]
fn what_stays_refused_is_refused_by_name() {
    let e = refused(&Run::new("wbv-opt", Spin::Rks, "wB97X-V", "optimize"));
    assert!(
        e.contains("[cell] kmesh with functional \"wB97X-V\"") && e.contains("VV10"),
        "{e}"
    );
    let e = refused(&Run {
        kpoints: false,
        ..Run::new("wb-gamma-opt", Spin::Rks, WB, "optimize")
    });
    assert!(
        e.contains("validated for HSE06 / CAM-B3LYP")
            && e.contains("runs as an energy at the Gamma point"),
        "{e}"
    );
    let e = refused(&Run {
        kpoints: false,
        ..Run::new(
            "rawtpss-gamma-uks-opt",
            Spin::Uks,
            "MGGA_X_TPSS",
            "optimize",
        )
    });
    assert!(
        e.contains("MGGA_X_TPSS: unsupported at the Gamma-point UKS"),
        "{e}"
    );
}
