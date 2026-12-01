//! Issue #492: the periodic global hybrid meta-GGA ENERGIES (SCAN0, TPSSh;
//! closed shell) through the CLI.
//!
//! The library gate (`resolve_periodic_functional_mgga`) is the only place the
//! hybrid meta-GGA refusal lived, so lifting it there flips the CLI with no
//! CLI change; this file anchors that it did, and that nothing else moved.
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT): the CLI energy is read at
//! full precision from the run log's `run_end` record; the library is called
//! on the same cell, mesh, grid and configs (the CLI's config builders
//! restated in `rsh_open_mgga_cli`) and the two must be identical to the last
//! bit. Each anchor also checks the library value against the sibling a
//! mis-routed CLI would produce (the pure parent meta-GGA: SCAN for SCAN0,
//! TPSS for TPSSh), which differs by far more than one ulp. Fixture: the H2
//! cube of `rsh_open_mgga_cli`, STO-3G, dense AFT, exxdiv ewald, XC grid
//! 20x50, k-mesh 1x1x2.
//!
//! The hybrids force and stress are anchored in `periodic_mgga_hybrid_derivs.rs`;
//! the other hybrid meta-GGAs stay refused (`other_hybrid_mgga_stay_refused`).

mod rsh_open_mgga_cli;

use ferric_pbc::gamma_rsh::gamma_rks_any_keep;
use ferric_pbc::{
    solve_krks_keep, ExxDiv, GammaRksConfig, GammaUhfIntegrals, KPointMesh, KRksConfig,
    MeshCentring,
};
use ferric_scf::rhf::RhfConfig;
use rsh_open_mgga_cli::*;

fn cli_energy(tag: &str, f: &str, kmesh: &str) -> f64 {
    let i = Input {
        tag,
        kind: "rhf",
        functional: f,
        task: "energy",
        kmesh,
        cell_extra: "",
        steps: 0,
    };
    ok(&write(&i), tag)["energy"].as_f64().expect("energy")
}

/// Library k-point RKS energy (`crate::periodic::krks_config`, dense J/K).
fn lib_krks_energy(f: &str) -> f64 {
    let (cell, prep) = cell_at(&H2, 1, None);
    let mesh = KPointMesh::new(&cell, [1, 1, 2], MeshCentring::Gamma).unwrap();
    let mut c = KRksConfig::new(&cell, ExxDiv::Ewald, f);
    (c.krhf.scf, c.krhf.hcore, c.krhf.dense, c.grid) = (kscf(), hcore_cfg(), kdense(), grid());
    let (r, _) = solve_krks_keep(&cell, &prep, None, &mesh, &c).expect("scf");
    r.scf.energy
}

/// Library Gamma RKS energy (`crate::periodic::rks_config`, `gamma_system`,
/// `gamma_rks_any_keep`).
fn lib_gamma_rks_energy(f: &str) -> f64 {
    let (cell, prep) = cell_at(&H2, 1, None);
    let (hc, eri) = gamma_ints(&cell, &prep);
    let mut c = GammaRksConfig::new(f);
    (c.grid, c.exxdiv) = (grid(), ExxDiv::Ewald);
    c.scf = RhfConfig::default()
        .with_guess(ferric_scf::options::Guess::Core)
        .with_density_conv(1e-10)
        .with_max_iter(200);
    let (r, _) = gamma_rks_any_keep(
        &cell,
        &prep,
        &hc,
        GammaUhfIntegrals::DenseAft(&eri),
        None,
        sizing(),
        &c,
    )
    .expect("scf");
    r.scf.energy
}

fn anchor(tag: &str, f: &str, parent: &str, kmesh: &str, lib: fn(&str) -> f64) {
    let cli = cli_energy(tag, f, kmesh);
    let el = lib(f);
    let sib = lib(parent);
    eprintln!("{tag}: CLI {cli:?} library {el:?} sibling {parent} {sib:?}");
    assert_eq!(cli.to_bits(), el.to_bits(), "{tag}: {cli} vs {el}");
    assert!((el - sib).abs() > 1e-5, "{tag}: {parent} sibling too close");
}

#[test]
fn kpoint_scan0_energy_equals_the_library_bit_for_bit() {
    anchor("krks-scan0", "SCAN0", "SCAN", "[1, 1, 2]", lib_krks_energy);
}

#[test]
fn kpoint_tpssh_energy_equals_the_library_bit_for_bit() {
    anchor("krks-tpssh", "TPSSh", "TPSS", "[1, 1, 2]", lib_krks_energy);
}

#[test]
fn gamma_scan0_energy_equals_the_library_bit_for_bit() {
    anchor("grks-scan0", "SCAN0", "SCAN", "", lib_gamma_rks_energy);
}

#[test]
fn gamma_tpssh_energy_equals_the_library_bit_for_bit() {
    anchor("grks-tpssh", "TPSSh", "TPSS", "", lib_gamma_rks_energy);
}

/// The range-separated meta-GGA `HYB_MGGA_XC_LC_TMLYP` (energy only): the
/// library gate `resolve_periodic_functional_rsh` is the only refusal it
/// lifted, so the CLI k-point and Gamma runs equal the library bit for bit;
/// the sibling a mis-route would produce is another range-separated functional
/// (CAM-B3LYP). Its closed-shell force and stress are anchored in
/// `periodic_rsh_mgga_derivs.rs` (#731).
#[test]
fn rsh_mgga_energy_equals_the_library_bit_for_bit() {
    const LC: &str = "HYB_MGGA_XC_LC_TMLYP";
    const CAM: &str = "HYB_GGA_XC_CAM_B3LYP";
    anchor("krks-lctmlyp", LC, CAM, "[1, 1, 2]", lib_krks_energy);
    anchor("grks-lctmlyp", LC, CAM, "", lib_gamma_rks_energy);
}

/// M06-2X (a = 0.54) and r2SCAN0 (a = 0.25), closed-shell ENERGIES (#731): the
/// library gate `resolve_periodic_functional_mgga` was the only refusal, so the
/// CLI k-point and Gamma runs equal the library bit for bit; the siblings a
/// mis-route would produce are r2SCAN (the pure parent of r2SCAN0) and SCAN0
/// (another hybrid meta-GGA, for M06-2X). The physics anchor is PySCF
/// (`ferric-pbc/tests/pbc_mgga_hybrid_more.rs`).
#[test]
fn kpoint_m06_2x_energy_equals_the_library_bit_for_bit() {
    anchor(
        "krks-m062x",
        "M06-2X",
        "SCAN0",
        "[1, 1, 2]",
        lib_krks_energy,
    );
}

#[test]
fn kpoint_r2scan0_energy_equals_the_library_bit_for_bit() {
    anchor(
        "krks-r2scan0",
        "r2SCAN0",
        "r2SCAN",
        "[1, 1, 2]",
        lib_krks_energy,
    );
}

#[test]
fn gamma_m06_2x_energy_equals_the_library_bit_for_bit() {
    anchor("grks-m062x", "M06-2X", "SCAN0", "", lib_gamma_rks_energy);
}

#[test]
fn gamma_r2scan0_energy_equals_the_library_bit_for_bit() {
    anchor(
        "grks-r2scan0",
        "r2SCAN0",
        "r2SCAN",
        "",
        lib_gamma_rks_energy,
    );
}

/// What stays refused for M06-2X and r2SCAN0, at the Gamma point and on a
/// k-mesh: their force and stress (no anchor) and their open-shell energies
/// (no open-shell PySCF pin), by the library's own wording.
#[test]
fn m06_2x_and_r2scan0_derivatives_and_open_shell_stay_refused() {
    for f in ["M06-2X", "r2SCAN0"] {
        for (kmesh, kind, task, want) in [
            (
                "[1, 1, 2]",
                "rhf",
                "optimize",
                "the k-point RKS force and stress cover",
            ),
            (
                "",
                "rhf",
                "optimize",
                "the Gamma-point meta-GGA gradient and stress cover the pure SCAN / r2SCAN / TPSS",
            ),
            ("[1, 1, 2]", "uhf", "energy", "meta-GGA is not supported"),
            ("", "uhf", "energy", "only the pure SCAN / r2SCAN / TPSS"),
        ] {
            let e = refused(&Input {
                tag: &format!("refuse-{f}-{kind}-{task}-{}", kmesh.len()),
                kind,
                functional: f,
                task,
                kmesh,
                cell_extra: "",
                steps: 1,
            });
            assert!(
                e.contains(f) && e.contains(want),
                "{f} {kind} {task} {kmesh:?}: {e}"
            );
        }
    }
}
