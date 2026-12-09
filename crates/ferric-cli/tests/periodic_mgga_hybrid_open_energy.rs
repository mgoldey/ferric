//! Issue #492: the open-shell periodic hybrid meta-GGA ENERGIES through the CLI:
//! SCAN0, TPSSh and the range-separated LC-TMLYP (Gamma UKS / ROKS, k-point
//! UKS / ROKS).
//!
//! As `periodic_mgga_hybrid_energy.rs` (closed shell) and with the harness of
//! `periodic_open_mgga_energy.rs` (`open_rsh_cli`): the CLI energy of the run
//! log's `run_end` equals the library bit for bit on an H3 doublet in a 4 Bohr
//! cube, k-mesh 1x1x2, and each anchor checks the pure sibling (SCAN, TPSS;
//! CAM-B3LYP for LC-TMLYP) and, for Gamma ROKS, the UKS sibling differ by far
//! more than one ulp. The PySCF pins are
//! `crates/ferric-pbc/tests/pbc_mgga_hybrid_open.rs` and `pbc_open_tpssh_lctmlyp.rs`.

mod open_rsh_cli;

use open_rsh_cli::*;

fn distinct(tag: &str, what: &str, a: f64, b: f64) {
    eprintln!("{tag}: vs {what} {:.3e}", (a - b).abs());
    assert!((a - b).abs() > 1e-6, "{tag}: {what} sibling too close");
}

const LC: &str = "HYB_MGGA_XC_LC_TMLYP";
const CAM: &str = "HYB_GGA_XC_CAM_B3LYP";

fn route(tag: &'static str, spin: Spin, kpoints: bool, f: &'static str, sibling: &'static str) {
    let r = Run {
        kpoints,
        ..Run::new(tag, spin, f, "energy")
    };
    let e = energy_anchor(&r);
    distinct(r.tag, sibling, e, lib_energy(&r.with(sibling, false)));
    if spin == Spin::Roks && !kpoints {
        let uks = Run {
            spin: Spin::Uks,
            ..r
        };
        distinct(r.tag, "UKS", e, lib_energy(&uks));
    }
}

macro_rules! energy_route {
    ($name:ident, $tag:literal, $spin:expr, $kp:literal, $f:expr, $sib:expr) => {
        #[test]
        fn $name() {
            route($tag, $spin, $kp, $f, $sib);
        }
    };
}

energy_route!(
    kpoint_uks_scan0_energy_equals_the_library_bit_for_bit,
    "kuks-scan0",
    Spin::Uks,
    true,
    "SCAN0",
    "SCAN"
);
energy_route!(
    kpoint_roks_scan0_energy_equals_the_library_bit_for_bit,
    "kroks-scan0",
    Spin::Roks,
    true,
    "SCAN0",
    "SCAN"
);
energy_route!(
    gamma_uks_scan0_energy_equals_the_library_bit_for_bit,
    "guks-scan0",
    Spin::Uks,
    false,
    "SCAN0",
    "SCAN"
);
energy_route!(
    gamma_roks_scan0_energy_equals_the_library_bit_for_bit,
    "groks-scan0",
    Spin::Roks,
    false,
    "SCAN0",
    "SCAN"
);
energy_route!(
    kpoint_uks_tpssh_energy_equals_the_library_bit_for_bit,
    "kuks-tpssh",
    Spin::Uks,
    true,
    "TPSSh",
    "TPSS"
);
energy_route!(
    kpoint_roks_tpssh_energy_equals_the_library_bit_for_bit,
    "kroks-tpssh",
    Spin::Roks,
    true,
    "TPSSh",
    "TPSS"
);
energy_route!(
    gamma_uks_tpssh_energy_equals_the_library_bit_for_bit,
    "guks-tpssh",
    Spin::Uks,
    false,
    "TPSSh",
    "TPSS"
);
energy_route!(
    gamma_roks_tpssh_energy_equals_the_library_bit_for_bit,
    "groks-tpssh",
    Spin::Roks,
    false,
    "TPSSh",
    "TPSS"
);
energy_route!(
    kpoint_uks_lc_tmlyp_energy_equals_the_library_bit_for_bit,
    "kuks-lc",
    Spin::Uks,
    true,
    LC,
    CAM
);
energy_route!(
    kpoint_roks_lc_tmlyp_energy_equals_the_library_bit_for_bit,
    "kroks-lc",
    Spin::Roks,
    true,
    LC,
    CAM
);
energy_route!(
    gamma_uks_lc_tmlyp_energy_equals_the_library_bit_for_bit,
    "guks-lc",
    Spin::Uks,
    false,
    LC,
    CAM
);
energy_route!(
    gamma_roks_lc_tmlyp_energy_equals_the_library_bit_for_bit,
    "groks-lc",
    Spin::Roks,
    false,
    LC,
    CAM
);

/// What stays refused open shell, before any SCF, on the library gates the
/// bindings share: the other range-separated meta-GGAs (VV10), the LC-TMLYP
/// Gamma energy and derivatives on RS-GDF (dense-AFT only), and a range split
/// with a hybrid meta-GGA (no split anchor). The SCAN0 / TPSSh / LC-TMLYP
/// force and stress themselves are #731
/// (`periodic_open_mgga_hybrid_derivs.rs`, `periodic_gamma_mgga_derivs.rs`).
#[test]
fn open_shell_hybrid_meta_gga_what_stays_refused() {
    for (tag, spin, f, task, want) in [
        (
            "ref-wb97mv-guks",
            Spin::Uks,
            "wB97M-V",
            "energy",
            "wB97M-V: unsupported at the Gamma-point UKS",
        ),
        (
            "ref-lc-guks-gdf-opt",
            Spin::Uks,
            LC,
            "optimize",
            "validated on the dense-AFT J/K only",
        ),
    ] {
        let r = Run {
            kpoints: false,
            rsgdf: tag.contains("gdf"),
            ..Run::new(tag, spin, f, task)
        };
        let e = refused(&r);
        assert!(e.contains(want), "{tag}: {e}");
    }
}
