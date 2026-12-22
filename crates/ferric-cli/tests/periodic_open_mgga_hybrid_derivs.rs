//! Issue #731: the k-point open-shell (UKS, ROKS) force and stress of the global
//! hybrid meta-GGAs SCAN0 and TPSSh through the CLI, on the dense-AFT and the
//! RS-GDF J/K (library `kpoint_uks_gradient` / `kpoint_roks_gradient` and the
//! `kpoint_{uks,roks}_stress` twins, FD-anchored in
//! `crates/ferric-pbc/tests/pbc_kopen_hybrid_mgga_derivs.rs`; the Gamma-point
//! routes are in `periodic_gamma_mgga_derivs.rs`).
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT), harness `open_rsh_cli`: the
//! CLI energy and the force (`task = "optimize"`, `max_steps = 0`: the
//! gradient at the input geometry) or the 3x3 stress tensor (`[cell] stress =
//! true`) of the run log's `run_end` equal the library entry restated field
//! by field (`KDerivCtx::xc_cfg` / `stress_xc_cfg`, `exxdiv = ewald`). Each anchor
//! also runs a SIBLING through the same CLI that must differ in the bits: the
//! pure parent (SCAN for SCAN0, TPSS for TPSSh), which a CLI that dropped the
//! exact exchange (or resolved the hybrid as its parent) would reproduce, and,
//! on RS-GDF, the same run on the dense-AFT J/K.

mod open_rsh_cli;
use open_rsh_cli::*;

fn run<'a>(tag: &'a str, spin: Spin, f: &'a str, task: &'a str, rsgdf: bool) -> Run<'a> {
    Run {
        rsgdf,
        ..Run::new(tag, spin, f, task)
    }
}

/// The Gamma-point twin of [`run`] (the range-separated LC-TMLYP routes through
/// `gamma_rsh`, the harness's `lib_force` / `lib_stress` restate it).
fn run_gamma<'a>(tag: &'a str, spin: Spin, f: &'a str, task: &'a str) -> Run<'a> {
    Run {
        kpoints: false,
        ..Run::new(tag, spin, f, task)
    }
}

/// `min` is the smallest acceptable gap: far above one ulp (~1e-17 at these
/// magnitudes) but sized to the sibling (the dense-AFT vs RS-GDF stress differs
/// by the fit error, ~3e-7 Ha/Bohr^3; a pure parent by 1e-4 or more).
fn differs_by(what: &str, a: &[f64], b: &[f64], min: f64) {
    let d = max_diff(a, b);
    eprintln!("sibling {what}: max difference {d:.3e}");
    assert_ne!(bits(a), bits(b), "{what}: sibling equals the run");
    assert!(d > min, "{what}: sibling too close ({d:e})");
}

fn differs(what: &str, a: &[f64], b: &[f64]) {
    differs_by(what, a, b, 1e-6);
}

fn differs_jk(what: &str, a: &[f64], b: &[f64]) {
    differs_by(what, a, b, 1e-8);
}

fn force_case(tag: &str, spin: Spin, f: &str, sibling: &str, rsgdf: bool) {
    let r = run(tag, spin, f, "optimize", rsgdf);
    let c = force_anchor(&r);
    assert_at_input_geometry(&r, &c.1);
    // The pure parent on the same J/K ...
    let s = cli_force(&run(
        &format!("{tag}-sib"),
        spin,
        sibling,
        "optimize",
        rsgdf,
    ));
    differs(sibling, &c.2, &s.2);
    // ... and, on RS-GDF, the dense-AFT J/K of the same functional.
    if rsgdf {
        let d = cli_force(&run(&format!("{tag}-dense"), spin, f, "optimize", false));
        differs_jk("dense-AFT J/K", &c.2, &d.2);
    }
}

fn stress_case(tag: &str, spin: Spin, f: &str, sibling: &str, rsgdf: bool) {
    let r = run(tag, spin, f, "stress", rsgdf);
    let c = stress_anchor(&r);
    let s = cli_stress(&run(&format!("{tag}-sib"), spin, sibling, "stress", rsgdf));
    differs(sibling, &c.1, &s.1);
    if rsgdf {
        let d = cli_stress(&run(&format!("{tag}-dense"), spin, f, "stress", false));
        differs_jk("dense-AFT J/K", &c.1, &d.1);
    }
}

const LC: &str = "HYB_MGGA_XC_LC_TMLYP";
const CAM: &str = "HYB_GGA_XC_CAM_B3LYP";

/// The Gamma-point LC-TMLYP force (UKS / ROKS): CLI == library bit for bit
/// (`gamma_{uks,roks}_rsh_gradient` on the kept exchange), the sibling CAM-B3LYP
/// (the same attenuated exchange without the tau term) differs.
fn gamma_lc_force(tag: &str, spin: Spin) {
    let r = run_gamma(tag, spin, LC, "optimize");
    let c = force_anchor(&r);
    assert_at_input_geometry(&r, &c.1);
    let s = cli_force(&run_gamma(&format!("{tag}-sib"), spin, CAM, "optimize"));
    differs(CAM, &c.2, &s.2);
}

fn gamma_lc_stress(tag: &str, spin: Spin) {
    let r = run_gamma(tag, spin, LC, "stress");
    let c = stress_anchor(&r);
    let s = cli_stress(&run_gamma(&format!("{tag}-sib"), spin, CAM, "stress"));
    differs(CAM, &c.1, &s.1);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_uks_lc_tmlyp_force_equals_the_library_bit_for_bit() {
    gamma_lc_force("g-uks-lc-f", Spin::Uks);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_lc_tmlyp_stress_equals_the_library_bit_for_bit() {
    gamma_lc_stress("g-roks-lc-s", Spin::Roks);
}

macro_rules! route {
    ($name:ident, $kind:ident, $tag:literal, $spin:expr, $f:expr, $sib:expr, $gdf:literal) => {
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            $kind($tag, $spin, $f, $sib, $gdf);
        }
    };
}

route!(
    kpoint_uks_scan0_force_equals_the_library_bit_for_bit,
    force_case,
    "k-uks-scan0-f",
    Spin::Uks,
    "SCAN0",
    "SCAN",
    false
);
route!(
    kpoint_uks_scan0_stress_equals_the_library_bit_for_bit,
    stress_case,
    "k-uks-scan0-s",
    Spin::Uks,
    "SCAN0",
    "SCAN",
    false
);
route!(
    kpoint_roks_scan0_force_equals_the_library_bit_for_bit,
    force_case,
    "k-roks-scan0-f",
    Spin::Roks,
    "SCAN0",
    "SCAN",
    false
);
route!(
    kpoint_roks_scan0_stress_equals_the_library_bit_for_bit,
    stress_case,
    "k-roks-scan0-s",
    Spin::Roks,
    "SCAN0",
    "SCAN",
    false
);
route!(
    kpoint_uks_tpssh_force_equals_the_library_bit_for_bit,
    force_case,
    "k-uks-tpssh-f",
    Spin::Uks,
    "TPSSh",
    "TPSS",
    false
);
route!(
    kpoint_roks_tpssh_stress_equals_the_library_bit_for_bit,
    stress_case,
    "k-roks-tpssh-s",
    Spin::Roks,
    "TPSSh",
    "TPSS",
    false
);
route!(
    kpoint_uks_scan0_rsgdf_force_equals_the_library_bit_for_bit,
    force_case,
    "k-uks-scan0-gdf-f",
    Spin::Uks,
    "SCAN0",
    "SCAN",
    true
);
route!(
    kpoint_roks_scan0_rsgdf_stress_equals_the_library_bit_for_bit,
    stress_case,
    "k-roks-scan0-gdf-s",
    Spin::Roks,
    "SCAN0",
    "SCAN",
    true
);
route!(
    kpoint_roks_tpssh_rsgdf_force_equals_the_library_bit_for_bit,
    force_case,
    "k-roks-tpssh-gdf-f",
    Spin::Roks,
    "TPSSh",
    "TPSS",
    true
);
route!(
    kpoint_uks_tpssh_rsgdf_stress_equals_the_library_bit_for_bit,
    stress_case,
    "k-uks-tpssh-gdf-s",
    Spin::Uks,
    "TPSSh",
    "TPSS",
    true
);

route!(
    kpoint_uks_lc_tmlyp_force_equals_the_library_bit_for_bit,
    force_case,
    "k-uks-lc-f",
    Spin::Uks,
    LC,
    CAM,
    false
);
route!(
    kpoint_roks_lc_tmlyp_stress_equals_the_library_bit_for_bit,
    stress_case,
    "k-roks-lc-s",
    Spin::Roks,
    LC,
    CAM,
    false
);
route!(
    kpoint_uks_lc_tmlyp_rsgdf_force_equals_the_library_bit_for_bit,
    force_case,
    "k-uks-lc-gdf-f",
    Spin::Uks,
    LC,
    CAM,
    true
);

/// What stays refused through the CLI, by name and before any integral: a
/// range split with a hybrid meta-GGA (no split anchor), open shell.
#[test]
fn a_split_open_shell_hybrid_meta_gga_derivative_stays_refused() {
    for (tag, spin, task) in [
        ("r-k-uks-scan0-split-f", Spin::Uks, "optimize"),
        ("r-k-roks-scan0-split-s", Spin::Roks, "stress"),
    ] {
        let e = refused(&Run {
            rsgdf: true,
            range_split: true,
            ..Run::new(tag, spin, "SCAN0", task)
        });
        assert!(
            e.contains("SCAN0")
                && e.contains("a hybrid or other meta-GGA with a split has no anchor"),
            "{tag}: {e}"
        );
    }
}
