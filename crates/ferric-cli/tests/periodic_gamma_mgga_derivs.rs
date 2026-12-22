//! Issue #492 (Gamma-point meta-GGA derivatives in the CLI): per-commit
//! anchors for the routes the library newly serves at the Gamma point,
//! through `method.task = "optimize"` (the force at the input geometry) and
//! `[cell] stress = true` without `kmesh`:
//!
//! * open-shell UKS / ROKS SCAN / TPSS on the dense-AFT J
//!   (`gamma_mgga::gamma_{uks,roks}_mgga_{gradient,stress}`, the 1x1x1 k-point
//!   UKS / ROKS derivative) and on the RS-GDF J
//!   (`gamma_mgga::gamma_{uks,roks}_mgga_{gradient,stress}_jk` handed
//!   `GammaMggaJk::RsGdf`);
//! * closed-shell RKS SCAN on the RS-GDF J
//!   (`gamma_mgga::gamma_rks_mgga_{gradient,stress}_jk` handed
//!   `GammaMggaJk::RsGdf`, the `k = 0` fit rebuilt from the Gamma J's aux and
//!   config).
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT): the CLI energy and the
//! force / 3x3 stress tensor of the run log's `run_end` (serde_json parses
//! floats correctly rounded, #489) equal the library entry restated here
//! field by field (`crate::periodic::{rks,uks,roks}_config`, `gamma_system`,
//! the resident-charged derivative budget). Each anchor also asserts a SIBLING
//! CLI run differs in the bits (the native PBE route of the same SCF family; the
//! dense-AFT J for the RS-GDF run), so a mis-route that sends two methods to
//! one entry cannot pass by comparing a number with itself. The harness is
//! `open_rsh_cli/mod.rs`; the physics (FD of the Gamma energy, 1x1x1) is
//! `crates/ferric-pbc/tests/pbc_gamma_open_mgga_derivs.rs` and
//! `pbc_gamma_mgga_rsgdf_derivs.rs`, `pbc_gamma_open_mgga_rsgdf.rs`.

mod open_rsh_cli;
use open_rsh_cli::*;

use ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_PRECISION;
use ferric_pbc::gamma_mgga::{
    gamma_rks_mgga_gradient_jk, gamma_rks_mgga_stress_jk, gamma_roks_mgga_gradient_jk,
    gamma_roks_mgga_stress_jk, gamma_uks_mgga_gradient_jk, gamma_uks_mgga_stress_jk,
    GammaMggaDerivConfig, GammaMggaJk,
};
use ferric_pbc::rohf::GammaRoksConfig;
use ferric_pbc::{
    periodic_hcore, DenseAftEri, ExxDiv, GammaRksConfig, GammaUhfIntegrals, GammaUksConfig,
    KRsGdfConfig, RsGdf, RsGdfConfig,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Want {
    Force,
    Stress,
}

fn flat(m: [[f64; 3]; 3]) -> Vec<f64> {
    m.iter().flatten().copied().collect()
}

/// Library Gamma meta-GGA `(E, force or sigma row-major)` of `r` at `at`
/// (`None` = the fixture geometry), restating `crate::periodic`'s Gamma
/// force / stress for a meta-GGA on the SCF's own J.
fn lib_mgga(r: &Run, at: Option<&[f64]>, want: Want) -> (f64, Vec<f64>) {
    assert!(!r.kpoints);
    let (cell, prep) = cell_at(r, at);
    let hcfg = hcore_cfg(r.rsgdf);
    let hc = periodic_hcore(&cell, &prep, &hcfg).unwrap();
    let aux = aux_of(&cell, r.rsgdf);
    let max = sizing(r.rsgdf).max_eri_bytes;
    let (dense, fit);
    let (ints, resident, mjk);
    match &aux {
        None => {
            dense = DenseAftEri::build(
                &cell,
                &prep,
                &hc.s,
                ExxDiv::Ewald,
                DEFAULT_DENSE_AFT_PRECISION,
                ferric_core::memory::gib_to_bytes(0.5),
            )
            .unwrap();
            ints = GammaUhfIntegrals::DenseAft(&dense);
            resident = dense.resident_bytes();
            mjk = GammaMggaJk::Dense;
        }
        Some(a) => {
            let cfg = RsGdfConfig {
                exxdiv: ExxDiv::Ewald,
                range_split: r.split(),
                ..rsgdf_cfg(true)
            };
            fit = RsGdf::build_for_gradient(&cell, &prep, a, &hc.s, &cfg).unwrap();
            ints = GammaUhfIntegrals::RsGdf(&fit);
            resident = fit.resident_bytes();
            let budget = Some(ferric_pbc::budget::derivative_budget(None, resident));
            mjk = GammaMggaJk::RsGdf {
                aux: a,
                cfg: KRsGdfConfig {
                    gdf: RsGdfConfig {
                        budget_bytes: budget,
                        ..cfg
                    },
                    ..Default::default()
                },
            };
        }
    }
    let budget = Some(ferric_pbc::budget::derivative_budget(None, resident));
    let m = GammaMggaDerivConfig::for_binding(max, budget);
    let (f, staged) = (r.functional, ferric_pbc::EwaldStart::Staged);
    let one = |g: ndarray::Array2<f64>| g.iter().copied().collect::<Vec<f64>>();
    match r.spin {
        Spin::Rks => {
            let mut c = GammaRksConfig::new(f);
            (c.grid, c.exxdiv, c.scf) = (grid(), ExxDiv::Ewald, gamma_scf());
            let s = ferric_pbc::gamma_rks(&cell, &prep, &hc, ints, &c).expect("scf");
            let v = match want {
                Want::Force => one(gamma_rks_mgga_gradient_jk(
                    &cell, &prep, &hcfg, &s.scf, &c, mjk, &m,
                )
                .expect("force")
                .grad),
                Want::Stress => flat(
                    gamma_rks_mgga_stress_jk(&cell, &prep, &hcfg, &s.scf, &c, mjk, &m)
                        .expect("stress")
                        .sigma,
                ),
            };
            (s.scf.energy, v)
        }
        Spin::Uks => {
            let mut c = GammaUksConfig::new(f);
            (c.grid, c.exxdiv, c.ewald_start, c.scf) = (grid(), ExxDiv::Ewald, staged, gamma_scf());
            let s = ferric_pbc::gamma_uks(&cell, &prep, &hc, ints, &c).expect("scf");
            let v = match want {
                Want::Force => one(gamma_uks_mgga_gradient_jk(
                    &cell, &prep, &hcfg, &s.scf, &c, mjk, &m,
                )
                .expect("force")
                .grad),
                Want::Stress => flat(
                    gamma_uks_mgga_stress_jk(&cell, &prep, &hcfg, &s.scf, &c, mjk, &m)
                        .expect("stress")
                        .sigma,
                ),
            };
            (s.scf.energy, v)
        }
        Spin::Roks => {
            let mut c = GammaRoksConfig::new(f);
            (c.grid, c.exxdiv, c.ewald_start) = (grid(), ExxDiv::Ewald, staged);
            c.scf = gamma_scf()
                .with_level_shift(c.scf.level_shift)
                .with_max_iter(c.scf.max_iter);
            let s = ferric_pbc::gamma_roks(&cell, &prep, &hc, ints, &c).expect("scf");
            let v = match want {
                Want::Force => one(gamma_roks_mgga_gradient_jk(
                    &cell, &prep, &hcfg, &s.scf, &c, mjk, &m,
                )
                .expect("force")
                .grad),
                Want::Stress => flat(
                    gamma_roks_mgga_stress_jk(&cell, &prep, &hcfg, &s.scf, &c, mjk, &m)
                        .expect("stress")
                        .sigma,
                ),
            };
            (s.scf.energy, v)
        }
    }
}

/// The Gamma force run of `spin` with `functional`.
fn force_run<'a>(tag: &'a str, spin: Spin, functional: &'a str, rsgdf: bool) -> Run<'a> {
    Run {
        kpoints: false,
        rsgdf,
        ..Run::new(tag, spin, functional, "optimize")
    }
}

fn stress_run<'a>(tag: &'a str, spin: Spin, functional: &'a str, rsgdf: bool) -> Run<'a> {
    Run {
        kpoints: false,
        rsgdf,
        ..Run::new(tag, spin, functional, "stress")
    }
}

/// CLI force == library bit for bit, and `sibling` (another run through the
/// same CLI) differs in the bits.
fn force_anchor_mgga(r: &Run, sibling: &Run) {
    let c = cli_force(r);
    eprintln!("PIN {} E {:?} force {:?}", r.tag, c.0, c.2);
    // Zero steps: the force is AT the input geometry, so the library's and the
    // sibling's evaluations are at one and the same geometry.
    assert_at_input_geometry(r, &c.1);
    assert_force_bit_equal(r.tag, &c, lib_mgga(r, Some(&c.1), Want::Force));
    let s = cli_force(sibling);
    assert_at_input_geometry(sibling, &s.1);
    assert_ne!(
        bits(&c.2),
        bits(&s.2),
        "{}: sibling {} must differ",
        r.tag,
        sibling.tag
    );
}

fn stress_anchor_mgga(r: &Run, sibling: &Run) {
    let c = cli_stress(r);
    eprintln!("PIN {} E {:?} stress {:?}", r.tag, c.0, c.1);
    assert_stress_bit_equal(r.tag, &c, lib_mgga(r, None, Want::Stress));
    let s = cli_stress(sibling);
    assert_ne!(
        bits(&c.1),
        bits(&s.1),
        "{}: sibling {} must differ",
        r.tag,
        sibling.tag
    );
}

macro_rules! open_force {
    ($name:ident, $tag:literal, $spin:expr, $doc:literal) => {
        #[doc = $doc]
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            force_anchor_mgga(
                &force_run($tag, $spin, "SCAN", false),
                &force_run(concat!($tag, "-sib"), $spin, "PBE", false),
            );
        }
    };
}

macro_rules! open_stress {
    ($name:ident, $tag:literal, $spin:expr, $doc:literal) => {
        #[doc = $doc]
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            stress_anchor_mgga(
                &stress_run($tag, $spin, "SCAN", false),
                &stress_run(concat!($tag, "-sib"), $spin, "PBE", false),
            );
        }
    };
}

open_force!(
    gamma_uks_scan_force_equals_the_library_bit_for_bit,
    "g-uks-scan-f",
    Spin::Uks,
    "Gamma UKS SCAN force (H3 doublet, dense AFT)."
);
open_force!(
    gamma_roks_scan_force_equals_the_library_bit_for_bit,
    "g-roks-scan-f",
    Spin::Roks,
    "Gamma ROKS SCAN force (H3 doublet, dense AFT)."
);
open_stress!(
    gamma_uks_scan_stress_equals_the_library_bit_for_bit,
    "g-uks-scan-s",
    Spin::Uks,
    "Gamma UKS SCAN stress (H3 doublet, dense AFT)."
);
open_stress!(
    gamma_roks_scan_stress_equals_the_library_bit_for_bit,
    "g-roks-scan-s",
    Spin::Roks,
    "Gamma ROKS SCAN stress (H3 doublet, dense AFT)."
);

/// Gamma RKS SCAN force on the RS-GDF J (cc-pVDZ-RI): the sibling is the
/// same SCAN run on the dense-AFT J (another J, another bits).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_scan_rsgdf_force_equals_the_library_bit_for_bit() {
    force_anchor_mgga(
        &force_run("g-scan-gdf-f", Spin::Rks, "SCAN", true),
        &force_run("g-scan-gdf-f-sib", Spin::Rks, "SCAN", false),
    );
}

/// Gamma RKS SCAN stress on the RS-GDF J.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_scan_rsgdf_stress_equals_the_library_bit_for_bit() {
    stress_anchor_mgga(
        &stress_run("g-scan-gdf-s", Spin::Rks, "SCAN", true),
        &stress_run("g-scan-gdf-s-sib", Spin::Rks, "SCAN", false),
    );
}

// SCAN0 / TPSSh on the RS-GDF J (#731): the closed-shell hybrid meta-GGA through
// `gamma_mgga::gamma_rks_mgga_{gradient,stress}_jk` (the `k = 0` fit rebuilt from the
// Gamma J's aux and config also carries the exact exchange). Physics:
// `pbc_gamma_mgga_hybrid_rsgdf_derivs.rs` (FD of the Gamma RS-GDF energy, Gamma ==
// 1x1x1). The sibling is the same hybrid on the dense-AFT J (another J, other bits).

/// Gamma RKS SCAN0 force on the RS-GDF J: the sibling is the dense-AFT J.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_scan0_rsgdf_force_equals_the_library_bit_for_bit() {
    force_anchor_mgga(
        &force_run("g-scan0-gdf-f", Spin::Rks, "SCAN0", true),
        &force_run("g-scan0-gdf-f-sib", Spin::Rks, "SCAN0", false),
    );
}

/// Gamma RKS SCAN0 stress on the RS-GDF J: the sibling is the dense-AFT J.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_scan0_rsgdf_stress_equals_the_library_bit_for_bit() {
    stress_anchor_mgga(
        &stress_run("g-scan0-gdf-s", Spin::Rks, "SCAN0", true),
        &stress_run("g-scan0-gdf-s-sib", Spin::Rks, "SCAN0", false),
    );
}

/// Gamma RKS TPSSh force on the RS-GDF J (the TPSS-based hybrid): the sibling
/// is the dense-AFT J.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_tpssh_rsgdf_force_equals_the_library_bit_for_bit() {
    force_anchor_mgga(
        &force_run("g-tpssh-gdf-f", Spin::Rks, "TPSSh", true),
        &force_run("g-tpssh-gdf-f-sib", Spin::Rks, "TPSSh", false),
    );
}
// Open-shell SCAN0 / TPSSh hybrids (#731): the routed 1x1x1 derivative with the
// `a * K` exchange, anchored by the FD of the Gamma SCF energy and by the
// separately converged 1x1x1 derivative (`pbc_gamma_open_hybrid_mgga_derivs.rs`).
// The sibling is the pure parent through the same CLI (a run that dropped the
// exact exchange would reproduce it).

macro_rules! hybrid_force {
    ($name:ident, $tag:literal, $spin:expr, $f:literal, $sib:literal) => {
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            force_anchor_mgga(
                &force_run($tag, $spin, $f, false),
                &force_run(concat!($tag, "-sib"), $spin, $sib, false),
            );
        }
    };
}

macro_rules! hybrid_stress {
    ($name:ident, $tag:literal, $spin:expr, $f:literal, $sib:literal) => {
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            stress_anchor_mgga(
                &stress_run($tag, $spin, $f, false),
                &stress_run(concat!($tag, "-sib"), $spin, $sib, false),
            );
        }
    };
}

hybrid_force!(
    gamma_uks_scan0_force_equals_the_library_bit_for_bit,
    "g-uks-scan0-f",
    Spin::Uks,
    "SCAN0",
    "SCAN"
);
hybrid_stress!(
    gamma_uks_scan0_stress_equals_the_library_bit_for_bit,
    "g-uks-scan0-s",
    Spin::Uks,
    "SCAN0",
    "SCAN"
);
hybrid_force!(
    gamma_roks_scan0_force_equals_the_library_bit_for_bit,
    "g-roks-scan0-f",
    Spin::Roks,
    "SCAN0",
    "SCAN"
);
hybrid_stress!(
    gamma_roks_scan0_stress_equals_the_library_bit_for_bit,
    "g-roks-scan0-s",
    Spin::Roks,
    "SCAN0",
    "SCAN"
);
hybrid_force!(
    gamma_uks_tpssh_force_equals_the_library_bit_for_bit,
    "g-uks-tpssh-f",
    Spin::Uks,
    "TPSSh",
    "TPSS"
);
hybrid_stress!(
    gamma_roks_tpssh_stress_equals_the_library_bit_for_bit,
    "g-roks-tpssh-s",
    Spin::Roks,
    "TPSSh",
    "TPSS"
);

// TPSS (since #492): the same routes, anchored by the FD of the Gamma TPSS energy
// (`pbc_gamma_open_mgga_derivs.rs`, `pbc_gamma_mgga_rsgdf_derivs.rs`). The
// sibling is the SCAN run of the same SCF family.

/// Gamma UKS TPSS force (H3 doublet, dense AFT).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_uks_tpss_force_equals_the_library_bit_for_bit() {
    force_anchor_mgga(
        &force_run("g-uks-tpss-f", Spin::Uks, "TPSS", false),
        &force_run("g-uks-tpss-f-sib", Spin::Uks, "SCAN", false),
    );
}

/// Gamma ROKS TPSS force (H3 doublet, dense AFT).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_tpss_force_equals_the_library_bit_for_bit() {
    force_anchor_mgga(
        &force_run("g-roks-tpss-f", Spin::Roks, "TPSS", false),
        &force_run("g-roks-tpss-f-sib", Spin::Roks, "SCAN", false),
    );
}

/// Gamma UKS TPSS stress (H3 doublet, dense AFT).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_uks_tpss_stress_equals_the_library_bit_for_bit() {
    stress_anchor_mgga(
        &stress_run("g-uks-tpss-s", Spin::Uks, "TPSS", false),
        &stress_run("g-uks-tpss-s-sib", Spin::Uks, "SCAN", false),
    );
}

/// Gamma ROKS TPSS stress (H3 doublet, dense AFT).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_tpss_stress_equals_the_library_bit_for_bit() {
    stress_anchor_mgga(
        &stress_run("g-roks-tpss-s", Spin::Roks, "TPSS", false),
        &stress_run("g-roks-tpss-s-sib", Spin::Roks, "SCAN", false),
    );
}

/// Gamma RKS TPSS force on the RS-GDF J: the sibling is the dense-AFT J.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_tpss_rsgdf_force_equals_the_library_bit_for_bit() {
    force_anchor_mgga(
        &force_run("g-tpss-gdf-f", Spin::Rks, "TPSS", true),
        &force_run("g-tpss-gdf-f-sib", Spin::Rks, "TPSS", false),
    );
}

/// Gamma RKS TPSS stress on the RS-GDF J: the sibling is the dense-AFT J.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rks_tpss_rsgdf_stress_equals_the_library_bit_for_bit() {
    stress_anchor_mgga(
        &stress_run("g-tpss-gdf-s", Spin::Rks, "TPSS", true),
        &stress_run("g-tpss-gdf-s-sib", Spin::Rks, "TPSS", false),
    );
}

// Open-shell on the RS-GDF J (#492): the sibling is the same run on the
// dense-AFT J (another J, other bits); the physics is
// `pbc_gamma_open_mgga_rsgdf.rs` (FD of the Gamma RS-GDF energy, 1x1x1 RS-GDF).

macro_rules! open_gdf_force {
    ($name:ident, $tag:literal, $spin:expr, $f:literal, $doc:literal) => {
        #[doc = $doc]
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            force_anchor_mgga(
                &force_run($tag, $spin, $f, true),
                &force_run(concat!($tag, "-sib"), $spin, $f, false),
            );
        }
    };
}

macro_rules! open_gdf_stress {
    ($name:ident, $tag:literal, $spin:expr, $f:literal, $doc:literal) => {
        #[doc = $doc]
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            stress_anchor_mgga(
                &stress_run($tag, $spin, $f, true),
                &stress_run(concat!($tag, "-sib"), $spin, $f, false),
            );
        }
    };
}

open_gdf_force!(
    gamma_uks_scan_rsgdf_force_equals_the_library_bit_for_bit,
    "g-uks-scan-gdf-f",
    Spin::Uks,
    "SCAN",
    "Gamma UKS SCAN force on the RS-GDF J (H3 doublet); sibling: dense-AFT J."
);
open_gdf_force!(
    gamma_roks_scan_rsgdf_force_equals_the_library_bit_for_bit,
    "g-roks-scan-gdf-f",
    Spin::Roks,
    "SCAN",
    "Gamma ROKS SCAN force on the RS-GDF J (H3 doublet); sibling: dense-AFT J."
);
open_gdf_stress!(
    gamma_uks_scan_rsgdf_stress_equals_the_library_bit_for_bit,
    "g-uks-scan-gdf-s",
    Spin::Uks,
    "SCAN",
    "Gamma UKS SCAN stress on the RS-GDF J (H3 doublet); sibling: dense-AFT J."
);
open_gdf_stress!(
    gamma_roks_scan_rsgdf_stress_equals_the_library_bit_for_bit,
    "g-roks-scan-gdf-s",
    Spin::Roks,
    "SCAN",
    "Gamma ROKS SCAN stress on the RS-GDF J (H3 doublet); sibling: dense-AFT J."
);
open_gdf_force!(
    gamma_roks_tpss_rsgdf_force_equals_the_library_bit_for_bit,
    "g-roks-tpss-gdf-f",
    Spin::Roks,
    "TPSS",
    "Gamma ROKS TPSS force on the RS-GDF J (H3 doublet); sibling: dense-AFT J."
);
open_gdf_stress!(
    gamma_uks_tpss_rsgdf_stress_equals_the_library_bit_for_bit,
    "g-uks-tpss-gdf-s",
    Spin::Uks,
    "TPSS",
    "Gamma UKS TPSS stress on the RS-GDF J (H3 doublet); sibling: dense-AFT J."
);

// A pure meta-GGA on the SPLIT RS-GDF J (`range_split`, lambda 1): the CLI
// equals the library bit for bit (the library restates the split J and its fit)
// and the sibling is the same run UNSPLIT (the split changed bits). The physics
// is `pbc_kmgga_split.rs` / `pbc_gamma_*_mgga_rsgdf*.rs` (FD of the split energy).

fn split_run<'a>(r: Run<'a>) -> Run<'a> {
    Run {
        range_split: true,
        ..r
    }
}

macro_rules! split_anchor {
    ($name:ident, $tag:literal, $spin:expr, $f:literal, $anchor:ident, $mk:ident, $doc:literal) => {
        #[doc = $doc]
        #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
        #[test]
        fn $name() {
            $anchor(
                &split_run($mk($tag, $spin, $f, true)),
                &$mk(concat!($tag, "-sib"), $spin, $f, true),
            );
        }
    };
}

split_anchor!(
    gamma_rks_scan_split_force_equals_the_library_bit_for_bit,
    "g-rks-scan-split-f",
    Spin::Rks,
    "SCAN",
    force_anchor_mgga,
    force_run,
    "Gamma RKS SCAN force on the split RS-GDF J; sibling: the unsplit RS-GDF J."
);
split_anchor!(
    gamma_uks_scan_split_force_equals_the_library_bit_for_bit,
    "g-uks-scan-split-f",
    Spin::Uks,
    "SCAN",
    force_anchor_mgga,
    force_run,
    "Gamma UKS SCAN force on the split RS-GDF J; sibling: the unsplit RS-GDF J."
);
split_anchor!(
    gamma_roks_tpss_split_stress_equals_the_library_bit_for_bit,
    "g-roks-tpss-split-s",
    Spin::Roks,
    "TPSS",
    stress_anchor_mgga,
    stress_run,
    "Gamma ROKS TPSS stress on the split RS-GDF J; sibling: the unsplit RS-GDF J."
);
split_anchor!(
    gamma_uks_scan_split_stress_equals_the_library_bit_for_bit,
    "g-uks-scan-split-s",
    Spin::Uks,
    "SCAN",
    stress_anchor_mgga,
    stress_run,
    "Gamma UKS SCAN stress on the split RS-GDF J; sibling: the unsplit RS-GDF J."
);

split_anchor!(
    gamma_rks_scan0_split_force_equals_the_library_bit_for_bit,
    "g-rks-scan0-split-f",
    Spin::Rks,
    "SCAN0",
    force_anchor_mgga,
    force_run,
    "Gamma RKS SCAN0 force on the split RS-GDF J (#731); sibling: the unsplit RS-GDF J."
);
split_anchor!(
    gamma_rks_scan0_split_stress_equals_the_library_bit_for_bit,
    "g-rks-scan0-split-s",
    Spin::Rks,
    "SCAN0",
    stress_anchor_mgga,
    stress_run,
    "Gamma RKS SCAN0 stress on the split RS-GDF J (#731); sibling: the unsplit RS-GDF J."
);

/// What stays refused, by name, through the CLI before any integral: the
/// open-shell LC-TMLYP meta-GGA on RS-GDF (its energy is dense-AFT only),
/// a raw TPSS component name (open shell and RS-GDF closed shell), M06-2X, and
/// a range-separated meta-GGA with a range split.
#[test]
fn the_meta_gga_derivatives_that_stay_refused() {
    // At the Gamma point M06-2X (a closed-shell ENERGY since #731) keeps the
    // functional refusal, and the range-separated meta-GGA with a split has no
    // anchor (the split gate names the route).
    let e = refused(&Run {
        kpoints: false,
        rsgdf: true,
        ..Run::new("r-rks-m062x-gdf-f", Spin::Rks, "M06-2X", "optimize")
    });
    assert!(
        e.contains("M06-2X") && e.contains("gradient and stress cover the pure SCAN / r2SCAN"),
        "M06-2X: {e}"
    );
    let e = refused(&Run {
        kpoints: false,
        rsgdf: true,
        range_split: true,
        ..Run::new(
            "r-rks-lctm-split-f",
            Spin::Rks,
            "HYB_MGGA_XC_LC_TMLYP",
            "optimize",
        )
    });
    assert!(
        e.contains("range_split with a force or stress is not supported on the Gamma-point RKS")
            && e.contains("meta-GGA"),
        "split LC-TMLYP: {e}"
    );
    for (tag, spin, task) in [
        ("r-uks-lc-gdf-f", Spin::Uks, "optimize"),
        ("r-roks-lc-gdf-s", Spin::Roks, "stress"),
    ] {
        let e = refused(&Run {
            kpoints: false,
            rsgdf: true,
            ..Run::new(tag, spin, "HYB_MGGA_XC_LC_TMLYP", task)
        });
        assert!(
            e.contains("meta-GGA energy is validated on the dense-AFT J/K only"),
            "{tag}: {e}"
        );
    }
    for (tag, spin, rsgdf, task, want) in [
        (
            "r-uks-rawtpss-f",
            Spin::Uks,
            false,
            "optimize",
            "MGGA_X_TPSS: unsupported at the Gamma-point UKS",
        ),
        (
            "r-roks-rawtpss-s",
            Spin::Roks,
            false,
            "stress",
            "MGGA_X_TPSS: unsupported at the Gamma-point ROKS",
        ),
        (
            "r-rks-rawtpss-gdf-f",
            Spin::Rks,
            true,
            "optimize",
            "MGGA_X_TPSS",
        ),
    ] {
        let e = refused(&Run {
            kpoints: false,
            rsgdf,
            ..Run::new(tag, spin, "MGGA_X_TPSS", task)
        });
        assert!(e.contains(want), "{tag}: {e}");
    }
}
