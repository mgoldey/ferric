//! Weekly validation of the k-point open-shell meta-GGA force and stress added
//! for issue #492: UKS and ROKS TPSS on the dense-AFT and RS-GDF J/K, and ROKS
//! SCAN / r2SCAN on the RS-GDF J/K. Every test here is `#[ignore]`d (each is
//! tens of fresh SCFs). Per commit, `pbc_kopen_tpss.rs` and
//! `pbc_kroks_mgga_rsgdf.rs` run the PySCF pins, the singlet == RKS anchors and
//! one force and one strain component against FD on the 1x1x1 mesh.
//!
//! System: the H3 doublet (N_alpha = 2, N_beta = 1) in the a = 4 cube, STO-3G
//! H, even-tempered s + p aux, RS-GDF `omega = 0.8`, hcore `omega = 0.8`,
//! gamma-centred 1x1x3 (complex Bloch AOs). Force on the atom grid (20, 50)
//! with neighbour cutoff 14, stress on the uniform 24^3 grid. Oracle: the
//! central FD of the converged SCF energy, every component, with the spin /
//! tau / Pulay defects required to miss it.
//!
//! MEASURED: the eprintln table of each test (see the PR body).

mod common;
#[path = "kroks_gdf_support/mod.rs"]
mod ro;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use ferric_pbc::kxcgrad::KXcGrid;
use ro::*;
use support::*;

const FORCE_H: f64 = 1e-4;
const FD_BAR: f64 = 1e-7;
const STRESS_FD_BAR: f64 = 5e-7;
const MUTANT_BAR: f64 = 1e-5;

fn all_atoms(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|a| (0..3).map(move |x| (a, x))).collect()
}

fn uks_case(f: &str, jk: Jk) {
    let comps = all_atoms(H3.len());
    let fx = fixture(h_cell(&H3), [1, 1, 3], f, jk, atom_grid());
    assert!(spin_asymmetry(&fx) > 0.1, "{f}: not polarized");
    let fd = fd_scf_force(&fx, &h_cell, &H3, FORCE_H, &comps);
    let g = force(&fx, None, None);
    let ok = force_miss(&g.grad, &fd, &comps);
    eprintln!("UKS {f} {jk:?} force, all 9: |analytic - FD| {ok:.2e}");
    assert!(ok < FD_BAR, "{f} {jk:?}: {ok:e}");
    for (name, xm, sm) in force_mutants() {
        let bad = try_force(&fx, xm, sm)
            .map(|g| force_miss(&g.grad, &fd, &comps))
            .unwrap_or(f64::INFINITY);
        eprintln!("  UKS {f} {jk:?} force {name}: FD miss {bad:.2e}");
        assert!(bad > MUTANT_BAR, "{f} {name}: {bad:e}");
    }
    let fx = fixture(h_cell(&H3), [1, 1, 3], f, jk, KXcGrid::Uniform([24; 3]));
    let fd = fd_scf_stress(&fx, 1e-4, &ALL9);
    let ok = stress_miss(&stress(&fx, None, None).de_deps, &fd, &ALL9);
    eprintln!("UKS {f} {jk:?} stress, all 9: |analytic - FD| {ok:.2e}");
    assert!(ok < STRESS_FD_BAR, "{f} {jk:?}: {ok:e}");
    for (name, xm, sm) in stress_mutants() {
        let bad = try_stress(&fx, xm, sm)
            .map(|s| stress_miss(&s.de_deps, &fd, &ALL9))
            .unwrap_or(f64::INFINITY);
        eprintln!("  UKS {f} {jk:?} stress {name}: FD miss {bad:.2e}");
        assert!(bad > MUTANT_BAR, "{f} {name}: {bad:e}");
    }
}

fn roks_case(f: &str, jk: Jk) {
    let comps = all_atoms(H3.len());
    let fx = rfixture(h_cell(&H3), [1, 1, 3], f, jk, atom_grid());
    assert!(rspin_asymmetry(&fx) > 0.1, "{f}: not polarized");
    let fd = fd_roks_scf_force(&fx, &h_cell, &H3, FORCE_H, &comps);
    let g = rforce(&fx, None, None);
    let ok = force_miss(&g.grad, &fd, &comps);
    eprintln!("ROKS {f} {jk:?} force, all 9: |analytic - FD| {ok:.2e}");
    assert!(ok < FD_BAR, "{f} {jk:?}: {ok:e}");
    for (name, xm, sm) in force_mutants() {
        let bad = try_rforce(&fx, xm, sm)
            .map(|g| force_miss(&g.grad, &fd, &comps))
            .unwrap_or(f64::INFINITY);
        eprintln!("  ROKS {f} {jk:?} force {name}: FD miss {bad:.2e}");
        assert!(bad > MUTANT_BAR, "{f} {name}: {bad:e}");
    }
    let fx = rfixture(h_cell(&H3), [1, 1, 3], f, jk, KXcGrid::Uniform([24; 3]));
    let fd = fd_roks_scf_stress(&fx, 1e-4, &ALL9);
    let ok = stress_miss(&rstress(&fx, None, None).de_deps, &fd, &ALL9);
    eprintln!("ROKS {f} {jk:?} stress, all 9: |analytic - FD| {ok:.2e}");
    assert!(ok < STRESS_FD_BAR, "{f} {jk:?}: {ok:e}");
    for (name, xm, sm) in stress_mutants() {
        let bad = try_rstress(&fx, xm, sm)
            .map(|s| stress_miss(&s.de_deps, &fd, &ALL9))
            .unwrap_or(f64::INFINITY);
        eprintln!("  ROKS {f} {jk:?} stress {name}: FD miss {bad:.2e}");
        assert!(bad > MUTANT_BAR, "{f} {name}: {bad:e}");
    }
}

#[test]
#[ignore = "validation: k-UKS TPSS force + stress vs FD, dense-AFT, all components (72 SCFs) + defects"]
fn uks_tpss_dense_matches_fd_all_components() {
    uks_case("TPSS", Jk::Dense);
}

#[test]
#[ignore = "validation: k-UKS TPSS force + stress vs FD, RS-GDF, all components (72 SCFs) + defects"]
fn uks_tpss_rsgdf_matches_fd_all_components() {
    uks_case("TPSS", Jk::Gdf);
}

#[test]
#[ignore = "validation: k-ROKS TPSS force + stress vs FD, dense-AFT, all components (72 SCFs) + defects"]
fn roks_tpss_dense_matches_fd_all_components() {
    roks_case("TPSS", Jk::Dense);
}

#[test]
#[ignore = "validation: k-ROKS TPSS force + stress vs FD, RS-GDF, all components (72 SCFs) + defects"]
fn roks_tpss_rsgdf_matches_fd_all_components() {
    roks_case("TPSS", Jk::Gdf);
}

#[test]
#[ignore = "validation: k-ROKS SCAN force + stress vs FD, RS-GDF, all components (72 SCFs) + defects"]
fn roks_scan_rsgdf_matches_fd_all_components() {
    roks_case("SCAN", Jk::Gdf);
}

#[test]
#[ignore = "validation: k-ROKS r2SCAN force + stress vs FD, RS-GDF, all components (72 SCFs) + defects"]
fn roks_r2scan_rsgdf_matches_fd_all_components() {
    roks_case("R2SCAN", Jk::Gdf);
}

/// Closed-shell TPSS on the RS-GDF J/K (the singlet UKS == RKS anchor in
/// `pbc_kopen_tpss.rs` ties it to the polarized FD rows above; this is its own
/// FD): all nine force and strain components of the H2 singlet.
#[test]
#[ignore = "validation: k-RKS TPSS force + stress vs FD on RS-GDF, H2 1x1x3, all components"]
fn rks_tpss_rsgdf_matches_fd_all_components() {
    // The singlet UKS fixture's RKS twin is the closed-shell derivative.
    let comps = all_atoms(H2.len());
    let fx = fixture(h_cell(&H2), [1, 1, 3], "TPSS", Jk::Gdf, atom_grid());
    let (_e, rg, _rs) = rks_twin(&fx);
    // FD of the closed-shell SCF energy: the singlet UKS SCF is the same state
    // (asserted equal by the anchor), so its FD is the RKS FD.
    let fd = fd_scf_force(&fx, &h_cell, &H2, FORCE_H, &comps);
    let ok = force_miss(&rg.grad, &fd, &comps);
    eprintln!("RKS TPSS RS-GDF force, all 6: |analytic - FD| {ok:.2e}");
    assert!(ok < FD_BAR, "{ok:e}");
    let fx = fixture(
        h_cell(&H2),
        [1, 1, 3],
        "TPSS",
        Jk::Gdf,
        KXcGrid::Uniform([24; 3]),
    );
    let (_e, _rg, rs) = rks_twin(&fx);
    let fd = fd_scf_stress(&fx, 1e-4, &ALL9);
    let ok = stress_miss(&rs.de_deps, &fd, &ALL9);
    eprintln!("RKS TPSS RS-GDF stress, all 9: |analytic - FD| {ok:.2e}");
    assert!(ok < STRESS_FD_BAR, "{ok:e}");
}
