//! Open-shell periodic global hybrid meta-GGA ENERGY: SCAN0 (Gamma UKS / ROKS
//! and the k-point UKS / ROKS), issue #492.
//!
//! Wiring only, like the closed-shell `pbc_mgga_hybrid.rs`: the hybrid gate in
//! `resolve_periodic_functional_mgga` is lifted for SCAN0 and the open-shell
//! meta-GGA allowlist (`is_validated_open_mgga_energy`) gains it. The exact
//! exchange is the unchanged open-shell hybrid K (`a * K[D_sigma]`), the
//! semilocal part is SCAN's spin-resolved tau path
//! (`PeriodicXc::eval_polarized`), validated for SCAN / r2SCAN in
//! `pbc_gamma_open_mgga.rs`. TPSSh needs TPSS's polarized tau (unvalidated)
//! and stays refused open-shell (`tpssh_open_shell_and_hybrid_derivatives_refuse`).
//!
//! Anchors: PySCF `pbc.dft.UKS` / `ROKS` (H3 doublet, 61^3, bar 1e-9,
//! `scripts/gen_pyscf_gamma_open_mgga_hybrid_refs.py`); Gamma == the 1x1x1
//! k-point UKS / ROKS (independent AO and tau constructions); a singlet UKS /
//! ROKS equals RKS; `V_sigma = dE_xc/dD_sigma` for the hybrid's semilocal part.
//! The pure SCAN is the sibling that must differ.

mod common;
#[path = "gamma_open_mgga_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::{gamma_rks, gamma_uks, GammaRksConfig, PeriodicGrid};
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kuks::{solve_kuks_on_grid, KUksConfig};
use ferric_pbc::rohf::gamma_roks;
use support::*;

fn hybrid_pin(route: &str) -> f64 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/pbc_h3_sto3g_gamma_open_mgga_hybrid.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect(path)).unwrap();
    doc["rows"][format!("{route} SCAN0")]["e_tot"]
        .as_f64()
        .unwrap_or_else(|| panic!("row {route}"))
}

fn pin(route: &str) {
    let su = setup(h3_doublet());
    let grid = PeriodicGrid::uniform(&su.cell, [61; 3]).unwrap();
    let e_ref = hybrid_pin(route);
    let (e, _) = run_route(route, &su, &mut open_xc(&su, &grid, "SCAN0", None), "SCAN0").unwrap();
    eprintln!(
        "H3 {route} SCAN0: {e:.12} PySCF {e_ref:.12} dE {:.2e}",
        e - e_ref
    );
    assert!((e - e_ref).abs() < 1e-9, "{route}: {e} vs {e_ref}");
    // Sibling: the pure parent is far from the hybrid's pin.
    let (p, _) = run_route(route, &su, &mut open_xc(&su, &grid, "SCAN", None), "SCAN").unwrap();
    assert!((e - p).abs() > 1e-3, "{route}: SCAN0 vs SCAN");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn h3_gamma_uks_scan0_matches_pinned_pyscf() {
    pin("UKS");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn h3_gamma_roks_scan0_matches_pinned_pyscf() {
    pin("ROKS");
}

/// The polarized H3 doublet SCAN0 Gamma UKS and ROKS equal the k-point UKS /
/// ROKS on a 1x1x1 mesh on the same atom-centred grid (bar 1e-10).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn scan0_gamma_doublet_is_one_point_k() {
    use ferric_pbc::kroks::{solve_kroks_on_grid, KRoksConfig};
    let su = setup(h3_doublet());
    let gcfg = grid_cfg(40, 110);
    let grid = PeriodicGrid::build(&su.cell, &gcfg).unwrap();
    let mesh = KPointMesh::gamma_centred(&su.cell, [1, 1, 1]).unwrap();
    let f = "SCAN0";
    let g = gamma_uks(
        &su.cell,
        &su.prep,
        &su.hc,
        ints(&su),
        &uks_cfg(f, gcfg.clone()),
    )
    .unwrap();
    let mut kcfg = KUksConfig::new(&su.cell, ExxDiv::Ewald, f);
    kcfg.kuhf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
    kcfg.kuhf.scf.energy_conv = 1e-12;
    kcfg.kuhf.scf.grad_conv = 1e-9;
    let k = solve_kuks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &kcfg).unwrap();
    let (de, dxc) = (g.scf.energy - k.scf.energy, g.e_xc - k.e_xc);
    eprintln!("H3 UKS {f}: dE {de:.2e} dE_xc {dxc:.2e} <S2> {:.6}", g.s2);
    assert!(de.abs() < 1e-10 && dxc.abs() < 1e-10, "UKS {f}");
    assert!(g.s2 > 0.7, "not a singlet in disguise: {}", g.s2);
    // The exact exchange is present: SCAN0 != SCAN by far more than the bar.
    let s = gamma_uks(
        &su.cell,
        &su.prep,
        &su.hc,
        ints(&su),
        &uks_cfg("SCAN", gcfg.clone()),
    )
    .unwrap();
    assert!((g.scf.energy - s.scf.energy).abs() > 1e-3, "SCAN0 vs SCAN");

    let go = gamma_roks(&su.cell, &su.prep, &su.hc, ints(&su), &roks_cfg(f, gcfg)).unwrap();
    let mut rcfg = KRoksConfig::new(&su.cell, ExxDiv::Ewald, f);
    rcfg.rohf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
    rcfg.rohf.scf.energy_conv = 1e-12;
    rcfg.rohf.scf.grad_conv = 1e-9;
    let ko = solve_kroks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &rcfg).unwrap();
    let (de, dxc) = (go.scf.energy - ko.scf.energy, go.e_xc - ko.e_xc);
    eprintln!("H3 ROKS {f}: dE {de:.2e} dE_xc {dxc:.2e}");
    assert!(de.abs() < 1e-10 && dxc.abs() < 1e-10, "ROKS {f}");
}

/// A singlet Gamma UKS and ROKS SCAN0 equal Gamma RKS (blind to spin-channel
/// tau errors by construction: necessary, not sufficient).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_scan0_uks_and_roks_are_rks() {
    let su = setup(triclinic_cell());
    let gcfg = grid_cfg(30, 110);
    let f = "SCAN0";
    let mut rcfg = GammaRksConfig::new(f);
    rcfg.grid = gcfg.clone();
    rcfg.scf.energy_conv = 1e-12;
    let r = gamma_rks(&su.cell, &su.prep, &su.hc, ints(&su), &rcfg).unwrap();
    let u = gamma_uks(
        &su.cell,
        &su.prep,
        &su.hc,
        ints(&su),
        &uks_cfg(f, gcfg.clone()),
    )
    .unwrap();
    let o = gamma_roks(&su.cell, &su.prep, &su.hc, ints(&su), &roks_cfg(f, gcfg)).unwrap();
    let (du, dro) = (u.scf.energy - r.scf.energy, o.scf.energy - r.scf.energy);
    eprintln!(
        "H4 tri {f}: E_rks {:.12} dE_uks {du:.2e} dE_roks {dro:.2e}",
        r.scf.energy
    );
    assert!(du.abs() < 1e-10 && dro.abs() < 1e-10);
    assert!((u.e_xc - r.e_xc).abs() < 1e-10 && (o.e_xc - r.e_xc).abs() < 1e-10);
    assert!(u.s2.abs() < 1e-8);
}

/// TPSSh stays closed-shell only (TPSS's spin-resolved tau is unvalidated),
/// and an open-shell hybrid meta-GGA's force and stress stay refused on every
/// library gate (the bindings call these).
#[test]
fn tpssh_open_shell_and_hybrid_derivatives_refuse() {
    use ferric_pbc::dft::{check_gamma_roks_request, check_gamma_uks_request};
    use ferric_pbc::kxcgrad::{check_deriv_functional, Deriv, DerivSpin};
    let su = setup(h3_doublet());
    let gcfg = grid_cfg(20, 50);
    let e = gamma_uks(
        &su.cell,
        &su.prep,
        &su.hc,
        ints(&su),
        &uks_cfg("TPSSh", gcfg.clone()),
    )
    .expect_err("TPSSh UKS")
    .to_string();
    assert!(e.contains("only the pure SCAN / r2SCAN"), "UKS TPSSh: {e}");
    let e = gamma_roks(
        &su.cell,
        &su.prep,
        &su.hc,
        ints(&su),
        &roks_cfg("TPSSh", gcfg),
    )
    .expect_err("TPSSh ROKS")
    .to_string();
    assert!(e.contains("only the pure SCAN / r2SCAN"), "ROKS TPSSh: {e}");
    for f in ["SCAN0", "TPSSh"] {
        // Closed shell has the force and stress (pbc_kxcgrad_mgga_hybrid.rs);
        // both open-shell spin states refuse by name.
        check_deriv_functional(DerivSpin::Restricted, false, f).expect(f);
        for spin in [DerivSpin::Unrestricted, DerivSpin::RestrictedOpen] {
            let e = check_deriv_functional(spin, false, f)
                .expect_err(f)
                .to_string();
            assert!(
                e.contains("hybrid meta-GGA force and stress"),
                "{f} {spin:?}: {e}"
            );
        }
        for d in [Deriv::Force, Deriv::Stress] {
            assert!(check_gamma_uks_request(f, &[d]).is_err(), "{f} uks");
            assert!(check_gamma_roks_request(f, &[d]).is_err(), "{f} roks");
        }
    }
    // The energy request is accepted for SCAN0 open shell, refused for TPSSh.
    assert!(check_gamma_uks_request("SCAN0", &[]).is_ok());
    assert!(check_gamma_roks_request("SCAN0", &[]).is_ok());
    assert!(check_gamma_uks_request("TPSSh", &[]).is_err());
    assert!(check_gamma_roks_request("TPSSh", &[]).is_err());
}
