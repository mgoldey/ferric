//! Open-shell periodic TPSSh (`HYB_MGGA_XC_TPSSH`, a = 0.10) and LC-TMLYP
//! (`HYB_MGGA_XC_LC_TMLYP`, omega 0.28, `c_sr = 0`, `c_lr = 1`) ENERGIES:
//! Gamma UKS / ROKS and k-point UKS / ROKS, issue #492 ("energies first").
//!
//! Why SCAN0 ran open shell and these did not: the gates
//! (`is_validated_open_mgga_energy`, the k-point range-separated meta-GGA
//! refusal in `kuks::resolve_open_shell_k_functional`) were an allowlist that
//! only SCAN0 had earned by a PySCF pin; nothing structural was missing. The
//! exact exchange is the unchanged open-shell K (`a K[D_sigma]` for TPSSh, the
//! attenuated K of the open-shell range-separated GGA hybrids for LC-TMLYP,
//! `K_sigma = K[D_sigma]` scaled by 1) and the semilocal part is the polarized
//! per-spin tau path of TPSS (validated, `pbc_kopen_tpss.rs`). This file adds
//! the missing anchors and lifts the two gates:
//!
//! * PySCF 2.15.1 `pbc.dft.UKS` / `ROKS` at Gamma and `KUKS` / `KROKS` on the
//!   gamma-centred 1x1x2 mesh (and 1x1x1 for LC-TMLYP), H3 doublet in the
//!   a = 4 Bohr cube, 61^3 AFTDF
//!   (`scripts/gen_pyscf_open_tpssh_lctmlyp_refs.py`), bar 1e-9;
//! * Gamma == the independent 1x1x1 k-point UKS / ROKS (two AO and tau
//!   constructions; for LC-TMLYP two attenuated-K implementations);
//! * a singlet UKS / ROKS equals RKS (blind to spin-channel tau errors by
//!   construction: necessary, not sufficient);
//! * the RS-GDF J/K at the exact-aux limit equals the dense-AFT energy (k-point
//!   UKS), so neither hybrid is dense-only at the k-point;
//! * siblings that MUST differ: the pure parent (TPSS) and another
//!   range-separated functional (CAM-B3LYP).
//!
//! The derivatives are validated since #731 (`derivatives_are_admitted_open_shell_and_the_rest_stay_refused`).

mod common;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod kgdf;
#[path = "gamma_open_mgga_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::{
    gamma_rks, gamma_rks_rsh_on_grid, gamma_uks, gamma_uks_rsh_on_grid, GammaRksConfig,
    GammaUksConfig, PeriodicGrid,
};
use ferric_pbc::gamma_rsh::GammaRshExchange;
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdense_aft::KDenseAftConfig;
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kroks::{solve_kroks_on_grid, KRoksConfig};
use ferric_pbc::kuks::{solve_kuks_on_grid, KUksConfig};
use ferric_pbc::rohf::{gamma_roks, GammaRoksConfig};
use ferric_pbc::rsh::resolve_periodic_functional_rsh;
use support::*;

const TPSSH: &str = "TPSSh";
const LC: &str = "HYB_MGGA_XC_LC_TMLYP";
const PIN_BAR: f64 = 1e-9;

fn pin(key: &str) -> f64 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/pbc_h3_sto3g_open_tpssh_lctmlyp.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect(path)).unwrap();
    assert_eq!(doc["pyscf_version"], "2.15.1");
    doc["rows"][key]["e_tot"]
        .as_f64()
        .unwrap_or_else(|| panic!("row {key}"))
}

fn key_of(f: &str) -> &'static str {
    if f == TPSSH {
        "TPSSh"
    } else {
        "LC_TMLYP"
    }
}

/// The Gamma exchange of a range-separated functional on the dense-AFT cell.
fn rsh_ex(su: &Setup, f: &str) -> GammaRshExchange {
    let rsh = resolve_periodic_functional_rsh(f).unwrap().2.unwrap();
    GammaRshExchange::build_dense(
        &su.cell,
        &su.prep,
        &su.hc.s,
        ExxDiv::Ewald,
        &KDenseAftConfig::default(),
        rsh,
    )
    .unwrap()
}

/// `(E_tot, E_xc)` of the Gamma UKS / ROKS of `f` on `grid`.
fn gamma_run(
    su: &Setup,
    route: &str,
    f: &str,
    grid: &PeriodicGrid,
    size: (usize, usize),
) -> (f64, f64) {
    let rsh = resolve_periodic_functional_rsh(f).unwrap().2.is_some();
    let scfg = grid_cfg(size.0, size.1);
    match (route, rsh) {
        ("UKS", false) => {
            let r = gamma_uks(&su.cell, &su.prep, &su.hc, ints(su), &uks_cfg(f, scfg)).unwrap();
            (r.scf.energy, r.e_xc)
        }
        ("ROKS", false) => {
            let r = gamma_roks(&su.cell, &su.prep, &su.hc, ints(su), &roks_cfg(f, scfg)).unwrap();
            (r.scf.energy, r.e_xc)
        }
        ("UKS", true) => {
            let mut cfg = GammaUksConfig::new(f);
            cfg.scf.energy_conv = 1e-12;
            let r = gamma_uks_rsh_on_grid(
                &su.cell,
                &su.prep,
                &su.hc,
                ints(su),
                &rsh_ex(su, f),
                grid,
                &cfg,
            )
            .unwrap();
            (r.scf.energy, r.e_xc)
        }
        _ => {
            let mut cfg = GammaRoksConfig::new(f);
            cfg.scf.energy_conv = 1e-12;
            let r = ferric_pbc::rohf::gamma_roks_rsh_on_grid(
                &su.cell,
                &su.prep,
                &su.hc,
                ints(su),
                &rsh_ex(su, f),
                grid,
                &cfg,
            )
            .unwrap();
            (r.scf.energy, r.e_xc)
        }
    }
}

fn gamma_pin(route: &str, f: &str) {
    let su = setup(h3_doublet());
    let grid = PeriodicGrid::uniform(&su.cell, [61; 3]).unwrap();
    let e_ref = pin(&format!("Gamma {route} {}", key_of(f)));
    let (e, _) = if resolve_periodic_functional_rsh(f).unwrap().2.is_some() {
        gamma_run(&su, route, f, &grid, (61, 61))
    } else {
        // The global hybrids take the uniform grid through the XC builder.
        let mut xc = open_xc(&su, &grid, f, None);
        run_route(route, &su, &mut xc, f).unwrap()
    };
    eprintln!(
        "H3 Gamma {route} {f}: {e:.12} PySCF {e_ref:.12} dE {:.2e}",
        e - e_ref
    );
    assert!((e - e_ref).abs() < PIN_BAR, "{route} {f}: {e} vs {e_ref}");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_uks_tpssh_matches_pinned_pyscf() {
    gamma_pin("UKS", TPSSH);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_tpssh_matches_pinned_pyscf() {
    gamma_pin("ROKS", TPSSH);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_uks_lc_tmlyp_matches_pinned_pyscf() {
    gamma_pin("UKS", LC);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_lc_tmlyp_matches_pinned_pyscf() {
    gamma_pin("ROKS", LC);
}

/// k-point UKS / ROKS on a gamma-centred mesh against PySCF `KUKS` / `KROKS` (`mf.nelec = (2 N_k, N_k)`), with
/// the siblings that must differ: the pure parent (TPSS) and CAM-B3LYP.
fn kpoint_pin(f: &str, n: [usize; 3]) {
    let key = format!("K{}{}{}", n[0], n[1], n[2]);
    let su = setup(h3_doublet());
    let grid = PeriodicGrid::uniform(&su.cell, [61; 3]).unwrap();
    let mesh = KPointMesh::gamma_centred(&su.cell, n).unwrap();
    let ku = |name: &str| {
        let mut cfg = KUksConfig::new(&su.cell, ExxDiv::Ewald, name);
        cfg.kuhf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
        cfg.kuhf.scf.energy_conv = 1e-12;
        cfg.kuhf.scf.grad_conv = 1e-9;
        solve_kuks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &cfg)
            .unwrap()
            .scf
            .energy
    };
    let kr = |name: &str| {
        let mut cfg = KRoksConfig::new(&su.cell, ExxDiv::Ewald, name);
        cfg.rohf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
        cfg.rohf.scf.energy_conv = 1e-12;
        cfg.rohf.scf.grad_conv = 1e-9;
        solve_kroks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &cfg)
            .unwrap()
            .scf
            .energy
    };
    let sib = if f == TPSSH {
        "TPSS"
    } else {
        "HYB_GGA_XC_CAM_B3LYP"
    };
    for (route, e, s) in [("UKS", ku(f), ku(sib)), ("ROKS", kr(f), kr(sib))] {
        let e_ref = pin(&format!("{key} {route} {}", key_of(f)));
        eprintln!(
            "H3 {key} {route} {f}: {e:.12} PySCF {e_ref:.12} dE {:.2e} (sibling {sib} {s:.6})",
            e - e_ref
        );
        assert!((e - e_ref).abs() < PIN_BAR, "{route} {f}: {e} vs {e_ref}");
        assert!((e - s).abs() > 1e-3, "{route} {f} vs {sib}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_tpssh_open_shell_matches_pinned_pyscf() {
    kpoint_pin(TPSSH, [1, 1, 2]);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_lc_tmlyp_one_point_mesh_matches_pinned_pyscf() {
    kpoint_pin(LC, [1, 1, 1]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_lc_tmlyp_open_shell_matches_pinned_pyscf() {
    kpoint_pin(LC, [1, 1, 2]);
}

/// Gamma doublet UKS / ROKS equal the 1x1x1 k-point UKS / ROKS on the same
/// atom-centred grid (bar 1e-10 for TPSSh; 1e-9 for LC-TMLYP, whose Gamma K
/// and k-point K are two attenuated-K constructions).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_doublet_is_one_point_k() {
    let su = setup(h3_doublet());
    let gcfg = grid_cfg(40, 110);
    let grid = PeriodicGrid::build(&su.cell, &gcfg).unwrap();
    let mesh = KPointMesh::gamma_centred(&su.cell, [1, 1, 1]).unwrap();
    for f in [TPSSH, LC] {
        let tol = if f == TPSSH { 1e-10 } else { 1e-9 };
        let mut kcfg = KUksConfig::new(&su.cell, ExxDiv::Ewald, f);
        kcfg.kuhf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
        kcfg.kuhf.scf.energy_conv = 1e-12;
        kcfg.kuhf.scf.grad_conv = 1e-9;
        let k = solve_kuks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &kcfg).unwrap();
        let (eg, xg) = gamma_run(&su, "UKS", f, &grid, (40, 110));
        eprintln!(
            "H3 UKS {f}: dE {:.2e} dE_xc {:.2e}",
            eg - k.scf.energy,
            xg - k.e_xc
        );
        assert!(
            (eg - k.scf.energy).abs() < tol && (xg - k.e_xc).abs() < tol,
            "UKS {f}"
        );
        let mut rcfg = KRoksConfig::new(&su.cell, ExxDiv::Ewald, f);
        rcfg.rohf.hcore = PeriodicHcoreConfig::with_omega(OMEGA);
        rcfg.rohf.scf.energy_conv = 1e-12;
        rcfg.rohf.scf.grad_conv = 1e-9;
        let ko = solve_kroks_on_grid(&su.cell, &su.prep, None, &mesh, &grid, &rcfg).unwrap();
        let (eg, xg) = gamma_run(&su, "ROKS", f, &grid, (40, 110));
        eprintln!(
            "H3 ROKS {f}: dE {:.2e} dE_xc {:.2e}",
            eg - ko.scf.energy,
            xg - ko.e_xc
        );
        assert!(
            (eg - ko.scf.energy).abs() < tol && (xg - ko.e_xc).abs() < tol,
            "ROKS {f}"
        );
    }
}

/// A singlet Gamma UKS and ROKS equal Gamma RKS (necessary, not sufficient:
/// `tau_a == tau_b` there).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_uks_and_roks_are_rks() {
    let su = setup(triclinic_cell());
    let grid = PeriodicGrid::build(&su.cell, &grid_cfg(30, 110)).unwrap();
    for f in [TPSSH, LC] {
        let rsh = resolve_periodic_functional_rsh(f).unwrap().2.is_some();
        let mut rcfg = GammaRksConfig::new(f);
        rcfg.scf.energy_conv = 1e-12;
        let r = if rsh {
            gamma_rks_rsh_on_grid(
                &su.cell,
                &su.prep,
                &su.hc,
                ints(&su),
                &rsh_ex(&su, f),
                &grid,
                &rcfg,
            )
            .unwrap()
        } else {
            rcfg.grid = grid_cfg(30, 110);
            gamma_rks(&su.cell, &su.prep, &su.hc, ints(&su), &rcfg).unwrap()
        };
        let (eu, xu) = gamma_run(&su, "UKS", f, &grid, (30, 110));
        let (eo, xo) = gamma_run(&su, "ROKS", f, &grid, (30, 110));
        eprintln!(
            "H4 tri {f}: E_rks {:.12} dE_uks {:.2e} dE_roks {:.2e}",
            r.scf.energy,
            eu - r.scf.energy,
            eo - r.scf.energy
        );
        assert!(
            (eu - r.scf.energy).abs() < 1e-10 && (eo - r.scf.energy).abs() < 1e-10,
            "{f}"
        );
        assert!(
            (xu - r.e_xc).abs() < 1e-10 && (xo - r.e_xc).abs() < 1e-10,
            "{f} e_xc"
        );
    }
}

/// The open-shell force and stress of these functionals are validated since
/// #731 (`pbc_kopen_hybrid_mgga_derivs.rs`, `pbc_gamma_open_hybrid_mgga_derivs.rs`),
/// so the library gates the bindings call ADMIT them: TPSSh on either J/K,
/// LC-TMLYP open shell on either J/K at a k-mesh and on the dense-AFT J/K at the
/// Gamma point; closed-shell LC-TMLYP too (#731). What stays refused: the other
/// range-separated meta-GGAs (VV10, raw names).
#[test]
fn derivatives_are_admitted_open_shell_and_the_rest_stay_refused() {
    use ferric_pbc::dft::{check_gamma_roks_request, check_gamma_uks_request};
    use ferric_pbc::kxcgrad::{check_deriv_functional, Deriv, DerivSpin};
    for f in [TPSSH, LC] {
        check_gamma_uks_request(f, &[]).expect(f);
        check_gamma_roks_request(f, &[]).expect(f);
        for d in [Deriv::Force, Deriv::Stress] {
            check_gamma_uks_request(f, &[d]).unwrap_or_else(|e| panic!("{f} uks {d:?}: {e}"));
            check_gamma_roks_request(f, &[d]).unwrap_or_else(|e| panic!("{f} roks {d:?}: {e}"));
        }
        for spin in [DerivSpin::Unrestricted, DerivSpin::RestrictedOpen] {
            for rsgdf in [false, true] {
                check_deriv_functional(spin, rsgdf, f)
                    .unwrap_or_else(|e| panic!("{f} {spin:?} rsgdf={rsgdf}: {e}"));
            }
        }
    }
    // Closed-shell LC-TMLYP passes too (#731, anchored in `pbc_krsh_mgga_derivs.rs`).
    for rsgdf in [false, true] {
        check_deriv_functional(DerivSpin::Restricted, rsgdf, LC)
            .unwrap_or_else(|e| panic!("closed-shell LC-TMLYP rsgdf={rsgdf}: {e}"));
    }
    for f in ["wB97M-V", "HYB_MGGA_XC_GAS22", "HYB_MGGA_X_M11"] {
        assert!(check_gamma_uks_request(f, &[]).is_err(), "{f}");
        assert!(
            ferric_pbc::kuks::resolve_kuks_functional(f).is_err(),
            "{f} k-point"
        );
    }
}

/// With the exact pair-midpoint aux the k-point UKS RS-GDF energy equals the
/// dense-AFT one (the anchor of `pbc_kuks_mgga_rsgdf.rs`, here for the two new
/// hybrids): the global `a K` (TPSSh) and the attenuated K (LC-TMLYP) on the
/// RS-GDF J/K are the dense ones. Negative control: an incomplete aux (the
/// on-site class only) must miss by far more than the bar.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rsgdf_equals_dense_in_the_trivial_aux_limit() {
    use ferric_pbc::kxcgrad::KXcGrid;
    let cell = kgdf::cube_cell(&kgdf::H3, 2);
    let bs = single_s_h(kgdf::ANCHOR_ALPHA);
    let full = kgdf::midpoint_aux(&cell, true);
    let partial = kgdf::midpoint_aux(&cell, false);
    let grid = KXcGrid::Uniform([kgdf::PIN_GRID; 3]);
    let run = |aux, f| {
        kgdf::kuks(
            &cell,
            &kgdf::Run {
                bs: &bs,
                aux,
                n: [1, 1, 1],
                f,
                grid: &grid,
                mutation: None,
            },
        )
    };
    for f in [TPSSH, LC] {
        let d = run(None, f);
        let g = run(Some(&full), f);
        let p = run(Some(&partial), f);
        eprintln!(
            "{f}: E_dense {:.12} dE(full aux) {:.2e} dE_xc {:.2e}; incomplete aux dE {:.2e}",
            d.scf.energy,
            g.scf.energy - d.scf.energy,
            g.e_xc - d.e_xc,
            p.scf.energy - d.scf.energy
        );
        assert!((g.scf.energy - d.scf.energy).abs() < 1e-10, "{f}");
        assert!((g.e_xc - d.e_xc).abs() < 1e-10, "{f} e_xc");
        assert!(
            (p.scf.energy - d.scf.energy).abs() > 1e-5,
            "{f}: incomplete aux"
        );
    }
}
