//! Periodic global hybrid meta-GGA ENERGY for the other two hybrid meta-GGAs
//! PySCF 2.15.1 runs periodically, M06-2X (`HYB_MGGA_X_M06_2X` +
//! `MGGA_C_M06_2X`, a = 0.54) and r2SCAN0 (`HYB_MGGA_XC_R2SCAN0`, a = 0.25),
//! closed shell, Gamma point and k-point (mgoldey/ferric#731, "energies
//! first"; SCAN0 / TPSSh are `pbc_mgga_hybrid.rs`).
//!
//! Like SCAN0 / TPSSh the only change under test is a gate: the exact exchange
//! is the unchanged global-hybrid K (`a * K`, `exxdiv` ewald), the semilocal
//! remainder is libxc's own tau-dependent functional through the unchanged
//! `PeriodicXc` / `KPeriodicXc` tau path. The anchors are independent:
//!
//! * PySCF `pbc.dft.KRKS` (1x1x1, 1x1x2) and `pbc.dft.RKS` (Gamma) on the same
//!   cell / basis / grid as the SCAN0 / TPSSh pins, read from
//!   `testdata/reference/pbc_h4_tri_sto3g_mgga_hybrid_more.json` (written by
//!   `scripts/gen_pyscf_pbc_mgga_hybrid_more_refs.py`, which records the PySCF
//!   version, full precision);
//! * the 1x1x1 k-mesh equals the Gamma SCF (complex Bloch AOs vs real
//!   lattice-summed AOs) and the exact-exchange fraction is the libxc one;
//! * a k-mesh equals the explicit supercell;
//! * siblings that must differ: another hybrid meta-GGA (SCAN0) and, for
//!   r2SCAN0, its pure parent r2SCAN.
//!
//! The open-shell energies and every derivative of these two stay refused by
//! name (`pbc_mgga_hybrid_more_refusals`).

mod common;
#[path = "pbc_krks_support/mod.rs"]
mod support;

use support::*;

/// (ferric name, JSON key suffix, libxc exact-exchange fraction).
const FUNCS: [(&str, &str, f64); 2] = [("M06-2X", "M06_2X", 0.54), ("r2SCAN0", "r2SCAN0", 0.25)];

fn pins() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/pbc_h4_tri_sto3g_mgga_hybrid_more.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("reference json")).unwrap();
    assert_eq!(doc["pyscf_version"], "2.15.1");
    doc
}

fn pin(doc: &serde_json::Value, key: &str) -> f64 {
    doc["rows"][key]["e_tot"]
        .as_f64()
        .unwrap_or_else(|| panic!("row {key}"))
}

/// The pure parent or, for M06-2X (no pure parent), another hybrid meta-GGA.
fn sibling(f: &str) -> &'static str {
    match f {
        "M06-2X" => "SCAN0",
        "r2SCAN0" => "r2SCAN",
        _ => unreachable!(),
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_more_krks_and_gamma_match_pinned_pyscf() {
    let doc = pins();
    let cell = triclinic_cell();
    let bs = pyscf_sto3g_h();
    for (f, key, _) in FUNCS {
        for n in [[1, 1, 1], [1, 1, 2]] {
            let e_ref = pin(&doc, &format!("K{}{}{} KRKS {key}", n[0], n[1], n[2]));
            let mesh = KPointMesh::gamma_centred(&cell, n).unwrap();
            let r = krks_uniform(&cell, &bs, &mesh, f, 61);
            eprintln!(
                "H4 tri {f} {n:?}: {:.12} PySCF {e_ref:.12} dE {:.2e}",
                r.scf.energy,
                r.scf.energy - e_ref
            );
            assert!((r.scf.energy - e_ref).abs() < 1e-9, "{f} {n:?}");
            let s = krks_uniform(&cell, &bs, &mesh, sibling(f), 61);
            assert!((r.scf.energy - s.scf.energy).abs() > 1e-3, "{f} vs sibling");
        }
        let grid = PeriodicGrid::uniform(&cell, [61; 3]).unwrap();
        let e_ref = pin(&doc, &format!("Gamma RKS {key}"));
        let e = gamma_rks_on_grid(&cell, &bs, &grid, f);
        eprintln!(
            "H4 tri Gamma {f}: {e:.12} PySCF {e_ref:.12} dE {:.2e}",
            e - e_ref
        );
        assert!((e - e_ref).abs() < 1e-9, "Gamma {f}");
    }
}

/// 1x1x1 k-mesh (complex Bloch AOs) == `gamma_rks` (real lattice-summed AOs)
/// on the same atom-centred grid, and the exact-exchange fraction is the libxc
/// one (so the hybrid K is scaled by it, not by a default).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_more_one_point_mesh_is_gamma_rks() {
    let cell = triclinic_cell();
    let bs = pyscf_sto3g_h();
    let prep = prep_for(&cell, &bs);
    let hc = periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(OMEGA)).unwrap();
    let eri = DenseAftEri::build(
        &cell,
        &prep,
        &hc.s,
        ExxDiv::None,
        DEFAULT_DENSE_AFT_PRECISION,
        DEFAULT_DENSE_AFT_MAX_BYTES,
    )
    .unwrap();
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 1]).unwrap();
    for (f, _, a) in FUNCS {
        let mut gcfg = GammaRksConfig::new(f);
        gcfg.grid = grid_cfg(50, 110);
        gcfg.scf.energy_conv = 1e-12;
        let g = gamma_rks(&cell, &prep, &hc, GammaUhfIntegrals::DenseAft(&eri), &gcfg).unwrap();
        assert!((g.exact_exchange_fraction - a).abs() < 1e-12, "{f}");
        let mut cfg = krks_cfg(&cell, f, ExxDiv::Ewald);
        cfg.grid = grid_cfg(50, 110);
        let k = solve_krks(&cell, &prep, None, &mesh, &cfg).unwrap();
        eprintln!(
            "{f}: E_k {:.12} E_gamma {:.12} dE {:.2e}; E_xc dE {:.2e}",
            k.scf.energy,
            g.scf.energy,
            k.scf.energy - g.scf.energy,
            k.e_xc - g.e_xc
        );
        assert!((k.scf.energy - g.scf.energy).abs() < 1e-8, "{f}");
        assert!((k.e_xc - g.e_xc).abs() < 1e-8, "{f} E_xc");
    }
}

/// k-mesh == supercell / N (the hybrid K couples the k's).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_more_k_mesh_is_the_supercell() {
    let cell = h2_cell(4.0);
    let bs = pyscf_sto3g_h();
    for (f, n) in [("M06-2X", [1, 1, 2]), ("r2SCAN0", [2, 1, 1])] {
        supercell_anchor("H2", &cell, &bs, n, f);
    }
}

/// What stays refused by name, on the library gates the bindings share: the
/// derivatives of both (no force / stress anchor) and their open-shell
/// energies (no open-shell PySCF pin).
#[test]
fn pbc_mgga_hybrid_more_refusals() {
    use ferric_pbc::dft::{check_gamma_rks_request, resolve_gamma_open_shell_functional};
    use ferric_pbc::kxcgrad::{check_deriv_functional, Deriv, DerivSpin};
    for (f, _, _) in FUNCS {
        for spin in [
            DerivSpin::Restricted,
            DerivSpin::Unrestricted,
            DerivSpin::RestrictedOpen,
        ] {
            for rsgdf in [false, true] {
                let e = check_deriv_functional(spin, rsgdf, f)
                    .expect_err(f)
                    .to_string();
                assert!(e.contains(f) && e.contains("meta-GGA"), "{f}: {e}");
            }
        }
        for d in [Deriv::Force, Deriv::Stress] {
            let e = check_gamma_rks_request(f, &[d], false)
                .expect_err(f)
                .to_string();
            assert!(e.contains("meta-GGA") && e.contains(f), "{f}: {e}");
        }
        // The closed-shell energy runs; the open-shell Gamma energy does not.
        check_gamma_rks_request(f, &[], false).unwrap_or_else(|e| panic!("{f}: {e}"));
        let e = resolve_gamma_open_shell_functional(f)
            .expect_err(f)
            .to_string();
        assert!(e.contains(f) && e.contains("UKS / ROKS"), "{f}: {e}");
    }
}
