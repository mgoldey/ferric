//! Gamma-point closed-shell hybrid meta-GGA (SCAN0, TPSSh) force and stress
//! (issue #492): `ferric_pbc::gamma_mgga`, the Gamma SCF routed into the
//! 1x1x1 k-point derivative, whose hybrid composition is anchored in
//! `pbc_kxcgrad_mgga_hybrid.rs`.
//!
//! The route is the one `pbc_gamma_mgga_derivs.rs` validates for TPSS; what is
//! new is only that the gates admit a hybrid. The anchor is the independent
//! one: central FD of the GAMMA SCF energy (a fresh `gamma_rks` per
//! displacement / strain, exxdiv ewald, so the hybrid's Madelung shift is in
//! the energy being differenced), with the pure parent's derivative as the
//! sibling that must differ from the same FD.

mod common;
#[path = "pbc_gamma_mgga_derivs_support/mod.rs"]
mod derivs;
#[path = "gamma_mgga_support/mod.rs"]
mod support;

use derivs::*;

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_gamma_force_matches_fd_of_the_gamma_energy() {
    for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
        let g = gamma(cell_of(&H2), f);
        let an = force(&g, None);
        let fd = fd_force(f, H, &FORCE_ROW);
        let w = worst_force(&an.grad, &fd, &FORCE_ROW);
        eprintln!("{f}: Gamma routed force vs FD of the Gamma energy {w:.2e}");
        assert!(w < FD_BAR, "{f}: {w:e}");
        // The parent's force on its own SCF is far from the hybrid's FD.
        let p = force(&gamma(cell_of(&H2), parent), None);
        let gap = worst_force(&p.grad, &fd, &FORCE_ROW);
        eprintln!("{f}: {parent} force vs the {f} FD {gap:.2e}");
        assert!(gap > MUTANT_BAR, "{f}: {gap:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_gamma_stress_matches_fd_of_the_gamma_energy() {
    for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
        let g = gamma(cell_of(&H2), f);
        let s = stress(&g, None);
        let fd = fd_stress(f, H, &STRAIN_ROW);
        let w = worst_stress(&s.de_deps, &fd, &STRAIN_ROW);
        eprintln!("{f}: Gamma routed dE/deps vs FD of the Gamma energy {w:.2e}");
        assert!(w < STRESS_FD_BAR, "{f}: {w:e}");
        let p = stress(&gamma(cell_of(&H2), parent), None);
        let gap = worst_stress(&p.de_deps, &fd, &STRAIN_ROW);
        eprintln!("{f}: {parent} stress vs the {f} FD {gap:.2e}");
        assert!(gap > MUTANT_BAR, "{f}: {gap:e}");
    }
}

/// The request gate the bindings call: a hybrid meta-GGA passes on either J
/// for the energy, force and stress (RS-GDF since #731, anchored in
/// `pbc_gamma_mgga_hybrid_rsgdf_derivs.rs`), and M06-2X / r2SCAN0 are energies only.
#[test]
fn hybrid_binding_gates() {
    use ferric_pbc::dft::{check_gamma_derivs_functional, check_gamma_rks_request};
    use ferric_pbc::kxcgrad::Deriv;
    for f in ["SCAN0", "TPSSh"] {
        check_gamma_derivs_functional(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        for d in [Deriv::Force, Deriv::Stress] {
            for rsgdf in [false, true] {
                check_gamma_rks_request(f, &[d], rsgdf)
                    .unwrap_or_else(|e| panic!("{f} rsgdf={rsgdf}: {e}"));
            }
        }
        check_gamma_rks_request(f, &[], true).unwrap_or_else(|e| panic!("{f}: {e}"));
    }
    // M06-2X and r2SCAN0 are closed-shell ENERGIES (#731, `pbc_mgga_hybrid_more.rs`):
    // their force and stress keep the refusal; a raw component has no energy.
    for f in ["M06-2X", "r2SCAN0"] {
        check_gamma_rks_request(f, &[], false).unwrap_or_else(|e| panic!("{f}: {e}"));
        for d in [Deriv::Force, Deriv::Stress] {
            let e = check_gamma_rks_request(f, &[d], false)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(f) && e.contains("gradient and stress cover the pure SCAN / r2SCAN"),
                "{f}: {e}"
            );
        }
    }
    let e = check_gamma_rks_request("MGGA_X_TPSS", &[], false)
        .unwrap_err()
        .to_string();
    assert!(e.contains("only the validated SCAN / r2SCAN"), "{e}");
}
