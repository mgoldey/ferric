//! Gamma-point closed-shell force and stress of the range-separated meta-GGA
//! `HYB_MGGA_XC_LC_TMLYP`, dense-AFT and RS-GDF J/K
//! (`ferric_pbc::gamma_rsh::{gamma_rks_rsh_gradient, gamma_rks_rsh_stress}`;
//! mgoldey/ferric#731).
//!
//! The Gamma point IS the 1x1x1 mesh: the routes hand the Gamma result to the
//! 1x1x1 k-point force / stress with the `k = 0` exchange the SCF ran on
//! (the dense kernels or `KRsGdf::build_rsh`). The k-point pair is anchored in
//! `pbc_krsh_mgga_derivs.rs`; no new derivative algebra, only the gate
//! (`check_gamma_rks_request` refused LC-TMLYP with the HSE06 / CAM-B3LYP
//! allowlist message). Oracles (artifact hypothesis in each test doc):
//!
//! 1. Gamma == an INDEPENDENT 1x1x1 k SCF + force / stress (its own hcore, J,
//!    grid and SCF), dense AFT and RS-GDF, exxdiv ewald;
//! 2. central FD of ferric's own Gamma LC-TMLYP energy (a fresh exchange and
//!    SCF per displaced atom / strained cell), dense AFT and RS-GDF; CAM-B3LYP
//!    (another range-separated functional) is the sibling that must differ;
//! 3. a Gamma J that is not the exchange's source is refused by the routed Fock
//!    guard.

mod common;
#[path = "grsh_rsgdf_support/mod.rs"]
mod gs;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod rs;

use ferric_pbc::dense_aft::ExxDiv;
use gs::*;

const NAME: &str = "HYB_MGGA_XC_LC_TMLYP";
const X: ExxDiv = ExxDiv::Ewald;
/// Anchor bar (Gamma == 1x1x1).
const ANCHOR_TOL: f64 = 1e-9;
/// FD bars at h = 1e-4 (the CAM-B3LYP row's 5e-8 force bar and the UKS strain
/// row's 2e-7, `pbc_grsh_rsgdf_derivs.rs`, `validation_grsh_rsgdf_derivs.rs`).
const FD_BAR: f64 = 5e-8;
const STRESS_FD_BAR: f64 = 3e-7;

/// (1) GAMMA == 1x1x1, force and all nine stress components, on both J/K.
/// Physics: the two SCFs reach the same density to the SCF floor and share the
/// exchange kernel; artifact: a wrong source or a density / spin factor slip in
/// the Gamma -> 1x1x1 glue shows as >= 1e-3 or fails the routed Fock guard.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_lc_tmlyp_derivatives_are_the_one_point_mesh_ones() {
    for jk in [Jk::Dense, Jk::RsGdf] {
        let g = gamma_run(cell_at(&H2), Sp::Rks, NAME, X, jk);
        let gf = gamma_force(&g).unwrap_or_else(|e| panic!("{jk:?}: {e}"));
        let gs_ = gamma_stress(&g).unwrap_or_else(|e| panic!("{jk:?}: {e}"));
        let k = k1_run_on(cell_at(&H2), Sp::Rks, NAME, X, jk == Jk::RsGdf);
        let kf = k1_force(&k, NAME, X);
        let ks = k1_stress(&k, NAME, X);
        let d = diff(&gf.grad, &kf.grad);
        let ds = mdiff(&gs_.de_deps, &ks.de_deps);
        eprintln!(
            "LC-TMLYP {jk:?}: Gamma vs 1x1x1 force {d:.2e} (|F| {:.2e}), dE/deps {ds:.2e}",
            max_abs(&gf.grad)
        );
        assert!(d < ANCHOR_TOL, "{jk:?}: force {d:e}");
        assert!(ds < ANCHOR_TOL, "{jk:?}: stress {ds:e}");
        assert!(max_abs(&gf.grad) > 1e-2, "a non-trivial force");
        // The sibling: CAM-B3LYP on the same cell and J/K.
        let c = gamma_run(cell_at(&H2), Sp::Rks, CAM, X, jk);
        let sib = diff(&gamma_force(&c).unwrap().grad, &gf.grad);
        eprintln!("LC-TMLYP {jk:?} vs CAM-B3LYP force: {sib:.2e}");
        assert!(sib > 1e-4, "{jk:?}: sibling too close");
    }
}

/// (2) FD of the Gamma LC-TMLYP energy: two force components and two strain
/// components on each J/K. Physics: the h^2 truncation floor of the CAM-B3LYP
/// rows; artifact: an exchange differentiated from another source than the
/// SCF's, a dropped tau term or an unmixed Madelung constant misses by
/// >= 1e-5 (the k-point mutants of `pbc_krsh_mgga_derivs.rs` are far larger).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_lc_tmlyp_derivatives_match_fd_of_the_gamma_energy() {
    for jk in [Jk::Dense, Jk::RsGdf] {
        let g = gamma_run(cell_at(&H2), Sp::Rks, NAME, X, jk);
        let gf = gamma_force(&g).unwrap();
        for (a, x) in [(0, 2), (1, 0)] {
            let d = fd_force_on(Sp::Rks, NAME, X, (a, x, 1e-4), jk);
            let r = (gf.grad[(a, x)] - d).abs();
            eprintln!(
                "LC-TMLYP {jk:?} F({a},{x}): analytic {:+.10e} FD {d:+.10e} |diff| {r:.2e}",
                gf.grad[(a, x)]
            );
            assert!(r < FD_BAR, "{jk:?} ({a},{x}): {r:e}");
        }
        let st = gamma_stress(&g).unwrap();
        for (i, j) in [(0, 0), (2, 2)] {
            let fd = fd_strain_on(Sp::Rks, NAME, X, (i, j, 1e-4), jk);
            let a = st.de_deps[i][j];
            let r = (a - fd).abs();
            eprintln!(
                "LC-TMLYP {jk:?} dE/de({i},{j}): analytic {a:+.10e} FD {fd:+.10e} |diff| {r:.2e}"
            );
            assert!(a.abs() > 1e-3, "a non-zero component");
            assert!(r < STRESS_FD_BAR, "{jk:?} ({i},{j}): {r:e}");
        }
    }
}

/// (3) A GAMMA J THAT IS NOT THE EXCHANGE'S SOURCE IS REFUSED by the routed
/// Fock guard (dense J under an RS-GDF exchange and the reverse): they differ
/// by the fit error (~1e-5), so they must not be differentiated as consistent.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_lc_tmlyp_route_refuses_a_j_that_is_not_the_exchanges() {
    for jk in [Jk::DenseJRsGdfK, Jk::RsGdfJDenseK] {
        let g = gamma_run(cell_at(&H2), Sp::Rks, NAME, X, jk);
        let e = gamma_force(&g)
            .expect_err("a foreign J accepted")
            .to_string();
        assert!(e.contains("differs from the SCF's stored"), "{jk:?}: {e}");
        let e = gamma_stress(&g)
            .expect_err("a foreign J accepted (stress)")
            .to_string();
        assert!(e.contains("differs from the SCF's stored"), "{jk:?}: {e}");
    }
}

/// The library request gate both bindings call: the closed-shell LC-TMLYP
/// force and stress are admitted on either J/K at the Gamma point; the open
/// shell routes keep their refusal.
#[test]
fn gamma_gates_admit_closed_shell_lc_tmlyp_only() {
    use ferric_pbc::dft::{
        check_gamma_rks_request, check_gamma_roks_request, check_gamma_uks_request,
    };
    use ferric_pbc::kxcgrad::Deriv;
    for d in [Deriv::Force, Deriv::Stress] {
        for rsgdf in [false, true] {
            check_gamma_rks_request(NAME, &[d], rsgdf)
                .unwrap_or_else(|e| panic!("{d:?} rsgdf={rsgdf}: {e}"));
        }
        for gate in [check_gamma_uks_request, check_gamma_roks_request] {
            let e = gate(NAME, &[d]).expect_err("open shell").to_string();
            // Open shell is the open-shell routes' own refusal (their wording is
            // pinned with them); here it must still be an error naming the functional.
            assert!(e.contains(NAME), "{d:?}: {e}");
        }
    }
}
