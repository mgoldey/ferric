//! The CASSCF energy of a molecule whose lowest singlet and triplet lie in one
//! `M_s = 0` determinant space does not depend on how the molecule is turned.
//!
//! Neutral square cyclobutadiene, CASSCF(4,4)/6-31G. At the orbitals of the
//! turns 0 and 0.05 rad the determinant with the lowest diagonal element has an
//! overlap of 7e-8 with the lowest CI root, the singlet, and a Davidson started
//! from it alone returned the triplet: -153.6222079558 Ha against
//! -153.6424582058 Ha at the turns 0.25 and pi/4. The reference is the lower
//! value, the lowest root of the exact diagonalization of the 36 x 36 CI matrix
//! at those orbitals. PySCF 2.x's default CASSCF returns the triplet at 0 and
//! 0.05 too, so its default run is no reference here.
//!
//! Bar: each run stops at `|g| < 1e-7` and an energy change below 1e-12 Ha; with
//! orbital Hessian eigenvalues above 0.01 Ha the energy is within `g^2/(2
//! lambda)` = 5e-13 Ha of the minimum, and the RHF start, the CI residual and
//! the rounding of energies near 150 Ha stay well below 1e-9 Ha. The reference has
//! ten decimals.
//!
//! The optimization compares its root with the lowest one at its first and at
//! its final orbitals. From the higher of the two RHF solutions (the turns 0.05
//! and 0.25) the lowest root at the first orbitals leads to a point where
//! another state is lower, so only the check at the final orbitals finds the
//! minimum.
//!
//! MUTATION: `has_lower_root` answering `false` in `optimize_lowest_root`: RED
//! at 0.05 rad. `RootStart::Lowest` solving with `davidson_lowest`: RED in the
//! CAS-CI test. `run_hci` without its checks: RED in the same test.

mod casscf_common;

use casscf_common::setup_text;
use ferric_ci::casscf::{run_casscf, CasScfConfig};
use ferric_ci::davidson::davidson_lowest;
use ferric_ci::hamiltonian::{hamiltonian_diagonal, DeterminantSpace};
use ferric_ci::hci::{run_hci, HciConfig};
use ferric_ci::sigma::DirectSigma;
use ferric_ci::strings::enumerate_strings;
use ferric_ci::{dense_lowest, run_cas_ci, CasCiConfig};

const LOWEST: f64 = -153.6424582058;

fn square(angle: f64) -> String {
    let (s, c) = angle.sin_cos();
    let mut text = String::from("8\nsquare cyclobutadiene\n");
    for (symbol, r) in [("C", 0.725), ("H", 1.489)] {
        for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
            let (x, y): (f64, f64) = (sx * r, sy * r);
            text += &format!("{symbol} {:.15} {:.15} 0.0\n", c * x - s * y, s * x + c * y);
        }
    }
    text
}

#[test]
fn square_cyclobutadiene_has_one_energy_in_every_orientation() {
    let mut changes = Vec::new();
    for angle in [0.0, 0.05, 0.25, std::f64::consts::FRAC_PI_4] {
        let (mol, prep, rhf) = setup_text(&square(angle), "6-31g");
        let cfg = CasScfConfig {
            n_active: 4,
            n_elec_active: (2, 2),
            n_core: 12,
            ..Default::default()
        };
        let r = run_casscf(&mol, &prep, &rhf, &cfg).unwrap();
        println!(
            "turn {angle:.4}: RHF {:.8} CASSCF {:.10} after {} iterations, {} root changes",
            rhf.energy, r.e_total, r.iterations, r.root_changes
        );
        assert!(r.converged, "turn {angle}: not converged");
        assert!(
            (r.e_total - LOWEST).abs() < 1e-9,
            "turn {angle}: {:.10} against {LOWEST}",
            r.e_total
        );
        // From the higher of the two RHF solutions the optimization starts in
        // another state and has to say that it changed.
        if rhf.energy > -153.52 {
            changes.push(r.root_changes);
        }
    }
    assert!(
        !changes.is_empty(),
        "no run started from the higher RHF solution"
    );
    assert!(
        changes.iter().all(|&n| n > 0),
        "changes not counted: {changes:?}"
    );
}

/// Plain CAS-CI and selected CI over the whole space return the lowest root at
/// the RHF orbitals, where the solve from the lowest determinant alone does not
/// (asserted, so the case tests something). Reference: the dense eigensolve.
#[test]
fn casci_and_selected_ci_return_the_lowest_root() {
    let (mol, prep, rhf) = setup_text(&square(0.0), "6-31g");
    let cfg = CasCiConfig {
        n_active: 4,
        n_elec_active: (2, 2),
        active_start: 12,
        ..Default::default()
    };
    let r = run_cas_ci(&mol, &prep, &rhf, cfg).unwrap();
    let strings = || enumerate_strings(4, 2);
    let space = DeterminantSpace {
        alpha_strings: strings(),
        beta_strings: strings(),
    };
    let exact = dense_lowest(&r.integrals, &space, 0, None)
        .unwrap()
        .eigenvalue;
    let direct = DirectSigma::new(&r.integrals, &space);
    let diag = hamiltonian_diagonal(&r.integrals, &space);
    let one = davidson_lowest(36, |c| direct.apply(c), &diag, 1e-9, 36, 200).unwrap();
    println!(
        "lowest {exact:.10}, from one determinant {:.10}",
        one.eigenvalue
    );
    assert!(one.converged && one.eigenvalue - exact > 1e-3);
    assert!(r.converged && (r.e_total - exact).abs() < 1e-10);
    let h = run_hci(&r.integrals, &HciConfig::new(2, 2, 0.0)).unwrap();
    assert!(
        h.converged && (h.e_var - exact).abs() < 1e-10,
        "{}",
        h.e_var
    );
}
