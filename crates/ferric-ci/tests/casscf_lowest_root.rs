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
//! CASSCF compares its root with the lowest one at its first and at its final
//! orbitals, selected CI in its first and in its final space. The two
//! `only_the_check_*` tests have a triplet that only the last check can find.
//!
//! MUTATION: no check at the end of `optimize_lowest_root`: RED (CH2). No
//! `take_lower_root` in `run_hci`: RED (CH3-CH). `RootStart::Lowest` solving with
//! `davidson_lowest_from`: RED in the CAS-CI and cyclobutadiene tests.

mod casscf_common;

use casscf_common::setup_text;
use ferric_ci::casscf::{run_casscf, CasScfConfig};
use ferric_ci::davidson::davidson_lowest_from;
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
/// the RHF orbitals, where a solve from one start that cannot reach it does not
/// (asserted, so the case tests something). Reference: the dense eigensolve.
///
/// In several orientations, because the RHF orbitals, and with them what a start
/// reaches, depend on the orientation and on the LAPACK build.
#[test]
fn casci_and_selected_ci_return_the_lowest_root() {
    for angle in [0.0, 0.05, 0.25] {
        lowest_root_at(angle);
    }
}

fn lowest_root_at(angle: f64) {
    let (mol, prep, rhf) = setup_text(&square(angle), "6-31g");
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
    let dense = dense_lowest(&r.integrals, &space, 0, None).unwrap();
    let exact = dense.eigenvalue;
    let direct = DirectSigma::new(&r.integrals, &space);
    let diag = hamiltonian_diagonal(&r.integrals, &space);
    // The control: a start of the other parity under the exchange of the alpha
    // and beta strings (`C[a, b]` to `C[b, a]`). For equal alpha and beta counts
    // that exchange commutes with the Hamiltonian and with its diagonal, which
    // the Davidson preconditioner divides by, whatever the orbitals. Neither the
    // lowest determinant alone nor a start orthogonal to the lowest root is
    // enough: a runner whose orbitals mix a degenerate pair reached the lowest
    // root from both, since the diagonal does not keep a spatial symmetry then.
    let n = space.alpha_strings.len();
    let c0 = &dense.eigenvector;
    let exchanged = |d: usize| (d % n) * n + d / n;
    let parity: f64 = (0..c0.len()).map(|d| c0[d] * c0[exchanged(d)]).sum();
    assert!((parity.abs() - 1.0).abs() < 1e-8, "parity {parity}");
    let lead = (0..diag.len())
        .filter(|&d| exchanged(d) != d)
        .min_by(|&a, &b| diag[a].total_cmp(&diag[b]))
        .unwrap();
    let mut start = vec![0.0; diag.len()];
    start[lead] = 1.0;
    start[exchanged(lead)] = -parity.signum();
    let one =
        davidson_lowest_from(36, |c| direct.apply(c), &diag, Some(&start), 1e-9, 36, 200).unwrap();
    println!(
        "turn {angle}: lowest {exact:.10} (parity {parity:.0}), from the other parity {:.10}",
        one.eigenvalue
    );
    assert!(one.converged && one.eigenvalue - exact > 1e-3);
    assert!(r.converged && (r.e_total - exact).abs() < 1e-10);
    let h = run_hci(&r.integrals, &HciConfig::new(2, 2, 0.0)).unwrap();
    println!(
        "CAS-CI {:.1e}, selected CI {:.1e} from the dense root",
        (r.e_total - exact).abs(),
        (h.e_var - exact).abs()
    );
    assert!(
        h.converged && (h.e_var - exact).abs() < 1e-10,
        "{}",
        h.e_var
    );
}

/// CH2 at 1.08 Angstrom and 120 degrees, where the triplet lies below the singlet
/// by less than its exchange integral: the closed shell stays the determinant of
/// lowest energy, so no solve that starts from it alone reaches the triplet.
fn bent_ch2() -> String {
    let half = 60f64.to_radians();
    let (y, z) = (1.08 * half.sin(), 1.08 * half.cos());
    format!(
        "3\n\nC 0 0 0\nH 0 {y:.12} {z:.12}\nH 0 {:.12} {z:.12}\n",
        -y
    )
}

/// The lowest root changes from the singlet to the triplet as the orbitals
/// relax, and nothing but the check at the converged orbitals can see it: the
/// closed-shell determinant is even under exchange of the spins, the triplet odd.
#[test]
fn only_the_check_at_the_final_orbitals_finds_the_triplet() {
    let (mol, prep, mut rhf) = setup_text(&bent_ch2(), "6-31g");
    let cfg = CasScfConfig {
        n_active: 2,
        n_core: 3,
        n_elec_active: (1, 1),
        ..Default::default()
    };
    let triplet = run_casscf(&mol, &prep, &rhf, &cfg).unwrap();
    assert!(triplet.converged && triplet.root_changes == 0);
    // An empty orbital far above the fifth one takes its place, so that the
    // closed-shell singlet is the lowest root of the start.
    for r in 0..rhf.mos_alpha.nrows() {
        rhf.mos_alpha.swap((r, 4), (r, 9));
    }
    let r = run_casscf(&mol, &prep, &rhf, &cfg).unwrap();
    println!(
        "CASSCF {:.10} and {:.10}, {} root changes",
        triplet.e_total, r.e_total, r.root_changes
    );
    assert!(r.converged);
    assert_eq!(r.root_changes, 1);
    assert!((r.e_total - triplet.e_total).abs() < 1e-9);
}

/// CH3-CH with the methyl group turned off the symmetry plane.
const ETHYLIDENE: &str = "6\n\
\n\
C 0.000000 0.000000 0.000000\n\
C 0.000000 0.000000 1.480000\n\
H 0.770746 0.000000 -0.770746\n\
H 0.962494 0.350319 1.852802\n\
H -0.784632 0.658385 1.852802\n\
H -0.177862 -1.008704 1.852802\n\
";

/// Selected CI follows the singlet while the space grows; the triplet's
/// determinants enter with the second pass. The energy of the last pass is
/// still the singlet's, and the check of the final space replaces it.
#[test]
fn only_the_check_of_the_final_space_finds_the_triplet_in_selected_ci() {
    let (mol, prep, rhf) = setup_text(ETHYLIDENE, "sto-3g");
    let cfg = CasCiConfig {
        n_active: 4,
        n_elec_active: (2, 2),
        active_start: 6,
        ..Default::default()
    };
    let exact = run_cas_ci(&mol, &prep, &rhf, cfg).unwrap();
    let h = run_hci(&exact.integrals, &HciConfig::new(2, 2, 1e-5)).unwrap();
    let last = h.iterations.last().unwrap();
    println!(
        "last pass {:.10}, returned {:.10}, CAS-CI {:.10}",
        last.e_var, h.e_var, exact.e_total
    );
    assert!(h.converged && h.iterations.len() > 1 && last.n_det == 36);
    assert!(last.e_var - h.e_var > 1e-2);
    assert!((h.e_var - exact.e_total).abs() < 1e-9);
}
