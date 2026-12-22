//! Hirshfeld-I reports whether its charge iteration converged
//! (`HirshfeldIResult::converged`). Before, a loop that hit the 50-iteration
//! cap returned its last iterate as if it were the answer, and nothing in the
//! return value said so; the test below does not compile on the base commit.
//!
//! The density is `0.2 * 1` and the proatoms come from `0.5 * 1` one-atom
//! densities: not physical, but every property tested here (how many
//! iterations ran) is independent of the numbers.

use ferric_core::{basis, mol::Molecule};
use ferric_rpa::properties::{
    hirshfeld_i_charges_report, spherically_averaged_proatom, HirshfeldIConfig, RadialProatom,
};

const RADII: [f64; 6] = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0];

fn water() -> Molecule {
    let xyz = "3\nwater\nO 0.000 0.000 0.117\nH 0.000 0.755 -0.471\nH 0.000 -0.755 -0.471\n";
    Molecule::parse_xyz(xyz, 0, 1).expect("parse")
}

/// The proatom of element `z`: a one-atom `0.5 * 1` density in STO-3G.
fn proatom_of(z: i32, bs: &basis::BasisSet) -> Option<RadialProatom> {
    let sym = ferric_core::elements::z_to_symbol(z)?;
    let atom =
        Molecule::parse_xyz(&format!("1\n{sym}\n{sym} 0 0 0\n"), 0, 1 + (z % 2) as usize).ok()?;
    let prep = ferric_integrals::basis_bridge::PreparedBasis::new(&atom, bs).ok()?;
    let dens = ndarray::Array2::<f64>::eye(prep.nbasis()) * 0.5;
    spherically_averaged_proatom(z, bs, &dens, &RADII).ok()
}

fn density(mol: &Molecule, bs: &basis::BasisSet) -> ndarray::Array2<f64> {
    let prep = ferric_integrals::basis_bridge::PreparedBasis::new(mol, bs).expect("prep");
    ndarray::Array2::<f64>::eye(prep.nbasis()) * 0.2
}

#[test]
fn hirshfeld_i_reports_whether_it_converged() {
    let mol = water();
    let bs = basis::bundled("sto-3g").expect("basis");
    let dens = density(&mol, &bs);
    // Every charge state shares one table, so the weights do not depend on q
    // and each damped step halves the change: converged after ~15 iterations
    // from q = 0.
    let proatom = |z: i32, _q: i32| proatom_of(z, &bs);

    let one = HirshfeldIConfig {
        max_iter: 1,
        ..HirshfeldIConfig::default()
    };
    let cut = hirshfeld_i_charges_report(&mol, &bs, &dens, &proatom, &one).unwrap();
    assert!(!cut.converged, "one damped step cannot reach {:e}", cut.tol);
    assert_eq!(cut.iterations, 1);
    assert!(cut.max_dq >= cut.tol, "max_dq {:e}", cut.max_dq);

    let full = hirshfeld_i_charges_report(&mol, &bs, &dens, &proatom, &HirshfeldIConfig::default())
        .unwrap();
    assert!(
        full.converged,
        "max_dq {:e} after {}",
        full.max_dq, full.iterations
    );
    assert!(full.iterations > 1 && full.iterations < HirshfeldIConfig::default().max_iter);
    assert!(full.max_dq < full.tol);
}
