//! The J-only direct build screens with the Coulomb-only density key
//! (`DensityScreen::JPair`, `DirectJ::with_j_pair_screen`): a quartet's
//! bound times `max(|D12|, |D34|)`, the two density blocks the Coulomb
//! contraction reads, not the six-pairing max of the fused J+K sweep.
//!
//! * J equals an unscreened build (threshold 1e-30) to `TOL` for every
//!   operator and screening kind, symmetric and stacked-style densities.
//! * It never computes more quartets than the six-pairing key, and computes
//!   strictly fewer on a density whose weight sits in exchange blocks only
//!   (the inter-monomer block of a far dimer: `D13` large, `D12 = D34 = 0`).
//! * On a density with weight in `D12`/`D34` the two keys agree.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_scf::direct_j::DirectJ;
use ferric_scf::fock::JBuilder;
use ferric_scf::screening::{SchwarzBounds, ScreeningKind};
use ndarray::Array2;

const TOL: f64 = 1e-10;

/// Two waters 8 A apart.
const DIMER: &str = "6
water dimer, 8 A
O 0.000000 0.000000 0.000000
H 0.757000 0.586000 0.000000
H -0.757000 0.586000 0.000000
O 0.000000 0.000000 8.000000
H 0.757000 0.586000 8.000000
H -0.757000 0.586000 8.000000
";

fn prep() -> (Molecule, PreparedBasis) {
    let mol = Molecule::parse_xyz(DIMER, 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    (mol, prep)
}

fn guess(mol: &Molecule, prep: &PreparedBasis) -> Array2<f64> {
    let s = oneelectron::overlap(prep);
    let h = oneelectron::hcore(prep);
    let nocc = usize::try_from(mol.nelec()).unwrap() / 2;
    ferric_scf::guess::hcore_guess(&s, &h, nocc).unwrap()
}

fn build(
    prep: &PreparedBasis,
    op: Operator,
    kind: ScreeningKind,
    thresh: f64,
    d: &Array2<f64>,
    j_pair: bool,
) -> (Array2<f64>, usize) {
    let ctx = ParallelContext::default();
    let b = SchwarzBounds::compute_for_screening(op, prep, kind).unwrap();
    let n = prep.nbasis();
    let mut dj = DirectJ::new(&ctx, prep, &b, thresh, usize::MAX / 4);
    if j_pair {
        dj = dj.with_j_pair_screen();
    }
    let mut j = Array2::zeros((n, n));
    let computed = dj.build(d, &mut j).unwrap();
    (j, computed)
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    (a - b).iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

fn operators() -> Vec<(&'static str, Operator)> {
    vec![
        ("coulomb", Operator::coulomb()),
        ("erf", Operator::erf(0.4)),
        ("erfc", Operator::erfc(0.4)),
    ]
}

#[test]
fn j_pair_screen_matches_an_unscreened_build_for_every_operator_and_screening() {
    let (mol, prep) = prep();
    let d = guess(&mol, &prep);
    for (name, op) in operators() {
        let (reference, _) = build(&prep, op, ScreeningKind::Schwarz, 1e-30, &d, false);
        for kind in [ScreeningKind::Schwarz, ScreeningKind::Csb] {
            let (j, _) = build(&prep, op, kind, 1e-12, &d, true);
            let err = max_abs_diff(&j, &reference);
            assert!(err < TOL, "{name} {kind:?}: |J - J_unscreened| = {err:.3e}");
        }
    }
}

#[test]
fn j_pair_screen_computes_no_more_quartets_than_six_pair_and_the_same_j() {
    let (mol, prep) = prep();
    let d = guess(&mol, &prep);
    for (name, op) in operators() {
        for kind in [ScreeningKind::Schwarz, ScreeningKind::Csb] {
            let (j6, n6) = build(&prep, op, kind, 1e-12, &d, false);
            let (jp, np) = build(&prep, op, kind, 1e-12, &d, true);
            assert!(
                np <= n6,
                "{name} {kind:?}: JPair {np} > SixPair {n6} quartets"
            );
            let err = max_abs_diff(&jp, &j6);
            assert!(
                err < TOL,
                "{name} {kind:?}: |J_jpair - J_sixpair| = {err:.3e}"
            );
        }
    }
}

/// A density that lives only in the inter-monomer (exchange-type) blocks:
/// `D12 = D34 = 0` for every quartet whose pairs sit inside one monomer, so
/// the six-pairing key keeps quartets the Coulomb-only key drops (those with
/// both pairs inside one monomer but the density between them). The two
/// builds agree to `TOL` and the Coulomb-only one computes strictly fewer.
/// The density is a smooth, O(1) arbitrary symmetric matrix: a physical one
/// has no inter-monomer weight 8 A apart.
#[test]
fn j_pair_screen_drops_quartets_kept_only_by_exchange_blocks() {
    let (_mol, prep) = prep();
    let n = prep.nbasis();
    let half = n / 2;
    // The first `half` functions are monomer A's (atoms are in order).
    let d = Array2::from_shape_fn((n, n), |(i, j)| {
        if (i < half) != (j < half) {
            0.4 * (-0.002 * ((i + j) as f64)).exp()
        } else {
            0.0
        }
    });
    let d = (&d + &d.t()) * 0.5;
    let op = Operator::coulomb();
    let (reference, _) = build(&prep, op, ScreeningKind::Schwarz, 1e-30, &d, false);
    let (j6, n6) = build(&prep, op, ScreeningKind::Schwarz, 1e-12, &d, false);
    let (jp, np) = build(&prep, op, ScreeningKind::Schwarz, 1e-12, &d, true);
    assert!(
        np > 0,
        "the density screens nothing in: the test is vacuous"
    );
    assert!(np < n6, "JPair {np} not below SixPair {n6} quartets");
    assert!(max_abs_diff(&jp, &reference) < TOL);
    assert!(max_abs_diff(&j6, &reference) < TOL);
}
