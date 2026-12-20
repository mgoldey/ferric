//! The DF-guess cost estimate (`df_guess_cost`): compact molecules run the
//! pre-stage to its stall point, long sparse chains in a small basis skip it,
//! and the estimate counts are the ones its thresholds were calibrated on.
//!
//! The water chains are the launch-pack geometry: one water at the origin and
//! copies 2.85 Å apart along x. MEASURED 2026-12-19 (4 threads, PBE0/def2-SVP,
//! exact J/K, see `PreStageCost::policy`): the pre-stage cost 313 s against
//! 188 s without it at 48 waters, and saved half the SCF time on dodecane.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_guess_cost::{aux_function_count, estimate, PreStageCost, PreStagePolicy};
use ferric_scf::ladder::DF_GUESS_DEFAULT_AUX;
use ferric_scf::options::DEFAULT_INTEGRAL_THRESH;
use ferric_scf::screening::SchwarzBounds;

fn water_chain(n: usize) -> Molecule {
    let mut xyz = format!("{}\nwater chain\n", 3 * n);
    for i in 0..n {
        let x = 2.85 * i as f64;
        xyz += &format!("O {:.6} 0 0\n", x);
        xyz += &format!("H {:.6} 0 0\n", x + 0.9572);
        xyz += &format!("H {:.6} 0.926627 0\n", x - 0.239987);
    }
    Molecule::parse_xyz(&xyz, 0, 1).unwrap()
}

fn cost(mol: &Molecule, basis_name: &str) -> PreStageCost {
    let bs = basis::bundled(basis_name).unwrap();
    let prep = PreparedBasis::new(mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let naux = aux_function_count(mol, DF_GUESS_DEFAULT_AUX).unwrap();
    let nocc = (mol.nelec() / 2) as usize;
    estimate(&prep, &bounds, nocc, naux, DEFAULT_INTEGRAL_THRESH)
}

#[test]
fn compact_molecules_run_the_pre_stage_tight() {
    let benzene = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
    let c = cost(&benzene, "aug-cc-pvdz");
    // Calibration value: 2.47.
    assert!((c.ratio() - 2.47).abs() < 0.05, "{c:?}");
    assert_eq!(c.policy(), PreStagePolicy::Tight);

    let dodecane = Molecule::load_xyz("../../testdata/molecules/alkane_12.xyz").unwrap();
    let c = cost(&dodecane, "def2-svp");
    // Calibration value: 16.7.
    assert!((c.ratio() - 16.7).abs() < 0.3, "{c:?}");
    assert_eq!(c.policy(), PreStagePolicy::Tight);
}

#[test]
fn water_chains_switch_from_tight_to_loose_to_skipped() {
    // Calibration values: 161, 349, 608 (fitted/exact 0.24, 0.45, 0.66).
    let expect = [
        (16, 161.0, PreStagePolicy::Tight),
        (24, 349.0, PreStagePolicy::Loose),
    ];
    for (n, ratio, policy) in expect {
        let c = cost(&water_chain(n), "def2-svp");
        assert!((c.ratio() / ratio - 1.0).abs() < 0.01, "n = {n}: {c:?}");
        assert_eq!(c.policy(), policy, "n = {n}");
    }
    let c = cost(&water_chain(32), "def2-svp");
    assert!((c.ratio() / 608.0 - 1.0).abs() < 0.01, "{c:?}");
    assert!(matches!(c.policy(), PreStagePolicy::Skip(_)), "{c:?}");
}

#[test]
fn aux_count_sums_the_fitting_functions() {
    // def2-universal-jkfit: 113 functions per water (452 on four waters in
    // the calibration runs).
    assert_eq!(
        aux_function_count(&water_chain(4), DF_GUESS_DEFAULT_AUX),
        Some(452)
    );
    assert_eq!(aux_function_count(&water_chain(1), "no-such-basis"), None);
}
