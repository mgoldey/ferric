//! The RI-MP2 gradient on an RI-JK reference with the DF-K gradient's
//! full-rank Cholesky route (`ferric_scf::df_gradient`, `dfg:metric-gemms`)
//! equals the same gradient with the eigenbasis route forced, to 1e-10
//! Ha/Bohr (the bar of the change). Everything else in the two evaluations is
//! identical (same SCF, same intermediates, same Z-vector), so the
//! difference is the route's alone; the route counter proves both ran.
//!
//! MEASURED 2026-12-05: see the eprintln lines.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::gradient::total_rimp2_gradient_on;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_scf::df_gradient::{dfg_cholesky_routes_for_test, with_dfg_eigen_route_for_test};
use ferric_scf::scf_jk::ScfJk;
use ferric_scf::warm_start::ScfWarmStart;

/// `frozen_core` freezes the whole 1s shell set (a partial set of
/// near-degenerate cores makes the frozen-core block of the response
/// ill-conditioned: octane with one of eight C 1s frozen has |g| ~ 15).
fn check(label: &str, mol: &Molecule, jk_aux: &str, frozen_core: usize) {
    let obs = basis::bundled("cc-pvdz").unwrap();
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let cfg = RiMp2Config {
        frozen_core,
        ..Default::default()
    };
    let run = || {
        total_rimp2_gradient_on(
            mol,
            &obs,
            &aux,
            Operator::coulomb(),
            &cfg,
            None,
            &ScfJk::rijk(ferric_scf::FitBasis::bundled(jk_aux).unwrap()),
            &mut ScfWarmStart::new(false),
        )
        .unwrap()
        .1
    };
    let before = dfg_cholesky_routes_for_test();
    let chol = run();
    let taken = dfg_cholesky_routes_for_test() - before;
    let eig = with_dfg_eigen_route_for_test(run);
    assert!(taken > 0, "{label}: the Cholesky route was not taken");
    assert_eq!(
        dfg_cholesky_routes_for_test() - before,
        taken,
        "{label}: the forced pass took the Cholesky route"
    );
    let d = chol
        .iter()
        .zip(eig.iter())
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let gmax = eig.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!("{label}: max |g_chol − g_eigen| = {d:.2e} Ha/Bohr (max |g| {gmax:.2e})");
    assert!(d < 1e-10, "{label}: routes differ by {d:.3e} Ha/Bohr");
}

#[test]
fn rimp2_gradient_cholesky_route_matches_eigen_route_water() {
    check(
        "water RI-MP2/cc-pVDZ, def2-universal-jkfit",
        &ferric_testkit::molecules::water_xyz(),
        "def2-universal-jkfit",
        1,
    );
}

/// The size the change was made for (octane/cc-pVDZ, cc-pVTZ-JKFIT
/// reference). `#[ignore]`: two ~15 s gradient evaluations.
#[test]
#[ignore]
fn rimp2_gradient_cholesky_route_matches_eigen_route_octane() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/alkane_8.xyz"
    );
    let mol = Molecule::load_xyz(path).unwrap();
    check(
        "octane RI-MP2/cc-pVDZ, cc-pvtz-jkfit",
        &mol,
        "cc-pvtz-jkfit",
        8,
    );
}
