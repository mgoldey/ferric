//! The response equations of the polarizability use the integral precision of
//! the energy.
//!
//! They ran at libint precision 1e-14 while the SCF ran at `ERI_PRECISION` =
//! 1e-20, which put n-butane/cc-pVDZ's HF polarizability 6.6e-11 a.u. off the
//! unscreened one. At 1e-20 it is 7e-15 off.
//!
//! `set_eri_precision` is process-wide, so this file holds a single test.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine_pool::{set_eri_precision, ERI_PRECISION};
use ferric_integrals::operator::Operator;
use ferric_mp2::cpks_polar::mp2_polarizability_analytic_hf;
use ferric_scf::incore_jk::release_store;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hf_polarizability_uses_the_shared_precision() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/molecules");
    let mol = Molecule::load_xyz(&format!("{root}/alkane_4.xyz")).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default()
        .with_max_iter(300)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    set_eri_precision(Some(ERI_PRECISION)).unwrap();
    let scf = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
    // The integrals the SCF kept would serve the response at the SCF's own
    // precision; without them the response computes its own.
    release_store(&bounds);

    let alpha = |p: f64| {
        set_eri_precision(Some(p)).unwrap();
        mp2_polarizability_analytic_hf(&ctx, &mol, &prep, &op, &bounds, &scf)
            .unwrap()
            .tensor
    };
    let (loose, default, exact) = (alpha(1e-14), alpha(ERI_PRECISION), alpha(0.0));
    set_eri_precision(None).unwrap();
    let miss = |x: &[[f64; 3]; 3]| {
        let pairs = x.iter().flatten().zip(exact.iter().flatten());
        pairs.fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
    };
    let (loose, default) = (miss(&loose), miss(&default));
    eprintln!("butane HF polarizability vs precision 0: 1e-14 {loose:.2e}, default {default:.2e}");
    // A solver with a precision of its own gives one tensor at all three.
    // Measured 6.6e-11 and 7e-15; each limit has a margin of 10 or more.
    assert!(
        loose > 6.6e-12,
        "the response ignores the setting: {loose:e}"
    );
    assert!(default < 1e-13, "polarizability off by {default:e} a.u.");
}
