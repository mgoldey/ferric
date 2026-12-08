//! A frozen-core RI-MP2 gradient whose frozen/active split cuts a
//! near-degenerate set of equivalent cores is refused (typed
//! `Unsupported`), never returned: the derivative of that partition is valid
//! only over a vanishing displacement (`ferric_mp2::zvector::FROZEN_CORE_MIN_GAP`
//! has the measurement and the bar). Butane/STO-3G with one of its four C 1s
//! frozen: the frozen orbital is the in-phase combination of the two
//! terminal C 1s, whose out-of-phase partner is active.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::gradient::rimp2_gradient_analytical;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[test]
fn butane_gradient_with_one_of_four_c1s_frozen_is_refused() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/alkane_4.xyz"
    );
    let mol = Molecule::load_xyz(path).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ferric_core::parallel::ParallelContext::default();
    let rhf = solve_rhf(
        &ctx,
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::gradient_reference(None),
    )
    .unwrap();
    let gap = rhf.eps_alpha[1] - rhf.eps_alpha[0];
    eprintln!(
        "butane/STO-3G C 1s eps {:?}, split gap {gap:.3e}",
        &rhf.eps_alpha[..5]
    );
    // Reachability: the gap sits where the old 1e-8 degeneracy guard passed
    // and the bar (`ferric_mp2::zvector::FROZEN_CORE_MIN_GAP`, 4e-4) refuses;
    // the literal keeps this check independent of the constant under test.
    assert!(gap > 1e-8 && gap < 4e-4, "gap {gap:.3e}");
    let grad = |fc: usize| {
        let cfg = RiMp2Config {
            frozen_core: fc,
            ..Default::default()
        };
        rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &cfg, None)
    };
    match grad(1) {
        Err(FerricError::Unsupported { reason, .. }) => {
            eprintln!("refused: {reason}");
            assert!(reason.contains("frozen_core = 0 or 2"), "{reason}");
        }
        Err(e) => panic!("refused with the wrong error: {e}"),
        Ok(g) => panic!(
            "returned a gradient (max |g| {:.3e})",
            g.iter().fold(0.0f64, |m, v| m.max(v.abs()))
        ),
    }
    // The whole C 1s set frozen is computed.
    assert!(grad(4).is_ok());
}
