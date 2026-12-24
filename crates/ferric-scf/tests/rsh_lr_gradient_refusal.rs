//! The public closed-shell KS gradient takes a result without its config, so
//! the `restricted_scf_gradient` refusal of the non-default long-range RSH
//! routes does not reach it: `ks_gradient_closed` must refuse a result solved
//! on such a route itself (its fitted erf derivative is not the exchange the
//! energy used), and still differentiate the default fitted route.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::ks_gradient::ks_gradient_closed;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rsh_lr::{RshLrAnchor, RshLrExchange};
use ferric_scf::screening::SchwarzBounds;

const WATER: &str = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
const XC: &str = "HYB_GGA_XC_WB97X";

fn gradient(route: RshLrExchange, anchor: Option<RshLrAnchor>) -> Result<(), String> {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let bs = basis::bundled("6-31g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let mut cfg = RhfConfig::default().with_xc(XC).with_ks_fits();
    cfg.rsh_lr_exchange = route;
    cfg.rsh_lr_anchor = anchor;
    let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
    assert_eq!(
        r.rsh_lr.is_some(),
        route != RshLrExchange::Fitted || anchor.is_some()
    );
    ks_gradient_closed(&mol, &prep, &bs, op, &bounds, XC, &r, None)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[test]
fn ks_gradient_closed_refuses_a_cosx_or_anchored_long_range_result() {
    for (route, anchor) in [
        (RshLrExchange::Cosx, None),
        (RshLrExchange::Cosx, Some(RshLrAnchor::default())),
        (RshLrExchange::Link, None),
    ] {
        let e = gradient(route, anchor).expect_err("must refuse");
        assert!(e.contains("rsh_lr_exchange"), "{e}");
    }
    gradient(RshLrExchange::Fitted, None).expect("the default route is differentiated");
}
