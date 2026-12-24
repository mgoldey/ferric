//! Pins the GW default settings that `validation_gw_defaults.rs` calibrated
//! (the contour-deformation continuation default 2026-12-08).
//! Changing one of these without re-running that calibration
//! fails here first. Cheap, so it runs in every per-commit shard; the
//! calibration itself is validation tier.

use ferric_gw::{
    default_quadrature, quadrature_from_keys, self_energy_quadrature, GwConfig, QpContinuation,
};
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};

#[test]
fn gw_defaults_are_the_calibrated_values() {
    let q = default_quadrature();
    assert_eq!(q.scheme, QuadratureScheme::GaussLegendre);
    assert_eq!((q.n_points, q.u0), (28, 1.5));
    let p = PdepRpaConfig::default();
    assert_eq!(p.trunc_thresh, 0.0);
    // The RPA default becomes the GW default; every other grid keeps its keys.
    assert_eq!(self_energy_quadrature(&p.quadrature), q);
    let nine = self_energy_quadrature(&QuadratureConfig {
        n_points: 9,
        ..QuadratureConfig::elliptic_default()
    });
    assert_eq!((nine.n_points, nine.u0), (9, 0.5));
    let named = QuadratureConfig::default();
    assert_eq!(self_energy_quadrature(&named), named);
    // (28, 1.5) is a pair: n_quad alone keeps u0 = 0.5. The elliptic rule is
    // refused.
    assert_eq!(quadrature_from_keys(None, None, None), Ok(q.clone()));
    let keyed = quadrature_from_keys(Some("gl"), Some(100), None).unwrap();
    assert_eq!((keyed.n_points, keyed.u0), (100, 0.5));
    let scaled = quadrature_from_keys(None, Some(30), Some(1.5)).unwrap();
    assert_eq!((scaled.n_points, scaled.u0), (30, 1.5));
    assert!(quadrature_from_keys(Some("elliptic"), None, None).is_err());
    let g = GwConfig::default();
    assert_eq!(g.ev_conv_thresh, 1e-4);
    assert_eq!(g.max_ev_iter, 20);
    assert_eq!(g.pade_npts, 0);
    assert_eq!(g.qp_continuation, QpContinuation::Contour);
}
