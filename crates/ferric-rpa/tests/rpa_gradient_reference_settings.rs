//! The reference RHF of both RPA gradients runs on the settings
//! `RpaGradientRoute::with_reference` hands it (CLI `[scf]`), and the default
//! settings, handed over explicitly, change no bit.
//!
//! HOW THIS FAILS IF BROKEN: a route that builds its own reference config
//! converges under `max_iter = 2`.

use ferric_core::basis;
use ferric_core::error::FerricError;
use ferric_core::external_potential::ExternalPotential;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
use ferric_rpa::gradient::{total_rpa_gradient_by, RpaGradientMethod, RpaGradientRoute};
use ferric_rpa::PdepRpaConfig;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::warm_start::ScfWarmStart;

const METHODS: [RpaGradientMethod; 2] = [
    RpaGradientMethod::Analytic,
    RpaGradientMethod::FiniteDifference {
        h: RpaGradientMethod::DEFAULT_FD_STEP,
    },
];

/// The bits of the energy, then of the gradient, of hydroxide / STO-3G.
fn run(route: impl Into<RpaGradientRoute>) -> Result<Vec<u64>, FerricError> {
    let mol = Molecule::parse_xyz("2\nhydroxide\nO 0 0 0\nH 0 0.1 0.96\n", -1, 1).unwrap();
    let cfg = PdepRpaConfig {
        frozen_core: 0,
        trunc_thresh: 0.0,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 4,
            u0: 0.5,
        },
        ..Default::default()
    };
    let (e, g) = total_rpa_gradient_by(
        &mol,
        &basis::bundled("sto-3g").unwrap(),
        &basis::bundled("cc-pvdz-ri").unwrap(),
        Operator::coulomb(),
        &cfg,
        route,
        &mut ScfWarmStart::new(false),
    )?;
    Ok(std::iter::once(e)
        .chain(g.iter().copied())
        .map(f64::to_bits)
        .collect())
}

#[test]
fn the_reference_runs_on_the_settings_handed_over() {
    let default = RhfConfig::gradient_reference(None).for_geometry_task();
    let two = RhfConfig {
        max_iter: 2,
        ..default.clone()
    };
    for method in METHODS {
        let on = |c: &RhfConfig| RpaGradientRoute::from(method).with_reference(c).unwrap();
        assert_eq!(run(method).unwrap(), run(on(&default)).unwrap());
        let e = run(on(&two)).expect_err("two iterations cannot converge");
        assert!(matches!(e, FerricError::ScfConvergence { .. }), "{e}");
    }
}

#[test]
fn an_embedding_field_is_refused() {
    let field = RhfConfig::gradient_reference(Some(ExternalPotential::default()));
    let e = RpaGradientRoute::from(RpaGradientMethod::Analytic)
        .with_reference(&field)
        .unwrap_err();
    assert!(e.to_string().contains("external potential"), "{e}");
}
