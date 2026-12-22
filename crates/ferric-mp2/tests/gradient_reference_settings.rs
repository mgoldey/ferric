//! The reference SCF of the RI-MP2-family gradients runs on the settings
//! `ScfJk::with_reference` hands it (CLI `[scf]`), and the default settings,
//! handed over explicitly, change no bit of the energy or the gradient.
//!
//! HOW THIS FAILS IF BROKEN: a driver that builds its own reference config
//! converges under `max_iter = 2`.

use ferric_core::basis;
use ferric_core::error::FerricError;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::attenuated::AttenuatedMp2Config;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::scs::{ScsMp2Config, ScsMp2TerfcConfig};
use ferric_scf::options::ScfOptions;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::scf_jk::ScfJk;
use ferric_scf::warm_start::ScfWarmStart;
use ferric_scf::FitBasis;

/// The energy, then the gradient, of `kind` on water (closed shell) or OH.
fn run(kind: &str, open: bool, jk: &ScfJk) -> Result<Vec<f64>, FerricError> {
    let (xyz, mult) = if open {
        ("2\nOH\nO 0.0 0.0 0.0\nH 0.03 0.0 0.98\n", 2)
    } else {
        (
            "3\nwater\nO 0.02 -0.01 0.117790\nH 0.0 0.785453 -0.451161\nH 0.03 -0.735453 -0.491161\n",
            1,
        )
    };
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let (m, warm) = (&mol, &mut ScfWarmStart::new(false));
    let (bs, aux) = (
        &basis::bundled("sto-3g").unwrap(),
        &basis::bundled("cc-pvdz-ri").unwrap(),
    );
    use ferric_mp2::{att_rimp2_gradient as att, gradient as g, u_rimp2_gradient as u};
    let two = ferric_mp2::scs_2terfc_gradient::total_scs_mp2_2terfc_gradient_on;
    let u_two = ferric_mp2::scs_2terfc_gradient::total_u_scs_mp2_2terfc_gradient_on;
    let op = Operator::coulomb();
    let (ri, scs) = (&RiMp2Config::default(), &ScsMp2Config::default());
    let (erfc, terfc) = (
        &AttenuatedMp2Config::default(),
        &ScsMp2TerfcConfig::default(),
    );
    let (e, grad) = match (kind, open) {
        ("rimp2", false) => g::total_rimp2_gradient_on(m, bs, aux, op, ri, None, jk, warm),
        ("rimp2", true) => u::total_u_rimp2_gradient_on(m, bs, aux, op, ri, None, jk, warm),
        ("scs-mp2", false) => g::total_scs_mp2_gradient_on(m, bs, aux, scs, None, jk, warm),
        ("scs-mp2", true) => u::total_u_scs_mp2_gradient_on(m, bs, aux, scs, None, jk, warm),
        ("att-rimp2", false) => att::total_att_rimp2_gradient_on(m, bs, aux, erfc, None, jk, warm),
        ("att-rimp2", true) => att::total_u_att_rimp2_gradient_on(m, bs, aux, erfc, None, jk, warm),
        ("scs-mp2-2terfc", false) => two(m, bs, aux, terfc, None, jk, warm),
        ("scs-mp2-2terfc", true) => u_two(m, bs, aux, terfc, None, jk, warm),
        _ => unreachable!("{kind}"),
    }?;
    Ok(std::iter::once(e).chain(grad.iter().copied()).collect())
}

const KINDS: [&str; 4] = ["rimp2", "scs-mp2", "att-rimp2", "scs-mp2-2terfc"];

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_default_settings_handed_over_change_no_bit() {
    let lowered = ScfOptions::default()
        .for_gradient_reference()
        .into_rhf_config(ferric_scf::df_j::RiJTask::Geometry)
        .unwrap();
    assert_eq!(
        format!("{lowered:?}"),
        format!(
            "{:?}",
            RhfConfig::gradient_reference(None).for_geometry_task()
        )
    );
    let fit = FitBasis::bundled("def2-universal-jkfit").unwrap();
    for (route, jk) in [("exact", ScfJk::exact()), ("rijk", ScfJk::rijk(fit))] {
        let handed = jk.clone().with_reference(&lowered).unwrap();
        for open in [false, true] {
            assert_eq!(
                bits(&run("rimp2", open, &jk).unwrap()),
                bits(&run("rimp2", open, &handed).unwrap()),
                "{route}, open shell: {open}"
            );
        }
    }
}

#[test]
fn an_unconverged_reference_is_the_scf_error_on_every_driver() {
    let two = RhfConfig {
        max_iter: 2,
        ..RhfConfig::gradient_reference(None)
    };
    let jk = ScfJk::exact().with_reference(&two).unwrap();
    for kind in KINDS {
        for open in [false, true] {
            let e = run(kind, open, &jk).expect_err(kind);
            assert!(
                matches!(e, FerricError::ScfConvergence { .. }),
                "{kind}, open shell {open}: {e}"
            );
        }
    }
}

#[test]
fn a_tighter_density_conv_moves_the_reference() {
    let at = |density_conv: f64| {
        let c = RhfConfig {
            density_conv,
            ..RhfConfig::gradient_reference(None)
        };
        run("rimp2", false, &ScfJk::exact().with_reference(&c).unwrap()).unwrap()
    };
    let (tight, default, loose) = (at(1e-10), at(1e-9), at(1e-4));
    assert_ne!(bits(&default), bits(&loose));
    let error = |v: &[f64]| {
        v.iter()
            .zip(&tight)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    assert!(
        error(&default) < error(&loose),
        "{:e} vs {:e}",
        error(&default),
        error(&loose)
    );
}
