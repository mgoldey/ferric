//! The named constructors and `with_*` setters that replaced the struct
//! literals outside this crate (roadmap item 11(a)) reproduce those
//! literals field for field. `RhfConfig` has no `PartialEq`, so configs
//! compare through their `Debug` text (every field; f64 in shortest
//! round-trip form).
use super::*;
use crate::cosx_k::CosxConfig;
use crate::df_j::RiJPrecision;
use ferric_core::external_potential::{ExternalPotential, PointCharge};
use ferric_dft::grid::AtomicGridConfig;

fn assert_same(old: &RhfConfig, new: &RhfConfig) {
    assert_eq!(format!("{old:?}"), format!("{new:?}"));
}

fn field() -> ExternalPotential {
    ExternalPotential {
        point_charges: vec![PointCharge {
            q: -0.5,
            x: 1.0,
            y: 2.0,
            z: 3.0,
        }],
        field: Some([0.0, 0.0, 1e-3]),
        ..Default::default()
    }
}

/// The Gamma-point configs (`GammaRksConfig::new`, `GammaUhfConfig` /
/// `GammaRohfConfig::default`) and the CLI / Python periodic helpers.
#[test]
fn periodic_is_the_core_guess_literal() {
    for (density_conv, max_iter) in [(1e-10, 200), (3e-7, 17)] {
        let old = RhfConfig {
            use_sad_guess: false,
            density_conv,
            max_iter,
            ..Default::default()
        };
        assert_same(&old, &RhfConfig::periodic(density_conv, max_iter));
    }
}

/// The gradient / geometry-task reference SCFs of ferric-mp2,
/// ferric-rpa and the Python geometry drivers.
#[test]
fn gradient_reference_is_the_tight_density_literal() {
    for ext in [None, Some(field())] {
        let old = RhfConfig {
            density_conv: 1e-9,
            external_potential: ext.clone(),
            ..Default::default()
        };
        assert_same(&old, &RhfConfig::gradient_reference(ext));
    }
}

/// Each setter, applied alone, is the one-field struct update it
/// replaces, from the defaults and from a non-default base, so a setter
/// that also wrote another field would fail here.
#[test]
fn each_setter_is_its_one_field_struct_update() {
    use crate::options::{Guess, Stability};
    type Case = (
        &'static str,
        fn(RhfConfig) -> RhfConfig,
        fn(RhfConfig) -> RhfConfig,
    );
    fn grid() -> AtomicGridConfig {
        AtomicGridConfig {
            n_radial: 30,
            n_angular: 50,
            ..Default::default()
        }
    }
    fn cosx() -> CosxConfig {
        CosxConfig {
            overlap_fit: !CosxConfig::default().overlap_fit,
            ..CosxConfig::default()
        }
    }
    fn dm() -> Array2<f64> {
        Array2::from_shape_fn((2, 2), |(i, j)| (i + 2 * j) as f64 * 0.25)
    }
    let cases: Vec<Case> = vec![
        (
            "max_iter",
            |b| RhfConfig { max_iter: 77, ..b },
            |b| b.with_max_iter(77),
        ),
        (
            "energy_conv",
            |b| RhfConfig {
                energy_conv: 1e-7,
                ..b
            },
            |b| b.with_energy_conv(1e-7),
        ),
        (
            "density_conv",
            |b| RhfConfig {
                density_conv: 3e-9,
                ..b
            },
            |b| b.with_density_conv(3e-9),
        ),
        (
            "level_shift",
            |b| RhfConfig {
                level_shift: 0.25,
                ..b
            },
            |b| b.with_level_shift(0.25),
        ),
        (
            "level_shift 0",
            |b| RhfConfig {
                level_shift: 0.0,
                ..b
            },
            |b| b.with_level_shift(0.0),
        ),
        (
            "verbose",
            |b| RhfConfig { verbose: true, ..b },
            |b| b.with_verbose(true),
        ),
        (
            "check_stability",
            |b| RhfConfig {
                check_stability: true,
                ..b
            },
            |b| b.with_check_stability(true),
        ),
        (
            "cosx",
            |b| RhfConfig { cosx: cosx(), ..b },
            |b| b.with_cosx(cosx()),
        ),
        (
            "xc",
            |b| RhfConfig {
                xc: Some("PBE0".to_string()),
                ..b
            },
            |b| b.with_xc("PBE0"),
        ),
        (
            "df_j_aux",
            |b| RhfConfig {
                df_j_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
                ..b
            },
            |b| b.with_df_j_aux(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
        ),
        (
            "df_k_aux",
            |b| RhfConfig {
                df_k_aux: Some(crate::options::AuxBasis::Off),
                ..b
            },
            |b| b.with_df_k_aux(crate::options::AuxBasis::Off),
        ),
        (
            "k_builder",
            |b| RhfConfig {
                k_builder: Some(KBuilderKind::Cosx),
                ..b
            },
            |b| b.with_k_builder(KBuilderKind::Cosx),
        ),
        (
            "ri_j_precision",
            |b| RhfConfig {
                ri_j_precision: Some(RiJPrecision::F64),
                ..b
            },
            |b| b.with_ri_j_precision(RiJPrecision::F64),
        ),
        (
            "dft_grid",
            |b| RhfConfig {
                dft_grid: Some(grid()),
                ..b
            },
            |b| b.with_dft_grid(grid()),
        ),
        (
            "guess core",
            |b| RhfConfig {
                use_sad_guess: false,
                ..b
            },
            |b| b.with_guess(Guess::Core),
        ),
        (
            "guess sad",
            |b| RhfConfig {
                use_sad_guess: true,
                ..b
            },
            |b| b.with_guess(Guess::Sad),
        ),
        (
            "init_guess_density",
            |b| RhfConfig {
                init_guess_density: Some(dm()),
                ..b
            },
            |b| b.with_init_guess_density(dm()),
        ),
        (
            "external_potential",
            |b| RhfConfig {
                external_potential: Some(field()),
                ..b
            },
            |b| b.with_external_potential(field()),
        ),
        (
            "external_potential Some",
            |b| RhfConfig {
                external_potential: Some(field()),
                ..b
            },
            |b| b.with_external_potential(Some(field())),
        ),
        (
            "external_potential None",
            |b| RhfConfig {
                external_potential: None,
                ..b
            },
            |b| b.with_external_potential(None),
        ),
        (
            "mom_after_iter",
            |b| RhfConfig {
                mom_after_iter: 5,
                ..b
            },
            |b| b.with_mom_after_iter(5),
        ),
        (
            "stability off",
            |b| RhfConfig {
                check_stability: false,
                scf_stability_descent: false,
                ..b
            },
            |b| b.with_stability(Stability::Off),
        ),
        (
            "stability check",
            |b| RhfConfig {
                check_stability: true,
                scf_stability_descent: false,
                ..b
            },
            |b| b.with_stability(Stability::Check),
        ),
        (
            "stability descend",
            |b| RhfConfig {
                check_stability: true,
                scf_stability_descent: true,
                ..b
            },
            |b| b.with_stability(Stability::Descend),
        ),
    ];
    // A base where every field a setter writes differs from its default
    // and from the value the cases write.
    let mut other = RhfConfig::periodic(1e-10, 50)
        .with_energy_conv(2e-4)
        .with_level_shift(0.5)
        .with_xc("B3LYP")
        .with_df_j_aux(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
        .with_df_k_aux(crate::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
        .with_k_builder(KBuilderKind::Link)
        .with_ri_j_precision(RiJPrecision::F32)
        .with_external_potential(ExternalPotential::default())
        .with_mom_after_iter(2)
        .with_stability(Stability::Descend)
        .with_init_guess_density(Array2::zeros((2, 2)));
    other.meta_gga_auto_level_shift = false;
    other.dft_grid = Some(AtomicGridConfig::default());
    for base in [RhfConfig::default(), other] {
        for (name, old, new) in &cases {
            assert_eq!(
                format!("{:?}", old(base.clone())),
                format!("{:?}", new(base.clone())),
                "{name}"
            );
        }
    }
}
