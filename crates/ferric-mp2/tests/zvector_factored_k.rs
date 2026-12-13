//! The RI-MP2 Z-vector on an RI-JK reference builds its response `K[D^z]`
//! factored (`ResponseJk::jk_factored`: `L_P = B_P C_o` once per solve, then
//! `4 naux n² o` flops per build) instead of on the density path
//! (`4 naux n³`). Same matrices to rounding, so the gradient must equal the
//! density-path gradient far inside the Z-vector tolerance and take the same
//! number of CPHF iterations.
//!
//! Bar 1e-10 Ha/Bohr: K differs by rounding (MEASURED 1.7e-16 relative at
//! n-octane/cc-pVDZ, `zvector_factored_k_probe.rs`), which the converged
//! solve carries into the gradient at the same relative size times the
//! response's condition (O(10) here), far below 1e-10. Reachability: the
//! factored builds happen in the first run and not in the forced one, and
//! the density-path run makes as many coupling builds as the factored one
//! (same iteration count).
//!
//! Mutation seen to fail (2026-12-05): the closed-shell half transform taken
//! of the occupied block shifted by one orbital (`c[:, 1..nocc+1]`): water
//! fc0 takes 11 coupling builds against the density path's 10 (the first
//! assertion it reaches).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::gradient::total_rimp2_gradient_on;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::u_rimp2_gradient::total_u_rimp2_gradient_with;
use ferric_scf::response_jk::{response_jk_builds_for_test, with_density_path_response_k_for_test};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::scf_jk::ScfJk;
use ferric_scf::warm_start::ScfWarmStart;
use ndarray::Array2;

const BAR: f64 = 1e-10;
const WATER: &str = "3\nwater, off C2v\nO 0.02 -0.01 0.117790\nH 0.0 0.785453 -0.451161\nH 0.03 -0.735453 -0.491161\n";
const OH: &str = "2\nOH\nO 0.0 0.0 0.0\nH 0.05 0.0 0.9697\n";

fn rijk() -> ScfJk {
    ScfJk::rijk(ferric_scf::FitBasis::bundled("def2-universal-jkfit").unwrap())
}

/// Run `grad` factored, then on the forced density path; assert the
/// reachability counts and return `(max |Δg|, max |g|)`.
fn factored_vs_density(label: &str, grad: impl Fn() -> (f64, Array2<f64>)) -> (f64, f64) {
    let (d0, f0) = response_jk_builds_for_test();
    let (e_f, g_f) = grad();
    let (d1, f1) = response_jk_builds_for_test();
    let (e_d, g_d) = with_density_path_response_k_for_test(&grad);
    let (d2, f2) = response_jk_builds_for_test();
    assert!(f1 > f0, "{label}: no factored build");
    assert_eq!(d1, d0, "{label}: the factored run used the density path");
    assert_eq!(f2, f1, "{label}: the forced run built factored");
    assert_eq!(
        d2 - d1,
        f1 - f0,
        "{label}: different CPHF coupling-build counts (iterations)"
    );
    assert_eq!(e_f.to_bits(), e_d.to_bits(), "{label}: energy");
    let diff = (&g_f - &g_d).iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = g_d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!(
        "{label}: max|g_factored - g_density| = {diff:.3e} (max|g| {scale:.3e}, {} builds)",
        f1 - f0
    );
    (diff, scale)
}

#[test]
fn closed_shell_factored_response_k_is_the_density_path_gradient() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = basis::bundled("cc-pvdz").unwrap();
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    for frozen_core in [0, 1] {
        let cfg = RiMp2Config {
            frozen_core,
            ..Default::default()
        };
        let (diff, scale) = factored_vs_density(&format!("water fc{frozen_core}"), || {
            total_rimp2_gradient_on(
                &mol,
                &obs,
                &aux,
                Operator::coulomb(),
                &cfg,
                None,
                &rijk(),
                &mut ScfWarmStart::new(false),
            )
            .unwrap()
        });
        assert!(scale > 1e-3, "vacuous: ~zero gradient");
        assert!(diff <= BAR, "water fc{frozen_core}: {diff:.3e}");
    }
}

#[test]
fn open_shell_factored_response_k_is_the_density_path_gradient() {
    let mol = Molecule::parse_xyz(OH, 0, 2).unwrap();
    let obs = basis::bundled("6-31g").unwrap();
    let aux = basis::bundled("cc-pvdz-ri").unwrap();
    let cfg = RiMp2Config::default();
    let (diff, scale) = factored_vs_density("OH", || {
        total_u_rimp2_gradient_with(
            &mol,
            &obs,
            &aux,
            Operator::coulomb(),
            &cfg,
            None,
            &rijk(),
            &mut ScfWarmStart::new(false),
            RhfConfig::default().with_density_conv(1e-10),
        )
        .unwrap()
    });
    assert!(scale > 1e-3, "vacuous: ~zero gradient");
    assert!(diff <= BAR, "OH: {diff:.3e}");
}
