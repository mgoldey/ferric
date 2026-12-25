//! The Gamma RS-GDF exchange (`RsGdfK::build`) takes the occupied-orbital
//! route inside `build`: `D = X₊X₊ᵀ − X₋X₋ᵀ` by an eigh, then
//! `K = Σ_a (B_a X)(B_a X)ᵀ` (about `nao / r` cheaper), falling back to the
//! density route `Σ_a B_a D B_aᵀ` when `D` has no cheap factor.
//!
//! Anchors (the density route is the independent construction):
//! * `factor_route_is_the_density_route_to_rounding` — on a real B, a
//!   rank-3 PSD density and a rank-3 INDEFINITE one (exercising `X₋`): every
//!   K element within 1e3 ε max|K| of the density route, and bitwise across
//!   1/2/6 threads.
//! * `rhf_energy_through_the_factor_route_is_the_density_route` — Gamma RHF
//!   with exxdiv none and ewald (the Madelung term stays on the factor
//!   route): energies within 1e-10 Ha of the forced density route.
//!
//! Artifact hypothesis: a factorisation that drops real eigenvalues (or the
//! negative part) gives a cheaper K that is off by far more than rounding in
//! the max element while the PSD energy may still look close; hence the
//! element-wise bar and the indefinite density.
//!
//! Mutations (2026-12-05): the negative part dropped (sign of X₋ term +1),
//! and the (a, μ) permutation skipped: both FAIL the element-wise anchor.

mod common;

use common::*;
use ferric_core::basis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::hcore::{periodic_hcore, PeriodicHcoreConfig};
use ferric_pbc::rsgdf::{exchange_factor_and_density, RsGdf, RsGdfConfig};
use ndarray::Array2;

fn cfg(exxdiv: ExxDiv) -> RsGdfConfig {
    RsGdfConfig {
        omega: 1.0,
        exxdiv,
        ..Default::default()
    }
}

fn low_rank(n: usize, signs: &[f64]) -> Array2<f64> {
    let mut d = Array2::<f64>::zeros((n, n));
    for (c, s) in signs.iter().enumerate() {
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * (c + 2)) as f64 * 0.37 + c as f64).sin() * 0.5)
            .collect();
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] += s * x[i] * x[j];
            }
        }
    }
    d
}

#[test]
fn factor_route_is_the_density_route_to_rounding() {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, &pyscf_631g_h());
    let n = prep.nbasis();
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let hc = periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(0.8)).unwrap();
    let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &cfg(ExxDiv::None)).unwrap();
    assert!(n >= 8, "nao = {n}: need rank 3 < 3 nao / 4");
    for (tag, signs) in [
        ("psd", vec![2.0, 1.0, 0.5]),
        ("indefinite", vec![2.0, -1.0, 0.7]),
    ] {
        let d = low_rank(n, &signs);
        let runs: Vec<[Array2<f64>; 2]> = [1usize, 2, 6]
            .iter()
            .map(|&t| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build()
                    .unwrap()
                    .install(|| exchange_factor_and_density(&gdf.b().unwrap().to_owned(), &d))
                    .unwrap()
                    .expect("rank-3 density has a factor")
            })
            .collect();
        let [kf, kd] = &runs[0];
        let kmax = kd.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(kmax > 0.0);
        let err = max_abs_diff(kf, kd);
        eprintln!("{tag}: max |K_factor - K_density| = {err:e}, max|K| = {kmax:e}");
        assert!(
            err <= 1e3 * f64::EPSILON * kmax,
            "{tag}: factor route off by {err:e} (bar {:e})",
            1e3 * f64::EPSILON * kmax
        );
        for [k, _] in &runs[1..] {
            assert!(
                k.iter()
                    .zip(kf.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{tag}: factor route not bitwise across threads"
            );
        }
    }
}

#[test]
fn rhf_energy_through_the_factor_route_is_the_density_route() {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, &pyscf_631g_h());
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let hc = periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(0.8)).unwrap();
    for exxdiv in [ExxDiv::None, ExxDiv::Ewald] {
        let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &cfg(exxdiv)).unwrap();
        let ef = gamma_rhf_jk(
            &cell,
            &prep,
            &hc,
            Box::new(gdf.j_builder()),
            Box::new(gdf.k_builder()),
        )
        .energy;
        let ed = gamma_rhf_jk(
            &cell,
            &prep,
            &hc,
            Box::new(gdf.j_builder()),
            Box::new(gdf.k_builder().with_density_route(true)),
        )
        .energy;
        eprintln!(
            "{exxdiv:?}: factor {ef:.14} density {ed:.14} diff {:e}",
            ef - ed
        );
        assert!((ef - ed).abs() < 1e-10, "{exxdiv:?}: {ef} vs {ed}");
        if exxdiv == ExxDiv::Ewald {
            assert!(gdf.madelung() != 0.0, "ewald must carry a Madelung term");
        }
    }
}
