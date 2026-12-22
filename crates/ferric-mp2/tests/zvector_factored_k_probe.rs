//! Probe (not a gate): per-iteration cost of the RI-K build the MP2 Z-vector
//! makes, `K[D^z]` with `D^z = X C_oᵀ + C_o Xᵀ`, `X = C_v Z`, on the density
//! path (`DfK::build`, what `ResponseJk::jk_with_pool` runs today) vs the
//! factored path (`DfK::occupied_half_transform` once +
//! `DfK::build_factored_many` per iteration). Octane/cc-pVDZ with the
//! cc-pVTZ-JKFIT reference tensor; random orbitals of the right shapes (the
//! flop counts depend only on the shapes). `#[ignore]`; run with
//! `--ignored --nocapture`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_k::DfK;
use ferric_scf::fock::KBuilder;
use ndarray::Array2;
use std::time::Instant;

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
}

#[test]
#[ignore]
fn zvector_k_density_vs_factored_octane() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/alkane_8.xyz"
    );
    let mol = Molecule::load_xyz(path).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvtz-jkfit").unwrap()).unwrap();
    let n = obs.nbasis();
    let nocc = (mol.nelec() / 2) as usize;
    let nvir = n - nocc;
    let mut seed = 7u64;
    let c_o = Array2::from_shape_fn((n, nocc), |_| lcg(&mut seed));
    let c_v = Array2::from_shape_fn((n, nvir), |_| lcg(&mut seed));
    let z = Array2::from_shape_fn((nvir, nocc), |_| 1e-2 * lcg(&mut seed));
    let x = c_v.dot(&z);
    let t = x.dot(&c_o.t());
    let d = &t + &t.t();

    let t0 = Instant::now();
    let mut dfk = DfK::new(
        Operator::coulomb(),
        &obs,
        &aux,
        ferric_core::memory::resolve_budget_bytes(None),
    )
    .unwrap();
    eprintln!(
        "octane n={n} nocc={nocc} naux={}: DfK set-up {:.3} s",
        aux.nbasis(),
        t0.elapsed().as_secs_f64()
    );
    let mut k_dens = Array2::zeros((n, n));
    let mut dens = Vec::new();
    for _ in 0..3 {
        k_dens.fill(0.0);
        let t = Instant::now();
        dfk.build(&d, &mut k_dens).unwrap();
        dens.push(t.elapsed().as_secs_f64());
    }
    let t = Instant::now();
    let half = dfk.occupied_half_transform(c_o.view()).unwrap();
    let half_s = t.elapsed().as_secs_f64();
    let mut fact = Vec::new();
    let mut k_fact = Array2::zeros((n, n));
    for _ in 0..3 {
        let t = Instant::now();
        k_fact = dfk.build_factored_many(&half, &[&x]).unwrap().remove(0);
        fact.push(t.elapsed().as_secs_f64());
    }
    let kmax = k_dens.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let diff = (&k_dens - &k_fact)
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!("K density path per build (s): {dens:.3?}");
    eprintln!("K factored per build (s):     {fact:.3?}  (+ half transform {half_s:.3} s once)");
    eprintln!(
        "max|K_dens - K_fact| = {diff:.3e} (max|K| {kmax:.3e}, rel {:.2e})",
        diff / kmax
    );
}
