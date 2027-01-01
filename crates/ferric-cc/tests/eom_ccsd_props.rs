//! EOM-CCSD singlet transition properties (`ferric_cc::eom_ccsd_props`).
//!
//! # What is checked
//!
//! 1. The left product is the transpose of the right product, column by column,
//!    on distorted water / 6-31G (no symmetry to make a term vanish).
//! 2. `scripts/validation/gen_eom_ccsd_props.py` references on like-for-like DF
//!    integrals, stored in
//!    `testdata/reference/validation/eom_ccsd_props/`:
//!    * two correlated electrons (H2, HeH+, LiH with 1s frozen): full CI, where
//!      CCSD is exact;
//!    * H2O / STO-3G and LiH / 6-31G: the moments built from operators in the
//!      determinant space, which shares no intermediate with ferric;
//!    * the ground-state dipole against PySCF's Lambda density (itself checked
//!      there against a finite field), also on H2O / 6-31G.
//!
//!    Degenerate roots are compared by their sums.
//! 3. Left and right eigenvalues agree and `l_k · r_m = δ_km`.
//!
//! # Bars
//!
//! The Davidson residual is 1e-9 and the CCSD energy change 1e-12; the moments
//! are first order in both errors. Bars: ω 1e-7 Ha, moment products and f 1e-6,
//! ground dipole 1e-6 a.u.
//!
//! # Mutations (run by hand)
//!
//! Recorded on each test.

use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::eom_ccsd::{eom_ccsd_singlets, EomCcsdConfig, EomCcsdOperator, EomCcsdResult};
use ferric_cc::{CcConfig, CcResult};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use serde_json::Value;
use std::path::PathBuf;

struct Case {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ScfResult,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn case(xyz_name: &str, basis_name: &str, charge: i32) -> Case {
    let path = root().join(format!("testdata/molecules/validation/{xyz_name}.xyz"));
    let xyz = std::fs::read_to_string(&path).unwrap();
    let mol = Molecule::parse_xyz(&xyz, charge, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(rhf.converged);
    Case {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

fn ccsd(c: &Case, frozen_core: usize) -> CcResult {
    let cfg = CcConfig {
        max_iter: 200,
        energy_conv: 1e-12,
        frozen_core,
        ..Default::default()
    };
    ccsd_closed_shell(&c.mol, &c.obs, &c.dfbs, Operator::coulomb(), &c.rhf, &cfg).unwrap()
}

fn solve(c: &Case, cc: &CcResult, frozen_core: usize, n_roots: usize) -> EomCcsdResult {
    let cfg = EomCcsdConfig {
        n_roots,
        conv_tol: 1e-9,
        max_iter: 300,
        properties: true,
        ..Default::default()
    };
    let op = Operator::coulomb();
    eom_ccsd_singlets(&c.mol, &c.obs, &c.dfbs, op, &c.rhf, cc, frozen_core, &cfg).unwrap()
}

/// Mutation: the sign of the `ni_bar -= yy·t2` term of `sigma_transpose`
/// (`eom_ccsd_left.rs`) fails the assertion.
#[test]
fn left_product_is_the_transpose_of_the_right_one() {
    let c = case("h2o_distorted", "6-31g", 0);
    let cc = ccsd(&c, 0);
    let opr = EomCcsdOperator::new(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        &c.rhf,
        cc.t1.as_ref().unwrap(),
        &cc.t2,
        0,
        1,
        None,
        None,
    )
    .unwrap();
    let a = opr.dense().unwrap();
    let at = opr.dense_left().unwrap();
    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let worst = (&at - &a.t()).iter().fold(0.0f64, |m, x| m.max(x.abs()));
    println!(
        "dim {}: max |A_left - A^T| = {worst:.3e} (max |A| = {scale:.2e})",
        opr.dim()
    );
    assert!(
        worst < 1e-11,
        "left product is not the transpose: {worst:e}"
    );
}

/// Running maximum of `|diff|` that refuses a non-finite difference:
/// `f64::max` returns the other operand for NaN, which would read as zero error.
fn max_finite(acc: f64, diff: f64) -> f64 {
    assert!(
        diff.is_finite(),
        "non-finite difference in an error reduction"
    );
    acc.max(diff.abs())
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Compare one reference file; returns `(max |dω|, max |d moment product|,
/// max |df|, max |dμ|)`.
fn against_reference(name: &str, xyz: &str, basis_name: &str) -> (f64, f64, f64, f64) {
    let path = root().join(format!(
        "testdata/reference/validation/eom_ccsd_props/{name}_{basis_name}.json"
    ));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let charge = r["charge"].as_i64().unwrap() as i32;
    let frozen = r["frozen_core"].as_u64().unwrap() as usize;
    let c = case(xyz, basis_name, charge);
    let cc = ccsd(&c, frozen);
    let e_ref = r["ccsd"]["e_corr"].as_f64().unwrap();
    assert!(
        (cc.correlation_energy - e_ref).abs() < 1e-8,
        "{name}: E_corr {} vs {e_ref}",
        cc.correlation_energy
    );
    let groups = r["groups"].as_array().unwrap();
    let n_roots: usize = groups
        .iter()
        .map(|g| g["degeneracy"].as_u64().unwrap() as usize)
        .sum();
    let eom = solve(&c, &cc, frozen, n_roots.max(1));
    let props = eom.properties.as_ref().unwrap();

    let mu_ref = floats(&r["ground_state_dipole"]);
    let dmu = (0..3)
        .map(|x| (props.ground_state_dipole[x] - mu_ref[x]).abs())
        .fold(0.0f64, max_finite);

    let (mut dw, mut dm, mut df) = (0.0f64, 0.0f64, 0.0f64);
    let mut k = 0;
    for g in groups {
        let deg = g["degeneracy"].as_u64().unwrap() as usize;
        let omega = g["omega"].as_f64().unwrap();
        let mut moments = [0.0f64; 3];
        let mut f = 0.0;
        for root in k..k + deg {
            dw = max_finite(dw, eom.excitation_energies[root] - omega);
            f += props.oscillator_strengths[root];
            for (x, m) in moments.iter_mut().enumerate() {
                *m += props.transition_dipoles[root][x] * props.transition_dipoles_left[root][x];
            }
        }
        for (m, mr) in moments.iter().zip(floats(&g["moment_products"])) {
            dm = max_finite(dm, m - mr);
        }
        df = max_finite(df, f - g["oscillator_strength"].as_f64().unwrap());
        k += deg;
    }
    println!(
        "{name}/{basis_name}: roots {n_roots}, |dω| {dw:.2e}, |dM| {dm:.2e}, |df| {df:.2e}, \
         |dμ| {dmu:.2e}; μ = {:?}; f = {:?}",
        props.ground_state_dipole, props.oscillator_strengths
    );
    (dw, dm, df, dmu)
}

fn assert_reference(name: &str, xyz: &str, basis_name: &str) {
    let (dw, dm, df, dmu) = against_reference(name, xyz, basis_name);
    assert!(dw < 1e-7, "{name}: omega off by {dw:e}");
    assert!(dm < 1e-6, "{name}: moment products off by {dm:e}");
    assert!(df < 1e-6, "{name}: oscillator strengths off by {df:e}");
    assert!(dmu < 1e-6, "{name}: ground dipole off by {dmu:e}");
}

/// Mutations: each of dropping the `z·Ω_V1` term, dropping the
/// `(λ·r)(λ·Ω_V)` term and dropping the diagonal doubling of `z_singles`
/// fails this test (`h2` for the first and third; `heh` for the second,
/// which `h2` does not see).
#[test]
fn two_electrons_equal_full_ci() {
    assert_reference("h2", "h2", "cc-pvdz");
    assert_reference("heh", "heh", "cc-pvdz");
    assert_reference("lih_fc1", "lih", "6-31g");
}

/// Mutation: the sign of the `F̃_mi` term of `omega_v` fails here.
#[test]
fn many_electrons_equal_the_determinant_space_construction() {
    assert_reference("h2o", "h2o", "sto-3g");
    assert_reference("lih", "lih", "6-31g");
}

#[test]
fn water_lambda_dipole_equals_pyscf() {
    assert_reference("h2o", "h2o", "6-31g");
}

/// Left and right roots are the same, and the vectors are biorthonormal,
/// including within LiH's degenerate pairs.
///
/// Mutation: skipping the recombination in `biorthonormalise` fails the
/// `δ_km` assertion.
#[test]
fn left_and_right_vectors_are_biorthonormal() {
    let c = case("lih", "6-31g", 0);
    let cc = ccsd(&c, 0);
    let eom = solve(&c, &cc, 0, 6);
    let props = eom.properties.as_ref().unwrap();
    let mut dw = 0.0f64;
    let mut overlap = 0.0f64;
    for k in 0..6 {
        dw = max_finite(
            dw,
            eom.excitation_energies[k] - props.left_excitation_energies[k],
        );
        for m in 0..6 {
            let dot: f64 = props.l1[k]
                .iter()
                .zip(eom.r1[m].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                + props.l2[k]
                    .iter()
                    .zip(eom.r2[m].iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            let want = if k == m { 1.0 } else { 0.0 };
            overlap = max_finite(overlap, dot - want);
        }
    }
    println!(
        "left/right: max |dω| = {dw:.2e}, max |<l_k|r_m> - δ| = {overlap:.2e}, Lambda residual \
         {:.2e}",
        props.lambda_residual
    );
    assert!(dw < 1e-8, "left and right roots differ by {dw:e}");
    assert!(overlap < 1e-6, "vectors are not biorthonormal: {overlap:e}");
}
