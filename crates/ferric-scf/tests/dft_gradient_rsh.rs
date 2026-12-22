//! FD validation of the range-separated hybrid (RSH) KS gradient path.
//!
//! Uses bare wB97X (libxc HYB_GGA_XC_WB97X) — the non-V variant, identical
//! to wB97X-V in the RSH/exchange structure but **without VV10**. This lets
//! us validate the c_SR · K_SR(ω) + c_LR · K_LR(ω) gradient piece in isolation.
//! For wB97X: ω=0.3, α=1.0, β=-0.842 → c_SR = α+β ≈ 0.158, c_LR = α = 1.0.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::ks_gradient::ks_gradient_closed;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;
use rayon::prelude::*;

fn cfg() -> RhfConfig {
    RhfConfig::default()
        .with_xc("HYB_GGA_XC_WB97X")
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
}

fn fd_gradient(xyz: &str, basis_name: &str, delta: f64) -> Array2<f64> {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let natoms = mol.atoms.len();
    let mut grad = Array2::<f64>::zeros((natoms, 3));
    let bs = basis::bundled(basis_name).unwrap();
    let cfg = cfg();

    // Each (atom, coord) displacement pair is fully independent (each solve
    // clones the molecule and displaces its own copy -- no shared mutable
    // state) -- fan out over rayon. Each solve_rhf call still serializes its
    // own BLAS internally, so nesting under this outer iterator is safe (the
    // same pattern the production code uses, e.g. rimp2.rs's per-pair
    // parallelism over per-i BLAS3 GEMMs).
    let pairs: Vec<(usize, usize)> = (0..natoms)
        .flat_map(|a| (0..3).map(move |c| (a, c)))
        .collect();
    let results: Vec<((usize, usize), f64)> = pairs
        .par_iter()
        .map(|&(atom, coord)| {
            let mut mol_p = mol.clone();
            let mut mol_m = mol.clone();
            match coord {
                0 => {
                    mol_p.atoms[atom].x += delta;
                    mol_m.atoms[atom].x -= delta;
                }
                1 => {
                    mol_p.atoms[atom].y += delta;
                    mol_m.atoms[atom].y -= delta;
                }
                _ => {
                    mol_p.atoms[atom].zpos += delta;
                    mol_m.atoms[atom].zpos -= delta;
                }
            }
            let prep_p = PreparedBasis::new(&mol_p, &bs).unwrap();
            let bounds_p = SchwarzBounds::compute(Operator::coulomb(), &prep_p).unwrap();
            let res_p = solve_rhf(
                &ParallelContext::default(),
                &mol_p,
                &prep_p,
                Operator::coulomb(),
                &bounds_p,
                &cfg,
            )
            .unwrap();
            let prep_m = PreparedBasis::new(&mol_m, &bs).unwrap();
            let bounds_m = SchwarzBounds::compute(Operator::coulomb(), &prep_m).unwrap();
            let res_m = solve_rhf(
                &ParallelContext::default(),
                &mol_m,
                &prep_m,
                Operator::coulomb(),
                &bounds_m,
                &cfg,
            )
            .unwrap();
            ((atom, coord), (res_p.energy - res_m.energy) / (2.0 * delta))
        })
        .collect();
    for ((atom, coord), g) in results {
        grad[(atom, coord)] = g;
    }
    grad
}

fn run_case(label: &str, xyz: &str, basis_name: &str, tol: f64) {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let bs = basis::bundled(basis_name).unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = cfg();
    let res = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg).unwrap();
    let g_ana = ks_gradient_closed(
        &mol,
        &prep,
        &bs,
        op,
        &bounds,
        "HYB_GGA_XC_WB97X",
        &res,
        None,
    )
    .unwrap();
    let g_fd = fd_gradient(xyz, basis_name, 5e-4);

    eprintln!("=== {label} wB97X (RSH) gradient analytic vs FD ===");
    let mut max_diff = 0.0_f64;
    for a in 0..mol.atoms.len() {
        for c in 0..3 {
            let diff = (g_ana[(a, c)] - g_fd[(a, c)]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            eprintln!(
                "  atom={a} coord={c}: ana={:+.6e} fd={:+.6e} diff={:.2e}",
                g_ana[(a, c)],
                g_fd[(a, c)],
                diff
            );
        }
    }
    eprintln!("  max diff: {max_diff:.2e}, tol: {tol:.0e}");
    for a in 0..mol.atoms.len() {
        for c in 0..3 {
            let diff = (g_ana[(a, c)] - g_fd[(a, c)]).abs();
            assert!(diff < tol, "{label}: atom={a} coord={c} diff={diff:.2e}");
        }
    }
}

#[test]
fn wb97x_gradient_h2_sto3g_vs_fd() {
    run_case("H2/sto-3g", "2\nH2\nH 0 0 0\nH 0 0 0.74\n", "sto-3g", 1e-3);
}

#[test]
fn wb97x_gradient_h2o_sto3g_vs_fd() {
    run_case(
        "H2O/sto-3g",
        "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
        "sto-3g",
        2e-3,
    );
}

#[test]
fn wb97x_gradient_h2_ccpvdz_vs_fd() {
    run_case(
        "H2/cc-pVDZ",
        "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
        "cc-pvdz",
        1e-3,
    );
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn wb97x_gradient_h2o_ccpvdz_vs_fd() {
    run_case(
        "H2O/cc-pVDZ",
        "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
        "cc-pvdz",
        2e-3,
    );
}
