//! The two PDEP eigensolvers, `Eigensolver::Dense` (the default) and
//! `Eigensolver::Projected` on the whole space, give the same RPA correlation
//! energy: within 1e-9 Ha for H₂O/cc-pVDZ and 1e-7 Ha for H₂O/aug-cc-pVTZ
//! (naux=198).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{Eigensolver, QuadratureConfig, QuadratureScheme};
use ferric_rpa::{run_pdep_rpa, PdepRpaConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use std::time::Instant;

fn setup(
    xyz: &str,
    obs_name: &str,
    dfbs_name: &str,
) -> (Molecule, PreparedBasis, PreparedBasis, Operator, ScfResult) {
    let ctx = ParallelContext::default();
    let mol = Molecule::load_xyz(xyz).unwrap();
    let obs_bs = basis::bundled(obs_name).unwrap();
    let dfbs_bs = basis::bundled(dfbs_name).unwrap();
    let op = Operator::coulomb();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &dfbs_bs).unwrap();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    (mol, obs, dfbs, op, rhf)
}

fn pyscf_compat_config(n_quad: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: n_quad,
            u0: 0.5,
        },
        frozen_core: 0,
        trunc_thresh: 0.0,
        ..Default::default()
    }
}

#[test]
fn h2o_cc_pvdz_dense_matches_projected() {
    let (mol, obs, dfbs, op, rhf) = setup(
        "../../testdata/molecules/water.xyz",
        "cc-pvdz",
        "cc-pvdz-ri",
    );

    let mut cfg_proj = pyscf_compat_config(40);
    cfg_proj.eigensolver = Eigensolver::Projected;
    let t0 = Instant::now();
    let r_proj = run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg_proj).unwrap();
    let dt_proj = t0.elapsed();

    let mut cfg_dense = pyscf_compat_config(40);
    cfg_dense.eigensolver = Eigensolver::Dense;
    let t0 = Instant::now();
    let r_dense = run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg_dense).unwrap();
    let dt_dense = t0.elapsed();

    let diff = (r_proj.e_rpa - r_dense.e_rpa).abs();
    println!(
        "H2O/cc-pVDZ Projected E_c={:.12} ({:?}, M={}); Dense E_c={:.12} ({:?}, M={}); |Δ| = {:.2e}",
        r_proj.e_rpa,
        dt_proj,
        r_proj.n_eigenpotentials,
        r_dense.e_rpa,
        dt_dense,
        r_dense.n_eigenpotentials,
        diff,
    );
    assert!(
        diff < 1e-9,
        "Dense vs Projected energy disagreement on H2O/cc-pVDZ: |Δ| = {:.2e} > 1e-9",
        diff
    );
}

#[test]
fn h2o_aug_cc_pvtz_dense_matches_projected() {
    // Larger system: aug-cc-pVTZ on water (naux=198). Looser threshold (1e-7 Ha)
    // on the larger, worse conditioned basis.
    let (mol, obs, dfbs, op, rhf) = setup(
        "../../testdata/molecules/water.xyz",
        "aug-cc-pvtz",
        "aug-cc-pvtz-rifit",
    );

    let mut cfg_proj = pyscf_compat_config(40);
    cfg_proj.eigensolver = Eigensolver::Projected;
    let t0 = Instant::now();
    let r_proj = run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg_proj).unwrap();
    let dt_proj = t0.elapsed();

    let mut cfg_dense = pyscf_compat_config(40);
    cfg_dense.eigensolver = Eigensolver::Dense;
    let t0 = Instant::now();
    let r_dense = run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg_dense).unwrap();
    let dt_dense = t0.elapsed();

    let diff = (r_proj.e_rpa - r_dense.e_rpa).abs();
    println!(
        "H2O/aug-cc-pVTZ Projected E_c={:.12} ({:?}, M={}); Dense E_c={:.12} ({:?}, M={}); |Δ| = {:.2e}",
        r_proj.e_rpa,
        dt_proj,
        r_proj.n_eigenpotentials,
        r_dense.e_rpa,
        dt_dense,
        r_dense.n_eigenpotentials,
        diff,
    );
    assert!(
        diff < 1e-7,
        "Dense vs Projected energy disagreement on H2O/aug-cc-pVTZ: |Δ| = {:.2e} > 1e-7",
        diff
    );
}
