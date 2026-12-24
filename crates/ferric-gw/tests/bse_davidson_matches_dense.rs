//! The matrix-free Davidson BSE (`BseSolver::Davidson`) against the dense
//! solver on the SAME quasiparticle energies, kernel and (PDEP-truncated)
//! screening, H2O / cc-pVDZ (nocc = 5, nvir = 19, n = 95): both routes
//! (G0W0@HF and G0W0@PBE0), both problems (TDA and the full A/B), full and
//! truncated PDEP. The Davidson roots must reproduce the lowest dense roots
//! and the oscillator strengths. Nothing here depends on an external code:
//! this checks the matrix-free products and the iterative solve against the
//! dense assembly they replace (whose own correctness is pinned by
//! `validation_bse.rs`, `validation_bse_full.rs`, `validation_bse_ks.rs`).

use ferric_core::basis;
use ferric_core::davidson::DavidsonSettings;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_gw::bse::{run_bse_solver_on, BseMethod, BseOptions, BseResult, BseSolver};
use ferric_gw::vxc_mo::{vxc_diagonal_mo_on_grids, JkRoute};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};
use ndarray::Array1;

const N_ROOTS: usize = 8;
/// Davidson convergence (residual norm, Ha); the root error is second order.
const CONV: f64 = 1e-9;
const TOL_OMEGA: f64 = 1e-9;
const TOL_F: f64 = 1e-6;

fn pdep_cfg(trunc_thresh: f64) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core: 0,
        trunc_thresh,
        eigensolver: Eigensolver::Dense,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 24,
            u0: 0.5,
        },
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..Default::default()
    }
}

struct Sys {
    psys: PreparedSystem,
    aux_bs: ferric_core::basis::BasisSet,
    scf: ScfResult,
    vxc: Array1<f64>,
}

fn water(xc: Option<&str>) -> Sys {
    let xyz = "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).expect("parse H2O");
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let mut cfg = RhfConfig::default();
    if let Some(xc) = xc {
        cfg = cfg
            .with_xc(xc)
            .with_dft_grid(AtomicGridConfig::default())
            .with_ks_fits();
    }
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &cfg,
    )
    .expect("SCF");
    assert!(scf.converged);
    let vxc = match xc {
        Some(xc) => {
            vxc_diagonal_mo_on_grids(
                &mol,
                &obs_bs,
                xc,
                &scf,
                &AtomicGridConfig::default(),
                &AtomicGridConfig::default_nlc(),
                JkRoute::default(),
            )
            .unwrap()
            .0
        }
        None => Array1::zeros(0),
    };
    let psys = PreparedSystem::new(mol, &obs_bs).unwrap();
    Sys {
        psys,
        aux_bs,
        scf,
        vxc,
    }
}

fn run(sys: &Sys, ks: bool, method: BseMethod, solver: &BseSolver, trunc: f64) -> BseResult {
    let aux = sys.psys.prepare_aux(&sys.aux_bs).unwrap();
    let vxc = ks.then_some(&sys.vxc);
    let opts = BseOptions {
        solver: solver.clone(),
        pcm: None,
    };
    run_bse_solver_on(&aux, &sys.scf, vxc, method, &opts, &pdep_cfg(trunc), 0)
        .unwrap_or_else(|e| panic!("BSE ({}) failed: {e:?}", solver.name()))
}

fn compare(label: &str, sys: &Sys, ks: bool, method: BseMethod, trunc: f64) {
    let dense = run(sys, ks, method, &BseSolver::Dense, trunc);
    let dav = run(
        sys,
        ks,
        method,
        &BseSolver::Davidson {
            n_roots: N_ROOTS,
            settings: DavidsonSettings {
                conv_tol: CONV,
                max_iter: 200,
                ..DavidsonSettings::default()
            },
        },
        trunc,
    );
    assert_eq!(dav.solver, "davidson");
    assert_eq!(dense.solver, "dense");
    assert_eq!(dav.omega.len(), N_ROOTS, "{label}: root count");
    assert!(dav.iterations > 0, "{label}: iterations recorded");
    assert!(
        dav.residuals.iter().all(|&r| r <= CONV),
        "{label}: residuals {:?}",
        dav.residuals
    );
    let mut worst_o = 0.0_f64;
    let mut worst_f = 0.0_f64;
    for k in 0..N_ROOTS {
        worst_o = worst_o.max((dav.omega[k] - dense.omega[k]).abs());
        worst_f = worst_f.max((dav.oscillator_strength[k] - dense.oscillator_strength[k]).abs());
    }
    eprintln!(
        "{label}: worst |dOmega| = {worst_o:.2e} Ha, worst |df| = {worst_f:.2e}, {} iterations, lowest {:.4} eV",
        dav.iterations,
        dav.omega[0] * 27.211_386_245_988
    );
    assert!(worst_o < TOL_OMEGA, "{label}: Omega off by {worst_o:.3e}");
    assert!(worst_f < TOL_F, "{label}: f off by {worst_f:.3e}");
}

#[test]
fn davidson_tda_matches_dense_on_hf() {
    compare("TDA@HF", &water(None), false, BseMethod::Tda, 0.0);
}

#[test]
fn davidson_full_matches_dense_on_hf() {
    compare("full@HF", &water(None), false, BseMethod::Full, 0.0);
}

#[test]
fn davidson_matches_dense_on_pbe0_tda_and_full() {
    let sys = water(Some("pbe0"));
    compare("TDA@PBE0", &sys, true, BseMethod::Tda, 0.0);
    compare("full@PBE0", &sys, true, BseMethod::Full, 0.0);
}

/// The truncation is in the screening both solvers share: a PDEP-truncated W
/// must change the answer (so the test is not vacuous) and the two solvers
/// must still agree on it.
#[test]
fn davidson_matches_dense_on_a_pdep_truncated_screening() {
    let sys = water(Some("pbe0"));
    compare("TDA@PBE0 trunc", &sys, true, BseMethod::Tda, 1e-2);
    let full = run(&sys, true, BseMethod::Tda, &BseSolver::Dense, 0.0);
    let cut = run(&sys, true, BseMethod::Tda, &BseSolver::Dense, 1e-2);
    let moved = (full.omega[0] - cut.omega[0]).abs();
    assert!(
        moved > 1e-6,
        "truncation did not change the lowest root ({moved:.2e}): the control is vacuous"
    );
}

/// Controls that cannot give a converged solve are refused up front, from
/// Rust as well as Python: a NaN tolerance makes every `residual > tol` test
/// false, so the iteration would otherwise "converge" on its first pass.
#[test]
fn davidson_refuses_controls_that_cannot_converge() {
    let sys = water(None);
    let aux = sys.psys.prepare_aux(&sys.aux_bs).unwrap();
    let bad = |n_roots: usize, conv_tol: f64, max_iter: usize| BseSolver::Davidson {
        n_roots,
        settings: DavidsonSettings {
            conv_tol,
            max_iter,
            ..DavidsonSettings::default()
        },
    };
    for (what, solver, needle) in [
        ("NaN tolerance", bad(4, f64::NAN, 50), "conv_tol"),
        ("zero tolerance", bad(4, 0.0, 50), "conv_tol"),
        ("infinite tolerance", bad(4, f64::INFINITY, 50), "conv_tol"),
        ("no roots", bad(0, 1e-6, 50), "n_roots"),
        ("no iterations", bad(4, 1e-6, 0), "max_iter"),
    ] {
        for method in [BseMethod::Tda, BseMethod::Full] {
            let opts = BseOptions {
                solver: solver.clone(),
                pcm: None,
            };
            let err = run_bse_solver_on(&aux, &sys.scf, None, method, &opts, &pdep_cfg(0.0), 0)
                .expect_err(what)
                .to_string();
            assert!(
                err.contains(needle),
                "{what}: error should name {needle}: {err}"
            );
        }
    }
}
