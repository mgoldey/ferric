//! The IEF-PCM response term of the BSE kernel (`BseOptions::pcm`), H2O /
//! cc-pVDZ in water on a solvated RHF reference.
//!
//! Checks the term's wiring and limits, not its physical accuracy (there is no
//! external BSE+PCM code to compare with):
//!
//! * the dense and matrix-free solvers agree with the term present (TDA and
//!   full, nonequilibrium and equilibrium), so `apply`, `dense` and `diagonal`
//!   are one operator;
//! * a unit response dielectric reproduces the run without the term;
//! * the term is negative semidefinite (`Q_sym` of a polarisable medium), so it
//!   lowers every TDA root, and the equilibrium (static) response lowers more
//!   than the nonequilibrium (optical) one, by a margin far above the solver
//!   tolerance;
//! * a reference that was not converged in the response's model is refused.

use ferric_core::basis;
use ferric_core::davidson::DavidsonSettings;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::bse::{run_bse_solver_on, BseMethod, BseOptions, BseResult, BseSolver};
use ferric_gw::bse_pcm::BsePcm;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_pcm::PcmConfig;
use ferric_rpa::config::{Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};

/// n^2 of water (1.3328^2).
const EPS_INF: f64 = 1.776;
const N_ROOTS: usize = 6;
const TOL: f64 = 1e-9;

fn pdep_cfg() -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core: 0,
        trunc_thresh: 0.0,
        eigensolver: Eigensolver::Lanczos,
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
    solvated: ScfResult,
    vacuum: ScfResult,
}

fn water_pcm() -> PcmConfig {
    PcmConfig::for_solvent("water").unwrap()
}

fn system() -> Sys {
    let xyz = "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).expect("parse H2O");
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let scf = |pcm: Option<PcmConfig>| {
        let mut cfg = RhfConfig::default();
        cfg.pcm = pcm;
        let r = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            Operator::coulomb(),
            &bounds,
            &cfg,
        )
        .expect("SCF");
        assert!(r.converged);
        r
    };
    let solvated = scf(Some(water_pcm()));
    let vacuum = scf(None);
    let psys = PreparedSystem::new(mol, &obs_bs).unwrap();
    Sys {
        psys,
        aux_bs,
        solvated,
        vacuum,
    }
}

fn davidson() -> BseSolver {
    BseSolver::Davidson {
        n_roots: N_ROOTS,
        settings: DavidsonSettings {
            conv_tol: 1e-10,
            max_iter: 200,
            ..DavidsonSettings::default()
        },
    }
}

fn run(
    sys: &Sys,
    scf: &ScfResult,
    method: BseMethod,
    solver: BseSolver,
    pcm: Option<BsePcm>,
) -> Result<BseResult, ferric_core::FerricError> {
    let aux = sys.psys.prepare_aux(&sys.aux_bs).unwrap();
    run_bse_solver_on(
        &aux,
        scf,
        None,
        method,
        &BseOptions { solver, pcm },
        &pdep_cfg(),
        0,
    )
}

fn neq() -> BsePcm {
    BsePcm::new(water_pcm(), EPS_INF).unwrap()
}

fn eq() -> BsePcm {
    let p = water_pcm();
    let eps = p.epsilon;
    BsePcm::new(p, eps).unwrap()
}

#[test]
fn dense_and_davidson_agree_with_the_pcm_term() {
    let sys = system();
    for method in [BseMethod::Tda, BseMethod::Full] {
        for (what, pcm) in [("nonequilibrium", neq()), ("equilibrium", eq())] {
            let dense = run(
                &sys,
                &sys.solvated,
                method,
                BseSolver::Dense,
                Some(pcm.clone()),
            )
            .unwrap_or_else(|e| panic!("{method:?} {what} dense: {e}"));
            let dav = run(&sys, &sys.solvated, method, davidson(), Some(pcm.clone()))
                .unwrap_or_else(|e| panic!("{method:?} {what} davidson: {e}"));
            let worst = (0..N_ROOTS)
                .map(|k| (dense.omega[k] - dav.omega[k]).abs())
                .fold(0.0, f64::max);
            let worst_f = (0..N_ROOTS)
                .map(|k| (dense.oscillator_strength[k] - dav.oscillator_strength[k]).abs())
                .fold(0.0, f64::max);
            eprintln!("{method:?} {what}: |dOmega| {worst:.2e}, |df| {worst_f:.2e}\n dense {:?}\n davidson {:?}", &dense.omega[..N_ROOTS], &dav.omega[..N_ROOTS]);
            assert!(worst < TOL, "{method:?} {what}: Omega off by {worst:.3e}");
            assert!(worst_f < 1e-6, "{method:?} {what}: f off by {worst_f:.3e}");
            assert_eq!(dense.pcm_response_epsilon, Some(pcm.response_epsilon));
            assert_eq!(dav.pcm_response_epsilon, Some(pcm.response_epsilon));
        }
    }
}

#[test]
fn a_unit_response_dielectric_reproduces_the_run_without_the_term() {
    let sys = system();
    let none = run(&sys, &sys.solvated, BseMethod::Tda, BseSolver::Dense, None).unwrap();
    let unit = BsePcm::new(water_pcm(), 1.0 + 1e-10).unwrap();
    let with = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(unit),
    )
    .unwrap();
    for k in 0..N_ROOTS {
        assert!(
            (none.omega[k] - with.omega[k]).abs() < 1e-8,
            "root {k}: {:.3e}",
            (none.omega[k] - with.omega[k]).abs()
        );
    }
}

#[test]
fn the_term_lowers_the_roots_and_equilibrium_lowers_more_than_nonequilibrium() {
    let sys = system();
    let none = run(&sys, &sys.solvated, BseMethod::Tda, BseSolver::Dense, None).unwrap();
    let n = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(neq()),
    )
    .unwrap();
    let e = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(eq()),
    )
    .unwrap();
    for k in 0..N_ROOTS {
        assert!(
            n.omega[k] <= none.omega[k] + 1e-12,
            "root {k}: neq above none"
        );
        assert!(e.omega[k] <= n.omega[k] + 1e-12, "root {k}: eq above neq");
    }
    let (d_n, d_e) = (none.omega[0] - n.omega[0], none.omega[0] - e.omega[0]);
    eprintln!(
        "lowest root: neq lowers {:.4} eV, eq lowers {:.4} eV",
        d_n * 27.211_386_245_988,
        d_e * 27.211_386_245_988
    );
    assert!(
        d_n > 1e-5,
        "the nonequilibrium term did not move the lowest root: {d_n:.2e}"
    );
    assert!(
        d_e > d_n + 1e-5,
        "equilibrium should lower more: {d_e:.2e} vs {d_n:.2e}"
    );
}

#[test]
fn a_reference_not_converged_in_the_response_model_is_refused() {
    let sys = system();
    let err = run(
        &sys,
        &sys.vacuum,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(neq()),
    )
    .expect_err("a vacuum reference must be refused")
    .to_string();
    assert!(err.contains("solvated reference"), "{err}");
    // A different static dielectric than the reference's.
    let other = PcmConfig::with_epsilon(10.0).unwrap();
    let mismatched = BsePcm::new(other, 1.5).unwrap();
    let err = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(mismatched),
    )
    .expect_err("a mismatched model must be refused")
    .to_string();
    assert!(err.contains("differs from the model"), "{err}");
}

#[test]
fn response_dielectrics_outside_the_physical_range_are_refused() {
    let p = water_pcm();
    for bad in [f64::NAN, 1.0, 0.5, f64::INFINITY, p.epsilon + 1.0] {
        assert!(BsePcm::new(p.clone(), bad).is_err(), "{bad}");
    }
}
