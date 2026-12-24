//! TDA on open-shell Kohn-Sham states that are not aufbau, against PySCF.
//!
//! OH at 0.97 Å converges with LDA to a state whose beta hole lies below the
//! highest occupied beta orbital (by 5 mHa in STO-3G). The TDA matrix is well
//! defined there; one of its elements on the diagonal is negative. Such a run
//! must return its positive roots and not be refused for the gap.
//!
//! # References
//!
//! PySCF 2.13.1, the settings of `scripts/validation/gen_tddft_open_shell_refs.py`
//! (flat (75, 110) grid, density-fitted SCF in def2-universal-jkfit, response
//! integrals fitted in cc-pVDZ-RI) with the occupied orbitals held at the ones
//! of the same state, conv_tol_grad 1e-8; eigenvalues of `tdscf.uhf.get_ab`'s
//! A. PySCF gives the lowest root as -0.0683 eV; roots at or below zero are
//! not returned here.
//!
//! The bar is 2e-6 eV: the largest difference measured is 5e-7 eV (2026-12-23).

use ferric_core::{basis, mol::Molecule, parallel::ParallelContext};
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::{basis_bridge::PreparedBasis, operator::Operator};
use ferric_scf::df_j::RiJPrecision;
use ferric_scf::options::AuxBasis;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};

const HARTREE_EV: f64 = 27.211386245988;
const TOL_EV: f64 = 2e-6;
const PYSCF: [f64; 4] = [5.45921864, 10.51344537, 12.08904286, 13.69514736];

#[test]
fn tda_of_a_state_that_is_not_aufbau_matches_pyscf() {
    let mol = Molecule::parse_xyz("2\n\nO 0 0 0\nH 0 0 0.97\n", 0, 2).unwrap();
    let basis = |name: &str| PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
    let (obs, dfbs) = (basis("sto-3g"), basis("cc-pvdz-ri"));
    let grid = || AtomicGridConfig {
        n_radial: 75,
        n_angular: 110,
        ..Default::default()
    };
    let jkfit = || AuxBasis::parse("def2-universal-jkfit").unwrap();
    let mut cfg = RhfConfig::default()
        .with_dft_grid(grid())
        .with_df_j_aux(jkfit())
        .with_df_k_aux(jkfit())
        .with_ri_j_precision(RiJPrecision::F64)
        .with_density_conv(1e-9)
        .with_max_iter(300);
    cfg.xc = Some("LDA".into());
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let scf = solve_uhf(&ParallelContext::default(), &mol, &obs, &bounds, &cfg).unwrap();
    let eps = scf.eps_beta.as_ref().unwrap();
    assert!(scf.converged && eps[3] > eps[4], "aufbau: {eps:?}");

    for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
        let config = TddftConfig {
            n_roots: PYSCF.len(),
            method: TddftMethod::Tda,
            grid: Some(grid()),
            xc: Some("LDA".into()),
            solver,
            ..Default::default()
        };
        let r = run_tddft(&mol, &obs, &dfbs, &scf, &config).unwrap();
        for (w, want) in r.excitation_energies.iter().zip(PYSCF) {
            let ev = w * HARTREE_EV;
            println!("{solver:?}: {ev:.8} against {want:.8} eV");
            assert!((ev - want).abs() < TOL_EV, "{ev:.8} against {want:.8} eV");
        }
        assert_eq!(r.excitation_energies.len(), PYSCF.len());
    }
}
