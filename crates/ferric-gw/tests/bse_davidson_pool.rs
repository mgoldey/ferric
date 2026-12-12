//! The matrix-free BSE charges the shared memory pool for its factors and
//! subspace and gives the charge back when the solve returns (no leak). Its own
//! binary because the pool is process-global.
use ferric_core::basis;
use ferric_core::davidson::DavidsonSettings;
use ferric_core::memory::pool::{self, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::bse::{run_bse_solver_on, BseMethod, BseOptions, BseSolver};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedSystem;

#[test]
fn davidson_returns_its_pool_charge() {
    let pool_handle = MemoryPool::with_capacity_bytes(4 << 30);
    pool::install_global(pool_handle.clone());
    let xyz = "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let scf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    let psys = PreparedSystem::new(mol, &obs_bs).unwrap();
    let aux = psys.prepare_aux(&aux_bs).unwrap();
    let cfg = PdepRpaConfig {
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
    };
    let before = pool_handle.outstanding_bytes();
    let r = run_bse_solver_on(
        &aux,
        &scf,
        None,
        BseMethod::Tda,
        &BseOptions {
            solver: BseSolver::Davidson {
                n_roots: 4,
                settings: DavidsonSettings::default(),
            },
            pcm: None,
        },
        &cfg,
        0,
    )
    .unwrap();
    assert_eq!(r.solver, "davidson");
    drop(r);
    assert_eq!(
        pool_handle.outstanding_bytes(),
        before,
        "the Davidson solve must give back every byte it charged"
    );
}
