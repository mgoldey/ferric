//! The matrix-free BSE finishes in the memory its GW step finishes in, plus the
//! Davidson subspace: `b_full` is read where it is (or from scratch disk), not
//! copied. It used to hold the occupied and virtual blocks of `b_full` a second
//! time, which no early check counted: n-dodecane/cc-pVDZ passed at 754 MB and
//! stopped partway for want of 1.41 GB. Its own binary because the pool is
//! process-global.
use ferric_core::basis;
use ferric_core::davidson::{workspace_columns, DavidsonSettings};
use ferric_core::memory::pool::{self, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_gw::bse::{run_bse_solver_on, BseMethod, BseOptions, BseSolver};
use ferric_gw::{run_gw, GwConfig, GwMethod, QpContinuation};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedSystem;

const N_ROOTS: usize = 3;

/// `f` with a pool of `bytes`; `None` when the pool or a budget check refuses it.
fn within<T>(bytes: usize, f: impl FnOnce() -> Result<T, FerricError>) -> Option<T> {
    pool::install_global(MemoryPool::with_capacity_bytes(bytes));
    let r = f();
    pool::clear_global();
    match r {
        Ok(v) => Some(v),
        Err(FerricError::MemoryExhausted(_)) => None,
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn matrix_free_bse_needs_its_gw_step_and_the_subspace() {
    let xyz = "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvtz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvtz-ri").unwrap()).unwrap();
    let psys = PreparedSystem::new(mol.clone(), &basis::bundled("cc-pvtz").unwrap()).unwrap();
    let aux = psys
        .prepare_aux(&basis::bundled("cc-pvtz-ri").unwrap())
        .unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let scf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let nmo = scf.eps_r().len();
    let (nocc, nvir) = (5, nmo - 5);
    let n = nocc * nvir;

    let pdep = |budget: usize| PdepRpaConfig {
        quadrature: QuadratureConfig {
            n_points: 8,
            ..Default::default()
        },
        trunc_thresh: 0.0,
        need_eigenvalues_freq: true,
        memory_budget_bytes: Some(budget),
        ..Default::default()
    };
    // The GW step of BSE: every orbital, analytic continuation.
    let gw = |budget: usize| {
        let cfg = GwConfig {
            method: GwMethod::G0W0,
            qp_mos: Some(0..nmo),
            qp_continuation: QpContinuation::Pade,
            pade_npts: 0,
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        within(budget, || {
            run_gw(&mol, &obs, &dfbs, op, &scf, &pdep(budget), &cfg, None)
        })
        .is_some()
    };
    let settings = DavidsonSettings::default();
    let bse = |budget: usize| {
        let opts = BseOptions {
            solver: BseSolver::Davidson {
                n_roots: N_ROOTS,
                settings: settings.clone(),
            },
            pcm: None,
        };
        let cfg = pdep(budget);
        within(budget, || {
            run_bse_solver_on(&aux, &scf, None, BseMethod::Tda, &opts, &cfg, 0)
        })
        .map(|r| r.omega)
    };

    // The least budget of the GW step, to 1 %.
    let (mut no, mut yes) = (1 << 16, 1 << 30);
    assert!(!gw(no) && gw(yes));
    while yes - no > yes / 100 {
        let mid = no + (yes - no) / 2;
        if gw(mid) {
            yes = mid;
        } else {
            no = mid;
        }
    }
    let columns = workspace_columns(&settings, N_ROOTS, n);
    let subspace = 8 * (4 * n * columns + 10 * columns * columns);
    let floor = yes + subspace;

    // What the copies added to `b_full` and the subspace.
    let naux = dfbs.nbasis();
    let b_full = 8 * naux * nmo * nmo;
    let copies = 8 * naux * (n + nocc * nocc + nvir * nvir);
    eprintln!("GW floor {yes} B, subspace {subspace} B, b_full {b_full} B, copies {copies} B");
    assert!(
        b_full + copies + subspace > floor,
        "vacuous: the GW step needs more than the copies did"
    );

    let tight = bse(floor).expect("the matrix-free BSE must finish where its GW step does");
    let ample = bse(1 << 30).unwrap();
    assert_eq!(tight.len(), N_ROOTS);
    // A tight budget narrows sums; it changes round-off only.
    for (t, a) in tight.iter().zip(&ample) {
        assert!((t - a).abs() < 1e-7, "{t} vs {a}");
    }
}
