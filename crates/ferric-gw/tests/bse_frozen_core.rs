//! The orbital window of a frozen-core BSE on water / 6-31G: what is counted
//! from the first active orbital and what from orbital 0. Nothing here needs an
//! external code; the frozen-core numbers themselves are compared with an
//! independent reference in `validation_bse_full.rs`
//! (`h2o_cc_pvdz_frozen_core`).
//!
//! An offset by one orbital anywhere (the quasiparticle energies, the RI
//! tensor, the dipoles) moves an orbital energy by the level spacing, at least
//! 0.05 Ha, while freezing the O 1s moves the lowest root by about 1e-4 Ha.

use ferric_core::basis;
use ferric_core::davidson::DavidsonSettings;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_gw::bse::{
    run_bse_c6, run_bse_solver_on, run_rpax_static_polarizability_on, BseMethod, BseOptions,
    BseResult, BseSolver,
};
use ferric_gw::{run_gw_on, GwConfig, QpContinuation};
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::{PreparedAux, PreparedSystem, ScfResult};
use ndarray::Array1;

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
/// Occupied and total orbitals of water / 6-31G.
const NOCC: usize = 5;
const NMO: usize = 13;
/// The same G0W0 step run with two windows: rounding only, amplified by the
/// Padé continuation (1e-9 Ha near the gap for a 1e-10 relative change).
const TOL_QP: f64 = 1e-8;
/// The core effect on the lowest roots is about 1e-4 Ha (cc-pVDZ reference:
/// 8e-5 to 1.1e-4); a wrong orbital moves them by more than 1e-2.
const CORE_EFFECT: std::ops::Range<f64> = 1e-6..1e-3;

fn water() -> (PreparedSystem, ScfResult) {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let rhf = sys.solve_rhf(&RhfConfig::default()).unwrap();
    assert!(rhf.converged);
    assert_eq!(rhf.eps_r().len(), NMO);
    (sys, rhf)
}

fn aux(sys: &PreparedSystem) -> PreparedAux<'_> {
    sys.prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap()
}

fn pdep_cfg(frozen_core: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 16,
            u0: 0.5,
        },
        trunc_thresh: 0.0,
        ..Default::default()
    }
}

fn bse(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    method: BseMethod,
    solver: BseSolver,
    frozen_core: usize,
) -> BseResult {
    let opts = BseOptions { solver, pcm: None };
    let cfg = pdep_cfg(frozen_core);
    run_bse_solver_on(aux, rhf, None, method, &opts, &cfg, frozen_core).unwrap()
}

#[test]
fn a_frozen_core_shifts_no_index() {
    let (sys, rhf) = water();
    let aux = aux(&sys);
    // The HOMO and the LUMO by absolute index, from GW itself.
    let gw_cfg = GwConfig {
        qp_mos: Some(NOCC - 1..NOCC + 1),
        qp_continuation: QpContinuation::Pade,
        frozen_core: 1,
        ..Default::default()
    };
    let gw = run_gw_on(&aux, &rhf, None, &pdep_cfg(1), &gw_cfg).unwrap();

    for method in [BseMethod::Tda, BseMethod::Full] {
        let name = method.name();
        let all = bse(&aux, &rhf, method, BseSolver::Dense, 0);
        let fc = bse(&aux, &rhf, method, BseSolver::Dense, 1);
        assert_eq!((all.nocc, all.nvir), (NOCC, NMO - NOCC), "{name}");
        assert_eq!((fc.nocc, fc.nvir), (NOCC - 1, NMO - NOCC), "{name}");
        assert_eq!(all.eps_qp.len(), NMO, "{name}");
        assert_eq!(fc.eps_qp.len(), NMO - 1, "{name}");
        assert_eq!(fc.omega.len(), fc.nocc * fc.nvir, "{name}");
        // No frozen orbital is reported, and none leaks in as a NaN.
        assert!(fc.eps_qp.iter().all(|e| e.is_finite()), "{name}");
        assert!(fc.qp_suspect_mos.iter().all(|&p| p >= 1), "{name}");

        for (k, what) in [(0, "HOMO"), (1, "LUMO")] {
            let (got, want) = (fc.eps_qp[fc.nocc - 1 + k], gw.eps_qp[k]);
            assert!(
                (got - want).abs() < TOL_QP,
                "{name} {what}: {got} in the BSE, {want} from run_gw"
            );
        }
        for k in 0..3 {
            let d = (fc.omega[k] - all.omega[k]).abs();
            assert!(
                CORE_EFFECT.contains(&d),
                "{name} root {k}: the core moves it by {d:e} Ha"
            );
        }

        let n_roots = 4;
        let settings = DavidsonSettings {
            conv_tol: 1e-9,
            max_iter: 200,
            ..Default::default()
        };
        let dav = bse(
            &aux,
            &rhf,
            method,
            BseSolver::Davidson { n_roots, settings },
            1,
        );
        for k in 0..n_roots {
            let d = (dav.omega[k] - fc.omega[k]).abs();
            assert!(d < 1e-9, "{name} root {k}: Davidson vs dense {d:e} Ha");
            let d = (dav.oscillator_strength[k] - fc.oscillator_strength[k]).abs();
            assert!(d < 1e-6, "{name} root {k}: Davidson vs dense f {d:e}");
        }
    }
}

/// The two response properties on the same window: the O 1s holds a few 1e-4 of
/// water's polarizability, so freezing it moves alpha by well under 1 %.
#[test]
fn a_frozen_core_barely_moves_the_polarizability() {
    let (sys, rhf) = water();
    let aux = aux(&sys);
    let alpha = |frozen_core: usize| {
        // The scissor keeps A+B positive definite (see
        // `check_alpha_diagonal_positive`).
        let cfg = pdep_cfg(frozen_core);
        let rpax = run_rpax_static_polarizability_on(&aux, &rhf, &cfg, frozen_core, 0.36).unwrap();
        assert_eq!(rpax.nocc, NOCC - frozen_core);
        let s = aux.system();
        let bse = run_bse_c6(
            s.mol(),
            s.basis(),
            aux.basis(),
            Operator::coulomb(),
            &rhf,
            &cfg,
            frozen_core,
            &[0.0, 0.5],
            &[0.5, 0.5],
        )
        .unwrap();
        assert_eq!(bse.nocc, NOCC - frozen_core);
        [rpax.iso, bse.alpha_static]
    };
    let (all, fc) = (alpha(0), alpha(1));
    for (what, a, f) in [("RPAx", all[0], fc[0]), ("BSE", all[1], fc[1])] {
        let rel = ((f - a) / a).abs();
        assert!(a > 1.0, "{what}: alpha {a}");
        assert!(
            rel > 1e-9 && rel < 1e-2,
            "{what}: alpha {a} all-electron, {f} with the core frozen"
        );
    }
}

#[test]
fn frozen_cores_without_a_meaning_are_refused() {
    let (sys, rhf) = water();
    let aux = aux(&sys);
    let run = |vxc: Option<&Array1<f64>>, pdep_fc: usize, frozen_core: usize| {
        run_bse_solver_on(
            &aux,
            &rhf,
            vxc,
            BseMethod::Tda,
            &BseOptions::default(),
            &pdep_cfg(pdep_fc),
            frozen_core,
        )
        .map(|_| ())
        .unwrap_err()
    };
    // W and the (ia) space must freeze the same orbitals.
    let e = run(None, 0, 1).to_string();
    assert!(e.contains("must freeze the same orbitals"), "{e}");
    // Nothing left to excite.
    let e = run(None, NOCC, NOCC).to_string();
    assert!(e.contains("freezes all 5 occupied orbitals"), "{e}");
    // GW's exchange self-energy lacks the frozen orbitals, v_xc does not.
    let e = run(Some(&Array1::zeros(NMO)), 1, 1);
    assert!(matches!(e, FerricError::Unsupported { .. }), "{e:?}");
}
