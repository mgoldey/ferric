//! A frozen core is frozen in the screened interaction and in Σ_c, not in the
//! exchange: the static shift Σ_x − v_xc of a Kohn–Sham reference takes v_xc
//! from the whole density, so Σ_x must sum every occupied orbital.
//!
//! The test needs no external number. Hartree–Fock orbitals passed as a
//! Kohn–Sham reference whose v_xc is the exchange of the whole density have a
//! shift of zero, so every route must return the quasiparticle energies it
//! returns with no shift at all, for any frozen core. The v_xc here is the Σ_x
//! diagonal of an all-electron run (compared with PySCF in `validation_gw.rs`).
//! With the core left out of Σ_x the shift is minus the exchange with the core,
//! which the tests require to be at least `MIN_CORE` on every state.
//!
//! The values on PBE and PBE0 orbitals are compared with PySCF in
//! `validation_gw.rs` (`*_frozen_core_*`) and `gw_hybrid_reference.rs`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::{mo_b, run_gw, run_u_gw, GwConfig, GwMethod, QpContinuation};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ndarray::{s, Array1};

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const OH: &str = "2\nOH\nO 0 0 0\nH 0 0 0.9697\n";
/// Σ_x, and the quasiparticle energies of G0W0 and COHSEX: the shift is a
/// difference of two sums of the same squares in another order (below
/// 1e-13 Ha), and everything else in the equation has the same bits.
const TOL: f64 = 1e-9;
/// Quasiparticle energies of evGW₀ and evGW, whose later sweeps put that
/// rounding into the Padé nodes: a continuation can turn 1e-13 Ha at the nodes
/// into 1e-5 Ha (measured on a far virtual of OH, `validation_gw.rs`).
const TOL_EV: f64 = 3e-5;
/// Smallest exchange with the O 1s that a state of the window must have.
const MIN_CORE: f64 = 1e-3;
const METHODS: [GwMethod; 4] = [
    GwMethod::G0W0,
    GwMethod::EvGw0,
    GwMethod::EvGw,
    GwMethod::Cohsex,
];

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
    nmo: usize,
}

fn system(xyz: &str, mult: usize, obs: &str) -> Sys {
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default().with_max_iter(200);
    let scf = if mult == 1 {
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
    } else {
        solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
    }
    .unwrap();
    assert!(scf.converged);
    let nmo = scf.eps_alpha.len();
    Sys {
        mol,
        obs,
        dfbs,
        scf,
        nmo,
    }
}

fn pdep_cfg(frozen_core: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 12,
            u0: 0.5,
        },
        trunc_thresh: 0.0,
        ..Default::default()
    }
}

fn gw_cfg(method: GwMethod, frozen_core: usize, qp: std::ops::Range<usize>) -> GwConfig {
    GwConfig {
        method,
        frozen_core,
        qp_mos: Some(qp),
        qp_continuation: QpContinuation::Pade,
        max_ev_iter: 4,
        ..Default::default()
    }
}

fn tol_qp(method: GwMethod) -> f64 {
    match method {
        GwMethod::EvGw0 | GwMethod::EvGw => TOL_EV,
        _ => TOL,
    }
}

fn close(what: &str, got: &Array1<f64>, want: impl IntoIterator<Item = f64>, tol: f64) {
    let want: Vec<f64> = want.into_iter().collect();
    assert_eq!(got.len(), want.len(), "{what}");
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() < tol, "{what}, state {k}: {g:.12} vs {w:.12}");
    }
}

#[test]
fn closed_shell_shift_vanishes_when_v_xc_is_the_exchange() {
    let sys = system(WATER, 1, "6-31g");
    let op = Operator::coulomb();
    let gw = |cfg: &GwConfig, v: Option<&Array1<f64>>| {
        run_gw(
            &sys.mol,
            &sys.obs,
            &sys.dfbs,
            op,
            &sys.scf,
            &pdep_cfg(cfg.frozen_core),
            cfg,
            v,
        )
        .unwrap()
    };
    let qp = 2..8;
    let v = gw(&gw_cfg(GwMethod::Cohsex, 0, 0..sys.nmo), None).sigma_x;

    // The exchange with orbital 0 alone, from the all-electron tensor.
    let b = mo_b::build_full_b(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, 0, None).unwrap();
    for m in qp.clone() {
        let core: f64 = b.b_full.slice(s![.., m, 0]).iter().map(|x| x * x).sum();
        assert!(core > MIN_CORE, "orbital {m}: core exchange {core:e} Ha");
    }

    for frozen_core in [0, 1, 2] {
        for method in METHODS {
            let what = format!("{method:?}, frozen core {frozen_core}");
            let cfg = gw_cfg(method, frozen_core, qp.clone());
            let none = gw(&cfg, None);
            let shifted = gw(&cfg, Some(&v));
            close(
                &format!("{what}: eps_qp"),
                &shifted.eps_qp,
                none.eps_qp,
                tol_qp(method),
            );
            let want = qp.clone().map(|p| v[p]);
            close(&format!("{what}: sigma_x"), &shifted.sigma_x, want, TOL);
        }
    }
}

#[test]
fn each_spin_has_its_own_core_exchange() {
    let sys = system(OH, 2, "sto-3g");
    let op = Operator::coulomb();
    let gw = |cfg: &GwConfig, v: Option<(&Array1<f64>, &Array1<f64>)>| {
        run_u_gw(
            &sys.mol,
            &sys.obs,
            &sys.dfbs,
            op,
            &sys.scf,
            &pdep_cfg(cfg.frozen_core),
            cfg,
            v,
        )
        .unwrap()
    };
    let qp = 2..sys.nmo;
    let all = gw(&gw_cfg(GwMethod::Cohsex, 0, 0..sys.nmo), None);
    let (va, vb) = (all.sigma_x_a, all.sigma_x_b);
    let (ba, bb) =
        mo_b::build_full_b_both_spins(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, 0, None)
            .unwrap();
    let mut spins_differ = 0.0_f64;
    for m in qp.clone() {
        let core = |b: &mo_b::MoB| -> f64 {
            let col = b.b_full.slice(s![.., m, 0]);
            col.iter().map(|x| x * x).sum()
        };
        let (a, b) = (core(&ba), core(&bb));
        assert!(
            a > MIN_CORE && b > MIN_CORE,
            "orbital {m}: core exchange {a:e} (alpha), {b:e} (beta) Ha"
        );
        spins_differ = spins_differ.max((a - b).abs());
    }
    assert!(
        spins_differ > 100.0 * TOL,
        "swapping the spins' cores would go unseen ({spins_differ:e} Ha)"
    );

    for frozen_core in [0, 1] {
        for method in METHODS {
            let what = format!("U-{method:?}, frozen core {frozen_core}");
            let cfg = gw_cfg(method, frozen_core, qp.clone());
            let none = gw(&cfg, None);
            let got = gw(&cfg, Some((&va, &vb)));
            close(
                &format!("{what}: alpha"),
                &got.eps_qp_a,
                none.eps_qp_a,
                tol_qp(method),
            );
            close(
                &format!("{what}: beta"),
                &got.eps_qp_b,
                none.eps_qp_b,
                tol_qp(method),
            );
            let want = |v: &Array1<f64>| qp.clone().map(|p| v[p]).collect::<Vec<_>>();
            close(
                &format!("{what}: sigma_x a"),
                &got.sigma_x_a,
                want(&va),
                TOL,
            );
            close(
                &format!("{what}: sigma_x b"),
                &got.sigma_x_b,
                want(&vb),
                TOL,
            );
        }
    }
}
