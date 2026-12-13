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
    mol: Molecule,
    obs: PreparedBasis,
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
    let psys = PreparedSystem::new(mol.clone(), &obs_bs).unwrap();
    Sys {
        mol,
        obs,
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
            // Per root, so a NaN cannot hide behind `f64::max`.
            for k in 0..N_ROOTS {
                let (dw, df) = (
                    (dense.omega[k] - dav.omega[k]).abs(),
                    (dense.oscillator_strength[k] - dav.oscillator_strength[k]).abs(),
                );
                assert!(
                    dw < TOL,
                    "{method:?} {what} root {k}: Omega off by {dw:.3e}"
                );
                assert!(df < 1e-6, "{method:?} {what} root {k}: f off by {df:.3e}");
            }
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

fn ss(p: BsePcm) -> BsePcm {
    p.with_state_specific(true)
}

fn gap(r: &BseResult) -> f64 {
    r.eps_qp[r.nocc] - r.eps_qp[r.nocc - 1]
}

/// Catches: the state-specific direct and self-energy terms being different
/// operators in the dense and matrix-free routes (the direct `(ab|ij)` /
/// `(ib|aj)` products, their diagonal, the Z-scaled shifts), for TDA and full,
/// nonequilibrium and equilibrium.
#[test]
fn state_specific_dense_and_davidson_agree() {
    let sys = system();
    for method in [BseMethod::Tda, BseMethod::Full] {
        for (what, pcm) in [("nonequilibrium", neq()), ("equilibrium", eq())] {
            let pcm = ss(pcm);
            let dense = run(
                &sys,
                &sys.solvated,
                method,
                BseSolver::Dense,
                Some(pcm.clone()),
            )
            .unwrap_or_else(|e| panic!("{method:?} {what} dense: {e}"));
            let dav = run(&sys, &sys.solvated, method, davidson(), Some(pcm))
                .unwrap_or_else(|e| panic!("{method:?} {what} davidson: {e}"));
            let worst = (0..N_ROOTS)
                .map(|k| (dense.omega[k] - dav.omega[k]).abs())
                .fold(0.0, f64::max);
            let worst_f = (0..N_ROOTS)
                .map(|k| (dense.oscillator_strength[k] - dav.oscillator_strength[k]).abs())
                .fold(0.0, f64::max);
            eprintln!(
                "{method:?} {what} (state-specific): |dOmega| {worst:.2e}, |df| {worst_f:.2e}"
            );
            // Per root, so a NaN cannot hide behind `f64::max`.
            for k in 0..N_ROOTS {
                let (dw, df) = (
                    (dense.omega[k] - dav.omega[k]).abs(),
                    (dense.oscillator_strength[k] - dav.oscillator_strength[k]).abs(),
                );
                assert!(
                    dw < TOL,
                    "{method:?} {what} root {k}: Omega off by {dw:.3e}"
                );
                assert!(df < 1e-6, "{method:?} {what} root {k}: f off by {df:.3e}");
            }
            assert!(dense.pcm_state_specific && dav.pcm_state_specific);
        }
    }
}

/// Catches: the full static COHSEX self-energy being applied differently by the
/// dense and matrix-free routes, the flag not reaching the result, the full
/// sums not changing the quasiparticle gap (a silent fall-back to the
/// diagonal term), and the full mode accepted without the state-specific
/// terms.
#[test]
fn full_self_energy_dense_and_davidson_agree_and_differ_from_the_diagonal() {
    let sys = system();
    for method in [BseMethod::Tda, BseMethod::Full] {
        let diag = ss(neq());
        let full = ss(neq()).with_full_self_energy(true);
        let run_with = |solver: BseSolver, pcm: &BsePcm| {
            run(&sys, &sys.solvated, method, solver, Some(pcm.clone())).unwrap()
        };
        let dense = run_with(BseSolver::Dense, &full);
        let dav = run_with(davidson(), &full);
        let base = run_with(BseSolver::Dense, &diag);
        assert!(dense.pcm_full_self_energy && dav.pcm_full_self_energy);
        assert!(!base.pcm_full_self_energy);
        for k in 0..N_ROOTS {
            let dw = (dense.omega[k] - dav.omega[k]).abs();
            assert!(dw < TOL, "{method:?} root {k}: dense vs davidson {dw:.3e}");
        }
        let shift = (gap(&dense) - gap(&base)).abs();
        assert!(
            shift > 1e-4,
            "{method:?}: the full sums left the gap unchanged ({shift:e})"
        );
        assert!(
            (dense.omega[0] - base.omega[0]).abs() > 1e-5,
            "{method:?}: the lowest root did not move"
        );
    }
    let bad = neq().with_full_self_energy(true); // not state-specific
    assert!(run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(bad)
    )
    .is_err());
}

/// Catches: the state-specific terms not vanishing with the response medium
/// (a stray bare-Coulomb piece in the direct term), which the unit dielectric
/// has `Q -> 0` for.
#[test]
fn state_specific_unit_dielectric_reproduces_the_run_without_the_term() {
    let sys = system();
    let none = run(&sys, &sys.solvated, BseMethod::Full, BseSolver::Dense, None).unwrap();
    let unit = ss(BsePcm::new(water_pcm(), 1.0 + 1e-10).unwrap());
    let with = run(
        &sys,
        &sys.solvated,
        BseMethod::Full,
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

/// Catches: a wrong sign or scale of the quasiparticle shift. The shift of
/// orbital `p` is `Z_p * Sigma_pol,p`, so for the same G0W0 step (the GW does
/// not see the PCM options) the ratio shift / `Sigma_pol` (computed here from
/// the tessera potentials of that orbital alone, at each response dielectric)
/// must be the one `Z_p` in both the nonequilibrium and the equilibrium run,
/// and a sensible renormalisation factor.
#[test]
fn quasiparticle_shifts_carry_one_z_factor_per_orbital() {
    let sys = system();
    let aux = |pcm: &BsePcm| {
        let local = run(
            &sys,
            &sys.solvated,
            BseMethod::Tda,
            BseSolver::Dense,
            Some(pcm.clone()),
        )
        .unwrap();
        let state = run(
            &sys,
            &sys.solvated,
            BseMethod::Tda,
            BseSolver::Dense,
            Some(ss(pcm.clone())),
        )
        .unwrap();
        (local, state)
    };
    let sigma = |pcm: &BsePcm, p: usize, occupied: bool| -> f64 {
        let resp = PcmConfig {
            epsilon: pcm.response_epsilon,
            ..pcm.pcm.clone()
        };
        let tess = ferric_pcm::build_cavity(&sys.mol, &resp.cavity_config()).unwrap();
        let ctx = ferric_pcm::PcmContext::from_tesserae(tess, &resp).unwrap();
        let q = ctx.response_matrix().unwrap();
        let mos = sys.solvated.mos_r();
        let c = mos.slice(ndarray::s![.., p..p + 1]);
        let l =
            ferric_pcm::tessera_mo_potentials(ctx.probe(), &sys.obs, ctx.tesserae(), c, c).unwrap();
        let v = l.column(0);
        let r = v.dot(&q.dot(&v));
        if occupied {
            -0.5 * r
        } else {
            0.5 * r
        }
    };
    let (n1, e1) = (neq(), eq());
    let (ln, sn) = aux(&n1);
    let (le, se) = aux(&e1);
    let nocc = ln.nocc;
    // The G0W0 step's own renormalisation factors (the driver's settings; the
    // GW does not see the PCM options), to compare the inferred scale with
    // each orbital's own Z, not just with the other run.
    let gw = {
        let aux = sys.psys.prepare_aux(&sys.aux_bs).unwrap();
        let nmo = sys.solvated.eps_r().len();
        let gw_cfg = ferric_gw::GwConfig {
            method: ferric_gw::GwMethod::G0W0,
            qp_mos: Some(0..nmo),
            max_ev_iter: 0,
            ev_conv_thresh: 1e-4,
            pade_npts: 0,
            qp_newton_damp: 1.0,
            qp_continuation: ferric_gw::QpContinuation::Pade,
            frozen_core: 0,
            ..Default::default()
        };
        ferric_gw::run_gw_on(&aux, &sys.solvated, None, &pdep_cfg(), &gw_cfg).unwrap()
    };
    let z_gw = |p: usize| -> f64 {
        let k = gw.mo_indices.iter().position(|&m| m == p).unwrap();
        let z = gw.z_factor[k];
        if z.is_finite() && z >= 0.0 {
            z
        } else {
            1.0
        }
    };
    let mut z_seen = Vec::new();
    let mut z_min = f64::INFINITY;
    for p in [0, nocc - 1, nocc, nocc + 2] {
        let occupied = p < nocc;
        let z_n = (sn.eps_qp[p] - ln.eps_qp[p]) / sigma(&n1, p, occupied);
        let z_e = (se.eps_qp[p] - le.eps_qp[p]) / sigma(&e1, p, occupied);
        assert!(
            (z_n - z_gw(p)).abs() < 1e-6,
            "MO {p}: inferred scale {z_n:.6} vs the GW's own Z {:.6}",
            z_gw(p)
        );
        z_seen.push(z_n);
        assert!(
            (z_n - z_e).abs() < 1e-6,
            "MO {p}: Z from the neq run {z_n:.6}, from the eq run {z_e:.6}"
        );
        assert!(
            z_n > 0.3 && z_n <= 1.05,
            "MO {p}: Z = {z_n:.4} is not a renormalisation factor"
        );
        z_min = z_min.min(z_n);
    }
    // A driver that dropped the Z factor would give 1 for every orbital and pass
    // the consistency check above: at least one of these must be materially
    // below 1 (water's quasiparticle Z are 0.85-0.95).
    assert!(
        z_min < 0.97,
        "every inferred Z is ~1 (min {z_min:.4}): Z not applied?"
    );
    // One shared factor for every orbital (say 0.9 * Sigma_pol throughout)
    // would match no orbital's own Z; the orbitals' Z also differ here.
    let spread = z_seen
        .iter()
        .fold(0.0_f64, |m, &z| m.max((z - z_seen[0]).abs()));
    assert!(spread > 1e-3, "the orbitals share one Z: {z_seen:?}");
}

/// Catches: the polarisation self-energy missing, or the wrong way round. A
/// polarisable medium shrinks the quasiparticle gap (an added electron and a
/// hole are both stabilised), the equilibrium response more than the
/// nonequilibrium one, and the state-specific roots differ from the
/// local-field-only ones by far more than the solver tolerance.
#[test]
fn the_polarisation_self_energy_shrinks_the_gap() {
    let sys = system();
    let local = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(neq()),
    )
    .unwrap();
    let n = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(ss(neq())),
    )
    .unwrap();
    let e = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(ss(eq())),
    )
    .unwrap();
    eprintln!(
        "QP gap (eV): local-field {:.4}, state-specific neq {:.4}, eq {:.4}\nlowest root (Ha): local-field {:.6}, neq {:.6}, eq {:.6}",
        gap(&local) * 27.2114,
        gap(&n) * 27.2114,
        gap(&e) * 27.2114,
        local.omega[0],
        n.omega[0],
        e.omega[0]
    );
    assert!(gap(&n) < gap(&local) - 1e-3, "neq gap did not shrink");
    assert!(gap(&e) < gap(&n) - 1e-3, "eq did not shrink more than neq");
    assert!(
        (n.omega[0] - local.omega[0]).abs() > 1e-4,
        "terms are not live"
    );
    assert!(n.pcm_state_specific && !local.pcm_state_specific);
}

/// Catches: the response-dielectric range being checked only in `BsePcm::new`
/// (the fields are public, so a later assignment skipped it).
#[test]
fn a_response_dielectric_assigned_after_new_is_still_refused() {
    let sys = system();
    let mut p = neq();
    p.response_epsilon = water_pcm().epsilon + 1.0;
    let e = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(p),
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("exceeds the static dielectric"),
        "{e}"
    );
}

/// Catches: an overflow (a panic in a checked build) sizing the Davidson
/// workspace for an absurd root count, and a wrong clamp: the request must be
/// served exactly like a request for the whole transition space (the control),
/// with the same number of roots and the same spectrum, not an error and not
/// a truncated list.
#[test]
fn an_absurd_root_count_is_clamped_not_a_panic() {
    let sys = system();
    let solve = |n_roots: usize| {
        let solver = BseSolver::Davidson {
            n_roots,
            settings: DavidsonSettings {
                conv_tol: 1e-8,
                max_iter: 200,
                ..DavidsonSettings::default()
            },
        };
        run(&sys, &sys.solvated, BseMethod::Tda, solver, Some(neq()))
    };
    let probe = run(
        &sys,
        &sys.solvated,
        BseMethod::Tda,
        BseSolver::Dense,
        Some(neq()),
    )
    .unwrap();
    let dim = probe.nocc * probe.nvir;
    let control = solve(dim).expect("a request for the whole transition space");
    let huge = solve(usize::MAX).expect("the clamped request");
    assert_eq!(control.omega.len(), dim);
    assert_eq!(huge.omega.len(), control.omega.len());
    for (k, (a, b)) in huge.omega.iter().zip(control.omega.iter()).enumerate() {
        assert!((a - b).abs() < 1e-8, "root {k}: {a} vs {b}");
    }
}
