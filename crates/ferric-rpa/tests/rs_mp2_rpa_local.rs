//! `rs_mp2_lr_rpa_local_on`: the ε local approximation of SR-MP2 + LR-RPA.
//!
//! # What is claimed
//!
//! - ε = 0 keeps every amplitude, so the local route returns the RI scan
//!   (same aux basis, same per-operator metric) range by range: MP2, dMP2, the
//!   ring, and both formulations' `e_corr`. The bar is the amplitude
//!   solvers' own (PCG energy target 1e-10 Ha, Riccati rtol 1e-12).
//! - For ε > 0 the error against that RI scan shrinks as ε shrinks; the test
//!   prints the measured errors and the log-log slope of each, and asserts
//!   only monotone shrinkage (the slope is a measurement, not a bound).
//! - Along a fine distance scan the energy does not step (the sharp mask,
//!   `switch_ratio = 1`, does).
//! - The terf split, a negative ε and a non-finite ε are refused.
//!
//! System: water, cc-pVDZ / cc-pvdz-rifit, ω = 0.42 Å⁻¹ (erf).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_mp2::lmp2_amplitude::CgEnergyTarget;
use ferric_rpa::rs_mp2_rpa::{
    rs_mp2_lr_rpa_points_on, Attenuator, RingSelection, RsMp2RpaConfig, RsMp2RpaFormulation,
    RsMp2RpaResult, ScanPoint,
};
use ferric_rpa::rs_mp2_rpa_local::{rs_mp2_lr_rpa_local_on, RsMp2RpaLocal};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};
use ferric_testkit::scan::{assert_smooth, water_dimer};

const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
const BOTH: [RsMp2RpaFormulation; 2] = [
    RsMp2RpaFormulation::LrRings,
    RsMp2RpaFormulation::MixedRings,
];

fn setup() -> (PreparedSystem, ScfResult, basis::BasisSet) {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    setup_of(mol, "cc-pvdz", "cc-pvdz-rifit")
}

fn setup_of(mol: Molecule, obs: &str, aux: &str) -> (PreparedSystem, ScfResult, basis::BasisSet) {
    let obs_bs = basis::bundled(obs).unwrap();
    let sys = PreparedSystem::new(mol, &obs_bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let rhf = solve_rhf(
        &ParallelContext::default(),
        sys.mol(),
        sys.basis(),
        Operator::coulomb(),
        &bounds,
        &RhfConfig::default()
            .with_max_iter(400)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-10),
    )
    .unwrap();
    assert!(rhf.converged);
    (sys, rhf, basis::bundled(aux).unwrap())
}

fn points() -> Vec<ScanPoint> {
    let w = 0.42 * ferric_core::units::BOHR_INV_PER_ANG_INV;
    vec![ScanPoint::erf(w)]
}

/// The terms the local route fills, as (label, value) pairs.
fn terms(r: &RsMp2RpaResult) -> Vec<(&'static str, f64)> {
    let mut v = vec![
        ("MP2[C]", r.full.e_mp2),
        ("MP2[LR]", r.lr.e_mp2),
        ("MP2[SR]", r.sr.e_mp2),
    ];
    v.push(("dMP2[LR]", r.lr.dmp2));
    v.push(("ring[C]", r.full.ring.unwrap()));
    v.push(("ring[LR]", r.lr.ring.unwrap()));
    v.push(("ring[SR]", r.sr.ring.unwrap()));
    v.push(("dMP2[C]", r.full.dmp2));
    v.push(("dMP2[SR]", r.sr.dmp2));
    v
}

#[test]
fn eps_zero_is_the_ri_scan_and_the_error_shrinks_with_eps() {
    let (sys, rhf, aux_bs) = setup();
    let aux = sys.prepare_aux(&aux_bs).unwrap();
    // The local Riccati solve is exact in frequency; the RI scan's default
    // quadrature is converged far below the local approximation measured here.
    let cfg = RsMp2RpaConfig {
        rings: RingSelection::All,
        ..Default::default()
    };
    let exact = rs_mp2_lr_rpa_points_on(&aux, &rhf, &cfg, &points(), &BOTH).unwrap();
    let strict = CgEnergyTarget::Ha(1e-10);
    let run = |eps: f64| {
        let local = RsMp2RpaLocal {
            eps,
            cg_energy_target: strict,
            ..RsMp2RpaLocal::new(eps)
        };
        rs_mp2_lr_rpa_local_on(&aux, &rhf, &cfg, &local, &points(), &BOTH).unwrap()
    };

    // ε = 0: the RI scan, range by range and formulation by formulation.
    let z = run(0.0);
    for (l, e) in z.iter().zip(&exact) {
        for ((name, a), (_, b)) in terms(l).into_iter().zip(terms(e)) {
            assert!((a - b).abs() < 2e-9, "eps=0 {name}: {a} vs {b}");
        }
        assert!((l.e_corr - e.e_corr).abs() < 2e-9, "e_corr {l:?} {e:?}");
    }

    // ε > 0: lr-rings (index 0) and mixed-rings (index 1) errors against the RI scan.
    let eps_list = [3e-3, 1e-3, 3e-4, 1e-4];
    let mut err_b = Vec::new();
    let mut err_t = Vec::new();
    println!(
        "eps       err(lr-rings)        err(mixed-rings)        err(D[C])     err(D[SR])    err(ring C)   err(dMP2 C)"
    );
    for &eps in &eps_list {
        let r = run(eps);
        let (b, t) = (&r[0], &r[1]);
        let (eb, et) = (b.e_corr - exact[0].e_corr, t.e_corr - exact[1].e_corr);
        let dc = t.e_delta_drpa_full.unwrap() - exact[1].e_delta_drpa_full.unwrap();
        let ds = t.e_delta_drpa_sr.unwrap() - exact[1].e_delta_drpa_sr.unwrap();
        let rc = t.full.ring.unwrap() - exact[1].full.ring.unwrap();
        let mc = t.full.dmp2 - exact[1].full.dmp2;
        println!(
            "{eps:8.1e}  {eb:12.4e}  {et:12.4e}  {dc:12.4e}  {ds:12.4e}  {rc:12.4e}  {mc:12.4e}"
        );
        err_b.push(eb.abs());
        err_t.push(et.abs());
    }
    for errs in [&err_b, &err_t] {
        for w in errs.windows(2) {
            assert!(w[1] <= w[0] * 1.0000001 + 1e-10, "not shrinking: {errs:?}");
        }
        assert!(errs[3] < errs[0], "{errs:?}");
    }
    let slope = |errs: &[f64]| {
        let (e0, e1) = (errs[0].max(1e-14), errs[3].max(1e-14));
        (e0 / e1).ln() / (eps_list[0] / eps_list[3]).ln()
    };
    println!(
        "log-log slope over 3e-3..1e-4: lr-rings {:.2}, mixed-rings {:.2}",
        slope(&err_b),
        slope(&err_t)
    );
}

/// The water dimer in steps of 0.002 Angstrom, both formulations.
#[test]
fn the_energy_does_not_step_along_a_scan() {
    let cfg = RsMp2RpaConfig {
        rings: RingSelection::All,
        ..Default::default()
    };
    let mut curves = [(); 4].map(|_| Vec::new());
    for mol in water_dimer(21, 0.002) {
        let (sys, rhf, aux_bs) = setup_of(mol, "6-31g", "cc-pvdz-ri");
        let aux = sys.prepare_aux(&aux_bs).unwrap();
        for (k, switch_ratio) in [SWITCH_RATIO_DEFAULT, 1.0].into_iter().enumerate() {
            let local = RsMp2RpaLocal {
                switch_ratio,
                cg_energy_target: CgEnergyTarget::Ha(1e-11),
                ..RsMp2RpaLocal::new(1e-3)
            };
            let r = rs_mp2_lr_rpa_local_on(&aux, &rhf, &cfg, &local, &points(), &BOTH).unwrap();
            curves[k].push(r[0].e_corr);
            curves[2 + k].push(r[1].e_corr);
        }
    }
    let [smooth_b, sharp_b, smooth_t, sharp_t] = &curves;
    assert_smooth("rs-mp2-rpa local, lr-rings", smooth_b, sharp_b, 1e-9);
    assert_smooth("rs-mp2-rpa local, mixed-rings", smooth_t, sharp_t, 1e-9);
}

#[test]
fn refusals() {
    let (sys, rhf, aux_bs) = setup();
    let aux = sys.prepare_aux(&aux_bs).unwrap();
    let cfg = RsMp2RpaConfig::default();
    let f = &[RsMp2RpaFormulation::LrRings];
    let go = |cfg: &RsMp2RpaConfig, eps: f64| {
        rs_mp2_lr_rpa_local_on(&aux, &rhf, cfg, &RsMp2RpaLocal::new(eps), &points(), f)
    };
    for bad in [-1e-3, f64::NAN, f64::INFINITY] {
        let e = go(&cfg, bad).unwrap_err().to_string();
        assert!(e.contains("eps must be finite"), "{e}");
    }
    let terf = RsMp2RpaConfig {
        attenuator: Attenuator::Terf,
        ..Default::default()
    };
    let e = go(&terf, 1e-3).unwrap_err().to_string();
    assert!(e.contains("signed"), "{e}");
    let small = RsMp2RpaConfig {
        lr_aux_threshold: Some(1e-2),
        ..Default::default()
    };
    let e = go(&small, 1e-3).unwrap_err().to_string();
    assert!(e.contains("lr_aux_threshold"), "{e}");
    // A window without the small set would otherwise be dropped without a word.
    let window = RsMp2RpaConfig {
        lr_local_fit: Some(ferric_rpa::lr_local_fit::LrLocalFit {
            inner: 4.0,
            outer: 7.0,
            response: None,
        }),
        ..Default::default()
    };
    let e = go(&window, 1e-3).unwrap_err().to_string();
    assert!(e.contains("lr_local_fit"), "{e}");
    let e = rs_mp2_lr_rpa_local_on(&aux, &rhf, &cfg, &RsMp2RpaLocal::new(1e-3), &points(), &[])
        .unwrap_err()
        .to_string();
    assert!(e.contains("formulation"), "{e}");
}

/// A λ-Boys optimiser stopped after one sweep does not stop the run: it goes on
/// with a warning, and at ε = 0 the energy is the converged one.
#[test]
fn an_unconverged_lambda_boys_step_goes_on_with_a_warning() {
    use ferric_mo::boys::{LambdaBoysSolver, LAMBDA_BOYS_SOLVER};
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let (sys, rhf, aux_bs) = setup_of(mol, "6-31g", "cc-pvdz-ri");
    let aux = sys.prepare_aux(&aux_bs).unwrap();
    let run = |eps: f64, solver| {
        let local = RsMp2RpaLocal {
            lambda_boys_solver: solver,
            cg_energy_target: CgEnergyTarget::Ha(1e-10),
            ..RsMp2RpaLocal::new(eps)
        };
        let cfg = RsMp2RpaConfig::default();
        rs_mp2_lr_rpa_local_on(&aux, &rhf, &cfg, &local, &points(), &BOTH).unwrap()
    };
    let short = LambdaBoysSolver {
        jacobi_sweeps: 1,
        newton_iters: 0,
        ..LAMBDA_BOYS_SOLVER
    };
    let warning = |r: &RsMp2RpaResult| {
        r.lambda_boys
            .as_ref()
            .and_then(|l| l.stopped_short_warning())
    };
    let (full, stopped) = (run(0.0, LAMBDA_BOYS_SOLVER), run(0.0, short));
    for (a, b) in full.iter().zip(&stopped) {
        assert_eq!(warning(a), None);
        let d = (a.e_corr - b.e_corr).abs();
        assert!(d < 1e-9, "eps = 0: {d:e} Ha apart");
    }
    for r in stopped.iter().chain(&run(1e-3, short)) {
        assert!(r.e_corr.is_finite() && r.e_corr < 0.0);
        let w = warning(r).expect("a warning");
        assert!(w.contains("lambda_boys = 10"), "{w}");
    }
}
