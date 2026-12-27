//! Anchors for amplitude-threshold LinLCCD. Formulation proved in
//! book/src/16-coupled-cluster/05-linlccd.md; the canonical
//! reference is ferric_cc::linlccd::linlccd — the spin-orbital einsum
//! implementation, an INDEPENDENT formulation sharing only RI integrals.
use ferric_cc::linlccd::{linlccd, LadderVariant};
use ferric_cc::linlccd_amplitude::{
    amplitude_linlccd, amplitude_linlccd_with_virtuals, AmplitudeLinLccdConfig,
};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_mp2::lmp2_amplitude::{build_vvhv, VvHv};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::scan::{assert_smooth, ethane_stretch, fourth_difference, water_dimer};
use ndarray::s;

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    obs_bs: basis::BasisSet,
    dfbs: PreparedBasis,
    rhf: ferric_scf::result::ScfResult,
}

fn setup(xyz: &str) -> Setup {
    setup_mol(
        Molecule::load_xyz(&format!(
            "{}/../../testdata/molecules/{xyz}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
}

fn setup_mol(mol: Molecule) -> Setup {
    let obs_bs = basis::bundled("6-31g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-10),
    )
    .unwrap();
    Setup {
        mol,
        obs,
        obs_bs,
        dfbs,
        rhf,
    }
}

fn canonical(su: &Setup, variant: LadderVariant, fc: usize) -> f64 {
    linlccd(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &CcConfig {
            frozen_core: fc,
            energy_conv: 1e-11,
            max_iter: 200,
            ..Default::default()
        },
        variant,
    )
    .unwrap()
    .correlation_energy
}

/// ε=0 anchors for all three tiers on water/6-31G: localized masked CG vs
/// the canonical spin-orbital solver. DriversOnly pins the shared machinery
/// (≡ RI-MP2); Hh and Full pin the two ladder contractions the proof
/// notebook derived.
#[test]
fn eps_zero_matches_canonical_spin_orbital_all_variants() {
    let su = setup("water.xyz");
    let cfg = AmplitudeLinLccdConfig {
        eps: 0.0,
        frozen_core: 1,
        ..Default::default()
    };
    for variant in [
        LadderVariant::DriversOnly,
        LadderVariant::Hh,
        LadderVariant::Full,
    ] {
        let r = amplitude_linlccd(
            &su.mol,
            &su.obs,
            &su.obs_bs,
            &su.dfbs,
            Operator::coulomb(),
            &su.rhf,
            &cfg,
            variant,
        )
        .unwrap();
        let e_can = canonical(&su, variant, 1);
        let de = r.e_corr - e_can;
        eprintln!(
            "ANCHOR water {variant:?}: E_corr={:.10} canonical={:.10} dE={de:+.3e} (cg {})",
            r.e_corr, e_can, r.cg_iterations
        );
        assert!(r.cg_converged);
        assert!(
            de.abs() < 5e-9,
            "{variant:?} eps=0 anchor FAILED: dE={de:+.3e}"
        );
    }
}

/// ε=0 on a pi system whose valence virtuals went through the Boys Newton
/// stage: LinLCCD(hh) of pyrazine/6-31G equals the canonical spin-orbital
/// solver, with the production virtuals and with valence virtuals relocalized
/// by one Jacobi sweep plus Newton from a mixed start.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn eps_zero_matches_canonical_on_pyrazine_with_newton_localized_virtuals() {
    // the second monomer of the S22x5 pyrazine dimer at 1.2 r_eq (Å)
    let xyz = "10
pyrazine
C 4.44236747 0.64313200 1.13004500
C 3.90662250 -0.64268943 1.13063100
N 3.63360143 -1.30673885 0.00000000
C 3.90662250 -0.64268943 -1.13063100
C 4.44236747 0.64313200 -1.13004500
N 4.71985240 1.30597985 0.00000000
H 4.65332561 1.15247121 2.06186400
H 3.68688698 -1.14774434 2.06239900
H 3.68688698 -1.14774434 -2.06239900
H 4.65332561 1.15247121 -2.06186400
";
    let su = setup_mol(Molecule::parse_xyz(xyz, 0, 1).unwrap());
    let production = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    // mix neighbouring valence virtuals, then relocalize them
    let nl = production.n_valence;
    let mut mixed = production.c_vloc.slice(s![.., ..nl]).to_owned();
    let (sn, cs) = 0.6f64.sin_cos();
    for j in 0..nl - 1 {
        let (a, b) = (mixed.column(j).to_owned(), mixed.column(j + 1).to_owned());
        mixed.column_mut(j).assign(&(&a * cs + &b * sn));
        mixed.column_mut(j + 1).assign(&(&b * cs - &a * sn));
    }
    let dip = ferric_integrals::oneelectron::dipole(&su.obs, [0.0; 3]).unwrap();
    let boys = ferric_mo::boys::boys_localize_checked(&mixed, &dip, 1).unwrap();
    assert!(boys.newton_iters > 0, "the Newton stage did not run");
    let mut newton = production.clone();
    newton.c_vloc.slice_mut(s![.., ..nl]).assign(&boys.c_loc);
    let cfg = AmplitudeLinLccdConfig {
        eps: 0.0,
        frozen_core: 6,
        ..Default::default()
    };
    let e_can = canonical(&su, LadderVariant::Hh, 6);
    for (what, vvhv) in [("production", &production), ("Newton", &newton)] {
        let r = amplitude_linlccd_with_virtuals(
            &su.mol,
            &su.obs,
            &su.dfbs,
            Operator::coulomb(),
            &su.rhf,
            &cfg,
            LadderVariant::Hh,
            vvhv,
        )
        .unwrap();
        let de = r.e_corr - e_can;
        eprintln!("ANCHOR pyrazine Hh, {what} virtuals: canonical={e_can:.10} dE={de:+.3e}");
        assert!(r.cg_converged);
        assert!(de.abs() < 1e-8, "{what}: dE={de:+.3e}");
    }
}

/// A TEST YOU HAVE NEVER SEEN FAIL IS AN ASSUMPTION: dropping one hard
/// virtual must break the Hh anchor.
#[test]
fn mutated_virtual_space_fails_the_anchor() {
    let su = setup("water.xyz");
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    let nvir = vvhv.c_vloc.ncols();
    let broken = VvHv {
        c_vloc: vvhv.c_vloc.slice(s![.., ..nvir - 1]).to_owned(),
        n_valence: vvhv.n_valence,
        n_hard: vvhv.n_hard - 1,
        maximum_unconfirmed: vvhv.maximum_unconfirmed,
        ranked_hard: vvhv.ranked_hard,
        hard_atom: vvhv.hard_atom[..vvhv.n_hard - 1].to_vec(),
    };
    let cfg = AmplitudeLinLccdConfig {
        eps: 0.0,
        frozen_core: 1,
        ..Default::default()
    };
    let r = amplitude_linlccd_with_virtuals(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
        LadderVariant::Hh,
        &broken,
    )
    .unwrap();
    let e_can = canonical(&su, LadderVariant::Hh, 1);
    let de = (r.e_corr - e_can).abs();
    eprintln!("MUTATION water Hh: |dE|={de:.3e} (must exceed 1e-6)");
    assert!(de > 1e-6, "mutation NOT detected: |dE|={de:.3e}");
}

/// Masked sweep smoke on the Hh tier: converges, error one-sided
/// (under-correlation, the Hylleraas argument from the proof notebook),
/// counters live.
#[test]
fn masked_sweep_is_one_sided_hh() {
    let su = setup("water.xyz");
    let full = AmplitudeLinLccdConfig {
        eps: 0.0,
        frozen_core: 1,
        ..Default::default()
    };
    let r0 = amplitude_linlccd(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &full,
        LadderVariant::Hh,
    )
    .unwrap();
    let cfg = AmplitudeLinLccdConfig {
        eps: 1e-3,
        frozen_core: 1,
        ..Default::default()
    };
    let r = amplitude_linlccd(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
        LadderVariant::Hh,
    )
    .unwrap();
    let de = r.e_corr - r0.e_corr;
    eprintln!(
        "water Hh eps=1e-3: dE={de:+.3e} keep={:.4} (cg {} vs full {})",
        r.keep_fraction, r.cg_iterations, r0.cg_iterations
    );
    assert!(r.cg_converged);
    assert!(r.keep_fraction < 1.0, "mask did not bite");
    assert!(de > 0.0, "threshold error must be one-sided, got {de:+.3e}");
}

/// LinLCCD's energy is LINEAR, first order in the CG residual, so it must not
/// pick up the molecular LMP2's relaxed Hylleraas tolerance: the default stays
/// 1e-11 and the solve actually runs to it.
#[test]
fn linear_energy_keeps_the_strict_cg_tolerance() {
    let cfg = AmplitudeLinLccdConfig {
        eps: 1e-4,
        frozen_core: 1,
        ..Default::default()
    };
    assert_eq!(cfg.cg_rtol, 1e-11);
    let su = setup("water.xyz");
    let r = amplitude_linlccd(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
        LadderVariant::Hh,
    )
    .unwrap();
    assert!(r.cg_converged);
    assert!(r.cg_relres < 1e-11, "relres {:.3e}", r.cg_relres);
}

/// Every ladder variant along the water dimer in steps of 0.002 Angstrom: no
/// step with the default smooth cutoff, steps with the sharp mask.
#[test]
fn the_energy_does_not_step_along_a_scan() {
    let points: Vec<Setup> = water_dimer(21, 0.002).into_iter().map(setup_mol).collect();
    for variant in [
        LadderVariant::DriversOnly,
        LadderVariant::Hh,
        LadderVariant::Full,
    ] {
        let along = |switch_ratio: f64| -> Vec<f64> {
            let cfg = AmplitudeLinLccdConfig {
                eps: 1e-3,
                switch_ratio,
                ..Default::default()
            };
            let run = |su: &Setup| {
                let op = Operator::coulomb();
                amplitude_linlccd(
                    &su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &cfg, variant,
                )
                .unwrap()
                .e_corr
            };
            points.iter().map(run).collect()
        };
        let (smooth, sharp) = (along(SWITCH_RATIO_DEFAULT), along(1.0));
        assert_smooth(&format!("local LinLCCD {variant:?}"), &smooth, &sharp, 1e-9);
    }
}

/// Along the C-C stretch of ethane the couplings between plain Boys orbitals
/// drive amplitudes whose integrals are small, and with the integral as the only
/// gate the energy rises and falls back within 0.01 Angstrom. With the gates on
/// the Fock couplings it does not.
#[test]
fn the_fock_gates_smooth_the_ethane_stretch() {
    let points: Vec<Setup> = ethane_stretch(1.46, 17, 0.01)
        .into_iter()
        .map(setup_mol)
        .collect();
    let largest = |switch_ratio: f64, lambda_boys: f64, fock_screen: Option<f64>| {
        let cfg = AmplitudeLinLccdConfig {
            eps: 1e-4,
            switch_ratio,
            lambda_boys,
            fock_screen,
            ..Default::default()
        };
        let (op, hh) = (Operator::coulomb(), LadderVariant::Hh);
        let run = |s: &Setup| {
            amplitude_linlccd(&s.mol, &s.obs, &s.obs_bs, &s.dfbs, op, &s.rhf, &cfg, hh)
                .unwrap()
                .e_corr
        };
        fourth_difference(&points.iter().map(run).collect::<Vec<f64>>())
    };
    let AmplitudeLinLccdConfig {
        lambda_boys: default,
        fock_screen: gates,
        ..
    } = AmplitudeLinLccdConfig::default();
    let [smooth, boys] = [default, 0.0].map(|l| largest(SWITCH_RATIO_DEFAULT, l, gates));
    let no_gates = largest(SWITCH_RATIO_DEFAULT, 0.0, None);
    let sharp = largest(1.0, default, gates);
    println!(
        "largest fourth difference: default {smooth:.2e}, plain Boys {boys:.2e}, \
         and without the Fock gates {no_gates:.2e}, sharp {sharp:.2e} Ha"
    );
    assert!(10.0 * smooth.max(boys) < no_gates && smooth < sharp);
}

/// A λ-Boys optimiser stopped after one sweep does not stop the run, on the
/// global and the integral-direct path: it goes on with a warning, and at
/// ε = 0 the energy is the converged one.
#[test]
fn an_unconverged_lambda_boys_step_goes_on_with_a_warning() {
    use ferric_cc::linlccd_amplitude::amplitude_linlccd_direct;
    use ferric_mo::boys::{LambdaBoysSolver, LAMBDA_BOYS_SOLVER};
    let su = setup("water.xyz");
    let op = Operator::coulomb();
    let config = |eps: f64, sweeps: usize, newton: usize| AmplitudeLinLccdConfig {
        eps,
        lambda_boys_solver: LambdaBoysSolver {
            jacobi_sweeps: sweeps,
            newton_iters: newton,
            ..LAMBDA_BOYS_SOLVER
        },
        ..Default::default()
    };
    let run = |cfg: &AmplitudeLinLccdConfig| {
        let v = LadderVariant::Hh;
        amplitude_linlccd(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, cfg, v).unwrap()
    };
    let (full, stopped) = (run(&config(0.0, 100, 30)), run(&config(0.0, 1, 0)));
    assert_eq!(full.lambda_boys.stopped_short_warning(), None);
    let d = (full.e_corr - stopped.e_corr).abs();
    assert!(d < 1e-10, "eps = 0: {d:e} Ha apart");
    let masked = run(&config(1e-3, 1, 0));
    let direct = amplitude_linlccd_direct(
        &su.mol,
        &su.obs,
        &su.obs_bs,
        &su.dfbs,
        op,
        &su.rhf,
        &config(1e-3, 1, 0),
        &Default::default(),
        LadderVariant::Hh,
    )
    .unwrap()
    .0;
    for r in [&stopped, &masked, &direct] {
        assert!(r.e_corr.is_finite() && r.e_corr < 0.0);
        let w = r.lambda_boys.stopped_short_warning().expect("a warning");
        assert!(w.contains("lambda_boys = 10"), "{w}");
    }
}
