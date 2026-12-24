//! Lindh (1995) model Hessian and the ratio trust-radius rule.
//!
//! # Exactness anchor
//!
//! `initial_hessian = Some(Simple)` with `trust_update = Fixed` is the search
//! that existed before both options. [`RECORDED`] holds every evaluated energy
//! of six such optimizations, captured with this file's runner on commit
//! 842f9716d before `optimize.rs` was changed. The step count is asserted
//! exactly. The energies are asserted bitwise when `FERRIC_BITWISE_ANCHOR=1`
//! (the capture box) and to 1e-12 Ha otherwise: the same GEMM dispatch caveat
//! as `internal_coord_optimize.rs` (CI reproduced the H2 anchor to 5 ulp,
//! 1.1e-15 Ha).
//!
//! The pin runs each geometry's SCF on the path it was captured on: without
//! the density-fitted pre-stage
//! ([`ferric_scf::optimize::optimize_geometry_with_df_guess`] with `false`).
//! It pins the OPTIMIZER; at the default SCF thresholds the evaluated energies
//! also carry the SCF's stopping point, which any change of SCF start moves.
//! MEASURED 2026-12-06 (`probe_scf_path_spread`, debug-assert test profile),
//! max |E - recorded| over each trace, on the capture's SCF code: warm start
//! off instead of on up to 2.4e-6 Ha (ethane, internals; 4.3e-7 ethane
//! Cartesian), the same at tight SCF (density 1e-10) up to 2.0e-6; with the
//! fitted pre-stage up to 2.2e-6. 1 vs 6 threads: identical to 7e-14. Step
//! counts and final energies (within 3e-9 Ha) agree in every variant. So a
//! default-threshold trajectory is reproducible only for a fixed SCF path,
//! and the production path (pre-stage on) is checked separately by
//! [`the_default_scf_path_reaches_the_recorded_minima`] against a bound from
//! the optimizer's own gates.
//!
//! # Hypotheses
//!
//! Physics: a model Hessian that separates stiff stretches from soft torsions,
//! and a trust radius that grows on good steps, cut the step count on floppy
//! molecules. Artifact: a rejected step that is still counted as a move, or a
//! predicted change with the wrong sign, would show up as accepted uphill steps
//! or as a radius that never grows; [`ratio_rule_never_keeps_an_uphill_step`]
//! and the `ratio_trust_update` unit table target those.

use ferric_core::model_hessian::lindh_cartesian_hessian;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_scf::optimize::{
    optimize_coordinates, optimize_geometry, CoordSystem, InitialHessian, OptimizeConfig,
    OptimizeResult, TrustUpdate, TRUST_ENERGY_NOISE,
};
use ferric_scf::rhf::RhfConfig;

fn rhf_cfg() -> RhfConfig {
    RhfConfig::default().with_energy_conv(1e-10)
}

fn water_distorted() -> Molecule {
    Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0.9 0\nH 0 -0.3 0.85\n", 0, 1).unwrap()
}

fn h2o2_distorted() -> Molecule {
    Molecule::parse_xyz(
        "4\nH2O2\nO  0.000  0.734  -0.055\nO  0.000 -0.734  -0.055\n\
         H  0.839  0.885   0.435\nH -0.839 -0.885   0.435\n",
        0,
        1,
    )
    .unwrap()
}

fn ethane_distorted() -> Molecule {
    Molecule::parse_xyz(
        "8\nethane\n\
         C  0.000  0.000  0.800\nC  0.000  0.000 -0.800\n\
         H  1.050  0.000  1.180\nH -0.525  0.909  1.180\nH -0.525 -0.909  1.180\n\
         H  1.000  0.150 -1.180\nH -0.575  0.840 -1.180\nH -0.425 -0.990 -1.180\n",
        0,
        1,
    )
    .unwrap()
}

fn molecule(tag: &str) -> Molecule {
    match tag {
        "h2o" => water_distorted(),
        "h2o2" => h2o2_distorted(),
        "ethane" => ethane_distorted(),
        _ => unreachable!(),
    }
}

fn coords(tag: &str) -> CoordSystem {
    match tag {
        "cart" => CoordSystem::Cartesian,
        "int" => CoordSystem::RedundantInternal,
        _ => unreachable!(),
    }
}

fn run(mol: &Molecule, cfg: &OptimizeConfig) -> OptimizeResult {
    let ctx = ParallelContext::default();
    optimize_geometry(&ctx, mol, "sto-3g", Operator::coulomb(), &rhf_cfg(), cfg).unwrap()
}

/// [`run`] on the SCF path the recorded trajectories were captured on (no
/// density-fitted pre-stage; see the module doc).
fn run_capture_path(mol: &Molecule, cfg: &OptimizeConfig) -> OptimizeResult {
    let ctx = ParallelContext::default();
    ferric_scf::optimize::optimize_geometry_with_df_guess(
        &ctx,
        mol,
        "sto-3g",
        Operator::coulomb(),
        &rhf_cfg(),
        cfg,
        false,
    )
    .unwrap()
}

fn cfg(cs: CoordSystem, ih: InitialHessian, tu: TrustUpdate) -> OptimizeConfig {
    OptimizeConfig {
        trust_radius: 0.1,
        coord_system: cs,
        initial_hessian: Some(ih),
        trust_update: tu,
        ..Default::default()
    }
}

/// `(system, coordinates, steps, energy bits of every evaluation)`, RHF/STO-3G,
/// trust radius 0.1, captured on 842f9716d (see the module doc).
const RECORDED: &[(&str, &str, usize, &[u64])] = &[
    (
        "h2o",
        "cart",
        7,
        &[
            0xc052bc6536494687,
            0xc052bd8658366454,
            0xc052bdced31d1bed,
            0xc052bdd0ea3972a5,
            0xc052bdd121d1cb79,
            0xc052bdd14d248f7c,
            0xc052bdd153184bc3,
            0xc052bdd153563e07,
        ],
    ),
    (
        "h2o",
        "int",
        5,
        &[
            0xc052bc6536494687,
            0xc052bd5d6fa230d5,
            0xc052bdb87c5c7ea2,
            0xc052bdd101fda83a,
            0xc052bdd152ae7f9d,
            0xc052bdd153559dcc,
        ],
    ),
    (
        "h2o2",
        "cart",
        6,
        &[
            0xc062984471a5f321,
            0xc06298793295dcc2,
            0xc062987a776663a8,
            0xc062987a975cac67,
            0xc062987ab5b3eb05,
            0xc062987abed17f8f,
            0xc062987abfc99dbd,
        ],
    ),
    (
        "h2o2",
        "int",
        9,
        &[
            0xc062984471a5f321,
            0xc0629872c5f85643,
            0xc0629878c8d8f902,
            0xc062987989bb211a,
            0xc062987a93c7835d,
            0xc062987aaed43a0b,
            0xc062987acadae2a0,
            0xc062987ad39220e5,
            0xc062987ad9dbf0df,
            0xc062987ada3fc2c8,
        ],
    ),
    (
        "ethane",
        "cart",
        44,
        &[
            0xc05392d200935c46,
            0xc0539319faa99b98,
            0xc0539342bda9e8bc,
            0xc053934ba86e85c2,
            0xc053934d615db84e,
            0xc053934eed317603,
            0xc053934f8c4254a0,
            0xc053934fba3575b1,
            0xc053934fcd188ea4,
            0xc053934fe60ba7a5,
            0xc053935002be9ae0,
            0xc05393501d05c3cf,
            0xc053935035b9d89a,
            0xc05393505d5ac84b,
            0xc0539350b9325d1a,
            0xc0539351b00f4786,
            0xc0539352c420dad2,
            0xc0539353ecddbefd,
            0xc05393551d020280,
            0xc05393565195057a,
            0xc05393579a704178,
            0xc053935925112db4,
            0xc053935b3cd9dcb6,
            0xc053935e39c20f1c,
            0xc0539362656fbe0c,
            0xc0539367cc5d0cee,
            0xc053936e18779b42,
            0xc0539374d81665d2,
            0xc053937ba34e121a,
            0xc05393821527bd36,
            0xc0539387e9a3f13a,
            0xc053938cc4b22600,
            0xc0539390f125d351,
            0xc0539392c043d2e2,
            0xc0539394b5414684,
            0xc0539396341d1360,
            0xc05393976fad818e,
            0xc0539397fd632110,
            0xc053939827b55ee0,
            0xc053939845edb0be,
            0xc05393985507cba6,
            0xc05393985c8d638c,
            0xc053939863492022,
            0xc0539398698cb5f0,
            0xc05393986d983dec,
        ],
    ),
    (
        "ethane",
        "int",
        19,
        &[
            0xc05392d200935c46,
            0xc05393263c812dca,
            0xc05393440e641707,
            0xc05393525bdce0dc,
            0xc0539349ba6c39b4,
            0xc053935b7ee99dda,
            0xc053936991af0345,
            0xc0539366573677dd,
            0xc053937bc8875686,
            0xc05393830e9d6226,
            0xc05393863d7f091a,
            0xc053939021e0db2c,
            0xc053939719fe8a6f,
            0xc0539395750d9b6e,
            0xc053939275e6717d,
            0xc05393920a156b0f,
            0xc0539397f8175a12,
            0xc0539398653d85f2,
            0xc0539398705e94c4,
            0xc053939872613af6,
        ],
    ),
];

/// Energies may differ from the capture box by GEMM rounding, which the
/// optimizer amplifies step by step: 1.1e-15 Ha on the capture box, 1.25e-12 Ha
/// at ethane's evaluation 33 on a CI runner. 1e-10 Ha is four orders below
/// `e_conv`.
const TRACE_BAND: f64 = 1e-10;

#[test]
fn simple_hessian_and_fixed_trust_reproduce_the_recorded_trajectories() {
    let bitwise = std::env::var("FERRIC_BITWISE_ANCHOR").is_ok_and(|v| v == "1");
    for &(tag, ctag, steps, trace) in RECORDED {
        let r = run_capture_path(
            &molecule(tag),
            &cfg(coords(ctag), InitialHessian::Simple, TrustUpdate::Fixed),
        );
        assert!(r.converged, "{tag} {ctag}");
        assert_eq!(r.steps, steps, "{tag} {ctag}: step count");
        assert_eq!(r.rejected_steps, 0, "{tag} {ctag}");
        assert_eq!(
            r.energy_trace.len(),
            trace.len(),
            "{tag} {ctag}: evaluations"
        );
        for (k, (&e, &bits)) in r.energy_trace.iter().zip(trace).enumerate() {
            let want = f64::from_bits(bits);
            if bitwise {
                assert_eq!(
                    e.to_bits(),
                    bits,
                    "{tag} {ctag} evaluation {k}: {e:.17} vs {want:.17}"
                );
            } else {
                assert!(
                    (e - want).abs() < TRACE_BAND,
                    "{tag} {ctag} evaluation {k}: {e:.17} vs {want:.17}"
                );
            }
        }
        assert_eq!(r.energy.to_bits(), r.energy_trace.last().unwrap().to_bits());
    }
}

/// The production SCF path (the density-fitted pre-stage at every geometry)
/// reaches each recorded minimum. Its trajectory is not pinned (module doc:
/// equally valid SCF paths move a default-threshold trace by up to 2.4e-6 Ha),
/// so the bar comes from the optimizer's gates: both runs stop with
/// `g_rms < g_rms_thresh`, so each final energy lies within
/// `|g|^2 / (2 k_soft) <= 3N g_rms_thresh^2 / (2 k_soft)` of the minimum, and
/// the two within twice that. `k_soft` = 3e-3 Ha/Bohr^2 is the Cartesian
/// curvature of a bonded torsion (`MODEL_HESSIAN_FLOOR`'s docs), the softest
/// mode here. Measured 2026-12-06: final |dE| <= 4e-10 Ha against a bar of
/// 2.7e-4 (water) to 7.2e-4 (ethane); the bar catches a pre-stage that changed
/// the state the SCF converges to, not SCF-threshold noise.
#[test]
fn the_default_scf_path_reaches_the_recorded_minima() {
    const K_SOFT: f64 = 3e-3;
    for &(tag, ctag, _, trace) in RECORDED {
        let mol = molecule(tag);
        let oc = cfg(coords(ctag), InitialHessian::Simple, TrustUpdate::Fixed);
        let r = run(&mol, &oc);
        assert!(r.converged, "{tag} {ctag}");
        let three_n = 3.0 * mol.atoms.len() as f64;
        let bar = three_n * oc.g_rms_thresh.powi(2) / K_SOFT;
        let want = f64::from_bits(*trace.last().unwrap());
        let de = (r.energy - want).abs();
        eprintln!(
            "{tag} {ctag}: final |dE| {de:.2e} Ha (bar {bar:.2e}), steps {}",
            r.steps
        );
        assert!(de <= bar, "{tag} {ctag}: final |dE| {de:e} > {bar:e}");
    }
}

/// Measurement probe (fix-geomscf, item C): how far each RECORDED trajectory
/// moves between equally valid SCF paths at the DEFAULT SCF thresholds, on
/// the pre-stage-off path (the capture's), against the fitted pre-stage.
/// Prints only. `cargo test --test optimizer_model_hessian -- --ignored
/// --nocapture probe_scf_path_spread`.
#[test]
#[ignore = "measurement probe; prints the spreads"]
fn probe_scf_path_spread() {
    use ferric_scf::optimize::optimize_geometry_with_df_guess;
    let ctx = ParallelContext::default();
    let tight = RhfConfig::default()
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for &(tag, ctag, steps, trace) in RECORDED {
        let mol = molecule(tag);
        let base = cfg(coords(ctag), InitialHessian::Simple, TrustUpdate::Fixed);
        let cold = OptimizeConfig {
            scf_warm_start: false,
            ..base.clone()
        };
        let go = |scf: &RhfConfig, oc: &OptimizeConfig, df: bool| {
            optimize_geometry_with_df_guess(&ctx, &mol, "sto-3g", Operator::coulomb(), scf, oc, df)
                .unwrap()
        };
        let variants: Vec<(&str, OptimizeResult)> = vec![
            ("off warm", go(&rhf_cfg(), &base, false)),
            ("off cold", go(&rhf_cfg(), &cold, false)),
            (
                "off warm 1thr",
                pool1.install(|| go(&rhf_cfg(), &base, false)),
            ),
            ("on warm", go(&rhf_cfg(), &base, true)),
            ("on cold", go(&rhf_cfg(), &cold, true)),
            ("off warm tight", go(&tight, &base, false)),
            ("on warm tight", go(&tight, &base, true)),
        ];
        let rec: Vec<f64> = trace.iter().map(|&b| f64::from_bits(b)).collect();
        for (name, r) in &variants {
            let n = r.energy_trace.len().min(rec.len());
            let de = (0..n).fold(0.0f64, |m, k| m.max((r.energy_trace[k] - rec[k]).abs()));
            let dfin = r.energy - rec[rec.len() - 1];
            println!(
                "PROBE {tag} {ctag} {name:>15}: steps {} (rec {steps}) evals {} (rec {}) \
                 max|dE| vs rec {de:.3e} final dE {dfin:+.3e}",
                r.steps,
                r.energy_trace.len(),
                rec.len()
            );
        }
    }
}

/// Timing probe (fix-geomscf, item G): the same optimization with and
/// without the fitted pre-stage, interleaved in one release binary. Env:
/// `PROBE_XYZ` (path), `PROBE_BASIS`, `PROBE_XC` (empty = RHF),
/// `PROBE_DF_J_AUX` (empty = exact J), `PROBE_STEPS`, `PROBE_ORDER` (e.g.
/// "10" = on then off). Run with `FERRIC_TIMING=1`: the stage timers
/// `opt-step:scf` and `scf:df-pre-stage` print per evaluation, the warm-start
/// summary the exact/fitted iterations, and this the trace and the wall time.
#[test]
#[ignore = "timing probe; needs PROBE_* env"]
fn probe_pre_stage_timing() {
    use ferric_scf::optimize::optimize_geometry_with_df_guess;
    let var = |k: &str| std::env::var(k).unwrap_or_default();
    let mol = Molecule::load_xyz(&var("PROBE_XYZ")).unwrap();
    let mut scf = RhfConfig::default();
    if !var("PROBE_XC").is_empty() {
        scf = scf.with_xc(var("PROBE_XC"));
    }
    if !var("PROBE_DF_J_AUX").is_empty() {
        scf = scf
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse(&var("PROBE_DF_J_AUX")).unwrap());
    }
    scf = scf.with_ks_fits();
    let oc = OptimizeConfig {
        max_steps: var("PROBE_STEPS").parse().unwrap(),
        ..Default::default()
    };
    let ctx = ParallelContext::default();
    for c in var("PROBE_ORDER").chars() {
        let on = c == '1';
        println!("PROBE-RUN pre_stage={on}");
        let t = std::time::Instant::now();
        let r = optimize_geometry_with_df_guess(
            &ctx,
            &mol,
            &var("PROBE_BASIS"),
            Operator::coulomb(),
            &scf,
            &oc,
            on,
        )
        .unwrap();
        println!(
            "PROBE-END pre_stage={on} wall {:.1} s steps {} trace {:?}",
            t.elapsed().as_secs_f64(),
            r.steps,
            r.energy_trace
        );
    }
}

/// The Rust Lindh Hessian equals the brute-force numpy sum of
/// `scripts/lindh_hessian_sympy.py` (no neighbour-list screening there), for
/// water and ethanol. 1e-12 Ha/Bohr²: the entries are O(1) sums of a few
/// hundred terms, so rounding is ~1e-15.
#[test]
fn lindh_hessian_matches_the_numpy_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/lindh_model_hessian.json"
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for name in ["water", "ethanol"] {
        let sys = &v["systems"][name];
        let atoms = sys["atoms"].as_array().unwrap();
        let mut xyz = format!("{}\n{name}\n", atoms.len());
        for a in atoms {
            let z = a[0].as_i64().unwrap() as i32;
            let p: Vec<f64> = a[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            let sym = match z {
                1 => "H",
                6 => "C",
                8 => "O",
                _ => panic!("reference has Z = {z}"),
            };
            xyz.push_str(&format!("{sym} {:.17} {:.17} {:.17}\n", p[0], p[1], p[2]));
        }
        let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
        let h = lindh_cartesian_hessian(&mol).unwrap();
        let reference = sys["hessian"].as_array().unwrap();
        let mut worst = 0.0f64;
        for (i, row) in reference.iter().enumerate() {
            for (j, x) in row.as_array().unwrap().iter().enumerate() {
                worst = worst.max((h[(i, j)] - x.as_f64().unwrap()).abs());
            }
        }
        assert!(worst < 1e-12, "{name}: max |H_rust - H_numpy| = {worst:e}");
    }
}

/// Under the ratio rule no accepted point is higher than the one before it
/// (beyond the noise band), whatever the initial Hessian or coordinates. The
/// trace holds every evaluation; an evaluation above the last kept energy must
/// be one the optimizer counted as rejected, and the returned energy is the
/// last kept one. Ethane in internals does take uphill trial steps under this
/// rule (1 with Simple, 1 with Lindh), so the count is asserted non-zero
/// there: a search that keeps every step fails.
#[test]
fn ratio_rule_never_keeps_an_uphill_step() {
    for tag in ["h2o", "h2o2", "ethane"] {
        for cs in [CoordSystem::Cartesian, CoordSystem::RedundantInternal] {
            for ih in [InitialHessian::Simple, InitialHessian::Lindh] {
                let r = run(&molecule(tag), &cfg(cs, ih, TrustUpdate::Ratio));
                assert!(r.converged, "{tag} {cs:?} {ih:?}");
                let mut kept = r.energy_trace[0];
                let mut uphill = 0;
                for &e in &r.energy_trace[1..] {
                    if e < kept + TRUST_ENERGY_NOISE {
                        kept = e;
                    } else {
                        uphill += 1;
                    }
                }
                assert_eq!(
                    uphill, r.rejected_steps,
                    "{tag} {cs:?} {ih:?}: {uphill} uphill evaluations, {} rejected",
                    r.rejected_steps
                );
                assert_eq!(
                    kept.to_bits(),
                    r.energy.to_bits(),
                    "{tag} {cs:?} {ih:?}: the returned energy is not the last kept one"
                );
                if tag == "ethane" && cs == CoordSystem::RedundantInternal {
                    assert!(uphill > 0, "{tag} {cs:?} {ih:?}: no uphill trial step");
                }
                eprintln!(
                    "[ratio] {tag:6} {cs:?} {ih:?}: steps {} rejected {} E {:.10}",
                    r.steps, r.rejected_steps, r.energy
                );
            }
        }
    }
}

/// Every option combination reaches the same minimum as a tight reference.
/// Upper bar: near the minimum the excess energy is about
/// ½ gᵀ H⁻¹ g ≤ ‖g‖² / (2 λ_min). The convergence test caps the RMS gradient
/// at 3e-4 Ha/Bohr, so ‖g‖² ≤ 3N (3e-4)² = 1.1e-6 for H2O2 (N = 4, the
/// largest soft case); with λ_min ≥ 0.01 Ha/Bohr² (the HOOH torsion) that is
/// 5.4e-5 Ha, and 1e-4 sits above it. The worst measured case is 1.3e-5
/// (H2O2, Cartesian, simple), and the bar is a hundred times below the 1e-2 Ha
/// between H2O2's cis and trans stationary points. Lower bar: the tight
/// reference (gradient 1e-6) is within ~1e-9 Ha of the minimum, so no run can
/// end more than SCF noise below it; -1e-8 allows for that.
#[test]
fn every_option_reaches_the_reference_minimum() {
    for tag in ["h2o", "h2o2", "ethane"] {
        let tight = OptimizeConfig {
            g_max_thresh: 1e-6,
            g_rms_thresh: 1e-6,
            e_conv: 1e-10,
            max_steps: 400,
            ..cfg(
                CoordSystem::RedundantInternal,
                InitialHessian::Lindh,
                TrustUpdate::Ratio,
            )
        };
        let reference = run(&molecule(tag), &tight);
        assert!(reference.converged, "{tag}: tight reference");
        for cs in [CoordSystem::Cartesian, CoordSystem::RedundantInternal] {
            for ih in [InitialHessian::Simple, InitialHessian::Lindh] {
                for tu in [TrustUpdate::Fixed, TrustUpdate::Ratio] {
                    let r = run(&molecule(tag), &cfg(cs, ih, tu));
                    let de = r.energy - reference.energy;
                    assert!(
                        r.converged && (-1e-8..1e-4).contains(&de),
                        "{tag} {cs:?} {ih:?} {tu:?}: E - E_ref = {de:e}, converged {}",
                        r.converged
                    );
                }
            }
        }
    }
}

/// `optimize_coordinates` has no atoms: an explicit Lindh request is refused,
/// never silently replaced by the identity.
#[test]
fn coordinate_only_optimizer_refuses_lindh() {
    let c = OptimizeConfig {
        initial_hessian: Some(InitialHessian::Lindh),
        ..Default::default()
    };
    let err = optimize_coordinates(&[0.1, 0.0, 0.0], &c, |x| {
        Ok((x[0] * x[0], vec![2.0 * x[0], 0.0, 0.0]))
    })
    .unwrap_err();
    assert!(err.to_string().contains("lindh"), "{err}");
}
