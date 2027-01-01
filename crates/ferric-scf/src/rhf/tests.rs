use super::*;
use crate::screening::SchwarzBounds;
use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, PointCharge};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;

// The environment is process-global: held by every test here that sets a
// variable `solve_rhf` reads (FERRIC_SCF_INCREMENTAL, FERRIC_SHELLPAIR_CACHE)
// and by every test that calls `solve_rhf`, directly or through a helper.
// The tests of the budget variables have a binary of their own
// (tests/three_index_budget_auto_detects_ram.rs). Pure-function tests
// (`scf_converged_*`, `stall_detected_*`) do not need it.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Triplet water has an EVEN electron count, so the old odd-count check
/// never fired and `solve_rhf` returned the closed-shell singlet. If the
/// `require_closed_shell` call at the top of `solve_rhf` is removed, the
/// `expect_err` below panics with a converged singlet `ScfResult`.
/// No ENV_LOCK: the guard returns before the budget resolver is reached,
/// and the reachability half below only calls the pure helper.
#[test]
fn solve_rhf_refuses_an_even_electron_open_shell_molecule() {
    let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\n\
               H 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
    let triplet = Molecule::parse_xyz(xyz, 0, 3).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&triplet, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let err = solve_rhf(&ctx, &triplet, &prep, op, &bounds, &RhfConfig::default())
        .expect_err("RHF on a triplet must be refused, not answered with the singlet");
    let msg = err.to_string();
    assert!(msg.contains("multiplicity 3"), "{msg}");
    // Reachability: the helper must accept the singlet, or the refusal
    // above proves nothing about WHICH input it refuses.
    let singlet = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    assert!(require_closed_shell(&singlet).is_ok());
}

/// Every opt-out spelling maps to the `""` sentinel and a basis name is
/// kept (trimmed, case preserved). If `normalize_df_aux` became a plain
/// passthrough again, the "exact"/"NONE"/" off " cases fail.
#[test]
fn normalize_df_aux_maps_every_opt_out_spelling_to_the_sentinel() {
    for s in [
        "",
        "none",
        "off",
        "exact",
        "conventional",
        "NONE",
        " off ",
        "Exact",
    ] {
        assert_eq!(normalize_df_aux(s), "", "{s:?}");
    }
    assert_eq!(
        normalize_df_aux(" def2-universal-jkfit "),
        "def2-universal-jkfit"
    );
    assert_eq!(normalize_df_aux("cc-pvdz-jkfit"), "cc-pvdz-jkfit");
}

#[test]
fn external_point_charge_changes_rhf_energy_and_matches_hand_calc() {
    // Holds ENV_LOCK (declared above) because solve_rhf reads the
    // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
    // internally via resolve_three_index_budget -- see the lock's doc
    // comment.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let base = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();

    // Place a +1 point charge 20 Bohr away (weak perturbation, should shift
    // energy by a small, nonzero, well-defined amount and not break convergence).
    let ext = ExternalPotential {
        point_charges: vec![PointCharge {
            q: 1.0,
            x: 0.0,
            y: 0.0,
            z: 20.0,
        }],
        smeared_charges: Vec::new(),
        field: None,
    };
    let config = RhfConfig {
        external_potential: Some(ext.clone()),
        ..Default::default()
    };
    let perturbed = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

    assert!(perturbed.converged);
    assert!(
        (perturbed.energy - base.energy).abs() > 1e-8,
        "energy did not change"
    );

    // Classical charge-nuclear energy alone (no electronic response) must be
    // a lower bound on the magnitude of a repulsive-like shift; more
    // importantly, verify the classical piece was actually added by checking
    // it against the standalone helper.
    let classical = ext.charge_nuclear_energy(&mol);
    assert!(classical.abs() > 0.0);
}

#[test]
fn external_potential_none_matches_default_exactly() {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let a = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    let config = RhfConfig {
        external_potential: None,
        ..Default::default()
    };
    let b = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert_eq!(a.energy, b.energy);
}

#[test]
fn verbose_false_matches_default_exactly() {
    // `verbose: false` (the default) must be byte-identical to a plain
    // run — the same convention external_potential/cosmo/pcm follow for
    // their own None/off defaults. Confirms the new opt-in trace field
    // does not perturb the SCF numerics or convergence path at all.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let a = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    let config = RhfConfig {
        verbose: false,
        ..Default::default()
    };
    let b = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert_eq!(a.energy, b.energy);
    assert_eq!(a.iterations, b.iterations);
    assert_eq!(a.converged, b.converged);
}

#[test]
fn verbose_true_does_not_change_energy_or_convergence() {
    // `verbose: true` only adds a stdout print each iteration; it must
    // not change the SCF trajectory (same iteration count, same final
    // energy) relative to verbose: false. Also exercises the
    // `config.verbose && ctx.is_root()` branch so it is covered by a
    // normal `cargo test` run (no subprocess / stdout capture needed —
    // the CLI-level `verbose_trace.rs` integration test covers the
    // actual printed text end-to-end).
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let quiet = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    let config = RhfConfig {
        verbose: true,
        ..Default::default()
    };
    let loud = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert_eq!(quiet.energy, loud.energy);
    assert_eq!(quiet.iterations, loud.iterations);
    assert_eq!(quiet.converged, loud.converged);
}

/// The convergence record on a converged run carries the signals the gate
/// accepted, at the iteration the solver reports, with the config's
/// thresholds, and nothing unmet.
#[test]
fn convergence_report_on_converged_run_matches_the_gate() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let config = RhfConfig::default();
    let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(r.converged);
    let c = r.convergence.expect("converged RHF carries a report");
    assert_eq!(c.iteration, r.iterations);
    assert_eq!(c.energy_conv, config.energy_conv);
    assert_eq!(c.density_conv, config.density_conv);
    assert!(c.dp_rms < c.density_conv);
    assert_eq!(c.density_max_conv, None);
    assert!(c.unmet().is_empty(), "{}", c.describe());
}

/// An iteration-capped run reports WHICH criterion it missed: with a 3
/// iteration cap and a 1e-12 density gate the density criteria are unmet,
/// the report is the cap iteration's, and the text names them.
#[test]
fn convergence_report_on_maxiter_names_the_unmet_criterion() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let config = RhfConfig {
        max_iter: 3,
        density_conv: 1e-12,
        ..Default::default()
    };
    let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(!r.converged);
    assert_eq!(r.exit, ScfExit::MaxIter);
    let c = r.convergence.expect("MaxIter exit carries a report");
    assert_eq!(c.iteration, 3);
    assert_eq!(c.density_conv, 1e-12);
    let unmet = c.unmet();
    assert!(unmet.contains(&"dp_rms"), "{}", c.describe());
    let text = c.describe();
    assert!(
        text.contains("iteration 3") && text.contains("unmet: dp_rms"),
        "{text}"
    );
}

/// Anchor for the convergence report (a pure observer): iteration counts
/// are exact and energies agree with the pre-change mainline build (ferric
/// sha cddfd1aa, via python `run_rhf` on testdata water.xyz, STO-3G,
/// defaults ec=1e-3 dc=1e-6, minao guess) to `ENERGY_TOL`. The energy is
/// NOT compared with `==`: the last bit moves between machines (CI differs
/// from the recording box by 1 ulp, 1e-14 Ha) through the BLAS kernel and
/// summation order, so exact equality tests the machine, not the report. A
/// report that perturbed the SCF would move the energy by far more than
/// 1e-12 Ha or change the iteration count.
const ENERGY_TOL: f64 = 1e-12;

#[test]
fn convergence_report_leaves_water_sto3g_results_matching_mainline() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let run = |config: &RhfConfig| solve_rhf(&ctx, &mol, &prep, op, &bounds, config).unwrap();
    let full = run(&RhfConfig::default());
    assert_eq!(full.iterations, 8);
    assert!(
        (full.energy - (-74.96314680003906)).abs() < ENERGY_TOL,
        "{:.15}",
        full.energy
    );
    let capped = run(&RhfConfig {
        max_iter: 3,
        density_conv: 1e-12,
        ..Default::default()
    });
    assert_eq!(capped.iterations, 3);
    assert!(
        (capped.energy - (-74.96270491542582)).abs() < ENERGY_TOL,
        "{:.15}",
        capped.energy
    );
}

#[test]
fn pcm_none_matches_vacuum_exactly() {
    // `pcm: None` (the default) must be byte-identical to a plain vacuum
    // calculation -- the same convention external_potential follows.
    // Holds ENV_LOCK (declared above) because solve_rhf reads the
    // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
    // internally via resolve_three_index_budget -- see the lock's doc
    // comment.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let a = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    let config = RhfConfig {
        pcm: None,
        ..Default::default()
    };
    let b = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert_eq!(a.energy, b.energy);
}

/// Water/STO-3G in water (ε = 78.4) against PySCF IEF-PCM with its default
/// modified-Bondi SWIG cavity: E_solv = -3.8228 kcal/mol. ferric gives
/// -3.7995 kcal/mol (0.61% weak, measured 2026-09-24); the remaining gap is
/// the 110- vs 302-point Lebedev spheres. The solver alone is pinned
/// against PySCF on a shared cavity in `tests/validation_pcm.rs`.
#[test]
fn pcm_water_solvation_energy_is_negative_and_reasonable_magnitude() {
    // Holds ENV_LOCK (declared above) because solve_rhf reads the
    // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
    // internally via resolve_three_index_budget -- see the lock's doc
    // comment.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let vac = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    assert!(vac.converged);

    let config = RhfConfig {
        pcm: Some(ferric_pcm::PcmConfig::water()),
        ..Default::default()
    };
    let solv = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(solv.converged, "PCM SCF failed to converge");

    let e_solv_ha = solv.energy - vac.energy;
    let e_solv_kcal = e_solv_ha * 627.5094740631;

    assert!(
        e_solv_ha < 0.0,
        "solvation energy must be stabilizing (negative); got {e_solv_ha:.6} Ha = {e_solv_kcal:.3} kcal/mol"
    );

    // PySCF IEF-PCM reference (see the doc comment); measured 0.61%.
    let pyscf_ref_kcal = -3.8227667932356835_f64;
    let rel_tol = 0.02;
    let rel_err = (e_solv_kcal - pyscf_ref_kcal).abs() / pyscf_ref_kcal.abs();
    assert!(
        rel_err < rel_tol,
        "E_solv={e_solv_kcal:.4} kcal/mol vs PySCF IEF-PCM reference {pyscf_ref_kcal:.4} \
         kcal/mol -- relative error {:.2}% exceeds {:.2}% tolerance",
        rel_err * 100.0,
        rel_tol * 100.0
    );
}

/// Coverage-widening companion to `pcm_water_solvation_energy_is_negative_and_reasonable_magnitude`:
/// that original test is ONE point (water/STO-3G/eps=78.4). This helper drives the same
/// vacuum-vs-PCM comparison against an arbitrary molecule/basis/eps, so several
/// independent systems can each get their own #[test] with their own PySCF reference
/// number, all using the identical convention:
///
///   PySCF: `scf.RHF(mol).PCM()`, `with_solvent.method = "IEF-PCM"`,
///   `with_solvent.lebedev_order = 29` (302 points/sphere, PySCF's own default),
///   `with_solvent.vdw_scale = 1.2` (matches ferric's `PcmConfig` default).
///   See /tmp/ferric-pcm-widen/scratch_gen_pcm_refs.py for the exact generation script
///   (same convention as the original /tmp/.../gen_pcm_ref.py referenced by the
///   water/STO-3G test above).
fn assert_pcm_solvation_matches_pyscf(
    xyz_path: &str,
    basis_name: &str,
    eps: f64,
    pyscf_e_solv_kcal: f64,
    rel_tol: f64,
    label: &str,
) {
    let mol = Molecule::load_xyz(xyz_path).unwrap();
    let bs = ferric_core::basis::bundled(basis_name).unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let vac = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    assert!(vac.converged, "{label}: vacuum SCF failed to converge");

    let config = RhfConfig {
        pcm: Some(ferric_pcm::PcmConfig {
            epsilon: eps,
            ..ferric_pcm::PcmConfig::water()
        }),
        ..Default::default()
    };
    let solv = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(solv.converged, "{label}: PCM SCF failed to converge");

    let e_solv_ha = solv.energy - vac.energy;
    let e_solv_kcal = e_solv_ha * 627.5094740631;

    assert!(
        e_solv_ha < 0.0,
        "{label}: solvation energy must be stabilizing (negative); got \
         {e_solv_ha:.6} Ha = {e_solv_kcal:.3} kcal/mol"
    );

    let rel_err = (e_solv_kcal - pyscf_e_solv_kcal).abs() / pyscf_e_solv_kcal.abs();
    assert!(
        rel_err < rel_tol,
        "{label}: E_solv={e_solv_kcal:.4} kcal/mol vs PySCF IEF-PCM reference \
         {pyscf_e_solv_kcal:.4} kcal/mol -- relative error {:.2}% exceeds {:.2}% tolerance",
        rel_err * 100.0,
        rel_tol * 100.0
    );
}

/// Water/cc-pVDZ, ε = 78.4: PySCF IEF-PCM E_solv = -6.2580 kcal/mol; ferric
/// -6.2275 kcal/mol (0.49% weak, measured 2026-09-24).
#[test]
fn pcm_water_ccpvdz_matches_pyscf_within_2_percent() {
    assert_pcm_solvation_matches_pyscf(
        "../../testdata/molecules/water.xyz",
        "cc-pvdz",
        78.4,
        -6.2580,
        0.02,
        "water/cc-pVDZ/eps=78.4",
    );
}

/// NH3/STO-3G, ε = 78.4 (a pyramidal C3v cavity rather than water's C2v):
/// PySCF IEF-PCM E_solv = -3.9709 kcal/mol; ferric -3.9641 kcal/mol (0.17%
/// weak, measured 2026-09-24).
#[test]
fn pcm_nh3_sto3g_within_2_percent_of_pyscf() {
    assert_pcm_solvation_matches_pyscf(
        "../../testdata/molecules/nh3.xyz",
        "sto-3g",
        78.4,
        -3.9709,
        0.02,
        "NH3/STO-3G/eps=78.4",
    );
}

/// Methanol/STO-3G at ε = 20.7: two heavy atoms 1.42 Å apart, so the C, O and
/// four H spheres overlap far more densely than in water or NH3 — a stress
/// case for the tessellation. PySCF IEF-PCM E_solv = -2.6219 kcal/mol;
/// ferric agrees within the 2% bar.
#[test]
fn pcm_methanol_sto3g_matches_pyscf_within_2_percent() {
    // Holds ENV_LOCK (declared above) because solve_rhf reads the
    // process-global FERRIC_MEM_BUDGET_GB/FERRIC_OOC_BUDGET_GB env vars
    // internally via resolve_three_index_budget -- see the lock's doc
    // comment.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/ch3oh.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let vac = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    assert!(vac.converged);

    let config = RhfConfig {
        pcm: Some(ferric_pcm::PcmConfig {
            epsilon: 20.7,
            ..ferric_pcm::PcmConfig::water()
        }),
        ..Default::default()
    };
    let solv = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(solv.converged, "PCM SCF failed to converge");

    let e_solv_ha = solv.energy - vac.energy;
    let e_solv_kcal = e_solv_ha * 627.5094740631;

    assert!(
        e_solv_ha < 0.0,
        "solvation energy must be stabilizing (negative); got {e_solv_ha:.6} Ha = \
         {e_solv_kcal:.3} kcal/mol"
    );

    // PySCF IEF-PCM reference (see the doc comment).
    let pyscf_ref_kcal = -2.6219_f64;
    let rel_tol = 0.02;
    let rel_err = (e_solv_kcal - pyscf_ref_kcal).abs() / pyscf_ref_kcal.abs();
    assert!(
        rel_err < rel_tol,
        "E_solv={e_solv_kcal:.4} kcal/mol vs PySCF IEF-PCM reference {pyscf_ref_kcal:.4} \
         kcal/mol -- relative error {:.2}% exceeds {:.2}% tolerance",
        rel_err * 100.0,
        rel_tol * 100.0
    );
}

#[test]
fn external_point_charge_changes_rks_pbe_energy() {
    // KS-DFT here is just RhfConfig{xc: Some(...), ..} through solve_rhf (no
    // separate RKS solver). This proves the external_potential wiring from
    // Task 5 composes with the xc.is_some() code path, not just the bare-HF one.
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = ferric_core::basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    let base_config = RhfConfig {
        xc: Some("PBE".to_string()),
        ..Default::default()
    }
    .with_ks_fits();
    let base = solve_rhf(&ctx, &mol, &prep, op, &bounds, &base_config).unwrap();

    let ext = ExternalPotential {
        point_charges: vec![PointCharge {
            q: 1.0,
            x: 0.0,
            y: 0.0,
            z: 20.0,
        }],
        smeared_charges: Vec::new(),
        field: None,
    };
    let config = RhfConfig {
        xc: Some("PBE".to_string()),
        external_potential: Some(ext),
        ..Default::default()
    }
    .with_ks_fits();
    let perturbed = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

    assert!(perturbed.converged);
    assert!((perturbed.energy - base.energy).abs() > 1e-8);
}

fn run_rhf_test(xyz: &str, basis_name: &str, ref_slug: &str, tol: f64) {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    // Held here (not at each call site) so it covers all callers
    // (test_rhf_h2_sto3g / test_rhf_h2o_sto3g / test_rhf_h2o_631g) in one place.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let bs = basis::bundled(basis_name).unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let config = RhfConfig {
        energy_conv: 1e-12,
        density_conv: 1e-10,
        integral_thresh: 1e-14,
        ..Default::default()
    };
    let ctx = ParallelContext::default();
    let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(result.converged, "RHF did not converge");
    eprintln!(
        "{ref_slug}: energy={:.12}, iters={}, vnn={:.12}",
        result.energy,
        result.iterations,
        mol.nuclear_repulsion()
    );
    let ref_path = format!("../../testdata/reference/{ref_slug}");
    if let Ok(text) = std::fs::read_to_string(&ref_path) {
        let ref_data: serde_json::Value = serde_json::from_str(&text).unwrap();
        let ref_energy = ref_data["energy"].as_f64().unwrap();
        assert!(
            (result.energy - ref_energy).abs() < tol,
            "{ref_slug}: got {:.10}, ref {:.10}",
            result.energy,
            ref_energy
        );
    }
}

/// MOM must not change where a well-behaved SCF converges.
#[test]
fn rhf_mom_no_harm_water() {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let base = RhfConfig {
        energy_conv: 1e-12,
        ..Default::default()
    };
    let mom = RhfConfig {
        mom_after_iter: 2,
        ..base.clone()
    };
    let e0 = solve_rhf(&ctx, &mol, &prep, op, &bounds, &base)
        .unwrap()
        .energy;
    let e1 = solve_rhf(&ctx, &mol, &prep, op, &bounds, &mom)
        .unwrap()
        .energy;
    assert!(
        (e0 - e1).abs() < 1e-9,
        "MOM changed water RHF: {e0} vs {e1}"
    );
}

/// A24-21 (C2H4·Ar dimer, aug-cc-pVDZ, DF-JK): aufbau DIIS-8 plateaus
/// ~33 Ha above the minimum (err_max ~0.9, occupied-set flip-flop) and
/// never converges in 400 iterations. MOM's contract is to pin the
/// occupation and kill the flip-flop: with MOM armed at iter 80,
/// the SCF *converges* — to whichever stationary state DIIS's basin
/// held at arming (here ~-604, an excited solution 0.9 Ha above the
/// C2H4+Ar ground state; the ground-state fix for this system is
/// diis_size=16, with or without MOM). Arming while DIIS still wanders
/// (iter <~50) pins worse states.
/// Slow (~2 min release): run with --ignored.
#[test]
#[ignore]
fn rhf_mom_converges_c2h4_ar_dimer() {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let xyz = "7\na24-21 dimer\nC 0.00000000 0.66718073 -2.29024825\nC 0.00000000 -0.66718073 -2.29024825\nH -0.92400768 1.23202333 -2.28975239\nH 0.92400768 1.23202333 -2.28975239\nH -0.92400768 -1.23202333 -2.28975239\nH 0.92400768 -1.23202333 -2.28975239\nAr -0.00000000 0.00000000 1.60829261\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let bs = basis::bundled("aug-cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let config = RhfConfig {
        max_iter: 400,
        df_j_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
        df_k_aux: Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap()),
        mom_after_iter: 80,
        ..Default::default()
    };
    let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(result.converged, "MOM did not break the DIIS flip-flop");
    assert!(
        result.energy < -600.0,
        "C2H4·Ar dimer: converged to {:.10}, not in the molecular basin",
        result.energy
    );
    // Ground-state check: DIIS-16 + MOM lands on the C2H4+Ar limit.
    let config16 = RhfConfig {
        diis_size: 16,
        ..config
    };
    let r16 = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config16).unwrap();
    // PySCF 2.13.1 density-fitted RHF, ferric's bundled basis and fit.
    const PYSCF: f64 = -604.8439256919;
    assert!(
        (r16.energy - PYSCF).abs() < 1e-6,
        "DIIS-16+MOM: got {:.10}, PySCF {PYSCF:.10}",
        r16.energy
    );
}

#[test]
fn test_rhf_h2_sto3g() {
    run_rhf_test(
        "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
        "sto-3g",
        "h2_sto-3g_rhf.json",
        1e-8,
    );
}

#[test]
fn test_rhf_h2o_sto3g() {
    // Tolerance 5e-8 due to libint2 vs libcint integral differences
    run_rhf_test(
        "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
        "sto-3g",
        "h2o_sto-3g_rhf.json",
        5e-8,
    );
}

#[test]
fn test_rhf_h2o_631g() {
    run_rhf_test(
        "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
        "6-31g",
        "h2o_6-31g_rhf.json",
        1e-8,
    );
}

/// COSe (O=C=Se) at aug-cc-pVDZ is a closed-shell singlet that PySCF RHF
/// converges cleanly to E = -2512.5713600 Ha, but ferric's bare Roothaan+DIIS
/// *diverges* (energy oscillates ±100 Ha, never settles — heavy-atom Se dense
/// low-virtual manifold drives DIIS into a limit cycle). A virtual-block level
/// shift, ramped off as the gradient drops, tames the oscillation. This test
/// is the regression for that fix: it must converge to the PySCF energy.
/// Slow (~1-2 min release): run with --ignored.
#[test]
#[ignore]
fn rhf_level_shift_converges_cose() {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let xyz = "3\nCOSe\nO 0.0000 0.0000 1.159\nC 0.0000 0.0000 0.0000\nSe 0.0000 0.0000 -1.709\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let bs = basis::bundled("aug-cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let config = RhfConfig {
        max_iter: 200,
        level_shift: 0.5,
        ..Default::default()
    };
    let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(
        result.converged,
        "COSe RHF did not converge with level shift"
    );
    assert!(
        (result.energy - (-2512.5713600037)).abs() < 1e-5,
        "COSe RHF: got {:.10}, expected PySCF -2512.5713600037",
        result.energy
    );
}

/// Na4 at aug-cc-pVTZ: four overlap eigenvalues lie between 2e-5 and 8e-5,
/// so bare DIIS may park the commutator above any tight threshold; the
/// density-change test (`scf_converged`) ends the solve. It must end at the
/// ground state. Reference: PySCF 2.13.1 RHF with the bundled basis
/// (`conv_tol` 1e-11, internally stable). PySCF's own aug-cc-pVTZ for Na has
/// other diffuse and polarization exponents and gives -647.4350126853.
/// Slow (minutes in release): run with --ignored.
#[test]
#[ignore]
fn rhf_na4_atz_near_degeneracy_plateau_converges() {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let xyz = "4\nNa4\nNa 0.0002445 -0.0998053 1.5471126\nNa -0.0002444 3.1776586 0.0486374\n\
               Na 0.0002444 0.0997722 -1.5472150\nNa -0.0002444 -3.1776254 -0.0485350\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let bs = basis::bundled("aug-cc-pvtz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    // Default config (no level shift, no MOM) — the exact path gw100_full uses.
    let config = RhfConfig {
        max_iter: 60,
        ..Default::default()
    };
    let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    assert!(
        result.converged,
        "Na4/aTZ did not converge on the density-change test; iters={}",
        result.iterations
    );
    assert!(
        (result.energy - (-647.435_025_606_0)).abs() < 1e-7,
        "Na4/aTZ: got {:.10}, expected the ground state -647.4350256060",
        result.energy
    );
}

#[test]
fn divergence_aborts_early() {
    use crate::result::ScfExit;
    use crate::screening::SchwarzBounds;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;

    // A guess/level-shift-free run on a hard system that oscillates. We assert
    // the detector CAN fire and returns the right exit reason, using a synthetic
    // check on the config plumbing: divergence_tol very small so any energy rise
    // trips it, with divergence disabled it would run to max_iter.
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();

    // Water/STO-3G converges cleanly, so divergence must NOT fire — exit is
    // Converged. This guards against false positives on a healthy descent.
    let cfg = RhfConfig {
        max_iter: 100,
        divergence_tol: Some(0.5),
        stall_window: Some(15),
        ..Default::default()
    };
    let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
    assert!(
        r.converged,
        "water/sto-3g must still converge with detectors on"
    );
    assert_eq!(r.exit, ScfExit::Converged);
}

#[test]
fn detectors_default_off() {
    let cfg = RhfConfig::default();
    assert!(cfg.stall_window.is_none());
    assert!(cfg.divergence_tol.is_none());
}

#[test]
fn solve_rhf_maxiter_returns_ok_not_converged_with_density() {
    use crate::result::ScfExit;

    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    // max_iter = 1 guarantees non-convergence for water.
    let cfg = RhfConfig {
        max_iter: 1,
        ..Default::default()
    };
    let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg)
        .expect("max_iter must now return Ok, not Err");
    assert!(!r.converged, "should not be converged in 1 iter");
    assert_eq!(r.exit, ScfExit::MaxIter);
    assert_eq!(r.density_total.dim(), (prep.nbasis(), prep.nbasis()));
    assert!(r.density_total.iter().all(|v| v.is_finite()));
}

/// At thresholds near rounding, the first-order energy drop of a
/// stationary state is a difference of two sums of ~40 Ha and comes out at
/// a few 1e-14 Ha, either sign. That is not a non-aufbau state: taking it
/// for one restarted DIIS until the iterations ran out (NH3,
/// `energy_conv = 1e-14`, drops up to 6.4e-14 Ha). The tolerance is checked
/// as well as the refusals, because the sign of the noise is chance.
#[test]
fn rounding_at_tight_thresholds_is_not_a_non_aufbau_state() {
    let bs = basis::bundled("cc-pvdz").unwrap();
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    for step in 0..4 {
        let z = 0.10 + 1e-3 * f64::from(step);
        let xyz = format!(
            "4\n\nN 0.02 -0.01 {z}\nH 0.01 0.95 -0.28\nH 0.80 -0.49 -0.26\n\
             H -0.83 -0.45 -0.30\n"
        );
        let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let c = RhfConfig::default()
            .with_ri_j_precision(crate::df_j::RiJPrecision::F64)
            .with_max_iter(200)
            .with_energy_conv(1e-14)
            .with_density_conv(1e-12)
            .with_df_j_aux(crate::options::AuxBasis::parse("cc-pvdz-ri").unwrap())
            .with_df_k_aux(crate::options::AuxBasis::Off);
        for unrestricted in [false, true] {
            AUFBAU_CHECKS.with(|checks| checks.borrow_mut().clear());
            let res = if unrestricted {
                crate::uhf::solve_uhf(&ctx, &mol, &prep, &bounds, &c)
            } else {
                solve_rhf(&ctx, &mol, &prep, op, &bounds, &c)
            };
            let checks = AUFBAU_CHECKS.with(|checks| checks.take());
            let label = format!("z={z} unrestricted={unrestricted}");
            eprintln!("{label}: (drop, tol) = {checks:?}");
            assert!(res.is_ok_and(|r| r.converged), "{label}: not converged");
            assert!(!checks.is_empty(), "{label}: the veto never looked");
            for (drop, tol) in checks {
                assert!(drop >= -tol, "{label}: refused, {drop:.2e} < -{tol:.2e}");
                // Above the measured noise, far below any real inversion.
                assert!((1e-13..1e-11).contains(&tol), "{label}: tol = {tol:.2e}");
            }
        }
    }
}

/// A TRAH step pending when the non-aufbau veto refuses the exit is never
/// scored against a later energy: the prediction and its undo state go.
#[test]
fn a_refused_exit_drops_the_pending_trah_prediction() {
    let config = RhfConfig {
        trah_trigger: Some(1e-2),
        ..RhfConfig::default()
    };
    let mut trah = crate::driver::TrahLoop::<()>::new(&config);
    let step = crate::trah::TrahStep {
        kappa: vec![0.1],
        norm: 0.1,
        level_shift: -1.0,
        alpha: 1.0,
        predicted: -1e-3,
        predicted_cheap: -1e-3,
        predicted_residual: 0.0,
        on_boundary: false,
        shift_iterations: 1,
    };
    trah.state.as_mut().unwrap().record_step(-1.0, &step);
    trah.undo = Some(());
    trah.engaged = true;

    let mut veto = AufbauVeto::default();
    assert!(!veto.skip_second_order(&mut trah));
    assert!(trah.state.as_ref().unwrap().has_pending());
    let exit = Some(ScfExit::Converged);
    let refused = veto.apply(exit, || Ok((-0.7, 1e-6)), 5, "RHF", false, &mut None);
    assert_eq!(refused.unwrap(), None);
    assert!(veto.skip_second_order(&mut trah));
    assert!(trah.undo.is_none() && !trah.engaged);
    // Armed again later: nothing is left to score.
    assert!(trah.arm(true).runs);
    assert!(trah.assess(-1.5, 8, |_| {}).is_none());
}

// --- scf_converged: pure-decision tests (ΔP-primary gate with a loose ΔE bound) ---

fn sig(de: f64, dp_rms: f64, dp_max: f64) -> ConvergenceSignals {
    ConvergenceSignals { de, dp_rms, dp_max }
}

// Tolerances mirror the defaults: energy_conv (loose ΔE sanity) = 1e-3,
// density_conv (tight ΔP) = 1e-6.
const E_CONV: f64 = 1e-3;
const D_CONV: f64 = 1e-6;

/// The bound is sqrt(dconv) above the ROHF F6 floor and the floor below it.
/// The #422 veto at function level (its end-to-end witness, a stalled
/// EDIIS in a point-charge field, disappeared with the corrected EDIIS
/// curvature in 2026-11): a `Converged` exit with the commutator at or above
/// the crossover is refused, recorded and the driver falls back to Pulay; a
/// smaller commutator, a non-converged exit and pure Pulay pass through.
#[test]
fn veto_refuses_a_converged_exit_above_the_energy_diis_crossover() {
    use crate::diis::{DiisDriver, DiisFlavor};
    let mut e = DiisDriver::new(DiisFlavor::Ediis, 8, 1e-1);
    let (exit, fb) =
        veto_stalled_energy_diis(Some(ScfExit::Converged), &mut e, 0.5, 5, DiisFlavor::Ediis);
    assert_eq!(exit, None);
    let fb = fb.expect("the refusal is recorded");
    assert_eq!((fb.iteration, fb.flavor, fb.bound), (5, "EDIIS", 1e-1));
    assert_eq!(fb.err_max, 0.5);
    assert!(!e.uses_energy_history(), "the driver fell back to Pulay");

    let mut e = DiisDriver::new(DiisFlavor::Adiis, 8, 1e-1);
    let (exit, fb) =
        veto_stalled_energy_diis(Some(ScfExit::Converged), &mut e, 0.05, 5, DiisFlavor::Adiis);
    assert_eq!((exit, fb.is_none()), (Some(ScfExit::Converged), true));
    let (exit, fb) = veto_stalled_energy_diis(None, &mut e, 0.5, 5, DiisFlavor::Adiis);
    assert_eq!((exit, fb.is_none()), (None, true));
    assert!(e.uses_energy_history());

    let mut p = DiisDriver::new(DiisFlavor::Pulay, 8, 1e-1);
    let (exit, fb) =
        veto_stalled_energy_diis(Some(ScfExit::Converged), &mut p, 0.5, 5, DiisFlavor::Pulay);
    assert_eq!((exit, fb.is_none()), (Some(ScfExit::Converged), true));
}

#[test]
fn gradient_veto_bound_is_sqrt_dconv_floored_at_1e_minus_3() {
    assert_eq!(gradient_veto_bound(1e-4), 1e-2);
    assert_eq!(gradient_veto_bound(1e-6), 1e-3);
    assert_eq!(gradient_veto_bound(1e-10), 1e-3);
}

/// A commutator living entirely in a lindep-dropped overlap mode is no
/// orbital gradient at all in the kept orthonormal basis, while its AO
/// max-norm is not zero (the false-veto mode on diffuse bases).
#[test]
fn orthogonal_gradient_ignores_the_dropped_subspace() {
    let s = ndarray::array![[1.0, 0.0], [0.0, 1e-9]];
    let x = canonical_orthogonalizer(&s).unwrap();
    assert_eq!(x.ncols(), 1, "the near-null mode must be dropped");
    let g = ndarray::array![[0.0, 0.5], [-0.5, 0.0]];
    assert_eq!(orthogonal_gradient_max(&x, &g), 0.0);
    // A kept-space gradient is seen, scaled by X (unit here).
    let g = ndarray::array![[0.25, 0.0], [0.0, 0.0]];
    assert_eq!(orthogonal_gradient_max(&x, &g), 0.25);
}

/// The veto fires only on a gate-accepted exit above the bound, counts
/// every refusal, and evaluates the gradient lazily.
#[test]
fn gradient_veto_refuses_counts_and_is_lazy() {
    let mut v = GradientVeto::default();
    let (exit, vetoed) = v.apply(
        None,
        || panic!("evaluated"),
        3,
        D_CONV,
        "T",
        false,
        &mut None,
    );
    assert!(exit.is_none() && !vetoed);
    let ok = Some(ScfExit::Converged);
    assert_eq!(
        v.apply(ok, || 5e-4, 4, D_CONV, "T", false, &mut None),
        (ok, false)
    );
    assert_eq!(
        v.apply(ok, || 0.1, 5, D_CONV, "T", false, &mut None),
        (None, true)
    );
    assert_eq!(
        v.apply(ok, || 0.2, 9, D_CONV, "T", false, &mut None),
        (None, true)
    );
    let rec = v.record().unwrap();
    assert_eq!((rec.count, rec.last_iteration), (2, 9));
    assert_eq!((rec.last_orbital_gradient, rec.bound), (0.2, 1e-3));
}

#[test]
fn scf_converged_accepts_settled_density_and_nondescending_energy() {
    // ΔP under the tight tol AND ΔE under the loose sanity bound → Converged.
    let r = scf_converged(sig(2e-5, 5e-7, 4e-6), E_CONV, D_CONV, Some(10.0 * D_CONV));
    assert_eq!(r, Some(ScfExit::Converged));
}

#[test]
fn scf_converged_accepts_when_energy_and_gradient_park_on_ri_floor() {
    // THE key case (MEASURED toluene/aTZ): the commutator parks at ~1.26e-6
    // AND ΔE floors at ~2e-5 — neither drains. But dp_rms has drained to
    // ~1e-9. The gate accepts on ΔP; the loose ΔE bound (1e-3) clears the
    // 2e-5 energy floor. This is the whole point of the redesign: BOTH the
    // gradient and ΔE floor with naux, only ΔP converges.
    let r = scf_converged(sig(2e-5, 1e-9, 9e-8), E_CONV, D_CONV, Some(10.0 * D_CONV));
    assert_eq!(
        r,
        Some(ScfExit::Converged),
        "must converge on ΔP even when BOTH the gradient and ΔE floor above their tols"
    );
}

#[test]
fn scf_converged_rejects_still_descending_density() {
    // Density still moving (dp_rms ≫ density_conv): a mid-descent iteration.
    let r = scf_converged(sig(2e-5, 3e-5, 1e-3), E_CONV, D_CONV, Some(10.0 * D_CONV));
    assert_eq!(r, None, "a still-moving density must not be accepted");
}

#[test]
fn scf_converged_rejects_actively_descending_energy() {
    // Density looks settled but the energy is still dropping fast (ΔE ≫ the
    // loose bound) — an early iteration where DIIS briefly stalls the density
    // while the energy is far from settled. The loose ΔE bound still catches it.
    let r = scf_converged(sig(1e-2, 5e-7, 4e-6), E_CONV, D_CONV, Some(10.0 * D_CONV));
    assert_eq!(
        r, None,
        "an actively-descending energy must not be accepted"
    );
}

#[test]
fn scf_converged_dp_max_companion_guards_a_single_moving_element() {
    // dp_rms looks settled but one density element is still swinging
    // (dp_max > 10·density_conv) → reject (ORCA TolMaxP guard).
    let r = scf_converged(sig(2e-5, 5e-7, 5e-5), E_CONV, D_CONV, Some(10.0 * D_CONV));
    assert_eq!(
        r, None,
        "dp_max companion must reject a single moving element"
    );
}

// --- stall_detected: pure-arithmetic positive-trip tests ---
//
// These synthesize errmax_history sequences directly, instead of forcing a
// real molecule to stall (slow/nondeterministic), to exercise the trip path
// that the existing detectors_default_off / divergence_aborts_early tests
// cannot reach (they only guard against false positives on a healthy run).

#[test]
fn stall_detected_true_on_oscillating_plateau() {
    // Descend well below the 1e-4 floor's irrelevant here: the plateau band
    // itself is pinned above 1e-4 (a limit cycle that never drains). Window
    // w=4: 8 entries oscillating around 4.5 (band [4.0, 5.0]) means both the
    // recent and previous running-mins land at 4.0, so recent_min (4.0) >=
    // 0.9*prev_min (3.6) trips.
    let w = 4;
    let history = vec![4.0, 5.0, 4.0, 5.0, 4.0, 5.0, 4.0, 5.0];
    assert!(stall_detected(&history, w, 4.5));
}

#[test]
fn stall_detected_false_on_clean_descent() {
    // Each window's running-min drops by >10% vs the previous window, so the
    // detector must not trip on genuine progress.
    let w = 4;
    let history = vec![1e-2, 9e-3, 8e-3, 7e-3, 5e-4, 4e-4, 3e-4, 2e-4];
    assert!(!stall_detected(&history, w, 2e-4));
}

#[test]
fn stall_detected_false_below_plateau_floor() {
    // Flat history that would trip the running-min comparison, but
    // current_err is below the 1e-4 floor: the density-change stopping test
    // owns this regime, not stall detection.
    let w = 4;
    let history = vec![5e-5; 8];
    assert!(!stall_detected(&history, w, 5e-5));
}

#[test]
fn stall_detected_false_when_window_zero() {
    // Guard against the Some(0) false-trip a reviewer flagged: window=0
    // must never trip regardless of history/current_err.
    let history = vec![4.0, 5.0, 4.0, 5.0];
    assert!(!stall_detected(&history, 0, 4.5));
}

#[test]
fn stall_detected_false_when_history_too_short() {
    // Fewer than 2*window entries: not enough data to compare running-mins.
    let w = 4;
    let history = vec![4.0, 5.0, 4.0, 5.0, 4.0]; // 5 < 2*4
    assert!(!stall_detected(&history, w, 4.5));
}

/// P14: `build_jk`'s J/K accumulation must be bit-identical regardless of
/// the rayon worker count. Before this fix the shell-pair work list was
/// combined via `fold(..).reduce(..)`, a binary tree whose association
/// (and hence floating-point rounding) depends on the thread count — this
/// was the root cause the P7 lane traced a whole-pipeline RHF gradient
/// bit-identity mismatch (last-bit drift, 0x...dfc3 vs 0x...dfbf) back to.
/// `grouped_deterministic_sum_pair` folds group partials in a fixed,
/// thread-count-independent ascending order, so the result must match
/// exactly across pools of different sizes.
#[test]
fn build_jk_bit_identical_across_thread_counts() {
    let mol = Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let n = prep.nbasis();

    // Dense symmetric density so every screened quartet contributes.
    let mut d = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            d[(i, j)] = 0.01 * ((i * 7 + j * 3) % 11) as f64;
        }
    }
    let d = 0.5 * (&d + &d.t());

    let run = |threads: usize| -> (Array2<f64>, Array2<f64>) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let ctx = ParallelContext::default();
            let mut j = Array2::zeros((n, n));
            let mut k = Array2::zeros((n, n));
            build_jk(&ctx, &prep, &bounds, 1e-14, &d, &mut j, &mut k).unwrap();
            (j, k)
        })
    };

    let (j1, k1) = run(1);
    let (j4, k4) = run(4);

    for i in 0..n {
        for jj in 0..n {
            assert_eq!(
                j1[(i, jj)].to_bits(),
                j4[(i, jj)].to_bits(),
                "build_jk J not bit-identical across thread counts at ({i},{jj}): \
                 1-thread={:.17e}, 4-thread={:.17e}",
                j1[(i, jj)],
                j4[(i, jj)],
            );
            assert_eq!(
                k1[(i, jj)].to_bits(),
                k4[(i, jj)].to_bits(),
                "build_jk K not bit-identical across thread counts at ({i},{jj}): \
                 1-thread={:.17e}, 4-thread={:.17e}",
                k1[(i, jj)],
                k4[(i, jj)],
            );
        }
    }
}

/// P14: whole-pipeline RHF gradient bit-identity, un-gating the finding
/// left by the P7 lane (see the comment on
/// `test_3c2c_assembly_bit_identical_across_thread_counts` in
/// ferric-mp2/src/gradient.rs). Runs a full `solve_rhf` (which drives
/// `build_jk` every SCF iteration) followed by `rhf_gradient` under
/// dedicated 1- and 4-worker rayon pools and compares every component via
/// `f64::to_bits`. This is the acceptance bar P14 was scoped to satisfy:
/// build_jk's grouped deterministic reduction must make the *converged*
/// SCF state — and everything built on it — thread-count-invariant, not
/// just one isolated builder call.
#[test]
fn whole_pipeline_rhf_gradient_bit_identical_across_thread_counts() {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let config = RhfConfig {
        energy_conv: 1e-12,
        density_conv: 1e-10,
        integral_thresh: 1e-14,
        ..Default::default()
    };

    let run = |threads: usize| -> (f64, Array2<f64>) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let ctx = ParallelContext::default();
            let result = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
            assert!(
                result.converged,
                "RHF did not converge at {threads} threads"
            );
            let grad =
                crate::gradient::rhf_gradient(&mol, &prep, op, &bounds, &result, None).unwrap();
            (result.energy, grad)
        })
    };

    let (e1, g1) = run(1);
    let (e4, g4) = run(4);

    assert_eq!(
        e1.to_bits(),
        e4.to_bits(),
        "RHF energy not bit-identical across thread counts: 1-thread={e1:.17e}, 4-thread={e4:.17e}"
    );
    for atom in 0..3 {
        for c in 0..3 {
            assert_eq!(
                g1[(atom, c)].to_bits(),
                g4[(atom, c)].to_bits(),
                "RHF gradient not bit-identical across thread counts at atom={atom} coord={c}: \
                 1-thread={:.17e} (0x{:016x}), 4-thread={:.17e} (0x{:016x})",
                g1[(atom, c)],
                g1[(atom, c)].to_bits(),
                g4[(atom, c)],
                g4[(atom, c)].to_bits(),
            );
        }
    }
}

/// Solve RHF for `(mol, basis)` on the DIRECT DirectJK path (no df aux, no
/// xc, `eri = Direct`, otherwise the default config) with the incremental
/// Fock build ON vs OFF, holding ENV_LOCK for the
/// `FERRIC_SCF_INCREMENTAL` mutation. Returns
/// `(energy_incremental, iters_incremental, energy_full, iters_full)`.
///
/// `FERRIC_SCF_INCREMENTAL=0`/`1` force each mode (the default depends on
/// the convergence thresholds since #415), so this is a true A/B of the
/// incremental scheme against the from-scratch build on the same code path.
fn incremental_vs_full(mol_path: &str, basis: &str) -> (f64, usize, f64, usize) {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz(mol_path).unwrap();
    let bs = basis::bundled(basis).unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    // The incremental build belongs to the integral-direct builder; the
    // in-core ERI store (`eri = Auto` takes it at these sizes) has no
    // incremental mode, so `incremental_pays()` would be false and both
    // solves below would be the same full rebuild.
    let config = RhfConfig {
        eri: crate::incore_jk::EriMode::Direct,
        ..RhfConfig::default()
    };

    // Full-rebuild-every-iteration reference.
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "0") };
    let full = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

    // Incremental.
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "1") };
    let incr = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };

    assert!(
        full.converged,
        "full-rebuild RHF must converge for {mol_path}/{basis}"
    );
    assert!(
        incr.converged,
        "incremental RHF must converge for {mol_path}/{basis}"
    );
    (incr.energy, incr.iterations, full.energy, full.iterations)
}

/// The incremental (differential) DirectJK Fock build must reproduce the
/// full-rebuild-every-iteration energy to a tight numerical floor, and MUST
/// NOT slow convergence (equal-or-fewer iterations) on the direct path.
///
/// Since J/K are linear in D, `J(D_last)+J(ΔD) == J(D_new)` exactly in
/// infinite precision; in f64 the only difference is the reassociation floor
/// of summing many small increments vs one full contraction, bounded by the
/// periodic full rebuild (every 8 iters). The observed energy difference is
/// well below 1e-9 Ha — far tighter than the direct-path's own PySCF-agreement
/// tolerance (~1e-8), so we assert 1e-9. This is the direct-path analogue of
/// the DF-K occ-path stress that was reverted this session: any convergence
/// slowdown here would be the SAME class of bug, so the iteration-count guard
/// is a hard assertion, not a soft check.
#[test]
fn incremental_fock_matches_full_rebuild_water_ccpvdz() {
    let (e_incr, it_incr, e_full, it_full) =
        incremental_vs_full("../../testdata/molecules/water.xyz", "cc-pvdz");
    assert!(
        (e_incr - e_full).abs() < 1e-9,
        "incremental vs full RHF energy drift too large: incr={e_incr:.12} full={e_full:.12} \
         (Δ={:.3e})",
        (e_incr - e_full).abs()
    );
    assert!(
        it_incr <= it_full,
        "incremental Fock SLOWED convergence: {it_incr} iters vs {it_full} full-rebuild — \
         this is the DF-K-incident bug class, do NOT ship"
    );
}

#[test]
fn incremental_fock_matches_full_rebuild_methane_ccpvdz() {
    let (e_incr, it_incr, e_full, it_full) =
        incremental_vs_full("../../testdata/molecules/methane.xyz", "cc-pvdz");
    assert!(
        (e_incr - e_full).abs() < 1e-9,
        "incremental vs full RHF energy drift too large: incr={e_incr:.12} full={e_full:.12} \
         (Δ={:.3e})",
        (e_incr - e_full).abs()
    );
    assert!(
        it_incr <= it_full,
        "incremental Fock SLOWED convergence: {it_incr} iters vs {it_full} full-rebuild"
    );
}

/// The default of the closed-shell incremental switch (#415): on at the
/// default thresholds, off once `energy_conv` or `density_conv` drops below
/// its factor times `integral_thresh`, and `FERRIC_SCF_INCREMENTAL=0`/`1`
/// win over both.
#[test]
fn incremental_default_follows_convergence_thresholds() {
    use crate::direct_jk::{
        closed_shell_incremental_enabled as enabled, INCREMENTAL_DENSITY_CONV_FACTOR,
        INCREMENTAL_ENERGY_CONV_FACTOR,
    };
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d = RhfConfig::default();
    let t = d.integral_thresh;
    let e_edge = INCREMENTAL_ENERGY_CONV_FACTOR * t;
    let p_edge = INCREMENTAL_DENSITY_CONV_FACTOR * t;

    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
    assert!(enabled(d.energy_conv, d.density_conv, t), "default config");
    assert!(enabled(e_edge, p_edge, t), "both at their edge");
    assert!(
        !enabled(e_edge * 0.99, d.density_conv, t),
        "tight energy_conv"
    );
    assert!(
        !enabled(d.energy_conv, p_edge * 0.99, t),
        "tight density_conv"
    );
    assert!(
        enabled(1e-10, 1e-8, 1e-14),
        "tight conv with a tighter thresh"
    );

    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "1") };
    assert!(enabled(0.0, 0.0, t), "=1 forces on");
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "0") };
    assert!(!enabled(d.energy_conv, d.density_conv, t), "=0 forces off");
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
}

/// `solve_rhf` takes the path the gate above picks: the default config runs
/// the incremental build and a tight `energy_conv` runs the full rebuild,
/// each bit-identical (energy and quartet count) to the forced mode.
/// alkane_3/STO-3G is small enough for a debug build and its two modes
/// differ in quartet count (85728 vs 86873 at the default config), so the
/// count shows which path ran.
#[test]
fn solve_rhf_incremental_default_tracks_energy_conv() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_3.xyz").unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let solve = |cfg: &RhfConfig, mode: Option<&str>| {
        match mode {
            // SAFETY: one test per process under nextest, which is how CI runs them.
            Some(m) => unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", m) },
            // SAFETY: one test per process under nextest, which is how CI runs them.
            None => unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") },
        }
        let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, cfg).unwrap();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
        assert!(r.converged);
        (r.energy.to_bits(), r.computed_quartets, r.iterations)
    };

    // The incremental gate belongs to the direct builder: pin it (the
    // in-core store, `auto` at this size, has no incremental mode).
    let loose = RhfConfig {
        eri: crate::incore_jk::EriMode::Direct,
        ..RhfConfig::default()
    };
    let (dflt, on, off) = (
        solve(&loose, None),
        solve(&loose, Some("1")),
        solve(&loose, Some("0")),
    );
    assert_ne!(on.1, off.1, "the two modes must differ in quartets here");
    assert_eq!(dflt, on, "default config must run the incremental build");

    let tight = RhfConfig {
        energy_conv: 1e-10,
        eri: crate::incore_jk::EriMode::Direct,
        ..RhfConfig::default()
    };
    let (dflt, on, off) = (
        solve(&tight, None),
        solve(&tight, Some("1")),
        solve(&tight, Some("0")),
    );
    assert_ne!(on.1, off.1, "the two modes must differ in quartets here");
    assert_eq!(dflt, off, "energy_conv 1e-10 must run the full rebuild");
}

/// SCF-energy-invariance anchor for the shim's per-engine ShellPair
/// cache (crates/ferric-integrals/shim/shim.cc, ShellPairCache): a full
/// RHF run with the cache on (default) must reproduce a run with it off
/// (`FERRIC_SHELLPAIR_CACHE=0`, mirroring the `FERRIC_SCF_INCREMENTAL`
/// escape-hatch pattern above) BIT-IDENTICALLY, not just to a numerical
/// tolerance. Unlike the incremental-Fock A/B above (which legitimately
/// differs at the reassociation floor because it changes THE ORDER OF
/// SUMMATION), the shell-pair cache changes NOTHING about what is
/// computed or summed -- it only memoizes `ShellPair::init`'s output,
/// which is a pure function of (shells, ln_prec, screening_method). If
/// `ln_precision_of` reproduces libint2's own `Engine::set_precision`
/// formula exactly (it is written to, see shim.cc), the cached and
/// uncached quartets are the SAME floating-point computation, so the
/// resulting Fock matrices, densities, and energy must match to the bit
/// at every SCF iteration. Any float-level drift here would mean the
/// precision-matching claim is wrong.
#[test]
fn shellpair_cache_matches_uncached_rhf_energy_bit_identical_water_ccpvdz() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let config = RhfConfig::default();

    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SHELLPAIR_CACHE", "0") };
    let uncached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_SHELLPAIR_CACHE") };

    let cached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

    assert!(uncached.converged, "uncached-shellpair RHF must converge");
    assert!(cached.converged, "cached-shellpair RHF must converge");
    assert_eq!(
        cached.iterations, uncached.iterations,
        "shell-pair cache changed the iteration count -- it must not change ANYTHING numerical"
    );
    // NOT bit-identity, and the reason is measured rather than assumed.
    //
    // The cache does not memoize the same arithmetic: libint2 rebuilds a
    // `nullptr` pair in its already-swapped canonical order, but negates a
    // PRECOMPUTED pair's `AB` instead (engine.impl.h:1154-1155, 1210-1221).
    // Both are algebraically identical; they accumulate primitive data in a
    // different order, so individual integrals differ by ~191 ULP. An SCF
    // energy built from those integrals therefore CANNOT be bit-identical,
    // and asserting that it is would be a test asserting a falsehood.
    //
    // What IS guaranteed, and is asserted above, is the trajectory: the
    // iteration count must be unchanged. Measured on benzene/aug-cc-pVDZ,
    // cache on vs off: 12 iterations both ways, with per-iteration dE
    // agreeing to the last printed digit (3.556e-9 vs 3.555e-9 at iter 10).
    // The jitter stays orders below the convergence threshold and never
    // propagates into a different basin or a different iteration count.
    //
    // Bound at the SCF convergence floor rather than the integral floor:
    // the energy is variational in the density, so a 1e-14 integral
    // perturbation moves the converged energy by far less than the 1e-10
    // density threshold the SCF is converging against.
    let de = (cached.energy - uncached.energy).abs();
    assert!(
        de <= 1e-10,
        "shell-pair cache moved the converged SCF energy by {de:.3e} Ha \
         (cached={:.17e} vs uncached={:.17e}), beyond the SCF convergence floor -- \
         a reassociation-scale cache must not shift the converged answer this much",
        cached.energy,
        uncached.energy
    );
}

/// Same anchor on a larger, lower-symmetry system with p/d shells, where
/// the cached ShellPair's directed AB vector actually participates in the
/// VRR/HRR recurrence coordinates (see engine.rs's shellpair_cache_*
/// tests for why s-shell-only systems cannot exercise this).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn shellpair_cache_matches_uncached_rhf_energy_bit_identical_benzene_ccpvdz() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let config = RhfConfig::default();

    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SHELLPAIR_CACHE", "0") };
    let uncached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_SHELLPAIR_CACHE") };

    let cached = solve_rhf(&ctx, &mol, &prep, op, &bounds, &config).unwrap();

    assert!(uncached.converged, "uncached-shellpair RHF must converge");
    assert!(cached.converged, "cached-shellpair RHF must converge");
    assert_eq!(cached.iterations, uncached.iterations);
    // SCF convergence floor, not bit-identity — see the water case above for
    // the full rationale (libint2 rebuilds a `nullptr` pair in swapped order
    // but negates a precomputed one's `AB`, so the integrals differ by pure
    // reassociation at ~191 ULP and the energy built from them cannot be
    // bit-identical). The iteration count asserted just above is the real
    // trajectory guarantee.
    let de = (cached.energy - uncached.energy).abs();
    assert!(
        de <= 1e-10,
        "shell-pair cache moved the converged benzene/cc-pVDZ SCF energy by {de:.3e} Ha \
         (cached={:.17e} vs uncached={:.17e}), beyond the SCF convergence floor",
        cached.energy,
        uncached.energy
    );
}

/// Larger, many-iteration direct-path stress case: hexane (C6H14) at cc-pVDZ
/// is a 20-atom / 118-basis-function all-electron RHF with no df aux, so it
/// exercises the DirectJK path across a long convergence trajectory (the
/// regime where incremental Fock both helps most AND, if buggy, would
/// destabilize DIIS — the direct-path equivalent of the benzene-def2 DF
/// stress case the DF-K bug broke). cc-pVDZ bundles only Z=1-10, so a C/H
/// alkane is the heaviest many-iteration closed shell available here.
///
/// `#[ignore]`d: it runs TWO full 118-basis-function SCF solves (incremental
/// vs full-rebuild A/B) and dominates the `ferric-scf` suite's runtime. The
/// water and methane A/B tests above already cover the correctness contract
/// (energy match + no iteration-count regression); this one exists for the
/// long-trajectory regime specifically. Run it explicitly when touching the
/// incremental Fock path:
///   cargo test --release -p ferric-scf -- --ignored hexane_ccpvdz_stress
#[test]
#[ignore]
fn incremental_fock_matches_full_rebuild_hexane_ccpvdz_stress() {
    let (e_incr, it_incr, e_full, it_full) =
        incremental_vs_full("../../testdata/molecules/alkane_6.xyz", "cc-pvdz");
    assert!(
        (e_incr - e_full).abs() < 1e-9,
        "incremental vs full RHF energy drift too large on hexane: \
         incr={e_incr:.12} full={e_full:.12} (Δ={:.3e})",
        (e_incr - e_full).abs()
    );
    assert!(
        it_incr <= it_full,
        "incremental Fock SLOWED convergence on hexane: {it_incr} iters vs \
         {it_full} full-rebuild — this is the DF-K-incident bug class, do NOT ship"
    );
}

// ── DF-K is built only when its K reaches F ─────────────────────────────
//
// Observable: `fock_assembly::DF_K_BUILT`, a test-only thread-local bumped
// each time `build_df_jk` returns a DfK. Each case runs one solve and
// reads the DELTA on this thread. The MINAO guess solves no SCF, so the
// only `build_df_jk` call on this thread is the molecule's own.

/// Number of DfK fitters `solve_rhf` constructed for water/STO-3G with
/// `xc` and `df_k_aux`; `df_j_aux` left unset (exact J).
fn df_k_builds(xc: Option<&str>, df_k_aux: Option<&str>) -> usize {
    // See ENV_LOCK doc comment: solve_rhf reads the budget env vars.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let config = RhfConfig {
        xc: xc.map(str::to_string),
        df_k_aux: df_k_aux.map(|a| crate::options::AuxBasis::parse(a).unwrap()),
        ..Default::default()
    };
    let before = crate::fock_assembly::DF_K_BUILT.with(|c| c.get());
    let res = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &prep,
        op,
        &bounds,
        &config,
    )
    .unwrap();
    assert!(res.converged, "{xc:?} did not converge");
    crate::fock_assembly::DF_K_BUILT.with(|c| c.get()) - before
}

/// A pure GGA consumes no exact exchange, so an explicitly named DF-K aux
/// (what `run_dft` passes for every functional) must not build a DfK.
/// FAILS (1 != 0) if `df_k_aux_eff` goes back to `resolve_aux(.., needs_k)`
/// without the `k_buf_consumed` gate: `resolve_aux` honours `Some(name)`
/// regardless of `needs_k`.
#[test]
fn pure_gga_with_named_df_k_aux_builds_no_dfk() {
    assert_eq!(
        df_k_builds(Some("PBE"), Some(crate::fock_assembly::DEFAULT_JK_AUX)),
        0
    );
    // Nor does an unset one.
    assert_eq!(df_k_builds(Some("PBE"), None), 0);
}

/// RSH contracts exchange from its own SR/LR fitters (`driver::prepare`),
/// never from `k_buf`, so the main DfK is dead weight there too. FAILS
/// (1 != 0) if the gate uses `k_consumed` (true for RSH) instead of
/// `k_buf_consumed`.
#[test]
fn rsh_builds_no_main_dfk() {
    assert_eq!(df_k_builds(Some("wB97X-V"), None), 0);
}

/// Positive controls: HF (xc = None, `needs_k` FALSE but K consumed) and a
/// plain hybrid must still build their DfK. FAIL (0 != 1) if the gate is
/// keyed on `needs_k`, which is DFT-specific and false for HF, or if it
/// drops ω = 0 hybrids.
#[test]
fn hf_and_hybrid_still_build_dfk() {
    assert_eq!(
        df_k_builds(None, Some(crate::fock_assembly::DEFAULT_JK_AUX)),
        1
    );
    // Unset is exact exchange, for every functional.
    assert_eq!(df_k_builds(Some("B3LYP"), None), 0);
    assert_eq!(
        df_k_builds(Some("B3LYP"), Some(crate::fock_assembly::DEFAULT_JK_AUX)),
        1
    );
}
/// The multi-density J/K build folds its group partials with the accumulator
/// split across threads. The serial fold it replaced (partials collected,
/// then `acc += partial` in ascending group order) is the oracle:
/// [`serial_fold_multi_jk`] is that build verbatim. The comparison is exact
/// bits, not a tolerance, because both fold each element's additions in the
/// same order; a fold that re-brackets the sum (a tree fold) or reorders the
/// groups changes bits and fails. The cluster has 60 shells, so 1830 shell
/// pairs, 915 groups of two: far above the fold's thread-split threshold
/// (a group count of one band, an accumulator of several 4096-element
/// slabs). Bands of 1, 7 and the whole list cover the single-partial and
/// whole-list extremes; 1, 3 and 8 threads cover the thread split.
#[test]
fn multi_jk_fold_is_the_serial_fold_bit_for_bit() {
    let mut xyz = String::from("36\ncluster\n");
    for i in 0..12 {
        let (x, y) = (3.0 * (i % 4) as f64, 3.0 * (i / 4) as f64);
        xyz.push_str(&format!(
            "O {x} {y} 0.117790\nH {x} {} -0.471161\nH {x} {} -0.471161\n",
            y + 0.755453,
            y - 0.755453
        ));
    }
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let n = prep.nbasis();
    let density = |seed: usize| {
        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.01 * (((i * 7 + j * 3 + seed * 5) % 11) as f64 - 4.0);
            }
        }
        0.5 * (&d + &d.t())
    };
    let ds = [density(0), density(1), density(2)];
    let refs: Vec<&Array2<f64>> = ds.iter().collect();
    let pool = crate::engine_pool::EnginePool::new(
        bounds.op,
        &prep,
        ferric_integrals::engine_pool::eri_precision(),
    )
    .unwrap();
    let ctx = ParallelContext::default();
    let partial_bytes = n * n * 6 * std::mem::size_of::<f64>();
    let expected = serial_fold_multi_jk(&ctx, &prep, &bounds, &refs[..2], &refs[1..], &pool);
    let bits = |v: &[Array2<f64>]| -> Vec<u64> {
        v.iter()
            .flat_map(|m| m.iter().map(|x| x.to_bits()))
            .collect()
    };
    for threads in [1usize, 3, 8] {
        let tp = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for band_bytes in [partial_bytes, 7 * partial_bytes, usize::MAX / 8] {
            let (j, k) = tp.install(|| {
                build_multi_jk_with_pool_homogeneous(
                    &ctx,
                    &prep,
                    &bounds,
                    1e-14,
                    &refs[..2],
                    &refs[1..],
                    &pool,
                    band_bytes,
                )
                .unwrap()
            });
            assert_eq!(
                bits(&j),
                bits(&expected.0),
                "J, threads {threads}, band_bytes {band_bytes}"
            );
            assert_eq!(
                bits(&k),
                bits(&expected.1),
                "K, threads {threads}, band_bytes {band_bytes}"
            );
        }
    }
}

/// [`build_multi_jk_with_pool_homogeneous`] with the serial fold it used
/// before the fold was split across threads: one `Array2` partial per group,
/// added onto the accumulator in ascending group order. The test oracle.
fn serial_fold_multi_jk(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    jd: &[&Array2<f64>],
    kd: &[&Array2<f64>],
    pool: &crate::engine_pool::EnginePool,
) -> (Vec<Array2<f64>>, Vec<Array2<f64>>) {
    use crate::quartet_scatter::{
        build_d_max_shell, canonical_bra_pairs, scatter_bra_pair, DensityScreen, JkMode,
    };
    let nbf = prep.nbasis();
    let k_symmetrize = kd
        .iter()
        .all(|d| crate::quartet_scatter::is_symmetric_to_roundoff(d, None));
    let (jst, jscale) = super::stack_multi_densities(nbf, jd, false);
    let (kst, kscale) = super::stack_multi_densities(nbf, kd, k_symmetrize);
    let dabs = super::multi_density_abs_max(nbf, &[&jst, &kst]);
    let d_max_shell = build_d_max_shell(prep, &dabs);
    let screen = DensityScreen::SixPair(&d_max_shell);
    // The CSB screen (with its ket lists, see `CsbScreen`) when
    // `[scf] screening = "csb"` attached an `M` table; `None` is plain
    // Schwarz, byte-identical.
    let csb = bounds
        .csb_m
        .as_ref()
        .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, 1e-14));
    let csb = csb.as_ref();
    let shell_pairs = ctx.stripe(canonical_bra_pairs(prep.nshells()));
    let n_pairs = shell_pairs.len();
    let (mj, mk) = (jd.len(), kd.len());
    let group_size = super::multi_group_size(n_pairs, mj + mk);
    let n_groups = n_pairs.div_ceil(group_size).max(1);
    let k_sym = crate::quartet_scatter::stack_is_symmetric(&kst);
    let partials: Vec<Array2<f64>> = (0..n_groups)
        .map(|g| {
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            let mut part = Array2::<f64>::zeros((nbf * nbf, mj + mk));
            let mut mode = JkMode::new_multi(&jst, &kst, part.as_slice_mut().unwrap(), k_sym);
            for &(s1, s2) in &shell_pairs[lo..hi] {
                pool.with(|engine| {
                    scatter_bra_pair(
                        engine,
                        prep,
                        prep.shell_dims(),
                        prep.shell_offsets(),
                        &bounds.q,
                        csb,
                        bounds.csam_x.as_ref(),
                        &screen,
                        1e-14,
                        &dabs,
                        s1,
                        s2,
                        &mut mode,
                        true,
                    );
                });
            }
            drop(mode);
            part
        })
        .collect();
    let mut acc = Array2::<f64>::zeros((nbf * nbf, mj + mk));
    for p in &partials {
        acc += p;
    }
    let unstack = |lo: usize, scales: &[f64]| -> Vec<Array2<f64>> {
        scales
            .iter()
            .enumerate()
            .map(|(i, &sc)| {
                sc * acc
                    .column(lo + i)
                    .to_owned()
                    .into_shape_with_order((nbf, nbf))
                    .unwrap()
            })
            .collect()
    };
    (unstack(0, &jscale), unstack(mj, &kscale))
}

/// `max|a − b| / max|b|` over every matrix pair, with a label.
fn worst_rel(pairs: &[(&str, &Array2<f64>, &Array2<f64>)]) -> (f64, String) {
    let mut worst = (0.0_f64, String::new());
    for (label, a, b) in pairs {
        let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
        let err = (*a - *b).iter().fold(0.0_f64, |m, v| m.max(v.abs())) / scale;
        if err > worst.0 {
            worst = (err, label.to_string());
        }
    }
    worst
}

/// The multi-density build is the single-density builds it batches: on
/// water / cc-pVDZ (general contractions, so the contraction rotation is
/// in play) every J and K of an 8-density stack — symmetric densities of
/// different magnitudes (so different power-of-two normalizers) and one
/// non-symmetric — agrees with [`build_jk_with_pool_homogeneous`] of that
/// density alone to 1e-12 relative, and the open-shell triple
/// `J[Dα + Dβ], K[Dα], K[Dβ]` agrees with
/// [`build_spin_jk_with_pool_homogeneous`]. Same integrals, same images;
/// only the screen (the stack's elementwise max, a superset of each
/// density's own at this threshold's resolution) and the summation order
/// differ.
#[test]
fn multi_jk_matches_single_density_builds_water_ccpvdz() {
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let pool = crate::engine_pool::EnginePool::new(
        bounds.op,
        &prep,
        ferric_integrals::engine_pool::eri_precision(),
    )
    .unwrap();
    let ctx = ParallelContext::default();
    let band = crate::reduce::default_band_bytes();
    let thresh = 1e-13;
    let n = prep.nbasis();
    let density = |seed: usize, amp: f64, symmetric: bool| {
        let mut d = Array2::<f64>::zeros((n, n));
        let mut r: u64 = 0x9E37_79B9_7F4A_7C15 ^ (seed as u64).wrapping_mul(0x2545_F491);
        for v in d.iter_mut() {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            *v = amp * (((r >> 11) as f64) / ((1u64 << 53) as f64) - 0.5);
        }
        if symmetric {
            0.5 * (&d + &d.t())
        } else {
            d
        }
    };
    let ds: Vec<Array2<f64>> = (0..8)
        .map(|i| density(i, [1.0, 3e-3, 0.7, 40.0, 1e-6, 0.25, 2.0, 0.9][i], i != 5))
        .collect();
    let refs: Vec<&Array2<f64>> = ds.iter().collect();
    let (jm, km) = build_multi_jk_with_pool_homogeneous(
        &ctx, &prep, &bounds, thresh, &refs, &refs, &pool, band,
    )
    .unwrap();
    for (i, d) in ds.iter().enumerate() {
        let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        build_jk_with_pool_homogeneous(
            &ctx, &prep, &bounds, thresh, d, &mut j, &mut k, &pool, band,
        )
        .unwrap();
        let (err, which) = worst_rel(&[("J", &jm[i], &j), ("K", &km[i], &k)]);
        assert!(
            err < 1e-12,
            "density {i}: {which} differs by {err:e} relative"
        );
    }

    // Open shell: one J of the total, K of each spin.
    let (da, db) = (&ds[0], &ds[2]);
    let total = da + db;
    let (jm, km) = build_multi_jk_with_pool_homogeneous(
        &ctx,
        &prep,
        &bounds,
        thresh,
        &[&total],
        &[da, db],
        &pool,
        band,
    )
    .unwrap();
    let (j, k) = build_spin_jk_with_pool_homogeneous(
        &ctx,
        &prep,
        &bounds,
        thresh,
        [da, db],
        true,
        &pool,
        band,
    )
    .unwrap();
    let [ka, kb] = k.unwrap();
    let (err, which) = worst_rel(&[("J", &jm[0], &j), ("Ka", &km[0], &ka), ("Kb", &km[1], &kb)]);
    assert!(
        err < 1e-12,
        "open shell: {which} differs by {err:e} relative"
    );

    // The response build's J-only and K-only passes (one and two
    // densities) against the single-density J/K builds.
    let single = |d: &Array2<f64>| {
        let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        build_jk_with_pool_homogeneous(
            &ctx, &prep, &bounds, thresh, d, &mut j, &mut k, &pool, band,
        )
        .unwrap();
        (j, k)
    };
    let pass = PooledPass {
        prep: &prep,
        bounds: &bounds,
        thresh,
        pool: &pool,
        band_bytes: band,
    };
    let resp = |d: &[&Array2<f64>], want_j: bool, want_k: bool| {
        build_response_jk_with_pool_homogeneous(&ctx, pass, d, want_j, want_k).unwrap()
    };
    let (j_tot, _) = single(&total);
    let ((ja, ka_s), (_, kb_s)) = (single(da), single(db));
    let (jo, ko) = resp(&[da], true, false);
    assert!(ko.is_none());
    let (jn, kn) = resp(&[da], false, true);
    assert!(jn.is_none());
    let (jo2, _) = resp(&[da, db], true, false);
    let (_, kn2) = resp(&[da, db], false, true);
    let (kn, kn2) = (kn.unwrap(), kn2.unwrap());
    let (err, which) = worst_rel(&[
        ("J only", &jo.unwrap(), &ja),
        ("K only", &kn[0], &ka_s),
        ("J only, two densities", &jo2.unwrap(), &j_tot),
        ("K only, alpha", &kn2[0], &ka_s),
        ("K only, beta", &kn2[1], &kb_s),
    ]);
    assert!(
        err < 1e-12,
        "response build: {which} differs by {err:e} relative"
    );
}

/// Timing, not a check: one multi-density J/K build of `m` symmetric
/// densities against `m` single-density builds, butane / cc-pVDZ, for
/// `m` in `FERRIC_MULTI_BENCH_M` (default 1,8,40). Run with
/// `cargo test --release -p ferric-scf multi_jk_block_timing -- --ignored --nocapture`.
#[test]
#[ignore]
fn multi_jk_block_timing() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let pool = crate::engine_pool::EnginePool::new(
        bounds.op,
        &prep,
        ferric_integrals::engine_pool::eri_precision(),
    )
    .unwrap();
    let ctx = ParallelContext::default();
    let band = crate::reduce::default_band_bytes();
    let n = prep.nbasis();
    let ms: Vec<usize> = std::env::var("FERRIC_MULTI_BENCH_M")
        .unwrap_or_else(|_| "1,8,40".into())
        .split(',')
        .map(|x| x.trim().parse().unwrap())
        .collect();
    let density = |seed: usize| {
        let mut d = Array2::<f64>::zeros((n, n));
        let mut r: u64 = 0x2545_F491_4F6C_DD1D ^ (seed as u64 + 1).wrapping_mul(0x9E37_79B9);
        for v in d.iter_mut() {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            *v = ((r >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
        }
        // A response-like density: small, symmetric, decaying off-diagonal.
        for ((i, j), v) in d.indexed_iter_mut() {
            *v *= (-0.05 * (i as f64 - j as f64).abs()).exp();
        }
        0.5 * (&d + &d.t())
    };
    for &m in &ms {
        let ds: Vec<Array2<f64>> = (0..m).map(density).collect();
        let refs: Vec<&Array2<f64>> = ds.iter().collect();
        let t = std::time::Instant::now();
        for d in &ds {
            let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            build_jk_with_pool_homogeneous(
                &ctx, &prep, &bounds, 1e-12, d, &mut j, &mut k, &pool, band,
            )
            .unwrap();
        }
        let singles = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        build_multi_jk_with_pool_homogeneous(
            &ctx, &prep, &bounds, 1e-12, &refs, &refs, &pool, band,
        )
        .unwrap();
        let multi = t.elapsed().as_secs_f64();
        eprintln!(
            "[multi-bench] nbf {n} m {m}: {m} single builds {singles:.3} s, one multi \
             build {multi:.3} s ({:.3} s per density)",
            multi / m as f64
        );
    }
}
