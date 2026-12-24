//! Memory-budget gates for the TDDFT dense-response path.
//!
//! Until this landed, `ferric-tddft` had NO budget machinery at all: not one
//! `check_alloc`, not one `resolve_budget`, and no budget field on
//! [`TddftConfig`], so `[memory] budget_gb` and a caller-supplied ceiling were
//! both unreachable from the crate. Meanwhile the Casida branch holds NINE
//! co-resident `(nocc·nvir)²` matrices, and `nocc·nvir` grows as N², so those
//! are N⁴ terms — the steepest allocation in the crate, entirely ungated.
//!
//! The tests here pin the three ways a guard goes wrong:
//!
//!   1. `*_over_budget_*` — it must actually REFUSE, and the message must name
//!      the largest term. A bare "needs 41 GB, have 10 GB" is what made the
//!      historical incidents slow to diagnose.
//!   2. `ample_budget_still_runs_to_completion` — it must NOT refuse a job that
//!      fits. An over-estimating guard is also a bug: it turns "would have run"
//!      into "refused", and that failure mode is invisible unless tested for
//!      directly.
//!   3. `caller_budget_is_honoured_not_discarded` — the budget on the config
//!      must REACH the allocation. The whole class of defect this work targets
//!      is a plumbed-but-ignored budget (`resolve_budget_bytes(None)` deep in
//!      the stack), which no amount of testing the guard in isolation catches.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod};

/// Water / STO-3G: small enough that all four tests together are seconds of
/// RHF, large enough that the dense `dim²` matrices (dim = 5·2 = 10) exceed the
/// starved ceiling below. Every test runs the SAME system; only the budget
/// changes, so a difference in outcome is attributable to the guard and nothing
/// else.
fn fixture() -> (
    Molecule,
    PreparedBasis,
    PreparedBasis,
    ferric_scf::ScfResult,
) {
    let xyz = "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).expect("parse H2O");
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    (mol, obs, dfbs, rhf)
}

/// 1 GB — vastly more than water/STO-3G needs (its dense matrices are under a
/// kilobyte each), so anything that fails under this budget is the guard
/// over-charging, not the system being large.
const AMPLE: usize = 1_000_000_000;

/// 1 kB — smaller than any real allocation on the path, so the gate must fire
/// before the first big buffer regardless of system size.
const STARVED: usize = 1_000;

#[test]
fn ample_budget_still_runs_to_completion() {
    // An over-estimating guard is also a bug. This is the direction that does
    // not announce itself: a job that WOULD have fit gets refused, and the only
    // symptom is a confusing error. Assert the ample-budget path runs end to
    // end and returns physical numbers, for BOTH methods — Casida charges 9
    // resident dim² matrices, TDA only 3, and an off-by-one in either count
    // shows up here first.
    let (mol, obs, dfbs, rhf) = fixture();
    for method in [TddftMethod::Tda, TddftMethod::Casida] {
        let cfg = TddftConfig {
            n_roots: 1,
            method,
            memory_budget_bytes: Some(AMPLE),
            ..Default::default()
        };
        let r = run_tddft(&mol, &obs, &dfbs, &rhf, &cfg)
            .unwrap_or_else(|e| panic!("{method:?} refused an ample 1 GB budget: {e}"));
        assert!(
            !r.excitation_energies.is_empty(),
            "{method:?}: no roots returned"
        );
        assert!(
            r.excitation_energies[0] > 0.0 && r.excitation_energies[0] < 10.0,
            "{method:?}: unphysical excitation energy {:?}",
            r.excitation_energies
        );
    }
}

#[test]
fn casida_over_budget_errors_and_names_the_largest_term() {
    let (mol, obs, dfbs, rhf) = fixture();
    let cfg = TddftConfig {
        n_roots: 1,
        method: TddftMethod::Casida,
        memory_budget_bytes: Some(STARVED),
        ..Default::default()
    };
    let err = run_tddft(&mol, &obs, &dfbs, &rhf, &cfg)
        .expect_err("a 1 kB budget must not be enough for the Casida dense matrices")
        .to_string();
    assert!(err.contains("TDDFT/Casida"), "must name the method: {err}");
    assert!(
        err.contains("memory plan"),
        "must carry the plan breakdown: {err}"
    );
    // The breakdown sorts largest-first, so the culprit is the first row. With
    // the RI tensors declared, `B(P|ab)` (naux·nvir²) is the biggest term at
    // this shape; whichever it is, SOME named reservation must appear — a bare
    // "needs X, have Y" is exactly the diagnosis-hostile message this replaces.
    assert!(
        err.contains("B(P|ab) [b_vv]") || err.contains("A (ia,jb)"),
        "breakdown must name a reservation, not just a total: {err}"
    );
}

#[test]
fn tda_over_budget_errors_and_names_the_largest_term() {
    let (mol, obs, dfbs, rhf) = fixture();
    let cfg = TddftConfig {
        n_roots: 1,
        method: TddftMethod::Tda,
        memory_budget_bytes: Some(STARVED),
        ..Default::default()
    };
    let err = run_tddft(&mol, &obs, &dfbs, &rhf, &cfg)
        .expect_err("a 1 kB budget must not be enough for the TDA dense matrices")
        .to_string();
    assert!(err.contains("TDDFT/TDA"), "must name the method: {err}");
    assert!(
        err.contains("memory plan"),
        "must carry the plan breakdown: {err}"
    );
    assert!(
        err.contains("B(P|ab) [b_vv]") || err.contains("A (ia,jb)"),
        "breakdown must name a reservation, not just a total: {err}"
    );
}

#[test]
fn caller_budget_is_honoured_not_discarded() {
    // THE pin for the plumbing, distinct from the guard tests above. Same
    // system, same method, same everything — the ONLY difference between the
    // two runs is `memory_budget_bytes`. If the field were accepted and then
    // dropped on the floor (the `resolve_budget_bytes(None)` defect this crate
    // was full of), both runs would resolve the same env/auto ceiling and both
    // would succeed, and this test would fail.
    let (mol, obs, dfbs, rhf) = fixture();
    let base = TddftConfig {
        n_roots: 1,
        method: TddftMethod::Casida,
        ..Default::default()
    };

    let ample = TddftConfig {
        memory_budget_bytes: Some(AMPLE),
        ..base.clone()
    };
    assert!(
        run_tddft(&mol, &obs, &dfbs, &rhf, &ample).is_ok(),
        "the ample-budget run must succeed, or the comparison below proves nothing"
    );

    let starved = TddftConfig {
        memory_budget_bytes: Some(STARVED),
        ..base
    };
    assert!(
        run_tddft(&mol, &obs, &dfbs, &rhf, &starved).is_err(),
        "a caller-supplied 1 kB ceiling was ignored — the budget is not reaching the \
         allocations, which is the entire defect this field exists to fix"
    );
}

/// A KS (hybrid) reference runs WITH the XC-kernel block, under the same
/// ample budget — so the f_xc transient the plan now charges for TDA does not
/// turn a job that fits into a refusal.
///
/// This replaces a test that pinned the old behaviour: `c_hf = 0.2` on an HF
/// reference returned a kernel-less number with a stderr warning. That path
/// no longer exists — a KS reference either gets its f_xc term or an error
/// (see `refusals.rs` and `validation_tddft.rs`).
#[test]
fn hybrid_reference_runs_with_the_xc_kernel_under_an_ample_budget() {
    let (mol, obs, dfbs, _rhf) = fixture();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let ks_cfg = RhfConfig::default()
        .with_xc("B3LYP")
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_ks_fits();
    let ks = solve_rhf(&ctx, &mol, &obs, op, &bounds, &ks_cfg).unwrap();
    assert!(
        ks.converged,
        "B3LYP/STO-3G water reference did not converge"
    );

    for method in [TddftMethod::Tda, TddftMethod::Casida] {
        let cfg = TddftConfig {
            n_roots: 1,
            method,
            memory_budget_bytes: Some(AMPLE),
            xc: Some("B3LYP".to_string()),
            ..Default::default()
        };
        let r = run_tddft(&mol, &obs, &dfbs, &ks, &cfg)
            .unwrap_or_else(|e| panic!("{method:?}: B3LYP refused an ample budget: {e}"));
        assert!(r.fxc_included, "{method:?}: KS reference ran without f_xc");
        assert!((r.c_hf - 0.2).abs() < 1e-12, "{method:?}: c_HF {}", r.c_hf);
        assert!(
            r.excitation_energies[0].is_finite() && r.excitation_energies[0] > 0.0,
            "{method:?}: unphysical {:?}",
            r.excitation_energies
        );
    }
}

/// The f_xc kernel's memory is charged, for a restricted and an
/// unrestricted KS reference, under a budget of exactly the dense kernel's
/// four `(nbf, npts)` AO planes, which holds everything else on the dense
/// path (RI tensors and `dim²` matrices are kilobytes here):
///
/// * restricted: the dense kernel's planes are IN the plan, so the run is
///   refused BEFORE the kernel is built, naming them. Before the fix the
///   planes were allocated outside the plan and the run completed;
/// * unrestricted: the screened polarized kernel holds no whole-grid planes;
///   its per-point kernel data are charged by its constructor against the
///   budget left beside the process's resident set (none here), and the
///   refusal names that data.
///
/// Mutation (applied and reverted, 2026-12-05): dropping the
/// `reserve_fxc_kernel` call from `plan_response_memory` makes the
/// restricted run succeed and fails here.
#[test]
fn ks_kernel_planes_are_planned_and_refused_when_they_do_not_fit() {
    use ferric_dft::grid::AtomicGridConfig;
    use ferric_tddft::TddftSolver;
    let (mol, obs, dfbs, _rhf) = fixture();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let ks = |xc: &str| RhfConfig::default().with_xc(xc).with_density_conv(1e-8);
    let rks = solve_rhf(&ctx, &mol, &obs, op, &bounds, &ks("PBE")).unwrap();
    let nh2 = format!(
        "{}/../../testdata/molecules/nh2.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let nh2 = Molecule::load_xyz_with_charge(&nh2, 0, 2).unwrap();
    let nh2_obs = PreparedBasis::new(&nh2, &basis::bundled("sto-3g").unwrap()).unwrap();
    let nh2_dfbs = PreparedBasis::new(&nh2, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let nh2_bounds = SchwarzBounds::compute(op, &nh2_obs).unwrap();
    let uks = ferric_scf::uhf::solve_uhf(&ctx, &nh2, &nh2_obs, &nh2_bounds, &ks("PBE")).unwrap();
    assert!(rks.converged && uks.converged);

    let grid = AtomicGridConfig::production();
    for (who, m, o, d, scf) in [
        ("RKS", &mol, &obs, &dfbs, &rks),
        ("UKS", &nh2, &nh2_obs, &nh2_dfbs, &uks),
    ] {
        let npts = ferric_dft::fxc::kernel_grid(m, &grid).unwrap().len();
        let kernel_bytes = ferric_dft::fxc::dense_kernel_ao_elems(o.nbasis(), npts) * 8;
        for method in [TddftMethod::Tda, TddftMethod::Casida] {
            let cfg = TddftConfig {
                n_roots: 1,
                method,
                xc: Some("PBE".to_string()),
                solver: TddftSolver::Dense,
                grid: Some(grid.clone()),
                ..Default::default()
            };
            let tight = TddftConfig {
                memory_budget_bytes: Some(kernel_bytes),
                ..cfg.clone()
            };
            let err = run_tddft(m, o, d, scf, &tight)
                .expect_err("the kernel planes alone fill this budget");
            assert!(
                matches!(err, ferric_core::FerricError::MemoryExhausted(_)),
                "{who} {method:?}: {err}"
            );
            let names = if who == "UKS" {
                ferric_dft::xc_batch::SCREENED_FXC_LABEL
            } else {
                "f_xc kernel: AO values"
            };
            assert!(
                err.to_string().contains(names),
                "{who} {method:?}: the refusal must name the kernel: {err}"
            );
            let ample = TddftConfig {
                memory_budget_bytes: Some(AMPLE),
                ..cfg
            };
            let r = run_tddft(m, o, d, scf, &ample)
                .unwrap_or_else(|e| panic!("{who} {method:?}: ample budget refused: {e}"));
            assert!(r.fxc_included, "{who} {method:?}");
        }
    }
}
