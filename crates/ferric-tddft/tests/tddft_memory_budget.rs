//! `TddftConfig::memory_budget_bytes` on `run_tddft`: the gate refuses an
//! over-large run with a breakdown, a generous budget changes nothing bit for
//! bit, and [`TddftResult::memory`] reports what was declared.
//!
//! Runs on every `cargo test` (water / 6-31G, a few seconds), because the
//! property under test is a refusal and not a number against a reference. That
//! the refusal happens BEFORE the large allocations is measured separately, in
//! `tddft_memory_budget_hwm.rs`: the resident high-water mark is read from
//! `/proc/self/status`, which is process-global, so that test is the only one
//! in its binary.
//!
//! Mutation check (applied and reverted, 2026-11-27): dropping the
//! `plan.check()?` call from `build_b_tensors` makes every refusal here pass
//! the budget and the tests fail.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};

struct System {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

fn water() -> System {
    let path = format!(
        "{}/../../testdata/molecules/validation/h2o.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz_with_charge(&path, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default().with_density_conv(1e-8);
    let ctx = ParallelContext::default();
    let scf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
    System {
        mol,
        obs,
        dfbs,
        scf,
    }
}

fn config(budget_bytes: Option<usize>, solver: TddftSolver) -> TddftConfig {
    TddftConfig {
        n_roots: 3,
        method: TddftMethod::Tda,
        solver,
        memory_budget_bytes: budget_bytes,
        ..Default::default()
    }
}

#[test]
fn a_budget_below_the_requirement_is_refused_with_a_breakdown() {
    let s = water();
    for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
        let err = run_tddft(&s.mol, &s.obs, &s.dfbs, &s.scf, &config(Some(4096), solver))
            .expect_err("a 4 KiB budget cannot hold the response tensors");
        match &err {
            FerricError::MemoryExhausted(msg) => {
                // The breakdown is the point: it names the method, the budget
                // and which term is largest.
                assert!(msg.contains("TDDFT/TDA"), "{msg}");
                assert!(msg.contains("budget is"), "{msg}");
                assert!(msg.contains("memory plan"), "{msg}");
                assert!(msg.contains("B(P|ia) [b_ov]"), "{msg}");
            }
            other => panic!("{solver:?}: expected MemoryExhausted, got {other:?}"),
        }
    }
}

#[test]
fn a_generous_budget_changes_nothing_bit_for_bit() {
    let s = water();
    for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
        let unbudgeted = run_tddft(&s.mol, &s.obs, &s.dfbs, &s.scf, &config(None, solver)).unwrap();
        let budgeted = run_tddft(
            &s.mol,
            &s.obs,
            &s.dfbs,
            &s.scf,
            &config(Some(8_000_000_000), solver),
        )
        .unwrap();
        assert_eq!(
            unbudgeted.excitation_energies, budgeted.excitation_energies,
            "{solver:?}: a budget that fits must not move a root"
        );
        assert_eq!(
            unbudgeted.oscillator_strengths, budgeted.oscillator_strengths,
            "{solver:?}: nor an oscillator strength"
        );
        assert_eq!(
            unbudgeted.transition_dipoles, budgeted.transition_dipoles,
            "{solver:?}: nor a transition dipole"
        );
        assert_eq!(unbudgeted.amplitudes.x, budgeted.amplitudes.x);
        // The declared peak is a property of the shapes, so it is the same;
        // only the ceiling it was checked against differs.
        assert_eq!(
            unbudgeted.memory.projected_peak_bytes,
            budgeted.memory.projected_peak_bytes
        );
        assert!(!unbudgeted.memory.budget_explicit && budgeted.memory.budget_explicit);
        assert_eq!(budgeted.memory.budget_bytes, 8_000_000_000);
    }
}

#[test]
fn the_report_names_the_largest_term_and_fits_the_peak() {
    let s = water();
    let r = run_tddft(
        &s.mol,
        &s.obs,
        &s.dfbs,
        &s.scf,
        &config(Some(8_000_000_000), TddftSolver::Dense),
    )
    .unwrap();
    let m = &r.memory;
    let (label, bytes) = m.largest.as_ref().expect("a reservation was declared");
    assert!(!label.is_empty());
    // Every single term is at most the peak, and the peak is at most the sum.
    assert!(*bytes <= m.projected_peak_bytes);
    assert!(m.projected_peak_bytes <= m.budget_bytes);
    assert!(m.report.contains("memory plan"), "{}", m.report);
    assert!(m.report.contains(label.as_str()), "{}", m.report);
}
