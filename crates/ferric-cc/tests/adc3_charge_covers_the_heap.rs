//! The ADC(3) plan against the Rust heap, through a counting global allocator,
//! at the least budget the run is admitted in: what is charged covers the
//! operator, the Davidson subspace and the vectors the solver holds beside it.
//!
//! Water/cc-pVDZ, one frozen core orbital, twenty roots, so that the block of trial
//! vectors is the largest part of a product's working set.
//!
//! `heap high-water <= charge + SLACK`. SLACK = 512 KiB is for what the plan
//! leaves out (integral engine buffers, orbital coefficients and energies, the
//! projected matrices). The vectors beside the subspace are more than three times that, so
//! the test fails when they are not charged, which it checks.
//!
//! Keep this file to ONE test (see `counting`).

mod counting;

use counting::charged_run;
use ferric_cc::adc3::{
    adc3_memory_plan, adc3_singlets, Adc3Config, Adc3Operator, Adc3Shape, Adc3Storage,
};
use ferric_core::davidson::{guess_count, DavidsonSettings};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_solve::{nonsymmetric_space_for, nonsymmetric_work_vectors};
use ferric_tensors::store::StoragePolicy;

const SLACK: usize = 512 << 10;
const N_ROOTS: usize = 20;

#[test]
fn adc3_charge_covers_the_heap_at_the_least_budget() {
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let prepared =
        |name| PreparedBasis::new(&mol, &ferric_core::basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (prepared("cc-pvdz"), prepared("cc-pvdz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();

    // The plan of the run, ties of the diagonal included.
    let storage = Adc3Storage {
        max_space: 1,
        work_vectors: 0,
        memory_budget_bytes: None,
    };
    let opr = Adc3Operator::new(&mol, &obs, &aux, op, &rhf, 1, storage).unwrap();
    let ((no, nv), diag) = (opr.sizes(), opr.diagonal());
    drop(opr);
    let shape = Adc3Shape {
        no,
        nv,
        nbas: obs.nbasis(),
        naux: aux.nbasis(),
        max_space: nonsymmetric_space_for(&DavidsonSettings::default(), &diag, N_ROOTS),
        work_vectors: nonsymmetric_work_vectors(guess_count(&diag, N_ROOTS), N_ROOTS),
    };
    let peak = |shape| adc3_memory_plan(shape, usize::MAX).peak_bytes();
    let least = peak(shape);
    let without = peak(Adc3Shape {
        work_vectors: 0,
        ..shape
    });
    eprintln!("least budget {least} B, {without} B without the vectors beside the subspace");
    assert!(least > without + SLACK, "fixture too small");

    let run = |what: &str, budget: usize, slack: usize| {
        let cfg = Adc3Config {
            n_roots: N_ROOTS,
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        charged_run(what, StoragePolicy::Memory, budget, slack, || {
            adc3_singlets(&mol, &obs, &aux, op, &rhf, 1, &cfg)
        })
    };
    let (r, high) = run("ADC(3) at its least budget", least, SLACK);
    let r = r.unwrap();
    assert!(
        high > without + SLACK,
        "vacuous: {high} B held, {without} B charged without the vectors"
    );
    let e = run("ADC(3) one byte short", least - 1, SLACK)
        .0
        .unwrap_err();
    assert!(e.to_string().contains("ADC(3)"), "{e}");

    let (ample, _) = run("ADC(3) with room", 4 * least, SLACK);
    let ample = ample.unwrap();
    for (a, b) in r.excitation_energies.iter().zip(&ample.excitation_energies) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
