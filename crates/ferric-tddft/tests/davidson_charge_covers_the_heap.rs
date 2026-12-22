//! The matrix-free TDA plan against the Rust heap, through a counting global
//! allocator: what the run charges covers what it holds, and `B(P|ab)` is
//! really gone from memory when the store moved it.
//!
//! (H2)3/cc-pVTZ on an RHF reference: 3 occupied, 81 virtual orbitals, 180
//! auxiliary functions, `B(P|ab)` 9.4 MB and its MO chunk as large while it is
//! formed whole. The `Memory` run has a budget that holds both, the others one
//! that holds neither. The pool is larger than the budget, so that the charges
//! made softly are all recorded.
//!
//! SLACK = 1 MiB is for what the plan leaves out: integral engines, orbital
//! coefficients and energies, one worker's dressing scratch.
//!
//! Keep this file to ONE test (see `counting`).

#[path = "../../ferric-cc/tests/counting/mod.rs"]
mod counting;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};
use ferric_tensors::store::StoragePolicy;

const SLACK: usize = 1 << 20;

#[test]
fn davidson_charge_covers_the_heap_on_every_tier() {
    let xyz = "6\n(H2)3\nH 0 0 0\nH 0 0 0.74\nH 0 3 0\nH 0 3 0.74\nH 3 0 0\nH 3 0 0.74\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let prepared = |name| PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (prepared("cc-pvtz"), prepared("cc-pvtz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let b_vv = aux.nbasis() * (obs.nbasis() - 3).pow(2) * 8;

    let run = |policy, budget: usize| {
        let cfg = TddftConfig {
            n_roots: 2,
            method: TddftMethod::Tda,
            solver: TddftSolver::Davidson,
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        let (r, high) = counting::charged_run("TDA", policy, 4 * budget, SLACK, || {
            run_tddft(&mol, &obs, &aux, &rhf, &cfg)
        });
        (r.unwrap().excitation_energies, high)
    };
    let (e_held, held) = run(StoragePolicy::Memory, 60_000_000);
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let (e, moved) = run(policy, 14_000_000);
        for (a, b) in e.iter().zip(&e_held) {
            assert!((a - b).abs() < 1e-9, "{policy:?}: {a} vs {b}");
        }
        assert!(
            held > moved + b_vv / 2,
            "{policy:?}: high-water {moved} B, in memory {held} B, B(P|ab) {b_vv} B"
        );
    }
}
