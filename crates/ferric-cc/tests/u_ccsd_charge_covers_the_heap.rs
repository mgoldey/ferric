//! The UCCSD and UCCSD(T) plans against the Rust heap, through a counting
//! global allocator: what the solvers charge covers what they hold, and the
//! `(kd|ac)` and pp-ladder blocks are really gone when the plan moved them out.
//!
//! OH/cc-pVTZ, one frozen core orbital. SLACK = 1 MiB is for what the plans
//! leave out: integral engine buffers, orbital coefficients and energies, and
//! one worker's dressing scratch. The three ladder blocks are 28 times that.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-cc --test u_ccsd_charge_covers_the_heap
//! ```

mod counting;

use ferric_cc::u_ccsd::u_ccsd;
use ferric_cc::u_ccsd_t::u_ccsd_t;
use ferric_cc::CcConfig;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tensors::store::StoragePolicy;

const SLACK: usize = 1 << 20;

#[test]
fn u_ccsd_charge_covers_the_heap_on_every_tier() {
    let mol = Molecule::parse_xyz("2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.9697\n", 0, 2).unwrap();
    let prepared =
        |name| PreparedBasis::new(&mol, &ferric_core::basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (prepared("cc-pvtz"), prepared("cc-pvtz-rifit"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let uhf = solve_uhf(&ctx, &mol, &obs, &bounds, &RhfConfig::default()).unwrap();
    let (va, vb) = (obs.nbasis() - 5, obs.nbasis() - 4);
    let pairs = |n: usize| n * (n - 1) / 2;
    let ladder_bytes = 8 * (pairs(va).pow(2) + pairs(vb).pow(2) + (va * vb).pow(2));

    let run = |policy, budget: usize| {
        let cfg = CcConfig {
            frozen_core: 1,
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        let (cc, high) = counting::charged_run("UCCSD", policy, budget, SLACK, || {
            u_ccsd(&mol, &obs, &aux, op, &uhf, &cfg).unwrap()
        });
        let (t, _) = counting::charged_run("UCCSD(T)", policy, budget, SLACK, || {
            u_ccsd_t(&mol, &obs, &aux, op, &uhf, &cc, &cfg).unwrap()
        });
        (high, cc.correlation_energy, t.e_t)
    };
    let (held, e, e_t) = run(StoragePolicy::Memory, 60_000_000);
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let (moved, e2, e_t2) = run(policy, 30_000_000);
        assert!(
            (e - e2).abs() < 1e-10 && (e_t - e_t2).abs() < 1e-10,
            "{policy:?}: {e2} {e_t2}, in memory {e} {e_t}"
        );
        // The narrow panels that take the blocks' place are under a fifth.
        assert!(
            held > moved + ladder_bytes / 5 * 4,
            "{policy:?}: high-water {moved} B, in memory {held} B, ladder {ladder_bytes} B"
        );
    }
}
