//! The closed-shell CCSD plan against the Rust heap, through a counting global
//! allocator: what the solver charges covers what it holds, and a tensor the
//! store moved out is really gone.
//!
//! Water/cc-pVTZ, one frozen core orbital, RI ladder. `ovvv` is 4.8 MB and the
//! DIIS history 4.3 MB there. The `Memory` run has a budget that holds both,
//! the `Disk` and `Recompute` runs one that holds neither.
//!
//! * `heap high-water <= charge + SLACK`. SLACK = 1 MiB is for what the plan
//!   leaves out: integral engine buffers, orbital coefficients and energies,
//!   and one worker's dressing scratch. A fifth of `ovvv`.
//! * The `Memory` high-water exceeds the others by more than all of `ovvv`,
//!   which neither the history nor `ovvv` leaving alone would give.

mod counting;

use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::StoragePolicy;

const SLACK: usize = 1 << 20;

#[test]
fn cs_ccsd_charge_covers_the_heap_on_every_tier() {
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let prepared =
        |name| PreparedBasis::new(&mol, &ferric_core::basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (prepared("cc-pvtz"), prepared("cc-pvtz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let ovvv_bytes = 4 * (obs.nbasis() - 5).pow(3) * 8;

    let run = |policy, budget: usize| {
        let cfg = CcConfig {
            frozen_core: 1,
            ladder: CcsdLadder::Ri,
            // Pinned: a free width would grow into the budget.
            ri_ladder_block: Some(1),
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        let (r, high) = counting::charged_run("CCSD", policy, budget, SLACK, || {
            ccsd_closed_shell(&mol, &obs, &aux, op, &rhf, &cfg)
        });
        (high, r.unwrap().correlation_energy)
    };
    let (held, e_held) = run(StoragePolicy::Memory, 24_000_000);
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let (moved, e) = run(policy, 14_000_000);
        assert!((e - e_held).abs() < 1e-8, "{policy:?}: {e} vs {e_held}");
        assert!(
            held > moved + ovvv_bytes,
            "{policy:?}: high-water {moved} B, in memory {held} B, ovvv {ovvv_bytes} B"
        );
    }
}
