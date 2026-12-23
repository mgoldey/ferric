//! U-OO-RI-MP2 stays within its budget on the Rust heap, through a counting
//! global allocator, with `b_full` in memory, on disk and recomputed.
//!
//! NH2/cc-pVTZ (nbas 58, naux 141), all electrons. The gradient holds the AO
//! source (1.9 MB packed), the amplitudes and `b_ov` (2 MB), both spins' B
//! blocks (7.1 MB) and one spin's `b_full` with its MO chunk (3.8 MB each):
//! 18.6 MB. Both spins' `b_full` at once, as before the store, would be 22.4 MB,
//! over the bound of BUDGET + SLACK.
//!
//! The amplitudes and the Fock builds are not charged to the pool, so the
//! bound is the budget itself, not the pool's peak. Two iterations: the
//! gradient step is reached in the first, and the answer is not under test.
//!
//! Keep this file to ONE test (see `counting`).

#[path = "../../ferric-cc/tests/counting/mod.rs"]
mod counting;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::u_oo_rimp2::{u_oo_ri_mp2, UOoRiMp2Config};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tensors::store::StoragePolicy;

const BUDGET: usize = 20_000_000;
const SLACK: usize = 1 << 20;

#[test]
fn u_oo_rimp2_budget_covers_the_heap_on_every_tier() {
    let xyz = "3\nNH2\nN 0 0 0.150\nH 0 0.800 -0.450\nH 0 -0.800 -0.450\n";
    let mol = Molecule::parse_xyz(xyz, 0, 2).unwrap();
    let prepared = |name| PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
    let (obs, aux) = (prepared("cc-pvtz"), prepared("cc-pvtz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let uhf = solve_uhf(
        &ctx,
        &mol,
        &obs,
        &bounds,
        &RhfConfig::default().with_max_iter(200),
    )
    .unwrap();
    let cfg = UOoRiMp2Config {
        max_iter: 2,
        memory_budget_bytes: Some(BUDGET),
        ..Default::default()
    };
    let run = |policy| {
        // The pool is given the budget as slack: see the module notes.
        let (r, high) = counting::charged_run("U-OO-RI-MP2", policy, 2 * BUDGET, BUDGET, || {
            u_oo_ri_mp2(&mol, &obs, &aux, op, &bounds, &uhf, &cfg, None)
        });
        assert!(
            high <= BUDGET + SLACK,
            "{policy:?}: heap high-water {high} B at a budget of {BUDGET} B"
        );
        r.unwrap().total_energy
    };
    let held = run(StoragePolicy::Memory);
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        assert_eq!(run(policy).to_bits(), held.to_bits(), "{policy:?}");
    }
}
