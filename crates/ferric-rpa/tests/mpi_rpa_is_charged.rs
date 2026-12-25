//! `run_pdep_rpa_mpi` holds on every rank what the serial run holds: `B(P|ia)`,
//! the static eigensolve and the inverse-dielectric stack. It used to charge
//! none of them, keep the stack in memory whatever the budget, and hold it
//! twice while it was summed over the ranks. It must charge them to its rank's
//! pool, give them back, and put the stack on scratch disk when it is told to
//! or when memory does not hold it, with the same bits. A budget below even that
//! plan completed before anything was charged, so it still runs, and says so.
//!
//! Without a world this is one rank. Under `mpirun -n 2` each rank has its own
//! pool and the same assertions hold on each. One test, because the pool and
//! the storage policy are process-global.

#![cfg(feature = "mpi")]

use ferric_core::basis;
use ferric_core::memory::pool::{self, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig};
use ferric_rpa::mpi_rpa::run_pdep_rpa_mpi;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{set_storage_policy, StoragePolicy, Tier};

#[test]
fn every_rank_charges_what_it_holds() {
    let ctx = ParallelContext::new();
    let xyz = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let nodes = 12;
    let cfg = |budget: Option<usize>| PdepRpaConfig {
        quadrature: QuadratureConfig {
            n_points: nodes,
            ..Default::default()
        },
        trunc_thresh: 0.0,
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        memory_budget_bytes: budget,
        ..Default::default()
    };
    let run = |budget| run_pdep_rpa_mpi(&ctx, &mol, &obs, &dfbs, op, &rhf, &cfg(budget));

    let ledger = MemoryPool::with_capacity_bytes(4 << 30);
    pool::install_global(ledger.clone());
    let kept = run(None).unwrap();
    let (peak, left) = (ledger.peak_bytes(), ledger.outstanding_bytes());
    pool::clear_global();
    let naux = dfbs.nbasis();
    let nov = 5 * (rhf.eps_r().len() - 5);
    let stack = nodes * naux * naux * 8;
    let held = naux * nov * 8 + stack;
    assert!(
        peak >= held,
        "peak {peak} B of the {held} B every rank holds"
    );
    assert_eq!(left, 0, "charges outlive the run");

    // The least plan needs three times this (and the static eigensolve's block,
    // which a named budget may narrow, does not): the run goes on over the budget and
    // the record says so, whether the pool or the named budget is short. Planted
    // mistake: refuse it, as the serial route does.
    let short = 200_000;
    for budget in [None, Some(short)] {
        let ledger = MemoryPool::with_capacity_bytes(budget.map_or(short, |_| 4 << 30));
        pool::install_global(ledger.clone());
        let over = run(budget);
        let said = ferric_core::memory::choices::snapshot();
        pool::clear_global();
        let over = over.expect("an over-budget run completes, as before it was charged");
        assert_eq!(over.e_rpa.to_bits(), kept.e_rpa.to_bits(), "{budget:?}");
        let tier = over.inv_dielectric_freq.as_ref().unwrap().tier();
        assert_eq!(tier, Tier::Disk, "{budget:?}");
        assert!(
            ledger.over_budget_bytes() > Some(naux * nov * 8),
            "{budget:?}"
        );
        let site = ferric_core::memory::choices::OVER_BUDGET_SITE;
        assert!(said.iter().any(|c| c.site == site), "{said:?}");
        assert_eq!(ledger.outstanding_bytes(), 0);
    }

    set_storage_policy(Some(StoragePolicy::Disk));
    let moved = run(None);
    set_storage_policy(None);
    let moved = moved.unwrap();
    let tier = |r: &ferric_rpa::PdepRpaResult| r.inv_dielectric_freq.as_ref().unwrap().tier();
    assert_eq!((tier(&kept), tier(&moved)), (Tier::Memory, Tier::Disk));
    assert_eq!(kept.e_rpa.to_bits(), moved.e_rpa.to_bits());
    let matrices = |r: &ferric_rpa::PdepRpaResult| {
        r.inv_dielectric_freq
            .as_ref()
            .unwrap()
            .to_matrices()
            .unwrap()
    };
    let (a, b) = (matrices(&kept), matrices(&moved));
    assert_eq!(a, b, "the stack's tier moved a bit");

    // Every node is there, whichever rank formed it.
    let serial = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg(None)).unwrap();
    for (k, (x, y)) in a.iter().zip(&matrices(&serial)).enumerate() {
        let worst = (x - y).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        assert!(worst < 1e-11, "node {k}: {worst:e}");
        assert!(y.iter().any(|v| v.abs() > 1e-6), "vacuous node {k}");
    }
    // End on a collective: the serial run above follows the last one, and
    // without this the first rank to finish exits (no MPI_Finalize under
    // libtest) and mpirun kills the others before their summary.
    assert!(ctx.all_true(true, "test: every rank compared"));
}
