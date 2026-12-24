//! The EOM-CCSD plan against the Rust heap, through a counting global
//! allocator: what the operator charges covers what it and the Davidson solve
//! hold, on the RI ladder route and with several workers.
//!
//! Water/cc-pVTZ, one frozen core orbital, one root. The budgets are the plan's
//! own: one byte under the dense route, and the least the RI route runs in,
//! where four threads must be admitted as one is.
//!
//! * `heap high-water <= charge + SLACK`. SLACK = 1 MiB is for what the plan
//!   leaves out: integral engine buffers, orbital coefficients and energies,
//!   and one worker's dressing scratch. A fifth of `no·nv³`, the unit the
//!   intermediates are counted in.
//! * One worker's packing row of the ladder is far below that there, so the
//!   ladder is also held alone against its scratch and one row per worker that
//!   may run, on a shape whose row is twice the slack.
//!
//! Keep this file to ONE test (see `counting`).

mod counting;

use counting::charged_run;
use ferric_cc::ccsd_closed_shell::{ccsd_closed_shell, LadderRoute};
use ferric_cc::eom_ccsd::{eom_ccsd_singlets, eom_memory_plan, EomCcsdConfig, EomShape};
use ferric_cc::CcConfig;
use ferric_core::memory::pool::reserve_global;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::worker_width::WorkerWidth;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::contract::ladder::{
    ri_ladder_undressed_into, ri_ladder_undressed_scratch_elems, ri_store_pack_elems,
};
use ferric_tensors::store::{PanelStore, StoragePolicy};
use ndarray::{ArrayD, IxDyn};

const SLACK: usize = 1 << 20;

/// A pool of `n` threads, all started. Build it before `charged_run`: the pool's
/// own bookkeeping is not the calculation's.
fn started_pool(n: usize) -> rayon::ThreadPool {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build();
    let pool = pool.unwrap();
    pool.broadcast(|_| ());
    pool
}

#[test]
fn eom_charge_covers_the_heap() {
    ladder_holds_one_packing_row_per_worker();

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
    let cc_cfg = CcConfig {
        frozen_core: 1,
        ..Default::default()
    };
    let cc = ccsd_closed_shell(&mol, &obs, &aux, op, &rhf, &cc_cfg).unwrap();

    let max_space = 24;
    let shape = EomShape {
        no: 4,
        nv: obs.nbasis() - 5,
        nbas: obs.nbasis(),
        naux: aux.nbasis(),
        n_roots: 1,
        max_space,
    };
    let peak = |route| eom_memory_plan(shape, route, usize::MAX).peak_bytes();
    let under_dense = peak(LadderRoute::Dense) - 1;
    let least = peak(LadderRoute::Ri { block: 1 });
    assert!(least < under_dense, "{least} B, dense {under_dense} B");

    let run = |policy, budget: usize, threads: usize| {
        let cfg = EomCcsdConfig {
            n_roots: 1,
            max_space: Some(max_space),
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        let what = format!("EOM-CCSD at {budget} B on {threads}");
        let pool = started_pool(threads);
        let (r, _) = charged_run(&what, policy, budget, SLACK, || {
            pool.install(|| eom_ccsd_singlets(&mol, &obs, &aux, op, &rhf, &cc, 1, &cfg))
        });
        let r = r.unwrap();
        assert!(
            matches!(r.ladder_route, LadderRoute::Ri { .. }),
            "{what}: {:?}",
            r.ladder_route
        );
        r.excitation_energies[0]
    };
    let want = run(StoragePolicy::Memory, under_dense, 1);
    for (policy, budget, threads) in [
        (StoragePolicy::Memory, under_dense, 4),
        (StoragePolicy::Disk, under_dense, 1),
        (StoragePolicy::Auto, least, 1),
        (StoragePolicy::Auto, least, 4),
    ] {
        let e = run(policy, budget, threads);
        assert!((e - want).abs() < 1e-7, "{policy:?}: {e} vs {want}");
    }
}

/// The ladder alone: its scratch without any packing row, plus one row for each
/// worker let in, covers the heap to half a row; without them it does not.
fn ladder_holds_one_packing_row_per_worker() {
    // Three occupied orbitals, not two: with one strict pair ndarray cannot hand
    // the one-column product to BLAS, and its fallback packs 12 kB per worker.
    let (no, nv, naux) = (3, 120, 20);
    let f = |x: usize| (x as f64 * 0.731).sin();
    let b = (0..naux * nv * nv).map(f).collect();
    let b = PanelStore::from_vec(naux, nv * nv, naux, "B_vv", b).unwrap();
    let tau = ArrayD::from_elem(IxDyn(&[no, no, nv, nv]), 0.5);
    let mut out = ArrayD::<f64>::zeros(tau.raw_dim());

    let row = nv * nv * 8;
    let packing = ri_store_pack_elems(nv, 1);
    let bare = (ri_ladder_undressed_scratch_elems(no, nv, 1) - packing) * 8;
    let jobs = packing / (nv * nv);
    // (threads, workers let in).
    for (threads, width) in [(1, 1), (4, 2), (4, 4)] {
        let workers = WorkerWidth {
            width,
            floor_bytes: 0,
            per_worker_bytes: row,
            budget_bytes: usize::MAX,
        };
        let what = format!("RI ladder on {width} of {threads}");
        let pool = started_pool(threads);
        // `install` builds a pool of its own when it narrows, and that is not in
        // the charge: rayon's bookkeeping, whose size follows its version. The
        // least of a few empty runs is taken off, so the correction can only be
        // too small.
        let empty = || {
            let idle = format!("empty pool, {width} of {threads}");
            let run = || pool.install(|| workers.install("test ladder", || ()).unwrap());
            charged_run(&idle, StoragePolicy::Memory, 1 << 30, row / 2, run).1
        };
        let own = (0..5).map(|_| empty()).min().unwrap();
        let slack = row / 2 + own;
        let (_, high) = charged_run(&what, StoragePolicy::Memory, 1 << 30, slack, || {
            pool.install(|| {
                let rows = workers.live_workers("test ladder", jobs) * row;
                let _charge = reserve_global("test ladder", bare + rows).unwrap();
                workers
                    .install("test ladder", || {
                        ri_ladder_undressed_into(&b, &tau, 1, &mut out)
                    })
                    .unwrap()
                    .unwrap();
            })
        });
        assert!(
            high - own > bare + row / 2,
            "vacuous: {what} held {high} B, {bare} B without packing rows"
        );
    }
}
