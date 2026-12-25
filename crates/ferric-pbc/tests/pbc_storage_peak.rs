//! What a Gamma RS-GDF fit holds at its least budget, counted by the
//! allocator. One test: the count is process-wide.

mod common;

use common::*;
use ferric_core::basis;
use ferric_pbc::hcore::{periodic_hcore, PeriodicHcoreConfig};
use ferric_pbc::rsgdf::{RsGdf, RsGdfConfig};
use ferric_scf::fock::{JBuilder, KBuilder};
use ferric_testkit::heap::{peak_of, Counting};
use ferric_testkit::tiers::{placed_under, policy_lock, StoragePolicy};
use ndarray::Array2;

#[global_allocator]
static HEAP: Counting = Counting;

/// A fit whose budget is a byte short of `B` and `J3` in memory, and a J and K
/// build on it, hold no more than that budget and what no plan counts: shell
/// tables, image lists and an engine per thread. MEASURED: 9 to 34 kB over the
/// budget; the limit is an eighth of `B`, 162 kB. Fails when `B` or all of `J3`
/// is allocated beside the plan (1296 kB each).
#[test]
fn a_fit_off_memory_stays_within_its_budget() {
    let at = [
        [0.3, 0.2, 0.1],
        [1.7, 0.4, 0.2],
        [4.1, 3.9, 0.5],
        [4.3, 5.2, 0.9],
        [0.9, 4.4, 4.6],
        [1.2, 4.7, 5.9],
    ];
    let cell = ferric_pbc::lattice::Cell::new(hydrogens(&at), cubic(8.0)).unwrap();
    let prep = prep_for(&cell, &basis::bundled("cc-pvdz").unwrap());
    let aux = prep_for(&cell, &basis::bundled("cc-pvtz-rifit").unwrap());
    let hc = periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(0.8)).unwrap();
    let n = prep.nbasis();
    let d = Array2::from_shape_fn((n, n), |(i, j)| 1.0 / (1.0 + (i + j) as f64));
    let run = |budget: usize| {
        let cfg = RsGdfConfig {
            omega: 0.8,
            budget_bytes: Some(budget),
            ..RsGdfConfig::default()
        };
        let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &cfg).unwrap();
        let mut m = Array2::zeros((n, n));
        gdf.j_builder().build(&d, &mut m).unwrap();
        gdf.k_builder().build(&d, &mut m).unwrap();
        gdf.stats().resident_bytes
    };
    let beside = aux.nbasis() * n * n;
    let _g = policy_lock();
    on_threads(2, || {
        let (held, _) = placed_under(StoragePolicy::Memory, || run(1 << 30));
        for p in [StoragePolicy::Disk, StoragePolicy::Recompute] {
            let ((peak, _), placed) = placed_under(p, || peak_of(|| run(held - 1)));
            assert!(!placed.is_empty(), "{p:?}: B stayed in memory");
            assert!(
                peak < held + beside,
                "{p:?}: {peak} bytes held, budget {held}"
            );
        }
    });
}
