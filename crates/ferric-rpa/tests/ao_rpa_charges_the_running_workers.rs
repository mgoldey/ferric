//! The frequency loop of the AO-basis dRPA charges the pool for every worker that
//! runs, not for the one its plan admits.
//!
//! FAILS without `WorkerWidth::charge_others`: the peak is then the same on one
//! thread and on three. ONE test: the pool is process-global.

use ferric_core::memory::pool::{install_global, MemoryPool};
use ferric_rpa::ao_rpa::ao_rpa_correlation_energy;
use ferric_testkit::pool::CleanSlot;
use ndarray::{Array2, Array3};

#[test]
fn the_frequency_loop_charges_every_running_worker() {
    let _slot = CleanSlot::acquire();
    let (naux, nbf, nocc) = (7, 6, 2);
    let eri3 = Array3::from_shape_fn((naux, nbf, nbf), |(p, m, n)| {
        0.05 + 0.02 * p as f64 - 0.01 * (m + n) as f64 + 0.003 * (m * n) as f64
    });
    let v = Array2::<f64>::eye(naux);
    let c = |cols: usize| {
        Array2::from_shape_fn((nbf, cols), |(m, i)| {
            0.2 + 0.05 * m as f64 - 0.03 * i as f64
        })
    };
    let (c_occ, c_vir) = (c(nocc), c(nbf - nocc));
    let (eps_occ, eps_vir) = ([-0.5, -0.3], [0.2, 0.6, 1.1, 1.8]);
    let (freqs, weights) = ([0.1, 0.3, 0.6, 1.0, 2.0], [0.2; 5]);
    let run = |threads: usize| {
        let ledger = MemoryPool::with_capacity_bytes(1 << 30);
        install_global(ledger.clone());
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let e = ferric_core::exec::in_pool(&workers, || {
            ao_rpa_correlation_energy(
                &eri3, &v, &c_occ, &c_vir, &eps_occ, &eps_vir, &freqs, &weights, 7, None,
            )
        })
        .unwrap()
        .0;
        assert_eq!(ledger.outstanding_bytes(), 0);
        (ledger.peak_bytes(), e)
    };
    let ((one, e1), (three, e3)) = (run(1), run(3));
    assert_eq!(e1.to_bits(), e3.to_bits());
    // A worker holds eps_mat and its eigenvectors.
    assert_eq!(three - one, 2 * (2 * naux * naux * 8));
}
