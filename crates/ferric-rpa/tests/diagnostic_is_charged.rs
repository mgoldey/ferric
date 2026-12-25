//! The full-basis dRPA diagnostic (`run_diagnostics`) holds one scaled copy of
//! `B(P|ia)` and a dielectric matrix per frequency in flight. Its width came
//! from the whole budget and nothing was charged, so it ran every frequency at
//! once beside planes that had already filled the pool. It must run no more
//! than the pool has room for, charge those, give them back, and return the
//! same bits. One test, because the pool is process-global.
//!
//! Planted mistakes: cap the workers by the budget only, and the pool's peak
//! is one frequency or none (the wide request does not fit); drop the charge,
//! and the peak stays at what was held before.

use ferric_core::memory::pool::{self, MemoryPool};
use ferric_rpa::diagnostics::ri_drpa_energy;
use ndarray::Array2;

#[test]
fn the_diagnostic_runs_what_the_pool_has_room_for() {
    let (naux, nocc, nvir, nodes) = (24, 3, 10, 8);
    let nov = nocc * nvir;
    let b_ov = Array2::from_shape_fn((naux, nov), |(p, q)| 0.1 * ((p * 7 + q * 13) as f64).sin());
    let eps_occ = [-1.0, -0.7, -0.5];
    let eps_vir: Vec<f64> = (0..nvir).map(|a| 0.2 + 0.3 * a as f64).collect();
    let freqs: Vec<f64> = (0..nodes).map(|k| 0.1 + 0.4 * k as f64).collect();
    let weights = vec![0.4; nodes];
    let run = || {
        let budget = Some(1 << 30);
        ri_drpa_energy(&b_ov, &eps_occ, &eps_vir, &freqs, &weights, budget).unwrap()
    };
    let free = run();
    assert!(free < -1e-3, "a vacuous energy: {free}");

    let worker = 8 * (naux * nov + 4 * naux * naux);
    let held = 1 << 20;
    // Room for each count of workers, and for less than one.
    for (room, workers) in [(worker / 2, 0), (worker, 1), (3 * worker + 8, 3)] {
        let ledger = MemoryPool::with_capacity_bytes(held + room);
        pool::install_global(ledger.clone());
        let beside = pool::reserve_global("planes held by the run", held).unwrap();
        let energy = run();
        let (peak, now) = (ledger.peak_bytes(), ledger.outstanding_bytes());
        drop(beside);
        pool::clear_global();
        assert_eq!(peak - held, workers * worker, "room for {room} B");
        assert_eq!(now, held, "the charge outlives the pass");
        assert_eq!(energy.to_bits(), free.to_bits());
    }
}
