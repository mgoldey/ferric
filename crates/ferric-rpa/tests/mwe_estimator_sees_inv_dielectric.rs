//! The inverse-dielectric matrices a GW run keeps are charged at the tier they
//! are kept on: all `n_quad` of them in memory, two on scratch disk.
//!
//! An energy run drops every frequency as it is done, so there `n_quad` drives
//! wall time alone (`mwe_estimator_sees_grid.rs`). With
//! `PdepRpaConfig::need_inv_dielectric_freq` (every GW method) the run keeps
//! `W(iω_k)` for Σc. An estimate that leaves them out approves a job that is
//! then killed: 1.42 GB at the shape below.
//!
//! Beside them each running frequency holds the inverse it is about to store.
//! Its scaled projection is the panel already charged as frequency scratch, not
//! a second full-width copy.

use ferric_rpa::budget::{estimate_peak_bytes, PeakEstimateShape};
use ferric_tensors::store::Tier;

const F64: usize = 8;

/// Benzene-dimer/aug-cc-pVTZ, the shape `ferric_rpa::lib`'s own comment quotes
/// when it says the stack is "~1.85 GB at dimer/aTZ scale".
fn dimer_atz(n_quad: usize, inv_dielectric: Option<Tier>) -> PeakEstimateShape {
    PeakEstimateShape {
        // AO tensor not modelled by this case.
        nao: 0,
        naux: 2976,
        nocc: 42,
        nvir: 1470,
        n_quad,
        n_workers: 8,
        n_keep: 2976,
        grid: None,
        inv_dielectric,
    }
}

/// What keeping the matrices of `n_quad` nodes at `tier` adds.
fn charge(n_quad: usize, tier: Tier) -> usize {
    estimate_peak_bytes(dimer_atz(n_quad, Some(tier)))
        - estimate_peak_bytes(dimer_atz(n_quad, None))
}

/// One `(m, m)` matrix of the shape.
const MATRIX: usize = 2976 * 2976 * F64;

/// FAILS if an energy run is charged by its number of frequencies.
#[test]
fn an_energy_run_does_not_see_n_quad() {
    let base = estimate_peak_bytes(dimer_atz(1, None));
    for nq in [3usize, 7, 12, 20, 64] {
        assert_eq!(estimate_peak_bytes(dimer_atz(nq, None)), base, "{nq}");
    }
}

/// FAILS if a kept matrix, or a worker's inverse, is left out or counted twice,
/// or if a full-width projection per worker is charged again.
#[test]
fn in_memory_every_matrix_and_the_running_inverses_are_charged() {
    // Eight workers run at most eight frequencies at once.
    for (nq, running) in [(4, 4), (8, 8), (20, 8), (32, 8)] {
        assert_eq!(charge(nq, Tier::Memory), (nq + running) * MATRIX, "{nq}");
    }
}

/// FAILS if the charge on disk grows with the number of frequencies.
#[test]
fn on_disk_two_matrices_are_charged() {
    for nq in [20, 40, 80] {
        assert_eq!(charge(nq, Tier::Disk), (2 + 8) * MATRIX, "{nq}");
    }
}
