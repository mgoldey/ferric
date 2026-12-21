//! Shared by tests that compare two separately converged open-shell SCFs: a
//! check that the reference system has ONE stationary point reachable from
//! nearby starts.
//!
//! Why: a radical whose ground state is degenerate by symmetry (OH ²Π, an
//! open-p atom) can put its hole in any orientation. Hartree-Fock gives every
//! orientation the same energy; Kohn-Sham's integration grid does not (about
//! 3e-6 Ha apart on the default grid), and a 1e-14 change in the guess picks
//! among them (fix-roksfix, perf-2026-12-05). Two KS runs that differ in
//! anything (solver, code route, guess) can then land on different
//! orientations, and a tolerance tighter than that spread measures the guess,
//! not the code. A test that asserts such agreement runs this guard on the
//! same system and configuration first.

use ndarray::Array2;

/// `d0` plus a symmetric pseudo-random perturbation of elementwise size
/// `amp` (entries uniform in `[-amp/2, amp/2)`), deterministic in `seed`.
pub fn perturbed(d0: &Array2<f64>, seed: u64, amp: f64) -> Array2<f64> {
    let n = d0.nrows();
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut p = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            p[(i, j)] = v;
            p[(j, i)] = v;
        }
    }
    d0 + &(p * amp)
}

/// Runs `solve` from `d0` and from three 1e-6 perturbations of it and
/// requires one energy to `bar`.
pub fn assert_guess_insensitive(
    label: &str,
    d0: &Array2<f64>,
    bar: f64,
    mut solve: impl FnMut(Array2<f64>) -> f64,
) {
    let energies: Vec<f64> = (0u64..4)
        .map(|seed| solve(perturbed(d0, seed, if seed == 0 { 0.0 } else { 1e-6 })))
        .collect();
    let lo = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
        "{label}: guess-perturbed energies {energies:?} (spread {:.2e})",
        hi - lo
    );
    assert!(
        hi - lo <= bar,
        "{label}: the reference depends on the guess: energies {energies:?} (spread {:e} > {bar:e})",
        hi - lo
    );
}
