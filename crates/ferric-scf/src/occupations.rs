//! Which orbitals of an SCF result are occupied, and what a correlated method
//! may assume about them.
//!
//! Every correlated method reads the first `n_σ` columns of `C_σ` as the
//! occupied orbitals. The UHF and RHF exits return them in that order also when
//! the state is not aufbau (a maximum-overlap core hole), so an occupied
//! energy can lie above a virtual one.
//!
//! - [`require_occupied_first`]: each spin density is the projector on its
//!   first `n_σ` orbitals. Refuses fractional occupations.
//! - [`require_gap`]: the above, and every `ε_a − ε_i` is positive. For
//!   methods that expand or integrate `1/(ε_a − ε_i)` (Laplace, imaginary
//!   time and frequency, RPA, GW).
//! - [`check_perturbative_reference`]: the above without the gap, for MP2 and
//!   coupled cluster: the frozen core must be occupied, and small or negative
//!   denominators are reported.

use crate::result::{ScfResult, Spin};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::{s, Array2};

/// Largest `max|C_occ C_occᵀ − D|` accepted as "the first `n` orbitals are the
/// occupied ones": a converged density agrees with its own orbitals to the SCF
/// density threshold, and another occupation differs at O(1).
pub const OCCUPATION_DENSITY_TOL: f64 = 1e-4;

/// Smallest `|ε_a + ε_b − ε_i − ε_j|` (Ha) [`check_perturbative_reference`]
/// passes without a warning.
pub const SMALL_DENOMINATOR: f64 = 0.05;

/// `max|C_occ C_occᵀ − D|` with `C_occ` the first `nocc` columns of `c`.
pub fn occupied_density_deviation(c: &Array2<f64>, d: &Array2<f64>, nocc: usize) -> f64 {
    let occ = c.slice(s![.., ..nocc]);
    (occ.dot(&occ.t()) - d)
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
}

/// The highest occupied and the lowest virtual energy; `-inf` and `+inf` for an
/// empty space. The order of the energies is free.
pub fn frontier(eps_occ: &[f64], eps_vir: &[f64]) -> (f64, f64) {
    (
        eps_occ.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        eps_vir.iter().copied().fold(f64::INFINITY, f64::min),
    )
}
