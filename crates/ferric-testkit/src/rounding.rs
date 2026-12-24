//! How far two evaluations of one summed energy may differ by rounding alone.
//!
//! A test that compares two energies which are the same number up to the
//! convergence of an iteration (a loose and a tight SCF, two orderings of a
//! sum) cannot ask for less than the rounding of the sums that form the
//! energy. A fixed limit such as `1.0e-13` Ha is a measurement from one set of
//! molecules and one machine; it fails when a molecule has a larger energy.
//! This gives the limit as a function of the energy and the number of terms.
//!
//! # Derivation
//!
//! A recursive sum `s = x_1 + ... + x_n` in IEEE double precision, with unit
//! roundoff `u = 2^-53`, has the worst-case error `(n-1) u Σ|x_i|`. The
//! rounding errors of the `n-1` additions are not aligned, and for random
//! signs the error is bounded, with probability at least `1 - 2 exp(-λ²/2)`,
//! by `λ √n u Σ|x_i|` (Higham and Mary, SIAM J. Sci. Comput. 41, A2815, 2019,
//! Theorem 3.1). With `λ = 4` the chance of exceeding it in one sum is below
//! `7e-4`; the six systems of a test file make fewer than 20 such sums.
//!
//! * `Σ|x_i|` is taken as the energy's own magnitude `|E|`. The energy is the
//!   contraction `Σ_{μν} P_{μν} (h + F/2)_{μν}`; by the virial theorem its
//!   parts are the kinetic energy `T = -E` and the potential energy `V = 2E`,
//!   so `|E|` is the scale of its terms to within a factor of 3. The factor is
//!   not applied: the terms of the contraction are not all of one size, and
//!   `|E|` is the one number every test already holds.
//! * `n` is the number of terms of that contraction: the number of AO pairs,
//!   `nbf²` for one spin density, `2 nbf²` for two.
//! * Two evaluations differ by the errors of both: `√2` times one.
//!
//! The allowance is then `4 √2 u √n |E|`. For water in cc-pVDZ (24 functions,
//! `|E| = 76.4`) it is `1.15e-12` Ha; for methane in def2-SVP (34 functions,
//! `|E| = 40.2`) `8.6e-13` Ha. It is not adjusted to any measurement: the same
//! formula applies to every molecule.

/// The unit roundoff of IEEE double precision, `2^-53`.
pub const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// The confidence factor `λ` of the probabilistic bound (module docs).
pub const LAMBDA: f64 = 4.0;

/// The largest difference two evaluations of an energy `energy`, each the sum
/// of `n_terms` terms, may show from rounding alone (module docs).
pub fn summed_energy_rounding_allowance(energy: f64, n_terms: usize) -> f64 {
    LAMBDA * std::f64::consts::SQRT_2 * UNIT_ROUNDOFF * (n_terms as f64).sqrt() * energy.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worked_values_of_the_module_docs() {
        let water = summed_energy_rounding_allowance(-76.4, 24 * 24);
        assert!((water - 1.15e-12).abs() < 0.01e-12, "{water:e}");
        let methane = summed_energy_rounding_allowance(-40.2, 34 * 34);
        assert!((methane - 8.6e-13).abs() < 0.1e-13, "{methane:e}");
    }

    #[test]
    fn it_grows_with_the_energy_and_the_root_of_the_terms() {
        let a = summed_energy_rounding_allowance(-10.0, 100);
        assert_eq!(summed_energy_rounding_allowance(10.0, 100), a);
        assert!((summed_energy_rounding_allowance(-20.0, 100) / a - 2.0).abs() < 1e-12);
        assert!((summed_energy_rounding_allowance(-10.0, 400) / a - 2.0).abs() < 1e-12);
    }
}
