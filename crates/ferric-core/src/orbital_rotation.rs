//! The Cayley orbital rotation, `C ← C U(κ)`: the one definition every
//! second-order SCF step, finite-difference response and orbital-optimized
//! method calls.
//!
//! ```text
//!   U(κ) = (I − κ/2)⁻¹ (I + κ/2)       κᵀ = −κ
//! ```
//!
//! `U` is orthogonal for every antisymmetric κ, `U(−κ) = U(κ)ᵀ`, and
//! `U(κ) = exp(κ) + κ³/12 + O(κ⁴)`. The sign goes with a gradient
//! `g = +∂E/∂κ`: to first order `C U = C (I + κ)`.
//!
//! # How it is computed
//!
//! `I + κ/2 = (I − κ/2) + κ`, so `U = I + X` with `(I − κ/2) X = κ`: one LU
//! factorization and one solve for all columns. `X` is of the size of κ, and so
//! is its error, so for the steps of an orbital optimization only the rounding
//! of the final sum is left: 6e-17 for `|κ| <= 0.1` and 40 orbitals, against
//! 4e-16 to 8e-16 from `(I − κ/2)⁻¹ (I + κ/2)` solved as written, from the
//! product with the inverse, or from `2 (I − κ/2)⁻¹ − I`. The three agree with
//! it to 3e-15 up to `|κ| = 10`. `I − κ/2` is never singular: its eigenvalues
//! have real part 1.

use crate::blas_threads::{opt_in_blas_threads, with_blas_threads};
use crate::error::FerricError;
use ndarray::{Array2, ShapeBuilder};
use std::os::raw::c_int;

/// `U(κ) = (I − κ/2)⁻¹ (I + κ/2)` for an antisymmetric `kappa` (module doc).
///
/// The solve runs at the opt-in BLAS thread count, so a calling thread needs
/// the stack that [`crate::blas_threads::init_threading`] sets for threads
/// spawned after it (the contract of every `with_blas_threads` site).
///
/// # Errors
/// [`FerricError::Lapack`] if `kappa` is not square or the solve fails. That
/// `kappa` is antisymmetric is the caller's contract.
pub fn cayley_rotation(kappa: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let (n, ncols) = kappa.dim();
    if n != ncols {
        return Err(FerricError::Lapack(format!(
            "Cayley rotation: kappa must be square, got {n}x{ncols}"
        )));
    }
    if n == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    // Column-major, as LAPACK reads them.
    let mut a = Array2::from_shape_fn((n, n).f(), |(i, j)| {
        f64::from(u8::from(i == j)) - 0.5 * kappa[(i, j)]
    });
    let mut x = Array2::from_shape_fn((n, n).f(), |ij| kappa[ij]);
    let n_i = n as c_int;
    let mut ipiv: Vec<c_int> = vec![0; n];
    let mut info: c_int = 0;
    with_blas_threads(opt_in_blas_threads(), || {
        // SAFETY: `a` and `x` own n·n contiguous column-major doubles, `ipiv`
        // holds n pivots, and every dimension passed is n.
        unsafe {
            lapack_sys::dgesv_(
                &n_i,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                ipiv.as_mut_ptr(),
                x.as_mut_ptr(),
                &n_i,
                &mut info,
            );
        }
    });
    if info != 0 {
        return Err(FerricError::Lapack(format!(
            "Cayley rotation: dgesv_ failed (info = {info})"
        )));
    }
    let mut u = x.as_standard_layout().into_owned();
    for d in u.diag_mut() {
        *d += 1.0;
    }
    Ok(u)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dense antisymmetric matrix with entries in `(-size, size)` (LCG).
    fn antisymmetric(n: usize, size: f64, mut seed: u64) -> Array2<f64> {
        let mut k = Array2::zeros((n, n));
        for i in 0..n {
            for j in 0..i {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = size * ((seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0);
                k[(i, j)] = v;
                k[(j, i)] = -v;
            }
        }
        k
    }

    fn largest(a: &Array2<f64>) -> f64 {
        a.iter().fold(0.0, |m, x| x.abs().max(m))
    }

    fn norm(a: &Array2<f64>) -> f64 {
        a.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// `I + Σ_{k>=1} c_k κ^k`, smallest terms first.
    fn series(kappa: &Array2<f64>, coefficients: &[f64]) -> Array2<f64> {
        let n = kappa.nrows();
        let mut powers = vec![kappa.clone()];
        for _ in 1..coefficients.len() {
            powers.push(powers[powers.len() - 1].dot(kappa));
        }
        let mut sum = Array2::zeros((n, n));
        for (p, &c) in powers.iter().zip(coefficients).rev() {
            sum.scaled_add(c, p);
        }
        sum + Array2::<f64>::eye(n)
    }

    /// `UᵀU = I`, the definition `(I − κ/2) U = I + κ/2`, and `U(−κ) = Uᵀ`.
    #[test]
    fn orthogonal_and_its_own_definition_at_any_size() {
        for (n, size) in [(1, 0.7), (2, 0.5), (7, 1.3), (40, 0.4), (97, 2.0)] {
            let k = antisymmetric(n, size, 11 + n as u64);
            let one = Array2::<f64>::eye(n);
            let u = cayley_rotation(&k).unwrap();
            let off = largest(&(u.t().dot(&u) - &one));
            assert!(off < 1e-13, "n = {n}: UᵀU − I = {off:e}");
            let left = (&one - &(0.5 * &k)).dot(&u);
            let off = largest(&(left - &one - &(0.5 * &k)));
            assert!(off < 1e-13 * (1.0 + n as f64 * size), "n = {n}: {off:e}");
            let back = cayley_rotation(&(-&k)).unwrap();
            let off = largest(&(back - u.t()));
            assert!(off < 1e-13, "n = {n}: U(−κ) − Uᵀ = {off:e}");
        }
    }

    /// `U − exp(κ) = κ³/12` to leading order: what is left is `κ⁴/12`, so it
    /// falls with the step relative to `κ³/12`. The reversed form, or a map that
    /// is right only to first order, misses it by orders of magnitude.
    #[test]
    fn agrees_with_the_exponential_through_second_order() {
        let mut factorial = 1.0;
        let exp: Vec<f64> = (1..=16)
            .map(|k| {
                factorial *= k as f64;
                1.0 / factorial
            })
            .collect();
        let k0 = antisymmetric(6, 1.0, 5);
        let k0 = &k0 / norm(&k0);
        for (t, bar) in [(0.2, 0.2), (0.05, 0.05)] {
            let k = t * &k0;
            let miss = cayley_rotation(&k).unwrap() - series(&k, &exp);
            let cubic = k.dot(&k).dot(&k) / 12.0;
            let off = norm(&(&miss - &cubic)) / norm(&cubic);
            assert!(off < bar, "t = {t}: off κ³/12 by {off:e} of it");
        }
    }

    /// At the step sizes of an orbital optimization `U` is the rounded exact
    /// value: against `I + κ + κ²/2 + κ³/4 + …`, summed from its small end.
    /// `2 (I − κ/2)⁻¹ − I` is off by 6e-16, `(I − κ/2)⁻¹ (I + κ/2)` by 3e-16.
    #[test]
    fn small_rotations_carry_only_the_last_rounding() {
        let cayley: Vec<f64> = (0..12).map(|k| 0.5f64.powi(k)).collect();
        for size in [1e-6, 1e-3] {
            let k = antisymmetric(40, size, 3);
            let u = cayley_rotation(&k).unwrap();
            let off = largest(&(u - series(&k, &cayley)));
            assert!(off <= 1.2e-16, "|κ| = {size}: {off:e}");
        }
    }

    #[test]
    fn empty_and_zero_and_rectangular() {
        assert_eq!(
            cayley_rotation(&Array2::zeros((0, 0))).unwrap().dim(),
            (0, 0)
        );
        let u = cayley_rotation(&Array2::zeros((5, 5))).unwrap();
        assert_eq!(u, Array2::<f64>::eye(5));
        assert!(cayley_rotation(&Array2::zeros((2, 3))).is_err());
    }
}
