//! Second-order Magnus propagation with a self-consistent midpoint.
//!
//! The occupied orbitals are expanded in an S-orthonormal basis `X`,
//! `c(t) = X C(t)`, `D = 2 X C C† Xᵀ`, and one step is
//!
//! ```text
//! C(t+dt) = exp(-i F' dt) C(t),   F' = Xᵀ F[D_mid, t + dt/2] X,
//! D_mid from exp(-i F' dt/2) C(t).
//! ```
//!
//! `F'` is solved for self-consistently, which makes the step time reversible.

use ferric_core::FerricError;
use ndarray::{Array2, ShapeBuilder};
use ndarray_linalg::{Eigh, UPLO};
use num_complex::Complex64;

use crate::hamiltonian::{Evaluation, Hamiltonian};

/// `exp(-i f dt) c` for Hermitian `f`.
///
/// # Errors
///
/// The eigendecomposition fails.
pub fn propagator_apply(
    f: &Array2<Complex64>,
    dt: f64,
    c: &Array2<Complex64>,
) -> Result<Array2<Complex64>, FerricError> {
    // Column-major copy: with the row-major layout ndarray-linalg 0.18 returns
    // the eigenvectors of conj(f) (test below).
    let f = Array2::from_shape_fn(f.dim().f(), |ij| f[ij]);
    let (w, v) = f
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::Lapack(format!("rt: eigendecomposition of F: {e}")))?;
    let mut t = v.t().mapv(|z| z.conj()).dot(c);
    for (mut row, &e) in t.rows_mut().into_iter().zip(w.iter()) {
        let phase = Complex64::new(0.0, -e * dt).exp();
        row.mapv_inplace(|z| z * phase);
    }
    Ok(v.dot(&t))
}

/// What one accepted step cost.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    /// Fock builds of the midpoint iteration.
    pub midpoint_builds: usize,
}

/// The state of a propagation.
#[derive(Debug, Clone)]
pub struct Propagator {
    /// S-orthonormal AO basis, `nbf × nmo`.
    x: Array2<f64>,
    /// Occupied orbitals in that basis, `nmo × nocc`.
    c: Array2<Complex64>,
    time: f64,
    /// Midpoint `F'` of the last step and the one before: the starting guess.
    history: Vec<Array2<Complex64>>,
    /// Convergence threshold on `max |ΔF'|`.
    pub tol: f64,
    /// Fock builds allowed per midpoint.
    pub max_iter: usize,
}

impl Propagator {
    /// Start at `time` from orbitals `c` (in the basis `x`).
    #[must_use]
    pub fn new(x: Array2<f64>, c: Array2<Complex64>, time: f64) -> Self {
        Self {
            x,
            c,
            time,
            history: Vec::new(),
            tol: 1e-9,
            max_iter: 50,
        }
    }

    /// Current time.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Current orbitals in the orthonormal basis.
    #[must_use]
    pub fn orbitals(&self) -> &Array2<Complex64> {
        &self.c
    }

    /// Replace the orbitals (the delta kick).
    pub fn set_orbitals(&mut self, c: Array2<Complex64>) {
        self.c = c;
        self.history.clear();
    }

    /// The real and imaginary parts `(R, Q)` of the AO density of orbitals `c`.
    fn density_of(&self, c: &Array2<Complex64>) -> (Array2<f64>, Array2<f64>) {
        let zr = self.x.dot(&c.mapv(|z| z.re));
        let zi = self.x.dot(&c.mapv(|z| z.im));
        let re = 2.0 * (zr.dot(&zr.t()) + zi.dot(&zi.t()));
        let cross = zi.dot(&zr.t());
        let im = 2.0 * (&cross - &cross.t());
        (re, im)
    }

    /// The real and imaginary parts of the current AO density.
    #[must_use]
    pub fn density(&self) -> (Array2<f64>, Array2<f64>) {
        self.density_of(&self.c)
    }

    /// `Xᵀ A X` of a complex AO matrix.
    #[must_use]
    pub fn to_orthonormal(&self, a: &Array2<Complex64>) -> Array2<Complex64> {
        let re = self.x.t().dot(&a.mapv(|z| z.re)).dot(&self.x);
        let im = self.x.t().dot(&a.mapv(|z| z.im)).dot(&self.x);
        Array2::from_shape_fn(re.dim(), |ij| Complex64::new(re[ij], im[ij]))
    }

    /// The Hamiltonian at the current density and time.
    ///
    /// # Errors
    ///
    /// The Hamiltonian's.
    pub fn evaluate(&self, h: &mut dyn Hamiltonian) -> Result<Evaluation, FerricError> {
        let (re, im) = self.density();
        h.evaluate(&re, &im, self.time)
    }

    /// Advance by `dt` (negative runs time backwards).
    ///
    /// # Errors
    ///
    /// The Hamiltonian's, or the midpoint does not converge in `max_iter`
    /// builds; the state is then unchanged.
    pub fn step(&mut self, h: &mut dyn Hamiltonian, dt: f64) -> Result<Step, FerricError> {
        let mid = self.time + 0.5 * dt;
        let mut f = match self.history.as_slice() {
            [] => self.to_orthonormal(&self.evaluate(h)?.fock),
            [last] => last.clone(),
            [.., before, last] => last * Complex64::from(2.0) - before,
        };
        let mut error = f64::INFINITY;
        for builds in 1..=self.max_iter {
            let c_mid = propagator_apply(&f, 0.5 * dt, &self.c)?;
            let (re, im) = self.density_of(&c_mid);
            let new = self.to_orthonormal(&h.evaluate(&re, &im, mid)?.fock);
            error = (&new - &f).iter().fold(0.0, |m, z| m.max(z.norm()));
            f = new;
            if error < self.tol {
                self.c = propagator_apply(&f, dt, &self.c)?;
                self.time += dt;
                if self.history.len() == 2 {
                    self.history.remove(0);
                }
                self.history.push(f);
                return Ok(Step {
                    midpoint_builds: builds,
                });
            }
        }
        Err(FerricError::General(format!(
            "rt: the midpoint of the step at t = {} did not converge in {} Fock builds \
             (max |dF| = {error:.2e}, tolerance {:.1e}); use a smaller dt",
            self.time, self.max_iter, self.tol
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `exp(-i f dt)` against its Taylor series, for a Hermitian matrix with
    /// an imaginary part (a conjugated eigenvector set would fail here).
    #[test]
    fn propagator_apply_matches_the_series() {
        let n = 5;
        let f = Array2::from_shape_fn((n, n), |(i, j)| {
            let (i, j) = (i as f64, j as f64);
            Complex64::new(
                (i + j + 1.0).recip() + if i == j { i } else { 0.0 },
                0.3 * (i - j),
            )
        });
        let c = Array2::from_shape_fn((n, 2), |(i, j)| {
            Complex64::new(if i == j { 1.0 } else { 0.1 }, 0.05 * i as f64)
        });
        let dt = 0.37;
        let got = propagator_apply(&f, dt, &c).unwrap();
        let mut term = c.clone();
        let mut sum = c.clone();
        for k in 1..60 {
            term = f.dot(&term) * Complex64::new(0.0, -dt / k as f64);
            sum += &term;
        }
        let err = (&got - &sum).iter().fold(0.0_f64, |m, z| m.max(z.norm()));
        assert!(err < 1e-12, "max error {err:e}");
    }
}
