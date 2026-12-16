//! `AoIntegrals.grid_lr_coulomb(omega, h)`: the long-range (erf) part of the
//! whole neutral charge's electrostatics on one uniform grid, from
//! [`ferric_scf::grid_lr::GridLrCoulomb`].

use super::{checked_density, make_err};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

/// Long-range electrostatics builder from
/// `AoIntegrals.grid_lr_coulomb(omega, h)`: `build(D)` gives
/// `(M, E)` with `M = J^LR[D] + V_ne^LR` (= dE/dD) and `E` the long-range
/// electrostatic energy including `E_nn^LR`, all through the erf(omega r)/r
/// kernel, evaluated on a uniform grid of spacing `h`.
#[pyclass(frozen)]
#[pyo3(name = "GridLrCoulomb")]
pub(super) struct PyGridLrCoulomb {
    pub(super) inner: ferric_scf::grid_lr::GridLrCoulomb,
    /// The budget it was built under; every build reopens the pool scope with it.
    pub(super) memory_budget_gb: Option<f64>,
}

#[pymethods]
impl PyGridLrCoulomb {
    /// Number of AO basis functions.
    #[getter]
    fn nao(&self) -> usize {
        self.inner.nao()
    }
    /// The range-separation parameter omega (bohr^-1).
    #[getter]
    fn omega(&self) -> f64 {
        self.inner.omega()
    }
    /// The grid spacing h (bohr).
    #[getter]
    fn h(&self) -> f64 {
        self.inner.grid().h
    }
    /// The collocation threshold eps.
    #[getter]
    fn eps(&self) -> f64 {
        self.inner.eps()
    }
    /// The smoothing exponent beta = sqrt(2) (1 + sqrt(2)) omega^2.
    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta()
    }
    /// The residual kernel parameter wr, with 2/beta + 1/wr^2 = 1/omega^2.
    #[getter]
    fn wr(&self) -> f64 {
        self.inner.residual_omega()
    }
    /// Grid points per axis.
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        let [a, b, c] = self.inner.grid().n;
        (a, b, c)
    }
    /// Position of grid point (0, 0, 0), bohr.
    #[getter]
    fn origin(&self) -> (f64, f64, f64) {
        let [a, b, c] = self.inner.grid().origin;
        (a, b, c)
    }
    /// The zero-padded FFT shape (at least twice `shape` per axis).
    #[getter]
    fn padded_shape(&self) -> (usize, usize, usize) {
        let [a, b, c] = self.inner.padded_shape();
        (a, b, c)
    }
    /// Number of significant shell pairs collocated per pass.
    #[getter]
    fn n_pairs(&self) -> usize {
        self.inner.n_pairs()
    }
    /// Bytes held between builds (smoothed nuclei and transformed kernel).
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }
    /// `(M, E)` for a symmetric TOTAL AO density (nao, nao). The build's
    /// scratch is admitted against the set-up's `memory_budget_gb` and the
    /// process memory pool first (`MemoryBudgetError` when it does not fit).
    fn build<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
        let d = checked_density(density, self.inner.nao())?;
        let _pool = crate::memory_scope::enter(self.memory_budget_gb);
        let b = &self.inner;
        let out = py.allow_threads(|| b.build(&d)).map_err(make_err)?;
        Ok((PyArray2::from_owned_array(py, out.matrix), out.energy))
    }
    fn __repr__(&self) -> String {
        let [a, b, c] = self.inner.grid().n;
        format!(
            "GridLrCoulomb(nao={}, omega={}, h={}, shape=({a}, {b}, {c}))",
            self.inner.nao(),
            self.inner.omega(),
            self.inner.grid().h
        )
    }
}
