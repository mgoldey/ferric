//! Quadratures for numpy prototypes: the imaginary-frequency rule of the RPA
//! correlation energies ([`ferric_rpa::quadrature::EllipticRule`]),
//! Gauss-Legendre points ([`mod@ferric_quadrature::gauss_legendre`]) and their
//! map to `[0, inf)`.

use crate::errors::input_err;
use ferric_rpa::quadrature::EllipticRule;
use pyo3::prelude::*;

/// `(points, weights, error_bound)` of the `n_quad`-point rule with
/// `∫₀^∞ f(ω) dω ≈ Σ_k weights[k] f(points[k])` for sums of `e/(ω² + e²)`,
/// every `e` in `[emin, emax]`; `error_bound` bounds the relative error of
/// each term.
#[pyfunction]
pub(super) fn elliptic_quadrature(
    n_quad: usize,
    emin: f64,
    emax: f64,
) -> PyResult<(Vec<f64>, Vec<f64>, f64)> {
    EllipticRule::new(n_quad, emin, emax)
        .map(|r| (r.nodes, r.weights, r.error_bound))
        .map_err(|e| crate::errors::input_err(e.to_string()))
}

/// `(points, weights)` of the `n`-point Gauss-Legendre rule on `[-1, 1]`, points
/// ascending.
#[pyfunction]
fn gauss_legendre(n: usize) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(input_err("gauss_legendre: n must be at least 1"));
    }
    Ok(ferric_quadrature::gauss_legendre(n))
}

/// `(points, weights)` of the same rule moved to `[0, inf)` by
/// `w = u0 (1 + x)/(1 - x)`: the `"gauss-legendre"` frequency grid.
#[pyfunction]
#[pyo3(signature = (n, u0=0.5))]
fn gauss_legendre_frequency(n: usize, u0: f64) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if n == 0 || !(u0 > 0.0 && u0.is_finite()) {
        return Err(input_err(format!(
            "gauss_legendre_frequency: n must be at least 1 and u0 positive, got {n} and {u0}"
        )));
    }
    Ok(ferric_quadrature::frequency::gauss_legendre_nodes(n, u0))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(elliptic_quadrature, m)?)
}

/// The Gauss-Legendre rules.
pub(super) fn register_gauss_legendre(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gauss_legendre, m)?)?;
    m.add_function(wrap_pyfunction!(gauss_legendre_frequency, m)?)
}
