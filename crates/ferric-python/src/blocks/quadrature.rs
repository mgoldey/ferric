//! The imaginary-frequency rule of the RPA correlation energies
//! ([`ferric_rpa::quadrature::EllipticRule`]) for numpy prototypes.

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

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(elliptic_quadrature, m)?)
}
