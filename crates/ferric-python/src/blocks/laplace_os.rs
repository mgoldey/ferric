//! The pieces of Laplace opposite-spin MP2 ([`ferric_mp2::laplace_os`]) for
//! numpy prototypes: `laplace_opposite_spin_range` (the denominators of one or
//! two spins), `laplace_quadrature` (the tabulated minimax rule on a range) and
//! `laplace_opposite_spin_energy` (the energy from fitted factors held as
//! occupied panels at any height and storage tier).

use super::make_err;
use super::ov_pair::{checked, occupied_panels};
use super::store::parse_tier;
use ferric_mp2::laplace_os::{self, LaplaceQuadrature};
use ferric_tensors::store::Residency;
use ndarray::Array2;
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;

/// The smallest and largest `ε_a + ε_b − ε_i − ε_j` with `(i, a)` of the first
/// and `(j, b)` of the last entry of `spins`, a list of one (closed shell) or
/// two `(eps_occ, eps_vir)` pairs: the sums over the two spins of their
/// smallest and largest excitation energies.
#[pyfunction]
pub(super) fn laplace_opposite_spin_range(
    spins: Vec<(Vec<f64>, Vec<f64>)>,
) -> PyResult<(f64, f64)> {
    let views: Vec<(&[f64], &[f64])> = spins
        .iter()
        .map(|(o, v)| (o.as_slice(), v.as_slice()))
        .collect();
    laplace_os::opposite_spin_range(&views).map_err(|e| crate::errors::input_err(e.to_string()))
}

/// `(points, weights)` of the tabulated minimax rule
/// `1/x ≈ Σ_k w_k exp(-t_k x)` on `[ymin, ymax]`; `n_quad` is 3, 5 or 7.
#[pyfunction]
pub(super) fn laplace_quadrature(
    n_quad: usize,
    ymin: f64,
    ymax: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if !(ymin > 0.0 && ymax >= ymin && ymax.is_finite()) {
        return Err(crate::errors::input_err(format!(
            "laplace_quadrature: need 0 < ymin <= ymax, got [{ymin}, {ymax}]"
        )));
    }
    LaplaceQuadrature::new(n_quad, ymin, ymax)
        .map(|q| (q.points, q.weights))
        .map_err(|e| crate::errors::input_err(e.to_string()))
}

/// `E_OS = -Σ_k w_k Σ_PQ J^first_PQ(t_k) J^last_PQ(t_k)`, unscaled, with
/// `J_PQ(t) = Σ_ia b[P,ia] b[Q,ia] exp(-t (ε_a - ε_i))`. `spins` is a list of
/// one (closed shell) or two `(b, eps_occ, eps_vir)`, `b` aux-major
/// `(naux, nocc·nvir)` (as `AoIntegrals.df_mo`). `panel_rows` occupied orbitals
/// per panel (default: all), `storage` "memory", "disk" or "recompute", `wave`
/// points per read of the factors. The tier and the wave change no bit.
#[pyfunction]
#[pyo3(signature = (spins, points, weights, panel_rows=None, storage="memory", wave=1))]
pub(super) fn laplace_opposite_spin_energy(
    py: Python<'_>,
    spins: Vec<(PyReadonlyArray2<'_, f64>, Vec<f64>, Vec<f64>)>,
    points: Vec<f64>,
    weights: Vec<f64>,
    panel_rows: Option<usize>,
    storage: &str,
    wave: usize,
) -> PyResult<f64> {
    let tier = parse_tier(storage)?;
    if spins.is_empty() || spins.len() > 2 || points.len() != weights.len() {
        return Err(crate::errors::input_err(format!(
            "laplace_opposite_spin_energy: {} spins (one or two), {} points, {} weights",
            spins.len(),
            points.len(),
            weights.len()
        )));
    }
    let mut owned: Vec<(Array2<f64>, Vec<f64>, Vec<f64>)> = Vec::with_capacity(spins.len());
    for (b, occ, vir) in spins {
        let b = b.as_array().as_standard_layout().into_owned();
        checked(&b, vir.len(), "b")?;
        if b.ncols() != occ.len() * vir.len() || owned.iter().any(|o| o.0.nrows() != b.nrows()) {
            return Err(crate::errors::input_err(format!(
                "laplace_opposite_spin_energy: b is {:?} for {} occupied and {} virtual \
                 orbitals (every b needs the same number of rows)",
                b.dim(),
                occ.len(),
                vir.len()
            )));
        }
        owned.push((b, occ, vir));
    }
    py.allow_threads(|| {
        let mut factors = Vec::with_capacity(owned.len());
        for (b, occ, vir) in &owned {
            let residency = Residency {
                tier,
                panel_rows: panel_rows.unwrap_or(occ.len()).max(1),
            };
            factors.push(occupied_panels(b, vir.len(), &residency)?);
        }
        let eps: Vec<(&[f64], &[f64])> = owned
            .iter()
            .map(|(_, o, v)| (o.as_slice(), v.as_slice()))
            .collect();
        laplace_os::opposite_spin_energy(&mut factors, &eps, &points, &weights, wave)
    })
    .map_err(make_err)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(laplace_opposite_spin_range, m)?)?;
    m.add_function(wrap_pyfunction!(laplace_quadrature, m)?)?;
    m.add_function(wrap_pyfunction!(laplace_opposite_spin_energy, m)?)
}
