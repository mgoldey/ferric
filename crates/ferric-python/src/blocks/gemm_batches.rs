//! The shared large-GEMM pieces of the RPA/GW frequency loops, for
//! prototyping:
//!
//! * `syrk_upper_accumulate(a, c, beta)`: `C ← beta·C + A Aᵀ` on the upper
//!   triangle, the tiled SYRK every dielectric build runs
//!   (`ferric_rpa::sternheimer::syrk_upper_accumulate`; fixed 256-row tiles
//!   above 256 rows, bitwise the one-call dsyrk at every thread count).
//! * `gw_screened_elements_rows(rows, m_proj, w_tilde)`: the GW screened
//!   elements `w[n,k] = Σ_αβ M[α,row,n] W̃_k[α,β] M[β,row,n]` of several
//!   states in one GEMM per frequency
//!   (`ferric_gw::sigma::screened_elements_rows`).
//! * `block_grid(n, block)`: the fixed blocks a budget-sized product runs on
//!   (`ferric_tensors::grid::Grid`).

use numpy::{PyArray2, PyReadonlyArray2, PyReadonlyArray3, ToPyArray};
use pyo3::prelude::*;

/// `beta·c + a aᵀ` on the upper triangle; the lower triangle is returned as
/// given (mirror the upper one if the full matrix is wanted).
/// `a` is `(m, k)`, `c` is `(m, m)`; returns the new `c`.
#[pyfunction]
#[pyo3(signature = (a, c, beta = 1.0))]
fn syrk_upper_accumulate<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    c: PyReadonlyArray2<'py, f64>,
    beta: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = a.as_array().as_standard_layout().to_owned();
    let mut c = c.as_array().as_standard_layout().to_owned();
    if c.nrows() != a.nrows() || c.ncols() != a.nrows() {
        return Err(crate::errors::input_err(format!(
            "syrk_upper_accumulate: c is {:?}, a has {} rows",
            c.dim(),
            a.nrows()
        )));
    }
    py.allow_threads(|| ferric_rpa::sternheimer::syrk_upper_accumulate(a.view(), &mut c, beta));
    Ok(c.to_pyarray(py))
}

/// The screened elements of the states at `rows` of `m_proj`
/// `(m_modes, n_states, n_act)` against the frequency stack `w_tilde`
/// (each `(m_modes, m_modes)`): one `(n_act, n_freq)` array per row.
#[pyfunction]
fn gw_screened_elements_rows<'py>(
    py: Python<'py>,
    rows: Vec<usize>,
    m_proj: PyReadonlyArray3<'py, f64>,
    w_tilde: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let m = m_proj.as_array().as_standard_layout().to_owned();
    let (m_modes, n_states) = (m.shape()[0], m.shape()[1]);
    if let Some(&r) = rows.iter().find(|&&r| r >= n_states) {
        return Err(crate::errors::input_err(format!(
            "gw_screened_elements_rows: row {r} of {n_states} states"
        )));
    }
    let w: Vec<_> = w_tilde
        .iter()
        .map(|a| a.as_array().as_standard_layout().to_owned())
        .collect();
    if let Some(bad) = w.iter().find(|a| a.dim() != (m_modes, m_modes)) {
        return Err(crate::errors::input_err(format!(
            "gw_screened_elements_rows: a w_tilde block is {:?}, expected ({m_modes}, {m_modes})",
            bad.dim()
        )));
    }
    let out = py
        .allow_threads(|| ferric_gw::sigma::screened_elements_rows(&rows, &m, &w))
        .map_err(|e| crate::errors::from_core(&e))?;
    Ok(out.iter().map(|a| a.to_pyarray(py)).collect())
}

/// The blocks `[lo, hi)` of `block` elements covering `0..n`, counted from
/// zero (`per_item`: blocks of whole items of that many GEMM rows, `block` rows
/// or more). With `span = (p0, p1)`, the whole blocks that contain it.
#[pyfunction]
#[pyo3(signature = (n, block = 128, per_item = None, span = None))]
fn block_grid(
    n: usize,
    block: usize,
    per_item: Option<usize>,
    span: Option<(usize, usize)>,
) -> PyResult<Vec<(usize, usize)>> {
    use ferric_tensors::grid::Grid;
    let grid = match per_item {
        Some(rows) => Grid::of_items(n, rows, block),
        None => Grid::new(n, block),
    };
    let (p0, p1) = span.unwrap_or((0, n));
    if p0 > p1 || p1 > n {
        return Err(crate::errors::input_err(format!(
            "block_grid: span {p0}..{p1} of {n}"
        )));
    }
    let (lo, hi) = grid.cover(p0, p1);
    Ok(grid.within(lo, hi).collect())
}

pub(super) fn register_gemm_batches(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(block_grid, m)?)?;
    m.add_function(wrap_pyfunction!(syrk_upper_accumulate, m)?)?;
    m.add_function(wrap_pyfunction!(gw_screened_elements_rows, m)?)
}
