//! The RPA panel-outer frequency loop as prototyping blocks
//! (`ferric_rpa::panel_freq`, `ferric_rpa::b_ov_store`).
//!
//! `dielectrics_over_panels(b_ov, scales)` forms
//! `eps(iw_k) = I + sum_panels (B_p * s_k)(B_p * s_k)^T` for every frequency
//! at once, each ov panel of `B(P|ia)` read once. `b_ov` is a numpy array
//! (read in place, no copy) or a `BOvPanels` (memory, disk or recomputed
//! from the AO source).

use super::make_err;
use super::mo_factors::{build_source, factor_matrix, parse_op};
use super::store::{residency_arg, Leaked, PyStoreWant};
use super::{checked_coeffs, PyAoIntegrals};
use crate::PyBasisSet;
use ferric_rpa::b_ov_store::BOvPanels;
use ferric_rpa::panel_freq::{
    dielectrics_over_channels as core_channels, dielectrics_over_panels as core_dielectrics,
    DenseOvPanels, OvChannel, OvPanelSource,
};
use ferric_rpa::sternheimer::build_scale_factors;
use ndarray::{Array1, Array2, Array3};
use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::prelude::*;

/// `B(P|ia)` `(naux, nov)`, `ia = i*nvir + a`, held as ov panels of `width`
/// columns at a store tier (`ferric_rpa::b_ov_store::BOvPanels`): each
/// panel is one store row, so `panel_rows` counts ov panels.
///
/// `BOvPanels.from_dense(b_ov, width, residency)` stores an array (copied
/// once); `BOvPanels.build(ints, aux, factor, c_occ, c_vir, width,
/// residency)` streams each panel's occupied orbitals from the AO source
/// (`source` tier), so recomputed panels never hold the whole `B`.
#[pyclass(unsendable)]
#[pyo3(name = "BOvPanels")]
pub(super) struct PyBOvPanels {
    // Drop order is field order: `inner` borrows what `_keep` owns.
    inner: BOvPanels<'static>,
    _keep: Vec<Box<dyn std::any::Any>>,
}

#[pymethods]
impl PyBOvPanels {
    /// The `StoreWant` of a `(naux, nov)` `B` in panels of `width`
    /// columns (recomputable), for `decide_all`.
    #[staticmethod]
    fn want(naux: usize, nov: usize, width: usize) -> PyStoreWant {
        PyStoreWant {
            inner: BOvPanels::want(naux, nov, width),
        }
    }
    /// `b_ov` `(naux, nov)` in panels of `width` columns at `residency`.
    #[staticmethod]
    #[pyo3(signature = (b_ov, width, residency=None, panel_rows=None))]
    fn from_dense(
        b_ov: PyReadonlyArray2<'_, f64>,
        width: usize,
        residency: Option<&Bound<'_, PyAny>>,
        panel_rows: Option<usize>,
    ) -> PyResult<Self> {
        let r = residency_arg(residency, panel_rows)?;
        let b = Leaked::new(b_ov.as_array().to_owned());
        // SAFETY: `b` lives in `_keep`, dropped after `inner`; never mutated.
        let view = unsafe { b.get() }.view();
        let inner = BOvPanels::from_dense(view, width, &r).map_err(make_err)?;
        Ok(Self {
            inner,
            _keep: vec![Box::new(b)],
        })
    }
    /// `B = F (Q|ia)` streamed from the AO source at `source` (as
    /// `dressed_mo_blocks`) into panels of `width` columns at `residency`;
    /// each panel streams only the occupied orbitals its columns touch.
    /// `c_occ`, `c_vir`: active occupied and virtual coefficients.
    #[staticmethod]
    #[pyo3(signature = (ints, aux, factor, c_occ, c_vir, width, residency=None, panel_rows=None, operator="coulomb", omega=None, r0=None, source="memory", source_budget_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    fn build(
        ints: &Bound<'_, PyAoIntegrals>,
        aux: &PyBasisSet,
        factor: &Bound<'_, PyAny>,
        c_occ: PyReadonlyArray2<'_, f64>,
        c_vir: PyReadonlyArray2<'_, f64>,
        width: usize,
        residency: Option<&Bound<'_, PyAny>>,
        panel_rows: Option<usize>,
        operator: &str,
        omega: Option<f64>,
        r0: Option<f64>,
        source: &str,
        source_budget_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let this = ints.get();
        let r = residency_arg(residency, panel_rows)?;
        let op = parse_op(operator, omega, r0)?;
        let m = factor_matrix(factor)?;
        let dfbs = this.aux_prep(aux)?;
        if m.ncols() != dfbs.nbasis() {
            return Err(crate::errors::input_err(format!(
                "factor has {} columns for {} aux functions",
                m.ncols(),
                dfbs.nbasis()
            )));
        }
        let nao = this.prep.nbasis();
        let co = Leaked::new(checked_coeffs(c_occ, nao, "c_occ")?);
        let cv = Leaked::new(checked_coeffs(c_vir, nao, "c_vir")?);
        let src = Leaked::new(
            build_source(this, op, dfbs, source, source_budget_bytes).map_err(make_err)?,
        );
        let m = Leaked::new(m);
        // SAFETY: the four live in `_keep`, dropped after `inner`; `src` is
        // borrowed mutably by `inner` alone, the others only shared.
        let inner =
            unsafe { BOvPanels::build(src.get_mut(), m.get(), (co.get(), cv.get()), width, &r) }
                .map_err(make_err)?;
        this.log
            .note(this.op_use("BOvPanels.build", operator, omega, Some(aux)));
        Ok(Self {
            inner,
            _keep: vec![Box::new(src), Box::new(m), Box::new(co), Box::new(cv)],
        })
    }
    #[getter]
    fn naux(&self) -> usize {
        self.inner.naux()
    }
    #[getter]
    fn nov(&self) -> usize {
        self.inner.nov()
    }
    #[getter]
    fn width(&self) -> usize {
        self.inner.width()
    }
    /// `"memory"`, `"disk"` or `"recompute"`.
    #[getter]
    fn tier(&self) -> &'static str {
        super::store::tier_name(self.inner.tier())
    }
    /// `B` as one `(naux, nov)` array (reads every panel).
    // `&mut`: a recomputed panel runs its producer (Python name kept).
    #[allow(clippy::wrong_self_convention)]
    fn to_dense<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(PyArray2::from_owned_array(
            py,
            self.inner.to_dense().map_err(make_err)?,
        ))
    }
    /// Per-frequency `ln det eps - tr(eps - I)`, `eps(iw) = I + B S(iw)^2 B^T`
    /// with `S = rpa_scale_factors(eps_occ, eps_vir, w)`, from one
    /// panel-outer pass (the aux-basis log-det dRPA summands).
    fn trace_log_summands(
        &mut self,
        eps_occ: Vec<f64>,
        eps_vir: Vec<f64>,
        freqs: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        self.inner
            .trace_log_summands(&eps_occ, &eps_vir, &freqs)
            .map_err(make_err)
    }
    fn __repr__(&self) -> String {
        format!(
            "BOvPanels(naux={}, nov={}, width={}, tier={:?})",
            self.inner.naux(),
            self.inner.nov(),
            self.inner.width(),
            super::store::tier_name(self.inner.tier())
        )
    }
}

/// `s_ia = sqrt(4 (e_a - e_i) / (omega^2 + (e_a - e_i)^2))`, `ia = i*nvir + a`:
/// the closed-shell dRPA column scale of `chi_0(i omega)`
/// (`ferric_rpa::sternheimer::build_scale_factors`).
#[pyfunction]
pub(super) fn rpa_scale_factors<'py>(
    py: Python<'py>,
    eps_occ: Vec<f64>,
    eps_vir: Vec<f64>,
    omega: f64,
) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_owned_array(py, build_scale_factors(&eps_occ, &eps_vir, omega))
}

/// `eps_k = I + sum_panels (B_p * s_k)(B_p * s_k)^T` for every row `s_k` of
/// `scales` `(nfreq, nov)`, shape `(nfreq, naux, naux)`, symmetric
/// (`ferric_rpa::panel_freq::dielectrics_over_panels`): panel-outer,
/// frequency-inner, each panel read once.
///
/// `b_ov` is a `(naux, nov)` array, read in place in panels of `width`
/// columns (default: one panel), with the GIL released; or a `BOvPanels`
/// (its own width; `width` must then be omitted or equal). For one `B` and
/// one width the result has the bits of the in-core frequency loop.
#[pyfunction]
#[pyo3(signature = (b_ov, scales, width=None))]
pub(super) fn dielectrics_over_panels<'py>(
    py: Python<'py>,
    b_ov: &Bound<'py, PyAny>,
    scales: PyReadonlyArray2<'py, f64>,
    width: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let scales: Vec<Array1<f64>> = scales
        .as_array()
        .outer_iter()
        .map(|r| r.to_owned())
        .collect();
    let eps = if let Ok(panels) = b_ov.downcast::<PyBOvPanels>() {
        let mut p = panels.borrow_mut();
        if width.is_some_and(|w| w != p.inner.width()) {
            return Err(crate::errors::input_err(format!(
                "width={width:?} for BOvPanels of width {}",
                p.inner.width()
            )));
        }
        core_dielectrics(&mut p.inner, &scales).map_err(make_err)?
    } else {
        let b: PyReadonlyArray2<'py, f64> = b_ov.extract().map_err(|_| {
            crate::errors::input_err("b_ov must be a BOvPanels or a 2-D float64 array")
        })?;
        let view = b.as_array();
        let w = width.unwrap_or(view.ncols()).max(1);
        py.allow_threads(|| core_dielectrics(&mut DenseOvPanels::new(view, w), &scales))
            .map_err(make_err)?
    };
    Ok(stacked(py, &eps))
}

fn stacked<'py>(py: Python<'py>, eps: &[Array2<f64>]) -> Bound<'py, PyArray3<f64>> {
    let naux = eps.first().map_or(0, Array2::nrows);
    let mut out = Array3::<f64>::zeros((eps.len(), naux, naux));
    for (mut dst, e) in out.outer_iter_mut().zip(eps) {
        dst.assign(e);
    }
    PyArray3::from_owned_array(py, out)
}

/// `eps_k = I + sum_c sum_panels (B_c,p * s_c,k)(B_c,p * s_c,k)^T`: the
/// dielectrics of several channels (the spins of an unrestricted `chi_0`)
/// summed in one accumulator per frequency
/// (`ferric_rpa::panel_freq::dielectrics_over_channels`). `channels` is a
/// list of `(b, scales)`, `b` `(naux, nov_c)` and `scales` `(nfreq, nov_c)`;
/// panels of `width` columns (default: one per channel).
#[pyfunction]
#[pyo3(signature = (channels, width=None))]
pub(super) fn dielectrics_over_channels<'py>(
    py: Python<'py>,
    channels: Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>)>,
    width: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let scales: Vec<Vec<Array1<f64>>> = channels
        .iter()
        .map(|(_, s)| s.as_array().outer_iter().map(|r| r.to_owned()).collect())
        .collect();
    let mut srcs: Vec<DenseOvPanels<'_>> = channels
        .iter()
        .map(|(b, _)| {
            let v = b.as_array();
            DenseOvPanels::new(v, width.unwrap_or(v.ncols()).max(1))
        })
        .collect();
    let eps = py
        .allow_threads(|| {
            let mut ch: Vec<OvChannel<'_>> = srcs
                .iter_mut()
                .zip(&scales)
                .map(|(src, scales)| OvChannel { src, scales })
                .collect();
            core_channels(&mut ch)
        })
        .map_err(make_err)?;
    Ok(stacked(py, &eps))
}

/// Register `BOvPanels`, `rpa_scale_factors` and the dielectric loops.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBOvPanels>()?;
    m.add_function(wrap_pyfunction!(rpa_scale_factors, m)?)?;
    m.add_function(wrap_pyfunction!(dielectrics_over_channels, m)?)?;
    m.add_function(wrap_pyfunction!(dielectrics_over_panels, m)?)
}
