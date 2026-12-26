//! One-pass AO→MO dressing as prototyping blocks: `MetricFactor`
//! (`ferric_mo::metric_factor`, the one place that picks Cholesky, eigh or
//! the signed terf factor), `dressed_mo_blocks` (`ferric_mo::mo_factors`:
//! several `(c_left, c_right)` blocks from one pass over a 3-index source
//! of a chosen tier) and `dressed_factor_panels`
//! (`ferric_mo::panel_contract`: one dressed factor as `Panels`).
//!
//! The MO coefficients and factor are copied in once; the results are moved
//! out to numpy without a copy.

use super::store::{residency_arg, Leaked, PyPanels};
use super::{checked_coeffs, make_err, parse_operator, PyAoIntegrals};
use crate::PyBasisSet;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_mo::metric_factor::{CrossDressing, MetricFactor};
use ferric_mo::mo_factors::{self as mf, MoPair};
use ferric_mo::mo_rows::MO_STREAM_CHUNK;
use ferric_mo::panel_contract::{self as pc, AoRows};
use ferric_tensors::store::Tier;
use ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use std::sync::Arc;

/// `parse_operator` plus the tempered kernels: `"terfc"` / `"terf"` take
/// `r0` (Bohr) and an optional `omega` (default: the curvature constraint
/// `r0 * omega = 1/sqrt(2)`).
pub(super) fn parse_op(operator: &str, omega: Option<f64>, r0: Option<f64>) -> PyResult<Operator> {
    match operator {
        "terf" | "terfc" => {
            let r0 = r0.filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| {
                crate::errors::input_err(format!(
                    "operator='{operator}' requires a positive finite r0 (Bohr), got {r0:?}"
                ))
            })?;
            if omega.is_some_and(|w| !(w.is_finite() && w > 0.0)) {
                return Err(crate::errors::input_err(format!(
                    "operator='{operator}': omega must be positive and finite, got {omega:?}"
                )));
            }
            Ok(match (operator, omega) {
                ("terf", None) => Operator::terf(r0),
                ("terf", Some(w)) => Operator::terf_with_omega(r0, w),
                (_, None) => Operator::terfc(r0),
                (_, Some(w)) => Operator::terfc_with_omega(r0, w),
            })
        }
        _ if r0.is_some() => Err(crate::errors::input_err(format!(
            "operator='{operator}' takes no r0 (only 'terf' and 'terfc' do)"
        ))),
        _ => parse_operator(operator, omega),
    }
}

/// The AO 3-index source `(P|μν)` at `source` (`"memory"`, `"disk"`: spilled
/// to scratch, `"recompute"`: one block rebuilt per pass). `budget` (bytes)
/// sets the block size of the disk and recompute tiers; by default one byte
/// below the tensor, so the tier is the one asked for.
pub(super) fn build_source(
    this: &PyAoIntegrals,
    op: Operator,
    dfbs: PreparedBasis,
    source: &str,
    budget: Option<usize>,
) -> Result<ThreeIndexSource, FerricError> {
    let (naux, nao) = (dfbs.nbasis(), this.prep.nbasis());
    let full = naux
        .saturating_mul(nao)
        .saturating_mul(nao)
        .saturating_mul(8);
    let packed = naux
        .saturating_mul(nao.saturating_mul(nao + 1) / 2)
        .saturating_mul(8);
    match source {
        "memory" => {
            ThreeIndexSource::build(op, &this.prep, &dfbs, budget.unwrap_or(usize::MAX / 2))
        }
        "disk" => {
            let b = budget
                .unwrap_or(usize::MAX)
                .min(packed.saturating_sub(1))
                .max(1);
            ThreeIndexSource::build(op, &this.prep, &dfbs, b)
        }
        "recompute" => {
            let b = budget
                .unwrap_or(usize::MAX)
                .min(full.saturating_sub(1))
                .max(1);
            let obs = PreparedBasis::new(&this.mol, &this.bs)?;
            ThreeIndexSource::build_recomputing(op, Arc::new(obs), Arc::new(dfbs), b)
        }
        other => Err(FerricError::General(format!(
            "source={other:?}: expected 'memory', 'disk' or 'recompute'"
        ))),
    }
}

/// A dressing matrix: a `MetricFactor` (unsigned) or an `(nout, naux)` array.
pub(super) fn factor_matrix(obj: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    if let Ok(f) = obj.cast::<PyMetricFactor>() {
        return f.get().inner.matrix().cloned().map_err(make_err);
    }
    let a: PyReadonlyArray2<'_, f64> = obj.extract().map_err(|_| {
        crate::errors::input_err("factor must be a MetricFactor or a 2-D float64 array")
    })?;
    Ok(a.as_array().to_owned())
}

/// The RI dressing `F` of an operator (`ferric_mo::metric_factor::MetricFactor`),
/// with `F V F^T = I` on the kept modes, `V = (P|op|Q)`:
///
/// * `"cholesky"`: `F = L^-1`, `V = L L^T` (Coulomb, erfc, terfc);
/// * `"eigh"`: the symmetric `V^-1/2` with modes below 1e-10 dropped (erf);
/// * `"signed"`: terf, fitted as Coulomb RI minus terfc RI, each in its own
///   Cholesky metric; it has no single `matrix` (see `signed_parts`).
#[pyclass(frozen)]
#[pyo3(name = "MetricFactor")]
pub(super) struct PyMetricFactor {
    pub(super) inner: MetricFactor,
}

#[pymethods]
impl PyMetricFactor {
    /// Build `(P|op|Q)` in `aux` (both metrics for terf) and factor it as
    /// the operator requires. `operator` as `eri3`, plus `"terfc"` /
    /// `"terf"` with `r0` (Bohr) and optional `omega`. `fade`: from the
    /// eigenvalues, with modes fading out from 1e-9 to 1e-10 in place of any
    /// cut, so that the fit has no step along a path of geometries; one row
    /// per mode (`ferric_mo::metric::faded_inverse_sqrt`; not for terf).
    #[staticmethod]
    #[pyo3(signature = (ints, aux, operator="coulomb", omega=None, r0=None, fade=false))]
    fn for_operator(
        py: Python<'_>,
        ints: &Bound<'_, PyAoIntegrals>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
        r0: Option<f64>,
        fade: bool,
    ) -> PyResult<Self> {
        let this = ints.get();
        let op = parse_op(operator, omega, r0)?;
        let dfbs = this.aux_prep(aux)?;
        let inner = py
            .detach(|| match fade {
                true => MetricFactor::faded(op, &dfbs),
                false => MetricFactor::for_operator(op, &dfbs),
            })
            .map_err(make_err)?;
        this.log
            .note(this.op_use("metric_factor", operator, omega, Some(aux)));
        Ok(Self { inner })
    }
    /// Factor an already built metric `(naux, naux)` of `operator` (terf is
    /// refused: its signed factor needs two metrics).
    #[staticmethod]
    #[pyo3(signature = (metric, operator="coulomb", omega=None, r0=None))]
    fn of_metric(
        metric: PyReadonlyArray2<'_, f64>,
        operator: &str,
        omega: Option<f64>,
        r0: Option<f64>,
    ) -> PyResult<Self> {
        let op = parse_op(operator, omega, r0)?;
        let v = metric.as_array().to_owned();
        Ok(Self {
            inner: MetricFactor::of_metric(op, &v).map_err(make_err)?,
        })
    }
    /// The kernel `operator` acting between densities fitted in the metric of
    /// `erf(omega r)/r`, in `aux` (`ferric_mo::metric_factor::CrossDressing`):
    /// `(F+, F-)` for which `B+^T B+ - B-^T B-`, `B = F (Q|erf|pq)`, are the
    /// fitted integrals. `F-` is one zero row for a kernel with no negative
    /// part. For terf in a `BasisSet.long_range_aux` set.
    #[staticmethod]
    #[pyo3(signature = (ints, aux, operator="terf", omega=None, r0=None))]
    #[allow(clippy::type_complexity)]
    fn through_erf<'py>(
        py: Python<'py>,
        ints: &Bound<'py, PyAoIntegrals>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
        r0: Option<f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let this = ints.get();
        let op = parse_op(operator, omega, r0)?;
        let fit = ferric_integrals::long_range_aux::fit_operator(op).map_err(make_err)?;
        let dfbs = this.aux_prep(aux)?;
        let d = py
            .detach(|| CrossDressing::new(op, fit, &dfbs))
            .map_err(make_err)?;
        this.log
            .note(this.op_use("metric_factor", operator, omega, Some(aux)));
        let (pos, neg) = d.split();
        Ok((
            PyArray2::from_array(py, &pos),
            PyArray2::from_array(py, &neg),
        ))
    }
    /// `"cholesky"`, `"eigh"` or `"signed"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            MetricFactor::Cholesky(_) => "cholesky",
            MetricFactor::Eigh(_) => "eigh",
            MetricFactor::Signed { .. } => "signed",
        }
    }
    /// Dressed rows (both parts for a signed factor).
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows()
    }
    /// The dressing matrix `F` `(nout, naux)` (a copy); raises for a signed
    /// factor.
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.inner.matrix().map_err(make_err)?;
        Ok(PyArray2::from_array(py, m))
    }
    /// For a signed factor, `((+1.0, F_coulomb), (-1.0, F_terfc))`: the
    /// Coulomb part (3-index integrals under Coulomb) and the terfc part of
    /// the same `(r0, omega)`; `None` for an unsigned factor.
    #[allow(clippy::type_complexity)]
    fn signed_parts<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<(
        (f64, Bound<'py, PyArray2<f64>>),
        (f64, Bound<'py, PyArray2<f64>>),
    )> {
        match &self.inner {
            MetricFactor::Signed { pos, neg } => Some((
                (1.0, PyArray2::from_array(py, &pos.factor)),
                (-1.0, PyArray2::from_array(py, &neg.factor)),
            )),
            _ => None,
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "MetricFactor(kind={:?}, rows={})",
            self.kind(),
            self.inner.rows()
        )
    }
}

/// Every `(c_left, c_right)` block of `B[P, (pq)] = sum_Q F[P, Q]
/// (c_left^T (Q|μν) c_right)[p, q]` from ONE pass over the AO 3-index
/// source: a list of `(nrows, nleft * nright)` arrays in pair order
/// (`ferric_mo::mo_factors::dressed_mo_blocks`).
///
/// `factor` is a (unsigned) `MetricFactor` or an `(nout, naux)` array; for
/// a signed (terf) factor call once per part with that part's `operator`.
/// `source` is the AO source's tier (`"memory"`, `"disk"`, `"recompute"`;
/// `source_budget_bytes` sets its block size). The dressing is k-blocked
/// in global aux chunks of `chunk` rows, so the source tier and its block
/// size never change the bits. `band=(p0, p1)` returns only output rows
/// `[p0, p1)`. `source="direct"` stores nothing: integral-direct blocks, the
/// widest `source_budget_bytes` holds up to 256 aux rows, as the setup of a
/// panelled factor (`ferric_mo::panel_contract::dressed_blocks_from`; whole
/// output at the default `chunk` only).
#[pyfunction]
#[pyo3(signature = (ints, aux, factor, pairs, operator="coulomb", omega=None, r0=None, source="memory", source_budget_bytes=None, band=None, chunk=256))]
#[allow(clippy::too_many_arguments)]
pub(super) fn dressed_mo_blocks<'py>(
    py: Python<'py>,
    ints: &Bound<'py, PyAoIntegrals>,
    aux: &PyBasisSet,
    factor: &Bound<'py, PyAny>,
    pairs: Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>)>,
    operator: &str,
    omega: Option<f64>,
    r0: Option<f64>,
    source: &str,
    source_budget_bytes: Option<usize>,
    band: Option<(usize, usize)>,
    chunk: usize,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let this = ints.get();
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
    if let Some((p0, p1)) = band {
        if p0 > p1 || p1 > m.nrows() {
            return Err(crate::errors::input_err(format!(
                "band ({p0}, {p1}) is not inside the factor's {} rows",
                m.nrows()
            )));
        }
    }
    let nao = this.prep.nbasis();
    let coeffs = pairs
        .into_iter()
        .map(|(l, r)| {
            Ok((
                checked_coeffs(l, nao, "c_left")?,
                checked_coeffs(r, nao, "c_right")?,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let direct = source == "direct";
    if direct && (band.is_some() || chunk != MO_STREAM_CHUNK) {
        return Err(crate::errors::input_err(
            "source='direct' takes no band and only the default chunk",
        ));
    }
    let blocks = py
        .detach(|| {
            if direct {
                let mo: Vec<MoPair<'_>> = coeffs.iter().map(|(l, r)| MoPair::new(l, r)).collect();
                let row_bytes = nao.saturating_mul(nao).saturating_mul(8).max(1);
                let rows = source_budget_bytes.map_or(MO_STREAM_CHUNK, |b| b / row_bytes);
                let ao = AoRows::for_rows((op, &this.prep, &dfbs), rows, Tier::Recompute)?;
                return pc::dressed_blocks_from(&ao, &m, &mo);
            }
            let mut src = build_source(this, op, dfbs, source, source_budget_bytes)?;
            let mo: Vec<MoPair<'_>> = coeffs.iter().map(|(l, r)| MoPair::new(l, r)).collect();
            mf::dressed_mo_blocks(&mut src, &m, &mo, band, chunk.max(1))
        })
        .map_err(make_err)?;
    this.log
        .note(this.op_use("dressed_mo_blocks", operator, omega, Some(aux)));
    Ok(blocks
        .into_iter()
        .map(|b| PyArray2::from_owned_array(py, b))
        .collect())
}

/// One dressed RI factor `B[P, (pq)]` (`naux x nleft*nright`, rows `P`) as
/// `Panels` at `residency`
/// (`ferric_mo::panel_contract::dressed_factor_panels_built`).
///
/// A stored factor dresses `build_rows` aux rows (whole panels, default one)
/// per pass over the AO `(P|μν)`; recomputed, every read rebuilds the
/// integrals and the transform of its panel. `direct_block` aux rows of
/// `(P|μν)` are held at once (at most 256 when that is not all of them): by
/// default the dense tensor when stored, 64 when recomputed. Neither changes
/// a bit. One panel (`panel_rows = naux`) gives the bits of a whole dressing;
/// narrower panels split its rows (fix them from shape and budget). `factor`
/// as `dressed_mo_blocks` (unsigned only).
#[pyfunction]
#[pyo3(signature = (ints, aux, factor, c_left, c_right, residency=None, panel_rows=None, operator="coulomb", omega=None, r0=None, direct_block=None, what="B(P|pq)", build_rows=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn dressed_factor_panels(
    py: Python<'_>,
    ints: &Bound<'_, PyAoIntegrals>,
    aux: &PyBasisSet,
    factor: &Bound<'_, PyAny>,
    c_left: PyReadonlyArray2<'_, f64>,
    c_right: PyReadonlyArray2<'_, f64>,
    residency: Option<&Bound<'_, PyAny>>,
    panel_rows: Option<usize>,
    operator: &str,
    omega: Option<f64>,
    r0: Option<f64>,
    direct_block: Option<usize>,
    what: &str,
    build_rows: Option<usize>,
) -> PyResult<PyPanels> {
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
    let cl = checked_coeffs(c_left, nao, "c_left")?;
    let cr = checked_coeffs(c_right, nao, "c_right")?;
    let mut keep: Vec<Box<dyn std::any::Any>> = Vec::new();
    let obs = Leaked::new(PreparedBasis::new(&this.mol, &this.bs).map_err(make_err)?);
    let auxb = Leaked::new(dfbs);
    // SAFETY: both live in `keep`, which the returned `Panels` object drops
    // after the panels that borrow them, and nothing mutates them.
    let (o, a) = unsafe { (obs.get(), auxb.get()) };
    keep.push(Box::new(obs));
    keep.push(Box::new(auxb));
    let rows = direct_block.unwrap_or(match r.tier {
        Tier::Recompute => 64,
        Tier::Memory | Tier::Disk => a.nbasis(),
    });
    let ao = py
        .detach(|| AoRows::for_rows((op, o, a), rows, r.tier))
        .map_err(make_err)?;
    let widths = (r, build_rows.unwrap_or(r.panel_rows));
    let panels =
        pc::dressed_factor_panels_built(ao, m, (cl, cr), what, widths).map_err(make_err)?;
    this.log
        .note(this.op_use("dressed_factor_panels", operator, omega, Some(aux)));
    Ok(PyPanels::wrap(panels, Default::default(), keep))
}

/// Register `MetricFactor`, `dressed_mo_blocks` and `dressed_factor_panels`.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMetricFactor>()?;
    m.add_function(wrap_pyfunction!(dressed_mo_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(dressed_factor_panels, m)?)
}
