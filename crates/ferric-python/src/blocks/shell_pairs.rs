//! `ShellBounds`, `ShellPairSet`, `empty_shell_pairs`, `packed_index` and
//! `packed_len`: the shared
//! shell-pair bounds, pair lists and packed index of
//! [`ferric_integrals::shell_pairs`], for prototyping screens in Python.

use super::{make_err, parse_operator, PyAoIntegrals, PyBasisSet};
use ferric_integrals::engine::Engine;
use ferric_integrals::operator::Operator;
use ferric_integrals::schwarz::{BoundFlavor, ShellBounds};
use ferric_integrals::shell_pairs::{PairCut, PairOrder, ShellPairSet, Triangle};
use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

fn flavor_of(flavor: &str) -> PyResult<BoundFlavor> {
    match flavor {
        "schwarz" => Ok(BoundFlavor::Schwarz),
        "trace" => Ok(BoundFlavor::Trace),
        "tight" => Ok(BoundFlavor::Tight),
        _ => Err(crate::errors::input_err(format!(
            "unknown flavor '{flavor}'; expected 'schwarz', 'trace' or 'tight'"
        ))),
    }
}

fn triangle_of(triangle: &str) -> PyResult<Triangle> {
    match triangle {
        "lower" => Ok(Triangle::Lower),
        "full" => Ok(Triangle::Full),
        _ => Err(crate::errors::input_err(format!(
            "unknown triangle '{triangle}'; expected 'lower' or 'full'"
        ))),
    }
}

fn order_of(order: &str) -> PyResult<PairOrder> {
    match order {
        "row_major" => Ok(PairOrder::RowMajor),
        "bound_descending" => Ok(PairOrder::BoundDescending),
        _ => Err(crate::errors::input_err(format!(
            "unknown order '{order}'; expected 'row_major' or 'bound_descending'"
        ))),
    }
}

/// Schwarz-type shell-pair bounds of one operator over an `AoIntegrals`
/// basis: `q` is the (nshell, nshell) factor table
/// `Q[i, j] = sqrt(max |(μν|μν)|)`, `row_max[i] = max_j Q[i, j]`.
///
/// `flavor="schwarz"` is the table every direct/DF/LinK screen uses
/// (prescreening off, floored at 1e-100, terfc inflated); `"trace"` sums the
/// diagonal where `"schwarz"` takes its largest element; `"tight"` is the
/// QQR-3 seed (engine precision 1e-30, no floor).
#[pyclass(frozen)]
#[pyo3(name = "ShellBounds")]
pub(super) struct PyShellBounds {
    inner: ShellBounds,
}

#[pymethods]
impl PyShellBounds {
    #[new]
    #[pyo3(signature = (ints, operator="coulomb", omega=None, flavor="schwarz"))]
    fn new(
        py: Python<'_>,
        ints: PyRef<'_, PyAoIntegrals>,
        operator: &str,
        omega: Option<f64>,
        flavor: &str,
    ) -> PyResult<Self> {
        let op = parse_operator(operator, omega)?;
        let flavor = flavor_of(flavor)?;
        let prep = &ints.prep;
        let inner = py
            .detach(|| ShellBounds::compute(op, prep, flavor))
            .map_err(make_err)?;
        Ok(Self { inner })
    }
    /// Wrap a square table of pair factors (any bound, not only Schwarz).
    #[staticmethod]
    fn from_table(q: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        let q = q.as_array();
        if q.nrows() != q.ncols() {
            return Err(crate::errors::input_err(format!(
                "the bound table must be square, got {:?}",
                q.dim()
            )));
        }
        Ok(Self {
            inner: ShellBounds::from_table(q.to_owned()),
        })
    }
    /// Per-aux-shell factors `sqrt(max_a |(P_a|P_a)|)` of `aux` on the
    /// molecule of `ints`, shape (naux_shell,).
    #[staticmethod]
    #[pyo3(signature = (ints, aux, operator="coulomb", omega=None, flavor="schwarz"))]
    fn aux<'py>(
        py: Python<'py>,
        ints: PyRef<'py, PyAoIntegrals>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
        flavor: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let op = parse_operator(operator, omega)?;
        let flavor = flavor_of(flavor)?;
        let dfbs = ints.aux_prep(aux)?;
        let q = py
            .detach(|| ShellBounds::aux(op, &dfbs, flavor))
            .map_err(make_err)?;
        Ok(PyArray1::from_vec(py, q))
    }
    /// The (nshell, nshell) factor table.
    #[getter]
    fn q<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.inner.q().clone())
    }
    /// `row_max[i] = max_j q[i, j]`.
    #[getter]
    fn row_max<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.row_max())
    }
    /// The largest factor.
    #[getter]
    fn max(&self) -> f64 {
        self.inner.max()
    }
    /// Number of shells.
    #[getter]
    fn nshells(&self) -> usize {
        self.inner.nshells()
    }
    fn __repr__(&self) -> String {
        format!(
            "ShellBounds(nshells={}, max={:e})",
            self.inner.nshells(),
            self.inner.max()
        )
    }
}

/// The kept shell pairs of a `ShellBounds` table under ferric's one keep
/// rule: keep `(i, j)` iff `q[i, j] * factors[0] * factors[1] ... > thresh`
/// (strict); `thresh <= 0` keeps every pair. `triangle="lower"` enumerates `j <= i`, `"full"` every
/// ordered pair; `order="row_major"` is `i` then `j` ascending,
/// `"bound_descending"` the same pairs stably sorted by `q`, largest first
/// (ties in row-major order).
#[pyclass(frozen)]
#[pyo3(name = "ShellPairSet")]
pub(super) struct PyShellPairSet {
    inner: ShellPairSet,
}

fn order_name(o: PairOrder) -> &'static str {
    match o {
        PairOrder::RowMajor => "row_major",
        PairOrder::BoundDescending => "bound_descending",
    }
}

#[pymethods]
impl PyShellPairSet {
    #[new]
    #[pyo3(signature = (bounds, thresh, factors=Vec::new(), *, triangle="lower", order="row_major"))]
    fn new(
        bounds: &PyShellBounds,
        thresh: f64,
        factors: Vec<f64>,
        triangle: &str,
        order: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ShellPairSet::build(
                bounds.inner.q().view(),
                &PairCut::above(thresh, &factors),
                triangle_of(triangle)?,
                order_of(order)?,
            ),
        })
    }
    /// Every pair of `triangle` over `nshells` shells, row-major, no bounds.
    #[staticmethod]
    #[pyo3(signature = (nshells, triangle="lower"))]
    fn all(nshells: usize, triangle: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ShellPairSet::all(nshells, triangle_of(triangle)?),
        })
    }
    /// The pairs, shape (npairs, 2), in order.
    #[getter]
    fn pairs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let n = self.inner.len();
        let flat: Vec<i64> = self
            .inner
            .iter()
            .flat_map(|(a, b)| [a as i64, b as i64])
            .collect();
        let a = ndarray::Array2::from_shape_vec((n, 2), flat).expect("n x 2");
        PyArray2::from_owned_array(py, a)
    }
    /// The (unscaled) table value of each pair, or None for `all()`.
    #[getter]
    fn bounds<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.bounds().map(|b| PyArray1::from_slice(py, b))
    }
    /// The same pairs in `order` (`"bound_descending"` needs bounds).
    fn in_order(&self, order: &str) -> PyResult<Self> {
        let order = order_of(order)?;
        if order == PairOrder::BoundDescending && self.inner.bounds().is_none() {
            return Err(crate::errors::input_err(
                "a bound-descending order needs a set built from a ShellBounds table",
            ));
        }
        Ok(Self {
            inner: self.inner.clone().into_order(order),
        })
    }
    /// Partners `j` of row `i`, ascending (row-major sets).
    fn partners<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyArray1<u32>>> {
        if self.inner.order() != PairOrder::RowMajor || i >= self.inner.nshells() {
            return Err(crate::errors::input_err(format!(
                "partners({i}) needs a row-major set and i < {}",
                self.inner.nshells()
            )));
        }
        Ok(PyArray1::from_slice(py, self.inner.partners(i)))
    }
    /// Number of leading pairs with bound `> cut` (bound-descending sets).
    fn count_above(&self, cut: f64) -> PyResult<usize> {
        if self.inner.order() != PairOrder::BoundDescending {
            return Err(crate::errors::input_err(
                "count_above needs a bound-descending set",
            ));
        }
        Ok(self.inner.count_above(cut))
    }
    /// Number of shells.
    #[getter]
    fn nshells(&self) -> usize {
        self.inner.nshells()
    }
    /// `"row_major"` or `"bound_descending"`.
    #[getter]
    fn order(&self) -> &'static str {
        order_name(self.inner.order())
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    fn __repr__(&self) -> String {
        format!(
            "ShellPairSet(npairs={}, nshells={}, order='{}')",
            self.inner.len(),
            self.inner.nshells(),
            order_name(self.inner.order())
        )
    }
}

/// Shell pairs libint2 returns null for whatever the other side is: no
/// primitive pair of theirs survives its screen at `precision` (0 = no
/// screen). Boolean, shape (nshell, nshell), symmetric. The 3-index fills skip
/// these pairs at the density-fitting precision, 1e-14; terf/terfc integrals
/// are not evaluated through this screen.
#[pyfunction]
#[pyo3(signature = (ints, precision=1e-14))]
fn empty_shell_pairs<'py>(
    py: Python<'py>,
    ints: PyRef<'py, PyAoIntegrals>,
    precision: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    if !(precision.is_finite() && precision >= 0.0) {
        return Err(crate::errors::input_err(format!(
            "precision must be finite and >= 0, got {precision}"
        )));
    }
    let eng = Engine::new_2e(Operator::coulomb(), &ints.prep, precision).map_err(make_err)?;
    let empty = eng.empty_pairs(&ints.prep);
    let n = ints.prep.nshells();
    let mask = ndarray::Array2::from_shape_fn((n, n), |(a, b)| empty.contains(a, b));
    Ok(PyArray2::from_owned_array(py, mask))
}

/// The packed lower-triangle index of `(p, q)`, `p >= q`: `p (p + 1) / 2 + q`.
#[pyfunction]
fn packed_index(p: usize, q: usize) -> PyResult<usize> {
    if p < q {
        return Err(crate::errors::input_err(format!(
            "packed_index needs p >= q, got ({p}, {q})"
        )));
    }
    Ok(ferric_integrals::shell_pairs::packed_index(p, q))
}

/// The length of a packed lower triangle over `n` indices: `n (n + 1) / 2`.
#[pyfunction]
fn packed_len(n: usize) -> usize {
    ferric_integrals::shell_pairs::packed_len(n)
}

/// Register the classes and functions of this file on the `ferric` module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyShellBounds>()?;
    m.add_class::<PyShellPairSet>()?;
    m.add_function(wrap_pyfunction!(empty_shell_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(packed_index, m)?)?;
    m.add_function(wrap_pyfunction!(packed_len, m)?)
}
