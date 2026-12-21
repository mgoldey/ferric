//! Index layout for prototyping (`ferric_core::layout`, design
//! `ordering-sparsity.md` §4): `Permutation`, `CurveFrame` +
//! `spatial_order`, `IndexRuns`, `submatrix`, `OrbitalSet`, and `atom_ao_ranges`
//! (`PreparedBasis`'s AO → atom map is `AoIntegrals.ao_atoms()`).

use super::{make_err, PyAoIntegrals};
use crate::errors::input_err;
use ferric_core::layout::{self, CurveFrame, IndexRuns, Permutation};
use ferric_integrals::orbital_set::OrbitalSet;
use ndarray::{Array2, Axis};
use numpy::{
    PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

/// `(n, 3)` float array → points.
fn to_points(a: &PyReadonlyArray2<'_, f64>, who: &str) -> PyResult<Vec<[f64; 3]>> {
    let a = a.as_array();
    if a.ncols() != 3 {
        return Err(input_err(format!(
            "{who}: expected an (n, 3) array, got {:?}",
            a.dim()
        )));
    }
    Ok(layout::rows_as_points(a))
}

/// A permutation of 0..n, `sorted[k] = input[order[k]]`.
#[pyclass(frozen)]
#[pyo3(name = "Permutation")]
pub(super) struct PyPermutation {
    pub(super) inner: Permutation,
}

impl PyPermutation {
    fn axis(&self, a: &PyReadonlyArrayDyn<'_, f64>, axis: isize) -> PyResult<Axis> {
        let nd = a.ndim() as isize;
        let ax = if axis < 0 { axis + nd } else { axis };
        if !(0..nd).contains(&ax) {
            return Err(input_err(format!(
                "axis {axis} out of range for {nd}-d array"
            )));
        }
        let len = a.shape()[ax as usize];
        if len != self.inner.len() {
            return Err(input_err(format!(
                "axis {axis} has length {len}, permutation has {}",
                self.inner.len()
            )));
        }
        Ok(Axis(ax as usize))
    }
}

#[pymethods]
impl PyPermutation {
    /// From `order[new] = old`; ValueError unless a bijection of 0..len.
    #[new]
    fn new(order: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: Permutation::from_order(order).map_err(input_err)?,
        })
    }
    /// The identity on 0..n.
    #[staticmethod]
    fn identity(n: usize) -> Self {
        Self {
            inner: Permutation::identity(n),
        }
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __repr__(&self) -> String {
        format!("Permutation(len={})", self.inner.len())
    }
    /// `order[new] = old`.
    #[getter]
    fn order(&self) -> Vec<usize> {
        self.inner.order()
    }
    fn is_identity(&self) -> bool {
        self.inner.is_identity()
    }
    fn old_of(&self, new: usize) -> PyResult<usize> {
        check_index(new, self.inner.len())?;
        Ok(self.inner.old_of(new))
    }
    fn new_of(&self, old: usize) -> PyResult<usize> {
        check_index(old, self.inner.len())?;
        Ok(self.inner.new_of(old))
    }
    fn inverse(&self) -> Self {
        Self {
            inner: self.inner.inverse(),
        }
    }
    /// Apply self, then `next`.
    fn then(&self, next: &Self) -> PyResult<Self> {
        if next.inner.len() != self.inner.len() {
            return Err(input_err("then: permutations differ in length"));
        }
        Ok(Self {
            inner: self.inner.then(&next.inner),
        })
    }
    /// Block expansion (atom → shell → AO): `block_sizes` in input block order.
    fn expand(&self, block_sizes: Vec<usize>) -> PyResult<Self> {
        if block_sizes.len() != self.inner.len() {
            return Err(input_err("expand: one block size per permuted block"));
        }
        Ok(Self {
            inner: self.inner.expand(&block_sizes),
        })
    }
    /// Input → sorted layout along `axis`: `out[.., k, ..] = a[.., order[k], ..]`.
    #[pyo3(signature = (a, axis=0))]
    fn gather<'py>(
        &self,
        py: Python<'py>,
        a: PyReadonlyArrayDyn<'py, f64>,
        axis: isize,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let ax = self.axis(&a, axis)?;
        Ok(PyArrayDyn::from_owned_array(
            py,
            self.inner.gather_axis(a.as_array(), ax),
        ))
    }
    /// Sorted → input layout along `axis` (the inverse of `gather`).
    #[pyo3(signature = (a, axis=0))]
    fn scatter<'py>(
        &self,
        py: Python<'py>,
        a: PyReadonlyArrayDyn<'py, f64>,
        axis: isize,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let ax = self.axis(&a, axis)?;
        Ok(PyArrayDyn::from_owned_array(
            py,
            self.inner.scatter_axis(a.as_array(), ax),
        ))
    }
}

fn check_index(i: usize, n: usize) -> PyResult<()> {
    if i >= n {
        return Err(input_err(format!("index {i} out of range 0..{n}")));
    }
    Ok(())
}

/// The grid of the generalized Hilbert curve, built from the atoms.
#[pyclass(frozen)]
#[pyo3(name = "CurveFrame")]
pub(super) struct PyCurveFrame {
    pub(super) inner: CurveFrame,
}

#[pymethods]
impl PyCurveFrame {
    /// Around `atoms` (n, 3) bohr with cells of `cell_bohr`.
    #[new]
    #[pyo3(signature = (atoms, cell_bohr=layout::DEFAULT_CELL_BOHR))]
    fn new(atoms: PyReadonlyArray2<'_, f64>, cell_bohr: f64) -> PyResult<Self> {
        let pts = to_points(&atoms, "CurveFrame")?;
        Ok(Self {
            inner: CurveFrame::around(&pts, cell_bohr).map_err(input_err)?,
        })
    }
    #[getter]
    fn lo(&self) -> (f64, f64, f64) {
        let [a, b, c] = self.inner.lo();
        (a, b, c)
    }
    #[getter]
    fn cell(&self) -> f64 {
        self.inner.cell()
    }
    #[getter]
    fn dims(&self) -> (u32, u32, u32) {
        let [a, b, c] = self.inner.dims();
        (a, b, c)
    }
    /// The (clamped) cell holding `p`.
    fn cell_of(&self, p: [f64; 3]) -> (u32, u32, u32) {
        let [a, b, c] = self.inner.cell_of(p);
        (a, b, c)
    }
    /// Curve rank of `p`'s cell.
    fn key(&self, p: [f64; 3]) -> u64 {
        self.inner.key(p)
    }
}

/// The permutation sorting `points` (n, 3) by (curve key, input index).
#[pyfunction]
fn spatial_order(
    points: PyReadonlyArray2<'_, f64>,
    frame: &PyCurveFrame,
) -> PyResult<PyPermutation> {
    let pts = to_points(&points, "spatial_order")?;
    Ok(PyPermutation {
        inner: layout::spatial_order(&pts, &frame.inner),
    })
}

/// A sorted index set over 0..n stored as runs.
#[pyclass(frozen)]
#[pyo3(name = "IndexRuns")]
pub(super) struct PyIndexRuns {
    inner: IndexRuns,
}

#[pymethods]
impl PyIndexRuns {
    /// From ascending `ids` (repeats merged) over 0..n; ValueError otherwise.
    #[new]
    fn new(ids: Vec<usize>, n: usize) -> PyResult<Self> {
        if ids.windows(2).any(|w| w[1] < w[0]) || ids.iter().any(|&i| i >= n) {
            return Err(input_err(format!(
                "IndexRuns: ids must be ascending and < {n}"
            )));
        }
        Ok(Self {
            inner: IndexRuns::from_sorted(&ids, n),
        })
    }
    /// The `points` (n, 3) within `r` of `centre` (boundary included), over
    /// 0..n; ValueError unless r >= 0 (`inf` keeps every point).
    #[staticmethod]
    fn within(points: PyReadonlyArray2<'_, f64>, centre: [f64; 3], r: f64) -> PyResult<Self> {
        if !(r >= 0.0) {
            return Err(input_err(format!(
                "IndexRuns.within: r must be >= 0, got {r}"
            )));
        }
        Ok(Self {
            inner: IndexRuns::within(&to_points(&points, "IndexRuns.within")?, centre, r),
        })
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    fn __contains__(&self, i: usize) -> bool {
        self.inner.contains(i)
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __repr__(&self) -> String {
        format!(
            "IndexRuns(len={}, runs={}, n={})",
            self.inner.len(),
            self.inner.runs().len(),
            self.inner.universe()
        )
    }
    /// Size of the universe 0..n.
    #[getter]
    fn universe(&self) -> usize {
        self.inner.universe()
    }
    /// The runs as half-open (start, end) pairs.
    #[getter]
    fn runs(&self) -> Vec<(u32, u32)> {
        self.inner.runs().iter().map(|r| (r.start, r.end)).collect()
    }
    /// Members, ascending.
    fn indices(&self) -> Vec<usize> {
        self.inner.iter().collect()
    }
    /// Position of `i` among the members, or None.
    fn local_of(&self, i: usize) -> Option<usize> {
        self.inner.local_of(i)
    }
    fn union(&self, other: &Self) -> PyResult<Self> {
        if other.inner.universe() != self.inner.universe() {
            return Err(input_err("union: universes differ"));
        }
        Ok(Self {
            inner: self.inner.union(&other.inner),
        })
    }
}

/// The dense block `a[rows, cols]`, copied run by run.
#[pyfunction]
fn submatrix<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    rows: &PyIndexRuns,
    cols: &PyIndexRuns,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = a.as_array();
    let want = (rows.inner.universe(), cols.inner.universe());
    if a.dim() != want {
        return Err(input_err(format!(
            "submatrix: a is {:?}, the index sets range over {want:?}",
            a.dim()
        )));
    }
    Ok(PyArray2::from_owned_array(
        py,
        layout::submatrix(a, &rows.inner, &cols.inner),
    ))
}

/// Orbital columns with centroids and spreads, optionally curve-sorted.
#[pyclass(frozen)]
#[pyo3(name = "OrbitalSet")]
pub(super) struct PyOrbitalSet {
    inner: OrbitalSet,
}

#[pymethods]
impl PyOrbitalSet {
    /// `c` (nao, n) on `ints`' basis; computes the moments.
    #[new]
    fn new(ints: PyRef<'_, PyAoIntegrals>, c: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        let c: Array2<f64> = c.as_array().to_owned();
        Ok(Self {
            inner: OrbitalSet::with_moments(&ints.prep, c).map_err(make_err)?,
        })
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    #[getter]
    fn c<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.inner.c)
    }
    /// Centroids (n, 3), bohr.
    #[getter]
    fn centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.len();
        let flat: Vec<f64> = self.inner.centers.iter().flatten().copied().collect();
        PyArray2::from_owned_array(py, Array2::from_shape_vec((n, 3), flat).expect("n x 3"))
    }
    #[getter]
    fn spreads<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.spreads)
    }
    /// Column permutation, current ← as produced.
    #[getter]
    fn order(&self) -> PyPermutation {
        PyPermutation {
            inner: self.inner.order.clone(),
        }
    }
    /// A copy with columns sorted by centroid on `frame`.
    fn sorted(&self, frame: &PyCurveFrame) -> Self {
        Self {
            inner: self.inner.clone().sorted(&frame.inner),
        }
    }
}

/// Each atom's AO range of `ints`' basis as half-open (start, end).
#[pyfunction]
fn atom_ao_ranges(ints: PyRef<'_, PyAoIntegrals>) -> Vec<(usize, usize)> {
    ints.prep
        .atom_ao_ranges()
        .into_iter()
        .map(|r| (r.start, r.end))
        .collect()
}

/// Register the layout classes and functions.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPermutation>()?;
    m.add_class::<PyCurveFrame>()?;
    m.add_class::<PyIndexRuns>()?;
    m.add_class::<PyOrbitalSet>()?;
    m.add_function(wrap_pyfunction!(spatial_order, m)?)?;
    m.add_function(wrap_pyfunction!(submatrix, m)?)?;
    m.add_function(wrap_pyfunction!(atom_ao_ranges, m)?)
}
