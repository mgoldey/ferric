//! `PairIndex` and `pair_domains`: the occupied pair list, its slot table and
//! its coupling rows (`ferric_mp2::pair_domains`), for prototyping local
//! correlation in Python.

use crate::errors::input_err;
use ferric_mp2::pair_domains::{build_pair_domains, PairIndex};
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;

/// Slot of each retained pair `(i, j)`, `i <= j`, in a pair list.
#[pyclass(frozen)]
#[pyo3(name = "PairIndex")]
pub(super) struct PyPairIndex {
    inner: PairIndex,
}

#[pymethods]
impl PyPairIndex {
    /// Index `pairs` over `nocc` orbitals; ValueError on a repeated pair or
    /// one that is not `i <= j < nocc`.
    #[new]
    fn new(nocc: usize, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        Ok(Self {
            inner: PairIndex::new(nocc, &pairs).map_err(input_err)?,
        })
    }
    /// Number of occupied orbitals.
    #[getter]
    fn nocc(&self) -> usize {
        self.inner.nocc()
    }
    /// `(slot, transposed)` of the ordered pair `(a, b)`, or None.
    fn get(&self, a: usize, b: usize) -> PyResult<Option<(usize, bool)>> {
        let n = self.inner.nocc();
        if a >= n || b >= n {
            return Err(input_err(format!(
                "PairIndex.get: ({a}, {b}) out of range 0..{n}"
            )));
        }
        Ok(self.inner.get(a, b))
    }
}

/// The pair list and, per pair, the slots it couples to.
type PairsAndCoupled = (Vec<(usize, usize)>, Vec<Vec<usize>>);

/// Pairs `i <= j` whose centers lie within `pair_cutoff`, and per pair the
/// slots of the pairs whose centroids lie within `coupling_cutoff` (bohr).
/// None disables a screen; diagonal pairs are always kept.
#[pyfunction]
#[pyo3(signature = (centers, pair_cutoff=None, coupling_cutoff=None))]
fn pair_domains(
    centers: PyReadonlyArray2<'_, f64>,
    pair_cutoff: Option<f64>,
    coupling_cutoff: Option<f64>,
) -> PyResult<PairsAndCoupled> {
    let d = build_pair_domains(
        &centers.as_array().to_owned(),
        pair_cutoff.unwrap_or(f64::INFINITY),
        coupling_cutoff.unwrap_or(f64::INFINITY),
    )
    .map_err(input_err)?;
    Ok((d.pairs, d.coupled))
}

/// Register the class and function of this file on the `ferric` module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPairIndex>()?;
    m.add_function(wrap_pyfunction!(pair_domains, m)?)
}
