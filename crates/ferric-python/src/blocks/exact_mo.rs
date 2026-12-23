//! Exact MO integrals by quarter transforms of an AO tensor read in panels
//! (`ferric_mp2::exact_mo`), and `(ac|bd)` handed to a ladder in panels of `a`
//! (`ferric_tensors::contract::ladder::VvBlocks`).

use super::store::{lift, park, ErrSlot, PyPanels};
use crate::errors::input_err;
use ferric_core::FerricError;
use ferric_mp2::exact_mo::{mo_pass_elems, MoPass};
use ferric_tensors::contract::ladder::{VvBlock, VvBlocks};
use ndarray::{s, Array2, Array4, ArrayView4};
use numpy::{PyArray4, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray4};
use pyo3::prelude::*;
use std::rc::Rc;

/// `C_q` with the `(C_p, C_r)` of its outputs, as Python passes them.
type PyRest<'py> = Vec<(
    PyReadonlyArray2<'py, f64>,
    Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>)>,
)>;

/// `(pq|ra)` for the orbitals `a` of `first_range` (default: all), in one pass
/// over the AO tensor `(mn|ls)`, a `Panels` of rows `m` and columns `(n l s)`
/// (`ferric_mp2::exact_mo::MoPass`).
///
/// `first` is `C_sa`; `rest` lists `(C_nq, [(C_mp, C_lr), ...])`, and outputs of
/// one `q` share the first half of the transform. All are `(nbas, orbitals)`.
/// Returns `out[i][e]` as `(a, q, p, r)` arrays. Neither the tier nor the
/// panels of the AO tensor change a bit.
#[pyfunction]
#[pyo3(signature = (ao, first, rest, first_range=None))]
fn exact_mo_pass<'py>(
    py: Python<'py>,
    mut ao: PyRefMut<'py, PyPanels>,
    first: PyReadonlyArray2<'py, f64>,
    rest: PyRest<'py>,
    first_range: Option<(usize, usize)>,
) -> PyResult<Vec<Vec<Bound<'py, PyArray4<f64>>>>> {
    let own = |c: &PyReadonlyArray2<'py, f64>| c.as_array().to_owned();
    let first = own(&first);
    let (a0, a1) = first_range.unwrap_or((0, first.ncols()));
    if a0 > a1 || a1 > first.ncols() {
        return Err(input_err(format!(
            "first_range ({a0}, {a1}) of {} orbitals",
            first.ncols()
        )));
    }
    let rest: Vec<(Array2<f64>, Vec<(Array2<f64>, Array2<f64>)>)> = rest
        .iter()
        .map(|(q, ends)| (own(q), ends.iter().map(|(p, r)| (own(p), own(r))).collect()))
        .collect();
    let mut out: Vec<Vec<Array4<f64>>> = rest
        .iter()
        .map(|(q, ends)| {
            ends.iter()
                .map(|(p, r)| Array4::zeros((a1 - a0, q.ncols(), p.ncols(), r.ncols())))
                .collect()
        })
        .collect();
    let pass = MoPass {
        first: &first,
        range: (a0, a1),
        rest: rest
            .iter()
            .map(|(q, ends)| (q, ends.iter().map(|(p, r)| (p, r)).collect()))
            .collect(),
    };
    let ao = &mut *ao;
    pass.run(&mut ao.inner, |(lo, hi), (i, e), v| {
        let out = &mut out[i][e];
        let (_, q, p, r) = out.dim();
        let v = ArrayView4::from_shape((hi - lo, q, p, r), &v)
            .map_err(|e| FerricError::General(format!("exact MO integrals: {e}")))?;
        out.slice_mut(s![lo - a0..hi - a0, .., .., ..]).assign(&v);
        Ok(())
    })
    .map_err(|e| lift(&ao.err, e))?;
    Ok(out
        .into_iter()
        .map(|ends| {
            ends.into_iter()
                .map(|v| PyArray4::from_owned_array(py, v))
                .collect()
        })
        .collect())
}

/// f64 `exact_mo_pass` holds at its widest for `held` orbitals `a` over `nbas`
/// functions, `rest` the counts `(q, [(p, r), ...])`; `keep` counts every output
/// as kept to the end (`ferric_mp2::exact_mo::mo_pass_elems`). The AO panels are
/// not included.
#[pyfunction]
#[pyo3(signature = (nbas, held, rest, keep=true))]
fn exact_mo_pass_elems(
    nbas: usize,
    held: usize,
    rest: Vec<(usize, Vec<(usize, usize)>)>,
    keep: bool,
) -> usize {
    let rest: Vec<(usize, &[(usize, usize)])> = rest.iter().map(|(q, e)| (*q, &e[..])).collect();
    mo_pass_elems(nbas, held, &rest, keep)
}

/// The ladder integrals `(ac|bd)` formed in panels of `a`, in place of the
/// `b_vv` factors of `spin_ladder` and `spin_ladder_overlap`
/// (`ferric_tensors::contract::ladder::VvBlocks`).
///
/// `producer(a0, a1)` returns the `(a1 - a0, inner, inner, outer)` array
/// `[a, b, d, c]`: `a, c` of the second spin (`outer` orbitals), `b, d` of the
/// first (`inner`). One panel of `panel` orbitals `a` (default: all) is held at
/// a time, and a ladder asks for each once. The producer runs with the GIL held.
#[pyclass(unsendable)]
#[pyo3(name = "VvBlocks")]
pub(super) struct PyVvBlocks {
    pub(super) inner: VvBlocks<'static>,
    pub(super) err: ErrSlot,
    /// `(inner, outer)`.
    pub(super) dims: (usize, usize),
}

#[pymethods]
impl PyVvBlocks {
    #[new]
    #[pyo3(signature = (inner, outer, producer, panel=None))]
    fn new(inner: usize, outer: usize, producer: Py<PyAny>, panel: Option<usize>) -> Self {
        let err: ErrSlot = Rc::default();
        let slot = err.clone();
        let produce = move |a0: usize, a1: usize| -> Result<Vec<VvBlock>, FerricError> {
            let block = Python::with_gil(|py| -> PyResult<Vec<f64>> {
                let v = producer.call1(py, (a0, a1))?;
                let v = v.bind(py).extract::<PyReadonlyArray4<'_, f64>>()?;
                let v = v.as_array();
                if v.dim() != (a1 - a0, inner, inner, outer) {
                    return Err(input_err(format!(
                        "producer returned shape {:?} for a panel of ({}, {inner}, {inner}, \
                         {outer})",
                        v.dim(),
                        a1 - a0
                    )));
                }
                Ok(v.iter().copied().collect())
            });
            Ok(vec![((a0, a1), block.map_err(|e| park(&slot, e))?)])
        };
        PyVvBlocks {
            inner: VvBlocks::new(outer, panel.unwrap_or(usize::MAX), produce),
            err,
            dims: (inner, outer),
        }
    }
    /// Orbitals `b`, `d`.
    #[getter]
    fn inner(&self) -> usize {
        self.dims.0
    }
    /// Orbitals `a`, `c`.
    #[getter]
    fn outer(&self) -> usize {
        self.dims.1
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(exact_mo_pass, m)?)?;
    m.add_function(wrap_pyfunction!(exact_mo_pass_elems, m)?)?;
    m.add_class::<PyVvBlocks>()
}
