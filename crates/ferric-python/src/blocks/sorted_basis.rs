//! `SortedBasis(mol, basis_set, frame=None, atoms=None)`: the basis of `mol`
//! with its atoms permuted along the spatial curve (or by an explicit
//! permutation), its atom / shell / AO permutations and the two-axis AO
//! un-permute, from [`ferric_integrals::sorted_basis::SortedBasis`].

use super::layout::{PyCurveFrame, PyPermutation};
use super::{PyBasisSet, PyMolecule};
use crate::errors::input_err;
use ferric_core::layout::{CurveFrame, DEFAULT_CELL_BOHR};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::sorted_basis::SortedBasis;
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

/// A basis built on the atom-permuted molecule: sorted atom k is input atom
/// `atoms.order[k]`, and likewise `shells` and `aos`. Build AO quantities on
/// `molecule` (the permuted molecule) and bring them back with `to_input`
/// (or one axis with `aos.scatter`).
#[pyclass(frozen)]
#[pyo3(name = "SortedBasis")]
pub(super) struct PySortedBasis {
    inner: SortedBasis,
}

impl PySortedBasis {
    fn square(&self, m: &PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let n = self.inner.prep().nbasis();
        if m.as_array().dim() != (n, n) {
            return Err(input_err(format!(
                "matrix of shape {:?}; expected (nao, nao) = ({n}, {n})",
                m.as_array().dim()
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PySortedBasis {
    /// Atoms in curve order on `frame` (default: a frame of 2-bohr cells
    /// around `mol`'s atoms), or by the explicit permutation `atoms`.
    #[new]
    #[pyo3(signature = (mol, basis_set, frame=None, atoms=None))]
    fn new(
        mol: &PyMolecule,
        basis_set: &PyBasisSet,
        frame: Option<&PyCurveFrame>,
        atoms: Option<&PyPermutation>,
    ) -> PyResult<Self> {
        let emol = crate::system::ecp_molecule(mol, basis_set);
        let bs = &basis_set.inner;
        let inner = match (frame, atoms) {
            (Some(_), Some(_)) => {
                return Err(input_err("SortedBasis: pass frame or atoms, not both"))
            }
            (_, Some(p)) => PreparedBasis::sorted_by(&emol, bs, p.inner.clone()),
            (Some(f), None) => PreparedBasis::sorted(&emol, bs, &f.inner),
            (None, None) => {
                let pts: Vec<[f64; 3]> = emol.atoms.iter().map(|a| [a.x, a.y, a.zpos]).collect();
                CurveFrame::around(&pts, DEFAULT_CELL_BOHR)
                    .and_then(|f| PreparedBasis::sorted(&emol, bs, &f))
            }
        }
        .map_err(input_err)?;
        Ok(Self { inner })
    }
    /// Number of AO basis functions.
    #[getter]
    fn nao(&self) -> usize {
        self.inner.prep().nbasis()
    }
    /// Atom permutation: sorted atom k is input atom `atoms.order[k]`.
    #[getter]
    fn atoms(&self) -> PyPermutation {
        PyPermutation {
            inner: self.inner.atoms().clone(),
        }
    }
    /// Shell permutation (block expansion of `atoms`).
    #[getter]
    fn shells(&self) -> PyPermutation {
        PyPermutation {
            inner: self.inner.shells().clone(),
        }
    }
    /// AO permutation (block expansion of `atoms`).
    #[getter]
    fn aos(&self) -> PyPermutation {
        PyPermutation {
            inner: self.inner.aos().clone(),
        }
    }
    /// The atom-permuted molecule the sorted basis is built on.
    #[getter]
    fn molecule(&self) -> PyMolecule {
        PyMolecule {
            inner: self.inner.mol().clone(),
        }
    }
    /// An input-order AO matrix (nao, nao) in sorted order (exact gather).
    fn to_sorted<'py>(
        &self,
        py: Python<'py>,
        m: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.square(&m)?;
        Ok(PyArray2::from_owned_array(
            py,
            self.inner.to_sorted(m.as_array()),
        ))
    }
    /// A sorted AO matrix (nao, nao) back in input order (exact scatter).
    fn to_input<'py>(
        &self,
        py: Python<'py>,
        m: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.square(&m)?;
        Ok(PyArray2::from_owned_array(
            py,
            self.inner.to_input(m.as_array()),
        ))
    }
    fn __repr__(&self) -> String {
        format!(
            "SortedBasis(nao={}, atoms={:?})",
            self.inner.prep().nbasis(),
            self.inner.atoms().order()
        )
    }
}
