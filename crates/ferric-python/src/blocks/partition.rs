//! The atomic partitions of the DFT grids ([`ferric_dft::becke`]) for numpy
//! prototypes: Becke's weights in a molecule, and the SSF weight of one atom in
//! a set that may be infinite, with the finite list of atoms that decides it.

use super::PyMolecule;
use crate::errors::input_err;
use ferric_dft::becke::{
    partition_weight_over, NeighbourAtom, PartitionScheme, SsfReach, SsfSupport,
};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Becke's partition weights `(npoints, natoms)` at `points` `(npoints, 3)`
/// (Bohr), with the Bragg-Slater size correction the DFT grids use.
#[pyfunction]
fn becke_weights<'py>(
    py: Python<'py>,
    mol: &PyMolecule,
    points: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let points = points.as_array();
    if points.ncols() != 3 {
        return Err(input_err(format!(
            "points must be (npoints, 3), got {:?}",
            points.dim()
        )));
    }
    let at: Vec<[f64; 3]> = points
        .rows()
        .into_iter()
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    let mol = &mol.inner;
    let rows: Vec<Vec<f64>> = py.detach(|| {
        at.par_iter()
            .map(|&r| ferric_dft::becke::becke_weights_all(mol, r))
            .collect()
    });
    let shape = (rows.len(), mol.atoms.len());
    let weights = ndarray::Array2::from_shape_fn(shape, |(g, a)| rows[g][a]);
    Ok(PyArray2::from_owned_array(py, weights))
}

/// How far the SSF partition reaches, for the elements in `z`.
#[pyclass(name = "SsfReach", frozen)]
struct PySsfReach {
    inner: SsfReach,
    /// The distinct elements, ascending.
    #[pyo3(get)]
    elements: Vec<i32>,
}

impl PySsfReach {
    fn check_elements(&self, z: &[i32]) -> PyResult<()> {
        match z.iter().find(|z| self.elements.binary_search(z).is_err()) {
            Some(z) => Err(input_err(format!(
                "Z = {z} is not one of the elements {:?} this SsfReach was made for",
                self.elements
            ))),
            None => Ok(()),
        }
    }

    /// The atoms, after checking the shapes, the elements and `home`.
    fn atoms(
        &self,
        xyz: &PyReadonlyArray2<'_, f64>,
        z: &[i32],
        home: usize,
    ) -> PyResult<Vec<NeighbourAtom>> {
        let xyz = xyz.as_array();
        if xyz.dim() != (z.len(), 3) || home >= z.len() {
            return Err(input_err(format!(
                "xyz has shape {:?} for {} elements and home = {home}",
                xyz.dim(),
                z.len()
            )));
        }
        self.check_elements(z)?;
        let rows = xyz.rows().into_iter().zip(z);
        Ok(rows
            .map(|(p, &z)| NeighbourAtom {
                xyz: [p[0], p[1], p[2]],
                z,
            })
            .collect())
    }
}

#[pymethods]
impl PySsfReach {
    #[new]
    fn new(z: Vec<i32>) -> PyResult<Self> {
        if z.is_empty() || z.iter().any(|&z| z < 1) {
            return Err(input_err("z must hold at least one atomic number"));
        }
        let mut elements = z;
        elements.sort_unstable();
        elements.dedup();
        Ok(Self {
            inner: SsfReach::new(&elements),
            elements,
        })
    }

    /// The factor `kappa`: atom `B` has no weight at a point farther than
    /// `kappa * d_C` from it, with `d_C` the distance of atom `C`.
    fn kappa(&self, z_b: i32, z_c: i32) -> PyResult<f64> {
        self.check_elements(&[z_b, z_c])?;
        Ok(self.inner.kappa(z_b, z_c))
    }

    /// The atoms that decide the SSF weight of atom `home` at `point` in a set
    /// of which `xyz`, `z` hold every member within `known` of the point:
    /// `(indices, radius)`, one of them `None`. The indices are nearest first,
    /// and empty when the weight is 0; `radius` is how far the list must be
    /// complete to decide.
    fn support(
        &self,
        xyz: PyReadonlyArray2<'_, f64>,
        z: Vec<i32>,
        home: usize,
        point: [f64; 3],
        known: f64,
    ) -> PyResult<(Option<Vec<usize>>, Option<f64>)> {
        let atoms = self.atoms(&xyz, &z, home)?;
        if !(known > 0.0) {
            return Err(input_err(format!("known must be positive, got {known}")));
        }
        Ok(match self.inner.support(&atoms, home, point, known) {
            SsfSupport::Dead => (Some(Vec::new()), None),
            SsfSupport::Needs(radius) => (None, Some(radius)),
            SsfSupport::Atoms(list) => (Some(list), None),
        })
    }

    /// The SSF weight of atom `home` at `point` over the atoms given.
    fn weight(
        &self,
        xyz: PyReadonlyArray2<'_, f64>,
        z: Vec<i32>,
        home: usize,
        point: [f64; 3],
    ) -> PyResult<f64> {
        let atoms = self.atoms(&xyz, &z, home)?;
        Ok(partition_weight_over(
            PartitionScheme::Ssf,
            &atoms,
            home,
            point,
        ))
    }

    fn __repr__(&self) -> String {
        format!("SsfReach({:?})", self.elements)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySsfReach>()?;
    m.add_function(wrap_pyfunction!(becke_weights, m)?)
}
