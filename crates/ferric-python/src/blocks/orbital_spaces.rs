//! `orbital_spaces(mol, mo_coeff, ...)`: the orbital windows every correlated
//! method starts from ([`ferric_core::orbitals::OrbitalSpaces`]), for slicing
//! MO matrices and energies in numpy the way the Rust kernels do.

use super::PyMolecule;
use ferric_core::mol::Molecule;
use ferric_core::orbitals::{retained_mo_count, OrbitalSpace, OrbitalSpaces};
use ferric_core::FerricError;
use ndarray::Array2;
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn count(
    mol: &Molecule,
    c: &Array2<f64>,
    c_beta: Option<&Array2<f64>>,
    frozen_core: usize,
) -> Result<OrbitalSpaces, FerricError> {
    let nmo = retained_mo_count(c)?;
    match c_beta {
        None => OrbitalSpaces::restricted(mol, nmo, frozen_core),
        Some(b) => OrbitalSpaces::unrestricted(mol, [nmo, retained_mo_count(b)?], frozen_core),
    }
}

/// One dict per spin (one in all for a closed shell) of `(start, stop)` MO
/// indices: `frozen`, `active_occupied` (correlated), `all_occupied` (exchange,
/// v_xc and other density-like quantities) and `virtuals`. The virtuals stop
/// at the orbitals the SCF retained, not at the number of basis functions.
/// Give `mo_coeff_beta` for an open shell.
#[pyfunction]
#[pyo3(signature = (mol, mo_coeff, mo_coeff_beta=None, frozen_core=0))]
fn orbital_spaces<'py>(
    py: Python<'py>,
    mol: &PyMolecule,
    mo_coeff: PyReadonlyArray2<'py, f64>,
    mo_coeff_beta: Option<PyReadonlyArray2<'py, f64>>,
    frozen_core: usize,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let c_beta = mo_coeff_beta.map(|c| c.as_array().to_owned());
    let spaces = count(
        &mol.inner,
        &mo_coeff.as_array().to_owned(),
        c_beta.as_ref(),
        frozen_core,
    )
    .map_err(|e| crate::errors::input_err(format!("orbital_spaces: {e}")))?;
    let windows = |sp: &OrbitalSpace| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, r) in [
            ("frozen", 0..sp.frozen_core()),
            ("active_occupied", sp.active_occupied().range()),
            ("all_occupied", sp.all_occupied().range()),
            ("virtuals", sp.virtuals().range()),
        ] {
            d.set_item(name, (r.start, r.end))?;
        }
        Ok(d)
    };
    spaces.spins().map(windows).collect()
}

/// Register the function of this file on the `ferric` module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(orbital_spaces, m)?)
}
