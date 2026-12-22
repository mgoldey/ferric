//! `singles_energy`: the second-order single-excitation energy of one spin
//! (`ferric_scf::singles::singles_from_fock`) on numpy arrays.

use super::make_err;
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;

/// `sum_ia |f_ia|^2 / (e_i - e_a)` of one spin (Hartree), from its MO
/// coefficients `mo_coeff` `(nao, nmo)` with the `nocc` occupied orbitals
/// first and its AO Fock matrix `fock`. The orbitals are semicanonicalized
/// here (each of the occupied and virtual Fock blocks diagonalized), so any
/// rotation within either space gives the same number with
/// `frozen_core = 0`; `frozen_core` drops that many lowest semicanonical
/// occupied orbitals.
///
/// ROHF-MP2 adds it for both spins to the doubles; it is zero for a converged
/// UHF spin channel.
#[pyfunction]
#[pyo3(signature = (mo_coeff, fock, nocc, frozen_core=0))]
fn singles_energy(
    mo_coeff: PyReadonlyArray2<'_, f64>,
    fock: PyReadonlyArray2<'_, f64>,
    nocc: usize,
    frozen_core: usize,
) -> PyResult<f64> {
    let (c, f) = (mo_coeff.as_array(), fock.as_array());
    let nao = c.nrows();
    if f.dim() != (nao, nao) || nocc > c.ncols() {
        return Err(crate::errors::input_err(format!(
            "singles_energy: fock {:?} and nocc = {nocc} do not fit mo_coeff {:?}",
            f.dim(),
            c.dim()
        )));
    }
    if frozen_core != 0 && frozen_core >= nocc {
        return Err(crate::errors::input_err(format!(
            "singles_energy: frozen_core = {frozen_core} freezes all {nocc} occupied orbitals"
        )));
    }
    ferric_scf::singles::singles_from_fock(&c.to_owned(), &f.to_owned(), nocc, frozen_core)
        .map_err(make_err)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(singles_energy, m)?)
}
