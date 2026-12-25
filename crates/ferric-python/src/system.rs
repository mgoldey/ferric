//! The prepared system of a molecular binding.
//!
//! The SCF entry points (`run_rhf`, `run_uhf`, `run_rohf`, `run_dft`,
//! `run_uks`, `run_roks`) and the correlated `run_*` drivers build one
//! `ferric_scf::PreparedSystem` (molecule with the basis set's ECP applied,
//! prepared orbital basis, Coulomb Schwarz bounds, parallel context) by its
//! single constructor, through [`prepare`] (or, where the ECP molecule is
//! checked before any integral, `EcpMolecule` directly), and prepare any
//! fitting basis on the same molecule with [`prepare_aux`]. The correlated
//! drivers solve their reference on the borrowed system (`solve_rhf` /
//! `solve_uhf` / `solve_reference`) and refuse a non-converged SCF
//! (`ScfResult::into_converged`). Every later use of the molecule reads
//! `sys.mol()`, so the kernels see the valence electron count the reference
//! was solved for. (Kernels that cannot handle ECP atoms refuse them
//! themselves: the amplitude-threshold local MP2, dRPA and LinLCCD in
//! `ferric_mp2::lmp2_amplitude`.)
//!
//! [`prepare`], [`prepare_ecp`] and [`prepare_aux`] build the basis, the
//! bounds and the fitting basis with the GIL released (they copy what they
//! need from the Python objects first); a binding that already runs inside
//! `allow_threads` builds its system there directly.

use super::*;

/// A copy of `mol` with `basis_set`'s ECP applied (`EcpMolecule::new`, the
/// one place the ECP enters a molecule), for a binding that needs the
/// valence molecule (electron count, effective nuclear charges) but prepares
/// its own bases, or none, and needs no Schwarz bounds: the integral and
/// property helpers, `AoIntegrals`, `response_modes`.
pub(crate) fn ecp_molecule(mol: &PyMolecule, basis_set: &PyBasisSet) -> Molecule {
    EcpMolecule::new(mol.inner.clone(), &basis_set.inner).into_mol()
}

/// The RI basis of a correlated run: `given`, or when omitted the set matched
/// to the orbital basis `basis_name` by the rule the CLI uses
/// (`ferric_scf::scf_jk::defaults::omitted_ri_aux`), with its warning on
/// stderr where there is none.
pub(crate) fn correlation_aux<'a>(
    caller: &str,
    given: Option<&'a str>,
    basis_name: &str,
    mol: &Molecule,
) -> Option<&'a str> {
    given.or_else(|| {
        let omitted = ferric_scf::scf_jk::defaults::omitted_ri_aux(basis_name, &mol.atoms);
        if let Some(text) = omitted.warning {
            eprintln!("[ferric] warning: {caller}: {text}");
        }
        Some(omitted.name)
    })
}

/// [`correlation_aux`] for a driver that takes `auxbasis` as a `BasisSet`:
/// `given`, or the omitted one loaded into `slot`.
pub(crate) fn correlation_aux_set<'a>(
    caller: &str,
    given: Option<&'a PyBasisSet>,
    basis_set: &PyBasisSet,
    mol: &PyMolecule,
    slot: &'a mut Option<PyBasisSet>,
) -> PyResult<&'a PyBasisSet> {
    if let Some(set) = given {
        return Ok(set);
    }
    let name = correlation_aux(caller, None, &basis_set.inner.name, &mol.inner)
        .unwrap_or(ferric_scf::scf_jk::defaults::UNMATCHED_RI_AUX);
    let inner = basis::bundled(name).map_err(crate::errors::input_err)?;
    Ok(slot.insert(PyBasisSet { inner }))
}

/// `f` with the GIL released (the integral work of preparing a system or a
/// fitting basis touches no Python object).
fn without_gil<T: Send>(py: Python<'_>, f: impl FnOnce() -> T + Send) -> T {
    py.detach(f)
}

/// `PreparedSystem::new` on a copy of `mol`, for a binding returning
/// `PyResult`.
pub(crate) fn prepare(
    py: Python<'_>,
    mol: &PyMolecule,
    basis: &PyBasisSet,
) -> PyResult<PreparedSystem> {
    let mol = mol.inner.clone();
    without_gil(py, || PreparedSystem::new(mol, &basis.inner)).map_err(make_err)
}

/// [`prepare`] with the four-centre bounds built for `screening`
/// (`PrepareOptions::screening`), so a config screening with the same kind
/// runs on it.
pub(crate) fn prepare_screened(
    py: Python<'_>,
    mol: &PyMolecule,
    basis: &PyBasisSet,
    screening: ferric_scf::screening::ScreeningKind,
) -> PyResult<PreparedSystem> {
    let mol = mol.inner.clone();
    let options = PrepareOptions {
        screening,
        ..PrepareOptions::default()
    };
    without_gil(py, || EcpMolecule::new(mol, &basis.inner).prepare(options)).map_err(make_err)
}

/// `EcpMolecule::prepare` with the default options, for a binding that
/// checked the ECP molecule first.
pub(crate) fn prepare_ecp(py: Python<'_>, ecp: EcpMolecule<'_>) -> PyResult<PreparedSystem> {
    without_gil(py, || ecp.prepare(PrepareOptions::default())).map_err(make_err)
}

/// `PreparedSystem::prepare_aux` of the fitting basis `aux` on `sys`'s
/// molecule, for a binding returning `PyResult`.
pub(crate) fn prepare_aux<'s>(
    py: Python<'_>,
    sys: &'s PreparedSystem,
    aux: &PyBasisSet,
) -> PyResult<PreparedAux<'s>> {
    without_gil(py, || sys.prepare_aux(&aux.inner)).map_err(make_err)
}
