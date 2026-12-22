"""`run_tddft(kernel="hartree")`: direct RPA (TD-Hartree), Python surface.

The numbers are validated against PySCF in `ferric-tddft/tests/validation_drpa.rs`; these cases pin
the binding: the keyword, the result field, the refusals, and that a functional without a response
kernel (VV10) is still a valid reference for a response that never uses f_xc.
"""

from __future__ import annotations

import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

WATER = "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"


@pytest.fixture(scope="module")
def system():
    mol = ferric.Molecule.from_xyz_string(WATER, 0, 1)
    return (
        mol,
        ferric.BasisSet.bundled("sto-3g"),
        ferric.BasisSet.bundled("def2-universal-jkfit"),
    )


def _e(res):
    return [float(x) for x in res.excitation_energies]


@pytest.mark.parametrize("method", ["tda", "casida"])
def test_hartree_kernel_is_a_different_response_from_the_full_one(system, method):
    full = ferric.run_tddft(*system, method=method, n_roots=3)
    hart = ferric.run_tddft(*system, method=method, n_roots=3, kernel="hartree")
    assert full.kernel == "full" and hart.kernel == "hartree"
    assert _e(full) != _e(hart)
    assert all(e > 0 for e in _e(hart))


def test_hartree_casida_lies_below_its_tamm_dancoff_roots(system):
    tda = ferric.run_tddft(*system, method="tda", n_roots=3, kernel="hartree")
    cas = ferric.run_tddft(*system, method="casida", n_roots=3, kernel="hartree")
    assert all(c <= t + 1e-10 for c, t in zip(_e(cas), _e(tda)))


def test_unknown_kernel_is_refused(system):
    with pytest.raises(ferric.InputError, match="kernel"):
        ferric.run_tddft(*system, kernel="bogus")


def test_hartree_kernel_refusals(system):
    with pytest.raises(ferric.InputError, match="singlet"):
        ferric.run_tddft(*system, kernel="hartree", spin="triplet")
    with pytest.raises(ferric.InputError, match="PCM"):
        ferric.run_tddft(*system, kernel="hartree", solvent="water")


def test_hartree_kernel_does_not_need_a_response_kernel_for_the_functional(system):
    # wB97M-V carries VV10: no f_xc, so the full response is refused; the Hartree one never uses it
    with pytest.raises(ferric.InputError, match="VV10"):
        ferric.run_tddft(*system, functional="wB97M-V", n_roots=2)
    res = ferric.run_tddft(*system, functional="wB97M-V", n_roots=2, kernel="hartree")
    assert res.kernel == "hartree" and len(_e(res)) == 2
