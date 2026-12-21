"""`AoIntegrals.eri3_block(aux, aux_atoms, ao_atoms_left, ao_atoms_right)`.

Anchor: the matching slice of the full `eri3(aux)`, located independently by
`ao_atoms()` of this basis and of `AoIntegrals(mol, aux)`, for Coulomb, erf
and erfc, with the AO sides equal, overlapping and disjoint.
"""

from __future__ import annotations

import ferric
import numpy as np
import pytest

PROPANE = (
    "11\n\n"
    "C 0.000 0.000 0.000\nC 1.526 0.000 0.000\nC 2.035 1.439 0.000\n"
    "H -0.364 -1.028 0.000\nH -0.364 0.514 0.890\nH -0.364 0.514 -0.890\n"
    "H 1.890 -0.514 0.890\nH 1.890 -0.514 -0.890\nH 3.129 1.439 0.000\n"
    "H 1.671 1.953 0.890\nH 1.671 1.953 -0.890\n"
)


@pytest.fixture(scope="module")
def setup():
    mol = ferric.Molecule.from_xyz_string(PROPANE)
    bs = ferric.BasisSet.bundled("def2-svp")
    aux = ferric.BasisSet.bundled("def2-universal-jkfit")
    ints = ferric.AoIntegrals(mol, bs)
    ao_owner = np.asarray(ints.ao_atoms())
    aux_owner = np.asarray(ferric.AoIntegrals(mol, aux).ao_atoms())
    full = {
        (op, w): np.asarray(ints.eri3(aux, operator=op, omega=w))
        for op, w in (("coulomb", None), ("erf", 0.3), ("erfc", 0.3))
    }
    return ints, aux, ao_owner, aux_owner, full


CASES = [
    ([1, 4], [0, 1], None),  # right defaults to left
    ([0, 2, 8], [0, 2, 5], [1, 2, 7]),  # overlapping
    ([3], [3], [0, 6, 8]),  # disjoint
    (list(range(11)), list(range(11)), None),  # everything
]


@pytest.mark.parametrize("op,omega", [("coulomb", None), ("erf", 0.3), ("erfc", 0.3)])
@pytest.mark.parametrize("aux_atoms,left,right", CASES)
def test_block_is_the_slice_of_eri3(setup, op, omega, aux_atoms, left, right):
    ints, aux, ao_owner, aux_owner, full = setup
    blk, ia, il, ir = ints.eri3_block(
        aux, aux_atoms, left, right, operator=op, omega=omega
    )
    want_a = np.flatnonzero(np.isin(aux_owner, aux_atoms))
    want_l = np.flatnonzero(np.isin(ao_owner, left))
    want_r = np.flatnonzero(np.isin(ao_owner, left if right is None else right))
    np.testing.assert_array_equal(ia, want_a)
    np.testing.assert_array_equal(il, want_l)
    np.testing.assert_array_equal(ir, want_r)
    assert blk.shape == (len(ia), len(il), len(ir))
    ref = full[(op, omega)][np.ix_(ia, il, ir)]
    np.testing.assert_allclose(blk, ref, rtol=0, atol=1e-12)


def test_bad_atom_lists_raise(setup):
    ints, aux, *_ = setup
    with pytest.raises(Exception, match="strictly increasing"):
        ints.eri3_block(aux, [0], [2, 1])
    with pytest.raises(Exception, match="out of range"):
        ints.eri3_block(aux, [0], [0], [11])
    with pytest.raises(Exception, match="aux_atoms"):
        ints.eri3_block(aux, [], [0])
    with pytest.raises(Exception, match="omega"):
        ints.eri3_block(aux, [0], [0], operator="erf")
