"""SortedBasis: a basis on the atom-permuted molecule and its AO un-permute."""

from pathlib import Path

import numpy as np
import pytest

import ferric

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/water.xyz"))
    return mol, ferric.BasisSet.bundled("cc-pvdz")


def test_identity_changes_nothing(water):
    mol, bs = water
    sb = ferric.SortedBasis(mol, bs, atoms=ferric.Permutation.identity(3))
    assert sb.aos.is_identity()
    assert len(sb.aos) == sb.nao


def test_permuted_overlap_matches_gathered_input(water):
    mol, bs = water
    sb = ferric.SortedBasis(mol, bs, atoms=ferric.Permutation([2, 0, 1]))
    assert sb.atoms.order == [2, 0, 1]
    s_in = ferric.AoIntegrals(mol, bs).overlap()
    s_sorted = ferric.AoIntegrals(sb.molecule, bs).overlap()
    order = sb.aos.order
    np.testing.assert_array_equal(sb.to_sorted(s_in), s_in[np.ix_(order, order)])
    # Equal up to rounding: a symmetric build computes some blocks transposed.
    np.testing.assert_allclose(sb.to_sorted(s_in), s_sorted, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(sb.to_input(sb.to_sorted(s_in)), s_in)
    c = np.arange(sb.nao * 3, dtype=float).reshape(sb.nao, 3)
    np.testing.assert_array_equal(sb.aos.scatter(sb.aos.gather(c)), c)


def test_default_frame_sorts_a_shuffled_chain():
    mol = ferric.Molecule.from_xyz_string("4\n\nH 0 0 0\nH 0 0 6\nH 0 0 2\nH 0 0 4\n")
    sb = ferric.SortedBasis(mol, ferric.BasisSet.bundled("sto-3g"))
    z = [c[2] for c in sb.molecule.coords_bohr()]
    assert z == sorted(z)
    frame = ferric.CurveFrame(np.asarray(mol.coords_bohr()))
    assert ferric.SortedBasis(
        mol, ferric.BasisSet.bundled("sto-3g"), frame=frame
    ).atoms.order == (sb.atoms.order)


def test_bad_inputs_are_refused(water):
    mol, bs = water
    with pytest.raises(ValueError):
        ferric.SortedBasis(mol, bs, atoms=ferric.Permutation.identity(2))
    with pytest.raises(ValueError):
        ferric.SortedBasis(
            mol,
            bs,
            frame=ferric.CurveFrame(np.asarray(mol.coords_bohr())),
            atoms=ferric.Permutation.identity(3),
        )
    sb = ferric.SortedBasis(mol, bs)
    with pytest.raises(ValueError, match="nao"):
        sb.to_sorted(np.zeros((3, 3)))
