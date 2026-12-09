"""`AoIntegrals.df_mo_domain(aux, c1, c2, aux_atoms)`: a local fitting domain.

Anchors: a numpy fit from `eri3()` + `eri2()` restricted to the auxiliary
functions on the listed atoms (located by `AoIntegrals(mol, aux).ao_atoms()`);
every atom listed reproduces the plain call; and the domain fit is a Coulomb
projection, so its exchange-like Gram matrix never exceeds the full fit's.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"


def _setup():
    mol = ferric.Molecule.from_xyz_string(WATER)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    c = ferric.run_rhf(mol, bs).mo_coefficients()
    return mol, aux, ints, c


def _gram(b):
    x = b.transpose(1, 0, 2).reshape(b.shape[1], -1)
    return x @ x.T


@pytest.mark.parametrize("atoms", [[0], [1, 2], [0, 2]])
def test_aux_atoms_matches_a_numpy_fit_on_those_functions(atoms):
    mol, aux, ints, c = _setup()
    co, cv = c[:, :5], c[:, 5:]
    owner = np.asarray(ferric.AoIntegrals(mol, aux).ao_atoms())
    keep = np.flatnonzero(np.isin(owner, atoms))
    raw = np.einsum("pmn,mi,na->pia", ints.eri3(aux)[keep], co, cv)
    m = ints.eri2(aux)[np.ix_(keep, keep)]
    ref = np.einsum("pq,qia->pia", np.linalg.solve(m, np.eye(len(m))), raw)
    b = ints.df_mo_domain(aux, co, cv, atoms)
    assert b.shape == (len(keep), 5, cv.shape[1])
    # B is V^-1/2 (Q|ia), so B^T B equals (ia|Q) V^-1 (Q|jb) in any square root.
    np.testing.assert_allclose(
        np.einsum("pia,pjb->iajb", b, b),
        np.einsum("pia,pjb->iajb", raw, ref),
        atol=1e-10,
    )


def test_every_atom_reproduces_the_plain_call():
    _, aux, ints, c = _setup()
    np.testing.assert_allclose(
        ints.df_mo_domain(aux, c, c[:, :5], [0, 1, 2]),
        ints.df_mo(aux, c, c[:, :5]),
        atol=1e-12,
    )


def test_a_domain_fit_is_bounded_by_the_full_fit():
    _, aux, ints, c = _setup()
    eye = np.eye(ints.nao)
    full = _gram(ints.df_mo(aux, eye, c[:, :1]))
    for atoms in ([0], [1], [0, 1]):
        gap = full - _gram(ints.df_mo_domain(aux, eye, c[:, :1], atoms))
        assert np.linalg.eigvalsh(gap)[0] > -1e-12


def test_aux_atoms_is_recorded_and_checked():
    _, aux, ints, c = _setup()
    ints.df_mo_domain(aux, c, c, [1, 2])
    (use,) = [u for u in ints.provenance()["uses"] if u["block"] == "df_mo_domain"]
    assert use["approximations"] == [
        {"name": "fitting_domain", "detail": "aux on 2 of 3 atoms"}
    ]
    for bad in ([], [2, 1], [1, 1], [3]):
        with pytest.raises(Exception, match="aux_atoms"):
            ints.df_mo_domain(aux, c, c, bad)
