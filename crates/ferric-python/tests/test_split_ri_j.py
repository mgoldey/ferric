"""`AoIntegrals.split_ri_j()`: J-only density fitting with no stored tensor.

Anchors: the J of a numpy fit assembled from `eri3()` + `eri2()`, and the
J of `df_jk()` (the stored RI-J of the same fit). Stacks match per density,
and the builder refuses a non-Coulomb use and a non-symmetric density.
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
    d = ferric.run_rhf(mol, bs, ri_j_precision="f64").density()
    return mol, bs, aux, ferric.AoIntegrals(mol, bs), d


def test_split_ri_j_matches_a_numpy_fit_and_df_jk():
    _, _, aux, ints, d = _setup()
    b = ints.eri3(aux)
    m = ints.eri2(aux)
    j_ref = np.einsum("pij,p->ij", b, np.linalg.solve(m, np.einsum("pkl,kl->p", b, d)))

    sj = ints.split_ri_j(aux, integral_thresh=0.0)
    assert sj.naux == len(m)
    assert sj.memory_bytes > 0
    j = sj.j(d)
    np.testing.assert_allclose(j, j_ref, atol=1e-9)
    np.testing.assert_allclose(j, ints.df_jk(aux).j(d), atol=1e-9)
    np.testing.assert_array_equal(j, j.T)
    # The default screening threshold changes nothing at this precision.
    np.testing.assert_allclose(ints.split_ri_j(aux).j(d), j_ref, atol=1e-9)


def test_split_ri_j_takes_a_stack_and_records_its_use():
    _, _, aux, ints, d = _setup()
    sj = ints.split_ri_j(aux)
    stack = np.stack([d, 0.5 * d])
    js = sj.j(stack)
    assert js.shape == stack.shape
    np.testing.assert_allclose(js[0], sj.j(d), atol=1e-12)
    np.testing.assert_allclose(js[1], 0.5 * sj.j(d), atol=1e-12)
    (use,) = [u for u in ints.provenance()["uses"] if u["block"] == "split_ri_j"]
    assert use["aux"]["name"] == "cc-pvdz-ri"
    assert use["approximations"] == [
        {"name": "screening", "detail": "integral_thresh 1e-12"}
    ]


def test_split_ri_j_refuses_a_non_symmetric_density():
    _, _, aux, ints, d = _setup()
    bad = d.copy()
    bad[0, 1] += 1e-3
    with pytest.raises(Exception, match="symmetric"):
        ints.split_ri_j(aux).j(bad)
