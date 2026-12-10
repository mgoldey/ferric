"""AoIntegrals.cosx_k: seminumerical exchange of an AO density."""

import numpy as np
import pytest

import ferric

WATER = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz_string(f"3\n\n{WATER}\n")
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
    s, h = ints.overlap(), ints.hcore()
    w, v = np.linalg.eigh(s)
    x = v / np.sqrt(w)
    _, u = np.linalg.eigh(x.T @ h @ x)
    c = (x @ u)[:, : ints.nelec // 2]
    return ints, 2.0 * c @ c.T


def test_matches_exact_exchange(water):
    ints, p = water
    _, k_exact = ints.jk(p)
    k = ints.cosx_k(p)
    assert k.shape == p.shape
    assert np.allclose(k, k.T)
    e = lambda kk: -0.25 * float(np.sum(p * kk))  # noqa: E731
    assert abs(e(k) - e(k_exact)) < 1e-4
    assert np.abs(k - k_exact).max() < 5e-3


def test_finer_grid_is_closer(water):
    ints, p = water
    _, k_exact = ints.jk(p)
    coarse = np.abs(ints.cosx_k(p, grid=(20, 50)) - k_exact).max()
    fine = np.abs(ints.cosx_k(p, grid=(75, 302, "none")) - k_exact).max()
    assert fine < coarse


def test_linear_in_density(water):
    ints, p = water
    assert np.allclose(ints.cosx_k(2.0 * p), 2.0 * ints.cosx_k(p), atol=1e-10)


def test_refusals(water):
    ints, p = water
    with pytest.raises(ValueError, match="nao"):
        ints.cosx_k(p[:-1, :-1])
    bad = p.copy()
    bad[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        ints.cosx_k(bad)
    bad = p.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ints.cosx_k(bad)
    with pytest.raises(ValueError, match="grid"):
        ints.cosx_k(p, grid=(10,))


def test_provenance_records_grid(water):
    ints, p = water
    ints.cosx_k(p, grid=(20, 110))
    assert "cosx_k" in str(ints.provenance())
