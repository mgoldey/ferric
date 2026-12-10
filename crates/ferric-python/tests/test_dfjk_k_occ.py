"""DfJk.k_occ: RI-K of D = C C^T from the coefficients (the SCF's occupied path).

HOW THESE FAIL IF BROKEN: a dropped or doubled occupation factor shows as K off
by 2 against k(C C^T); a transposed factor or a wrong-shaped result fails the
agreement for a non-square C; the closed-shell Fock built from k_occ must give
run_rhf's converged energy with the same fit; bad input must raise, not compute.
"""

import numpy as np
import pytest

import ferric

JK = "def2-universal-jkfit"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz_string(
        "3\n\nO 0.000 0.000 0.117\nH 0.000 0.757 -0.467\nH 0.000 -0.757 -0.467\n"
    )
    bs = ferric.BasisSet.bundled("cc-pvdz")
    ints = ferric.AoIntegrals(mol, bs)
    return mol, bs, ints, ints.df_jk(ferric.BasisSet.bundled(JK))


def test_k_occ_matches_density_path(water):
    _, _, ints, dfjk = water
    rng = np.random.default_rng(7)
    c = rng.standard_normal((ints.nao, 3))
    k_occ = dfjk.k_occ(c)
    k_den = dfjk.k(c @ c.T)
    assert k_occ.shape == (ints.nao, ints.nao)
    np.testing.assert_allclose(k_occ, k_den, atol=1e-10 * np.abs(k_den).max())


def test_k_occ_ignores_memory_layout(water):
    """A Fortran-ordered or strided C must give the same K as a C-ordered one."""
    _, _, ints, dfjk = water
    c = np.random.default_rng(11).standard_normal((ints.nao, 4))
    k_den = dfjk.k(c @ c.T)
    tol = 1e-10 * np.abs(k_den).max()
    wide = np.zeros((ints.nao, 8))
    wide[:, ::2] = c
    for variant in (np.asfortranarray(c), np.ascontiguousarray(c.T).T, wide[:, ::2]):
        np.testing.assert_allclose(dfjk.k_occ(variant), k_den, atol=tol)


def test_k_occ_closed_shell_fock_reproduces_rhf(water):
    mol, bs, ints, dfjk = water
    r = ferric.run_rhf(
        mol, bs, df_j_aux=JK, df_k_aux=JK, energy_conv=1e-11, density_conv=1e-9
    )
    nocc = ints.nelec // 2
    c = r.mo_coefficients()[:, :nocc]
    d = 2.0 * c @ c.T
    h = ints.hcore()
    f = h + dfjk.j(d) - 0.5 * dfjk.k_occ(np.sqrt(2.0) * c)
    e = 0.5 * float(np.sum(d * (h + f))) + ints.nuclear_repulsion()
    assert e == pytest.approx(r.energy, abs=1e-8)


def test_k_occ_refuses_bad_input(water):
    _, _, ints, dfjk = water
    with pytest.raises(ValueError, match="rows"):
        dfjk.k_occ(np.ones((ints.nao + 1, 2)))
    bad = np.ones((ints.nao, 2))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        dfjk.k_occ(bad)
