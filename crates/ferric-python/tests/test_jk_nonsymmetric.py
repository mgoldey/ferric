"""`jk(D, hermi=)` for non-symmetric densities and density stacks.

`AoIntegrals.jk` and `DfJk.jk` take PySCF's `hermi`: 1 symmetric (checked,
the default), 0 any real density, 2 antisymmetric (checked). The anchors are
independent constructions:

* J/K against an `einsum` on the dense `eri()` tensor (its own quartet loop)
  and the RI fit against `eri3()`/`eri2()`, for random non-symmetric and
  antisymmetric densities, where a symmetrising build gives K of the wrong
  matrix (`K[D]` vs `K[(D + Dᵀ)/2]` differ by `K[A]`, of order one);
* singlet CIS (TDA) excitation energies of water from a dense `A` built
  column by column out of `jk(hermi=0)` of unit transition densities
  `D = C_v E_ai C_oᵀ`, against `A` from `ao2mo` MO integrals and, when PySCF
  is installed, against PySCF's TDA on the same geometry and basis. The
  matvec reads `K[D]ᵀ`, so a K that only saw the symmetric part fails.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
TIGHT = dict(energy_conv=1e-11, density_conv=1e-10)


def _water(basis: str):
    mol = ferric.Molecule.from_xyz_string(WATER)
    bs = ferric.BasisSet.bundled(basis)
    return mol, bs, ferric.AoIntegrals(mol, bs)


def _random(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, n))


def _ref_jk(eri: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.einsum("ijkl,kl->ij", eri, d), np.einsum("ikjl,kl->ij", eri, d)


@pytest.fixture(scope="module")
def water_dz():
    _, _, ints = _water("cc-pvdz")
    return ints, ints.eri()


# ── AoIntegrals.jk ──


def test_hermi0_matches_the_dense_eri_contraction(water_dz):
    ints, eri = water_dz
    d = _random(ints.nao, 1)
    j_ref, k_ref = _ref_jk(eri, d)
    j, k = ints.jk(d, hermi=0)
    np.testing.assert_allclose(j, j_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(k, k_ref, rtol=0, atol=1e-12)
    # Not vacuous: K of the symmetric part is far from K[D].
    _, k_sym = ints.jk(0.5 * (d + d.T))
    assert np.abs(k - k_sym).max() > 1e-2
    np.testing.assert_allclose(j, j.T, atol=1e-13)


def test_hermi2_matches_the_dense_eri_contraction(water_dz):
    ints, eri = water_dz
    r = _random(ints.nao, 2)
    a = r - r.T
    _, k_ref = _ref_jk(eri, a)
    j, k = ints.jk(a, hermi=2)
    assert not j.any()
    np.testing.assert_allclose(k, k_ref, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(k, -k.T)
    assert np.abs(k).max() > 1e-1
    # hermi=0 on the same density gives the same K and a zero J.
    j0, k0 = ints.jk(a, hermi=0)
    np.testing.assert_allclose(k0, k, atol=1e-13)
    assert np.abs(j0).max() < 1e-13


def test_hermi2_refuses_a_density_with_a_symmetric_part(water_dz):
    ints, _ = water_dz
    r = _random(ints.nao, 3)
    a = r - r.T
    with pytest.raises(ValueError, match="not antisymmetric"):
        ints.jk(a + 1e-6 * np.eye(ints.nao), hermi=2)
    with pytest.raises(ValueError, match="not antisymmetric"):
        ints.jk(r + r.T, hermi=2)
    ints.jk(a + 1e-14 * (r + r.T), hermi=2)  # round-off is accepted


def test_hermi1_unchanged_including_its_refusal(water_dz):
    ints, eri = water_dz
    r = _random(ints.nao, 4)
    s = r + r.T
    j1, k1 = ints.jk(s)
    j2, k2 = ints.jk(s, hermi=1)
    np.testing.assert_array_equal(j1, j2)
    np.testing.assert_array_equal(k1, k2)
    assert j1.shape == (ints.nao, ints.nao)
    j_ref, k_ref = _ref_jk(eri, s)
    np.testing.assert_allclose(j1, j_ref, atol=1e-10)
    np.testing.assert_allclose(k1, k_ref, atol=1e-10)
    with pytest.raises(ValueError, match="not symmetric"):
        ints.jk(r)
    with pytest.raises(ValueError, match="not symmetric"):
        ints.jk(r, hermi=1)


def test_bad_hermi_and_shapes_are_refused(water_dz):
    ints, _ = water_dz
    n = ints.nao
    with pytest.raises(ValueError, match="hermi"):
        ints.jk(np.eye(n), hermi=3)
    with pytest.raises(ValueError, match="dimensions"):
        ints.jk(np.zeros(n), hermi=0)
    with pytest.raises(ValueError, match="shape"):
        ints.jk(np.zeros((2, n, n + 1)), hermi=0)
    # An empty stack has no matrix to check: its trailing dims still must be
    # (n, n) (it used to return (0, n, n) arrays).
    for bad in [(0, n, n + 1), (0, n + 1, n), (0, 1, 1)]:
        with pytest.raises(ValueError, match=r"expected \(\d+, \d+\) or \(k,"):
            ints.jk(np.empty(bad), hermi=0)
    j0, k0 = ints.jk(np.empty((0, n, n)), hermi=0)
    assert j0.shape == k0.shape == (0, n, n)
    with pytest.raises(ValueError, match="NaN"):
        ints.jk(np.full((2, n, n), np.nan), hermi=0)
    with pytest.raises(ValueError, match=r"density\[1\] is not symmetric"):
        ints.jk(np.stack([np.eye(n), _random(n, 5)]))


@pytest.mark.parametrize("hermi", [0, 1, 2])
def test_batched_equals_stacked_singles(water_dz, hermi):
    ints, _ = water_dz
    n = ints.nao
    ds = []
    for seed in range(4):
        r = _random(n, 10 + seed)
        ds.append({0: r, 1: r + r.T, 2: r - r.T}[hermi])
    stack = np.stack(ds)
    j, k = ints.jk(stack, hermi=hermi)
    assert j.shape == k.shape == (4, n, n)
    for i, d in enumerate(ds):
        ji, ki = ints.jk(d, hermi=hermi)
        np.testing.assert_allclose(j[i], ji, rtol=0, atol=1e-12)
        np.testing.assert_allclose(k[i], ki, rtol=0, atol=1e-12)
    j0, k0 = ints.jk(stack[:0], hermi=hermi)
    assert j0.shape == k0.shape == (0, n, n)


@pytest.mark.parametrize("operator", ["erf", "erfc"])
@pytest.mark.parametrize("hermi", [0, 2])
def test_range_separated_operators(operator, hermi):
    _, _, ints = _water("cc-pvdz")
    w = 0.4
    eri = ints.eri(operator, omega=w)
    r = _random(ints.nao, 6)
    d = r if hermi == 0 else r - r.T
    j_ref, k_ref = _ref_jk(eri, d)
    j, k = ints.jk(d, operator, omega=w, hermi=hermi)
    np.testing.assert_allclose(k, k_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        j, j_ref if hermi == 0 else 0 * j_ref, rtol=0, atol=1e-12
    )
    # erf + erfc = coulomb for a stack, too.
    other = "erfc" if operator == "erf" else "erf"
    stack = np.stack([d, 2 * d])
    _, ka = ints.jk(stack, operator, omega=w, hermi=hermi)
    _, kb = ints.jk(stack, other, omega=w, hermi=hermi)
    _, kc = ints.jk(stack, hermi=hermi)
    np.testing.assert_allclose(ka + kb, kc, atol=1e-11)


# ── DfJk.jk ──


@pytest.mark.parametrize("hermi", [0, 2])
def test_df_jk_general_density_matches_a_numpy_fit(hermi):
    _, _, ints = _water("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    b = ints.eri3(aux)
    m = ints.eri2(aux)
    r = _random(ints.nao, 7)
    d = r if hermi == 0 else r - r.T
    gamma = np.linalg.solve(m, np.einsum("pkl,kl->p", b, d))
    j_ref = np.einsum("pij,p->ij", b, gamma)
    b_fit = np.linalg.solve(m, b.reshape(len(m), -1)).reshape(b.shape)
    k_ref = np.einsum("pik,pjl,kl->ij", b, b_fit, d)

    df = ints.df_jk(aux)
    with pytest.raises(ValueError, match="expected"):
        df.jk(np.empty((0, ints.nao, ints.nao + 1)), hermi=hermi)
    j, k = df.jk(d, hermi=hermi)
    np.testing.assert_allclose(j, j_ref, rtol=0, atol=1e-9)
    np.testing.assert_allclose(k, k_ref, rtol=0, atol=1e-9)
    assert np.abs(k - k.T).max() > 1e-2  # a genuinely non-symmetric K
    np.testing.assert_array_equal(df.k(d, hermi=hermi), k)
    np.testing.assert_array_equal(df.j(d, hermi=hermi), j)
    # A stack is the stacked singles.
    js, ks = df.jk(np.stack([d, -d, 0.5 * d]), hermi=hermi)
    assert js.shape == ks.shape == (3, ints.nao, ints.nao)
    for i, s in enumerate([1.0, -1.0, 0.5]):
        np.testing.assert_allclose(ks[i], s * k, rtol=0, atol=1e-12)
        np.testing.assert_allclose(js[i], s * j, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="not symmetric"):
        df.jk(r)
    if hermi == 2:
        with pytest.raises(ValueError, match="not antisymmetric"):
            df.jk(r, hermi=2)


# ── physics: singlet CIS (TDA) of water ──


@pytest.fixture(scope="module")
def water_631g():
    mol, bs, ints = _water("6-31g")
    scf = ferric.run_rhf(mol, bs, **TIGHT)
    return mol, bs, ints, scf


def _cis_a_from_jk(ints, c, eps, nocc):
    """Dense singlet TDA A, one column per unit transition density.

    With D = C_v X C_oᵀ (X[a, i]),
    (A x)_ia = Δ_ia x_ia + 2 (C_oᵀ J[D] C_v)_ia − (C_vᵀ K[D] C_o)_ai:
    Σ_jb (ia|jb) x_jb contracts (μν|λσ) with D in either index order, and
    Σ_jb (ij|ab) x_jb = (C_oᵀ K[Dᵀ] C_v)_ia = (C_vᵀ K[D] C_o)_ai.
    All columns go through jk() as ONE (nov, nao, nao) stack.
    """
    co, cv = c[:, :nocc], c[:, nocc:]
    nvir = cv.shape[1]
    nov = nocc * nvir
    dens = np.empty((nov, ints.nao, ints.nao))
    for i in range(nocc):
        for a in range(nvir):
            dens[i * nvir + a] = np.outer(cv[:, a], co[:, i])
    j, k = ints.jk(dens, hermi=0)
    delta = (eps[None, nocc:] - eps[:nocc, None]).ravel()
    amat = np.empty((nov, nov))
    for col in range(nov):
        coul = co.T @ j[col] @ cv  # (i, a)
        exch = (cv.T @ k[col] @ co).T  # (a, i) read as (i, a)
        amat[:, col] = (2.0 * coul - exch).ravel()
    amat[np.diag_indices(nov)] += delta
    return amat


def _cis_a_from_ao2mo(ints, c, eps, nocc):
    co, cv = c[:, :nocc], c[:, nocc:]
    nvir = cv.shape[1]
    ovov = ints.ao2mo(co, cv, co, cv)  # (ia|jb)
    oovv = ints.ao2mo(co, co, cv, cv)  # (ij|ab)
    a4 = 2.0 * ovov - oovv.transpose(0, 2, 1, 3)
    nov = nocc * nvir
    amat = a4.reshape(nov, nov).copy()
    amat[np.diag_indices(nov)] += (eps[None, nocc:] - eps[:nocc, None]).ravel()
    return amat


def test_cis_energies_from_jk_columns_match_ao2mo_and_pyscf(water_631g):
    mol, bs, ints, scf = water_631g
    c = np.asarray(scf.mo_coefficients())
    eps = np.asarray(scf.orbital_energies())
    nocc = ints.nelec // 2
    a_jk = _cis_a_from_jk(ints, c, eps, nocc)
    a_mo = _cis_a_from_ao2mo(ints, c, eps, nocc)
    np.testing.assert_allclose(a_jk, a_jk.T, atol=1e-11)
    np.testing.assert_allclose(a_jk, a_mo, rtol=0, atol=1e-11)
    w = np.linalg.eigvalsh(a_jk)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(a_mo), rtol=0, atol=1e-11)
    assert 0.2 < w[0] < 0.5  # water's first singlet, ~8-9 eV

    # Symmetrising K (the old refusal's alternative) gives other roots.
    co, cv = c[:, :nocc], c[:, nocc:]
    d = np.outer(cv[:, 0], co[:, -1])
    _, k_gen = ints.jk(d, hermi=0)
    _, k_sym = ints.jk(0.5 * (d + d.T))
    assert np.abs(cv.T @ (k_gen - k_sym) @ co).max() > 1e-3

    pyscf = pytest.importorskip("pyscf")
    from pyscf import gto, scf as pscf, tdscf

    pmol = gto.M(
        atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467",
        basis="6-31g",
        unit="Angstrom",
        verbose=0,
    )
    mf = pscf.RHF(pmol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert abs(mf.e_tot - scf.energy) < 1e-8, (mf.e_tot, scf.energy)
    td = tdscf.TDA(mf)
    td.nstates = 5
    td.conv_tol = 1e-10
    td.kernel()
    np.testing.assert_allclose(w[:5], np.sort(td.e), rtol=0, atol=1e-6)
    del pyscf
