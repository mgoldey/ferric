"""`AoIntegrals`: ferric's AO integrals and J/K build as numpy arrays.

The anchors are independent constructions, not self-consistency:

* a ~20-line numpy SCF on `hcore()` + `jk()` reproduces `run_rhf`, which
  assembles its Fock matrix inside Rust;
* `jk()` (the production Schwarz-screened direct build) equals J/K contracted
  from `eri()` (a separate dense quartet loop with its own 8-fold scatter);
* `erf + erfc == coulomb` for every operator-taking method;
* density fitting from `eri3()`/`eri2()` approaches the exact Coulomb energy
  from BELOW (the Coulomb-metric fit is variational), so a wrong metric or a
  transposed tensor shows up as a sign, not only a magnitude.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"


def _water(basis: str):
    mol = ferric.Molecule.from_xyz_string(WATER)
    bs = ferric.BasisSet.bundled(basis)
    return mol, bs, ferric.AoIntegrals(mol, bs)


def _scf_density(basis: str) -> tuple[ferric.AoIntegrals, np.ndarray]:
    """A converged density from run_rhf, for tests that only need some D."""
    mol, bs, ints = _water(basis)
    return ints, ferric.run_rhf(mol, bs, energy_conv=1e-10, density_conv=1e-9).density()


def _numpy_rhf(ints: ferric.AoIntegrals) -> tuple[float, np.ndarray]:
    """Plain Roothaan iterations with no DIIS, built only from the blocks."""
    s, h = ints.overlap(), ints.hcore()
    w, v = np.linalg.eigh(s)
    x = v / np.sqrt(w)  # S^{-1/2}-style orthogonalizer
    nocc = ints.nelec // 2
    d = np.zeros_like(s)
    for it in range(200):
        j, k = ints.jk(d)
        f = h + j - 0.5 * k
        _, c = np.linalg.eigh(x.T @ f @ x)
        c = x @ c
        d_new = 2.0 * c[:, :nocc] @ c[:, :nocc].T
        if np.abs(d_new - d).max() < 1e-10:
            d = d_new
            break
        d = 0.5 * (d + d_new) if it > 100 else d_new
    else:
        pytest.fail("numpy Roothaan loop did not converge")
    j, k = ints.jk(d)
    e = 0.5 * np.sum(d * (2.0 * h + j - 0.5 * k)) + ints.nuclear_repulsion()
    return e, d


@pytest.mark.parametrize("basis", ["sto-3g", "cc-pvdz"])
def test_numpy_scf_on_the_blocks_reproduces_run_rhf(basis):
    mol, bs, ints = _water(basis)
    e_np, d = _numpy_rhf(ints)
    r = ferric.run_rhf(mol, bs, energy_conv=1e-10, density_conv=1e-9)
    assert abs(e_np - r.energy) < 1e-9
    assert np.trace(d @ ints.overlap()) == pytest.approx(ints.nelec, abs=1e-9)


def test_numpy_scf_includes_the_ecp():
    # Iodine carries a def2 ECP: hcore() must add V_ECP and nelec must count
    # valence electrons only, exactly as run_rhf does.
    mol = ferric.Molecule.from_xyz_string("2\n\nH 0 0 0\nI 0 0 1.609\n")
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    assert ints.ecp() is not None
    assert ints.nelec == 1 + 25
    np.testing.assert_allclose(
        ints.hcore(), ints.kinetic() + ints.nuclear() + ints.ecp(), atol=1e-12
    )
    e_np, _ = _numpy_rhf(ints)
    r = ferric.run_rhf(mol, bs, energy_conv=1e-10, density_conv=1e-9)
    assert abs(e_np - r.energy) < 1e-8


def test_no_ecp_basis_reports_none():
    _, _, ints = _water("sto-3g")
    assert ints.ecp() is None
    np.testing.assert_allclose(
        ints.hcore(), ints.kinetic() + ints.nuclear(), atol=1e-14
    )


@pytest.mark.parametrize("basis", ["sto-3g", "cc-pvdz"])
def test_jk_matches_the_dense_eri_contraction(basis):
    ints, d = _scf_density(basis)
    eri = ints.eri()
    j, k = ints.jk(d)
    np.testing.assert_allclose(j, np.einsum("ijkl,kl->ij", eri, d), atol=1e-10)
    np.testing.assert_allclose(k, np.einsum("ikjl,kl->ij", eri, d), atol=1e-10)


def test_eri_has_eightfold_symmetry_and_positive_diagonal():
    _, _, ints = _water("cc-pvdz")
    eri = ints.eri()
    for perm in [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)]:
        np.testing.assert_array_equal(eri, eri.transpose(perm))
    n = ints.nao
    pair = eri.reshape(n * n, n * n)
    # (μν|λσ) as a pair matrix is positive semidefinite (Coulomb kernel).
    assert np.linalg.eigvalsh(pair).min() > -1e-10


def test_erf_plus_erfc_is_coulomb():
    _, _, ints = _water("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    w = 0.4
    np.testing.assert_allclose(
        ints.eri("erf", omega=w) + ints.eri("erfc", omega=w), ints.eri(), atol=1e-12
    )
    np.testing.assert_allclose(
        ints.eri3(aux, "erf", omega=w) + ints.eri3(aux, "erfc", omega=w),
        ints.eri3(aux),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ints.eri2(aux, "erf", omega=w) + ints.eri2(aux, "erfc", omega=w),
        ints.eri2(aux),
        atol=1e-12,
    )
    _, d = _scf_density("cc-pvdz")
    j_lr, k_lr = ints.jk(d, "erf", omega=w)
    j_sr, k_sr = ints.jk(d, "erfc", omega=w)
    j, k = ints.jk(d)
    np.testing.assert_allclose(j_lr + j_sr, j, atol=1e-10)
    np.testing.assert_allclose(k_lr + k_sr, k, atol=1e-10)


def test_density_fitted_coulomb_energy_is_a_lower_bound():
    ints, d = _scf_density("cc-pvdz")
    j, _ = ints.jk(d)
    e_j = 0.5 * np.sum(d * j)
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    b = ints.eri3(aux)  # (P|μν)
    metric = ints.eri2(aux)  # (P|Q)
    assert b.shape == (metric.shape[0], ints.nao, ints.nao)
    np.testing.assert_allclose(b, b.transpose(0, 2, 1), atol=0)
    gamma = np.einsum("pij,ij->p", b, d)
    e_j_fit = 0.5 * gamma @ np.linalg.solve(metric, gamma)
    assert e_j_fit <= e_j + 1e-12
    assert (e_j - e_j_fit) / e_j < 1e-4


def _ao_shell(ints: ferric.AoIntegrals) -> np.ndarray:
    """Shell index of every AO, from `shell_offsets()`."""
    offs = ints.shell_offsets()
    return np.repeat(np.arange(len(offs) - 1), np.diff(offs))


@pytest.mark.parametrize(
    "operator,omega", [("coulomb", None), ("erf", 0.4), ("erfc", 0.4)]
)
def test_schwarz_is_the_tight_cauchy_schwarz_bound(operator, omega):
    """`schwarz()` against the dense `eri()`: each Q[i, j]**2 is the largest
    diagonal (μν|μν) in its shell pair (tight), and Q⊗Q bounds every element."""
    _, _, ints = _water("def2-svp")
    sh = _ao_shell(ints)
    nsh = sh[-1] + 1
    q = ints.schwarz(operator=operator, omega=omega)
    assert q.shape == (nsh, nsh)
    np.testing.assert_array_equal(q, q.T)
    eri = ints.eri(operator=operator, omega=omega)
    diag = np.abs(np.einsum("abab->ab", eri))
    want = np.zeros((nsh, nsh))
    np.maximum.at(want, (sh[:, None], sh[None, :]), diag)
    np.testing.assert_allclose(q**2, want, rtol=1e-12, atol=1e-15)
    q_ao = q[sh[:, None], sh[None, :]]
    bound = q_ao[:, :, None, None] * q_ao[None, None, :, :]
    assert np.all(np.abs(eri) <= bound * (1 + 1e-12) + 1e-15)


def test_schwarz_bounds_the_three_index_tensor():
    """Q[i, j] * sqrt((P|P)) bounds every (P|μν): the screen DF-J storage needs."""
    _, _, ints = _water("def2-svp")
    aux = ferric.BasisSet.bundled("def2-universal-jkfit")
    sh = _ao_shell(ints)
    q_ao = ints.schwarz()[sh[:, None], sh[None, :]]
    q_aux = np.sqrt(np.abs(np.diag(ints.eri2(aux))))
    b = ints.eri3(aux)
    assert np.all(np.abs(b) <= q_aux[:, None, None] * q_ao[None] * (1 + 1e-12) + 1e-15)


def _shell_reduce(ufunc, values, sh, init):
    """Reduce an AO-pair array to shell pairs with `ufunc` (max or min)."""
    nsh = sh[-1] + 1
    out = np.full((nsh, nsh), init)
    ufunc.at(out, (sh[:, None], sh[None, :]), values)
    return out


@pytest.mark.parametrize("basis,nao", [("def2-svp", 24), ("6-31g*", 19)])
def test_csam_x_matches_its_definition(basis, nao):
    """`csam_x()` against the dense `eri()`: off the diagonal,
    X[i, j] = min(1, max |(μμ|νν)| / min n_μ n_ν) over the shell pair, with
    n_μ = sqrt((μμ|μμ)) and an exact unit diagonal. 6-31G* has Cartesian d
    shells, whose functions have unequal norms: there this definition differs
    from the max of per-pair ratios, and the test asserts that it does."""
    _, _, ints = _water(basis)
    assert ints.nao == nao  # 19 = Cartesian d on O; spherical would be 18
    sh = _ao_shell(ints)
    nsh = sh[-1] + 1
    x = ints.csam_x()
    assert x.shape == (nsh, nsh)
    np.testing.assert_array_equal(x, x.T)
    np.testing.assert_array_equal(np.diag(x), 1.0)
    coul = np.abs(np.einsum("aabb->ab", ints.eri()))
    norm = np.sqrt(np.diag(coul))
    num = _shell_reduce(np.maximum, coul, sh, 0.0)
    den = _shell_reduce(np.minimum, np.outer(norm, norm), sh, np.inf)
    want = np.minimum(1.0, num / den)
    np.fill_diagonal(want, 1.0)
    np.testing.assert_allclose(x, want, rtol=1e-12, atol=1e-15)
    assert np.all((x >= 0.0) & (x <= 1.0))
    per_pair_max = _shell_reduce(np.maximum, coul / np.outer(norm, norm), sh, 0.0)
    np.fill_diagonal(per_pair_max, 1.0)
    if basis == "6-31g*":
        assert not np.allclose(x, per_pair_max, rtol=1e-12, atol=1e-15)


def test_csam_x_refuses_erfc_and_names_csb():
    _, _, ints = _water("def2-svp")
    with pytest.raises(RuntimeError, match="csb"):
        ints.csam_x(operator="erfc", omega=0.4)


@pytest.mark.parametrize(
    "operator,omega", [("coulomb", None), ("erfc", 0.4), ("erf", 0.4)]
)
def test_csb_m_matches_its_definition_and_bounds_every_integral(operator, omega):
    """`csb_m()` is sqrt(max |(μμ|νν)|) over each shell pair, and with
    `schwarz()` of the same operator, min(Q Q, M M, M M) bounds every
    |(μν|λσ)| of the dense `eri()` (Thompson & Ochsenfeld 2017, Eq. 8)."""
    _, _, ints = _water("def2-svp")
    sh = _ao_shell(ints)
    nsh = sh[-1] + 1
    m = ints.csb_m(operator=operator, omega=omega)
    assert m.shape == (nsh, nsh)
    np.testing.assert_array_equal(m, m.T)
    g = ints.eri(operator=operator, omega=omega)
    want = np.sqrt(_shell_reduce(np.maximum, np.abs(np.einsum("aabb->ab", g)), sh, 0.0))
    np.testing.assert_allclose(m, want, rtol=1e-10, atol=1e-14)
    q = ints.schwarz(operator=operator, omega=omega)
    a, b = sh[:, None, None, None], sh[None, :, None, None]
    c, d = sh[None, None, :, None], sh[None, None, None, :]
    bound = np.minimum(
        q[a, b] * q[c, d], np.minimum(m[a, c] * m[b, d], m[a, d] * m[b, c])
    )
    assert np.all(np.abs(g) <= bound * (1 + 1e-10) + 1e-14)


def test_dipole_shifts_by_origin_times_overlap():
    _, _, ints = _water("cc-pvdz")
    origin = (0.3, -1.1, 2.0)
    d0, d1 = ints.dipole(), ints.dipole(origin)
    s = ints.overlap()
    for axis in range(3):
        np.testing.assert_allclose(d1[axis], d0[axis] - origin[axis] * s, atol=1e-12)


def test_overlap_with():
    """Cross overlap: the same basis gives S; two bases are transposes of each
    other; the minimal-basis projection of a minimal AO reproduces its norm."""
    mol, bs, ints = _water("cc-pvdz")
    np.testing.assert_allclose(ints.overlap_with(bs), ints.overlap(), atol=1e-14)
    small = ferric.BasisSet.bundled("sto-3g")
    small_ints = ferric.AoIntegrals(mol, small)
    cross = ints.overlap_with(small)
    assert cross.shape == (24, 7)
    np.testing.assert_allclose(cross, small_ints.overlap_with(bs).T, atol=1e-14)
    # P = S^-1 S_xs projects sto-3g into cc-pVDZ; <k|P|k> <= <k|k> = 1, and a
    # 1s function is almost exactly representable in cc-pVDZ.
    proj = np.einsum("mk,mk->k", cross, np.linalg.solve(ints.overlap(), cross))
    assert np.all(proj <= 1.0 + 1e-12) and proj[0] > 0.99
    # The second basis is recorded beside the block, not as an RI `aux`, and
    # each second basis is its own configuration.
    uses = [u for u in ints.provenance()["uses"] if u["block"] == "overlap_with"]
    assert len(uses) == 2
    assert all(u["aux"] is None for u in uses)
    details = sorted(
        a["detail"].lower()
        for u in uses
        for a in u["approximations"]
        if a["name"] == "second_basis"
    )
    assert details[0].startswith("cc-pvdz") and details[1].startswith("sto-3g")


def test_overlap_with_refuses_a_basis_missing_an_element():
    """6-311++G** has no He: refused, as AoIntegrals(mol, other) refuses it,
    rather than returning the H columns alone."""
    mol = ferric.Molecule.from_arrays(["H", "He"], [[0, 0, 0], [0, 0, 1.5]], charge=1)
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("sto-3g"))
    other = ferric.BasisSet.bundled("6-311++g**")
    with pytest.raises(Exception) as direct:
        ferric.AoIntegrals(mol, other)
    with pytest.raises(type(direct.value)):
        ints.overlap_with(other)


def test_ao_bookkeeping():
    _, _, ints = _water("cc-pvdz")
    offsets = ints.shell_offsets()
    atoms = ints.ao_atoms()
    assert offsets[0] == 0 and offsets[-1] == len(atoms) == ints.nao == 24
    assert len(ints.shell_atoms()) == len(offsets) - 1
    for i, atom in enumerate(ints.shell_atoms()):
        assert set(atoms[offsets[i] : offsets[i + 1]]) == {atom}
    assert sorted(set(atoms)) == [0, 1, 2]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"operator": "yukawa"}, "unknown operator"),
        ({"operator": "erf"}, "positive finite omega"),
        ({"operator": "erfc", "omega": -1.0}, "positive finite omega"),
        ({"operator": "coulomb", "omega": 0.4}, "takes no omega"),
    ],
)
def test_operator_kwargs_are_strict(kwargs, match):
    _, _, ints = _water("sto-3g")
    with pytest.raises(ValueError, match=match):
        ints.eri(**kwargs)
    with pytest.raises(ValueError, match=match):
        ints.jk(np.zeros((ints.nao, ints.nao)), **kwargs)


WATER_PAIR = """6

O 0.0 0.0 0.0
H 0.0 0.757 0.587
H 0.0 -0.757 0.587
O 0.0 0.0 9.0
H 0.0 0.757 9.587
H 0.0 -0.757 9.587
"""


@pytest.mark.parametrize("operator,omega", [("coulomb", None), ("erfc", 0.4)])
def test_jk_csb_screening_agrees_with_the_dense_contraction(operator, omega):
    """`jk(screening="csb")` drops quartets by a rigorous bound, so on two
    waters 9 A apart its J/K match the dense contraction to the threshold."""
    mol = ferric.Molecule.from_xyz_string(WATER_PAIR)
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    d = ferric.run_rhf(mol, bs).density()
    g = ints.eri(operator=operator, omega=omega)
    j_ref = np.einsum("pqrs,rs->pq", g, d)
    k_ref = np.einsum("prqs,rs->pq", g, d)
    j, k = ints.jk(d, operator, omega, 1e-12, screening="csb")
    np.testing.assert_allclose(j, j_ref, rtol=0, atol=1e-9)
    np.testing.assert_allclose(k, k_ref, rtol=0, atol=1e-9)


def test_jk_screening_refusals():
    _, _, ints = _water("def2-svp")
    d = np.eye(ints.nao)
    with pytest.raises(ferric.InputError, match="unknown screening"):
        ints.jk(d, screening="qqr")
    with pytest.raises(ferric.InputError, match="single symmetric"):
        ints.jk(np.stack([d, d]), screening="csb")
    with pytest.raises(RuntimeError, match="csb"):
        ints.jk(d, "erfc", 0.4, screening="csam")


def test_jk_rejects_bad_densities():
    _, _, ints = _water("sto-3g")
    n = ints.nao
    with pytest.raises(ValueError, match="shape"):
        ints.jk(np.zeros((n, n + 1)))
    asym = np.zeros((n, n))
    asym[0, 1] = 1.0
    with pytest.raises(ValueError, match="not symmetric"):
        ints.jk(asym)
    with pytest.raises(ValueError, match="NaN or inf"):
        ints.jk(np.full((n, n), np.nan))


def test_dense_eri_refuses_above_the_memory_cap():
    _, _, ints = _water("cc-pvdz")
    with pytest.raises(ValueError, match="max_gb"):
        ints.eri(max_gb=1e-6)


# ── einsum ──

_RNG = np.random.default_rng(7)

EINSUM_CASES = [
    ("ij,jk->ik", (3, 4), (4, 5)),
    ("ijcd,abcd->ijab", (2, 3, 4, 5), (3, 2, 4, 5)),
    ("ij,kl->ijkl", (2, 3), (4, 2)),
    ("kij,kij->ij", (5, 3, 4), (5, 3, 4)),
    ("pij,qij->pq", (3, 4, 5), (2, 4, 5)),
    ("ijk,kl->jil", (2, 3, 4), (4, 5)),
    ("kij,kji->ji", (4, 2, 3), (4, 3, 2)),
]


@pytest.mark.parametrize("spec, sa, sb", EINSUM_CASES)
def test_einsum_matches_numpy(spec, sa, sb):
    a, b = _RNG.standard_normal(sa), _RNG.standard_normal(sb)
    got = ferric.einsum(spec, a, b, scale=-0.5)
    np.testing.assert_allclose(
        got, -0.5 * np.einsum(spec, a, b), rtol=1e-13, atol=1e-13
    )


# Batched shapes past the engine's thresholds (crates/ferric-tensors/src/einsum.rs:
# GEMM_K_BLOCK 128, PAR_GEMM_MIN_FLOPS 4M), so the binding reaches each batched
# branch rewritten in 2cb03e07f, not only the small serial one above.
EINSUM_BATCHED_LARGE = [
    ("kij,kij->ij", (300, 4, 3), (300, 4, 3)),  # batched dot, long contraction
    ("bij,bjk->bik", (64, 40, 150), (64, 150, 40)),  # rayon over the batch axis
    ("bij,bjk->bik", (2, 120, 200), (2, 200, 120)),  # banded GEMM per slice
    ("ibj,bjk->bik", (6, 3, 140), (3, 140, 5)),  # batch axis not leading
]


@pytest.mark.parametrize("spec, sa, sb", EINSUM_BATCHED_LARGE)
def test_einsum_batched_large_matches_numpy(spec, sa, sb):
    a, b = _RNG.standard_normal(sa), _RNG.standard_normal(sb)
    ref = -0.5 * np.einsum(spec, a, b)
    got = ferric.einsum(spec, a, b, scale=-0.5)
    # Summation order differs from numpy over up to 300 terms of O(1): 1e-12.
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_einsum_scalar_spec_returns_a_float():
    a, b = _RNG.standard_normal((3, 4)), _RNG.standard_normal((3, 4))
    got = ferric.einsum("ij,ij->", a, b)
    assert isinstance(got, float)
    assert got == pytest.approx(np.sum(a * b), rel=1e-13)


def test_einsum_accepts_non_contiguous_views():
    a = _RNG.standard_normal((5, 4)).T  # Fortran-ordered view
    b = _RNG.standard_normal((6, 5))[::2]  # strided rows
    np.testing.assert_allclose(ferric.einsum("ij,kj->ik", a, b), a @ b.T, rtol=1e-13)


def test_einsum_builds_j_from_the_dense_eri():
    ints, d = _scf_density("sto-3g")
    j, _ = ints.jk(d)
    np.testing.assert_allclose(
        ferric.einsum("ijkl,kl->ij", ints.eri(), d), j, atol=1e-10
    )


@pytest.mark.parametrize(
    "spec, sa, sb, match",
    [
        ("ij,jk", (3, 4), (4, 5), "->"),
        ("ii,ij->j", (3, 3), (3, 4), "repeated"),
        ("ij,jk->ki", (3, 4), (4, 5), "listed as"),
        ("ij,jk->ik", (3, 4), (5, 6), "extent"),
        ("ijk,jk->i", (3, 4), (4, 5), "axes"),
    ],
)
def test_einsum_errors_are_value_errors(spec, sa, sb, match):
    with pytest.raises(ValueError, match=match):
        ferric.einsum(spec, np.ones(sa), np.ones(sb))


@pytest.mark.parametrize(
    "spec, sa, sb",
    [
        ("ij,jk->ik", (0, 3), (3, 4)),
        ("ij,jk->ik", (2, 0), (0, 4)),
        ("kij,kij->ij", (0, 2, 3), (0, 2, 3)),
        ("ij,ij->", (0, 3), (0, 3)),
        ("bij,bjk->bik", (0, 3, 4), (0, 4, 5)),  # empty batch
        ("bij,bjk->bik", (2, 0, 4), (2, 4, 5)),  # empty left free
        ("bij,bjk->bik", (2, 3, 0), (2, 0, 5)),  # empty contraction
    ],
)
def test_einsum_zero_extent_operands_give_zeros(spec, sa, sb):
    # Used to panic in the GEMM reshape (CodeRabbit, PR #594).
    got = ferric.einsum(spec, np.ones(sa), np.ones(sb), scale=2.0)
    ref = 2.0 * np.einsum(spec, np.ones(sa), np.ones(sb))
    assert np.shape(got) == np.shape(ref)
    np.testing.assert_array_equal(got, ref)


# ── einsum with three or more operands (left-to-right chain) ──
#
# Bar, derived: the chain and numpy.einsum evaluate the same sums of products
# in different orders. Each output element is a sum of m terms of three
# factors; both results are within gamma_(m+2) * S of the exact value, where
# S = the same contraction on |a|,|b|,|c| and gamma_n = n*u/(1-n*u),
# u = 2**-53. The chain sums over j (n1 terms) then k (n2 terms), so the
# summation depth is n1 + n2 and the difference is at most
# 2 * (n1 + n2 + 2) * u * S (the 2 covers both codes; 1/(1-n*u) < 2).
_U = 2.0**-53


def _chain_ops(shapes):
    return [_RNG.standard_normal(s) for s in shapes]


def _assert_within_chain_bar(spec, ops, depth, scale=1.0):
    got = ferric.einsum(spec, *ops, scale=scale)
    ref = scale * np.einsum(spec, *ops)
    s_abs = abs(scale) * np.einsum(spec, *[np.abs(o) for o in ops])
    bar = 2 * (depth + 2) * _U * s_abs
    assert np.all(np.abs(got - ref) <= bar)
    # The bar is not vacuous: it is far below the data scale.
    assert np.max(bar) < 1e-10 * np.max(np.abs(ref))


def test_einsum_three_operands_matches_numpy_to_the_derived_bar():
    ops = _chain_ops([(6, 40), (40, 50), (50, 7)])
    _assert_within_chain_bar("ij,jk,kl->il", ops, 40 + 50, scale=-0.5)


def test_einsum_four_operands_matches_numpy_to_the_derived_bar():
    ops = _chain_ops([(5, 30), (30, 20), (20, 25), (25, 8)])
    _assert_within_chain_bar("ij,jk,kl,lm->im", ops, 30 + 20 + 25)


def test_einsum_chain_is_left_to_right_not_reassociated():
    # (A.B).C, evaluated here by two binary calls, must equal the chain
    # bitwise: the intermediate carries (batch, left-free, right-free) = "il"
    # for step one, so the final step is the same binary call.
    a, b, c = _chain_ops([(6, 40), (40, 50), (50, 7)])
    ab = ferric.einsum("ij,jk->ik", a, b)
    assert np.array_equal(
        ferric.einsum("ij,jk,kl->il", a, b, c), ferric.einsum("ik,kl->il", ab, c)
    )


def test_einsum_chain_keeps_an_index_a_later_operand_carries():
    # j is shared by the first two operands and by the third: it is a batch
    # index of step one, summed only in step two.
    a, b, c = _chain_ops([(4, 9), (9, 5), (9, 3)])
    got = ferric.einsum("ij,jk,jl->ikl", a, b, c)
    ref = np.einsum("ij,jk,jl->ikl", a, b, c)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_einsum_scalar_chain_returns_a_float():
    a, b, c = _chain_ops([(3, 4), (4, 5), (3, 5)])
    got = ferric.einsum("ij,jk,ik->", a, b, c)
    assert isinstance(got, float)
    assert got == pytest.approx(np.einsum("ij,jk,ik->", a, b, c), rel=1e-13)


@pytest.mark.parametrize(
    "spec, shapes, match",
    [
        ("ij,jk,kl->li", [(2, 3), (3, 4), (4, 5)], "step 2"),  # group order
        ("ij,jk,kl->il", [(2, 3), (3, 4), (5, 5)], "extent 4"),  # extent
        ("ij,jk,kl->il", [(2, 3), (3, 4)], "3 input terms but 2 operands"),
        ("ij,jk,kl->il", [(2, 3), (3, 4), (4,)], "operand 2 has 1 axes"),
        ("ij,jk,kl->l", [(2, 3), (3, 4), (4, 5)], "step 1"),  # i dropped: a sum
        ("ii,jk,kl->jl", [(2, 2), (3, 4), (4, 5)], "repeated"),
    ],
)
def test_einsum_chain_refusals_name_the_reason(spec, shapes, match):
    ops = [np.ones(s) for s in shapes]
    with pytest.raises(ValueError, match=match):
        ferric.einsum(spec, *ops)


OCTANE = Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "alkane_8.xyz"


def test_link_k_csb_matches_jk_with_fewer_quartets():
    """On a chain the short-range kernel dies before the density does, so CSB
    (which sees the bra-ket distance) computes fewer erfc quartets than
    Schwarz; both stay on the dense-contraction K."""
    mol = ferric.Molecule.from_xyz(str(OCTANE))
    bs = ferric.BasisSet.bundled("6-31g")
    ints = ferric.AoIntegrals(mol, bs)
    d = ferric.run_rhf(mol, bs, energy_conv=1e-9, density_conv=1e-7).density()
    _, k_ref = ints.jk(d, "erfc", 1.0, 1e-14)
    k_sz, st_sz = ints.link_k(d, "erfc", 1.0, 1e-10)
    k_csb, st_csb = ints.link_k(d, "erfc", 1.0, 1e-10, screening="csb")
    assert st_csb["quartets"] < st_sz["quartets"]
    for k in (k_sz, k_csb):
        np.testing.assert_allclose(k, k_ref, rtol=0, atol=1e-8)


@pytest.mark.parametrize("operator, omega", [("coulomb", None), ("erf", 0.3)])
def test_link_k_csam_matches_jk_with_no_more_quartets(operator, omega):
    """CSAM is an estimate, not a bound, but at 1e-10 its K stays on the
    dense contraction; it engages (no more quartets than Schwarz, strictly
    fewer on a chain) rather than being ignored."""
    mol = ferric.Molecule.from_xyz(str(OCTANE))
    bs = ferric.BasisSet.bundled("6-31g")
    ints = ferric.AoIntegrals(mol, bs)
    d = ferric.run_rhf(mol, bs, energy_conv=1e-9, density_conv=1e-7).density()
    _, k_ref = ints.jk(d, operator, omega, 1e-14)
    k_sz, st_sz = ints.link_k(d, operator, omega, 1e-10)
    k_csam, st_csam = ints.link_k(d, operator, omega, 1e-10, screening="csam")
    assert st_csam["quartets"] < st_sz["quartets"]
    np.testing.assert_allclose(k_csam, k_ref, rtol=0, atol=1e-8)


def test_link_k_pair_list_sees_the_density_scale():
    """LinK's pair list is judged without D. One s shell with D = [[2]] and
    thresh between e and 2e (e = (ss|ss)): unscaled, the only pair would fail
    `e > thresh` and K would be 0; the true K is 2e."""
    mol = ferric.Molecule.from_xyz_string("1\n\nHe 0 0 0\n")
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("sto-3g"))
    e = float(ints.eri()[0, 0, 0, 0])
    k, _ = ints.link_k(np.array([[2.0]]), thresh=1.5 * e)
    np.testing.assert_allclose(k, [[2.0 * e]], rtol=1e-12)


def test_link_k_refusals():
    ints, d = _scf_density("sto-3g")
    with pytest.raises(ValueError, match="screening"):
        ints.link_k(d, screening="qq")
    with pytest.raises(ValueError, match="csb"):
        ints.link_k(d, "erfc", 1.0, screening="csam")
    with pytest.raises(ValueError, match="symmetric"):
        ints.link_k(d + np.triu(np.ones_like(d), 1))
