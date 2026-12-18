"""`AoIntegrals.j`: the J-only integral-direct build.

The anchors: J from `j()` equals `jk()`'s J (the fused J+K direct build) and
the dense contraction of `eri()`, for every operator and screening kind, for a
symmetric density, a stack, and two waters far apart (where the distance-aware
CSB screen has most to drop). `hermi` follows `jk`, and the call refuses what
`jk` refuses.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"

DIMER = """6

O 0.0 0.0 0.0
H 0.0 0.757 0.587
H 0.0 -0.757 0.587
O 0.0 0.0 9.0
H 0.0 0.757 9.587
H 0.0 -0.757 9.587
"""

OPERATORS = [("coulomb", None), ("erf", 0.4), ("erfc", 0.4)]
SCREENINGS = ["schwarz", "csb", "csam"]
TOL = 1e-10


def _system(xyz: str):
    mol = ferric.Molecule.from_xyz_string(xyz)
    bs = ferric.BasisSet.bundled("def2-svp")
    return mol, bs, ferric.AoIntegrals(mol, bs)


@pytest.fixture(scope="module")
def water():
    mol, bs, ints = _system(WATER)
    return ints, ferric.run_rhf(mol, bs).density()


@pytest.fixture(scope="module")
def dimer():
    mol, bs, ints = _system(DIMER)
    return ints, ferric.run_rhf(mol, bs).density()


def _skip_csam_erfc(operator: str, screening: str) -> None:
    if screening == "csam" and operator == "erfc":
        pytest.skip("csam is refused for erfc (tested separately)")


@pytest.mark.parametrize("operator,omega", OPERATORS)
@pytest.mark.parametrize("screening", SCREENINGS)
def test_j_equals_jk_j(water, operator, omega, screening):
    _skip_csam_erfc(operator, screening)
    ints, d = water
    j = ints.j(d, operator, omega, 1e-12, screening=screening)
    j_jk, _ = ints.jk(d, operator, omega, 1e-12, screening=screening)
    assert j.shape == j_jk.shape
    np.testing.assert_allclose(j, j_jk, rtol=0, atol=TOL)
    # Not vacuous: J is O(1), far above the tolerance.
    assert np.abs(j).max() > 1e-2


@pytest.mark.parametrize("operator,omega", OPERATORS)
@pytest.mark.parametrize("screening", SCREENINGS)
def test_far_separated_dimer_matches_jk_and_the_dense_contraction(
    dimer, operator, omega, screening
):
    _skip_csam_erfc(operator, screening)
    ints, d = dimer
    j = ints.j(d, operator, omega, 1e-12, screening=screening)
    j_jk, _ = ints.jk(d, operator, omega, 1e-12, screening=screening)
    np.testing.assert_allclose(j, j_jk, rtol=0, atol=TOL)
    g = ints.eri(operator=operator, omega=omega)
    np.testing.assert_allclose(j, np.einsum("pqrs,rs->pq", g, d), rtol=0, atol=1e-9)


@pytest.mark.parametrize("operator,omega", OPERATORS)
@pytest.mark.parametrize("screening", ["schwarz", "csb"])
def test_stack_equals_each_density_alone_and_jk(dimer, operator, omega, screening):
    ints, d = dimer
    rng = np.random.default_rng(7)
    n = ints.nao
    noise = rng.standard_normal((n, n))
    d2 = (
        0.3
        * (noise + noise.T)
        * np.exp(-0.2 * np.abs(np.subtract.outer(range(n), range(n))))
    )
    stack = np.stack([d, d2, 0.5 * d - d2])
    js = ints.j(stack, operator, omega, 1e-12, screening=screening)
    assert js.shape == stack.shape
    for i in range(3):
        one = ints.j(stack[i], operator, omega, 1e-12, screening=screening)
        np.testing.assert_array_equal(js[i], one)
        j_jk, _ = ints.jk(stack[i], operator, omega, 1e-12, screening=screening)
        np.testing.assert_allclose(js[i], j_jk, rtol=0, atol=TOL)
    # A stack of one keeps its leading axis; an empty one is empty.
    assert ints.j(stack[:1], operator, omega).shape == (1, n, n)
    assert ints.j(stack[:0], operator, omega).shape == (0, n, n)


def test_j_is_linear_in_the_density(dimer):
    ints, d = dimer
    j1 = ints.j(d, "erfc", 0.3, 1e-12, screening="csb")
    j3 = ints.j(3.0 * d, "erfc", 0.3, 1e-12, screening="csb")
    np.testing.assert_allclose(j3, 3.0 * j1, rtol=0, atol=1e-9)


def test_hermi_follows_jk(water):
    ints, d = water
    n = ints.nao
    rng = np.random.default_rng(3)
    g = d + 0.1 * rng.standard_normal((n, n))  # a general real density
    j0 = ints.j(g, hermi=0)
    np.testing.assert_allclose(j0, ints.jk(g, hermi=0)[0], rtol=0, atol=TOL)
    np.testing.assert_allclose(j0, ints.j(0.5 * (g + g.T)), rtol=0, atol=TOL)
    a = 0.5 * (g - g.T)
    np.testing.assert_array_equal(ints.j(a, hermi=2), np.zeros((n, n)))
    # screening applies to a general density too (jk refuses it).
    np.testing.assert_allclose(
        ints.j(g, "erfc", 0.4, hermi=0, screening="csb"),
        ints.jk(g, "erfc", 0.4, hermi=0)[0],
        rtol=0,
        atol=TOL,
    )


def test_refusals(water):
    ints, d = water
    n = ints.nao
    with pytest.raises(ferric.InputError, match="unknown screening"):
        ints.j(d, screening="qqr")
    with pytest.raises(RuntimeError, match="csb"):
        ints.j(d, "erfc", 0.4, screening="csam")
    with pytest.raises(ValueError, match="takes no omega"):
        ints.j(d, "coulomb", 0.4)
    with pytest.raises(ValueError, match="positive finite omega"):
        ints.j(d, "erfc")
    with pytest.raises(ValueError, match="shape"):
        ints.j(np.zeros((n, n + 1)))
    asym = np.zeros((n, n))
    asym[0, 1] = 1.0
    with pytest.raises(ValueError, match="not symmetric"):
        ints.j(asym)
    with pytest.raises(ValueError, match="NaN or inf"):
        ints.j(np.full((n, n), np.nan))


def test_j_is_recorded_in_the_provenance():
    mol, bs, ints = _system(WATER)
    d = ferric.run_rhf(mol, bs).density()
    ints.j(d, "erfc", 0.4, 1e-10, screening="csb")
    uses = [u for u in ints.provenance()["uses"] if u["block"] == "j"]
    assert [u["operator"] for u in uses] == ["erfc omega=0.4"]
    assert uses[0]["approximations"] == [
        {"name": "screening", "detail": "CSB threshold 1e-10 (J only)"}
    ]


@pytest.mark.parametrize("hermi", [1, 2])
def test_csam_erfc_is_refused_even_when_nothing_is_built(water, hermi):
    ints, d = water
    n = ints.nao
    with pytest.raises(RuntimeError, match="csb"):
        ints.j(np.zeros((n, n)), "erfc", 0.4, screening="csam", hermi=hermi)
    with pytest.raises(RuntimeError, match="csb"):
        ints.j(np.zeros((0, n, n)), "erfc", 0.4, screening="csam")
    with pytest.raises(RuntimeError, match="csb"):
        ints.j(d if hermi == 1 else 0 * d, "erfc", 0.4, screening="csam", hermi=hermi)
