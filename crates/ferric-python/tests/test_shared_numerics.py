"""Gauss-Legendre points, Becke weights, Löwdin orthonormalization, the Cayley
rotation and the thread-independent sum, each against its definition."""

import ferric
import numpy as np
import pytest


@pytest.mark.parametrize("n", [1, 2, 7, 24, 64])
def test_gauss_legendre_is_exact_to_degree_2n_minus_1(n):
    x, w = (np.array(v) for v in ferric.gauss_legendre(n))
    assert np.all(np.diff(x) > 0) and np.array_equal(x, -x[::-1])
    ref_x, ref_w = np.polynomial.legendre.leggauss(n)
    np.testing.assert_allclose(x, ref_x, rtol=0, atol=1e-15)
    np.testing.assert_allclose(w, ref_w, rtol=0, atol=1e-13)
    for k in (0, n - 1, 2 * n - 2):
        exact = 2.0 / (k + 1) if k % 2 == 0 else 0.0
        assert abs(w @ x**k - exact) < 1e-14
    with pytest.raises(ValueError):
        ferric.gauss_legendre(0)


def test_gauss_legendre_frequency_is_the_mapped_rule():
    x, w = (np.array(v) for v in ferric.gauss_legendre(20))
    om, dw = (np.array(v) for v in ferric.gauss_legendre_frequency(20, u0=0.7))
    np.testing.assert_allclose(om, 0.7 * (1 + x) / (1 - x), rtol=1e-13)
    np.testing.assert_allclose(dw, w * 1.4 / (1 - x) ** 2, rtol=1e-13)
    # (2/pi) * integral of e/(w^2 + e^2) is 1; e = u0 makes the integrand flat.
    assert abs(2 / np.pi * np.sum(dw * 0.7 / (om**2 + 0.49)) - 1) < 1e-13
    with pytest.raises(ValueError):
        ferric.gauss_legendre_frequency(5, u0=0.0)


def test_becke_weights_partition_unity():
    mol = ferric.Molecule.from_xyz_string("2\n\nN 0 0 0\nN 0 0 1.1\n")
    z = 1.1 / 0.52917721
    points = np.array([[0, 0, 0], [0, 0, z], [0.3, 0, z / 2], [1, 2, 3.0]])
    w = ferric.becke_weights(mol, points)
    assert w.shape == (4, 2) and np.all(w >= 0)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-14)
    # A nucleus belongs to its atom; the midplane of equal atoms to both.
    np.testing.assert_allclose(w[:3], [[1, 0], [0, 1], [0.5, 0.5]], atol=1e-6)
    with pytest.raises(ValueError):
        ferric.becke_weights(mol, points[:, :2])


def test_lowdin_orthonormalize_reports_the_conditioning():
    rng = np.random.default_rng(4)
    b = rng.standard_normal((12, 12))
    s = np.eye(12) + 0.02 * b @ b.T
    c = rng.standard_normal((12, 4))
    x, (low, high), passes = ferric.lowdin_orthonormalize(c, s)
    e, u = np.linalg.eigh(c.T @ s @ c)
    np.testing.assert_allclose([low, high], [e[0], e[-1]], rtol=1e-12)
    np.testing.assert_allclose(x, c @ (u / np.sqrt(e)) @ u.T, atol=1e-12)
    assert passes == 1
    # Nearly dependent columns take a second pass and end as orthonormal.
    c[:, 3] = c[:, 0] + 1e-5 * c[:, 3]
    x, (low, high), passes = ferric.lowdin_orthonormalize(c, s)
    assert passes > 1 and high / low > 1e8
    np.testing.assert_allclose(x.T @ s @ x, np.eye(4), atol=1e-13)
    c[:, 3] = c[:, 0]
    with pytest.raises(RuntimeError, match="linearly dependent"):
        ferric.lowdin_orthonormalize(c, s)
    with pytest.raises(ValueError):
        ferric.lowdin_orthonormalize(c, s[:5, :5])


def test_cayley_rotation_is_its_definition():
    k = np.random.default_rng(5).standard_normal((9, 9)) * 0.3
    k = k - k.T
    one = np.eye(9)
    u = ferric.cayley_rotation(k)
    np.testing.assert_allclose(u, np.linalg.solve(one - k / 2, one + k / 2), atol=1e-13)
    np.testing.assert_allclose(u.T @ u, one, atol=1e-13)
    with pytest.raises(ValueError, match="antisymmetric"):
        ferric.cayley_rotation(np.ones((3, 3)))


def test_grouped_deterministic_sum_adds_in_order_at_any_band():
    def make(g):
        return np.random.default_rng(g).standard_normal((5, 5)) * 10.0 ** (g % 17)

    total = np.zeros((5, 5))
    for g in range(40):
        total += make(g)
    for band in (None, 1, 5 * 5 * 8 * 7):
        got = ferric.grouped_deterministic_sum(make, 40, 5, band_bytes=band)
        assert got.tobytes() == total.tobytes()

    def raises(_g):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        ferric.grouped_deterministic_sum(raises, 4, 5)
    with pytest.raises(ValueError, match="returned shape"):
        ferric.grouped_deterministic_sum(lambda g: np.zeros((4, 5)), 4, 5)
