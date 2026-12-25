"""Gauss-Legendre points, the Boys function, Becke weights, Löwdin
orthonormalization, the Cayley rotation and the thread-independent sum, each against its definition."""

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


def test_boys_function_at_known_values():
    """Values from mpmath at 50 digits, on both sides of every switch."""
    known = {
        0.0: (1.0, 0.2, 0.034482758620689655),
        3.7: (0.4577223969254835, 0.020380615695487964, 0.0011137032092080124),
        34.99: (0.14982109588297673, 9.177963957711098e-05, 4.734096586550551e-13),
        35.0: (0.14979969134027404, 9.17140967389339e-05, 4.714522583668417e-13),
        200.0: (0.06266570686577501, 1.1749820037332815e-06, 4.9831343372143685e-24),
    }
    t, want = np.array(list(known)), np.array(list(known.values()))
    exact = ferric.boys_function(t, 14, reference=True)
    assert exact.shape == (5, 15)
    np.testing.assert_array_equal(exact[:, [0, 2, 14]], want)
    np.testing.assert_allclose(ferric.boys_function(t, 14), exact, rtol=2.5e-15)
    # The highest order alone is one Taylor sum: two roundings.
    t = np.linspace(0, 60, 4001)
    f0 = ferric.boys_function(t, 0)
    np.testing.assert_allclose(f0, ferric.boys_function(t, 0, True), rtol=3e-16)
    for bad in ((np.array([-1.0]), 0), (np.array([np.nan]), 0), (t, 17)):
        with pytest.raises(ValueError):
            ferric.boys_function(*bad)
    with pytest.raises(ValueError):
        ferric.boys_function(np.array([601.0]), 0, reference=True)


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


def test_ssf_reach_keeps_a_weightless_atom_that_matters():
    """Atoms on a line through the point at distances 1, 2.2, 4.6 and 10.1: the
    third has no weight but moves the first's; the fourth changes nothing."""
    x, z, r = np.zeros((4, 3)), [1, 1, 1, 1], [0.0, 0.0, 0.0]
    x[:, 0] = [-1.0, 2.2, -4.6, 10.1]
    reach = ferric.SsfReach(z)
    kappa = reach.kappa(1, 1)
    np.testing.assert_allclose(kappa, 1.64 / 0.36, rtol=1e-11)
    assert reach.elements == [1]
    assert reach.support(x, z, 0, r, 50.0) == ([0, 1, 2], None)
    assert reach.support(x, z, 2, r, 50.0) == ([], None)
    assert reach.weight(x, z, 2, r) == 0.0
    atoms, radius = reach.support(x, z, 0, r, 5.0)
    assert atoms is None
    np.testing.assert_allclose(radius, 2.2 * kappa, rtol=1e-14)
    w = [reach.weight(x[:n], z[:n], 0, r) for n in (2, 3, 4)]
    assert abs(w[1] - w[0]) > 1e-3 and w[2] == w[1]


def test_ssf_reach_gives_the_weight_of_a_lattice():
    """In a cubic lattice of H and Li the support gives the weights over a far
    larger set, and they sum to 1 over the atoms."""
    n = np.arange(-6, 7)
    t = 4.0 * np.stack(np.meshgrid(n, n, n), axis=-1).reshape(-1, 3)
    x = np.concatenate([t, t + 1.9])
    z = [1] * len(t) + [3] * len(t)
    reach = ferric.SsfReach(z)
    point = [0.9, 0.4, 1.1]
    near = np.flatnonzero(np.linalg.norm(x - point, axis=1) < 8.0)
    total = 0.0
    for home in near.tolist():
        atoms, _ = reach.support(x, z, home, point, 22.0)
        if not atoms:
            continue
        w = reach.weight(x[atoms], [z[i] for i in atoms], atoms.index(home), point)
        np.testing.assert_allclose(w, reach.weight(x, z, home, point), atol=1e-14)
        total += w
    np.testing.assert_allclose(total, 1.0, atol=1e-13)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.kappa(1, 3),
        lambda s: s.weight(np.zeros((1, 3)), [3], 0, [0.0, 0.0, 0.0]),
        lambda s: s.weight(np.zeros((1, 3)), [1], 1, [0.0, 0.0, 0.0]),
        lambda s: s.weight(np.zeros((1, 2)), [1], 0, [0.0, 0.0, 0.0]),
        lambda s: s.support(np.zeros((1, 3)), [1], 0, [1.0, 0.0, 0.0], 0.0),
        lambda _: ferric.SsfReach([]),
    ],
)
def test_ssf_reach_refuses_bad_input(call):
    with pytest.raises(ValueError):
        call(ferric.SsfReach([1]))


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
    # A small rotation is the rounded 1 + k + k^2/2 + k^3/4 + ...
    k *= 1e-4
    small = k @ k @ k / 4 + k @ k / 2 + k + one
    np.testing.assert_allclose(ferric.cayley_rotation(k), small, rtol=0, atol=3e-16)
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
