"""The `ferric_solve` eigensolvers from Python: Casida, augmented Hessian,
Lanczos, dense, projected and power bound, each against numpy."""

import ferric
import numpy as np
import pytest

N = 60


def _with_spectrum(w: np.ndarray, seed: int, size: float) -> np.ndarray:
    """Q diag(w) Q^T, Q the Cayley rotation of an antisymmetric matrix."""
    k = size * np.random.default_rng(seed).standard_normal((len(w), len(w)))
    k = k - k.T
    one = np.eye(len(w))
    q = np.linalg.solve(one + k, one - k)
    a = q @ np.diag(w) @ q.T
    return 0.5 * (a + a.T)


def _dielectric() -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues falling from 5 towards 1, and the matrix."""
    w = 1.0 + 4.0 * (np.arange(N, 0, -1) / N) ** 6
    return w, _with_spectrum(w, 5, 0.5)


def test_davidson_casida_gives_the_dense_roots_on_every_tier():
    d = 0.3 + 0.03 * np.arange(N)
    rng = np.random.default_rng(1)
    c1, c2 = (s * rng.standard_normal((N, N)) for s in (0.004, 0.002))
    a, b = np.diag(d) + c1 + c1.T, c2 + c2.T
    w, u = np.linalg.eigh(a - b)
    half = (u * np.sqrt(w)) @ u.T
    exact = np.sqrt(np.linalg.eigvalsh(half @ (a + b) @ half))
    out = {}
    for storage in ("memory", "disk"):
        om, xpy, r, it = ferric.davidson_casida(
            lambda x: ((a + b) @ x, (a - b) @ x), d, 3, conv_tol=1e-9, storage=storage
        )
        # [[A, B], [-B, -A]] is close to normal here: its eigenvalues move by at
        # most a few residuals.
        np.testing.assert_allclose(om, exact[:3], rtol=0, atol=5e-9)
        xmy = (a + b) @ xpy / om
        np.testing.assert_allclose(np.sum(xpy * xmy, axis=0), 1.0, atol=1e-8)
        assert max(r) <= 1e-9 and it > 1
        out[storage] = (np.array(om), xpy)
    for m, k in zip(out["memory"], out["disk"], strict=True):
        assert m.tobytes() == k.tobytes()
    with pytest.raises(RuntimeError, match="did not converge"):
        ferric.davidson_casida(
            lambda x: ((a + b) @ x, (a - b) @ x), d, 3, conv_tol=1e-9, max_iter=2
        )
    with pytest.raises(ValueError):
        ferric.davidson_casida(lambda x: (x, x[:-1]), d, 1)


@pytest.mark.parametrize("lowest", [0.5, -0.3])
def test_augmented_hessian_step_is_the_bordered_eigenvector(lowest):
    w = np.concatenate([lowest + 0.1 * np.arange(3), 1.0 + 0.05 * np.arange(N - 3)])
    h = _with_spectrum(w, 3, 0.01)
    g = 0.05 * np.sin(1.0 + 3.0 * np.arange(N))
    diag = np.maximum(np.abs(np.diag(h)), 0.2)
    s, hs, r, products, end = ferric.augmented_hessian_step(
        lambda x: h @ x, g, diag, 1e-9
    )
    assert end == "converged" and r <= 1e-9 and products > 2
    lam, z = np.linalg.eigh(np.block([[np.zeros((1, 1)), g[None]], [g[:, None], h]]))
    # (H - lam) s = -g + r, and lam's error is second order in r.
    bar = 4e-9 / (w[0] - lam[0])
    assert np.linalg.norm(s - z[1:, 0] / z[0, 0]) <= bar
    np.testing.assert_allclose(hs, h @ s, atol=1e-12)
    capped = ferric.augmented_hessian_step(lambda x: h @ x, g, diag, 1e-9, max_iter=2)
    assert capped[3:] == (2, "max_iterations")
    with pytest.raises(ValueError):
        ferric.augmented_hessian_step(lambda x: h @ x, g, -diag)


def test_davidson_casida_from_returns_both_vectors_within_its_space():
    d = 0.3 + 0.03 * np.arange(N)
    rng = np.random.default_rng(1)
    c1, c2 = (s * rng.standard_normal((N, N)) for s in (0.004, 0.002))
    a, b = np.diag(d) + c1 + c1.T, c2 + c2.T
    exact, *_ = ferric.davidson_casida(
        lambda x: ((a + b) @ x, (a - b) @ x), d, 3, conv_tol=1e-9
    )
    start = np.eye(N)[:, :3]
    out = {}
    for storage in ("memory", "disk"):
        r = ferric.davidson_casida_from(
            lambda x: ((a + b) @ x, (a - b) @ x),
            d,
            start,
            3,
            ferric.DavidsonSettings(conv_tol=1e-9, max_space=12, storage=storage),
        )
        assert r["stopped"] is None and r["restarts"] > 0
        om, xpy, xmy = np.array(r["eigenvalues"]), r["vectors"], r["partners"]
        np.testing.assert_allclose(om, exact, rtol=0, atol=1e-8)
        np.testing.assert_allclose((a + b) @ xpy, xmy * om, atol=2e-9)
        np.testing.assert_allclose((a - b) @ xmy, xpy * om, atol=2e-9)
        np.testing.assert_allclose(np.sum(xpy * xmy, axis=0), 1.0, atol=1e-12)
        out[storage] = xpy
    assert out["memory"].tobytes() == out["disk"].tobytes()
    with pytest.raises(ferric.NumericalError):
        ferric.davidson_casida_from(lambda x: ((a + b) @ x, -(a - b) @ x), d, start, 3)


def test_dense_symmetric_picks_the_farthest_pairs():
    w, a = _dielectric()
    e, v = ferric.dense_symmetric(a, 4, centre=1.0)
    np.testing.assert_allclose(e, w[:4], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a @ v, v * np.array(e), atol=1e-12)
    # Only the upper triangle is read, whatever the memory order.
    e2, _ = ferric.dense_symmetric(np.asfortranarray(np.triu(a)), 4, centre=1.0)
    np.testing.assert_allclose(e2, e, rtol=0, atol=1e-13)
    assert len(ferric.dense_symmetric(a, 2.0, centre=1.0)[0]) == np.sum(w > 3.0)
    with pytest.raises(ValueError):
        ferric.dense_symmetric(a[:3], 1)


def test_lanczos_and_the_dense_solve_give_the_same_pairs():
    w, a = _dielectric()
    start = np.random.default_rng(2).standard_normal((N, 5))
    e, v, r, it = ferric.lanczos(lambda x: a @ x, start, 6, centre=1.0)
    np.testing.assert_allclose(e, w[:6], rtol=0, atol=1e-8)
    assert max(r) <= 1e-8 and it > 1
    assert np.linalg.norm(a @ v - v * np.array(e), axis=0).max() < 1.1e-8
    disk = ferric.lanczos(lambda x: a @ x, start, 6, centre=1.0, storage="disk")
    assert v.tobytes() == disk[1].tobytes()
    for panel in (7, 256):
        e, v = ferric.dense_from_operator(
            lambda x: a @ x, N, 6, centre=1.0, panel=panel
        )
        np.testing.assert_allclose(e, w[:6], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a @ v, v * np.array(e), atol=1e-12)
    # A float asks for the pairs beyond that distance.
    n_far = int(np.sum(w > 3.0))
    e, *_ = ferric.lanczos(lambda x: a @ x, start, 2.0, centre=1.0)
    assert len(e) == n_far
    assert (
        len(ferric.dense_from_operator(lambda x: a @ x, N, 2.0, centre=1.0)[0]) == n_far
    )


def test_lanczos_for_every_pair_is_one_dense_solve():
    w, a = _dielectric()
    products = []

    def matvec(x):
        products.append(x.shape[1])
        return a @ x

    start = np.random.default_rng(2).standard_normal((N, 1))
    e, v, r, it = ferric.lanczos(matvec, start, N, centre=1.0)
    assert (it, sum(products), max(products)) == (1, N, 1)
    np.testing.assert_allclose(e, w, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a @ v, v * np.array(e), atol=1e-12)
    assert len(r) == N and max(r) < 1e-12


def test_lanczos_short_of_the_request_is_an_error():
    _, a = _dielectric()
    start = np.random.default_rng(2).standard_normal((N, 5))
    with pytest.raises(RuntimeError, match="did not converge"):
        ferric.lanczos(lambda x: a @ x, start, 6, centre=1.0, max_iter=2)
    # Three unit vectors span an invariant subspace of a diagonal matrix.
    d = np.arange(2.0, 22.0)
    with pytest.raises(RuntimeError, match="3 of the 8"):
        ferric.lanczos(lambda x: d[:, None] * x, np.eye(20)[:, :3], 8)

    def broken(_x):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        ferric.lanczos(broken, start, 2)
    with pytest.raises(KeyError, match="mine"):
        ferric.power_lower_bound(broken, np.ones(4), 3)


def test_rayleigh_ritz_is_exact_only_on_the_whole_space():
    w, a = _dielectric()

    def project(v):
        return v.T @ a @ v

    e, v, whole = ferric.rayleigh_ritz(project, N, N, N, centre=1.0)
    assert whole
    np.testing.assert_allclose(e, w, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a @ v, v * np.array(e), atol=1e-12)
    start = np.random.default_rng(4).standard_normal((N, 3))
    e, v, whole = ferric.rayleigh_ritz(project, N, 12, N, centre=1.0, start=start)
    assert not whole and v.shape == (N, 12)
    np.testing.assert_allclose(v.T @ v, np.eye(12), atol=1e-12)
    assert e[0] < w[0] - 1e-3
    with pytest.raises(RuntimeError, match="projection"):
        ferric.rayleigh_ritz(lambda v: v, N, 12, N)


def test_power_lower_bound_rises_to_the_largest_eigenvalue():
    w, a = _dielectric()
    q = [ferric.power_lower_bound(lambda x: a @ x, np.ones(N), k) for k in (1, 10, 300)]
    assert q[0] < q[1] <= q[2] <= w[0] + 1e-12
    # The second eigenvalue is 0.38 below: (4.62/5)^2 per step.
    assert w[0] - q[2] < 1e-9
    assert ferric.power_lower_bound(lambda x: 0 * x, np.ones(N), 3) is None
