"""`ferric.StoreDiis`, `ferric.davidson_symmetric` and
`ferric.davidson_nonsymmetric`: the Rust solver loops with their histories in the tensor store. Each is checked against a
known answer and for identical bits in memory and on scratch disk."""

import numpy as np
import pytest

import ferric


def _nonsymmetric(n: int) -> tuple[np.ndarray, np.ndarray]:
    """S diag(lams) S^-1 with S unit upper-triangular: known real spectrum."""
    rng = np.random.default_rng(7)
    lams = 0.3 + 0.01 * np.arange(n)
    s = np.eye(n) + np.triu(0.05 * rng.standard_normal((n, n)), 1)
    return s @ np.diag(lams) @ np.linalg.inv(s), lams


def test_davidson_nonsymmetric_finds_the_lowest_roots_on_every_tier():
    a, lams = _nonsymmetric(80)
    out = {}
    for storage in ("memory", "disk"):
        e, v, r, it = ferric.davidson_nonsymmetric(
            lambda x: a @ x, np.diag(a).copy(), 3, conv_tol=1e-9, storage=storage
        )
        np.testing.assert_allclose(e, lams[:3], atol=1e-8)
        assert v.shape == (80, 3)
        assert max(r) <= 1e-9 and it > 0
        out[storage] = (np.array(e), v)
    assert out["memory"][0].tobytes() == out["disk"][0].tobytes()
    assert out["memory"][1].tobytes() == out["disk"][1].tobytes()


def test_davidson_nonsymmetric_rejects_bad_arguments():
    a, _ = _nonsymmetric(10)
    with pytest.raises(ValueError):
        ferric.davidson_nonsymmetric(
            lambda x: a @ x, np.diag(a).copy(), 1, storage="recompute"
        )
    with pytest.raises(ValueError):
        ferric.davidson_nonsymmetric(lambda x: x[:-1], np.diag(a).copy(), 1)


def _symmetric(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Q diag(lams) Q^T, Q a Cayley rotation near 1: known spectrum with a
    negative root and an exactly degenerate pair."""
    rng = np.random.default_rng(11)
    lams = -0.2 + 0.05 * np.arange(n)
    lams[2] = lams[1]
    k = 0.02 * rng.standard_normal((n, n))
    k = k - k.T
    q = np.linalg.solve(np.eye(n) + k, np.eye(n) - k)
    a = q @ np.diag(lams) @ q.T
    return 0.5 * (a + a.T), lams


def test_davidson_symmetric_finds_the_lowest_roots_on_every_tier():
    a, lams = _symmetric(80)
    out = {}
    for storage in ("memory", "disk"):
        e, v, r, it = ferric.davidson_symmetric(
            lambda x: a @ x, np.diag(a).copy(), 4, conv_tol=1e-8, storage=storage
        )
        # A symmetric eigenvalue is within the residual norm of its Ritz value.
        np.testing.assert_allclose(e, lams[:4], rtol=0, atol=1e-8)
        assert v.shape == (80, 4) and it > 1
        np.testing.assert_allclose(v.T @ v, np.eye(4), atol=1e-12)
        true_r = np.linalg.norm(a @ v - v * np.array(e), axis=0)
        assert max(r) <= 1e-8 and max(true_r) < 1.1e-8
        out[storage] = (np.array(e), v)
    assert out["memory"][0].tobytes() == out["disk"][0].tobytes()
    assert out["memory"][1].tobytes() == out["disk"][1].tobytes()


def test_davidson_symmetric_reports_failure_and_bad_arguments():
    a, _ = _symmetric(40)
    d = np.diag(a).copy()
    with pytest.raises(RuntimeError, match="did not converge"):
        ferric.davidson_symmetric(lambda x: a @ x, d, 2, conv_tol=1e-10, max_iter=2)
    with pytest.raises(ValueError):
        ferric.davidson_symmetric(lambda x: a @ x, d, 1, storage="recompute")
    with pytest.raises(ValueError):
        ferric.davidson_symmetric(lambda x: x[:-1], d, 1)
    with pytest.raises(ValueError):
        ferric.davidson_symmetric(lambda x: a @ x, d, 41)

    def broken(_x):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        ferric.davidson_symmetric(broken, d, 1)


def test_store_diis_solves_a_linear_fixed_point_on_every_tier():
    # x = M x + b with a contraction M: DIIS on the Jacobi iterates converges
    # to (1 - M)^-1 b, the same bits from memory and disk.
    rng = np.random.default_rng(3)
    m = 0.3 * rng.standard_normal((6, 6)) / 6
    b = rng.standard_normal((6, 1))
    exact = np.linalg.solve(np.eye(6) - m, b)
    final = {}
    for storage in ("memory", "disk"):
        d = ferric.StoreDiis(5, storage=storage)
        x = np.zeros((6, 1))
        for _ in range(30):
            new = m @ x + b
            x = d.step(new, new - x)
        np.testing.assert_allclose(x, exact, atol=1e-10)
        final[storage] = x
    assert final["memory"].tobytes() == final["disk"].tobytes()
    with pytest.raises(ValueError):
        ferric.StoreDiis(0)
