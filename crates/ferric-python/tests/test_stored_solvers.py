"""`ferric.StoreDiis`, `ferric.davidson_symmetric`,
`ferric.davidson_nonsymmetric`, `ferric.pcg` and `ferric.gmres`: the Rust solver loops with their histories in the tensor store. Each is checked against a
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


def test_davidson_symmetric_extended_goes_on_from_where_it_stopped():
    a, lams = _symmetric(80)
    d, start = np.diag(a).copy(), np.eye(80)[:, :6]
    products = []

    def matvec(x):
        products.append(x.shape[1])
        return a @ x

    def solve(max_iter=100, **extended):
        products.clear()
        settings = ferric.DavidsonSettings(conv_tol=1e-8, max_iter=max_iter)
        return ferric.davidson_symmetric_extended(
            matvec, d, start, 4, settings, **extended
        )

    whole = solve(max_iter=100)
    assert whole["stopped"] is None and not whole["extended"]
    np.testing.assert_allclose(whole["eigenvalues"], lams[:4], rtol=0, atol=1e-8)
    assert whole["products"] == sum(products)
    short = solve(max_iter=3)
    assert short["stopped"] == "max_iterations" and short["iterations"] == 3
    # The same subspace either way, so the extended solve ends on the same bits.
    more = solve(max_iter=3, extended_max_iter=100)
    assert more["stopped"] is None and more["extended"]
    assert more["iterations"] == whole["iterations"]
    assert more["vectors"].tobytes() == whole["vectors"].tobytes()
    with pytest.raises(ValueError):
        solve(extended_max_space=40)
    with pytest.raises(ValueError):
        ferric.davidson_symmetric_extended(matvec, d, start[:-1], 4)


def test_davidson_nonsymmetric_from_counts_roots_above_the_floor_asked_for():
    a, lams = _nonsymmetric(80)
    a, lams = a - 0.35 * np.eye(80), lams - 0.35
    d, start = np.diag(a).copy(), np.eye(80)[:, :12]
    for floor in (None, 0.0):
        r = ferric.davidson_nonsymmetric_from(
            lambda x: a @ x,
            d,
            start,
            3,
            ferric.DavidsonSettings(conv_tol=1e-9),
            root_floor=floor,
        )
        wanted = lams if floor is None else lams[lams > floor]
        assert r["stopped"] is None
        np.testing.assert_allclose(r["eigenvalues"], wanted[:3], atol=1e-8)


def test_davidson_settings_hold_what_they_are_given():
    s = ferric.DavidsonSettings()
    assert (s.conv_tol, s.max_iter, s.max_space, s.storage) == (
        1e-6,
        100,
        None,
        "memory",
    )
    s = ferric.DavidsonSettings(1e-9, max_iter=7, max_space=30, storage="disk")
    assert (s.conv_tol, s.max_iter, s.max_space, s.storage) == (1e-9, 7, 30, "disk")
    assert repr(s) == (
        'DavidsonSettings(conv_tol=1e-9, max_iter=7, max_space=30, storage="disk")'
    )
    with pytest.raises(ValueError):
        ferric.DavidsonSettings(storage="recompute")


class _Vectors:
    """The vectors of one conjugate-gradient solve, for ``pcg_with``."""

    def __init__(self, a, d, b):
        self.a, self.d, self.x, self.r = a, d, np.zeros_like(b), b.copy()
        self.p = np.zeros_like(b)

    def product(self):
        self.ap = self.a @ self.p
        return self.p @ self.ap

    def step(self, alpha, _iteration):
        self.x += alpha * self.p
        self.r -= alpha * self.ap
        return np.linalg.norm(self.r)

    def rz(self):
        self.z = self.r / self.d
        return self.r @ self.z

    def turn(self, beta):
        self.p = self.z + beta * self.p


def test_pcg_with_and_pcg_block_run_the_same_recurrence():
    n = 40
    a = _positive_definite(n)
    d = np.diag(a).copy()
    rhs = np.random.default_rng(9).standard_normal((n, 2))
    targets = [1e-10, 1e-4]
    block = ferric.pcg_block(lambda p: a @ p, rhs, targets, [100, 100], diag=d)
    called = ferric.pcg_block(
        lambda p: a @ p, rhs, targets, [100, 100], precond=lambda r: r / d[:, None]
    )
    assert block["ends"] == ["converged", "converged"]
    assert called["iterations"] == block["iterations"]
    np.testing.assert_allclose(called["x"], block["x"], rtol=0, atol=1e-12)
    for k in range(2):
        v = _Vectors(a, d, rhs[:, k])
        first = np.linalg.norm(rhs[:, k])
        its, products, size, end = ferric.pcg_with(v, first, targets[k])
        assert end == "converged" and size <= targets[k]
        assert its == products == block["iterations"][k]
        np.testing.assert_allclose(v.x, block["x"][:, k], rtol=0, atol=1e-12)
        true = np.linalg.norm(rhs[:, k] - a @ block["x"][:, k])
        assert true <= targets[k] + 1e-12


def test_pcg_block_reports_each_end_and_passes_exceptions_on():
    a = np.diag([1.0, 2.0, -3.0])
    rhs = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    r = ferric.pcg_block(lambda p: a @ p, rhs, [1e-12] * 3, [9, 9, 1])
    assert r["ends"] == ["converged", "curvature", "max_iterations"]
    assert r["curvatures"][1] == -3.0 and r["iterations"] == [2, 0, 1]
    broken = ferric.pcg_block(lambda p: p * np.nan, rhs, [1e-12] * 3, [9, 9, 9])
    assert set(broken["ends"]) == {"breakdown"}

    def raises(_x):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        ferric.pcg_block(raises, rhs, [1e-12] * 3, [9] * 3)
    with pytest.raises(KeyError, match="mine"):
        ferric.pcg_block(lambda p: a @ p, rhs, [1e-12] * 3, [9] * 3, precond=raises)
    with pytest.raises(ValueError):
        ferric.pcg_block(lambda p: a @ p, rhs, [1e-12], [9])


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
            # The error may have another shape than the value.
            x = d.step(new, np.vstack([new - x, np.zeros((2, 1))]))
        assert len(d) == 5
        np.testing.assert_allclose(x, exact, atol=1e-10)
        final[storage] = x
    assert final["memory"].tobytes() == final["disk"].tobytes()
    with pytest.raises(ValueError):
        ferric.StoreDiis(0)


def _positive_definite(n: int) -> np.ndarray:
    """A diagonal of 1..n with a coupling that leaves it diagonally dominant."""
    rng = np.random.default_rng(5)
    c = 0.4 * rng.standard_normal((n, n)) / n
    return np.diag(1.0 + np.arange(n)) + 0.5 * (c + c.T)


def test_pcg_matches_a_direct_solve_column_by_column():
    n = 40
    a = _positive_definite(n)
    d = np.diag(a).copy()
    rng = np.random.default_rng(6)
    rhs = rng.standard_normal((n, 3))
    # A right-hand side D v with A v = theta D v converges in one step.
    s = np.sqrt(d)
    rhs[:, 1] = s * np.linalg.eigh(a / np.outer(s, s))[1][:, 3]
    widths = []

    def matvec(p):
        widths.append(p.shape[1])
        return a @ p

    x, its, res = ferric.pcg(matvec, d, rhs, rtol=1e-11)
    exact = np.linalg.solve(a, rhs)
    # |x - exact|_2 <= |r|_2 / lambda_min, |r|_2 <= sqrt(n) max|r|
    lam = np.linalg.eigvalsh(a)[0]
    target = 1e-11 * np.abs(rhs).max(axis=0)
    assert np.all(np.array(res) <= target)
    err = np.linalg.norm(x - exact, axis=0)
    assert np.all(err <= np.sqrt(n) * target / lam + 1e-13)
    # A converged column leaves the batch; alone it runs the same recurrence.
    assert (
        its[1] == 1 < its[0]
        and widths[0] == 3
        and widths[-1] < 3
        and len(widths) == max(its)
    )
    for k in range(3):
        alone, it, _ = ferric.pcg(lambda p: a @ p, d, rhs[:, k : k + 1], rtol=1e-11)
        assert it == [its[k]]
        np.testing.assert_allclose(alone[:, 0], x[:, k], rtol=0, atol=1e-12)
    # From the solution there is nothing to do.
    _, its0, _ = ferric.pcg(matvec, d, rhs, rtol=1e-9, x0=exact)
    assert its0 == [0, 0, 0]


def test_pcg_reports_failure_and_bad_arguments():
    a = _positive_definite(12)
    d = np.diag(a).copy()
    b = np.ones((12, 1))
    with pytest.raises(RuntimeError, match="did not converge in 2 iterations"):
        ferric.pcg(lambda p: a @ p, d, b, rtol=1e-12, max_iter=2)
    with pytest.raises(RuntimeError, match="not positive definite"):
        ferric.pcg(lambda p: -(a @ p), d, b)
    with pytest.raises(RuntimeError, match="not finite"):
        ferric.pcg(lambda p: p * np.nan, d, b)
    with pytest.raises(ValueError):
        ferric.pcg(lambda p: a @ p, d[:-1], b)
    with pytest.raises(ValueError):
        ferric.pcg(lambda p: a @ p, d, b, rtol=0.0)
    with pytest.raises(ValueError):
        ferric.pcg(lambda p: a @ p, d, b, x0=np.zeros((12, 2)))


def test_gmres_solves_a_nonsymmetric_system_on_every_tier():
    a, _ = _nonsymmetric(60)
    d = np.diag(a).copy()
    b = np.random.default_rng(8).standard_normal(60)
    out = {}
    for storage in ("memory", "disk"):
        x, it, relres = ferric.gmres(
            lambda y: a @ y, d, b, rtol=1e-10, restart=4, storage=storage
        )
        true = np.linalg.norm(b - a @ x) / np.linalg.norm(b)
        assert relres < 1e-10 and true < 1.01e-10
        assert it > 4  # it restarted
        out[storage] = x
    assert out["memory"].tobytes() == out["disk"].tobytes()
    with pytest.raises(RuntimeError, match="did not converge"):
        ferric.gmres(lambda y: a @ y, d, b, max_iter=3)
    with pytest.raises(ValueError):
        ferric.gmres(lambda y: a @ y, d, b, storage="recompute")
