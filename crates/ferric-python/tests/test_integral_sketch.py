"""`sketch_pair_integrals` (`ferric_mp2::robust_fit::sketch`) against the robust local
fit written out in numpy."""

from __future__ import annotations

import numpy as np
import pytest

import ferric

NO, NV = 4, 30
DIMS = [1, 3, 5] * 4
ROW_CUT, PAIR_CUT = 1e-2, 4e-2


def _problem():
    """A metric, integrals whose virtuals span six decades, and two half domains."""
    rng = np.random.default_rng(5)
    n = sum(DIMS)
    x = rng.normal(size=(n, n))
    v = x @ x.T / n + 2.0 * np.eye(n)
    size = 10.0 ** (-6.0 * np.arange(NV) / NV)
    # another order for every occupied
    b = np.hstack([rng.normal(size=(n, NV)) * np.roll(size, 7 * k) for k in range(NO)])
    halves = [list(range(8)), list(range(4, 12))]
    return b, v, [halves[k % 2] for k in range(NO)]


def _integrals(b, v, domains):
    """J_kj = c_k^T B_j + B_k^T c_j - c_k^T V c_j with the fits on the domains."""
    first = np.concatenate([[0], np.cumsum(DIMS)])
    c = []
    for k, d in enumerate(domains):
        on = np.concatenate([np.arange(first[p], first[p + 1]) for p in d])
        x = np.zeros((len(v), NV))
        x[on] = np.linalg.solve(v[np.ix_(on, on)], b[on, k * NV : (k + 1) * NV])
        c.append(x)
    c = np.hstack(c)
    return c.T @ b + b.T @ c - c.T @ v @ c


def test_the_kept_rows_and_columns_are_the_large_ones():
    b, v, domains = _problem()
    kept = ferric.sketch_pair_integrals(b, v, DIMS, domains, ROW_CUT, PAIR_CUT)
    pairs = [(k, j) for k, j, _, _ in kept]
    assert pairs == sorted(set(pairs)) and all(k <= j for k, j in pairs)
    lists = {(k, j): (rows, cols) for k, j, rows, cols in kept}
    j_all = _integrals(b, v, domains)
    g = ferric.sketch_gaussians(range(NV))
    n_kept = 0
    for k in range(NO):
        for j in range(k, NO):
            x = j_all[k * NV : (k + 1) * NV, j * NV : (j + 1) * NV]
            est = [
                np.linalg.norm(y @ g, axis=1) / np.sqrt(g.shape[1]) for y in (x, x.T)
            ]
            assert ((k, j) in lists) == (max(e.max() for e in est) >= PAIR_CUT)
            for e, on in zip(est, lists.get((k, j), ([], [])), strict=True):
                assert on == np.flatnonzero(e > ROW_CUT).tolist()
                n_kept += len(on)
    assert 0 < n_kept < NO * (NO + 1) * NV


def test_the_gaussians_follow_the_index_alone():
    g = ferric.sketch_gaussians(range(500))
    assert np.array_equal(ferric.sketch_gaussians([7, 3]), g[[7, 3]])
    assert abs(g.mean()) < 0.05 and abs(g.std() - 1.0) < 0.05


def test_bad_input_is_a_value_error():
    b, v, domains = _problem()
    for bad in (
        (b[:-1], v, DIMS, domains),
        (b, v, DIMS[:-1], domains),
        (b[:, :-1], v, DIMS, domains),
        (b, v, DIMS, [[99]] + domains[1:]),
        (b, v, DIMS, [[1, 0]] + domains[1:]),
        (b, v, DIMS, [[]] + domains[1:]),
    ):
        with pytest.raises(ValueError):
            ferric.sketch_pair_integrals(*bad, ROW_CUT, PAIR_CUT)


def test_numbers_that_overflow_are_a_value_error():
    """An index whose place in the sequence of Gaussian numbers, or a number of
    functions, that does not fit in 64 bits."""
    for a in (1 << 60, 1 << 61, (1 << 64) - 1):
        with pytest.raises(ValueError, match="too large"):
            ferric.sketch_gaussians([0, a])
    assert ferric.sketch_gaussians([(1 << 60) - 2]).shape == (1, 8)
    for n in (0, 1):
        with pytest.raises(ValueError, match="too many functions"):
            ferric.sketch_pair_integrals(
                np.zeros((0, n)),
                np.zeros((0, 0)),
                [(1 << 64) - 1, 1],
                [[0]],
                ROW_CUT,
                PAIR_CUT,
            )
