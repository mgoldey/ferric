"""`subspace_union` (`blocks/subspace_union.rs`) against numpy's QR span."""

from __future__ import annotations

import numpy as np
import pytest

import ferric


def _orth(rng, n, k):
    return np.linalg.qr(rng.standard_normal((n, k)))[0]


def test_union_is_the_span_of_the_concatenation():
    rng = np.random.default_rng(7)
    n = 9
    a = _orth(rng, n, 3)
    # b shares one direction with a, so the union has dimension 3 + 2 - 1.
    b = np.linalg.qr(np.column_stack([a[:, 0], rng.standard_normal(n)]))[0]
    q = ferric.subspace_union([a, b])
    assert q.shape == (n, 4)
    np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-12)
    want = _orth_projector(np.column_stack([a, b[:, 1]]))
    np.testing.assert_allclose(q @ q.T, want, atol=1e-10)


def _orth_projector(x):
    u = np.linalg.qr(x)[0]
    return u @ u.T


def test_bad_input_is_a_value_error():
    with pytest.raises(ValueError):
        ferric.subspace_union([])
    with pytest.raises(ValueError):
        ferric.subspace_union([np.eye(3), np.eye(4)])
