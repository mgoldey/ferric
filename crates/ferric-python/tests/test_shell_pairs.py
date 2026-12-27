"""`ShellBounds`, `ShellPairSet`, `packed_index`, `packed_len`: the shared
shell-pair bounds and lists of `ferric_integrals::shell_pairs`.

The anchors are independent: `ShellBounds.q` against `AoIntegrals.schwarz()`
(the table the direct builders screen with), the kept set against a numpy
mask of the same rule, and the packed index against `np.tril_indices`.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

BUTANE = (
    "14\n\n"
    "C 0.000 0.000 0.000\nC 1.530 0.000 0.000\nC 2.040 1.443 0.000\nC 3.570 1.443 0.000\n"
    "H -0.363 -1.028 0.000\nH -0.363 0.514 0.890\nH -0.363 0.514 -0.890\n"
    "H 1.893 -0.514 0.890\nH 1.893 -0.514 -0.890\nH 1.677 1.957 0.890\n"
    "H 1.677 1.957 -0.890\nH 3.933 2.471 0.000\nH 3.933 0.929 0.890\nH 3.933 0.929 -0.890\n"
)


@pytest.fixture(scope="module")
def ints():
    mol = ferric.Molecule.from_xyz_string(BUTANE)
    return ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))


def test_bounds_are_the_screening_table(ints):
    b = ferric.ShellBounds(ints)
    q = ints.schwarz()
    assert b.nshells == q.shape[0]
    assert np.array_equal(b.q, q)
    assert np.array_equal(b.row_max, q.max(axis=1))
    assert b.max == q.max()
    tight = ferric.ShellBounds(ints, flavor="tight")
    # Same integrals at engine precision 1e-30: the dropped primitive tails
    # only lower a bound (to exactly 0 for some far pairs), and above
    # q = 1e-6 the two agree to rounding (measured max rel 3.1e-16, butane).
    assert np.all(tight.q <= q * (1 + 1e-15))
    big = q > 1e-6
    assert np.allclose(tight.q[big], q[big], rtol=1e-14, atol=0)


def test_trace_bounds_are_the_shell_sums_of_the_diagonal():
    """Water, 6-31G, against the diagonal of the full integral tensor."""
    mol = ferric.Molecule.from_xyz_string(
        "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
    )
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("6-31g"))
    n = ints.overlap().shape[0]
    diag = np.einsum("abab->ab", np.asarray(ints.eri()).reshape((n,) * 4))
    dims = [1, 1, 3, 1, 3, 1, 1, 1, 1]  # O: s, sp, sp; H: s, s
    offs = np.concatenate([[0], np.cumsum(dims)])
    assert offs[-1] == n
    trace = ferric.ShellBounds(ints, flavor="trace").q
    peak = ferric.ShellBounds(ints).q
    block = [slice(a, b) for a, b in zip(offs[:-1], offs[1:])]
    want = np.array([[np.sqrt(diag[a, b].sum()) for b in block] for a in block])
    assert np.allclose(
        np.sort(trace, axis=None), np.sort(want, axis=None), rtol=1e-12, atol=1e-14
    )
    assert np.all(trace >= peak * (1 - 1e-14)) and np.any(trace > 1.01 * peak)


def test_pair_set_is_the_strict_rule_in_row_major_order(ints):
    b = ferric.ShellBounds(ints)
    q = b.q
    thresh, f = 1e-6, [b.max]
    s = ferric.ShellPairSet(b, thresh, f)
    i, j = np.tril_indices(q.shape[0])
    keep = q[i, j] * b.max > thresh
    want = np.stack([i[keep], j[keep]], axis=1)
    assert 0 < len(s) < len(i), "the screen must drop some pairs and keep some"
    assert np.array_equal(s.pairs, want)
    assert np.array_equal(s.bounds, q[i[keep], j[keep]])
    # thresh <= 0 keeps every pair.
    assert len(ferric.ShellPairSet(b, 0.0)) == len(i)


def test_bound_descending_order_and_count_above(ints):
    b = ferric.ShellBounds(ints)
    rm = ferric.ShellPairSet(b, 1e-8, [b.max])
    bd = ferric.ShellPairSet(b, 1e-8, [b.max], order="bound_descending")
    assert bd.order == "bound_descending"
    assert np.all(np.diff(bd.bounds) <= 0)
    order = np.argsort(-rm.bounds, kind="stable")
    assert np.array_equal(bd.pairs, rm.pairs[order])
    assert bd.count_above(1e-2) == int(np.sum(bd.bounds > 1e-2))
    assert np.array_equal(bd.in_order("row_major").pairs, rm.pairs)


def test_full_triangle_partners(ints):
    b = ferric.ShellBounds(ints)
    s = ferric.ShellPairSet(b, 1e-4, triangle="full")
    q = b.q
    for row in (0, q.shape[0] // 2, q.shape[0] - 1):
        assert np.array_equal(s.partners(row), np.nonzero(q[row] > 1e-4)[0])


def test_packed_index_and_len():
    n = 7
    i, j = np.tril_indices(n)
    assert [ferric.packed_index(int(a), int(c)) for a, c in zip(i, j)] == list(
        range(len(i))
    )
    assert ferric.packed_len(n) == len(i)
    with pytest.raises(ValueError):
        ferric.packed_index(1, 2)
    assert len(ferric.ShellPairSet.all(n)) == ferric.packed_len(n)


def test_empty_shell_pairs_have_zero_integrals(ints):
    e = ferric.empty_shell_pairs(ints)
    n = ferric.ShellBounds(ints).nshells
    assert e.shape == (n, n) and e.dtype == bool
    assert np.array_equal(e, e.T)
    assert e.any() and not e.diagonal().any()
    # Tighter precision keeps more primitives; 0 keeps them all.
    tight = ferric.empty_shell_pairs(ints, 1e-20)
    assert not np.any(tight & ~e) and tight.sum() < e.sum()
    assert not ferric.empty_shell_pairs(ints, 0.0).any()
    # Independent bound: every dropped primitive product is below 1e-14, so
    # the pair's Schwarz factor (an unscreened table) is negligible.
    q = ferric.ShellBounds(ints).q
    assert q[e].max() < 1e-11
    with pytest.raises(ValueError):
        ferric.empty_shell_pairs(ints, -1.0)
