"""Index layout bindings (`blocks/layout.rs`): Permutation, CurveFrame +
spatial_order, IndexRuns, OrbitalSet and atom_ao_ranges.

Anchors are independent numpy constructions: fancy indexing for gather and
scatter, a dense inverse table for IndexRuns, explicit <p|r|p> from the dipole
integrals for OrbitalSet centroids.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"


def _ints():
    mol = ferric.Molecule.from_xyz_string(WATER)
    return ferric.AoIntegrals(mol, ferric.BasisSet.bundled("sto-3g"))


def test_permutation_matches_numpy_indexing():
    order = [2, 0, 3, 1]
    p = ferric.Permutation(order)
    a = np.arange(24.0).reshape(4, 3, 2)
    np.testing.assert_array_equal(p.gather(a), a[order])
    np.testing.assert_array_equal(p.scatter(p.gather(a)), a)
    b = np.arange(8.0).reshape(2, 4)
    np.testing.assert_array_equal(p.gather(b, axis=-1), b[:, order])
    assert p.then(p.inverse()).is_identity()
    assert p.expand([1, 2, 1, 1]).order == [3, 0, 4, 1, 2]
    with pytest.raises(ValueError):
        ferric.Permutation([0, 0])
    with pytest.raises(ValueError):
        p.gather(np.zeros((5, 2)))


def test_spatial_order_follows_a_chain():
    # Points on a line, given shuffled: the curve must put them in line order.
    rng = np.random.default_rng(0)
    xs = rng.permutation(20) * 3.0
    pts = np.stack([xs, np.zeros(20), np.zeros(20)], axis=1)
    frame = ferric.CurveFrame(pts)
    assert frame.dims == (29, 1, 1)
    p = ferric.spatial_order(pts, frame)
    np.testing.assert_array_equal(p.gather(xs), np.sort(xs))


def test_index_runs_matches_a_dense_inverse_table():
    ids = [1, 2, 3, 7, 9, 10]
    r = ferric.IndexRuns(ids, 12)
    assert r.runs == [(1, 4), (7, 8), (9, 11)]
    dense = {g: k for k, g in enumerate(ids)}
    assert [r.local_of(g) for g in range(12)] == [dense.get(g) for g in range(12)]
    assert r.union(ferric.IndexRuns([4, 8], 12)).runs == [(1, 5), (7, 11)]
    assert 7 in r and 5 not in r
    with pytest.raises(ValueError):
        ferric.IndexRuns([3, 1], 12)


def test_orbital_set_moments_and_sorting():
    ints = _ints()
    s = ints.overlap()
    nao = s.shape[0]
    # Normalized AO unit vectors, reversed.
    c = np.zeros((nao, nao))
    for p in range(nao):
        ao = nao - 1 - p
        c[ao, p] = 1.0 / np.sqrt(s[ao, ao])
    orbs = ferric.OrbitalSet(ints, c)
    dip = ints.dipole()
    want = np.stack([np.einsum("mp,mn,np->p", c, d, c) for d in dip], axis=1)
    np.testing.assert_allclose(orbs.centers, want, atol=1e-12)
    frame = ferric.CurveFrame(orbs.centers)
    srt = orbs.sorted(frame)
    np.testing.assert_array_equal(srt.c, c[:, srt.order.order])
    keys = [frame.key(x) for x in srt.centers]
    assert keys == sorted(keys)


def test_atom_ao_ranges_match_ao_atoms():
    ints = _ints()
    ao_atoms = np.array(ints.ao_atoms())
    ranges = ferric.atom_ao_ranges(ints)
    assert ranges == [(0, 5), (5, 6), (6, 7)]
    for a, (lo, hi) in enumerate(ranges):
        assert (ao_atoms[lo:hi] == a).all()


def test_index_runs_within_and_submatrix_match_numpy():
    rng = np.random.default_rng(3)
    pts = rng.uniform(-4.0, 4.0, (40, 3))
    centre, r = [0.5, -0.2, 0.1], 3.0
    want = np.flatnonzero(((pts - centre) ** 2).sum(axis=1) <= r * r)
    rows = ferric.IndexRuns.within(pts, centre, r)
    assert 0 < len(rows) < 40
    assert rows.universe == 40
    assert rows.indices() == want.tolist()
    assert len(ferric.IndexRuns.within(pts, centre, np.inf)) == 40
    # The boundary is a member.
    line = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    assert ferric.IndexRuns.within(line, [0.0, 0.0, 0.0], 2.0).indices() == [0, 1]
    with pytest.raises(ValueError):
        ferric.IndexRuns.within(pts, centre, -1.0)

    a = rng.normal(size=(40, 12))
    cols = ferric.IndexRuns([0, 1, 2, 5, 9, 10], 12)
    np.testing.assert_array_equal(
        ferric.submatrix(a, rows, cols), a[np.ix_(want, cols.indices())]
    )
    with pytest.raises(ValueError):
        ferric.submatrix(a.T, rows, cols)
