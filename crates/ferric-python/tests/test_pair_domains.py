"""`PairIndex` and `pair_domains` (`ferric_mp2::pair_domains`) against explicit
numpy distance tables."""

from __future__ import annotations

import numpy as np
import pytest

import ferric


def _centers():
    return np.random.default_rng(11).uniform(0.0, 12.0, (7, 3))


def test_pair_domains_match_a_distance_table():
    c = _centers()
    cut, couple = 7.0, 4.0
    pairs, coupled = ferric.pair_domains(c, cut, couple)
    dist = np.linalg.norm(c[:, None] - c[None], axis=2)
    want = [
        (i, j) for i in range(7) for j in range(i, 7) if i == j or dist[i, j] <= cut
    ]
    assert pairs == want
    assert 7 < len(pairs) < 28
    mid = np.array([0.5 * (c[i] + c[j]) for i, j in pairs])
    near = np.linalg.norm(mid[:, None] - mid[None], axis=2) <= couple
    assert coupled == [np.flatnonzero(row).tolist() for row in near]


def test_no_cutoff_keeps_everything():
    pairs, coupled = ferric.pair_domains(_centers())
    assert len(pairs) == 28
    assert all(row == list(range(28)) for row in coupled)
    with pytest.raises(ValueError):
        ferric.pair_domains(_centers(), -1.0)
    with pytest.raises(ValueError):
        ferric.pair_domains(np.zeros((3, 2)))


def test_pair_index_resolves_every_ordered_pair():
    pairs, _ = ferric.pair_domains(_centers(), 7.0)
    idx = ferric.PairIndex(7, pairs)
    assert idx.nocc == 7
    for a in range(7):
        for b in range(7):
            key = (min(a, b), max(a, b))
            want = (pairs.index(key), a > b) if key in pairs else None
            assert idx.get(a, b) == want
    for bad in ([(2, 1)], [(0, 7)], [(0, 1), (0, 1)]):
        with pytest.raises(ValueError):
            ferric.PairIndex(7, bad)
    with pytest.raises(ValueError):
        idx.get(0, 7)
