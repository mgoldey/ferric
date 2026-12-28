"""`ferric.RaggedStore`: ragged rows on every tier give the same bits.

Anchor: a NumPy list of rows built by the same producer; each tier's row,
row-run, panel and whole-store reads must equal it bit for bit, and the
recompute tier must call the producer once per row read.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

LENS = [3, 0, 7, 1, 5, 2]


def _row(r: int) -> np.ndarray:
    rng = np.random.default_rng(100 + r)
    return rng.standard_normal(LENS[r])


@pytest.mark.parametrize("tier", ["memory", "disk", "recompute"])
def test_every_tier_gives_the_same_bits(tier):
    want = [_row(r) for r in range(len(LENS))]
    calls = []

    def producer(r):
        calls.append(r)
        return _row(r)

    s = ferric.RaggedStore.build(LENS, producer, tier=tier, panel_rows=2)
    assert (s.tier, s.n_rows, len(s), s.total) == (tier, 6, 6, sum(LENS))
    built = len(calls)
    for r, w in enumerate(want):
        assert s.row_len(r) == LENS[r]
        assert np.array_equal(s.row(r), w)
    assert np.array_equal(s.rows(2, 3), np.concatenate(want[2:5]))
    assert np.array_equal(s.to_array(), np.concatenate(want))
    panels = s.panels()
    assert [(r0, n) for r0, n, _ in panels] == [(0, 2), (2, 2), (4, 2)]
    for r0, n, v in panels:
        assert np.array_equal(v, np.concatenate(want[r0 : r0 + n]))
    spans = [(4, 6), (1, 3), (2, 2), (0, 3)]
    for (r0, r1), v in zip(spans, s.spans(spans), strict=True):
        assert np.array_equal(v, np.concatenate([np.zeros(0), *want[r0:r1]]))
    with pytest.raises(Exception):
        s.spans([(5, 7)])
    if tier == "recompute":
        assert built == 0 and len(calls) > len(LENS)
    else:
        assert built == len(LENS) and len(calls) == built


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_written_rows_round_trip(tier):
    s = ferric.RaggedStore(LENS, tier=tier)
    for r in range(len(LENS)):
        s.write_row(r, _row(r))
    s.finish_writes()
    for r in range(len(LENS)):
        assert np.array_equal(s.row(r), _row(r))


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_panels_are_written_and_read_in_one_call_each(tier):
    ends = np.cumsum([0, *LENS])
    whole = np.concatenate([_row(r) for r in range(len(LENS))])
    panels = ferric.RaggedStore.row_panels(LENS, 8)
    assert panels == [(0, 2), (2, 4), (4, 6)]
    assert ferric.RaggedStore.row_panels([2, 2], 0) == [(0, 1), (1, 2)]
    s = ferric.RaggedStore(LENS, tier=tier)
    for r0, r1 in panels:
        s.write_rows(r0, r1 - r0, whole[ends[r0] : ends[r1]])
    s.finish_writes()
    for r0, r1 in panels:
        assert np.array_equal(s.rows(r0, r1 - r0), whole[ends[r0] : ends[r1]])
    n = len(panels) if tier == "disk" else 0
    assert s.io_calls == (n, n)
    with pytest.raises(Exception):
        s.write_rows(0, 2, whole[:1])


def test_errors():
    with pytest.raises(ValueError):
        ferric.RaggedStore(LENS, tier="tape")
    with pytest.raises(Exception):
        ferric.RaggedStore(LENS, tier="recompute")
    s = ferric.RaggedStore(LENS)
    with pytest.raises(Exception):
        s.write_row(0, np.zeros(2))
    with pytest.raises(ValueError):
        s.row(6)
    bad = ferric.RaggedStore.build(LENS, lambda r: np.zeros(1), tier="recompute")
    with pytest.raises(Exception):
        bad.row(0)
