"""`Tiling`, `TileMap` and `SparsePanels`: block sparsity of the tensor store.

Anchor: a dense NumPy tensor with the element rule applied. Every tier and every
tile width must reproduce it bit for bit, without asking for a dropped tile.
"""

from __future__ import annotations

import ferric
import numpy as np
import pytest

ROWS, COLS, INNER, PANEL = 23, 19, 3, 5
THRESH = 0.05


def _bounds() -> np.ndarray:
    """Two decaying bands; rows 8..16 keep nothing, so panel 2 is empty."""
    r, c = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
    b = np.exp(-abs(r / 2 - c)) + 0.3 * np.exp(-abs(r / 2 - (c + 9) % COLS))
    b[8:16] = 0.0
    return b


def _tensor() -> np.ndarray:
    a = np.random.default_rng(7).standard_normal((ROWS, INNER, COLS))
    return np.where(_bounds()[:, None, :] > THRESH, a, 0.0)


def _map(width: int) -> ferric.TileMap:
    return ferric.TileMap(
        ferric.Tiling(ROWS, width), ferric.Tiling(COLS, width), _bounds(), THRESH
    )


def test_tiling_never_splits_a_unit():
    assert ferric.Tiling(10, 4).edges == [0, 4, 8, 10]
    t = ferric.Tiling(12, 4, offsets=[0, 1, 4, 10, 11])
    assert t.edges == [0, 4, 10, 12]
    assert (len(t), t.n, t.tile_of(9)) == (3, 12, 1)
    assert t.scaled(3).edges == [0, 12, 30, 36]
    with pytest.raises(ferric.InputError):
        ferric.Tiling(5, 0)
    with pytest.raises(ferric.InputError):
        ferric.Tiling(5, 2, offsets=[1, 3])
    with pytest.raises(ferric.InputError):
        t.tile_of(12)


@pytest.mark.parametrize("width", [1, 2, 5, 100])
def test_a_tile_is_kept_iff_the_element_rule_keeps_something_in_it(width):
    b = _bounds()
    m = _map(width)
    re, ce = m.rows.edges, m.cols.edges
    tile_max = np.empty((len(m.rows), len(m.cols)))
    for i in range(len(m.rows)):
        cols = {c for c0, c1 in m.col_runs(i) for c in range(c0, c1)}
        for j in range(len(m.cols)):
            tile_max[i, j] = b[re[i] : re[i + 1], ce[j] : ce[j + 1]].max()
            keep = tile_max[i, j] > THRESH
            assert m.bound(i, j) == (tile_max[i, j] if keep else None)
            assert all((c in cols) == keep for c in range(ce[j], ce[j + 1]))
    assert ferric.TileMap.from_tile_bounds(m.rows, m.cols, tile_max, THRESH) == m
    if width == 1:
        assert m.kept_elems == int((b > THRESH).sum())
    # thresh <= 0 keeps all, as the shell-pair rule does.
    assert ferric.TileMap(m.rows, m.cols, b, 0.0).kept_fraction == 1.0


@pytest.mark.parametrize("width", [1, 2, 100])
@pytest.mark.parametrize("tier", ["memory", "disk", "recompute"])
def test_every_tier_and_width_reproduces_the_dense_tensor(tier, width):
    a = _tensor()
    m = _map(width)
    calls = []

    def producer(r0, r1, c0, c1):
        calls.append((r0, r1, c0, c1))
        return a[r0:r1, :, c0:c1].reshape(-1, c1 - c0)

    s = ferric.SparsePanels(m, producer, INNER, tier, PANEL)
    assert (s.tier, len(s), s.total) == (tier, 5, INNER * m.kept_elems)
    assert np.array_equal(s.to_numpy(), a.reshape(ROWS, INNER * COLS))
    if width < 100:
        assert s.kept_panels == [0, 1, 3, 4]
        assert s.panel(2) == []
        assert all(r1 <= 10 or r0 >= 15 for r0, r1, _, _ in calls)
    streamed = s.panels()
    assert len(streamed) == len(s.kept_panels)
    for k, runs in zip(s.kept_panels, streamed):
        for (*at, x), (*at2, y) in zip(runs, s.panel(k), strict=True):
            assert at == at2
            assert np.array_equal(x, y)
    with pytest.raises(ferric.InputError):
        s.panel(5)


def test_decide_all_charges_the_kept_tiles():
    m = _map(2)
    w = ferric.SparsePanels.want("tiled", m, INNER, PANEL)
    assert (w.rows, w.cols, w.recomputable) == (ROWS, INNER * COLS, True)
    kept = INNER * m.kept_elems * 8
    dense = ROWS * COLS * INNER * 8
    assert kept < dense
    plan = ferric.MemoryPlan(budget_bytes=kept)
    (r,) = ferric.decide_all(plan, [w], policy="memory")
    assert r.tier == "memory"
    plan = ferric.MemoryPlan(budget_bytes=kept)
    full = ferric.StoreWant("dense", ROWS, INNER * COLS, PANEL)
    with pytest.raises(ferric.MemoryBudgetError):
        ferric.decide_all(plan, [full], policy="memory")


def test_bad_shapes_and_producer_errors_are_reported():
    t = ferric.Tiling(4, 2)
    with pytest.raises(ferric.InputError):
        ferric.TileMap(t, t, np.ones((3, 4)), 0.1)
    with pytest.raises(ferric.InputError):
        ferric.TileMap.from_tile_bounds(t, t, np.ones((4, 4)), 0.1)
    m = ferric.TileMap.dense(t, t)
    with pytest.raises(ferric.InputError):
        m.col_runs(2)
    with pytest.raises(ferric.InputError):
        ferric.SparsePanels(m, lambda *_: np.zeros((1, 1)))

    def boom(*_):
        raise KeyError("boom")

    s = ferric.SparsePanels(m, boom, residency="recompute")
    with pytest.raises(KeyError, match="boom"):
        s.to_numpy()
