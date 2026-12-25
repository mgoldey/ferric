"""Tensor-store prototyping blocks (`blocks/memory_plan.rs`, `blocks/store.rs`):
`MemoryPlan`, `WidthRule`, `widest_fitting`, `decide_all`, `Panels`,
`PanelStore` and `VecHistory`, each checked against a numpy (or plain
Python) reference, on every tier the block supports.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

TIERS = ["memory", "disk", "recompute"]
STORED = ["memory", "disk"]


@pytest.fixture(autouse=True)
def scratch(tmp_path):
    """Scratch files of the disk tier go to the test's own directory."""
    ferric.set_storage(None, str(tmp_path))
    yield tmp_path
    ferric.set_storage()


def _ref(rows, cols):
    r = np.arange(rows, dtype=float)[:, None]
    c = np.arange(cols, dtype=float)[None, :]
    return np.sin(0.37 * r + 1.1 * c) * (1.0 + r)


# ── MemoryPlan, WidthRule, widest_fitting ──


def test_memory_plan_peak_counts_residents_and_the_largest_transient():
    plan = ferric.MemoryPlan(10_000 * 8, "t")
    plan.reserve("a", 6000)
    plan.reserve("b", 3000, "transient")
    plan.reserve("c", 2000, "transient")
    plan.reserve("w", 100, "per_worker", workers=4)
    assert plan.peak_bytes == (6000 + 3000 + 400) * 8
    assert plan.fits()
    assert plan.remaining_bytes == 10_000 * 8 - plan.peak_bytes
    assert plan.fit_width(50) == plan.remaining_bytes // (50 * 8)
    assert plan.fit_width(50, workers=3) == plan.remaining_bytes // (50 * 8 * 3)
    rule = ferric.WidthRule(100, min=2, align=4)
    assert plan.fit_width_aligned(1, rule) == 100
    assert plan.fit_width_aligned(10, rule) == (plan.remaining_bytes // 80) // 4 * 4
    assert ("w", 3200, "per_worker", 4) in plan.reservations()
    plan.reserve("a", 7000)  # replaces, does not add
    assert not plan.fits()
    with pytest.raises(ferric.MemoryBudgetError, match="requires"):
        plan.check()
    assert "a" in plan.report()


def test_width_rule_and_widest_fitting():
    r = ferric.WidthRule(64, min=3, align=8)
    for avail, per in [(10_000, 7), (100, 7), (1, 7), (0, 0), (500, 9)]:
        raw = avail // per if per else 2**62
        clamped = min(max(raw, 3), 64)
        assert r.width_within(avail, per) == max(clamped - clamped % 8, 3)
    assert ferric.WidthRule.up_to(5).width_within(10**9, 1) == 5
    assert ferric.widest_fitting(100, lambda w: w * w <= 2000) == 44
    assert ferric.widest_fitting(100, lambda w: False) == 1
    assert ferric.widest_fitting(7, lambda w: True) == 7

    def boom(w):
        raise KeyError("fits failed")

    with pytest.raises(KeyError):
        ferric.widest_fitting(10, boom)


def test_pool_counts_what_it_does_not_refuse(capfd):
    """Planted mistake: a ``count`` that reserves refuses ``firm``."""
    pool = ferric.MemoryPool(1000)
    held = pool.count("vectors", 400)
    assert (pool.available_bytes, pool.reservable_bytes) == (600, 1000)
    assert pool.try_reserve("soft", 700) is None
    firm = pool.reserve("firm", 900)
    assert pool.peak_bytes == pool.over_budget_bytes == 1300
    assert "[memory-budget]" in capfd.readouterr().err
    with pytest.raises(ferric.MemoryBudgetError):
        pool.reserve("more", 200)
    firm.release()
    assert (firm.bytes, pool.outstanding_bytes, pool.counted_bytes) == (0, 400, 400)
    held.release()
    assert pool.available_bytes == pool.capacity_bytes == 1000


def test_sum_blocks_keep_their_block_at_every_budget_that_holds_one():
    cuts = [ferric.SumBlocks(1000, a, 8, block=64) for a in (64 * 8, 200 * 8, 10**9)]
    assert [c.block for c in cuts] == [64, 64, 64]
    assert [c.outer for c in cuts] == [64, 192, 1000]
    terms = np.sin(np.arange(1000.0)) * 10.0 ** (np.arange(1000) % 17 - 8)

    def total(c):
        s = 0.0
        for p0, p1 in c.spans():
            for b0, b1 in c.blocks_in(p0, p1):
                s += float(np.add.accumulate(terms[b0:b1])[-1])
        return s

    assert len({total(c) for c in cuts}) == 1
    # One sum per held span instead differs: the terms are not benign.
    held = {
        sum(float(np.add.accumulate(terms[a:b])[-1]) for a, b in c.spans())
        for c in cuts
    }
    assert len(held) > 1
    tight = ferric.SumBlocks(1000, 10 * 8, 8, block=64)
    assert (tight.block, tight.outer) == (10, 10)
    assert ferric.SumBlocks(1000, 10**9, 8).block == 256


def test_numeric_budget_is_the_set_one_or_a_fixed_figure(monkeypatch):
    assert ferric.numeric_budget(12345)[0] == 12345
    for v in ("FERRIC_MEM_BUDGET_GB", "FERRIC_OOC_BUDGET_GB", "FERRIC_ERI3_BUDGET_GB"):
        monkeypatch.delenv(v, raising=False)
    nominal, source = ferric.numeric_budget()
    assert "nominal" in source and nominal == ferric.numeric_budget()[0]
    monkeypatch.setenv("FERRIC_MEM_BUDGET_GB", "3")
    assert ferric.numeric_budget() == (3 * 2**30, "FERRIC_MEM_BUDGET_GB")


# ── decide_all ──


def _plan():
    p = ferric.MemoryPlan(10_000 * 8, "decide")
    p.reserve("fixed", 2000)
    return p


def test_decide_all_keeps_what_fits_and_moves_in_order():
    small = [ferric.StoreWant("A", 100, 50, 4), ferric.StoreWant("B", 40, 50, 2)]
    rs = ferric.decide_all(_plan(), small, policy="auto", disk_free_bytes=10**15)
    assert [r.tier for r in rs] == ["memory", "memory"]

    big = [ferric.StoreWant("A", 200, 50, 4), ferric.StoreWant("B", 40, 50, 2)]
    plan = _plan()
    rs = ferric.decide_all(plan, big, policy="auto", disk_free_bytes=10**15)
    assert [(r.tier, r.panel_rows) for r in rs] == [("disk", 4), ("memory", 2)]
    # A disk tensor charges two panels (in use + read ahead).
    charged = {lab: b for lab, b, _, _ in plan.reservations()}
    assert charged["A"] == 2 * 4 * 50 * 8 and charged["B"] == 40 * 50 * 8

    # No disk room: a recomputable want drops to one panel instead.
    rec = [ferric.StoreWant("A", 200, 50, 4, recomputable=True), big[1]]
    plan = _plan()
    rs = ferric.decide_all(plan, rec, policy="auto", disk_free_bytes=0)
    assert [r.tier for r in rs] == ["recompute", "memory"]
    assert {lab: b for lab, b, _, _ in plan.reservations()}["A"] == 4 * 50 * 8

    with pytest.raises(ferric.MemoryBudgetError):
        ferric.decide_all(_plan(), big, policy="auto", disk_free_bytes=0)
    with pytest.raises(ferric.MemoryBudgetError):
        ferric.decide_all(_plan(), big, policy="memory")
    rs = ferric.decide_all(_plan(), small, policy="disk", disk_free_bytes=10**15)
    assert [r.tier for r in rs] == ["disk", "disk"]
    w = ferric.StoreWant("C", 3, 4, movable=False)
    assert not w.movable and not w.recomputable
    with pytest.raises(ValueError):
        ferric.decide_all(_plan(), small, policy="sometimes")


def test_decide_tier_dependent_matches_decide_all_on_a_fixed_plan():
    # A plan whose terms do not depend on the tiers decides as decide_all.
    wants = [("A", 200, 50, 4, False), ("B", 40, 50, 2, False)]
    seen = []

    def plan_for(tiers):
        seen.append(list(tiers))
        return 10_000 * 8, [("fixed", 2000, "resident")], wants

    peak, tiers = ferric.decide_tier_dependent(plan_for, "auto", 10**15)
    ref = ferric.decide_all(
        _plan(),
        [ferric.StoreWant(*w[:4]) for w in wants],
        disk_free_bytes=10**15,
    )
    assert tiers == [r.tier for r in ref] == ["disk", "memory"]
    assert seen[0] == [] and seen[-1] == tiers
    plan = _plan()
    ferric.decide_all(
        plan, [ferric.StoreWant(*w[:4]) for w in wants], disk_free_bytes=10**15
    )
    assert peak == plan.peak_bytes

    # A Python error in plan_for surfaces as itself.
    def broken(tiers):
        raise KeyError("plan_for failed")

    with pytest.raises(KeyError, match="plan_for failed"):
        ferric.decide_tier_dependent(broken)
    with pytest.raises(ValueError):
        ferric.decide_tier_dependent(plan_for, "sometimes")


# ── Panels ──


@pytest.mark.parametrize("tier", TIERS)
def test_panels_from_a_python_producer(tier):
    rows, cols = 10, 3
    ref = _ref(rows, cols)
    calls = []

    def produce(r0, panel):
        calls.append(r0)
        panel[:] = ref[r0 : r0 + panel.shape[0]]

    p = ferric.Panels(rows, cols, produce, ferric.Residency(tier, 4))
    assert (p.rows, p.cols, p.panel_rows, p.npanels, p.tier) == (10, 3, 4, 3, tier)
    assert calls == ([] if tier == "recompute" else [0, 4, 8])
    np.testing.assert_array_equal(p.to_numpy(), ref)
    seen = [(r0, panel.shape) for r0, panel in p]
    assert seen == [(0, (4, 3)), (4, (4, 3)), (8, (2, 3))]
    assert p.with_panel(1, lambda r0, v: (r0, v.sum())) == (4, ref[4:8].sum())
    _, v = p.panel(2)
    np.testing.assert_array_equal(v, ref[8:])
    got = []
    p.for_each_panel(lambda r0, v: got.append(v.copy()))
    np.testing.assert_array_equal(np.concatenate(got), ref)
    # Recomputed panels call the producer on every read.
    assert len(calls) == (3 + 3 + 1 + 1 + 3 if tier == "recompute" else 3)


@pytest.mark.parametrize("tier", TIERS)
def test_panels_producer_may_return_and_its_errors_propagate(tier):
    ref = _ref(7, 2)
    p = ferric.Panels(
        7, 2, lambda r0, v: ref[r0 : r0 + len(v)] * 2.0, tier, panel_rows=3
    )
    np.testing.assert_array_equal(p.to_numpy(), 2.0 * ref)
    np.testing.assert_array_equal(
        ferric.Panels.from_array(ref, tier, panel_rows=2).to_numpy(), ref
    )

    def bad(r0, v):
        raise ZeroDivisionError("producer failed")

    with pytest.raises(ZeroDivisionError):
        q = ferric.Panels(7, 2, bad, tier, panel_rows=3)
        q.to_numpy()
    with pytest.raises(ValueError, match="shape"):
        q = ferric.Panels(7, 2, lambda r0, v: np.zeros((1, 1)), tier, panel_rows=3)
        q.to_numpy()
    with pytest.raises(OSError):
        p.for_each_panel(lambda r0, v: (_ for _ in ()).throw(OSError("callback")))


# ── PanelStore ──


@pytest.mark.parametrize("tier", STORED)
def test_panel_store_round_trip(tier):
    rows, cols = 9, 5
    ref = _ref(rows, cols)
    s = ferric.PanelStore(rows, cols, tier, panel_rows=4)
    assert (s.rows, s.cols, s.panel_rows, s.tier) == (9, 5, 4, tier)
    s.write_rows(0, ref[:4])
    s.write_rows(4, ref[4:].ravel())
    s.write_rows(2, np.asfortranarray(ref[2:4]))  # non-contiguous input is copied
    s.finish_writes()
    np.testing.assert_array_equal(s.read_rows(3, 4), ref[3:7])
    np.testing.assert_array_equal(s.to_numpy(), ref)
    got = []
    s.for_each_panel(lambda r0, v: got.append((r0, v.copy())))
    assert [r0 for r0, _ in got] == [0, 4, 8]
    np.testing.assert_array_equal(np.concatenate([v for _, v in got]), ref)

    def double(v):
        v *= 2.0

    s.update_rows(1, 3, double)
    s.update_rows(5, 1, lambda v: v + 1.0)
    want = ref.copy()
    want[1:4] *= 2.0
    want[5] += 1.0
    np.testing.assert_array_equal(s.to_numpy(), want)
    with pytest.raises(ferric.FerricError, match="rows 8..10 of 9"):
        s.write_rows(8, ref[:2])
    np.testing.assert_array_equal(ferric.PanelStore.from_array(ref, 3).to_numpy(), ref)


def test_panel_store_has_no_recompute_tier():
    with pytest.raises(ferric.FerricError, match="recompute"):
        ferric.PanelStore(3, 3, "recompute")


# ── VecHistory ──


def test_vec_history_matches_numpy_and_is_the_same_on_disk():
    rng = np.random.default_rng(3)
    dim = 3001
    vs = [rng.standard_normal(dim) for _ in range(4)]
    x = rng.standard_normal(dim)
    block = rng.standard_normal((2, dim))
    out = {}
    for tier in STORED:
        h = ferric.VecHistory(3, dim, tier)
        assert (h.capacity, h.dim, h.tier, len(h)) == (3, dim, tier, 0)
        slots = [h.push(v) for v in vs]
        assert slots == [0, 1, 2, 0] and len(h) == 3
        order = h.logical_order()
        assert order == [1, 2, 0] and h.last_slot() == 0
        live = vs[1:]
        for s, v in zip(order, live):
            np.testing.assert_array_equal(h.read(s), v)
        dots = h.dots_with(order, x)
        np.testing.assert_allclose(dots, [v @ x for v in live], rtol=1e-13)
        assert h.dot_with(order[0], x) == dots[0]
        c = [0.5, -1.25, 2.0]
        comb = h.combine(c, order)
        np.testing.assert_allclose(
            comb, sum(ci * v for ci, v in zip(c, live)), rtol=1e-13, atol=1e-13
        )
        proj = [h.project_out(block, panel) for panel in (3, 2)]
        v = np.array([h.read(s) for s in range(3)])
        want = block - (block @ v.T) @ v
        np.testing.assert_allclose(proj[0], want, rtol=0, atol=1e-10 * abs(want).max())
        # Two panels: the second sees what the first left.
        want = block - (block @ v[:2].T) @ v[:2]
        want -= np.outer(want @ v[2], v[2])
        np.testing.assert_allclose(proj[1], want, rtol=0, atol=1e-10 * abs(want).max())
        with pytest.raises(ValueError):
            h.project_out(block[:, :-1], 3)
        out[tier] = (dots, comb, *proj)
        h.clear()
        with pytest.raises(ValueError):
            h.last_slot()
    assert out["memory"][0] == out["disk"][0]
    for mem, disk in zip(out["memory"][1:], out["disk"][1:]):
        np.testing.assert_array_equal(mem, disk)
    assert ferric.VecHistory.capacity_elems(3, dim) >= 3 * dim


@pytest.mark.parametrize("ranks", [1, 2, 3, 6])
def test_distribute_by_cost_covers_the_panels_and_balances(ranks):
    costs = [5.0, 1.0, 1.0, 1.0, 4.0]
    runs = ferric.distribute_by_cost(costs, ranks)
    assert len(runs) == ranks
    assert [p for lo, hi in runs for p in range(lo, hi)] == list(range(len(costs)))
    share = sum(costs) / ranks
    assert all(abs(sum(costs[lo:hi]) - share) <= max(costs) for lo, hi in runs)


def test_distribute_by_cost_refuses_bad_input():
    with pytest.raises(ValueError):
        ferric.distribute_by_cost([1.0], 0)
    with pytest.raises(ValueError):
        ferric.distribute_by_cost([float("nan")], 2)


def test_exchange_plan_counts_bytes():
    # Rows 4 + 3 + 3 of a 10 x 6 matrix to two columns each: a rank keeps 2 of
    # its 6 columns and sends 4.
    held = [(0, 4, 0, 6), (4, 7, 0, 6), (7, 10, 0, 6)]
    wanted = [(0, 10, 0, 2), (0, 10, 2, 4), (0, 10, 4, 6)]
    rounds, sent, buffers = ferric.exchange_plan(held, wanted)
    assert (rounds, sent) == (1, [128, 96, 96])
    # One round holds all it sends (6 columns) and receives (10 x 2).
    assert buffers == [8 * (24 + 20), 8 * (18 + 20), 8 * (18 + 20)]
    split = ferric.exchange_plan(held, wanted, max_elems=12)
    assert split[0] == 4 and split[1] == sent
    with pytest.raises(Exception, match="wants"):
        ferric.exchange_plan(held[:2] + [(7, 9, 0, 6)], wanted)


@pytest.mark.parametrize("storage", ["memory", "disk"])
@pytest.mark.parametrize("max_elems", [None, 12])
def test_redistribute_moves_rows_to_columns(storage, max_elems):
    m = np.arange(60.0).reshape(10, 6)
    held = [(0, 4, 0, 6), (4, 7, 0, 6), (7, 10, 0, 6)]
    wanted = [(0, 10, 0, 2), (0, 10, 2, 4), (0, 10, 4, 6)]
    parts, sent = ferric.redistribute(
        m, held, wanted, panel_rows=2, max_elems=max_elems, storage=storage
    )
    for part, (r0, r1, c0, c1) in zip(parts, wanted, strict=True):
        np.testing.assert_array_equal(part, m[r0:r1, c0:c1])
    assert sent == ferric.exchange_plan(held, wanted, max_elems)[1]
    with pytest.raises(ValueError):
        ferric.redistribute(m, held, wanted[:2] + [(0, 11, 4, 6)])


def _trace_log(b, scale, sign):
    y = b * scale
    pi = sign[:, None] * (y @ y.T)
    s, logdet = np.linalg.slogdet(np.eye(len(b)) + pi)
    assert s > 0
    return logdet - np.trace(pi)


@pytest.mark.parametrize("ranks", [1, 2, 3, 6])
@pytest.mark.parametrize("n_pos", [None, 7])
def test_ring_log_det_summands_match_numpy(ranks, n_pos):
    # The minus rows are small, so that the signed determinant stays positive.
    b = 0.1 * _ref(9, 12) / np.arange(1.0, 10.0)[:, None]
    sign = np.where(np.arange(9) < (9 if n_pos is None else n_pos), 1.0, -1.0)
    if n_pos is not None:
        b[n_pos:] *= 0.2
    scales = np.array([1.0 / (w + np.arange(1.0, 13.0)) for w in (0.1, 1.0, 4.0)]) * 6
    want = [_trace_log(b, s, sign) for s in scales]
    assert max(abs(x) for x in want) > 1e-3
    for widths in (None, (1, 2, 1), (4, 3, 2)):
        got, sent = ferric.ring_log_det_summands(
            b, scales, ranks, widths=widths, n_pos=n_pos
        )
        # A few hundred roundings of numbers of order one.
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13)
        assert (sum(sent) > 0) == (ranks > 1)


def test_ring_log_det_summands_rejects_bad_shapes():
    with pytest.raises(ValueError, match="scales"):
        ferric.ring_log_det_summands(np.ones((3, 4)), np.ones((2, 5)), 2)
    with pytest.raises(ValueError, match="empty"):
        ferric.ring_log_det_summands(np.ones((3, 4)), np.ones((2, 4)), 0)


def test_drpa_ring_plan_peak_falls_with_ranks():
    naux, nov, last = 3000, 100_000, None
    for ranks in (1, 2, 3, 6):
        p = ferric.drpa_ring_plan(naux, nov, 48, ranks, memory_budget_gb=1e5)
        rows = p["aux_rows"]
        assert rows[0][0] == 0 and rows[-1][1] == naux
        assert all(a[1] == b[0] for a, b in zip(rows, rows[1:]))
        peak = max(p["peak_bytes"]["memory"])
        assert peak > 8 * nov * max(b - a for a, b in rows)
        assert last is None or peak < last
        last = peak
        assert (min(p["bytes_sent"]) > 0) == (ranks > 1)
    with pytest.raises(Exception, match="distributed factorization"):
        ferric.drpa_ring_plan(100_000, nov, 48, 6, memory_budget_gb=1e5)


# ── block_grid ──


def test_block_grid_counts_blocks_from_zero_and_covers_a_span():
    assert ferric.block_grid(300) == [(0, 128), (128, 256), (256, 300)]
    assert ferric.block_grid(10, 4, span=(5, 7)) == [(4, 8)]
    assert ferric.block_grid(10, 4, span=(3, 9)) == [(0, 4), (4, 8), (8, 10)]
    # 40 rows per item: 4 items (160 rows) are the fewest, a power of two, of
    # 128 rows or more.
    assert ferric.block_grid(9, 128, per_item=40) == [(0, 4), (4, 8), (8, 9)]
    with pytest.raises(ValueError, match="block_grid"):
        ferric.block_grid(10, 4, span=(5, 11))
