"""``ferric.execute_contraction`` against ``numpy.einsum``, with operands in
memory, on disk, recomputed and from a Python function; the bits must be the
same in all of them, and the traffic what the plan says."""

from __future__ import annotations

import ferric
import numpy as np
import pytest

NAUX, NO, NV = 20, 3, 6
SPEC = "Pac,Pbd,ijcd->ijab"
SHAPES = [(NAUX, NV, NV), (NAUX, NV, NV), (NO, NO, NV, NV)]


@pytest.fixture
def tensors():
    rng = np.random.default_rng(7)
    return rng.standard_normal(SHAPES[0]), rng.standard_normal(SHAPES[2])


def sliced_plan(tier: str, **kwargs):
    """Slices of 4 ``a``: (ac|bd), its gathered copy and the output block."""
    places = [("P", 7, tier), 0, "memory"]
    whole = ferric.plan_contraction(SPEC, SHAPES, 10**9, placements=places)
    held = sum(n for _, n in whole["resident"])
    budget = 8 * (held + 2 * 4 * NV**3 + NO**2 * 4 * NV)
    p = ferric.plan_contraction(SPEC, SHAPES, budget, placements=places, **kwargs)
    assert p["fits"]
    assert (p["split"]["index"], p["split"]["width"]) == ("a", 4)
    return p


def bar(b, t):
    """Rounding of a sum of ``n`` products of three, in any order."""
    size = np.einsum(SPEC, abs(b), abs(b), abs(t))
    return 2 * (NAUX * NV**2 + 5) * np.finfo(float).eps * size


def test_one_plan_gives_the_same_bits_from_every_tier(tensors):
    b, t = tensors
    rows = b.reshape(NAUX, -1)
    plan = sliced_plan("disk")
    calls = []

    def producer(r0, panel):
        calls.append((r0, len(panel)))
        return rows[r0 : r0 + len(panel)]

    sources = {
        "memory": ferric.Panels.from_array(rows, "memory", 7),
        "store": ferric.PanelStore.from_array(rows, 7),
        "disk": ferric.Panels.from_array(rows, "disk", 7),
        "recompute": ferric.Panels.from_array(rows, "recompute", 7),
        "function": producer,
    }
    got, moved = {}, {}
    for name, b_source in sources.items():
        got[name], moved[name] = ferric.execute_contraction(plan, [b_source, 0, t])
    want = np.einsum(SPEC, b, b, t)
    assert np.all(abs(got["disk"] - want) <= bar(b, t))
    for name in sources:
        assert got[name].tobytes() == got["disk"].tobytes(), name

    # One pass over the factor per slice, although it is two operands.
    traffic = 2 * b.nbytes
    assert plan["bytes_read"] == traffic
    assert moved["disk"]["bytes_read"] == traffic
    assert moved["recompute"]["bytes_recomputed"] == traffic
    assert moved["memory"] == moved["store"]
    assert set(moved["memory"].values()) == {0}
    assert calls == 2 * [(0, 7), (7, 7), (14, 6)]


def test_out_scale_and_beta(tensors):
    b, t = tensors
    plan = ferric.plan_contraction(SPEC, SHAPES, 1000)
    out = np.ones((NO, NO, NV, NV))
    got, _ = ferric.execute_contraction(
        plan, [b, b, t], out=out, scale=-0.5, beta=2, over_budget=True
    )
    assert got is out
    want = 2 - 0.5 * np.einsum(SPEC, b, b, t)
    assert np.all(abs(out - want) <= bar(b, t) + 1e-15)
    # An array in another order is copied, not refused.
    again, _ = ferric.execute_contraction(
        plan, [b, b, np.asfortranarray(t)], over_budget=True
    )
    plain, _ = ferric.execute_contraction(plan, [b, b, t], over_budget=True)
    assert again.tobytes() == plain.tobytes()


def test_an_output_on_disk(tensors):
    b, t = tensors
    out = ferric.PanelStore(NO, NO * NV**2, "disk")
    plan = ferric.plan_contraction(SPEC, SHAPES, 1000, output=("i", 1, "disk"))
    got, moved = ferric.execute_contraction(plan, [b, b, t], out=out, over_budget=True)
    assert got is out
    assert moved["bytes_written"] == plan["bytes_written"] == 8 * NO**2 * NV**2
    dense, _ = ferric.execute_contraction(plan, [b, b, t], over_budget=True)
    assert out.read_rows(0, NO).tobytes() == dense.tobytes()
    with pytest.raises(ValueError, match="beta"):
        ferric.execute_contraction(plan, [b, b, t], out=out, beta=1.0, over_budget=True)


def test_a_plan_over_its_budget_is_refused(tensors):
    b, t = tensors
    plan = ferric.plan_contraction(SPEC, SHAPES, 1000)
    assert not plan["fits"]
    with pytest.raises(ferric.MemoryBudgetError, match="over_budget=True"):
        ferric.execute_contraction(plan, [b, b, t])
    ferric.execute_contraction(plan, [b, b, t], over_budget=True)


def test_the_copy_of_an_operand_counts(tensors):
    b, t = tensors
    peak = ferric.plan_contraction(SPEC, SHAPES, 10**9)["peak_bytes"]
    turned = np.asfortranarray(t)
    for extra, fits in ((t.nbytes - 1, False), (t.nbytes, True)):
        plan = ferric.plan_contraction(SPEC, SHAPES, peak + extra)
        assert plan["fits"] and plan["peak_bytes"] == peak
        ferric.execute_contraction(plan, [b, b, t])
        if fits:
            ferric.execute_contraction(plan, [b, b, turned])
        else:
            with pytest.raises(ferric.MemoryBudgetError, match="operand 2"):
                ferric.execute_contraction(plan, [b, b, turned])


def test_the_peak_is_reserved_in_the_pool(tensors):
    _, t = tensors
    plan = sliced_plan("recompute")
    rows = tensors[0].reshape(NAUX, -1)
    held = []

    def producer(r0, panel):
        held.append(ferric.ferric._memory_pool_state()["outstanding_bytes"])
        return rows[r0 : r0 + len(panel)]

    ferric.execute_contraction(plan, [producer, 0, t])
    assert min(held) >= plan["peak_bytes"]
    assert not ferric.ferric._memory_pool_state()["installed"]


def test_a_producer_exception_propagates(tensors):
    _, t = tensors

    def producer(r0, panel):
        raise KeyError("no such row")

    with pytest.raises(KeyError, match="no such row"):
        ferric.execute_contraction(sliced_plan("recompute"), [producer, 0, t])


def test_what_is_not_as_planned_is_a_value_error(tensors):
    b, t = tensors
    rows = b.reshape(NAUX, -1)
    plan = sliced_plan("disk")
    good = ferric.Panels.from_array(rows, "disk", 7)
    for operands in (
        [good, 0],
        [b, 0, t],
        [ferric.Panels.from_array(rows, "disk", 5), 0, t],
        [good, good, t],
        [good, 0, t[:, :, :, :-1]],
        [good, 0, "t"],
        [good, 0, lambda r0, panel: None],
    ):
        with pytest.raises(ValueError):
            ferric.execute_contraction(plan, operands)
    with pytest.raises(ValueError, match="beta"):
        ferric.execute_contraction(plan, [good, 0, t], beta=1.0)
    edited = {**plan, "budget_bytes": 10**9}
    with pytest.raises(ValueError, match="changed"):
        ferric.execute_contraction(edited, [good, 0, t])
    ferric.execute_contraction(plan, [good, 0, t])
