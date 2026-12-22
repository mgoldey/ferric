"""``ferric.plan_contraction`` against counts written out here: what a plan
holds and reads, that slicing a chain never holds its large intermediate, and
that the thread count does not enter."""

from __future__ import annotations

import os
import subprocess
import sys

import ferric
import pytest

NAUX, NO, NV = 200, 10, 40
B = (NAUX, NV, NV)
T = (NO, NO, NV, NV)
LADDER = ("Pac,Pbd,ijcd->ijab", [B, B, T])
TENSORS = NAUX * NV**2 + 2 * NO**2 * NV**2


def test_a_contraction_that_fits_is_not_split():
    p = ferric.plan_contraction("mk,kn->mn", [(30, 50), (50, 20)], 10**6)
    assert p["split"] is None and p["fits"]
    assert p["peak_bytes"] == 8 * (30 * 50 + 50 * 20 + 30 * 20)
    assert p["flops"] == 2 * 30 * 50 * 20
    assert p["bytes_read"] == p["bytes_recomputed"] == p["bytes_written"] == 0
    assert p["steps"][0]["classes"] == [
        ("m", "free-left"),
        ("n", "free-right"),
        ("k", "contracted"),
    ]


def test_the_ladder_is_sliced_around_the_whole_chain():
    # Per slice of 4 a: (ac|bd), its gathered copy, and the output block.
    need = 2 * 4 * NV**3 + NO**2 * 4 * NV
    budget = 8 * (TENSORS + need)
    p = ferric.plan_contraction(*LADDER, budget, placements=["memory", 0, "memory"])
    s = p["split"]
    assert (s["index"], s["width"], s["slices"]) == ("a", 4, 10)
    assert p["fits"] and p["peak_bytes"] == budget
    assert all(step["per_slice"] for step in p["steps"])
    assert max(step["transient_elems"] for step in p["steps"]) < NV**4
    assert p["memory_plan"].peak_bytes == p["peak_bytes"]
    # The same tensor twice is held once.
    twice = ferric.plan_contraction(*LADDER, 10**12)
    once = ferric.plan_contraction(*LADDER, 10**12, placements=["memory", 0, "memory"])
    assert twice["peak_bytes"] - once["peak_bytes"] == 8 * NAUX * NV**2


@pytest.mark.parametrize(
    "tier,key", [("disk", "bytes_read"), ("recompute", "bytes_recomputed")]
)
def test_a_stored_factor_is_read_once_per_slice(tier, key):
    p = ferric.plan_contraction(
        *LADDER, 8 * (TENSORS + 10 * NV**3), placements=[("P", 64, tier), 0, "memory"]
    )
    assert p["split"]["index"] == "a" and p["steps"][0]["stream"] == ("P", 64)
    assert p[key] == 8 * NAUX * NV**2 * p["split"]["slices"]


def test_a_budget_too_small_returns_the_smallest_plan_and_says_so():
    p = ferric.plan_contraction(*LADDER, 1000)
    assert not p["fits"] and p["split"]["width"] == 1
    assert "EXCEEDS THE BUDGET" in p["text"]


def test_the_plan_does_not_follow_the_thread_count():
    code = (
        "import ferric\n"
        f"for b in (10**6, 6*10**6, 2*10**7, 10**8):\n"
        f"    print(ferric.plan_contraction({LADDER[0]!r}, {LADDER[1]!r}, b)['text'])\n"
    )

    def text(threads: str) -> str:
        env = {**os.environ, "RAYON_NUM_THREADS": threads}
        r = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return r.stdout

    one = text("1")
    assert "split a" in one or "split b" in one
    assert one == text("5")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"placements": ["memory"]},
        {"placements": ["memory", 1, "memory"]},
        {"placements": ["disk", "memory", "memory"]},
        {"placements": [("P", 0, "disk"), "memory", "memory"]},
        {"placements": [("z", 1, "disk"), "memory", "memory"]},
        {"placements": [("P", 1, "tape"), "memory", "memory"]},
        {"output": ("a", 1, "disk")},
        {"output": ("i", 1, "recompute")},
    ],
)
def test_bad_placements_are_value_errors(kwargs):
    with pytest.raises(ValueError):
        ferric.plan_contraction(*LADDER, 10**9, **kwargs)
    with pytest.raises(ValueError):
        ferric.plan_contraction("ij,jk->k", [(2, 3), (3, 4)], 10**9)
