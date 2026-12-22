"""Pair-row tensors (`blocks/pair_rows.rs`) against numpy einsums on every
tier, and the open-shell CC and ADC(2) plans (`blocks/store_plans.rs`)."""

from __future__ import annotations

import numpy as np
import pytest

import ferric

TIERS = ["memory", "disk", "recompute"]
NAUX = 9


@pytest.fixture(autouse=True)
def scratch(tmp_path):
    ferric.set_storage(None, str(tmp_path))
    yield
    ferric.set_storage()


def _factor(rng, n):
    b = rng.standard_normal((NAUX, n, n))
    return b + b.transpose(0, 2, 1)


def _store(b):
    return ferric.PanelStore.from_array(b.reshape(NAUX, -1), panel_rows=4)


def test_same_set_ladder():
    rng = np.random.default_rng(1)
    no, nv = 3, 6
    b = _factor(rng, nv)
    tau = rng.standard_normal((no, no, nv, nv))
    tau = tau - tau.transpose(1, 0, 2, 3)
    tau = tau - tau.transpose(0, 1, 3, 2)
    want = np.einsum("Pac,Pbd,ijcd->ijab", b, b, tau, optimize=True)
    store, n = _store(b), nv * (nv - 1) // 2
    got = []
    for tier in TIERS:
        rows = ferric.Panels(
            n,
            n,
            lambda r0, p: ferric.antisym_pair_rows(store, nv, r0, p.shape[0]),
            tier,
            panel_rows=4,
        )
        got.append(ferric.pair_rows_ladder(rows, tau, True))
    np.testing.assert_allclose(got[0], want, atol=1e-11)
    assert np.array_equal(got[0], got[1]) and np.array_equal(got[0], got[2])
    with pytest.raises(ValueError, match="pair rows"):
        ferric.antisym_pair_rows(store, nv, n - 1, 2)


def test_two_set_ladder():
    rng = np.random.default_rng(2)
    va, vb = 4, 6
    x, y = _factor(rng, va), _factor(rng, vb)
    tau = rng.standard_normal((2, 3, va, vb))
    want = np.einsum("Pac,Pbd,ijcd->ijab", x, y, tau, optimize=True)
    sx, sy = _store(x), _store(y)
    got = []
    for tier in TIERS:
        rows = ferric.Panels(
            va * vb,
            va * vb,
            lambda r0, p: ferric.mixed_pair_rows(sx, va, sy, vb, r0, p.shape[0]),
            tier,
            panel_rows=5,
        )
        got.append(ferric.pair_rows_ladder(rows, tau, False))
    np.testing.assert_allclose(got[0], want, atol=1e-11)
    assert np.array_equal(got[0], got[1]) and np.array_equal(got[0], got[2])
    with pytest.raises(ValueError, match="pairs"):
        ferric.pair_rows_ladder(rows, tau[..., :-1], False)


def test_closed_shell_ladder():
    rng = np.random.default_rng(4)
    no, nv = 3, 7
    b = _factor(rng, nv)
    tau = rng.standard_normal((no, no, nv, nv))
    tau = tau + tau.transpose(1, 0, 3, 2)
    want = np.einsum("Pac,Pbd,ijcd->ijab", b, b, tau, optimize=True)
    store, n = _store(b), nv * (nv + 1) // 2
    got = []
    for tier in TIERS:
        rows = ferric.Panels(
            n,
            nv * nv,
            lambda r0, p: ferric.packed_ladder_rows(store, nv, r0, p.shape[0]),
            tier,
            panel_rows=5,
        )
        got.append(ferric.stored_ladder(rows, tau))
    np.testing.assert_allclose(got[0], want, atol=1e-11)
    assert np.array_equal(got[0], got[1]) and np.array_equal(got[0], got[2])
    with pytest.raises(ValueError, match="pair rows"):
        ferric.packed_ladder_rows(store, nv, n - 1, 2)
    held = [ferric.packed_ladder_rows_scratch_elems(nv, r) for r in (1, 5, 1000)]
    assert held[0] == nv * nv and held[1] == 5 * nv * nv and held[2] < 1000 * nv * nv
    with pytest.raises(ValueError, match="virtuals"):
        ferric.stored_ladder(rows, tau[:, :, :-1, :-1])


def test_sweep():
    rng = np.random.default_rng(3)
    na, nk, nd, nc = 6, 3, 4, 5
    whole = rng.standard_normal((NAUX, nk, nd))
    split = rng.standard_normal((NAUX, na, nc))
    s = np.einsum("Pkd,Pac->akdc", whole, split)
    ops = [
        rng.standard_normal(k)
        for k in ((2, nc), (4, nd), (3, 2, nd, nc), (5, nk, nd, nc))
    ]
    specs = (
        "akdc,ic->akdi",
        "akdc,id->akci",
        "akdc,pqdc->akpq",
        "akdc,ikdc->ai",
    )
    sw, ss = _store(whole), _store(split)
    got = []
    for tier in TIERS:
        rows = ferric.Panels(
            na,
            nk * nd * nc,
            lambda r0, p: ferric.factor_pair_rows(sw, ss, nc, r0, p.shape[0]),
            tier,
            panel_rows=4,
        )
        got.append(ferric.pair_row_sweep(rows, (nk, nd, nc), *ops))
    for k, spec in enumerate(specs):
        np.testing.assert_allclose(got[0][k], np.einsum(spec, s, ops[k]), atol=1e-11)
        assert all(np.array_equal(got[0][k], g[k]) for g in got[1:])
    with pytest.raises(ValueError, match="do not match"):
        ferric.pair_row_sweep(rows, (nk, nc, nd), *ops)


# A C6H5-size doublet in cc-pVTZ, carbon cores frozen.
SHAPE = ((15, 14), (229, 230), 250, 636)


@pytest.mark.parametrize(
    "plan",
    [ferric.u_ccsd_plan, ferric.u_ccsd_t_plan, ferric.u_linlccd_plan],
    ids=lambda f: f.__name__,
)
def test_open_shell_plans(plan):
    key = "teup" if plan is ferric.u_ccsd_t_plan else "vvvv"
    ample = plan(SHAPE, 2 * 10**11)
    assert {r.tier for r in ample[key]} == {"memory"}
    assert ample["ao"] == "memory"
    # (T) holds its integrals in about 7 GB, the ladder blocks take 33 GB.
    budget = 4 * 10**9 if plan is ferric.u_ccsd_t_plan else 10**10
    tight = plan(SHAPE, budget)
    assert {r.tier for r in tight[key]} != {"memory"}
    assert tight["plan"].peak_bytes <= budget < ample["plan"].peak_bytes
    with pytest.raises(ferric.MemoryBudgetError):
        plan(SHAPE, 10**8)


def test_linlccd_variants_and_adc2_plan():
    assert ferric.u_linlccd_plan(SHAPE, 10**11, "hh")["vvvv"] is None
    with pytest.raises(ValueError, match="variant"):
        ferric.u_linlccd_plan(SHAPE, 10**11, "pp")
    shape = (15, 243, 264, 666)
    ample = ferric.adc2_plan(shape, 2 * 10**10)
    assert (ample["theta"], ample["band"]) == ("memory", 15)
    # RI blocks 0.34 GB; theta (0.11 GB) beside them leaves no room for a
    # product, even of one orbital.
    tight = ferric.adc2_plan(shape, 450_000_000)
    assert tight["theta"] != "memory" and tight["band"] < 15
    assert tight["plan"].peak_bytes <= 450_000_000
