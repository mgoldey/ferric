"""`ferric.ri_ov_pair_blocks`: the RI pair blocks of the production
occupied-panel pair loop.

Anchor: numpy's `B_i^T B_tail` on the same aux-major factor. One panel runs
the same GEMM shapes as numpy's wide product but not necessarily the same
BLAS kernel, so the bar is rounding (1e-13 relative to the largest block
element); the tiers and waves must agree with each other bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

NAUX, NOCC, NVIR = 23, 5, 4


def _factor(seed: int, nocc: int = NOCC, nvir: int = NVIR) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((NAUX, nocc * nvir))


def _reference(bl, nvl, br, nvr, triangular):
    nocc = bl.shape[1] // nvl
    out = []
    for i in range(nocc):
        j0 = i if triangular else 0
        out.append(bl[:, i * nvl : (i + 1) * nvl].T @ br[:, j0 * nvr :])
    return out


@pytest.mark.parametrize("triangular", [True, False])
def test_same_factor_matches_numpy(triangular):
    b = _factor(1)
    got = ferric.ri_ov_pair_blocks(b, NVIR, triangular=triangular)
    want = _reference(b, NVIR, b, NVIR, triangular)
    assert len(got) == NOCC
    for g, w in zip(got, want):
        assert g.shape == w.shape
        np.testing.assert_allclose(g, w, rtol=0, atol=1e-13 * np.abs(w).max())


def test_two_factors_and_every_tier_give_the_same_bits():
    bl, br = _factor(2), _factor(3, nocc=3, nvir=6)
    want = _reference(bl, NVIR, br, 6, False)
    for panel in (None, 2):
        runs = [
            ferric.ri_ov_pair_blocks(
                bl,
                NVIR,
                br,
                6,
                triangular=False,
                panel_rows=panel,
                storage=storage,
                wave=wave,
            )
            for storage, wave in (
                ("memory", 1),
                ("memory", 4),
                ("disk", 2),
                ("recompute", 3),
            )
        ]
        for run in runs:
            for g, w, g0 in zip(run, want, runs[0]):
                np.testing.assert_allclose(g, w, rtol=0, atol=1e-13 * np.abs(w).max())
                assert np.array_equal(g, g0)


def test_bad_shapes_and_storage_are_refused():
    b = _factor(4)
    with pytest.raises(ValueError):
        ferric.ri_ov_pair_blocks(b, 3)
    with pytest.raises(ValueError):
        ferric.ri_ov_pair_blocks(b, NVIR, storage="tape")
    with pytest.raises(ValueError):
        ferric.ri_ov_pair_blocks(b, NVIR, np.zeros((NAUX + 1, NVIR)), NVIR)
    with pytest.raises(ValueError):
        ferric.ri_ov_pair_blocks(b, NVIR, minus_left=np.zeros((NAUX, NVIR)))
    with pytest.raises(ValueError):
        ferric.ri_ov_pair_blocks(b, NVIR, minus_right=b)


def test_signed_blocks_match_numpy_at_every_tier():
    # Two factors over the same orbitals, the subtracted one in a smaller aux
    # basis.
    b, m = _factor(5), 0.4 * _factor(6)[:17]
    want = [
        p - q
        for p, q in zip(
            _reference(b, NVIR, b, NVIR, True), _reference(m, NVIR, m, NVIR, True)
        )
    ]
    assert max(np.abs(q).max() for q in _reference(m, NVIR, m, NVIR, True)) > 0.1
    for panel in (None, 2):
        runs = [
            ferric.ri_ov_pair_blocks(b, NVIR, panel_rows=panel, storage=s, minus_left=m)
            for s in ("memory", "disk", "recompute")
        ]
        for run in runs:
            for g, w, g0 in zip(run, want, runs[0]):
                np.testing.assert_allclose(g, w, rtol=0, atol=1e-12 * np.abs(w).max())
                assert np.array_equal(g, g0)


# ── both spins' factors in the open-shell dRPA ──

FREQS = [0.05, 0.6, 3.0]
E_A = ([-1.3, -0.9, -0.7, -0.5, -0.4], [0.2, 0.45, 0.9, 1.7])
E_B = ([-1.2, -0.8, -0.6], [0.1, 0.3, 0.5, 0.95, 1.8])


def _summand(channels, w, sign=None):
    """numpy: ln det(I + sum_s B_s S^2 B_s^T) - tr, rows signed by `sign`."""
    p = 0.0
    for b, (eo, ev) in channels:
        e = (np.array(ev)[None, :] - np.array(eo)[:, None]).ravel()
        p = p + (b * (2.0 * e / (w * w + e * e))) @ b.T
    if sign is not None:
        p = sign[:, None] * p
    lam = np.linalg.eigvals(np.eye(len(p)) + p)
    return float(np.sum(np.log(lam)).real - np.trace(p))


@pytest.mark.parametrize("signed", [False, True])
def test_open_shell_drpa_summands_match_numpy_at_every_tier(signed):
    ba, bb = 0.2 * _factor(7), 0.2 * _factor(8, nocc=3, nvir=5)
    ma, mb = 0.3 * ba[:9], 0.3 * bb[:9]
    minus = (ma, mb) if signed else None
    if signed:
        sign = np.r_[np.ones(NAUX), -np.ones(9)]
        ch = [(np.vstack([ba, ma]), E_A), (np.vstack([bb, mb]), E_B)]
    else:
        sign, ch = None, [(ba, E_A), (bb, E_B)]
    want = [_summand(ch, w, sign) for w in FREQS]
    # Not vacuous: each spin contributes.
    assert abs(_summand(ch[:1], 0.6, sign) - want[1]) > 1e-3
    for rows, width in ((None, None), (2, 3)):
        runs = [
            ferric.u_rpa_trace_log_summands(
                (ba, bb), (E_A, E_B), FREQS, minus, (s, rows), (width, n)
            )
            for s, n in (("memory", None), ("disk", 1), ("recompute", 2))
        ]
        np.testing.assert_allclose(runs[0], want, rtol=1e-11)
        assert runs[1] == runs[0] and runs[2] == runs[0]


def test_u_b_ov_store_plan_moves_the_factors_off_memory():
    shape = (400, 100, (20, 80), (19, 81), 20)
    ample = ferric.u_b_ov_store_plan(shape, 10**11, pairs=True)
    assert [r.tier for r in ample["residency"]] == ["memory", "memory"]
    # Both whole factors, by hand.
    whole = 8 * 400 * (20 * 80 + 19 * 81)
    assert ample["resident_bytes"] == whole
    # Half the peak still holds the factors: only the frequency panel
    # narrows. The factors' own size leaves no room for a loop beside them.
    half = ferric.u_b_ov_store_plan(shape, ample["peak_bytes"] // 2, pairs=True)
    assert [r.tier for r in half["residency"]] == ["memory", "memory"]
    assert half["width"] < ample["width"]
    assert half["peak_bytes"] <= ample["peak_bytes"] // 2
    tight = ferric.u_b_ov_store_plan(shape, whole, pairs=True)
    assert "memory" not in [r.tier for r in tight["residency"]]
    assert tight["peak_bytes"] <= whole
    with pytest.raises(ferric.MemoryBudgetError):
        ferric.u_b_ov_store_plan(shape, 1000)


def _covered(tiles, nocc, nocc_right, triangular):
    seen = np.zeros((nocc, nocc_right), dtype=int)
    for i, j0, j1 in tiles:
        assert 0 <= j0 < j1 <= nocc_right
        seen[i, j0:j1] += 1
    want = np.ones((nocc, nocc_right), dtype=int)
    if triangular:
        want = np.triu(want)
    return np.array_equal(seen, want)


def test_pair_tiles_cover_every_pair_once_in_order():
    for nocc, nvir in [(1, 3), (5, 87), (9, 30), (50, 344)]:
        tiles = ferric.ri_pair_tiles(nocc, nvir)
        assert _covered(tiles, nocc, nocc, True)
        assert tiles == sorted(tiles)
    tiles = ferric.ri_pair_tiles(4, 20, nocc_right=6, nvir_right=50, triangular=False)
    assert _covered(tiles, 4, 6, False)


def test_pair_tiles_are_blocks_of_the_pair_grid():
    # Blocks of 4 right orbitals for 87 virtuals (256 columns, rounded up to a
    # power of two): no tile crosses a multiple of 4.
    water = ferric.ri_pair_tiles(5, 87)
    assert all(j0 // 4 == (j1 - 1) // 4 for _, j0, j1 in water)
    # A triangular row starts at i, inside its block.
    assert (3, 3, 4) in water and (4, 4, 5) in water
    # More tiles than occupied orbitals: the cores beyond nocc have work.
    assert len(water) > 5
    # 344 virtuals: one right orbital per block, a tile per pair.
    assert all(j1 - j0 == 1 for _, j0, j1 in ferric.ri_pair_tiles(50, 344))
