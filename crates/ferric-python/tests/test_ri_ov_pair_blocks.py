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
