"""`ferric.mp2_t2_densities`: MP2 amplitudes as occupied slabs and the
gradient's unrelaxed densities and `x_ov`.

Anchor: the textbook numpy construction on the same `b_ov`. ferric's GEMM
blocking differs from numpy's, so the bar is rounding (1e-12 relative to the
largest element). The tiers must agree bit for bit at a given panel height.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

NAUX, NOCC, NVIR, NFROZEN = 19, 3, 5, 1


def _inputs():
    rng = np.random.default_rng(7)
    b = rng.standard_normal((NAUX, NOCC * NVIR))
    eps = np.concatenate(
        [-3.0 + 0.2 * np.arange(NFROZEN + NOCC), 0.5 + 0.3 * np.arange(NVIR)]
    )
    return b, eps


def _reference(b, eps, c_os, c_ss):
    nt = NFROZEN + NOCC
    eo, ev = eps[NFROZEN:nt], eps[nt:]
    k = (b.T @ b).reshape(NOCC, NVIR, NOCC, NVIR)
    d = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - ev
    t = k / d
    tt_mp2 = 2 * t - t.transpose(0, 3, 2, 1)
    p_oo = -np.einsum("iakb,jakb->ij", t, tt_mp2)
    p_vv = np.einsum("iajc,ibjc->ab", t, tt_mp2)
    tt = (c_os + c_ss) * t - c_ss * t.transpose(0, 3, 2, 1)
    x = np.einsum("iajb,Pjb->Pia", tt, b.reshape(NAUX, NOCC, NVIR)).reshape(NAUX, -1)
    return p_oo, p_vv, x


@pytest.mark.parametrize("scaling", [(1.0, 1.0), (1.2, 1.0 / 3.0)])
def test_matches_numpy(scaling):
    b, eps = _inputs()
    got = ferric.mp2_t2_densities(
        b,
        eps,
        NOCC,
        NFROZEN + NOCC,
        first_occ=NFROZEN,
        c_os=scaling[0],
        c_ss=scaling[1],
    )
    for g, w in zip(got, _reference(b, eps, *scaling)):
        np.testing.assert_allclose(g, w, rtol=0, atol=1e-12 * np.abs(w).max())


@pytest.mark.parametrize("panel", [None, 1, 2])
def test_every_tier_gives_the_same_bits(panel):
    b, eps = _inputs()
    runs = [
        ferric.mp2_t2_densities(
            b, eps, NOCC, NFROZEN + NOCC, first_occ=NFROZEN, panel_rows=panel, storage=s
        )
        for s in ("memory", "disk", "recompute")
    ]
    for run in runs[1:]:
        for g, g0 in zip(run, runs[0]):
            assert np.array_equal(g, g0)


def test_bad_inputs_are_refused():
    b, eps = _inputs()
    with pytest.raises(ValueError):
        ferric.mp2_t2_densities(b, eps, 4, NFROZEN + NOCC)
    with pytest.raises(ValueError):
        ferric.mp2_t2_densities(b, eps[:3], NOCC, NFROZEN + NOCC, first_occ=NFROZEN)
    with pytest.raises(ValueError):
        ferric.mp2_t2_densities(b, eps, NOCC, NFROZEN + NOCC, storage="tape")
