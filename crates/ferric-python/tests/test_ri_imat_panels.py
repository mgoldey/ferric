"""`ferric.ri_imat_panels`, `ferric.rows_residency` and
`ferric.split_ao_source`: the RI-MP2 Lagrangian matrix from `b_full` held as
MO-row panels, and the panel and AO-source decisions.

Anchor: the textbook numpy contraction on the same arrays. ferric's GEMM
blocking differs from numpy's, so the bar is rounding (1e-12 relative to the
largest element). Tiers and panel heights must agree bit for bit (the panel
values are the same array here).
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

NAUX, NFROZEN, NOCC, NVIR = 13, 1, 3, 17
NT = NFROZEN + NOCC
NMO = NT + NVIR


def _inputs():
    rng = np.random.default_rng(3)
    return rng.standard_normal((NAUX, NOCC * NVIR)), rng.standard_normal(
        (NAUX, NMO, NMO)
    )


def _reference(x, b):
    x3 = x.reshape(NAUX, NOCC, NVIR)
    imat = np.zeros((NMO, NMO))
    imat[:, NFROZEN:NT] = -2 * np.einsum("Pia,Pqa->qi", x3, b[:, :, NT:])
    imat[:, NT:] = -2 * np.einsum("Pia,Pqi->qa", x3, b[:, :, NFROZEN:NT])
    return imat


def test_matches_numpy():
    x, b = _inputs()
    got = ferric.ri_imat_panels(x, b, NOCC, NT, first_occ=NFROZEN)
    want = _reference(x, b)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())


def test_every_tier_and_height_gives_the_same_bits():
    x, b = _inputs()
    first = ferric.ri_imat_panels(x, b, NOCC, NT, first_occ=NFROZEN)
    for panel in (None, 8, 16):
        for s in ("memory", "disk", "recompute"):
            got = ferric.ri_imat_panels(
                x, b, NOCC, NT, first_occ=NFROZEN, panel_rows=panel, storage=s
            )
            assert np.array_equal(got, first), (panel, s)


def test_bad_inputs_are_refused():
    x, b = _inputs()
    with pytest.raises(ValueError):
        ferric.ri_imat_panels(x, b[:, :, :-1], NOCC, NT, first_occ=NFROZEN)
    with pytest.raises(ValueError):
        ferric.ri_imat_panels(x, b, NOCC, NT + 1, first_occ=NFROZEN)
    with pytest.raises(ValueError):
        ferric.ri_imat_panels(x, b, NOCC, NT, first_occ=NFROZEN, storage="tape")
    with pytest.raises(Exception):
        ferric.ri_imat_panels(x, b, NOCC, NT, first_occ=NFROZEN, panel_rows=5)


def test_rows_residency_whole_or_aligned():
    rows, cols = 40, 1000
    whole = rows * cols * 8
    assert ferric.rows_residency(rows, cols, 0, 10 * whole) == ("memory", rows)
    _, panel = ferric.rows_residency(rows, cols, 0, whole // 2, align=8)
    assert panel % 8 == 0 and 8 <= panel < rows


def test_split_ao_source_leaves_the_tensor_whole_when_the_source_can_spill():
    naux, nao = 400, 100
    ao = naux * nao**2 * 8
    whole, resident = ao // 2, 10**6
    ample = resident + whole + ao
    assert ferric.split_ao_source(naux, nao, whole, resident, ample) == (
        ao,
        resident + ao,
    )
    budget = ample - ao // 2
    source, beside = ferric.split_ao_source(naux, nao, whole, resident, budget)
    assert source < ao and beside + whole <= budget
    floor = whole // 10
    budget = resident + 2 * floor
    source, beside = ferric.split_ao_source(
        naux, nao, whole, resident, budget, floor_bytes=floor
    )
    assert source > 0 and beside + floor <= budget
