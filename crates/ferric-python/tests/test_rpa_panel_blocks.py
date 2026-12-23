"""The RPA panel-outer frequency loop as prototyping blocks
(`blocks/rpa_panels.rs`): `dielectrics_over_panels` on numpy and
store-backed `B(P|ia)`, `BOvPanels`, `rpa_scale_factors`, checked against
numpy on water/STO-3G with the cc-pVDZ-RI fitting basis.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
TIERS = ["memory", "disk", "recompute"]
FREQS = [0.05, 0.6, 3.0]


@pytest.fixture(autouse=True)
def scratch(tmp_path):
    ferric.set_storage(None, str(tmp_path))
    yield
    ferric.set_storage()


@pytest.fixture(scope="module")
def sys():
    mol = ferric.Molecule.from_xyz_string(WATER)
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("sto-3g"))
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    rng = np.random.default_rng(21)
    n = ints.nao
    c_occ, c_vir = rng.standard_normal((n, 3)), rng.standard_normal((n, 4))
    mf = ferric.MetricFactor.for_operator(ints, aux)
    (b,) = ferric.dressed_mo_blocks(ints, aux, mf, [(c_occ, c_vir)])
    eo = np.array([-1.3, -0.7, -0.5])
    ev = np.array([0.2, 0.45, 0.9, 1.7])
    return ints, aux, mf, c_occ, c_vir, b, eo, ev


def _scales(eo, ev):
    e = (ev[None, :] - eo[:, None]).ravel()
    return np.stack([np.sqrt(4.0 * e / (w * w + e * e)) for w in FREQS])


def _eps(b, scales):
    return np.stack([np.eye(len(b)) + (b * s) @ (b * s).T for s in scales])


def test_scale_factors_and_dense_dielectrics(sys):
    *_, b, eo, ev = sys
    s = _scales(eo, ev)
    for k, w in enumerate(FREQS):
        np.testing.assert_allclose(
            ferric.rpa_scale_factors(eo, ev, w), s[k], rtol=1e-15
        )
    ref = _eps(b, s)
    for width in (None, 5, 12):
        got = ferric.dielectrics_over_panels(b, s, width)
        assert got.shape == ref.shape
        np.testing.assert_allclose(got, ref, atol=1e-12)
        assert np.array_equal(got, got.transpose(0, 2, 1))
    with pytest.raises(ferric.FerricError):
        ferric.dielectrics_over_panels(b, s[:, :5])


@pytest.mark.parametrize("tier", TIERS)
def test_store_backed_dielectrics_have_the_dense_bits(sys, tier):
    *_, b, eo, ev = sys
    s = _scales(eo, ev)
    width = 5
    p = ferric.BOvPanels.from_dense(b, width, tier)
    assert (p.naux, p.nov, p.width, p.tier) == (b.shape[0], b.shape[1], width, tier)
    np.testing.assert_array_equal(p.to_dense(), b)
    dense = ferric.dielectrics_over_panels(b, s, width)
    np.testing.assert_array_equal(ferric.dielectrics_over_panels(p, s), dense)
    with pytest.raises(ValueError):
        ferric.dielectrics_over_panels(p, s, width + 1)
    ref = [np.linalg.slogdet(e)[1] - np.trace(e - np.eye(len(e))) for e in _eps(b, s)]
    np.testing.assert_allclose(p.trace_log_summands(eo, ev, FREQS), ref, atol=1e-12)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("source", ["memory", "disk"])
def test_b_ov_built_from_the_ao_source(sys, tier, source):
    ints, aux, mf, c_occ, c_vir, b, eo, ev = sys
    p = ferric.BOvPanels.build(
        ints, aux, mf, c_occ, c_vir, 5, ferric.Residency(tier, 1), source=source
    )
    assert p.tier == tier
    np.testing.assert_allclose(p.to_dense(), b, atol=1e-12)
    np.testing.assert_allclose(
        ferric.dielectrics_over_panels(p, _scales(eo, ev)),
        _eps(b, _scales(eo, ev)),
        atol=1e-12,
    )


def test_b_ov_want(sys):
    w = ferric.BOvPanels.want(30, 12, 5)
    assert (w.rows, w.cols, w.panel_rows, w.recomputable) == (3, 150, 1, True)


def test_channels_sum_into_one_dielectric(sys):
    *_, b, eo, ev = sys
    s = _scales(eo, ev)
    b2, s2 = 0.5 * b[:, :8], s[:, :8]
    ref = _eps(b, s) + _eps(b2, s2) - np.eye(len(b))
    for width in (None, 5):
        got = ferric.dielectrics_over_channels([(b, s), (b2, s2)], width)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * np.abs(ref).max())
    one = ferric.dielectrics_over_channels([(b, s)], 5)
    assert np.array_equal(one, ferric.dielectrics_over_panels(b, s, 5))


def test_block_grid_counts_from_zero_and_covers_whole_blocks():
    assert ferric.block_grid(300) == [(0, 128), (128, 256), (256, 300)]
    # Whole blocks around a span.
    assert ferric.block_grid(300, span=(130, 200)) == [(128, 256)]
    # Items of 50 rows: 3 give 128 rows, rounded up to a power of two.
    assert ferric.block_grid(10, per_item=50) == [(0, 4), (4, 8), (8, 10)]
    with pytest.raises(ferric.InputError):
        ferric.block_grid(10, span=(4, 11))


def test_syrk_panels_of_whole_blocks_add_up_to_the_whole_bits():
    a = np.random.default_rng(3).standard_normal((19, 700))
    whole = ferric.syrk_upper_accumulate(a, np.zeros((19, 19)), 0.0)
    acc = np.zeros((19, 19))
    for lo, hi in ferric.block_grid(700, 512):
        acc = ferric.syrk_upper_accumulate(a[:, lo:hi], acc)
    assert np.array_equal(acc, whole)
