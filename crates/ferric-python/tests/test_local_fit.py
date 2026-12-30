"""`local_fit` and `dress_local_fit` (`ferric_mp2::local_fit_factor`) against the penalty fit
written out in numpy."""

from __future__ import annotations

import math

import numpy as np
import pytest

import ferric

DIMS = [1, 3, 5] * 4
NO, NV = 3, 6


def _problem():
    rng = np.random.default_rng(11)
    n = sum(DIMS)
    x = rng.normal(size=(n, n))
    v = x @ x.T / n + 2.0 * np.eye(n)
    b = rng.normal(size=(n, NO * NV))
    points = [[3.0 * p, 0.0, 0.0] for p in range(len(DIMS))]
    centres = [[1.0, 0.0, 0.0], [15.0, 1.0, 0.0], [30.0, 0.0, 1.0]]
    return b, v, points, centres


def _reference(b, v, points, centres, window, k):
    """c = g (g V g + u V_0)^-1 g B with u = smoothstep^2 on the shells within the window."""
    first = np.concatenate([[0], np.cumsum(DIMS)])
    rows, g, u0 = [], [], []
    for p, point in enumerate(points):
        r = np.linalg.norm(np.array(point) - np.array(centres[k]))
        t = np.clip((r - window[0]) / (window[1] - window[0]), 0, 1)
        u = (t**3 * (10 - 15 * t + 6 * t * t)) ** 2
        if u < 1:
            rows += list(range(first[p], first[p + 1]))
            g += [np.sqrt(1 - u)] * DIMS[p]
            u0 += [(u, first[p], first[p + 1])]
    g = np.array(g)
    vd = v[np.ix_(rows, rows)]
    pen = np.zeros_like(vd)
    at = 0
    for u, lo, hi in u0:
        n = hi - lo
        pen[at : at + n, at : at + n] = u * vd[at : at + n, at : at + n]
        at += n
    m = g[:, None] * vd * g + pen
    c = g[:, None] * np.linalg.solve(m, g[:, None] * b[rows, k * NV : (k + 1) * NV])
    return rows, c


def test_local_fit_is_the_penalty_fit():
    b, v, points, centres = _problem()
    window = (6.0, 12.0)
    fits = ferric.local_fit(b, v, DIMS, points, centres, window)
    for k, (rows, c) in enumerate(fits):
        ref_rows, ref = _reference(b, v, points, centres, window, k)
        assert list(rows) == ref_rows
        np.testing.assert_allclose(c, ref, atol=1e-11)


def test_a_wide_window_is_the_global_fit_and_dress_returns_the_integrals():
    b, v, points, centres = _problem()
    fits = ferric.local_fit(b, v, DIMS, points, centres, (1e3, 2e3))
    out = ferric.dress_local_fit(fits, v)
    np.testing.assert_allclose(out, b, atol=1e-10)


def test_bad_input_is_refused_by_name():
    b, v, points, centres = _problem()
    for bad in ((12.0, 6.0), (0.0, 6.0)):
        try:
            ferric.local_fit(b, v, DIMS, points, centres, bad)
        except ValueError as e:
            assert "local_fit" in str(e)
        else:
            raise AssertionError("a bad window was accepted")


def test_run_rs_mp2_rpa_takes_the_window_of_the_local_fit():
    import pathlib

    xyz = pathlib.Path(__file__).parents[3] / "testdata" / "molecules" / "alkane_4.xyz"
    mol = ferric.Molecule.from_xyz(str(xyz))
    bs = ferric.BasisSet.bundled("def2-svp")
    kw = dict(omega_ang=0.673, frozen_core=4, lr_aux_threshold=1e-2)
    base = ferric.run_rs_mp2_rpa(mol, bs, **kw)
    wide = ferric.run_rs_mp2_rpa(mol, bs, lr_local_fit=(1e3, 2e3), **kw)
    narrow = ferric.run_rs_mp2_rpa(mol, bs, lr_local_fit=(2.0, 3.0), **kw)
    assert abs(wide.e_corr - base.e_corr) < 1e-8
    assert abs(narrow.e_corr - base.e_corr) > 1e-7
    local = ferric.run_rs_mp2_rpa(
        mol, bs, lr_local_fit=(1e3, 2e3), lr_propagator=(1e3, 2e3), **kw
    )
    assert abs(local.e_corr - base.e_corr) < 1e-8
    # the local response makes no second-order term of the long range alone: NaN, as for
    # every range a run does not compute, never a number
    assert math.isnan(local.e_lr_mp2) and math.isnan(local.lr.e_mp2)
    assert math.isfinite(local.e_dmp2_lr) and math.isfinite(local.lr.dmp2)


def test_a_spread_cut_without_the_local_fit_is_refused():
    xyz = (
        __import__("pathlib").Path(__file__).parents[3]
        / "testdata"
        / "molecules"
        / "alkane_4.xyz"
    )
    mol = ferric.Molecule.from_xyz(str(xyz))
    bs = ferric.BasisSet.bundled("def2-svp")
    with pytest.raises(ValueError, match="needs lr_local_fit"):
        ferric.run_rs_mp2_rpa(
            mol,
            bs,
            omega_ang=0.673,
            frozen_core=4,
            lr_aux_threshold=1e-2,
            lr_propagator=(8.0, 10.0),
        )
