"""One-pass AO->MO dressing, the RI pp ladder and the panel GEMMs as
prototyping blocks (`blocks/mo_factors.rs`, `blocks/ladder.rs`), checked
against numpy built from `AoIntegrals.eri3` / `eri2` on water/STO-3G with
the cc-pVDZ-RI fitting basis.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
TIERS = ["memory", "disk", "recompute"]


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
    rng = np.random.default_rng(11)
    n = ints.nao
    return (
        ints,
        aux,
        ints.eri3(aux),
        ints.eri2(aux),
        rng.standard_normal((n, 3)),
        rng.standard_normal((n, 4)),
    )


def _dress(f, eri3, cl, cr):
    t = np.einsum("Qmn,mp,nq->Qpq", eri3, cl, cr).reshape(eri3.shape[0], -1)
    return f @ t


def test_metric_factor_kinds(sys):
    ints, aux, _, v, _, _ = sys
    mf = ferric.MetricFactor.for_operator(ints, aux)
    assert mf.kind == "cholesky" and mf.rows == v.shape[0]
    f = mf.matrix
    np.testing.assert_allclose(f @ v @ f.T, np.eye(len(v)), atol=1e-8)
    assert np.all(np.triu(f, 1) == 0.0)
    np.testing.assert_array_equal(ferric.MetricFactor.of_metric(v).matrix, f)
    assert mf.signed_parts() is None

    erf = ferric.MetricFactor.for_operator(ints, aux, "erf", omega=0.4)
    assert erf.kind == "eigh"
    ve = ints.eri2(aux, "erf", omega=0.4)
    fe = erf.matrix
    proj = fe @ ve @ fe.T
    # Identity on the kept modes: a projector. Modes down to the 1e-10 cut
    # carry rounding of eps * cond ~ 2e-16 * 1e10 = 2e-6.
    np.testing.assert_allclose(proj, proj @ proj, atol=1e-5)
    assert abs(np.trace(proj) - np.linalg.matrix_rank(fe)) < 1e-4
    with pytest.raises(ValueError, match="r0"):
        ferric.MetricFactor.for_operator(ints, aux, "terfc")


def _terf_tables_present() -> bool:
    d = os.environ.get("FERRIC_TERF_TABLE_DIR", "")
    return bool(d) and (Path(d) / "16_4_2.bin").is_file()


@pytest.mark.skipif(
    not _terf_tables_present(),
    reason="terfc interpolation tables absent (set FERRIC_TERF_TABLE_DIR to a "
    "directory holding 16_4_2.bin)",
)
def test_metric_factor_signed_terf(sys):
    ints, aux, _, v, _, _ = sys
    f = ferric.MetricFactor.for_operator(ints, aux).matrix
    terf = ferric.MetricFactor.for_operator(ints, aux, "terf", r0=1.0)
    assert terf.kind == "signed" and terf.rows == 2 * len(v)
    (sp, fp), (sn, fn) = terf.signed_parts()
    assert (sp, sn) == (1.0, -1.0)
    np.testing.assert_array_equal(fp, f)  # the Coulomb part is the Coulomb factor
    assert fn.shape == f.shape
    with pytest.raises(ferric.FerricError, match="signed"):
        _ = terf.matrix


def test_dressed_mo_blocks_match_numpy_on_every_source_tier(sys):
    ints, aux, eri3, _, cl, cr = sys
    mf = ferric.MetricFactor.for_operator(ints, aux)
    want = [_dress(mf.matrix, eri3, cl, cr), _dress(mf.matrix, eri3, cr, cr)]
    got = {}
    for src in TIERS:
        got[src] = ferric.dressed_mo_blocks(
            ints, aux, mf, [(cl, cr), (cr, cr)], source=src
        )
        for g, w in zip(got[src], want):
            assert g.shape == w.shape
            np.testing.assert_allclose(g, w, atol=1e-12)
    # The source tier never changes a bit (global aux chunks).
    for src in ("disk", "recompute"):
        for a, b in zip(got[src], got["memory"]):
            np.testing.assert_array_equal(a, b)
    (band,) = ferric.dressed_mo_blocks(
        ints, aux, mf.matrix, [(cl, cr)], band=(5, 20), chunk=16
    )
    np.testing.assert_allclose(band, want[0][5:20], atol=1e-12)
    # df_mo is the same fitted tensor.
    np.testing.assert_allclose(
        got["memory"][0], ints.df_mo(aux, cl, cr).reshape(len(want[0]), -1), atol=1e-12
    )


@pytest.mark.parametrize("tier", TIERS)
def test_dressed_factor_panels(sys, tier):
    ints, aux, eri3, _, cl, cr = sys
    mf = ferric.MetricFactor.for_operator(ints, aux)
    naux = mf.rows
    (whole,) = ferric.dressed_mo_blocks(ints, aux, mf, [(cl, cr)])
    p = ferric.dressed_factor_panels(ints, aux, mf, cl, cr, tier, panel_rows=naux)
    assert p.tier == tier and (p.rows, p.cols) == whole.shape
    np.testing.assert_array_equal(p.to_numpy(), whole)
    q = ferric.dressed_factor_panels(
        ints, aux, mf, cl, cr, ferric.Residency(tier, 16), direct_block=7
    )
    assert q.npanels == -(-naux // 16)
    np.testing.assert_allclose(
        q.to_numpy(), _dress(mf.matrix, eri3, cl, cr), atol=1e-12
    )


def _ladder_inputs(sys):
    ints, aux, eri3, _, _, cr = sys
    mf = ferric.MetricFactor.for_operator(ints, aux)
    nv, no = cr.shape[1], 2
    b_vv = _dress(mf.matrix, eri3, cr, cr).reshape(-1, nv, nv)
    t = np.random.default_rng(5).standard_normal((no, no, nv, nv))
    tau = t + t.transpose(1, 0, 3, 2)  # the pair symmetry the packed ladder reads
    ref = np.einsum("Pac,Pbd,ijcd->ijab", b_vv, b_vv, tau)
    return b_vv, tau, ref


def test_ri_ladder_matches_numpy(sys):
    b_vv, tau, ref = _ladder_inputs(sys)
    for blk in (1, 3, 16):
        np.testing.assert_allclose(ferric.ri_ladder(b_vv, tau, blk), ref, atol=1e-11)
    with pytest.raises(ValueError):
        ferric.ri_ladder(b_vv, tau[:, :1])


@pytest.mark.parametrize("tier", TIERS)
def test_ri_ladder_panels(sys, tier):
    b_vv, tau, ref = _ladder_inputs(sys)
    naux, nv = b_vv.shape[0], b_vv.shape[1]
    flat = b_vv.reshape(naux, nv * nv)
    one = ferric.Panels.from_array(flat, tier, panel_rows=naux)
    np.testing.assert_array_equal(
        ferric.ri_ladder_panels(one, tau, 2), ferric.ri_ladder(b_vv, tau, 2)
    )
    many = ferric.Panels.from_array(flat, tier, panel_rows=10)
    out = np.ones_like(ref)
    res = ferric.ri_ladder_panels(many, tau, 3, out=out)
    assert res is out
    np.testing.assert_allclose(out, 1.0 + ref, atol=1e-11)
    assert ferric.ri_ladder_scratch_elems(2, nv, 3) > ferric.ri_ladder_scratch_elems(
        2, nv, 1
    )


@pytest.mark.parametrize("tier", TIERS)
def test_panel_gemms(sys, tier):
    rng = np.random.default_rng(9)
    b = rng.standard_normal((23, 6))
    lhs = rng.standard_normal((23, 4))
    out = np.zeros((4, 6))
    ferric.aux_panels_tgemm_acc(
        lhs, ferric.Panels.from_array(b, tier, panel_rows=7), out
    )
    np.testing.assert_allclose(out, lhs.T @ b, atol=1e-13)
    if tier == "recompute":
        return  # a PanelStore has no recompute tier
    w = rng.standard_normal((5, 23))
    t = ferric.PanelStore(23, 6, tier, panel_rows=8)
    t.write_rows(0, b)
    t.finish_writes()
    out2 = np.full((5, 6), 2.0)
    ferric.row_panels_gemm_acc(w, t, out2)
    np.testing.assert_allclose(out2, 2.0 + w @ b, atol=1e-13)
