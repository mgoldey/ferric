"""One-pass AO->MO dressing, the RI pp ladder and the panel GEMMs as
prototyping blocks (`blocks/mo_factors.rs`, `blocks/ladder.rs`), checked
against numpy built from `AoIntegrals.eri3` / `eri2` on water/STO-3G with
the cc-pVDZ-RI fitting basis.
"""

from __future__ import annotations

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


@pytest.mark.needs_terf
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


def test_a_faded_metric_factor(sys):
    ints, aux, *_ = sys
    f = ferric.MetricFactor.for_operator(ints, aux, "erf", omega=0.1, fade=True).matrix
    e, u = np.linalg.eigh(ints.eri2(aux, operator="erf", omega=0.1))
    assert e[0] < 1e-9 < e[-1], "nothing to fade"
    t = np.clip(np.log10(np.maximum(e, 1e-10) / 1e-10), 0, 1)
    share = t**3 * (10 - 15 * t + 6 * t**2)
    np.testing.assert_allclose(
        np.linalg.norm(f, axis=1), share / np.sqrt(np.maximum(e, 1e-10)), rtol=1e-3
    )
    clear = e > 1e-6
    np.testing.assert_allclose(
        np.abs(np.sum(f[clear] * u.T[clear], axis=1)), e[clear] ** -0.5, rtol=1e-8
    )
    with pytest.raises(ferric.FerricError, match="signed"):
        ferric.MetricFactor.for_operator(ints, aux, "terf", r0=1.0, fade=True)


@pytest.mark.needs_terf
def test_terf_through_the_erf_metric(sys):
    ints, full, _, _, cl, cr = sys
    mol = ferric.Molecule.from_xyz_string(WATER)
    r0 = 1.4
    aux = ferric.BasisSet.long_range_aux(full, mol, 1e-2, "terf", r0=r0)
    op = dict(operator="erf", omega=1 / (2**0.5 * r0))
    pos, neg = ferric.MetricFactor.through_erf(ints, aux, r0=r0)
    orbital = ferric.BasisSet.bundled("sto-3g")
    terfc = ferric.compute_metric_2c(mol, orbital, aux, "terfc", r0=r0)
    terf = ints.eri2(aux) - np.asarray(terfc)
    v = ints.eri2(aux, **op)
    np.testing.assert_allclose(v @ (pos.T @ pos - neg.T @ neg) @ v, terf, atol=1e-9)
    assert len(pos) + len(neg) == len(v) and len(neg) > 1
    # Through the shared transform, the fitted integrals.
    parts = [
        ferric.dressed_mo_blocks(ints, aux, f, [(cl, cr)], **op)[0] for f in (pos, neg)
    ]
    d = np.linalg.solve(
        v, ferric.dressed_mo_blocks(ints, aux, np.eye(len(v)), [(cl, cr)], **op)[0]
    )
    np.testing.assert_allclose(
        parts[0].T @ parts[0] - parts[1].T @ parts[1], d.T @ terf @ d, atol=1e-9
    )
    with pytest.raises(ferric.FerricError, match="erf or a terf"):
        ferric.MetricFactor.through_erf(ints, aux, "coulomb")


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
    # Integral-direct blocks of 9 aux rows: the same bits, nothing stored.
    direct = ferric.dressed_mo_blocks(
        ints,
        aux,
        mf,
        [(cl, cr), (cr, cr)],
        source="direct",
        source_budget_bytes=9 * 8 * ints.nao**2,
    )
    for a, b in zip(direct, got["memory"]):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="direct"):
        ferric.dressed_mo_blocks(
            ints, aux, mf, [(cl, cr)], source="direct", band=(0, 1)
        )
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
    # Neither the AO rows held nor the rows dressed per pass changes a bit.
    for kw in ({}, {"build_rows": 32}, {"build_rows": naux, "direct_block": 5}):
        r = ferric.dressed_factor_panels(
            ints, aux, mf, cl, cr, ferric.Residency(tier, 16), **kw
        )
        np.testing.assert_array_equal(r.to_numpy(), q.to_numpy())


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
    np.testing.assert_allclose(ferric.ri_ladder_panels(one, tau, 2), ref, atol=1e-11)
    many = ferric.Panels.from_array(flat, tier, panel_rows=10)
    out = np.ones_like(ref)
    res = ferric.ri_ladder_panels(many, tau, 3, out=out)
    assert res is out
    np.testing.assert_allclose(out, 1.0 + ref, atol=1e-11)
    # nv = 20: at the fixture's nv = 4 every width takes all ten pairs.
    assert ferric.ri_ladder_scratch_elems(2, 20, 3) > ferric.ri_ladder_scratch_elems(
        2, 20, 1
    )
    # The same block given in packed pairs: the first 3 a have nv + (nv-1) + (nv-2).
    np.testing.assert_array_equal(
        ferric.ri_ladder_panels(many, tau, out=np.ones_like(ref), rows=3 * nv - 3), out
    )


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_packed_ladder_unpacks_to_the_ladder(sys, tier):
    b_vv, tau, ref = _ladder_inputs(sys)
    naux, nv, no = b_vv.shape[0], b_vv.shape[1], tau.shape[0]
    vv = ferric.Panels.from_array(b_vv.reshape(naux, nv * nv), panel_rows=10)
    for rows in (1, 3, None):
        z = ferric.PackedLadder(vv, tau, rows, tier)
        assert (z.no, z.nv, z.tier) == (no, nv, tier)
        want = ferric.ri_ladder_panels(vv, tau, rows=rows or nv * (nv + 1) // 2)
        np.testing.assert_allclose(want, ref, atol=1e-11)
        # One (i, j) slab run at a time, the bits of the whole ladder.
        got = np.zeros((no * no, nv, nv))
        for ij0 in range(0, no * no, 3):
            z.add_into(got[ij0 : ij0 + 3], ij0)
        np.testing.assert_array_equal(got.reshape(want.shape), want)
    with pytest.raises(ferric.FerricError):
        z.add_into(np.zeros((1, nv, nv)), no * no)
    with pytest.raises(ValueError, match="out has shape"):
        z.add_into(np.zeros((1, nv, nv + 1)))


def test_ccsd_undressed_ladder(sys):
    b_vv, tau, ref = _ladder_inputs(sys)
    no, nv = tau.shape[0], tau.shape[2]
    store = ferric.PanelStore.from_array(b_vv.reshape(-1, nv * nv), panel_rows=10)
    for blk in (1, 3, nv):
        np.testing.assert_allclose(
            ferric.ri_ladder_undressed(store, tau, blk), ref, atol=1e-11
        )
    got = ferric.ri_ladder_undressed(store, tau, nv, start=np.ones_like(ref))
    np.testing.assert_allclose(got, 1.0 + ref, atol=1e-11)
    with pytest.raises(ValueError, match="start has shape"):
        ferric.ri_ladder_undressed(store, tau, start=np.zeros((1, 1, nv, nv)))
    held = [ferric.ri_ladder_undressed_scratch_elems(no, nv, b) for b in (1, nv)]
    pairs = [(n * (n + 1) // 2, n * (n - 1) // 2) for n in (no, nv)]
    packed = sum(o * v for o, v in zip(*pairs))
    rows = [nv, nv * (nv + 1) // 2]
    assert held == [packed + ferric.ladder_block_elems(no, nv, r) for r in rows]


def test_ladder_block_scratch_is_the_panel_its_z_rows_and_the_packing_rows():
    no, nv, blk = 3, 20, 2
    rows = nv + (nv - 1)
    taken = 32  # of the 39 asked for: a block is a whole number of grid tiles
    want = taken * (nv**2 + no**2) + ferric.ri_store_pack_elems(nv, blk)
    assert ferric.ladder_block_elems(no, nv, rows) == want
    npair = nv * (nv + 1) // 2
    assert ferric.ladder_block_elems(no, nv, 10 * npair) == ferric.ladder_block_elems(
        no, nv, npair
    )


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_form_rows(tier):
    t = ferric.PanelStore(5, 3, tier)

    def fill(r0, panel):
        assert not panel.any()
        panel += 10.0 * r0 + np.arange(panel.size).reshape(panel.shape)

    want = np.zeros((5, 3))
    for r0, n in ((0, 2), (2, 2), (4, 1)):
        ferric.form_rows(t, r0, n, fill)
        fill(r0, want[r0 : r0 + n])
    np.testing.assert_array_equal(t.to_numpy(), want)
    with pytest.raises(ValueError, match="not inside"):
        ferric.form_rows(t, 4, 2, fill)

    def boom(r0, panel):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        ferric.form_rows(t, 0, 1, boom)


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
