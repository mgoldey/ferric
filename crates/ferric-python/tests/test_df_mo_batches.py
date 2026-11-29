"""`AoIntegrals.df_mo_batches`: df_mo's fitted B^P_pq streamed in batches of p.

Anchors:

* the concatenated batches equal `df_mo` (a separate code path: one whole
  eri3 tensor, `transform_3center_ov`, `dress_3index`) to 1e-12 on BOTH
  streaming paths, the recompute path forced by a `max_gb` below the
  half-transformed tensor;
* an RI-MP2 energy accumulated batch by batch (never holding all of B_ia)
  equals `run_rimp2`'s correlation energy to 1e-10, on `run_rimp2`'s own
  orbitals (read back from its `save_reference` file).
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
_RNG = np.random.default_rng(7)


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz_string(WATER)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    return mol, bs, ferric.AoIntegrals(mol, bs), ferric.BasisSet.bundled("cc-pvdz-ri")


@pytest.fixture(scope="module")
def coeffs(water):
    n = water[2].nao
    return _RNG.standard_normal((n, 7)), _RNG.standard_normal((n, 9))


def _concat(it, k1):
    rows = []
    expect = 0
    for i0, i1, b in it:
        assert i0 == expect and i1 > i0
        assert b.shape[1] == i1 - i0 and b.dtype == np.float64
        rows.append(b)
        expect = i1
    assert expect == k1
    return np.concatenate(rows, axis=1)


def _words(gb: float) -> float:
    return gb * 2**30 / 8


def _gb(words: float) -> float:
    # Half a word up, so the binding's float -> words truncation keeps `words`.
    return (words + 0.5) * 8 / 2**30


def _recompute_words(
    naux: int,
    nao: int,
    k1: int,
    k2: int,
    rows: int = 2,
    aux_rows: int = 1,
    setup: int = 2,
) -> int:
    """The recompute plan's peak words at `rows` batch rows and `aux_rows` raw
    aux rows (module docs of blocks/df_batches.rs): max(M*A^2, A^2 + 2T +
    max(a*nao^2, T)) + nao*(k1 + k2), T = A*rows*k2, M = 2 (Cholesky) or 4
    (erf's eigh)."""
    t = naux * rows * k2
    stage = naux * naux + 2 * t + max(aux_rows * nao * nao, t)
    return max(setup * naux * naux, stage) + nao * (k1 + k2)


def _recompute_gb(naux: int, c1, c2, rows: int = 2, setup: int = 2) -> float:
    """A budget (GiB) that fits `rows` rows on the recompute path; the callers
    check (via `.path`) that it does not fit the half-transformed tensor."""
    nao, k1, k2 = c1.shape[0], c1.shape[1], c2.shape[1]
    return _gb(_recompute_words(naux, nao, k1, k2, rows=rows, setup=setup))


def test_default_runs_half_transformed_and_equals_df_mo(water, coeffs):
    _, _, ints, aux = water
    c1, c2 = coeffs
    it = ints.df_mo_batches(aux, c1, c2, batch_size=3)
    assert it.path == "half-transformed"
    assert len(it) == 3 and it.batch_size == 3
    b = _concat(it, c1.shape[1])
    np.testing.assert_allclose(b, ints.df_mo(aux, c1, c2), rtol=0, atol=1e-12)
    assert list(it) == []  # exhausted


def test_recompute_path_equals_df_mo(water, coeffs):
    _, _, ints, aux = water
    c1, c2 = coeffs
    naux = ints.df_mo_batches(aux, c1, c2).naux
    it = ints.df_mo_batches(aux, c1, c2, max_gb=_recompute_gb(naux, c1, c2))
    assert it.path == "recompute"
    assert 2 <= it.batch_size < c1.shape[1]
    assert len(it) == math.ceil(c1.shape[1] / it.batch_size)
    assert it.peak_gb <= _recompute_gb(naux, c1, c2)
    np.testing.assert_allclose(
        _concat(it, c1.shape[1]), ints.df_mo(aux, c1, c2), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("operator", ["erfc", "erf"])
@pytest.mark.parametrize("force_recompute", [False, True])
def test_attenuated_operators_equal_df_mo(water, coeffs, operator, force_recompute):
    _, _, ints, aux = water
    c1, c2 = coeffs
    kw = dict(operator=operator, omega=0.4)
    setup = 4 if operator == "erf" else 2
    if force_recompute:
        # erf's setup holds 4 metric-sized matrices (its regularized eigh),
        # more than the half-transformed stage at k2=9 for water, so a budget
        # that fits the setup cannot force recompute there: widen c2 until
        # (P|mu q) is the larger term.
        c2 = _RNG.standard_normal((ints.nao, ints.nao))
        naux = ints.df_mo_batches(aux, c1, c2).naux
        kw["max_gb"] = _recompute_gb(naux, c1, c2, setup=setup)
    it = ints.df_mo_batches(aux, c1, c2, **kw)
    assert it.path == ("recompute" if force_recompute else "half-transformed")
    # The planned peak covers the metric setup: M*A^2 + the coefficients.
    assert _words(it.peak_gb) >= setup * it.naux**2 + ints.nao * (
        c1.shape[1] + c2.shape[1]
    )
    if force_recompute:
        assert it.peak_gb <= kw["max_gb"]
    ref = ints.df_mo(aux, c1, c2, operator=operator, omega=0.4)
    # erf's V^-1/2 is a regularized eigh of a near-singular metric (condition
    # number ~1e17 here), which amplifies the round-off of a reordered
    # contraction: measured 1.5e-10 max difference on the half-transformed path.
    atol = 1e-12 if operator == "erfc" else 1e-9
    np.testing.assert_allclose(_concat(it, c1.shape[1]), ref, rtol=0, atol=atol)


def test_batch_size_one_and_larger_than_k1(water, coeffs):
    _, _, ints, aux = water
    c1, c2 = coeffs
    ref = ints.df_mo(aux, c1, c2)
    one = ints.df_mo_batches(aux, c1, c2, batch_size=1)
    assert len(one) == c1.shape[1]
    np.testing.assert_allclose(_concat(one, c1.shape[1]), ref, rtol=0, atol=1e-12)
    big = ints.df_mo_batches(aux, c1, c2, batch_size=100)
    assert len(big) == 1 and big.batch_size == c1.shape[1]
    ((i0, i1, b),) = list(big)
    assert (i0, i1) == (0, c1.shape[1])
    np.testing.assert_allclose(b, ref, rtol=0, atol=1e-12)


def test_explicit_batch_size_needs_only_one_aux_row(water, coeffs):
    # A budget that fits batch_size=5 with one raw aux row but not with one
    # aux shell: the batch is accepted (it used to be refused, the message
    # quoting the budget as the requirement), its raw block below one shell.
    _, _, ints, aux = water
    c1, c2 = coeffs
    naux, nao, k1, k2 = (
        ints.df_mo_batches(aux, c1, c2).naux,
        ints.nao,
        c1.shape[1],
        c2.shape[1],
    )
    words = _recompute_words(naux, nao, k1, k2, rows=5, aux_rows=1)
    assert words > 2 * naux * naux + nao * (k1 + k2)  # the stage, not the setup, binds
    it = ints.df_mo_batches(aux, c1, c2, batch_size=5, max_gb=_gb(words))
    assert (it.path, it.batch_size) == ("recompute", 5)
    assert (
        _recompute_words(naux, nao, k1, k2, rows=5, aux_rows=it.aux_block + 1) > words
    )
    np.testing.assert_allclose(
        _concat(it, k1), ints.df_mo(aux, c1, c2), rtol=0, atol=1e-12
    )
    with pytest.raises(ValueError, match="batch_size=5 needs") as e:
        ints.df_mo_batches(aux, c1, c2, batch_size=5, max_gb=_gb(0.9 * words))
    need, have = _gib(str(e.value))
    assert need > have


def _gib(msg: str) -> tuple[float, float]:
    need = re.search(r"needs ([^ ]+) GiB", msg).group(1)
    have = re.search(r"max_gb=([^ ]+) ", msg).group(1)
    return float(need), float(have)


def test_budget_is_checked_before_the_coefficients_are_copied(water, coeffs):
    # A zero-stride broadcast c1 of 10^6 columns: copying it would allocate
    # nao*10^6 words. The plan (which counts the copies) refuses first, before
    # the NaN scan that needs the copy.
    _, _, ints, aux = water
    c1 = np.broadcast_to(np.nan, (ints.nao, 10**6))
    with pytest.raises(ValueError, match="one row"):
        ints.df_mo_batches(aux, c1, coeffs[1], max_gb=0.01)


def test_refusals(water, coeffs):
    _, _, ints, aux = water
    c1, c2 = coeffs
    with pytest.raises(ValueError, match="one row"):
        ints.df_mo_batches(aux, c1, c2, max_gb=1e-9)
    with pytest.raises(ValueError, match="batch_size"):
        ints.df_mo_batches(aux, c1, c2, batch_size=0)
    with pytest.raises(ValueError, match="takes no omega"):
        ints.df_mo_batches(aux, c1, c2, omega=0.3)
    with pytest.raises(ValueError, match="expected"):
        ints.df_mo_batches(aux, c1[:-1], c2)
    with pytest.raises(ValueError, match="NaN or inf"):
        ints.df_mo_batches(aux, c1, np.full_like(c2, np.nan))
    with pytest.raises(TypeError):
        ints.df_mo_batches(aux, c1, c2, 2)  # batch_size is keyword-only


def test_use_is_recorded_in_provenance(water, coeffs):
    mol, bs, _, aux = water
    ints = ferric.AoIntegrals(mol, bs)
    ints.df_mo_batches(aux, *coeffs)
    assert "df_mo_batches" in repr(ints.provenance())


def test_streamed_rimp2_equals_run_rimp2(water, tmp_path):
    mol, bs, ints, aux = water
    path = tmp_path / "ref.npz"
    ref = ferric.run_rimp2(mol, bs, aux, frozen_core=0, save_reference=str(path))
    saved = np.load(path)
    c, e = saved["mos_alpha"], saved["eps_alpha"]
    nocc = ints.nelec // 2
    co, cv, eo, ev = c[:, :nocc], c[:, nocc:], e[:nocc], e[nocc:]
    # Stream the occupied index; each (ia|jb) block needs B_i and B_j, so keep
    # one batch's B_i and re-stream j (the pattern a prototype too large for
    # one B_ia would use).
    naux = ints.df_mo_batches(aux, co, cv).naux
    budget = dict(max_gb=_recompute_gb(naux, co, cv))
    e_corr = 0.0
    for i0, i1, bi in ints.df_mo_batches(aux, co, cv, **budget):
        for j0, j1, bj in ints.df_mo_batches(aux, co, cv, **budget):
            iajb = np.einsum("pia,pjb->iajb", bi, bj)
            denom = (
                eo[i0:i1, None, None, None]
                - ev[None, :, None, None]
                + eo[None, None, j0:j1, None]
                - ev[None, None, None, :]
            )
            e_corr += np.sum(iajb * (2 * iajb - iajb.transpose(0, 3, 2, 1)) / denom)
    assert abs(e_corr - ref.mp2_corr) < 1e-10
