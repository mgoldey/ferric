"""`run_ccsd(..., ladder=)` / `run_ccsd_t(..., ladder=)` reach the library route.

The dense and RI particle-particle ladders are the same algebra over the same
RI tensors (the Rust tests pin them to <1e-10 in E, t1 and t2), so every
spelling must give the same energy. That alone would also pass if the kwarg
were silently ignored, so the RI route is additionally checked to RUN where
the dense one is refused: under a budget the dense plan does not fit,
``ladder="dense"`` raises and ``ladder="ri"`` / ``"auto"`` succeed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

WATER = Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz(str(WATER))
    return (
        mol,
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def test_every_ladder_spelling_gives_the_same_ccsd_energy(water):
    mol, obs, aux = water
    r = {
        lad: ferric.run_ccsd(mol, obs, aux, ladder=lad)
        for lad in ("auto", "dense", "ri")
    }
    e = {lad: res.correlation_energy for lad, res in r.items()}
    assert abs(e["auto"]) > 0.1
    assert abs(e["dense"] - e["ri"]) < 1e-10, e
    assert abs(e["auto"] - e["dense"]) < 1e-10, e
    assert (r["dense"].ladder_route, r["dense"].ladder_block) == ("dense", None)
    assert r["auto"].ladder_route == "dense"
    assert r["ri"].ladder_route == "ri" and r["ri"].ladder_block == 19


def test_ri_runs_under_a_budget_the_dense_ladder_is_refused(water):
    mol, obs, aux = water
    # water/cc-pVDZ (nv=19): with the AO tensor and the DIIS history on disk,
    # ovvv recomputed and the integrals of the reference SCF released, the
    # smallest budget a run accepts, found by bisecting the refusal, is
    # 2.12e-3 GiB for the dense ladder (the resident packed (ac|bd) block) and
    # 1.57e-3 GiB for the RI ladder at block 1. 1.85e-3 is midway, so it
    # refuses dense and admits RI.
    gb = 1.85e-3
    with pytest.raises(RuntimeError, match="budget is"):
        ferric.run_ccsd(mol, obs, aux, memory_budget_gb=gb, ladder="dense")
    e_ri = ferric.run_ccsd(
        mol, obs, aux, memory_budget_gb=gb, ladder="ri"
    ).correlation_energy
    auto = ferric.run_ccsd(mol, obs, aux, memory_budget_gb=gb)
    assert auto.ladder_route == "ri", "auto must fall back to RI under this budget"
    e_auto = auto.correlation_energy
    e_dense = ferric.run_ccsd(mol, obs, aux, ladder="dense").correlation_energy
    assert abs(e_ri - e_dense) < 1e-10
    assert abs(e_auto - e_dense) < 1e-10


def test_ccsd_t_takes_the_kwarg(water):
    mol, obs, aux = water
    d = ferric.run_ccsd_t(mol, obs, aux, ladder="dense")
    r = ferric.run_ccsd_t(mol, obs, aux, ladder="ri")
    assert abs(d.correlation_energy - r.correlation_energy) < 1e-10
    assert abs(d.t_correction - r.t_correction) < 1e-10


@pytest.mark.parametrize("bad", ["", "Dense", "RI", "direct"])
def test_unknown_ladder_is_a_value_error(water, bad):
    mol, obs, aux = water
    with pytest.raises(ValueError, match="ladder"):
        ferric.run_ccsd(mol, obs, aux, ladder=bad)


def test_cs_ccsd_plan_moves_the_stores_before_the_ladder():
    shape = (4, 53, 58, 141)
    nv = shape[1]
    ample = ferric.cs_ccsd_plan(shape, 10**9)
    assert ample["ladder_route"] == "dense" and ample["ladder_block"] is None
    assert ample["ovvv"].tier == ample["ao"] == ample["diis"] == "memory"
    assert ample["plan"].fits()
    # The dense route needs about half an nv^4; below that auto takes RI.
    tight = ferric.cs_ccsd_plan(shape, 14_000_000)
    assert tight["ladder_route"] == "ri"
    assert 1 <= tight["ladder_block"] <= nv
    assert tight["ovvv"].tier != "memory"
    assert tight["plan"].fits()
    assert ample["plan"].peak_bytes > nv**4 * 4 > tight["plan"].peak_bytes
    pinned = ferric.cs_ccsd_plan(shape, 10**9, ladder="ri", ri_ladder_block=7)
    assert (pinned["ladder_route"], pinned["ladder_block"]) == ("ri", 7)
    with pytest.raises(ferric.MemoryBudgetError):
        ferric.cs_ccsd_plan(shape, 14_000_000, ladder="dense")
    with pytest.raises(ferric.InputError):
        ferric.cs_ccsd_plan(shape, 10**9, ladder="no-such-ladder")


def test_cs_t_plan_reads_ovvv_in_panels_when_it_does_not_fit():
    shape = (4, 53, 58, 141)
    no, nv = shape[:2]
    ovvv = no * nv**3 * 8
    ample = ferric.cs_t_plan(shape, 10**9)
    assert ample["ovvv"].tier == ample["ao"] == "memory"
    assert ample["ovvv_panel_reads"] == 1
    assert ample["plan"].peak_bytes > ovvv
    tight = ferric.cs_t_plan(shape, 6_000_000)
    assert tight["ovvv"].tier != "memory" and tight["ao"] != "memory"
    p = -(-nv // tight["ovvv"].panel_rows)
    assert p > 1
    # Over the panel triples A <= B <= C: a read for A, for B unless it is A,
    # and for C unless it is B.
    pairs = [(a, b) for a in range(p) for b in range(a, p)]
    reads = p + sum(a != b for a, b in pairs) + sum(p - 1 - b for _, b in pairs)
    assert tight["ovvv_panel_reads"] == reads
    assert tight["plan"].fits() and tight["plan"].peak_bytes <= 6_000_000
    with pytest.raises(ferric.MemoryBudgetError):
        ferric.cs_t_plan(shape, 100_000)


def test_plan_ao_setup_moves_the_ao_tensor_when_it_does_not_fit():
    naux, nao, width = 100, 60, 500
    ao = naux * nao**2 * 8
    beside = ((naux + naux) * width + naux**2) * 8  # blocks, MO chunk, metric
    tier, rows, plan = ferric.plan_ao_setup((naux, nao), width, ao + beside)
    assert (tier, rows, plan.peak_bytes) == ("memory", naux, ao + beside)
    tier, rows, plan = ferric.plan_ao_setup((naux, nao), width, ao + beside - 1)
    assert tier != "memory" and 1 <= rows < naux
    assert plan.fits() and plan.peak_bytes >= beside + rows * nao**2 * 8
    # Room taken by the caller leaves fewer rows.
    held = ao // 16
    tier, fewer, plan = ferric.plan_ao_setup((naux, nao), width, ao + beside - 1, held)
    assert tier != "memory" and fewer < rows and plan.fits()
    tier, _, plan = ferric.plan_ao_setup((naux, nao), width, beside)
    assert tier == "memory" and not plan.fits()


def test_linlccd_hh_solve_is_the_dense_linear_solution():
    """Against `numpy.linalg.solve` for each (a, b), at three panel heights."""
    rng = np.random.default_rng(7)
    naux, o, v = 9, 3, 5
    b_ov = 0.1 * rng.normal(size=(naux, o, v))
    b_oo = 0.1 * rng.normal(size=(naux, o, o))
    b_oo = b_oo + b_oo.transpose(0, 2, 1)
    eo, ev = np.array([-2.0, -1.1, -0.6]), np.array([0.3, 0.5, 0.9, 1.4, 2.2])
    g = np.einsum("Pia,Pjb->ijab", b_ov, b_ov)
    w = np.einsum("Pik,Pjl->ijkl", b_oo, b_oo).reshape(o * o, o * o)
    for hh in (True, False):
        want = np.empty_like(g)
        for a in range(v):
            for b in range(v):
                d = np.add.outer(eo, eo).ravel() - ev[a] - ev[b]
                m = np.diag(d) - (w if hh else 0.0)
                want[:, :, a, b] = np.linalg.solve(m, g[:, :, a, b].ravel()).reshape(
                    o, o
                )
        e_want = np.sum(g * (2.0 * want - want.transpose(0, 1, 3, 2)))
        for panel in (None, 2, 1):
            e, t = ferric.linlccd_hh_solve(b_ov, b_oo if hh else None, eo, ev, panel)
            np.testing.assert_allclose(t, want, rtol=0, atol=1e-14)
            assert e == pytest.approx(e_want, abs=1e-14)
    with pytest.raises(ferric.ConvergenceError):
        ferric.linlccd_hh_solve(b_ov, b_oo, eo + 3.0, ev)
    with pytest.raises(ValueError, match="do not match"):
        ferric.linlccd_hh_solve(b_ov, b_oo, eo[:2], ev)
    with pytest.raises(ValueError, match="panel"):
        ferric.linlccd_hh_solve(b_ov, b_oo, eo, ev, 0)


def test_linlccd_hh_spin_blocks_are_the_dense_linear_solutions():
    """The same-spin block over i<j, a<b and the opposite-spin block, against
    `numpy.linalg.solve` for every virtual pair, at three panel heights."""
    rng = np.random.default_rng(11)
    naux = 9
    b_ov = [0.1 * rng.normal(size=(naux, o, v)) for o, v in ((3, 5), (2, 4))]
    b_oo = [0.1 * rng.normal(size=(naux, o, o)) for o in (3, 2)]
    b_oo = [b + b.transpose(0, 2, 1) for b in b_oo]
    eo = [np.array([-2.0, -1.1, -0.6]), np.array([-1.2, -0.7])]
    ev = [np.array([0.3, 0.5, 0.9, 1.4, 2.2]), np.array([0.2, 0.6, 1.0, 1.9])]
    for spins in ((0, 0), (1, 1), (0, 1)):
        same = spins[0] == spins[1]
        (x, y), (p, q) = ([b[s] for s in spins] for b in (b_ov, b_oo))
        (eox, eoy), (evx, evy) = ([e[s] for s in spins] for e in (eo, ev))
        g = np.einsum("Pia,Pjb->ijab", x, y)
        w = np.einsum("Pik,Pjl->ijkl", p, q)
        rows = [
            (i, j)
            for i in range(len(eox))
            for j in range(i + 1 if same else 0, len(eoy))
        ]
        cols = [
            (a, b)
            for a in range(len(evx))
            for b in range(a + 1 if same else 0, len(evy))
        ]
        if same:
            g = g - g.transpose(0, 1, 3, 2)
            w = w - w.transpose(0, 1, 3, 2)
        v = np.array([[g[i, j, a, b] for a, b in cols] for i, j in rows])
        ww = np.array([[w[i, j, k, m] for k, m in rows] for i, j in rows])
        e_rows = np.array([eox[i] + eoy[j] for i, j in rows])
        for ladder in (ww, None):
            want = np.empty_like(v)
            for c, (a, b) in enumerate(cols):
                m = np.diag(e_rows - evx[a] - evy[b]) - (
                    ww if ladder is not None else 0.0
                )
                want[:, c] = np.linalg.solve(m, v[:, c])
            for panel in (None, 2, 1):
                e, t = ferric.linlccd_hh_spin_block(
                    (x, y), ladder, (eox, eoy), (evx, evy), same, panel
                )
                np.testing.assert_allclose(t, want, rtol=0, atol=1e-14)
                assert e == pytest.approx(np.sum(v * want), abs=1e-14)
    with pytest.raises(ferric.ConvergenceError):
        ferric.linlccd_hh_spin_block((x, y), None, (eox + 3.0, eoy), (evx, evy), False)
