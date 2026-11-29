"""New methods written on the Python method-development layer.

The ports in examples/python/ that exercise ``ferric.tensor.contract``,
``ferric.solvers`` and the blocks together, each checked against a ferric
driver and, where one exists, PySCF's own implementation:

* `ccd_from_blocks`: closed-shell CCD, LCCD (CEPA(0)), LinLCCD and MP3 from one
  amplitude equation on a three-index factor (density-fitted from ``df_mo``,
  or an exact factorization of ``ao2mo``), solved with ``solvers.Diis``;
* `tdhf_from_blocks`: full TDHF singlet and triplet roots by
  ``solvers.davidson_rpa`` on the same factor, never forming A or B, and
  integral-direct from one ``jk(D, hermi=0)`` stack of transition densities
  per Davidson block;
* `streamed_mp2_from_blocks`: SCS- and SOS-MP2 from
  ``AoIntegrals.df_mo_batches`` streamed once to a disk-backed memmap, the
  energy summed over pairs of occupied batches (two batches in memory).

References: run_ccd, run_mp3, run_linlccd(variant="full"),
run_tddft(method="rpa", solver="dense") and run_scs_mp2 on cc-pVDZ / cc-pVDZ-RI; PySCF's
``pyscf.cc.ccd.CCD`` and ``tdscf.TDHF`` on 6-31G with exact integrals, read from
testdata/reference/{ccd,tdhf}_from_blocks_pyscf.json (written by
scripts/gen_pyscf_{ccd,tdhf}_from_blocks_refs.py; those tests skip without
them).

Tolerances. Every SCF runs at energy_conv 1e-11 and density_conv 1e-9 with
exact J/K; the drivers converge their own reference SCF at the same
thresholds, PySCF at conv_tol 1e-12 / conv_tol_grad 1e-9. A correlation energy
or excitation energy is first order in the orbitals, so two separately
converged references differ by |E| x 1e-9 <= 1e-9 Ha: bar 1e-9 everywhere. The
amplitude equations are converged to 1e-10 in the energy and the Davidson
roots to a relative residual of 1e-9, inside that bar. MEASURED 2026-11-29,
water: CCD vs run_ccd 5.2e-12, MP3 vs run_mp3 1.2e-16, LinLCCD vs run_linlccd
6.7e-11, exact CCD vs PySCF 3.2e-11, TDHF vs run_tddft 9.5e-14 (singlet) and
3.5e-13 (triplet), exact TDHF vs PySCF 8.2e-11 / 8.5e-11, streamed SCS-MP2
vs run_scs_mp2 2.5e-16 (and 3.7e-15 for benzene in three batches).

HOW THESE FAIL IF BROKEN (each mutation applied to the port and seen to fail):

* the crossed-ring term ``(ki|bc) t_kjac`` dropped from ``linear``: the MP3,
  CCD and exact-CCD comparisons fail (E3 moves by 6.7e-2 Ha and E_CCD by
  5.4e-2 Ha, water) while LinLCCD, which has no rings, still passes;
* the ``(ki|bc)``-type ``w_vovo`` term dropped from ``quadratic``: only the
  two CCD comparisons fail (E_CCD moves by 5.3e-4 Ha, water); MP3 and the
  linear methods pass;
* the (ib|ja) sign flipped in the triplet ``amb``: the triplet comparisons
  fail (roots move by up to 7.4e-2 Ha, water) while the singlets pass;
* the off-diagonal batch pairs counted once instead of twice: every
  multi-batch streamed comparison fails, the single-batch one still passes;
* (ij|ab) and (ib|ja) swapped in the integral-direct A - B (C_v^T K C_o
  read as C_o^T K C_v): all five integral-direct tests fail.

LCCD (CEPA(0)) with rings has no ferric driver and no PySCF reference: it is
anchored only through its parts (the linear operator gives MP3 exactly, the
ladders alone give LinLCCD, and adding Q gives CCD).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "examples" / "python"
MOLECULES = ROOT / "testdata" / "molecules"
REF = ROOT / "testdata" / "reference"
DRV = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9}
BAR = 1e-9


def _load(name: str):
    sys.path.insert(0, str(EXAMPLES))
    try:
        spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(EXAMPLES))


ccd_mod = _load("ccd_from_blocks")
tdhf_mod = _load("tdhf_from_blocks")

_CACHE: dict = {}


def _system(name: str, basis: str, aux: str | None):
    """(mol, bs, aux, factor, e_occ, e_vir), cached; aux=None = exact factor."""
    key = (name, basis, aux)
    if key not in _CACHE:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / f"{name}.xyz"))
        bs = ferric.BasisSet.bundled(basis)
        ints = ferric.AoIntegrals(mol, bs)
        c, e, nocc = ccd_mod.reference(mol, bs)
        if aux is None:
            aux_bs, f = None, ccd_mod.exact_factor(ints, c, nocc)
        else:
            aux_bs = ferric.BasisSet.bundled(aux)
            f = ccd_mod.df_factor(ints, aux_bs, c[:, :nocc], c[:, nocc:])
        _CACHE[key] = (mol, bs, aux_bs, f, e[:nocc], e[nocc:])
    return _CACHE[key]


def _pyscf(stem: str, name: str) -> dict:
    path = REF / f"{stem}_pyscf.json"
    if not path.exists():
        pytest.skip(f"{path.name} not generated")
    return json.loads(path.read_text())[name]


MOLS = ["water", "nh3"]


@pytest.mark.parametrize("name", MOLS)
def test_mp3_matches_run_mp3(name):
    mol, bs, aux, f, eo, ev = _system(name, "cc-pvdz", "cc-pvdz-ri")
    e2, e3 = ccd_mod.mp3(f, eo, ev)
    ref = ferric.run_mp3(mol, bs, aux, frozen_core=0, **DRV)
    assert abs(e2 - ref.e_mp2) < BAR
    assert abs(e3 - ref.e_mp3) < BAR


@pytest.mark.parametrize("name", MOLS)
def test_ccd_matches_run_ccd(name):
    mol, bs, aux, f, eo, ev = _system(name, "cc-pvdz", "cc-pvdz-ri")
    e, _, _ = ccd_mod.doubles(f, eo, ev, "ccd")
    ref = ferric.run_ccd(mol, bs, aux, frozen_core=0, **DRV)
    assert abs(e - ref.correlation_energy) < BAR


@pytest.mark.parametrize("name", MOLS)
def test_ladder_only_lccd_matches_run_linlccd(name):
    mol, bs, aux, f, eo, ev = _system(name, "cc-pvdz", "cc-pvdz-ri")
    e, _, _ = ccd_mod.doubles(f, eo, ev, "lccd", rings=False)
    ref = ferric.run_linlccd(mol, bs, aux, variant="full", frozen_core=0, **DRV)
    assert abs(e - ref["e_corr"]) < BAR


def test_lccd_first_iterate_is_mp3():
    """LCCD from t = 0: one Jacobi step gives E2 + E3 (the MP3 energy)."""
    _, _, _, f, eo, ev = _system("water", "cc-pvdz", "cc-pvdz-ri")
    e2, e3 = ccd_mod.mp3(f, eo, ev)
    g, d = ccd_mod.ovov(f), ccd_mod.denominators(eo, ev)
    gt = g.transpose(0, 2, 1, 3)
    t = (gt + ccd_mod.linear(f, gt / d)) / d
    assert abs(ccd_mod.energy(g, t) - (e2 + e3)) < 1e-12
    # converged LCCD lies below MP3 here (a property of water, not a rule)
    e_lccd, _, _ = ccd_mod.doubles(f, eo, ev, "lccd")
    assert e_lccd < e2 + e3


def test_doubles_refuses_unknown_method():
    _, _, _, f, eo, ev = _system("water", "cc-pvdz", "cc-pvdz-ri")
    with pytest.raises(ValueError, match="ccd"):
        ccd_mod.doubles(f, eo, ev, "ccsd")


def test_exact_factor_reproduces_ao2mo():
    mol = ferric.Molecule.from_xyz(str(MOLECULES / "water.xyz"))
    bs = ferric.BasisSet.bundled("6-31g")
    ints = ferric.AoIntegrals(mol, bs)
    c, _, nocc = ccd_mod.reference(mol, bs)
    f = ccd_mod.exact_factor(ints, c, nocc)
    o, v = c[:, :nocc], c[:, nocc:]
    assert (
        np.abs(np.einsum("Pia,Pjb->iajb", f.ov, f.ov) - ints.ao2mo(o, v, o, v)).max()
        < 1e-12
    )
    assert (
        np.abs(np.einsum("Pij,Pab->ijab", f.oo, f.vv) - ints.ao2mo(o, o, v, v)).max()
        < 1e-12
    )


@pytest.mark.parametrize("name", MOLS)
def test_exact_ccd_matches_pyscf(name):
    ref = _pyscf("ccd_from_blocks", name)
    _, _, _, f, eo, ev = _system(name, ref["basis"], None)
    e, _, _ = ccd_mod.doubles(f, eo, ev, "ccd")
    assert abs(e - ref["e_ccd"]) < BAR


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
@pytest.mark.parametrize("name", MOLS)
def test_tdhf_matches_run_tddft(name, spin):
    mol, bs, aux, f, eo, ev = _system(name, "cc-pvdz", "cc-pvdz-ri")
    res = tdhf_mod.tdhf(f, eo, ev, 5, spin)
    assert res.converged.all()
    ref = ferric.run_tddft(
        mol, bs, aux, n_roots=5, method="rpa", spin=spin, solver="dense", **DRV
    )
    assert np.abs(res.eigenvalues - np.asarray(ref.excitation_energies)).max() < BAR
    # X and Y normalized as X^T X - Y^T Y = 1 per root
    x, y = res.eigenvectors, res.y
    norms = np.einsum("nk,nk->k", x, x) - np.einsum("nk,nk->k", y, y)
    assert np.abs(norms - 1.0).max() < 1e-10


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
@pytest.mark.parametrize("name", MOLS)
def test_exact_tdhf_matches_pyscf(name, spin):
    ref = _pyscf("tdhf_from_blocks", name)
    _, _, _, f, eo, ev = _system(name, ref["basis"], None)
    w = tdhf_mod.tdhf(f, eo, ev, 5, spin).eigenvalues
    assert np.abs(w - np.asarray(ref[spin])).max() < BAR


def test_tdhf_refuses_unknown_spin():
    _, _, _, f, eo, ev = _system("water", "cc-pvdz", "cc-pvdz-ri")
    with pytest.raises(ValueError, match="singlet"):
        tdhf_mod.products(f, eo, ev, "quintet")


mp2_mod = _load("streamed_mp2_from_blocks")


@pytest.mark.parametrize("batch_size", [1, 2, None])
@pytest.mark.parametrize("name", MOLS)
def test_streamed_scs_and_sos_mp2_match_run_scs_mp2(name, batch_size, tmp_path):
    """Pair-batched energies from the on-disk stream equal the driver's.

    batch_size=1 makes every (I, J) pair a single (i, j) block, 2 mixes
    diagonal and off-diagonal blocks of unequal size (nocc = 5), None lets
    the planner take everything in one batch.
    """
    mol = ferric.Molecule.from_xyz(str(MOLECULES / f"{name}.xyz"))
    bs, aux = ferric.BasisSet.bundled("cc-pvdz"), ferric.BasisSet.bundled("cc-pvdz-ri")
    e_os, e_ss, plan = mp2_mod.scs_mp2(
        mol, bs, aux, batch_size=batch_size, workdir=tmp_path
    )
    assert plan["n_batches"] == {1: 5, 2: 3, None: 1}[batch_size]
    for c_os, c_ss in (mp2_mod.SCS, mp2_mod.SOS):
        ref = ferric.run_scs_mp2(
            mol, bs, aux, c_os=c_os, c_ss=c_ss, frozen_core=0, **DRV
        )
        assert abs(c_os * e_os + c_ss * e_ss - ref.scs_corr) < BAR
    assert list(tmp_path.iterdir()) == []  # the memmap is removed


def test_streamed_mp2_recompute_path_matches(tmp_path):
    """A budget too small for (P|mu q) forces the recompute path; same energy."""
    mol = ferric.Molecule.from_xyz(str(MOLECULES / "water.xyz"))
    bs, aux = ferric.BasisSet.bundled("cc-pvdz"), ferric.BasisSet.bundled("cc-pvdz-ri")
    e_os, e_ss, plan = mp2_mod.scs_mp2(mol, bs, aux, max_gb=2e-4, workdir=tmp_path)
    assert plan["path"] == "recompute" and plan["n_batches"] > 1
    ref = ferric.run_scs_mp2(mol, bs, aux, frozen_core=0, **DRV)
    assert abs(mp2_mod.SCS[0] * e_os + mp2_mod.SCS[1] * e_ss - ref.scs_corr) < BAR


class _CountingJk:
    """AoIntegrals stand-in counting jk calls and densities."""

    def __init__(self, ints):
        self.ints, self.calls, self.densities = ints, 0, 0

    def jk(self, d, **kw):
        self.calls += 1
        self.densities += d.shape[0]
        return self.ints.jk(d, **kw)


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
@pytest.mark.parametrize("name", MOLS)
def test_integral_direct_tdhf_matches_pyscf(name, spin):
    """jk(hermi=0) of transition densities: exact TDHF without any MO tensor."""
    ref = _pyscf("tdhf_from_blocks", name)
    mol = ferric.Molecule.from_xyz(str(MOLECULES / f"{name}.xyz"))
    bs = ferric.BasisSet.bundled(ref["basis"])
    c, e, nocc = ccd_mod.reference(mol, bs)
    ints = _CountingJk(ferric.AoIntegrals(mol, bs))
    res = tdhf_mod.tdhf_direct(ints, c, e, nocc, 5, spin)
    assert np.abs(res.eigenvalues - np.asarray(ref[spin])).max() < BAR
    # A+B and A-B of a block share one J/K build: one jk call per block,
    # each density built once.
    assert ints.densities == res.n_matvec
    assert ints.calls <= res.n_iter + 1


def test_integral_direct_and_exact_factor_routes_agree():
    """The two exact routes, cc-pVDZ: same products, roots to round-off."""
    mol, bs, _, f, eo, ev = _system("water", "cc-pvdz", None)
    c, e, nocc = ccd_mod.reference(mol, bs)
    ints = ferric.AoIntegrals(mol, bs)
    apb_f, amb_f, _ = tdhf_mod.products(f, eo, ev, "singlet")
    apb_d, amb_d, _ = tdhf_mod.direct_products(ints, c[:, :nocc], c[:, nocc:], eo, ev)
    x = np.random.default_rng(7).standard_normal((len(eo) * len(ev), 3))
    assert np.abs(apb_f(x) - apb_d(x)).max() < 1e-10
    assert np.abs(amb_f(x) - amb_d(x)).max() < 1e-10
    w_f = tdhf_mod.tdhf(f, eo, ev, 5).eigenvalues
    w_d = tdhf_mod.tdhf_direct(ints, c, e, nocc, 5).eigenvalues
    assert np.abs(w_f - w_d).max() < 1e-10
