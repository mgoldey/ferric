"""ROHF-MP2 singles: the ``singles_energy`` block and ``run_rimp2(reference="rohf")``.

HOW THESE FAIL IF BROKEN: a wrong sign, a missing square or orbital-energy
differences taken without diagonalizing the Fock blocks breaks the linear-solve
comparison; singles left out of the total, or a UHF reference used in place of
the ROHF one, misses the PySCF reference by more than 1e-3 Ha.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

ROOT = Path(__file__).resolve().parents[3]
OH = str(ROOT / "testdata" / "molecules" / "validation" / "oh.xyz")
WATER = str(ROOT / "testdata" / "molecules" / "water.xyz")
REF = (
    ROOT
    / "testdata"
    / "reference"
    / "validation"
    / "rohf_semicanonical"
    / "oh_cc-pvdz.json"
)


def model(nao=7, seed=5):
    """Random orthonormal ``C`` and a symmetric ``F`` with a clear gap."""
    rng = np.random.default_rng(seed)
    c = np.linalg.qr(rng.normal(size=(nao, nao)))[0]
    fm = rng.normal(size=(nao, nao)) * 0.1
    fm = 0.5 * (fm + fm.T) + np.diag(np.linspace(-3.0, 3.0, nao))
    return c, c @ fm @ c.T, fm


def by_solve(fm, nocc):
    """``-f.A^-1.f``: the orbital-invariant form, no block diagonalized."""
    nv = fm.shape[0] - nocc
    a = np.kron(np.eye(nocc), fm[nocc:, nocc:]) - np.kron(fm[:nocc, :nocc], np.eye(nv))
    r = fm[:nocc, nocc:].ravel()
    return -r @ np.linalg.solve(a, r)


@pytest.mark.parametrize("nocc", [1, 3, 5])
def test_singles_energy_equals_the_linear_solve(nocc):
    c, f, fm = model()
    want = by_solve(fm, nocc)
    # Two double-precision evaluations of an O(0.01) sum of at most 12 terms.
    assert ferric.singles_energy(c, f, nocc) == pytest.approx(want, abs=1e-13)
    # The undiagonalized formula is a different number, so the check above
    # sees the semicanonicalization.
    d = np.diag(fm)
    naive = np.sum(fm[:nocc, nocc:] ** 2 / (d[:nocc, None] - d[None, nocc:]))
    assert abs(naive - want) > 1e-6


def test_singles_energy_depends_only_on_the_two_spans():
    c, f, _ = model()
    rng = np.random.default_rng(1)
    u = np.eye(7)
    u[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    u[3:, 3:] = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    assert ferric.singles_energy(c @ u, f, 3) == pytest.approx(
        ferric.singles_energy(c, f, 3), abs=1e-13
    )


def test_singles_energy_refuses_bad_input():
    c, f, _ = model()
    with pytest.raises(ValueError):
        ferric.singles_energy(c, f[:5, :5], 3)
    with pytest.raises(ValueError):
        ferric.singles_energy(c, f, 8)
    with pytest.raises(ValueError):
        ferric.singles_energy(c, f, 3, frozen_core=3)


def basis_pair():
    return ferric.BasisSet.bundled("cc-pvdz"), ferric.BasisSet.bundled("cc-pvdz-ri")


def test_run_rimp2_on_rohf_matches_pyscf():
    ref = json.loads(REF.read_text())
    semi = ref["semicanonical"]
    mol = ferric.Molecule.from_xyz(OH, multiplicity=2)
    bs, aux = basis_pair()
    conv = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9}
    r = ferric.run_rimp2(mol, bs, aux, reference="rohf", **conv)
    # The bar of validation_rohf_reference.rs for the singles, whose error is
    # linear in the orbital gradient.
    assert r.e_singles == pytest.approx(semi["romp2_singles"], abs=1e-8)
    assert r.total_energy == pytest.approx(
        ref["rohf"]["energy"] + semi["romp2_total"], abs=1e-8
    )
    assert abs(r.e_singles) > 1e-3

    u = ferric.run_rimp2(mol, bs, aux, **conv)
    assert u.e_singles is None
    assert abs(u.total_energy - r.total_energy) > 1e-5
    same = ferric.run_rimp2(mol, bs, aux, reference="uhf", **conv)
    assert same.total_energy == u.total_energy


def test_run_rimp2_reference_refusals():
    bs, aux = basis_pair()
    oh = ferric.Molecule.from_xyz(OH, multiplicity=2)
    with pytest.raises(ValueError, match="reference"):
        ferric.run_rimp2(oh, bs, aux, reference="roks")
    with pytest.raises(ValueError):
        ferric.run_rimp2(oh, bs, aux, reference="rohf", with_gradient=True)
    water = ferric.Molecule.from_xyz(WATER)
    with pytest.raises(ValueError):
        ferric.run_rimp2(water, bs, aux, reference="rohf")
