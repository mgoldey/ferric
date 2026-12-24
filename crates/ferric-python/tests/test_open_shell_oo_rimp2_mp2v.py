"""`run_oo_rimp2` and `run_mp2_v` on open-shell molecules (UHF reference)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

ROOT = Path(__file__).resolve().parents[3]
CH3 = ROOT / "testdata" / "molecules" / "validation" / "ch3.xyz"
OH = "2\nOH\nO 0 0 0\nH 0 0 0.97\n"
WATER = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
TIGHT = {"scf_energy_conv": 1e-10, "scf_density_conv": 1e-9}


def _bases(orbital):
    return ferric.BasisSet.bundled(orbital), ferric.BasisSet.bundled("cc-pvdz-ri")


def test_oo_rimp2_ch3_matches_the_independent_numpy_minimum():
    """UHF CH3/cc-pVDZ against scripts/validation/gen_oo_rimp2.py (numpy).

    The plain U-RI-MP2 energy is 6.1e-4 Ha above the optimised one, so a
    driver that skipped the orbital optimisation fails by 600 times the bar.
    """
    path = ROOT / "testdata/reference/validation/oo_rimp2/ch3_cc-pvdz.json"
    want = json.loads(path.read_text())["numpy_oo"]
    mol = ferric.Molecule.from_xyz(str(CH3), 0, 2)
    r = ferric.run_oo_rimp2(mol, *_bases("cc-pvdz"), grad_conv=1e-7, **TIGHT)
    assert r.converged and r.reference == "UHF"
    assert abs(r.total_energy - want["e_total"]) < 1e-8
    assert abs(r.hf_energy + r.mp2_corr - r.total_energy) < 1e-10


def test_oo_rimp2_keeps_the_closed_shell_route_and_refuses_the_open_gradient():
    bases = _bases("sto-3g")
    assert (
        ferric.run_oo_rimp2(ferric.Molecule.from_xyz_string(WATER), *bases).reference
        == "RHF"
    )
    oh = ferric.Molecule.from_xyz_string(OH, 0, 2)
    with pytest.raises(ValueError, match="closed-shell only"):
        ferric.run_oo_rimp2(oh, *bases, with_gradient=True)


def test_mp2_v_open_shell_halves():
    """The MP2 half is run_attenuated_rimp2's on the same UHF; the total adds up.

    The erfc attenuator needs no terf tables: its omega is 1 / (r0 sqrt 2).
    """
    oh = ferric.Molecule.from_xyz_string(OH, 0, 2)
    bases = _bases("cc-pvdz")
    r0 = 1.0
    with pytest.warns(RuntimeWarning, match="open-shell reference"):
        r = ferric.run_mp2_v(oh, *bases, r0=r0, attenuator="erfc", **TIGHT)
    att = ferric.run_attenuated_rimp2(
        oh, *bases, omega_ang=1.0 / (r0 * math.sqrt(2.0)), **TIGHT
    )
    assert r.reference == att.reference == "UHF"
    assert abs(r.rhf_energy - att.rhf_energy) < 1e-9
    for name, other in (
        ("att_mp2_corr", "mp2_corr"),
        ("e_os", "e_os"),
        ("e_ss", "e_ss"),
    ):
        assert abs(getattr(r, name) - getattr(att, other)) < 1e-9, name
    assert r.vv10_e_nl != 0.0
    total = r.rhf_energy + r.att_mp2_corr + r.vv10_e_nl
    assert abs(r.total_energy - total) < 1e-10
