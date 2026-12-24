"""Open-shell MP3, LinLCCD and RPAx from Python: `run_mp3`, `run_linlccd` and
`run_u_rpax` on a UHF reference (`ferric_mp2::u_mp3::u_mp3_on`,
`ferric_cc::linlccd_u::u_linlccd_on`, `ferric_rpa::rpax_on_uhf`).

Anchors, in the order they were established:

1. INDEPENDENT CODE: OH 2Pi / cc-pVDZ against the PySCF numbers the library
   tests hold (`testdata/reference/ump3/oh_uhf_cc-pvdz.json`: UHF energy, RI
   E2 and E3; `testdata/reference/validation/linlccd/oh_cc-pvdz.json`: RI MP2
   and LinLCCD(hh) correlation energies). E_c is not stationary in the
   orbitals, so an orbital error moves it linearly: the bar is
   10 |E_c| (1e-9 PySCF `conv_tol_grad` + 1e-10 ferric `density_conv`), the
   bar of `crates/ferric-mp2/tests/u_mp3.rs`.
2. EXACTNESS: a closed-shell molecule through `run_u_rpax` (its UHF is the
   RHF) equals `run_rpax` on the RHF result; the RPAx second order is the
   PySCF U-RI-MP2 of anchor 1.
3. ERRORS: every refusal is raised before the SCF (no SCF progress event).

Artifact hypotheses: a binding that ran the closed-shell channels on the UHF
result would fail on its restricted accessor; a binding that dropped
`variant=` returns the hh number for drivers-only (they differ by 2.2e-2 Ha
here); one that took the RHF route for a doublet changes E_SCF by about 1e-1.
"""

from __future__ import annotations

import json
import pathlib

import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

ROOT = pathlib.Path(__file__).resolve().parents[3]
OH_XYZ = (ROOT / "testdata/molecules/validation/oh.xyz").read_text()
WATER = "3\n\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n"
TIGHT_SCF = {"scf_energy_conv": 1e-12, "scf_density_conv": 1e-10, "scf_max_iter": 400}
BAR_RATE = 10.0 * (1e-9 + 1e-10)


def _json(rel):
    return json.loads((ROOT / rel).read_text())


UMP3 = _json("testdata/reference/ump3/oh_uhf_cc-pvdz.json")
LIN = _json("testdata/reference/validation/linlccd/oh_cc-pvdz.json")


def _oh():
    return ferric.Molecule.from_xyz_string(OH_XYZ, multiplicity=2)


def _bs(name):
    return ferric.BasisSet.bundled(name)


def _close(got, want, what):
    bar = BAR_RATE * abs(want)
    assert abs(got - want) < bar, f"{what}: {got!r} vs PySCF {want!r} (bar {bar:.1e})"


def _scf_events(run):
    """(result or exception, SCF progress events seen while `run` ran)."""
    events = []
    with ferric.on_progress(events.append):
        try:
            out = run()
        except ferric.FerricError as e:
            out = e
    return out, events


def test_mp3_matches_pyscf_orders():
    r = ferric.run_mp3(_oh(), _bs("cc-pvdz"), _bs("cc-pvdz-ri"), **TIGHT_SCF)
    # The reference state first: UHF energy is stationary, so its bar is the two
    # energy criteria (2e-11 in the Rust tests; 1e-9 leaves room for the
    # different SCF paths while a wrong state is off by >> 1e-3).
    assert abs(r.e_hf - UMP3["scf"]["energy"]) < 1e-9, r.e_hf
    _close(r.e_mp2, UMP3["ri"]["e2"], "E2")
    _close(r.e_mp3, UMP3["ri"]["e3"], "E3")
    assert abs(r.e_corr - (r.e_mp2 + r.e_mp3)) < 1e-14
    assert abs(r.e_total - (r.e_hf + r.e_corr)) < 1e-14
    # The third order is a real correction (the MP2-only value misses by 1.2e-2).
    assert abs(r.e_mp3) > 1e-3
    cert = r.certificate
    assert cert["capability"] == "mp3"


def test_linlccd_variants_match_pyscf_and_numpy():
    mol, obs, aux = _oh(), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    hh = ferric.run_linlccd(mol, obs, aux, **TIGHT_SCF)
    assert hh["reference"] == "uhf" and hh["variant"] == "hh" and hh["local"] is None
    assert abs(hh["rhf_energy"] - LIN["e_scf"]) < 1e-9
    _close(hh["e_corr"], LIN["linlccd_hh"]["e_corr"], "LinLCCD(hh)")
    assert abs(hh["total_energy"] - hh["rhf_energy"] - hh["e_corr"]) < 1e-14
    drv = ferric.run_linlccd(mol, obs, aux, variant="drivers-only", **TIGHT_SCF)
    _close(drv["e_corr"], LIN["mp2"]["e_corr"], "drivers-only (= RI-MP2)")
    # hh and drivers-only are distinguishable: the variant reaches the solver.
    assert abs(hh["e_corr"] - drv["e_corr"]) > 1e-2
    assert hh["certificate"]["capability"] == "linlccd"


def test_rpax_second_order_is_pyscf_ump2_and_collapses_on_a_closed_shell():
    r = ferric.run_u_rpax(_oh(), _bs("cc-pvdz"), _bs("cc-pvdz-ri"), **TIGHT_SCF)
    assert r["route"] == "ri" and r["stable"]
    assert abs(r["uhf_energy"] - UMP3["scf"]["energy"]) < 1e-9
    _close(r["second_order"], UMP3["ri"]["e2"], "RPAx second order vs PySCF U-RI-MP2")
    _close(r["mp2"], UMP3["ri"]["e2"], "MP2 of the same integrals")
    names = [c["channel"] for c in r["channels"]]
    assert names == ["spin-conserving-exchange", "spin-flip-exchange"], names
    assert abs(r["total_energy"] - r["uhf_energy"] - r["e_corr"]) < 1e-14
    assert r["certificate"]["capability"] == "rpax"
    # The spin rotation of a UHF is a zero mode of both matrices of the flip
    # channel, and the pi hole of OH one of A + B alone in this basis.
    keep, flip = r["channels"]
    assert (keep["zero_modes_a_minus_b"], keep["zero_modes_a_plus_b"]) == (0, 1)
    assert keep["zero_mode_overlap"] is None
    assert (flip["zero_modes_a_minus_b"], flip["zero_modes_a_plus_b"]) == (1, 1)
    assert abs(flip["zero_mode_overlap"] - 0.9909) < 1e-3
    assert 0.0 < flip["max_abs_zero_mode"] < 1e-4

    # A closed shell through the open-shell entry is the closed-shell RPAx.
    water, obs, aux = (
        ferric.Molecule.from_xyz_string(WATER),
        _bs("cc-pvdz"),
        _bs("cc-pvdz-ri"),
    )
    rhf = ferric.run_rhf(
        water, obs, max_iter=400, energy_conv=1e-12, density_conv=1e-10
    )
    closed = ferric.run_rpax(water, obs, aux, rhf)
    opened = ferric.run_u_rpax(water, obs, aux, **TIGHT_SCF)
    assert abs(opened["e_corr"] - closed["e_corr"]) < 1e-9
    assert abs(opened["second_order"] - closed["second_order"]) < 1e-9


def test_refusals_come_before_the_scf():
    mol, obs, aux = _oh(), _bs("sto-3g"), _bs("cc-pvdz-ri")
    # LinLCCD: the variant without an independent open-shell reference, and a
    # local model, are input errors.
    out, events = _scf_events(lambda: ferric.run_linlccd(mol, obs, aux, variant="full"))
    assert isinstance(out, ferric.InputError) and "full" in str(out), out
    assert not events
    out, events = _scf_events(
        lambda: ferric.run_linlccd(mol, obs, aux, local="amplitude-threshold", eps=1e-4)
    )
    assert isinstance(out, ferric.InputError) and "multiplicity" in str(out), out
    assert not events
    # An unknown keyword is a TypeError, not an ignored option.
    with pytest.raises(TypeError):
        ferric.run_u_rpax(mol, obs, aux, bogus=1)
    # The memory plan is checked before the SCF.
    for run in (
        lambda: ferric.run_mp3(mol, obs, aux, memory_budget_gb=1e-9),
        lambda: ferric.run_linlccd(mol, obs, aux, memory_budget_gb=1e-9),
        lambda: ferric.run_u_rpax(mol, obs, aux, memory_budget_gb=1e-9),
    ):
        out, events = _scf_events(run)
        assert isinstance(out, ferric.FerricError) and "budget" in str(out), out
        assert not events
