"""A run that uses an attenuated MP2 method's default parameters outside the
basis or core treatment they were fitted in warns, and one that names its own
parameters does not (ferric_mp2::parameter_fit, the CLI's notices).

HOW THIS FAILS IF BROKEN: the notice is lost from a driver, or it fires on the
fitted setting or on a run whose parameters are the caller's own.
"""

from __future__ import annotations

import warnings

import pytest

ferric = pytest.importorskip("ferric")

HE = "1\nhe\nHe 0 0 0\n"
LIH = "2\nlih\nLi 0 0 0\nH 0 0 1.6\n"


def _fit_warnings(run, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(*args, **kwargs)
    return [str(w.message) for w in caught if "fitted" in str(w.message)]


def _sys(xyz, basis, aux):
    return (
        ferric.Molecule.from_xyz_string(xyz),
        ferric.BasisSet.bundled(basis),
        ferric.BasisSet.bundled(aux),
    )


def test_erfc_default_omega_warns_outside_adz_only():
    run = ferric.run_attenuated_rimp2
    outside = _sys(HE, "cc-pvdz", "cc-pvdz-ri")
    found = _fit_warnings(run, *outside)
    assert len(found) == 1 and "aug-cc-pVDZ" in found[0]
    assert _fit_warnings(run, *outside, omega_ang=0.42) == []
    assert _fit_warnings(run, *_sys(HE, "aug-cc-pvdz", "aug-cc-pvdz-rifit")) == []


@pytest.mark.needs_terf
def test_terfc_default_r0_warns_on_another_frozen_core():
    args = _sys(LIH, "cc-pvdz", "cc-pvdz-ri")
    run = ferric.run_terfc_rimp2
    found = _fit_warnings(run, *args)
    assert len(found) == 1 and "frozen_core = 0" in found[0]
    assert _fit_warnings(run, *args, r0=1.55) == []
    assert _fit_warnings(run, *args, frozen_core="auto") == []


@pytest.mark.needs_terf
def test_scs_2terfc_warns_until_all_four_parameters_are_named():
    args = _sys(HE, "cc-pvdz", "cc-pvdz-ri")
    run = ferric.run_scs_mp2_2terfc
    r0 = {"r0_bonded": 0.75, "r0_nonbonded": 1.05}
    found = _fit_warnings(run, *args, **r0)
    assert len(found) == 1 and "aug-cc-pVTZ" in found[0]
    assert _fit_warnings(run, *args, **r0, c_os=1.27, c_ss=4.05) == []
