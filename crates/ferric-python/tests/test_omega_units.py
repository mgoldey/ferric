"""`omega_ang` / `omega_bohr` name the unit of a driver's `omega`; the bare name
keeps its old meaning, warns and says which unit it was read in."""

from __future__ import annotations

import inspect

import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

BOHR = 0.52917721092  # Angstrom
H2 = "2\n\nH 0 0 0\nH 0 0 0.74\n"


@pytest.fixture(scope="module")
def h2():
    return (
        ferric.Molecule.from_xyz_string(H2),
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def test_every_driver_with_an_omega_names_its_unit():
    drivers = [
        name
        for name in dir(ferric)
        if name.startswith("run_")
        and "omega" in inspect.signature(getattr(ferric, name)).parameters
    ]
    assert len(drivers) >= 23
    for name in drivers:
        parameters = inspect.signature(getattr(ferric, name)).parameters
        assert {"omega_ang", "omega_bohr"} <= set(parameters), name


@pytest.mark.parametrize("driver", ["run_attenuated_rimp2", "run_rs_mp2_rpa"])
def test_both_units_give_one_energy_and_the_old_name_warns(h2, driver):
    run = getattr(ferric, driver)
    ang = run(*h2, omega_ang=0.6).total_energy
    # omega in 1/Bohr is omega in 1/Angstrom times (Angstrom per Bohr).
    assert run(*h2, omega_bohr=0.6 * BOHR).total_energy == pytest.approx(ang, abs=1e-12)
    with pytest.warns(FutureWarning, match="read in 1/Angstrom"):
        assert run(*h2, omega=0.6).total_energy == ang
    assert abs(run(*h2, omega_bohr=0.6).total_energy - ang) > 1e-5
    with pytest.raises(ValueError, match="pass only one"):
        run(*h2, omega_ang=0.6, omega_bohr=0.3)


def test_the_scan_takes_either_unit(h2):
    ang = ferric.run_rs_mp2_rpa(*h2, omega_ang=[0.3, 0.6])
    bohr = ferric.run_rs_mp2_rpa(*h2, omega_bohr=[0.3 * BOHR, 0.6 * BOHR])
    for a, b in zip(ang, bohr, strict=True):
        assert b.total_energy == pytest.approx(a.total_energy, abs=1e-12)


def test_the_double_hybrid_reads_the_old_name_in_inverse_bohr(h2):
    run = ferric.run_double_hybrid
    kw = {"kind": "wb97x-l-v"}
    bohr = run(*h2, omega_bohr=0.2, **kw).total_energy
    assert run(*h2, omega_ang=0.2 / BOHR, **kw).total_energy == pytest.approx(
        bohr, abs=1e-11
    )
    with pytest.warns(FutureWarning, match="read in 1/Bohr"):
        assert run(*h2, omega=0.2, **kw).total_energy == bohr
