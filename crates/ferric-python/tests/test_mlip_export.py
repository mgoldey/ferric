"""`ferric.mlip`: MLIP training-data export (extended XYZ and ASE database).

Anchors:

* Unit conversion against constants written out here, not read from
  ``ferric.units``: 1 Hartree = 27.211386245988 eV (CODATA 2018) and
  1 Bohr = 0.52917721092 Angstrom (CODATA 2010), the values the Rust crates
  use. A gradient of 1 Hartree/Bohr is therefore a force of
  -27.211386245988 / 0.52917721092 = -51.42208...  eV/Angstrom (the
  well-known 51.42 eV/Angstrom per atomic unit of force).
* Round trip through ``ase.io.read`` (extxyz) and ``ase.db`` returns the same
  geometry, energy, forces, stress and level-of-theory metadata.
* Stress: six distinct components pin the Voigt order through both formats, and
  one periodic run compares the exported label with the driver's own tensor,
  converted with the constants above. ``test_ase_calculator.py`` checks the
  calculator's stress against finite differences of the energy.
* The input is a synthetic QCSchema ``AtomicResult`` (the shape
  ``ferric.qcschema.run`` returns), so the conversion tests need no SCF; one
  test runs the real driver and is the only one that needs the extension to
  compute (the package import itself needs it, hence ``importorskip``).
* Frames build without ASE; only the writers need it.
"""

from __future__ import annotations

import copy
import sys

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

import ferric.mlip as mlip  # noqa: E402

HARTREE_EV = 27.211386245988
BOHR_ANGSTROM = 0.52917721092
FORCE_PER_AU = HARTREE_EV / BOHR_ANGSTROM  # eV/Angstrom per Hartree/Bohr

GEOMETRY = [0.0, 0.0, 0.2217, 0.0, 1.4309, -0.8867, 0.0, -1.4309, -0.8867]
GRADIENT = [[0.0, 0.0, 0.01], [0.0, -0.02, -0.005], [0.0, 0.02, -0.005]]
ENERGY = -75.98


def _result(**over):
    out = {
        "schema_name": "qcschema_output",
        "schema_version": 1,
        "success": True,
        "driver": "gradient",
        "molecule": {
            "symbols": ["O", "H", "H"],
            "geometry": list(GEOMETRY),
            "molecular_charge": 0,
            "molecular_multiplicity": 1,
        },
        "model": {"method": "hf", "basis": "6-31g"},
        "keywords": {},
        "return_result": [list(r) for r in GRADIENT],
        "properties": {"return_energy": ENERGY},
        "provenance": {
            "creator": "ferric",
            "version": "9.9.9",
            "build": {"commit": "deadbeef" * 5, "dirty": True},
        },
    }
    out.update(over)
    return out


def test_conversion_against_known_constants():
    (f,) = mlip.frames(_result())
    assert f.energy == pytest.approx(ENERGY * 27.211386245988, rel=1e-14)
    # 1 Ha/Bohr = 51.4220867... eV/Angstrom (CODATA 2010/2018 mix)
    assert FORCE_PER_AU == pytest.approx(51.42208, abs=1e-4)
    np.testing.assert_allclose(f.forces, -np.array(GRADIENT) * FORCE_PER_AU, rtol=1e-14)
    np.testing.assert_allclose(
        f.positions, np.array(GEOMETRY).reshape(3, 3) * BOHR_ANGSTROM, rtol=1e-14
    )
    # one Bohr in -> 0.52917721092 Angstrom out
    one = _result()
    one["molecule"]["geometry"] = [1.0, 0, 0, 0, 0, 0, 0, 0, 2.0]
    assert mlip.frames(one)[0].positions[0, 0] == pytest.approx(
        0.52917721092, rel=1e-14
    )


def test_force_is_minus_gradient():
    (f,) = mlip.frames(_result(return_result=[[1.0, 0, 0], [0, 0, 0], [0, 0, 0]]))
    assert f.forces[0, 0] == pytest.approx(-27.211386245988 / 0.52917721092, rel=1e-14)


def test_metadata_states_units_and_level_of_theory():
    (f,) = mlip.frames(_result())
    assert f.info["energy_unit"] == "eV"
    assert f.info["forces_unit"] == "eV/Angstrom"
    assert f.info["positions_unit"] == "Angstrom"
    assert f.info["qc_method"] == "hf" and f.info["qc_basis"] == "6-31g"
    assert f.info["qc_charge"] == 0 and f.info["qc_multiplicity"] == 1
    assert "qc_functional" not in f.info and "qc_dispersion" not in f.info
    assert f.info["ferric_version"] == "9.9.9"
    assert f.info["ferric_git_sha"] == "deadbeef" * 5
    assert f.info["ferric_dirty"] is True


def test_functional_dispersion_charge_multiplicity():
    r = _result(
        model={"method": "PBE0", "basis": "def2-svp"}, keywords={"dispersion": "d3bj"}
    )
    r["molecule"].update(molecular_charge=1, molecular_multiplicity=2)
    (f,) = mlip.frames(r)
    assert f.info["qc_method"] == "pbe0" and f.info["qc_functional"] == "pbe0"
    assert f.info["qc_dispersion"] == "d3bj"
    assert (f.info["qc_charge"], f.info["qc_multiplicity"]) == (1, 2)


def test_build_stamp_falls_back_to_running_ferric(monkeypatch):
    r = _result()
    del r["provenance"]
    monkeypatch.setattr(
        ferric, "__build__", {"git_sha": "abc123", "dirty": False}, raising=False
    )
    info = mlip.frames(r)[0].info
    assert info["ferric_version"] == ferric.__version__
    assert info["ferric_git_sha"] == "abc123" and info["ferric_dirty"] is False
    monkeypatch.setattr(ferric, "__build__", None, raising=False)
    info = mlip.frames(r)[0].info
    assert info["ferric_git_sha"] == "unknown" and "ferric_dirty" not in info


@pytest.mark.parametrize(
    "bad, fragment",
    [
        ({"success": False, "error": {"error_message": "boom"}}, "boom"),
        ({"driver": "energy"}, "no forces"),
    ],
)
def test_unusable_results_refuse(bad, fragment):
    with pytest.raises(ValueError, match=fragment):
        mlip.frames(_result(**bad))


def test_ghost_atoms_refuse():
    r = _result()
    r["molecule"]["real"] = [True, True, False]
    with pytest.raises(ValueError, match="ghost"):
        mlip.frames(r)


def test_bad_input_and_empty():
    with pytest.raises(ValueError, match="unsupported input"):
        mlip.frames([42])
    with pytest.raises(ValueError, match="no results"):
        mlip.frames([])


def test_frames_accepts_iterables_and_frames_without_ase(monkeypatch):
    monkeypatch.setitem(sys.modules, "ase", None)
    one = mlip.frames(_result())[0]
    got = mlip.frames(iter([_result(), one]))
    assert len(got) == 2 and got[1] is one


def test_writers_need_ase(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ase", None)  # makes `import ase` raise
    for write, name in ((mlip.write_extxyz, "a.xyz"), (mlip.write_asedb, "a.db")):
        with pytest.raises(ImportError, match="pip install ase"):
            write(tmp_path / name, _result())
        assert not (tmp_path / name).exists()
    with pytest.raises(ImportError, match="pip install ase"):
        mlip.to_atoms(_result())


def _two_frames():
    second = _result(
        return_result=[[0.0, 0.0, -0.01], [0.0, 0.02, 0.005], [0.0, -0.02, 0.005]]
    )
    second["properties"] = {"return_energy": ENERGY - 0.001}
    second["molecule"] = copy.deepcopy(second["molecule"])
    second["molecule"]["geometry"][2] += 0.1
    return [_result(), second]


def test_extxyz_round_trip(tmp_path):
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.io import read

    path = tmp_path / "train.xyz"
    assert mlip.write_extxyz(path, _two_frames()) == 2
    back = read(path, index=":", format="extxyz")
    assert len(back) == 2
    for atoms, frame in zip(back, mlip.frames(_two_frames()), strict=True):
        assert atoms.get_chemical_symbols() == ["O", "H", "H"]
        np.testing.assert_allclose(atoms.positions, frame.positions, atol=1e-8)
        assert atoms.get_potential_energy() == pytest.approx(frame.energy, abs=1e-8)
        np.testing.assert_allclose(atoms.get_forces(), frame.forces, atol=1e-8)
        assert atoms.info["qc_method"] == "hf" and atoms.info["qc_basis"] == "6-31g"
        assert atoms.info["qc_charge"] == 0 and atoms.info["qc_multiplicity"] == 1
        assert atoms.info["energy_unit"] == "eV"
        assert atoms.info["forces_unit"] == "eV/Angstrom"
        assert atoms.info["positions_unit"] == "Angstrom"
        assert atoms.info["ferric_version"] == "9.9.9"
        assert atoms.info["ferric_git_sha"] == "deadbeef" * 5
        assert bool(atoms.info["ferric_dirty"]) is True


def test_asedb_round_trip(tmp_path):
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.db import connect

    path = tmp_path / "train.db"
    assert mlip.write_asedb(path, _two_frames()) == 2
    db = connect(str(path))
    rows = list(db.select())
    assert len(rows) == 2
    expected = mlip.frames(_two_frames())
    for row, frame in zip(rows, expected, strict=True):
        atoms = row.toatoms()
        np.testing.assert_allclose(atoms.positions, frame.positions, atol=1e-8)
        assert row.energy == pytest.approx(frame.energy, abs=1e-8)
        np.testing.assert_allclose(row.forces, frame.forces, atol=1e-8)
        assert row.qc_method == "hf" and row.qc_basis == "6-31g"
        assert row.qc_charge == 0 and row.qc_multiplicity == 1
        assert row.energy_unit == "eV" and row.forces_unit == "eV/Angstrom"
        assert row.positions_unit == "Angstrom"
        assert row.ferric_version == "9.9.9" and row.ferric_dirty
    # the metadata is queryable
    assert db.count("qc_method=hf") == 2 and db.count("qc_method=pbe") == 0


def _ase_to_ferric(value, per_bohr=0):
    """The same label in ferric's constants instead of those of ``ase.units``;
    ``per_bohr`` is the power of 1/Bohr in its unit (force 1, stress 3)."""
    from ase.units import Bohr, Hartree

    return value * ((HARTREE_EV / BOHR_ANGSTROM**per_bohr) / (Hartree / Bohr**per_bohr))


def test_extxyz_custom_label_keys(tmp_path):
    """MACE's default key names: read back as info and arrays, same numbers,
    and nothing left under ASE's names."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.io import read

    path = tmp_path / "mace.xyz"
    n = mlip.write_extxyz(
        path, _two_frames(), energy_key="REF_energy", forces_key="REF_forces"
    )
    assert n == 2
    text = path.read_text()
    assert "REF_energy=" in text and ":REF_forces:R:3" in text
    assert " energy=" not in text and ":forces:R:3" not in text
    back = read(path, index=":", format="extxyz")
    for atoms, frame in zip(back, mlip.frames(_two_frames()), strict=True):
        assert atoms.info["REF_energy"] == pytest.approx(frame.energy, abs=1e-8)
        np.testing.assert_allclose(atoms.arrays["REF_forces"], frame.forces, atol=1e-8)
        assert atoms.info["qc_method"] == "hf"


def test_extxyz_custom_stress_key(tmp_path):
    """MACE's default key names on a file that mixes a crystal and a molecule:
    the stress reads back as its tensor, only on the crystal, and ASE's own
    labels are gone."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.io import read

    path = tmp_path / "mace_stress.xyz"
    inputs = [_cached_crystal(), _result()]
    mlip.write_extxyz(
        path,
        inputs,
        energy_key="REF_energy",
        forces_key="REF_forces",
        stress_key="REF_stress",
    )
    text = path.read_text()
    assert text.count("REF_stress=") == 1 and " stress=" not in text
    crystal, molecule = read(path, index=":", format="extxyz")
    (frame, _) = mlip.frames(inputs)
    np.testing.assert_allclose(
        crystal.info["REF_stress"],
        _ase_to_ferric(np.array(STRESS_TENSOR), per_bohr=3),
        atol=1e-8,
    )
    assert crystal.info["REF_energy"] == pytest.approx(frame.energy, abs=1e-8)
    np.testing.assert_allclose(crystal.arrays["REF_forces"], frame.forces, atol=1e-8)
    assert crystal.info["stress_unit"] == "eV/Angstrom^3"
    assert crystal.calc is None or not crystal.calc.results
    assert "REF_stress" not in molecule.info and "stress_unit" not in molecule.info


def test_extxyz_custom_stress_key_alone_leaves_the_calculator(tmp_path):
    """Only the stress is renamed: energy and forces stay under ASE's names."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.io import read

    path = tmp_path / "stress_only.xyz"
    mlip.write_extxyz(path, _cached_crystal(), stress_key="REF_stress")
    atoms = read(path, format="extxyz")
    (frame,) = mlip.frames(_cached_crystal())
    assert "stress" not in atoms.calc.results
    assert atoms.info["REF_stress"].shape == (3, 3)
    assert atoms.get_potential_energy() == pytest.approx(frame.energy, abs=1e-8)
    np.testing.assert_allclose(atoms.get_forces(), frame.forces, atol=1e-8)


def test_extxyz_one_custom_key_keeps_the_other_standard(tmp_path):
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.io import read

    path = tmp_path / "half.xyz"
    mlip.write_extxyz(path, _result(), energy_key="REF_energy")
    atoms = read(path, format="extxyz")
    (frame,) = mlip.frames(_result())
    assert atoms.info["REF_energy"] == pytest.approx(frame.energy, abs=1e-8)
    np.testing.assert_allclose(atoms.get_forces(), frame.forces, atol=1e-8)


@pytest.mark.parametrize(
    "keys",
    [
        {"energy_key": "has space"},
        {"energy_key": "qc_method"},
        {"energy_key": "forces"},
        {"forces_key": "positions"},
        {"energy_key": "REF", "forces_key": "REF"},
        {"stress_key": "has space"},
        {"stress_key": "stress_unit"},
        {"stress_key": "energy"},
        {"stress_key": "virial"},
        {"forces_key": "stress"},
        {"energy_key": "REF", "stress_key": "REF"},
    ],
)
def test_extxyz_bad_label_keys_refuse(keys, tmp_path):
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    with pytest.raises(ValueError, match="_key"):
        mlip.write_extxyz(tmp_path / "bad.xyz", _cached_crystal(), **keys)
    assert not (tmp_path / "bad.xyz").exists()


def test_ase_and_qcschema_routes_give_the_same_labels():
    """One calculation exported by both routes: the calculator converts with
    ``ase.units``, and the export must not carry that difference (1.7e-5 eV at
    76 Ha) into the training set."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.units import Bohr, Hartree

    atoms, calc, _ = _cached_water()
    calc.results = {
        "energy": ENERGY * Hartree,
        "forces": -np.array(GRADIENT) * (Hartree / Bohr),
    }
    (from_atoms,) = mlip.frames(atoms)
    (from_schema,) = mlip.frames(_result())
    assert from_atoms.energy == pytest.approx(from_schema.energy, rel=1e-14)
    np.testing.assert_allclose(from_atoms.forces, from_schema.forces, rtol=1e-14)


def test_ase_atoms_with_ferric_calculator_composes():
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase import Atoms
    from ferric.ase import FerricCalculator

    atoms = Atoms(
        "OH2", positions=[(0, 0, 0.117), (0, 0.757, -0.467), (0, -0.757, -0.467)]
    )
    calc = FerricCalculator(
        method="dft", functional="pbe", basis="sto-3g", options={"dispersion": "d3bj"}
    )
    atoms.calc = calc
    # What calculate() leaves behind, without running SCF: ASE serves these
    # from the cache because calc.atoms equals atoms.
    forces = np.array([[0.0, 0.0, 0.3], [0.0, -0.1, -0.15], [0.0, 0.1, -0.15]])
    calc.atoms = atoms.copy()
    calc.results = {"energy": -2000.0, "free_energy": -2000.0, "forces": forces}
    (f,) = mlip.frames(atoms)
    assert f.energy == pytest.approx(_ase_to_ferric(-2000.0), rel=1e-14)
    np.testing.assert_allclose(f.forces, _ase_to_ferric(forces, per_bohr=1), rtol=1e-14)
    assert f.info["qc_method"] == "dft" and f.info["qc_functional"] == "pbe"
    assert f.info["qc_dispersion"] == "d3bj" and f.info["qc_basis"] == "sto-3g"
    assert (f.info["qc_charge"], f.info["qc_multiplicity"]) == (0, 1)
    assert f.info["ferric_version"] == ferric.__version__
    assert f.info["forces_unit"] == "eV/Angstrom"

    atoms.calc = None
    with pytest.raises(ValueError):
        mlip.frames(atoms)


def _cached_water():
    from ase import Atoms
    from ferric.ase import FerricCalculator

    atoms = Atoms(
        "OH2", positions=[(0, 0, 0.117), (0, 0.757, -0.467), (0, -0.757, -0.467)]
    )
    calc = FerricCalculator(method="hf", basis="sto-3g")
    atoms.calc = calc
    forces = np.array([[0.0, 0.0, 0.3], [0.0, -0.1, -0.15], [0.0, 0.1, -0.15]])
    calc.atoms = atoms.copy()
    calc.results = {"energy": -2000.0, "free_energy": -2000.0, "forces": forces}
    return atoms, calc, forces


def test_atoms_export_keeps_raw_labels_under_constraints():
    """FixAtoms must not zero a training label: export the calculator's raw forces."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.constraints import FixAtoms

    atoms, _, forces = _cached_water()
    atoms.set_constraint(FixAtoms(indices=[0]))
    (f,) = mlip.frames(atoms)
    np.testing.assert_allclose(f.forces, _ase_to_ferric(forces, per_bohr=1), rtol=1e-14)
    assert f.forces[0, 2] == pytest.approx(0.3, rel=1e-7)


@pytest.mark.parametrize("missing", ["forces", "stale"])
def test_atoms_export_never_starts_a_calculation(missing, monkeypatch):
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    atoms, calc, _ = _cached_water()
    if missing == "forces":
        del calc.results["forces"]
    else:
        atoms.positions[0, 2] += 0.01  # the cache no longer describes these Atoms

    def boom(*a, **k):
        raise AssertionError("export started a calculation")

    monkeypatch.setattr(calc, "calculate", boom)
    with pytest.raises(ValueError, match="never computes"):
        mlip.frames(atoms)


# Six distinct values: any swap of the Voigt order (xx, yy, zz, yz, xz, xy) shows.
STRESS = np.array([0.11, -0.22, 0.33, 0.044, -0.055, 0.066])
STRESS_TENSOR = [[0.11, 0.066, -0.055], [0.066, -0.22, 0.044], [-0.055, 0.044, 0.33]]
CELL = np.array([[4.0, 0.0, 0.0], [0.3, 4.2, 0.0], [0.1, -0.2, 4.5]])


def _cached_crystal(stress=STRESS):
    """A periodic H2 with cached labels, as one calculate() call leaves them."""
    from ase import Atoms
    from ferric.ase import FerricCalculator

    atoms = Atoms("H2", positions=[(0.1, 0, 0), (0.1, 0, 0.74)], cell=CELL, pbc=True)
    calc = FerricCalculator(method="rhf", basis="sto-3g")
    atoms.calc = calc
    calc.atoms = atoms.copy()
    calc.results = {
        "energy": -30.0,
        "free_energy": -30.0,
        "forces": np.array([[0.0, 0.0, 0.3], [0.0, 0.0, -0.3]]),
    }
    if stress is not None:
        calc.results["stress"] = stress.copy()
    return atoms


def test_atoms_stress_is_exported_when_cached():
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    atoms = _cached_crystal()
    (f,) = mlip.frames(atoms)
    np.testing.assert_allclose(f.stress, _ase_to_ferric(STRESS, per_bohr=3), rtol=1e-14)
    np.testing.assert_array_equal(f.cell, CELL)
    assert f.info["stress_unit"] == "eV/Angstrom^3"
    # a copy: editing the frame must not edit the calculator's cache
    f.stress[0] = 9.0
    assert atoms.calc.results["stress"][0] == STRESS[0]


def test_stress_round_trips_through_both_formats(tmp_path):
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.db import connect
    from ase.io import read

    atoms = _cached_crystal()
    mlip.write_extxyz(tmp_path / "s.xyz", atoms)
    mlip.write_asedb(tmp_path / "s.db", atoms)
    row = connect(str(tmp_path / "s.db")).get(1)
    for back in (read(tmp_path / "s.xyz", format="extxyz"), row.toatoms()):
        assert back.pbc.all()
        np.testing.assert_allclose(back.cell, CELL, atol=1e-8)
        np.testing.assert_allclose(back.get_stress(), STRESS, atol=1e-8)
        np.testing.assert_allclose(
            back.get_stress(voigt=False), STRESS_TENSOR, atol=1e-8
        )
    assert row.stress_unit == "eV/Angstrom^3"


def test_frames_without_stress_are_written_without_one(tmp_path):
    """No stress is an absent label, not zeros, and leaves the file as it was."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.calculators.calculator import PropertyNotImplementedError
    from ase.db import connect
    from ase.io import read

    water, _, _ = _cached_water()
    inputs = [_result(), water, _cached_crystal(stress=None)]
    for f in mlip.frames(inputs):
        assert f.stress is None and "stress_unit" not in f.info
    mlip.write_extxyz(tmp_path / "n.xyz", inputs)
    mlip.write_asedb(tmp_path / "n.db", inputs)
    assert "stress" not in (tmp_path / "n.xyz").read_text()
    rows = [row.toatoms() for row in connect(str(tmp_path / "n.db")).select()]
    for back in read(tmp_path / "n.xyz", index=":", format="extxyz") + rows:
        assert "stress" not in back.calc.results
        with pytest.raises(PropertyNotImplementedError):
            back.get_stress()


def test_mixed_file_keeps_stress_on_the_right_frame(tmp_path):
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.io import read

    path = tmp_path / "mixed.xyz"
    assert mlip.write_extxyz(path, [_result(), _cached_crystal()]) == 2
    molecule, crystal = read(path, index=":", format="extxyz")
    assert "stress" not in molecule.calc.results
    np.testing.assert_allclose(crystal.get_stress(), STRESS, atol=1e-8)


def test_hand_built_frame_and_weight_reach_the_file(tmp_path):
    """A Frame built without stress_unit still states it, the caller's info dict is
    left alone, and a per-frame weight (the guide's MACE recipe) is written."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase.io import read

    info = {"qc_method": "hf"}
    crystal = mlip.Frame(
        ("H",), np.zeros((1, 3)), -1.0, np.zeros((1, 3)), info, CELL, STRESS
    )
    (molecule,) = mlip.frames(_result())
    molecule.info["config_stress_weight"] = 0.0
    path = tmp_path / "hand.xyz"
    mlip.write_extxyz(path, [crystal, molecule])
    a, b = read(path, index=":", format="extxyz")
    assert a.info["stress_unit"] == "eV/Angstrom^3" and info == {"qc_method": "hf"}
    assert b.info["config_stress_weight"] == 0.0 and "stress_unit" not in b.info


def test_real_periodic_stress_exports_the_drivers_tensor(tmp_path):
    """End to end: one calculation for all three labels, then the file's stress is
    the driver's symmetrised Hartree/Bohr^3 tensor in eV/Angstrom^3."""
    pytest.importorskip("ase", reason="ASE is an optional dependency")
    from ase import Atoms
    from ase.io import read
    from ferric.ase import FerricCalculator

    # The off-axis H2 cell of test_ase_calculator.py's finite-difference check.
    atoms = Atoms(
        "H2",
        positions=np.array([(0.3, 0.2, 0.1), (0.35, 0.12, 1.5)]) * BOHR_ANGSTROM,
        cell=np.eye(3) * 4.0 * BOHR_ANGSTROM,
        pbc=True,
    )
    atoms.calc = FerricCalculator(
        method="rhf", basis="sto-3g", options={"omega_ang": 0.8 / BOHR_ANGSTROM}
    )
    atoms.calc.calculate(atoms, ["energy", "forces", "stress"])
    sigma = np.asarray(atoms.calc.ferric_result.stress())
    expected = 0.5 * (sigma + sigma.T) * HARTREE_EV / BOHR_ANGSTROM**3
    assert np.abs(expected).max() > 1e-3, "trivial stress, the check is vacuous"

    path = tmp_path / "crystal.xyz"
    mlip.write_extxyz(path, atoms)
    back = read(path, format="extxyz")
    # The label itself is exact to rounding; extended XYZ keeps eight decimals.
    (frame,) = mlip.frames(atoms)
    np.testing.assert_allclose(
        frame.stress,
        expected[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]],
        rtol=1e-13,
        atol=1e-16,
    )
    np.testing.assert_allclose(back.get_stress(voigt=False), expected, atol=1e-8)
    np.testing.assert_allclose(back.get_forces(), frame.forces, atol=1e-8)


def test_real_qcschema_gradient_converts_exactly():
    """End to end on the real driver: forces are exactly -gradient in eV/Angstrom."""
    import ferric.qcschema as qcs

    out = qcs.run(
        {
            "schema_name": "qcschema_input",
            "schema_version": 1,
            "molecule": {"symbols": ["H", "H"], "geometry": [0, 0, 0, 0, 0, 1.5]},
            "driver": "gradient",
            "model": {"method": "hf", "basis": "sto-3g"},
            "keywords": {},
        }
    )
    assert out["success"], out
    (f,) = mlip.frames(out)
    grad = np.asarray(out["return_result"])
    np.testing.assert_allclose(
        f.forces, -grad * (27.211386245988 / 0.52917721092), rtol=1e-13
    )
    assert f.energy == pytest.approx(
        out["properties"]["return_energy"] * 27.211386245988, rel=1e-14
    )
    assert f.info["ferric_version"] == ferric.__version__
