"""Training-data export for machine-learned interatomic potentials.

Writes geometries, energies, forces and, for periodic cells, stress as
extended XYZ and as an ASE database, from ferric's own result types rather than a recomputation:

    import ferric.qcschema as qcs
    from ferric.mlip import write_asedb, write_extxyz

    results = [qcs.run({..., "driver": "gradient", ...}) for geometry in geometries]
    write_extxyz("train.xyz", results)
    write_asedb("train.db", results)

Inputs (one or an iterable of them; mixing is fine):

* a QCSchema ``AtomicResult`` dict from ``ferric.qcschema.run`` with
  ``driver="gradient"`` (a failed result, an energy-only result, or a result
  with ghost atoms raises ``ValueError``: it has no usable training label);
* an ASE ``Atoms`` whose calculator is a ``ferric.ase.FerricCalculator`` with
  energy and forces computed, plus the stress when that is cached too;
* a ``Frame``, which is what the two above become (``frames()`` returns them).

Units are stated, not inherited. Every frame is in **positions Angstrom,
energy eV, forces eV/Angstrom, stress eV/Angstrom^3** whatever the input unit was. QCSchema is
Bohr / Hartree / Hartree per Bohr; the conversion uses ``ferric.units``
(``HARTREE_TO_EV`` and ``BOHR_TO_ANGSTROM``): ``forces = -gradient *
HARTREE_TO_EV / BOHR_TO_ANGSTROM``. A ``FerricCalculator`` holds energies,
forces and stress converted with ``ase.units``, whose constants differ from
``ferric.units`` in the ninth digit (1.7e-5 eV on the energy of water), so
those labels are rescaled to ``ferric.units`` and both input kinds give the
same numbers. The extended XYZ comment line and the
database row both carry ``energy_unit``, ``forces_unit`` and
``positions_unit``, and ``stress_unit`` when the frame has a stress.

Stress is ``(1/V) dE/d(strain)`` in ASE's Voigt order (xx, yy, zz, yz, xz,
xy), from ``FerricCalculator``. It is exported only when it is
already cached, so ask for all three labels in one calculation::

    atoms.calc.calculate(atoms, ["energy", "forces", "stress"])

A frame without a stress (every molecule, every QCSchema result) is written
without one, never with zeros.

Per-frame metadata (``Frame.info``; the extxyz comment line and the
database's key-value pairs; every key is flat and prefixed so it cannot
collide with ASE's reserved database keys):

* ``qc_method``, ``qc_basis``: ``model.method`` and ``model.basis``;
* ``qc_functional``: the XC functional (Kohn-Sham methods only);
* ``qc_dispersion``: the ``dispersion`` keyword, when one was set;
* ``qc_charge``, ``qc_multiplicity``;
* ``ferric_version``, ``ferric_git_sha``, ``ferric_dirty``: the version and
  build stamp of the ferric that produced the result (from the result's
  ``provenance`` when it has one, else the running ``ferric.__build__``;
  ``ferric_git_sha`` is ``"unknown"`` and ``ferric_dirty`` absent when the
  build carries no stamp);
* ``energy_unit``, ``forces_unit``, ``positions_unit``; ``stress_unit`` only
  with a stress.

ASE is optional. Building frames needs only numpy; ``write_extxyz``,
``write_asedb`` and ``to_atoms`` import ASE when called and raise
``ImportError`` naming the install when it is absent.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import ferric

from . import qcschema
from .units import BOHR_TO_ANGSTROM, HARTREE_TO_EV

__all__ = [
    "ENERGY_UNIT",
    "FORCES_UNIT",
    "POSITIONS_UNIT",
    "STRESS_UNIT",
    "Frame",
    "frames",
    "to_atoms",
    "write_asedb",
    "write_extxyz",
]

ENERGY_UNIT = "eV"
FORCES_UNIT = "eV/Angstrom"
POSITIONS_UNIT = "Angstrom"
STRESS_UNIT = "eV/Angstrom^3"

_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM
_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3 = HARTREE_TO_EV / BOHR_TO_ANGSTROM**3


@dataclass(frozen=True)
class Frame:
    """One labelled geometry: Angstrom, eV, eV/Angstrom.

    ``positions`` and ``forces`` are (N, 3) float arrays, ``energy`` a float.
    ``cell`` is a (3, 3) lattice in Angstrom for a periodic frame, else
    ``None``. ``info`` is the flat metadata dict described in the module
    docstring. ``stress`` is (6,), eV/Angstrom^3 in ASE's Voigt order and sign,
    or ``None`` when the result has none."""

    symbols: tuple[str, ...]
    positions: np.ndarray
    energy: float
    forces: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)
    cell: np.ndarray | None = None
    stress: np.ndarray | None = None


def frames(results: Any) -> list[Frame]:
    """Normalise ``results`` (one input or an iterable of inputs; see the
    module docstring) to a list of ``Frame``. Needs no ASE unless an ASE
    ``Atoms`` is among the inputs."""
    if isinstance(results, (dict, Frame)) or hasattr(results, "get_potential_energy"):
        items: Iterable[Any] = [results]
    else:
        items = results
    out = []
    for i, item in enumerate(items):
        try:
            out.append(_frame(item))
        except ValueError as err:
            raise ValueError(f"result {i}: {err}") from err
    if not out:
        raise ValueError("no results to export")
    return out


def to_atoms(results: Any) -> list:
    """ASE ``Atoms`` (with a ``SinglePointCalculator`` holding energy, forces
    and any stress, and ``info`` set) for each frame. Needs ASE."""
    _require_ase()
    from ase import Atoms

    atoms_list = []
    for frame in frames(results):
        atoms = Atoms(
            symbols=list(frame.symbols),
            positions=frame.positions,
            cell=frame.cell,
            pbc=frame.cell is not None,
        )
        labels = {"energy": frame.energy, "forces": frame.forces}
        if frame.stress is not None:
            labels["stress"] = frame.stress
        atoms.calc = _single_point(atoms, **labels)
        atoms.info.update(frame.info)
        if frame.stress is not None:  # also for a Frame built by hand
            atoms.info["stress_unit"] = STRESS_UNIT
        atoms_list.append(atoms)
    return atoms_list


def write_extxyz(
    path: Any,
    results: Any,
    *,
    energy_key: str = "energy",
    forces_key: str = "forces",
    stress_key: str = "stress",
) -> int:
    """Write the frames as extended XYZ, metadata on the comment line; a stress
    is written as its nine-component tensor.

    ``energy_key``, ``forces_key`` and ``stress_key`` name the labels in the
    file. The defaults are ASE's own ``energy`` / ``forces`` / ``stress``,
    which ``ase.io.read`` returns through ``get_potential_energy()``,
    ``get_forces()`` and ``get_stress()``. ``energy_key="REF_energy",
    forces_key="REF_forces", stress_key="REF_stress"`` are MACE's defaults;
    ASE reads any other name into ``atoms.info`` (the stress as a (3, 3)
    array) and ``atoms.arrays``. A name must be a plain identifier that no
    other column or metadata key uses.
    Returns the number of frames. Needs ASE."""
    _require_ase()
    from ase.io import write

    labelled = frames(results)
    keys = {"energy": energy_key, "forces": forces_key, "stress": stress_key}
    _check_label_keys(keys, labelled)
    atoms_list = to_atoms(labelled)
    for atoms, frame in zip(atoms_list, labelled, strict=True):
        # ASE writes a calculator's results under its own names, so a renamed
        # label leaves the calculator and becomes a plain info entry or column.
        kept: dict[str, Any] = {}
        for label, key in keys.items():
            value = getattr(frame, label)
            if value is None:
                continue
            if key == label:
                kept[label] = value
            elif label == "forces":
                atoms.set_array(key, value)
            else:
                atoms.info[key] = _tensor(value) if label == "stress" else value
        atoms.calc = _single_point(atoms, **kept) if kept else None
    write(str(path), atoms_list, format="extxyz")
    return len(atoms_list)


def write_asedb(path: Any, results: Any) -> int:
    """Append the frames to an ASE database (``.db`` SQLite or ``.json``);
    metadata goes in as key-value pairs, so it is queryable
    (``ase db train.db qc_method=hf``). Returns the number of frames. Needs
    ASE."""
    _require_ase()
    from ase.db import connect

    atoms_list = to_atoms(results)
    with connect(str(path)) as db:
        for atoms in atoms_list:
            db.write(atoms, key_value_pairs=dict(atoms.info))
    return len(atoms_list)


def _single_point(atoms: Any, **labels: Any) -> Any:
    from ase.calculators.singlepoint import SinglePointCalculator

    return SinglePointCalculator(atoms, **labels)


# Names ASE gives a meaning in the extended XYZ format, whatever wrote them.
_EXTXYZ_RESERVED = frozenset(
    {
        "Lattice",
        "Properties",
        "pbc",
        "species",
        "symbols",
        "numbers",
        "pos",
        "positions",
        "Z",
        "momenta",
        "velo",
        "masses",
        "initial_magmoms",
        "initial_charges",
        "move_mask",
        "tags",
        "cell",
        "stress",
        "virial",
        "free_energy",
        "dipole",
        "charges",
        "magmom",
        "magmoms",
        "energies",
        "stresses",
    }
)


def _tensor(stress: np.ndarray) -> np.ndarray:
    """The (3, 3) stress of six components in ASE's Voigt order."""
    return np.asarray(stress)[[[0, 5, 4], [5, 1, 3], [4, 3, 2]]]


def _check_label_keys(keys: dict[str, str], labelled: list[Frame]) -> None:
    metadata = {name for f in labelled for name in f.info}
    for label, key in keys.items():
        argument = f"{label}_key"
        if not isinstance(key, str) or not key.isidentifier():
            raise ValueError(f"{argument}={key!r} is not a plain identifier")
        if key in metadata or key in (_EXTXYZ_RESERVED | keys.keys()) - {label}:
            raise ValueError(f"{argument}={key!r} already names something else")
        same = [f"{other}_key" for other, k in keys.items() if k == key]
        if len(same) > 1:
            raise ValueError(f"{' and '.join(same)} are both {key!r}")


def _require_ase() -> None:
    try:
        import ase  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "ferric.mlip writes through the Atomic Simulation Environment: pip install ase"
        ) from exc


def _frame(item: Any) -> Frame:
    if isinstance(item, Frame):
        return item
    if isinstance(item, dict):
        return _from_qcschema(item)
    if hasattr(item, "get_potential_energy"):
        return _from_atoms(item)
    raise ValueError(
        f"unsupported input {type(item).__name__}: expected a QCSchema AtomicResult "
        "dict, an ASE Atoms with a FerricCalculator, or a Frame"
    )


def _from_qcschema(out: dict[str, Any]) -> Frame:
    if not out.get("success", False):
        err = (out.get("error") or {}).get("error_message", "unknown failure")
        raise ValueError(f"the calculation failed: {err}")
    if out.get("driver") != "gradient":
        raise ValueError(
            f"driver {out.get('driver')!r} has no forces; run ferric.qcschema.run "
            "with driver='gradient'"
        )
    mol = out["molecule"]
    symbols = tuple(str(s) for s in mol["symbols"])
    if mol.get("real") is not None and not all(mol["real"]):
        raise ValueError("a molecule with ghost atoms is not a training label")
    n = len(symbols)
    positions = (
        np.asarray(mol["geometry"], dtype=float).reshape(n, 3) * BOHR_TO_ANGSTROM
    )
    gradient = np.asarray(out["return_result"], dtype=float).reshape(n, 3)
    forces = -gradient * _HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    energy = float(out["properties"]["return_energy"]) * HARTREE_TO_EV
    model = out["model"]
    method = str(model["method"]).lower()
    keywords = out.get("keywords") or {}
    info = _level(
        method=method,
        basis=str(model["basis"]),
        functional=method if qcschema._family(method) == "dft" else None,
        dispersion=keywords.get("dispersion"),
        charge=int(mol.get("molecular_charge", 0)),
        multiplicity=_multiplicity(mol, symbols),
    )
    info.update(_stamp(out.get("provenance")))
    return Frame(symbols, positions, energy, forces, info)


def _multiplicity(mol: dict[str, Any], symbols: tuple[str, ...]) -> int:
    if mol.get("molecular_multiplicity") is not None:
        return int(mol["molecular_multiplicity"])
    from ._util import default_multiplicity

    return default_multiplicity(symbols, int(mol.get("molecular_charge", 0)))


def _from_atoms(atoms: Any) -> Frame:
    from .ase import FerricCalculator

    calc = atoms.calc
    if not isinstance(calc, FerricCalculator):
        raise ValueError(
            "the Atoms' calculator is not a FerricCalculator, so its level of theory "
            "cannot be recorded"
        )
    # Read the calculator's own cached labels (eV, eV/Angstrom, eV/Angstrom^3). Never let ASE
    # recompute (an export must not start a calculation) and never go through
    # atoms.get_forces(), which applies constraints such as FixAtoms and would
    # silently zero a training label.
    energy = calc.get_property("energy", atoms, allow_calculation=False)
    forces = calc.get_property("forces", atoms, allow_calculation=False)
    if energy is None or forces is None:
        raise ValueError(
            "the FerricCalculator has no current cached energy and forces for these "
            "Atoms; run the calculation first (an export never computes)"
        )
    # Undo the calculator's ase.units conversion and apply ferric.units, so an
    # Atoms and a QCSchema result of one calculation carry the same labels.
    # Positions need nothing: ferric read them in Angstrom.
    from ase.units import Bohr, Hartree

    energy = float(energy) * (HARTREE_TO_EV / Hartree)
    forces = np.array(forces, dtype=float) * (
        _HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM / (Hartree / Bohr)
    )
    # Optional: absent for a molecule and for a periodic run that never asked.
    stress = calc.get_property("stress", atoms, allow_calculation=False)
    p = calc.parameters
    charge, multiplicity = calc._charge_multiplicity(atoms)
    options = p.options or {}
    method = str(p.method).lower()
    basis = p.basis if isinstance(p.basis, str) else "custom"
    info = _level(
        method=method,
        basis=basis,
        functional=None if p.functional is None else str(p.functional),
        dispersion=options.get("dispersion"),
        charge=charge,
        multiplicity=multiplicity,
    )
    if stress is not None:
        stress = np.array(stress, dtype=float) * (
            _HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3 / (Hartree / Bohr**3)
        )
        info["stress_unit"] = STRESS_UNIT
    info.update(_stamp(None))
    periodic = bool(np.asarray(atoms.pbc).any())
    return Frame(
        tuple(atoms.get_chemical_symbols()),
        np.array(atoms.positions, dtype=float),
        energy,
        forces,
        info,
        np.array(atoms.cell, dtype=float) if periodic else None,
        stress,
    )


def _level(
    *, method, basis, functional, dispersion, charge, multiplicity
) -> dict[str, Any]:
    info: dict[str, Any] = {"qc_method": method, "qc_basis": basis}
    if functional is not None:
        info["qc_functional"] = functional
    if dispersion is not None:
        info["qc_dispersion"] = str(dispersion)
    info["qc_charge"] = int(charge)
    info["qc_multiplicity"] = int(multiplicity)
    info["energy_unit"] = ENERGY_UNIT
    info["forces_unit"] = FORCES_UNIT
    info["positions_unit"] = POSITIONS_UNIT
    return info


def _stamp(provenance: dict[str, Any] | None) -> dict[str, Any]:
    """ferric version and build stamp: the result's own provenance when it was
    made by ferric, else the running build. An unknown stamp is never guessed."""
    version = ferric.__version__
    sha: Any = None
    dirty: Any = None
    if provenance and provenance.get("creator") == "ferric":
        version = provenance.get("version", version)
        build = provenance.get("build") or {}
        sha, dirty = build.get("commit"), build.get("dirty")
    else:
        build = getattr(ferric, "__build__", None)
        if build:
            sha, dirty = build.get("git_sha"), build.get("dirty")
    info: dict[str, Any] = {
        "ferric_version": str(version),
        "ferric_git_sha": "unknown" if not sha else str(sha),
    }
    if dirty is not None:
        info["ferric_dirty"] = bool(dirty)
    return info
