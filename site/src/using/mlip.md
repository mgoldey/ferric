# Training data for ML potentials

`ferric.mlip` exports geometries, energies, forces and, for periodic cells,
stress as extended XYZ and as an
[ASE database](https://wiki.fysik.dtu.dk/ase/ase/db/db.html), the two formats
that machine-learned interatomic potential trainers read. It converts
results ferric already computed; it runs nothing itself.

To use computed properties as model features, see the notebook
[which computed columns can a model trust?](https://matthew.thegoldeys.com/ferric/notebooks/05_ml_features.html)

ASE is optional. Building the frames needs only numpy; the writers import ASE
when called and raise `ImportError` ("pip install ase") without it. Install it
with `pip install "ferric[ase]"` or `pip install ase`.

```python
import ferric.qcschema as qcs
from ferric.mlip import write_asedb, write_extxyz

results = [
    qcs.run({
        "schema_name": "qcschema_input",
        "schema_version": 1,
        "molecule": {"symbols": ["H", "H"], "geometry": [0, 0, 0, 0, 0, z]},
        "driver": "gradient",
        "model": {"method": "hf", "basis": "6-31g"},
        "keywords": {},
    })
    for z in (1.2, 1.4, 1.6)
]
write_extxyz("train.xyz", results)    # 3 frames
write_asedb("train.db", results)      # appended to the database
```

## Stress for periodic cells

A periodic frame carries its stress when the `FerricCalculator` has computed it.
Ask for the three labels in one calculation:

```python
from ase import Atoms
from ferric.ase import FerricCalculator
from ferric.mlip import write_extxyz

crystals = []
for a in (2.8, 3.0, 3.2):
    atoms = Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.74)], cell=[a, a, a], pbc=True)
    atoms.calc = FerricCalculator(method="rks", functional="pbe", basis="sto-3g")
    atoms.calc.calculate(atoms, ["energy", "forces", "stress"])
    crystals.append(atoms)
write_extxyz("crystals.xyz", crystals)
```

This is a toy cell at the Gamma point, chosen to finish in under a minute. A real
training set needs a converged k-point mesh (`kpts=`) and basis; see
[Periodic systems](../methods/pbc.md).

`get_forces()` followed by `get_stress()` is not the same: the second call runs
again and keeps only its own label. In that order the export raises `ValueError`,
because the forces are gone. In the other order the forces are there and the
stress is not, so the frame is written without one.

The export never computes a missing stress and never writes zeros for it.
Molecules and QCSchema results have none, and one file can mix frames with and
without.

## Training with MACE

MACE looks for the labels `REF_energy` and `REF_forces`. Write them under those
names, and no key options are needed:

```python
write_extxyz("train.xyz", results, energy_key="REF_energy", forces_key="REF_forces")
```

```bash
mace_run_train --name=water --train_file=train.xyz --valid_fraction=0.1 \
    --E0s=average --batch_size=2
```

Without the two arguments the file uses ASE's names, `energy` and `forces`,
which `ase.io.read` returns through `get_potential_energy()` and
`get_forces()`. MACE then needs `--energy_key=energy --forces_key=forces`
and warns about the names (checked with MACE 0.3.16 and ASE 3.29). The small
batch size is for the three frames above: MACE drops an incomplete batch, and
its default of 10 would leave nothing to train on. `E0s=average` fits the
atomic energies to the data; for a real training set compute them with ferric at
the same level of theory. For good energies add `--swa`: MACE then trains a
second stage with a larger weight on the energy; the first stage mostly fits the
forces.

To train on stress as well, name its key and choose a loss that uses it:

```bash
mace_run_train --name=crystals --train_file=crystals.xyz --valid_fraction=0.1 \
    --E0s=average --energy_key=energy --forces_key=forces --stress_key=stress \
    --loss=stress --compute_stress=True --batch_size=2
```

Or write the crystals under MACE's names and leave the three key options out:

```python
write_extxyz("crystals.xyz", crystals,
             energy_key="REF_energy", forces_key="REF_forces", stress_key="REF_stress")
```

MACE's stress has the same sign and unit as ferric's. The default `weighted` loss
ignores stress.

With `--stress_key=stress`, MACE trains a frame that has no stress towards zero. In a
file that mixes crystals and molecules, give the molecules no weight. Set it on the
frames, because the export does not copy the input's `atoms.info`:

```python
from ferric.mlip import frames, write_extxyz

labelled = frames(crystals + molecules)
for frame in labelled:
    if frame.stress is None:
        frame.info["config_stress_weight"] = 0.0
write_extxyz("mixed.xyz", labelled)
```

The MACE flags and weights here come from reading MACE 0.3.16's source; the stress
training itself has not been run.

## Inputs

One input or an iterable of them:

* A QCSchema `AtomicResult` dict from `ferric.qcschema.run` with
  `driver="gradient"`. A failed result, an energy-only result and a molecule
  with ghost atoms raise `ValueError`: none is a usable label.
* An ASE `Atoms` whose calculator is a `ferric.ase.FerricCalculator` with
  energy and forces computed, and the stress too if it is wanted. Any other calculator raises `ValueError`,
  because the level of theory could not be recorded.

`ferric.mlip.frames(results)` returns the normalised `Frame` list (and needs no
ASE for QCSchema inputs); `to_atoms(results)` returns ASE `Atoms` with the
energy, forces and any stress in a `SinglePointCalculator`.

## Units

The units are stated in the data, not inherited from the input.

| Quantity | Unit | From QCSchema |
|---|---|---|
| positions | Angstrom | Bohr times `BOHR_TO_ANGSTROM` |
| energy | eV | Hartree times `HARTREE_TO_EV` |
| forces | eV/Angstrom | minus the gradient, times `HARTREE_TO_EV / BOHR_TO_ANGSTROM` |
| stress | eV/Angstrom^3 | not in QCSchema; from `FerricCalculator` only, in Hartree/Bohr^3 times `HARTREE_TO_EV / BOHR_TO_ANGSTROM**3` |

The factors are `ferric.units`' (27.211386245988 eV per Hartree, 0.52917721092
Angstrom per Bohr), the same numbers the Rust crates use; `ase.units` differs
from them by about 8e-9 relative (Hartree) and 7e-10 (Bohr). `FerricCalculator`
converts with `ase.units`, so the labels of an `Atoms` input are rescaled to
`ferric.units`: both input kinds give the same numbers for one calculation.
A gradient of 1 Hartree/Bohr is a force of
-51.42208 eV/Angstrom. Every frame carries `energy_unit`, `forces_unit` and
`positions_unit`, and `stress_unit` when it has a stress.

The stress is `(1/V) dE/d(strain)`, so a cell under compression has negative
diagonal components. `Frame.stress` holds six numbers in ASE's Voigt order (xx, yy, zz,
yz, xz, xy). ASE writes them to extended XYZ as the full nine-component tensor and
returns the six on reading. Under another `stress_key`, ASE reads the (3, 3) tensor into
`atoms.info`.

## Metadata

Each frame carries flat keys on the extended-XYZ comment line and as
key-value pairs in the database, so `ase db train.db qc_method=hf` selects by
level of theory.

| Key | Meaning |
|---|---|
| `qc_method`, `qc_basis` | `model.method` and `model.basis` (for an `Atoms` input, the calculator's `method` and `basis`) |
| `qc_functional` | The XC functional, Kohn-Sham methods only |
| `qc_dispersion` | The `dispersion` keyword (or calculator option), when set |
| `qc_charge`, `qc_multiplicity` | Total charge and spin multiplicity |
| `ferric_version` | The version of the ferric that made the result |
| `ferric_git_sha`, `ferric_dirty` | The build stamp, `ferric.__build__` (from the result's `provenance.build` for a QCSchema result). Without a stamp, `ferric_git_sha` is `"unknown"` and `ferric_dirty` is absent |
| `energy_unit`, `forces_unit`, `positions_unit` | The units above |
| `stress_unit` | The unit above, only on a frame with a stress |

For an `Atoms` input the version and stamp are those of the running ferric.
