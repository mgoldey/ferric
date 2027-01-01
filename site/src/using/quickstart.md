# Your first calculation

This page takes you from an installed `ferric` to one checked number, then shows
where to go next. It assumes you have run `pip install ferric`
([Installation](./installation.md)). No git clone is needed until the last
section.

We compute the Hartree–Fock energy of water in the minimal STO-3G basis. It
takes well under a second and has a known answer, so you can tell immediately
whether your installation is right.

## 1. From Python

Save this as `water.py`:

<!-- doctest -->
```python
import ferric

# XYZ format: atom count, a comment line, then symbol x y z in Ångström.
water = ferric.Molecule.from_xyz_string("""3
water
O   0.000000   0.000000   0.117790
H   0.000000   0.755453  -0.471161
H   0.000000  -0.755453  -0.471161
""", 0, 1)                       # charge 0, spin multiplicity 1 (singlet)

basis = ferric.BasisSet.bundled("sto-3g")
rhf = ferric.run_rhf(water, basis)

print(rhf.converged, f"{rhf.energy:.10f}")
```

Run it:

```bash
python water.py
```

You should see:

<!-- doctest-output -->
```text
True -74.9631468000
```

Two things to notice:

- **Always read `converged`.** When `run_rhf` runs out of iterations it still
  returns an energy; it sets the flag and does not raise. A number with
  `converged == False` is not a result. See [Sharp bits](./sharp-bits.md).
- **Energies are in Hartree.** Geometries go in as Ångström; see
  [Sharp bits](./sharp-bits.md) for which accessors return Bohr.

## 2. The same thing from the command line

The wheel also installs a `ferric` command that reads a TOML input file. Write
the geometry to `water.xyz`:

```bash
printf '3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n' > water.xyz
```

and write `water-rhf.toml` next to it:

```toml
[molecule]
xyz = "water.xyz"      # resolved relative to the directory you run ferric from

[basis]
name = "sto-3g"

[method]
kind = "rhf"
```

```bash
ferric water-rhf.toml
```

The output ends with:

```text
RHF/sto-3g on water.xyz
  nbasis     = 7
  iterations = 8
  converged  = true
  energy     = -74.9631468000 Hartree
```

Same molecule, same number. The CLI rejects any key it does not recognise, so
a typo is an error rather than a silently ignored setting. Every key is listed
in the [input reference](../reference/input.md).

## 3. Add correlation

To go beyond Hartree–Fock, change the method and the basis. RI-MP2 needs an
auxiliary (fitting) basis alongside the orbital basis, and STO-3G is too small
for a meaningful correlation energy, so this example moves to cc-pVDZ:

<!-- doctest -->
```python
bs  = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")
mp2 = ferric.run_rimp2(water, bs, aux)
print(f"RI-MP2 total energy: {mp2.total_energy:.10f} Ha")
```

```text
RI-MP2 total energy: -76.2308014544 Ha
```

The TOML version changes the `[basis]` name and the method kind,
and adds an `[mp2]` section naming the auxiliary basis:

```toml
[basis]
name = "cc-pvdz"

[method]
kind = "rimp2"

[mp2]
auxbasis = "cc-pvdz-ri"
```

The CLI prints the same energy: both build the Hartree–Fock step exactly.

`auxbasis` belongs to the orbital basis. The CLI and Python pick the matched set
when you leave it out, and warn when none is bundled. A set that is too small gives a
wrong energy: `cc-pvdz-ri` costs 1.2e-3 Ha for water in aug-cc-pVTZ. This is
[`examples/water-rimp2.toml`](https://github.com/mgoldey/ferric/blob/main/examples/water-rimp2.toml).

## 4. Radicals and other open shells

Water is a closed shell: every electron is paired. For a radical, a triplet or
many metal centers, set the spin multiplicity (2S + 1, so one unpaired electron
is 2) and use an open-shell method. The hydroxyl radical:

<!-- doctest -->
```python
oh = ferric.Molecule.from_xyz_string("""2
hydroxyl radical
O   0.000000   0.000000   0.000000
H   0.000000   0.000000   0.970000
""", 0, 2)                       # charge 0, spin multiplicity 2 (doublet)

uhf = ferric.run_uhf(oh, bs)
ump2 = ferric.run_rimp2(oh, bs, aux)     # open shell: UHF + unrestricted RI-MP2
print(uhf.converged, f"{uhf.energy:.10f}")
print(f"{ump2.total_energy:.10f}")
```

<!-- doctest-output -->
```text
True -75.3938389266
-75.5448419146
```

On the command line, write the geometry to `oh.xyz`:

```bash
printf '2\nhydroxyl radical\nO 0.000000 0.000000 0.000000\nH 0.000000 0.000000 0.970000\n' > oh.xyz
```

and in the TOML add the multiplicity and change the kind:

```toml
[molecule]
xyz = "oh.xyz"
multiplicity = 2

[basis]
name = "cc-pvdz"

[method]
kind = "uhf"
```

| | Closed shell | Open shell |
|---|---|---|
| Hartree–Fock | `run_rhf`; `kind = "rhf"` | `run_uhf`, `run_rohf`; `kind = "uhf"` or `"rohf"` |
| DFT | `run_dft`; `kind = "ksdft"` | `run_uks`, `run_roks`; `kind = "ksdft"` runs UKS, `"rohf"` with `[dft] functional` runs ROKS |
| RI-MP2, CCSD, CCSD(T) | `run_rimp2`, `run_ccsd`, `run_ccsd_t` | the same calls and kinds, on a UHF reference |

`run_rhf`, `run_dft` and `kind = "rhf"` refuse a molecule with unpaired
electrons instead of computing the closed-shell state. Not every method has an
open-shell form: see
[open shells in the CLI](../reference/validation.md#open-shells-in-the-cli).

## 5. Making it faster

Energies use exact integrals for the Hartree–Fock or DFT step. On a molecule
of thirty atoms or more, name a faster route:

| Method | CLI | Python |
|---|---|---|
| HF, DFT | `[scf]` `df_j_aux = "def2-universal-jkfit"` and `df_k_aux = "def2-universal-jkfit"` | the same two keywords |
| MP2 family | `[scf] jk = "rijk"` | `scf_jk="rijk"` |

Both fit the Coulomb and exchange matrices (RI-JK). n-decane / def2-SVP, 4
threads, one run each:

| Method | exact | RI-JK | energy difference |
|---|---:|---:|---:|
| PBE | 14.0 s | 3.9 s | 2.4e-4 Ha |
| PBE0 | 14.0 s | 5.2 s | 1.6e-4 Ha |
| RI-MP2 | 8.0 s | 3.2 s | 2.4e-4 Ha |

Use the same route for every energy you subtract. Two other exchange builders
suit particular cases: `k_builder = "link"` is exact and faster on long
systems, and `k_builder = "cosx"` is for large basis sets. For MP2 and coupled
cluster, `frozen_core = "auto"` leaves the core electrons out of the
correlation. See Making it faster for [SCF and DFT](../methods/scf.md#making-it-faster)
and for [MP2](../methods/mp2.md#making-it-faster).

Geometry optimizations and frequencies with a functional or an MP2-family
method fit already, and the run log says so.

## 6. Where to next

| You want to | Go to |
|---|---|
| Pick a method for a chemistry question | [Choosing a method](./choosing-a-method.md) |
| See what every method supports (open shell? gradients? CLI?) | [Capabilities and validation](../reference/validation.md#cli-methodkind-matrix) |
| Charged or open-shell molecules, geometry optimization, frequencies | [Recipes](./recipes.md) |
| Drive ferric from ASE (optimizers, MD, NEB) | [ASE calculator](./ase.md) |
| Send jobs from a QCSchema tool (QCFractal, geomeTRIC) | [QCSchema input and output](./qcschema.md) |
| The whole Python surface | [Python bindings](./python.md) |
| Coming from PySCF | [For PySCF users](./pyscf-users.md) |
| Know what to trust | [Capabilities and validation](../reference/validation.md#anchors) |
| Run it in a browser, nothing installed locally | [Notebooks](#notebooks) |

### Notebooks

Eight notebooks under
[`examples/notebooks/`](https://github.com/mgoldey/ferric/tree/main/examples/notebooks)
install `ferric` from PyPI in their first cell and run on a Google Colab CPU
runtime, each in about two minutes or less. Their reference values are
asserted, so a cell that finishes has reproduced them.

| Notebook | What it shows |
|---|---|
| [01 quickstart](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/01_quickstart.ipynb) | HF and RI-MP2 energies and the validation certificate |
| [02 orbitals and ESP](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/02_orbitals_and_esp.ipynb) | HOMO, LUMO and density cubes and the electrostatic potential, in py3Dmol |
| [03 solvent and QM/MM](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/03_solvent_and_qmmm.ipynb) | IEF-PCM solvation and a QM/MM water dimer |
| [04 periodic H2](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/04_periodic_h2.ipynb) | k-point HF with analytic forces and stress, checked by finite difference |
| [05 ML features](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/05_ml_features.ipynb) | the NPZ feature bundle for three molecules |
| [06 RPA from first principles](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/06_rpa_from_first_principles.ipynb) | the dRPA energy of water in numpy by three formulas, then mode truncation, imaginary time and RPAx, each checked against ferric |
| [07 orbital localization](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/07_orbital_localization.ipynb) | Boys, Pipek-Mezey, IBO, Edmiston-Ruedenberg and Cholesky orbitals of ethylene, drawn |
| [08 Hartree–Fock by hand](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/08_hartree_fock_by_hand.ipynb) | the SCF loop of water written in numpy, DIIS where plain iteration fails, and RHF against UHF for H2 |

The 3-D views come from `ferric.viz`, which imports
[py3Dmol](https://pypi.org/project/py3Dmol/) only when a view is drawn:
`viz.show_molecule(mol)`, `viz.show_cube("homo.cube", mol=mol)` and
`viz.show_surface_values(mol, points, values)`.

### Running the bundled examples

The repository has one input file per method under `examples/`, indexed in
[Examples](../reference/examples.md). They refer to molecules under
`testdata/`, which the wheel does not include, so run them from a clone:

```bash
git clone https://github.com/mgoldey/ferric && cd ferric
ferric examples/water-rimp2.toml
ferric examples/water-attmp2.toml   # attenuated MP2, ω = 0.420 Å⁻¹
```

If you built from source rather than installing the wheel, replace `ferric` with
`cargo run --release --bin ferric --`.
