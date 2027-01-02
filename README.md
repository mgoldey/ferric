# ferric

[![CI](https://github.com/mgoldey/ferric/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mgoldey/ferric/actions/workflows/ci.yml)
[![Cross-code benchmarks](https://github.com/mgoldey/ferric/actions/workflows/crosscode.yml/badge.svg?branch=main)](https://github.com/mgoldey/ferric/actions/workflows/crosscode.yml)
[![PyPI](https://img.shields.io/pypi/v/ferric?include_prereleases)](https://pypi.org/project/ferric/)
[![Docs](https://github.com/mgoldey/ferric/actions/workflows/docs.yml/badge.svg?branch=main)](https://matthew.thegoldeys.com/ferric/)

A quantum chemistry engine written in Rust, with Python bindings and a
TOML-driven command line. libint2 supplies the integrals and libxc the
functionals.

**Documentation: <https://matthew.thegoldeys.com/ferric/>**

ferric is the bottom layer of a three-repository stack: ferric computes,
[smeltery](https://github.com/mgoldey/smeltery) runs a tiered drug-screening
funnel on it, and [attestation](https://github.com/mgoldey/attestation) checks
what was run. ferric imports neither. See the [stack overview](docs/stack.md).

[Design philosophy](site/src/reference/design-philosophy.md) explains how this
repository is organised and where a new piece belongs.

## Install

```bash
pip install ferric      # Linux x86_64, macOS arm64, Windows x86_64; CPython 3.11–3.13
```

The wheel needs no compiler. The x86_64 wheels need a CPU with AVX2 and FMA
(Intel Haswell / AMD Zen or later). Linux aarch64 and macOS x86_64 have no
wheel; there, or to change ferric itself or use MPI, build from source.
Starting with 0.1.0rc8, each
[GitHub release](https://github.com/mgoldey/ferric/releases) also carries a
large-libint wheel (l = 7 shells, analytic 3- and 2-centre second derivatives,
G12/F12 integrals). [Installation](https://matthew.thegoldeys.com/ferric/using/installation.html)
covers the platforms, the sdist's build requirements and which wheel to pick.

## A first calculation

<!-- doctest -->
```python
import ferric

water = ferric.Molecule.from_xyz_string(
    """3
water
O   0.000000   0.000000   0.117790
H   0.000000   0.755453  -0.471161
H   0.000000  -0.755453  -0.471161
""",
    0,
    1,
)  # charge, multiplicity

rhf = ferric.run_rhf(water, ferric.BasisSet.bundled("sto-3g"))
print(rhf.converged, f"{rhf.energy:.10f}")  # True -74.9631468000
```

The same calculation from the command line (`ferric` is installed with the
wheel):

```toml
# water-rhf.toml
[molecule]
xyz = "water.xyz"

[basis]
name = "sto-3g"

[method]
kind = "rhf"
```

```bash
printf '3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n' > water.xyz
ferric water-rhf.toml
```

**New to this? [Start here](https://matthew.thegoldeys.com/ferric/learn.html):**
short notebooks that each answer one question about a molecule, such as how
strong a hydrogen bond is, with the numbers and plots already on the page.

For a radical or a triplet, set the multiplicity and call `run_uhf`, `run_rohf`,
`run_uks` or `run_roks`; `run_rhf` and `run_dft` refuse unpaired electrons.
`run_rimp2`, `run_ccsd` and `run_ccsd_t` take both.

Continue with [Your first calculation](https://matthew.thegoldeys.com/ferric/using/quickstart.html)
and the [Sharp bits](https://matthew.thegoldeys.com/ferric/using/sharp-bits.html).

The derivations behind the methods, and how the code computes them, are in the
[theory book](https://matthew.thegoldeys.com/ferric/book/index.html).

## How it compares to PySCF

The same nine jobs in both codes, def2-SVP, with every setting that moves an
energy matched: exact J and K, one shared unpruned 75x302 Becke grid for PBE0,
and a four-centre RHF reference with the def2-SVP RI set for RI-MP2, all
electrons correlated.

| System | Method | abs dE vs PySCF (uHa) | ferric (s) | PySCF 2.15.1 (s) |
|:---|:---|---:|---:|---:|
| H2O | RHF | 0.0000 | 0.04 | 0.05 |
| H2O | PBE0 | 0.0001 | 0.37 | 1.65 |
| H2O | RI-MP2 | 0.0004 | 0.07 | 0.06 |
| (H2O)2 | RHF | 0.0000 | 0.09 | 0.07 |
| (H2O)2 | PBE0 | 0.0001 | 0.96 | 3.82 |
| (H2O)2 | RI-MP2 | 0.0005 | 0.15 | 0.17 |
| Benzene | RHF | 0.0000 | 1.13 | 3.09 |
| Benzene | PBE0 | 0.0001 | 4.38 | 12.51 |
| Benzene | RI-MP2 | 0.0020 | 1.14 | 3.13 |

Wall time is the median of 3 runs on a 4-core Xeon at 2.1 GHz, each code on
all 4 cores in its own process (2026-12-19). A nightly workflow runs the same
nine jobs in ferric, PySCF, Psi4 and NWChem, and fails if any of them drifts
from ferric by more than 1 uHa (RHF), 15 uHa (PBE0) or 5 uHa (RI-MP2).
Settings and how to run it:
[benchmarks/crosscode](benchmarks/crosscode/README.md#energy-parity).

Analytic gradients (RHF, UHF, PBE0 and RI-MP2 on def2-SVP, among others) are
checked against central finite differences of their own energies to
1e-6 Ha/Bohr in `crates/ferric-python/tests/test_python_gradients.py`; they
agree to 1.6e-7. How the exchange builders scale with system size:
[benchmarks/water-chain-scaling](benchmarks/water-chain-scaling/README.md).

## What it does

| Family | Examples | Page |
|---|---|---|
| SCF and DFT | RHF/UHF/ROHF, RKS/UKS/ROKS via libxc (LDA to meta-GGA, range-separated hybrids, VV10, D3(BJ)), analytic gradients, optimization, frequencies (analytic Hessian for RHF/UHF/ROHF and RKS/UKS LDA/GGA; finite differences otherwise), transition states and IRC, PCM/COSMO solvation | [SCF and DFT](https://matthew.thegoldeys.com/ferric/methods/scf.html) |
| MP2 family | RI-MP2, attenuated MP2, SCS-MP2 and SCS-MP2(2terfc), OO-MP2, Laplace and SOS-MP2, MP3, local MP2, MP2-V | [The MP2 family](https://matthew.thegoldeys.com/ferric/methods/mp2.html) |
| Coupled cluster | CC2, CCD, CCSD, CCSD(T), LinLCCD, double hybrids | [Coupled cluster](https://matthew.thegoldeys.com/ferric/methods/cc.html) |
| Multireference | CAS-CI, CASSCF, SC-NEVPT2 | [CAS-CI and CASSCF](https://matthew.thegoldeys.com/ferric/methods/ci.html) |
| RPA, GW and response | direct RPA and RPAx, GW (G0W0, COHSEX, evGW), polarizabilities and C6 | [RPA and GW](https://matthew.thegoldeys.com/ferric/methods/rpa-gw.html) |
| Excited states | TDDFT and TDA, BSE-TDA; ADC(2), ADC(3) and EOM-CCSD for closed-shell singlets | [TDDFT and BSE](https://matthew.thegoldeys.com/ferric/methods/rpa-gw.html), [ADC and EOM-CCSD](https://matthew.thegoldeys.com/ferric/methods/cc.html) |
| Periodic systems | Gamma-point and k-point HF, KS-DFT, MP2 and direct RPA in three dimensions; analytic forces and stress for HF and KS-DFT | [Periodic systems](https://matthew.thegoldeys.com/ferric/methods/pbc.html) |
| Constrained DFT | charge/spin constraints, electron-transfer couplings | [Constrained DFT](https://matthew.thegoldeys.com/ferric/methods/cdft.html) |
| Embedding | QM/MM with link atoms, smeared and polarizable charges | [QM/MM](https://matthew.thegoldeys.com/ferric/using/qmmm.html) |

Which of these run from the CLI, which are Python-only, and which support open
shells or gradients is tabulated in
[Capabilities and validation](https://matthew.thegoldeys.com/ferric/reference/validation.html).

> **Implemented ≠ validated.** Working code is not a checked number. Each
> capability is graded (Proven / Smoke / Spike) against independent references
> on the same page. Before relying on a result, read
> [How far can I trust a result?](https://matthew.thegoldeys.com/ferric/reference/what-is-checked.html).

## Use it from Avogadro

The [`avogadro-ferric`](plugins/avogadro-ferric/) plugin runs ferric from
inside [Avogadro 2](https://avogadro.cc) (2.1.0 or later, on the platforms with a wheel): QM
energies and gradients for Avogadro's optimizer, Löwdin, Hirshfeld and CHELPG
charges with the QM electrostatic potential, single points, geometry
optimization, animated frequencies, molecular orbitals, and a ferric input
generator. See the
[Avogadro plugin](https://matthew.thegoldeys.com/ferric/using/avogadro.html)
page.

## Speed against NWChem, Psi4 and PySCF

Exact-integral PBE0 (no density fitting) against NWChem 7.2.2, on linear
water chains with def2-SVP, ferric with `k_builder = "link"`. Whole-process
wall time in seconds, 4 threads per code, runs one at a time and alternating
between the codes on the same 4-core Intel Xeon (2.30 GHz) VM with 15 GB of
RAM, median of 3 runs:

| Water chain | Basis functions | ferric | NWChem |
|---|---:|---:|---:|
| (H2O)16, 48 atoms | 384 | 13.2 | 16.2 |
| (H2O)32, 96 atoms | 768 | 57.3 | 61.4 |

ferric was faster in every run: 12.8 to 15.5 s against 16.0 to 20.0 s at
48 atoms, and 55.3 to 58.1 s against 60.9 to 61.4 s at 96 atoms. Timings of
the same inputs moved by several seconds between VMs of this class, so
compare the two codes on one machine.

The setup behind these numbers:

- **ferric:** built from source with the one-pass LinK J/K build, the exact
  J/K fold and the DF-guess cost check (#812, #816 and #819). Its input
  sets only what the comparison needs (density fitting off with
  `df_j_aux = ""` and `df_k_aux = ""`, the grid and the thresholds below);
  everything else is default. The build measured ran LinK without being
  asked; a current one needs `k_builder = "link"` to run these timings, and
  its default, the direct builder, has not been timed against NWChem in this
  setup. At 48 atoms it runs the density-fitted pre-stage and 5 exact
  iterations, at 96 atoms it skipped the pre-stage and ran 12
  (a current build needs `df_guess = false` for that). Schwarz threshold
  1e-12.
- **NWChem:** Ubuntu 24.04's package linked to Ubuntu's OpenBLAS, 4 MPI
  ranks with 1 thread each, `direct`. It sets its Schwarz threshold to 1e-9
  from the energy target and stops after 10 iterations.
- **Both:** a flat 75 × 302 grid (NWChem `grid lebedev 75 11`), energy
  convergence 1e-8, density 1e-7. The final energies differ by 31 µHa at
  96 atoms, which is the grid difference described in the benchmark notes.

With density-fitted J and K, ferric 0.1.0rc15 took 12.1 s at 48 atoms against
47.5 s for Psi4 1.3.2 and 71.9 s for PySCF 2.15.1, and RI-MP2 took 9.9 s
against 27.3 s and 34.4 s. NWChem has no density-fitted exchange to compare.
The inputs for every code (the NWChem comparison included), the scripts
that run and tabulate them, the measured results and the caveats are in
[benchmarks/crosscode](benchmarks/crosscode/README.md).

## Integrations and Python workflows

The wheel includes adapters for common Python tools. Each optional dependency
is an extra (`pip install "ferric[ase]"`, `"ferric[rdkit]"`,
`"ferric[qcschema]"`) or a plain `pip install` of that package. The methods
that use the terf or terfc operator need their interpolation tables:
`pip install "ferric[terf]"`.

- **ASE:** `ferric.ase.FerricCalculator` returns energies, forces and, for 3-D
  periodic cells, stress from ferric's analytic derivatives, so ASE's
  optimizers, NEB and MD run on ferric forces. See
  [ASE](https://matthew.thegoldeys.com/ferric/using/ase.html).
- **RDKit:** `ferric.rdkit` converts between `rdkit.Chem.Mol` and
  `ferric.Molecule`; `from_smiles` adds hydrogens and embeds one ETKDG + MMFF
  conformer.
- **QCSchema:** `ferric.qcschema.run` takes a MolSSI `AtomicInput` dict and
  returns an `AtomicResult` (or `FailedOperation`) dict. See
  [QCSchema](https://matthew.thegoldeys.com/ferric/using/qcschema.html).
- **MLIP training data:** `ferric.mlip.write_extxyz` and `write_asedb` write
  energies and forces (eV, eV/Angstrom) from QCSchema gradient results or ASE
  atoms, and stress (eV/Angstrom^3) for periodic cells. See [MLIP export](https://matthew.thegoldeys.com/ferric/using/mlip.html).
- **QM/MM parameters:** `ferric.openmm` reads AMBER-form parameters from an
  OpenMM force field for ferric's MM layer. See
  [QM/MM](https://matthew.thegoldeys.com/ferric/using/qmmm.html).
- **Files for other codes:** `ferric.molden` and `ferric.fcidump` write Molden
  and FCIDUMP files. See [Export](https://matthew.thegoldeys.com/ferric/using/export.html).
- **Jupyter:** [Learn with notebooks](https://matthew.thegoldeys.com/ferric/learn.html)
  lists the notebooks in [`examples/notebooks/`](examples/notebooks/) by the
  question each answers, with a Colab link for each.
- **Coming from PySCF:** [For PySCF users](https://matthew.thegoldeys.com/ferric/using/pyscf-users.html)
  maps the common calls.
- **Agents:** ferric has no MCP server of its own. smeltery ships one
  (`smeltery[mcp]`), and [ferric for agents](https://matthew.thegoldeys.com/ferric/using/agents.html)
  is the routing page for an agent driving ferric directly.
- **Rust:** [`crates/ferric`](crates/ferric/) is a facade crate that re-exports
  the public Rust API. It is not on crates.io, where the name `ferric` belongs
  to an unrelated project, so `cargo add ferric` installs the wrong crate. Use
  a git dependency (`ferric = { git = "https://github.com/mgoldey/ferric" }`)
  and install libint2, libxc and OpenBLAS as for a
  [source build](#building-from-source-and-contributing).

## Hardware, BLAS and threads

**CPU and GPU.** The PyPI wheels are CPU-only: `ferric.gpu_status()` reports
`compiled: False`. The CUDA backend is a source build
(`cargo build --release -p ferric-cli --features ferric-cli/gpu`), off by
default even when built in, and covers dense contractions in the
coupled-cluster and MP2-family drivers and the closed-shell RI-MP2 energy. See
[GPU (CUDA)](https://matthew.thegoldeys.com/ferric/using/installation.html#gpu-cuda).

**BLAS.** Every wheel bundles OpenBLAS as a shared library, including on macOS
(not Apple Accelerate) and Windows (not MKL). Which libraries each wheel
contains, and how they are linked, is in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**Threads.** rayon owns ferric's parallelism. ferric runs OpenBLAS at one
thread inside parallel regions and widens it only in serial sections, so leave
`OPENBLAS_NUM_THREADS` unset (setting it to 1 changes nothing) and set
`RAYON_NUM_THREADS`, usually to the physical core count. Setting
`OPENBLAS_NUM_THREADS` above 1 oversubscribes the cores: benzene RI-JK RHF took
31 s at 1 and did not finish in 1800 s at 12. For many molecules, run many
processes with `RAYON_NUM_THREADS=1`. Details:
[Sharp bits](https://matthew.thegoldeys.com/ferric/using/sharp-bits.html).

## Basis sets, ECPs and solvation

`ferric.BasisSet.bundled_names()` lists the 64 bundled sets: Pople, Dunning
(with -PP, -F12 and fitting sets), def2 (with RI and universal JK fitting) and
pcseg. Any other basis loads from a
[Basis Set Exchange](https://www.basissetexchange.org) JSON file:

```python
import pathlib, tempfile
import basis_set_exchange as bse  # pip install basis_set_exchange
import ferric

path = pathlib.Path(tempfile.mkdtemp()) / "cc-pvdz.json"
path.write_text(bse.get_basis("cc-pVDZ", elements=["H", "O"], fmt="json"))
basis = ferric.BasisSet.from_bse_json(str(path))
```

The def2 sets carry their effective core potentials for Rb through Rn
(Z = 37 to 86); `basis.ecp_core_electrons(z)` gives the core size. RHF, UHF,
RKS, UKS, ROKS and RI-MP2 energies and gradients with def2 ECPs are checked
against PySCF (and ORCA for HF and RI-MP2) on iodine, rubidium and tin
compounds
([validation](https://matthew.thegoldeys.com/ferric/reference/validation.html)).

Implicit solvation is IEF-PCM: pass `solvent=` a dielectric constant or a
solvent name, for example `ferric.run_dft(mol, basis, functional="pbe0", solvent="water")`.
Its checks against PySCF are on the
[validation page](https://matthew.thegoldeys.com/ferric/reference/validation.html).

## API stability

ferric is pre-1.0. In the Python API, `run_*` parameter names, order and
default values, result attribute names, `certificate()` keys and units
(Angstrom in, Hartree out) change only by addition. A committed snapshot,
checked by `crates/ferric-python/tests/test_api_snapshot.py`, fails any
removal, rename or changed default unless it is a deliberate breaking change.
The Rust crates have no stated stability policy yet. Notable changes are in
[CHANGELOG.md](CHANGELOG.md).

## Why it exists

ferric is organized around **electronic response**: how the density reacts to a
perturbation, the object behind polarizabilities, dielectric screening and
dispersion. Attenuated MP2, PDEP-RPA/GW and constrained DFT are three ways of
getting that object right where standard methods get it wrong. See
[Electronic response](https://matthew.thegoldeys.com/ferric/idea/response.html).

## Building from source and contributing

```bash
git clone https://github.com/mgoldey/ferric && cd ferric
scripts/install-libint.sh ~/.local/libint2-2.13.1   # prebuilt libint2, seconds
export LIBINT2_PREFIX=~/.local/libint2-2.13.1
scripts/install-libxc.sh ~/.local/libxc-7.0.0        # libxc 7.0.0 from source, minutes
cargo build --release
./target/release/ferric examples/water-rhf.toml
cargo test --workspace
```

## Help and contributing

- **Questions:** [GitHub Discussions](https://github.com/mgoldey/ferric/discussions).
- **Bugs and wrong numbers:** [open an issue](https://github.com/mgoldey/ferric/issues/new/choose)
  with the input, `ferric.build_info()` and the result's certificate.
- **Security problems:** [SECURITY.md](https://github.com/mgoldey/ferric/blob/main/SECURITY.md).
- **Changes:** [CONTRIBUTING.md](https://github.com/mgoldey/ferric/blob/main/CONTRIBUTING.md)
  has a setup in a few commands, the fast tests and what review checks.
  [ARCHITECTURE.md](https://github.com/mgoldey/ferric/blob/main/ARCHITECTURE.md)
  has the code conventions.

## Citing

If you use ferric, cite the software (see [CITATION.cff](CITATION.cff)) and the
papers for the methods you ran, listed in
[References and citing](https://matthew.thegoldeys.com/ferric/reference/references.html).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

### Third-party code

`crates/ferric-integrals/shim/libecpint/` vendors [libecpint](https://github.com/robashaw/libecpint)
(MIT, Copyright (c) 2021 Robert A. Shaw); its license is retained at
`crates/ferric-integrals/shim/libecpint/LICENSE`.

`crates/ferric-cc/src/adc3_terms.rs` is derived from
[PySCF](https://github.com/pyscf/pyscf) and is licensed under Apache-2.0 only,
so the `ferric-cc` crate is published under Apache-2.0.

ferric links against external libraries with their own licenses, notably
libint2 (LGPL-3.0), libxc (MPL-2.0), OpenBLAS/LAPACK (BSD), and
optionally xtb (LGPL-3.0), which govern redistribution of binaries built
against them. libint2 is a required dependency, so
distributing a compiled ferric binary means distributing LGPL-linked code, which
carries obligations (relinking, source availability) beyond ferric's own MIT/
Apache-2.0 terms. Building from source for your own use is unaffected.
The PyPI wheels link libint2 statically; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
lists what each wheel contains, how each library is linked, and where its
license text is.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
