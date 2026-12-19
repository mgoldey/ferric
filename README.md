# ferric

A quantum chemistry engine written in Rust, with Python bindings and a
TOML-driven command line. libint2 supplies the integrals and libxc the
functionals.

**Documentation: <https://matthew.thegoldeys.com/ferric/>**

ferric is the bottom layer of a three-repository stack with
[smeltery](https://github.com/mgoldey/smeltery) and [attestation](https://github.com/mgoldey/attestation); see the [stack overview](docs/stack.md).

## Install

```bash
pip install ferric      # Linux x86_64, macOS arm64, Windows x86_64; CPython 3.10–3.13
```

The wheel needs no compiler. To change ferric itself or to use MPI, build from
source; see [Installation](https://matthew.thegoldeys.com/ferric/using/installation.html).

| Platform (CPython 3.10–3.13) | Wheel on PyPI | Source build |
|---|---|---|
| Linux x86_64 (`manylinux_2_28`) | yes | yes (the reference platform) |
| macOS arm64, macOS 11+ | yes, after 0.1.0rc11 | tested in CI |
| Windows x86_64 | yes, after 0.1.0rc11 | tested in CI |
| Linux aarch64, macOS x86_64 | no | not tested |

The x86_64 wheels need a CPU with AVX2 and FMA (Intel Haswell / AMD Zen or
later); see [Installation](https://matthew.thegoldeys.com/ferric/using/installation.html).

Each release also publishes an sdist, but it is not a self-contained build:
it compiles only where libint2 (2.13.1 or the 2.7.2 export the wheels use),
OpenBLAS/LAPACK, libxc, Eigen3 and a Rust toolchain are already installed
(`LIBINT2_PREFIX` points at libint2).
`pip install` on a platform without a wheel falls back to the sdist and fails
without them. Details:
[Installation](https://matthew.thegoldeys.com/ferric/using/installation.html#building-from-the-sdist).

Starting with 0.1.0rc8, each [GitHub release](https://github.com/mgoldey/ferric/releases)
also carries a large-libint wheel (per CPython, `ferric-<version>-1largeam-cp3NN-...whl`,
up to 0.1.0rc12; one stable-ABI `...-1largeam-cp310-abi3-...whl` after): the same version and commit,
built against conda-forge's libint2 2.13.1 (l = 7 shells, analytic 3- and
2-centre second derivatives, G12/F12 integrals) instead of the PyPI wheel's
smaller libint2. It is not a strict superset (the PyPI wheel goes higher in
one-electron second derivatives), and RI Hessians do not need it. `ferric.build_info()["libint_max_am"]`
shows which one is loaded. Details:
[Installation](https://matthew.thegoldeys.com/ferric/using/installation.html#the-large-libint-wheel-github-releases).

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
OPENBLAS_NUM_THREADS=1 ferric water-rhf.toml
```

Continue with [Your first calculation](https://matthew.thegoldeys.com/ferric/using/quickstart.html)
and the [Sharp bits](https://matthew.thegoldeys.com/ferric/using/sharp-bits.html).

## How it compares to PySCF

The same nine jobs in both codes, def2-SVP, with every setting that moves an
energy matched: exact J and K, one shared unpruned 75x302 XC grid for PBE0,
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
all 4 cores in its own process. Out of the box ferric's PBE0 density-fits J
and K on a pruned 75x110 grid: benzene then takes 0.72 s, against 7.33 s for
PySCF's default RKS, and the two default energies differ by 394 uHa (351 of
it from ferric's coarser default grid, 40 from the fit). A nightly workflow
fails if a matched row drifts past 1 uHa (RHF), 15 uHa (PBE0) or 5 uHa
(RI-MP2). Settings, machine and the script:
[benchmarks/pyscf-parity](benchmarks/pyscf-parity/README.md).

Analytic gradients (RHF, UHF, PBE0 and RI-MP2 on def2-SVP, among others) are
checked against central finite differences of their own energies to
1e-6 Ha/Bohr in `crates/ferric-python/tests/test_python_gradients.py`; they
agree to 1.6e-7. How the exchange builders scale with system size:
[benchmarks/water-chain-scaling](benchmarks/water-chain-scaling/README.md).

## What it does

| Family | Examples | Page |
|---|---|---|
| SCF and DFT | RHF/UHF/ROHF, RKS/UKS/ROKS via libxc (LDA to meta-GGA, range-separated hybrids, VV10, D3(BJ)), analytic gradients, optimization, frequencies (analytic Hessian for RHF/UHF/ROHF and closed-shell KS LDA/GGA; finite differences otherwise), PCM/COSMO solvation | [SCF and DFT](https://matthew.thegoldeys.com/ferric/methods/scf.html) |
| MP2 family | RI-MP2, attenuated MP2, SCS-MP2 and SCS-MP2(2terfc), OO-MP2, Laplace and SOS-MP2, MP3, local MP2, MP2-V | [The MP2 family](https://matthew.thegoldeys.com/ferric/methods/mp2.html) |
| Coupled cluster | CCD, CCSD, CCSD(T), LinLCCD, double hybrids | [Coupled cluster](https://matthew.thegoldeys.com/ferric/methods/cc.html) |
| Response | PDEP-RPA, GW (G0W0, COHSEX, evGW), BSE-TDA, TDDFT/TDA, polarizabilities and C6 | [RPA and GW](https://matthew.thegoldeys.com/ferric/methods/rpa-gw.html) |
| Constrained DFT | charge/spin constraints, electron-transfer couplings | [Constrained DFT](https://matthew.thegoldeys.com/ferric/methods/cdft.html) |
| Embedding | QM/MM with link atoms, smeared and polarizable charges | [QM/MM](https://matthew.thegoldeys.com/ferric/using/qmmm.html) |

Which of these run from the CLI, which are Python-only, and which support open
shells or gradients is tabulated in
[Capabilities and validation](https://matthew.thegoldeys.com/ferric/reference/validation.html).

> **Implemented ≠ validated.** Working code is not a checked number. Each
> capability is graded (Proven / Smoke / Spike) against independent references
> on the same page. Read it before relying on a result.

## Use it from Avogadro

The [`avogadro-ferric`](plugins/avogadro-ferric/) plugin runs ferric from
inside [Avogadro 2](https://avogadro.cc) (2.1.0 or later, on the platforms with a wheel): QM
energies and gradients for Avogadro's optimizer, Löwdin, Hirshfeld and CHELPG
charges with the QM electrostatic potential, single points, geometry
optimization, animated frequencies, molecular orbitals, and a ferric input
generator. See the
[Avogadro plugin](https://matthew.thegoldeys.com/ferric/using/avogadro.html)
page.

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
OPENBLAS_NUM_THREADS=1 ./target/release/ferric examples/water-rhf.toml
OPENBLAS_NUM_THREADS=1 cargo test --workspace
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development loop, the Python
binding tests and the push gate.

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

ferric links against external libraries with their own licenses, notably
libint2 (LGPL-3.0-or-later), libxc (MPL-2.0), OpenBLAS/LAPACK (BSD), and
optionally xtb (LGPL-3.0), which govern redistribution of binaries built
against them. libint2 is a required dependency, so
distributing a compiled ferric binary means distributing LGPL-linked code, which
carries obligations (relinking, source availability) beyond ferric's own MIT/
Apache-2.0 terms. Building from source for your own use is unaffected.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
