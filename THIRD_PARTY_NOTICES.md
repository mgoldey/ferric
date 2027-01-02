# Third-party notices

ferric's own code is licensed under MIT OR Apache-2.0 (see [LICENSE-MIT](LICENSE-MIT)
and [LICENSE-APACHE](LICENSE-APACHE)). This file lists the third-party code
that ferric compiles in or links against and the third-party data it ships,
how each released wheel includes them, and where their license texts are. It describes what
ships; it is not legal advice.

## What is Rust and what is not

Almost all of ferric is Rust: the SCF drivers and convergers, the Fock builds
(direct, LinK, RI-J/K, COSX), the XC quadrature grids, the MP2 family, coupled
cluster, RPA, GW, BSE, TDDFT, constrained DFT, PCM, QM/MM, the periodic code,
the assembly of gradients and Hessians from integral derivatives, the geometry
optimizer, the CLI and the PyO3 bindings. Native code enters in these places:

| Component | License | What ferric uses it for | How it enters the build |
|---|---|---|---|
| [libint2](https://github.com/evaleev/libint) | LGPL-3.0 | Gaussian integrals and their derivatives: one-electron, four-centre two-electron, and the two- and three-centre integrals for density fitting | External library, called through ferric's C++ shim (`crates/ferric-integrals/shim/shim.cc`) |
| [libecpint](https://github.com/robashaw/libecpint) | MIT | Effective core potential integrals | Vendored at `crates/ferric-integrals/shim/libecpint/`, compiled and linked statically, called through `ecp_shim.cc` |
| Faddeeva package (inside libecpint) | MIT | The Faddeeva function, for libecpint | Vendored with libecpint, linked statically |
| [libxc](https://libxc.gitlab.io) | MPL-2.0 | Exchange-correlation functional values and derivatives at grid points | External library, linked from `crates/ferric-dft` |
| [OpenBLAS](https://www.openblas.net) | BSD-3-Clause | BLAS and LAPACK | External shared library |
| [Eigen](https://eigen.tuxfamily.org) | MPL-2.0 | Headers that libint2's C++ headers need when the shim compiles | Headers only, at build time |
| [xtb](https://github.com/grimme-lab/xtb) | LGPL-3.0 | GFN-xTB | Optional `ferric-xtb` crate; not in any wheel |

ferric also carries modified libint2 headers (`crates/ferric-integrals/shim/libint2_overrides/`: patched copies of
`boys.h`, and four patches for the optional terf operator). They are derived from libint2 and stay under LGPL-3.0;
see `libint2_overrides/2.7.2/TERF_PATCHES.md`. No wheel on PyPI contains the terf patches.
The LGPL-3.0 and GPL-3.0 texts are next to them, in `libint2_overrides/COPYING.LESSER` and `COPYING`.

The optional GPU backends (CUDA through cuBLAS, and the separate
`ferric-cuest` crate) and the optional MPI build are source-build features.
No wheel on PyPI contains them.

### Rust files derived from other projects

| File | Origin | License |
|---|---|---|
| `crates/ferric-cc/src/adc3_terms.rs` | Generated from `pyscf/adc/radc_ee.py` of [PySCF](https://github.com/pyscf/pyscf) by `scripts/gen_adc3_terms.py` | Apache-2.0 only, not MIT; PySCF's attribution notices are at the top of the file |
| `crates/ferric-d3/src/tables.rs` | The published D3 parameters, read from the sources of [simple-dftd3](https://github.com/dftd3/simple-dftd3) (LGPL-3.0-or-later) by `crates/ferric-d3/generate_tables.py` | Data only; no simple-dftd3 code is copied or linked |
| `crates/ferric-quadrature/src/minimax.rs` | The minimax exponents and weights of Takatsuka, Ten-no and Hackbusch, [J. Chem. Phys. 129, 044112 (2008)](https://doi.org/10.1063/1.2958921), taken from the data of [laplace-minimax](https://github.com/bhelmichparis/laplace-minimax) (LGPL-3.0) | Data only; laplace-minimax is not linked |

## Bundled scientific data

### Basis sets and effective core potentials

The 69 JSON files are in `crates/ferric-core/src/basis/bundled/`. Each build
compiles them into the library, and they are in the `ferric-qc-core` crate and
the sdist. `crates/ferric-core/src/basis/provenance.json` records, per file,
the upstream name, version and elements (`def2-ecp.json` has no record).

66 files come from the [Basis Set Exchange](https://www.basissetexchange.org)
(BSE, package 0.12):

| Family (files) | Source BSE records for its data | Original publications |
|---|---|---|
| STO-3G (1) | Gaussian 09 | Hehre, Stewart and Pople, J. Chem. Phys. 51, 2657 (1969); Hehre, Ditchfield, Stewart and Pople, J. Chem. Phys. 52, 2769 (1970); Pietro and others for heavier elements (1980-1983) |
| 6-31G to 6-31++G** (6) | Gaussian 09 and GAMESS | Ditchfield, Hehre and Pople, J. Chem. Phys. 54, 724 (1971); Hehre, Ditchfield and Pople, J. Chem. Phys. 56, 2257 (1972); Hariharan and Pople, Theor. Chim. Acta 28, 213 (1973); Francl and others, J. Chem. Phys. 77, 3654 (1982); Clark and others, J. Comput. Chem. 4, 294 (1983) (diffuse functions); Rassolov and others, J. Chem. Phys. 109, 1223 (1998) and J. Comput. Chem. 22, 976 (2001) (K-Kr) |
| 6-311G**, 6-311++G** (2) | Original BSE | Krishnan and others, J. Chem. Phys. 72, 650 (1980); McLean and Chandler, J. Chem. Phys. 72, 5639 (1980) |
| cc-pVXZ and aug-cc-pVXZ (6) | ccRepo (J. Grant Hill) | Dunning, J. Chem. Phys. 90, 1007 (1989); Kendall, Dunning and Harrison, J. Chem. Phys. 96, 6796 (1992); Woon and Dunning, J. Chem. Phys. 98, 1358 (1993); Balabanov and Peterson, J. Chem. Phys. 123, 064107 (2005) |
| cc-pVXZ-F12 (3) and -F12-OPTRI (3) | Original BSE | Peterson, Adler and Werner, J. Chem. Phys. 128, 084102 (2008); Yousaf and Peterson, J. Chem. Phys. 129, 184108 (2008) (OPTRI); Hill and Peterson, Phys. Chem. Chem. Phys. 12, 10460 (2010) |
| cc-pVXZ-PP and aug-cc-pVXZ-PP (6), with their ECPs | Original BSE | Peterson, J. Chem. Phys. 119, 11099 (2003); Peterson and others, J. Chem. Phys. 119, 11113 (2003); Peterson and Puzzarini, Theor. Chem. Acc. 114, 283 (2005); Figgen and others, Chem. Phys. 311, 227 (2005) and J. Chem. Phys. 130, 164108 (2009) (pseudopotentials) |
| cc-pVXZ-PP-RIFIT and aug- (6) | Original BSE | Hill and Platts, J. Chem. Phys. 129, 134101 (2008) and J. Chem. Theory Comput. 5, 500 (2009); Hill, J. Chem. Phys. 135, 044105 (2011) |
| cc-pVXZ-RIFIT and aug- (6) | Turbomole 7.3 | Weigend, Köhn and Hättig, J. Chem. Phys. 116, 3175 (2002); Hättig, Phys. Chem. Chem. Phys. 7, 59 (2005) |
| cc-pVTZ-JKFIT, cc-pVQZ-JKFIT (2) | Turbomole 7.3 | Weigend, Phys. Chem. Chem. Phys. 4, 4285 (2002) |
| def2 orbital sets, SVP to QZVPPD (9), with their ECPs | Turbomole 7.3 | Weigend, Furche and Ahlrichs, J. Chem. Phys. 119, 12753 (2003); Weigend and Ahlrichs, Phys. Chem. Chem. Phys. 7, 3297 (2005); Rappoport and Furche, J. Chem. Phys. 133, 134105 (2010) (diffuse sets); Andrae and others, Theor. Chim. Acta 77, 123 (1990) and Peterson and others, J. Chem. Phys. 119, 11113 (2003) among the ECP papers |
| def2 RIFIT sets (9) | Turbomole 7.3 | Weigend and others, Chem. Phys. Lett. 294, 143 (1998); Hättig (2005); Hellweg and others, Theor. Chem. Acc. 117, 587 (2007); Hellweg and Rappoport, Phys. Chem. Chem. Phys. 17, 1010 (2015) |
| def2-universal-JKFIT (1) | Turbomole 7.3 | Weigend, J. Comput. Chem. 29, 167 (2008) |
| def2-ECP, iodine only (1) | Turbomole 7.3 | Peterson and others, J. Chem. Phys. 119, 11113 (2003) |
| pcseg-n and aug-pcseg-n (5) | Frank Jensen | Jensen, J. Chem. Theory Comput. 10, 1074 (2014) |

These rows name the main papers. BSE lists the full set for each element.

ferric's changes to the BSE data:

- 6-311G** and 6-311++G**: the Na-Ar d shells are spherical; BSE marks them
  Cartesian.
- Each -PP file: elements below Z = 29 that BSE's set does not cover are
  filled from the matching all-electron set. Each -PP-RIFIT file does the same
  from the matching RIFIT set.
- `aug-cc-pvdz-rifit.json` and `aug-cc-pvtz-rifit.json`: Li, Na and K are from
  def2-TZVP-RIFIT. In the aug-cc-pVDZ file, Sc-Zn are from aug-cc-pVTZ-RIFIT.
- `def2-ecp.json` keeps iodine only.
- The build keeps the numbers and drops the per-element reference keys.

Terms: the BSE
[repository](https://github.com/MolSSI-BSE/basis_set_exchange) states "This
project is released under the BSD 3-Clause license." Its
[documentation](https://molssi-bse.github.io/basis_set_exchange/) states "The
code is released under the BSD 3-Clause license." Neither states separate terms
for the basis set data. The license text is in
[`crates/ferric-core/basis-set-exchange-LICENSE.txt`](crates/ferric-core/basis-set-exchange-LICENSE.txt).
BSE asks users of its software to cite Pritchard and others,
[J. Chem. Inf. Model. 59, 4814 (2019)](https://doi.org/10.1021/acs.jcim.9b00725).

3 files come from [Psi4](https://github.com/psi4/psi4), because BSE has no
aug-cc-pVXZ-JKFIT: `aug-cc-pv{d,t,q}z-jkfit.json`.

| Item | Detail |
|---|---|
| Immediate source | [`psi4/share/psi4/basis`](https://github.com/psi4/psi4/tree/1ea3b9552909a365ea66cc4a10f4b4ca0e522db3/psi4/share/psi4/basis) at commit `1ea3b955`, converted to JSON by `scripts/import_psi4_jkfit.py` |
| Source named in the Psi4 file | Molpro `weigend_jkfit.libmol`, 11 February 2010 |
| Original publication | Weigend, Phys. Chem. Chem. Phys. 4, 4285 (2002). Ne, Ar and Kr are extrapolated, and the double-zeta set is the triple-zeta set truncated |
| Terms | Psi4's README states "Psi4 is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation, version 3." The basis files state no license of their own. The LGPL-3.0 text is in [`libint2_overrides/COPYING.LESSER`](crates/ferric-integrals/shim/libint2_overrides/COPYING.LESSER) |

### ECP library files vendored with libecpint

`crates/ferric-integrals/shim/libecpint/share/libecpint/` holds LANL2DZ and
Stuttgart/Cologne `ecpNNmdf` ECPs (`raw/`, and `xml/` converted from them).
ferric does not read them: it builds libecpint with file reading off and passes
the ECPs of the basis sets above. They are not in any wheel. They are in the
`ferric-qc-integrals` crate and the sdist.

- `raw/lanl2dz.ecp` says it came from the EMSL Basis Set Exchange. Original
  publications: Hay and Wadt, J. Chem. Phys. 82, 270, 284 and 299 (1985).
- The `raw/ecp*mdf.ecp` files name their publications in their comment lines
  (Dolg, Peterson, Stoll and co-workers) and state no immediate source.
- libecpint's [license](https://github.com/robashaw/libecpint/blob/main/LICENSE)
  is MIT, in `shim/libecpint/LICENSE`. No separate terms are stated for these
  files.

### Other tables

| File | Data | Taken from | Original publication | Terms stated by the source |
|---|---|---|---|---|
| `ferric-quadrature/src/lebedev.rs`, `lebedev/tables.rs` | Lebedev rules; orders 194, 434, 590 and those in `tables.rs` (the other orders are typed from the publication) | Output of PySCF's grid generator | Lebedev and Laikov, Dokl. Math. 59, 477 (1999) | Apache-2.0 (PySCF) |
| `ferric-pcm/src/matrices.rs` | Gaussian widths per Lebedev order | PySCF `solvent.pcm.XI` | J. Chem. Phys. 122, 194110 (2005) | Apache-2.0 |
| `ferric-pcm/src/config.rs` | Solvent refractive indices | PySCF `solvent/_solvent_data.py` | Minnesota Solvent Descriptor Database | Apache-2.0 (PySCF file) |
| `ferric-dft/src/becke.rs` | Bragg-Slater radii, except He, Ne, Ar | PySCF `data.radii.BRAGG` | Slater, J. Chem. Phys. 41, 3199 (1964) | Apache-2.0 |
| `ferric-dft/src/radial.rs` | Radial grid scale factors | PySCF `dft.radi` | Treutler and Ahlrichs, J. Chem. Phys. 102, 346 (1995) | Apache-2.0 |
| `ferric-core/src/elements.rs` | Atomic weights | PySCF `data.elements.MASSES` | Meija and others, Pure Appl. Chem. 88, 265 (2016) | Apache-2.0 |
| `ferric-rpa/src/dispersion/free_atom_ref.rs` | Free-atom van der Waals radii, and the Pd C6 | [libMBD](https://github.com/libmbd/libmbd) `vdw-params.csv` | Tkatchenko and Scheffler, Phys. Rev. Lett. 102, 073005 (2009); Gobre, thesis, TU Berlin (2016) | CC0-1.0 |
| same file | Free-atom polarizabilities and C6 | The publications | Tkatchenko and Scheffler (2009); Gould and Bučko, J. Chem. Theory Comput. 12, 3603 (2016); Jerabek and others, Phys. Rev. A 98, 012508 (2018) (Pd) | No license recorded |
| `ferric-d3/src/params.rs` | D3(BJ) damping parameters | Values equal to those of simple-dftd3 1.6.0 | Grimme, Ehrlich and Goerigk, J. Comput. Chem. 32, 1456 (2011), and the papers named in the file | LGPL-3.0-or-later |
| `ferric-core/src/internal_coords.rs` | Covalent radii | Not recorded | Cordero and others, Dalton Trans. 2832 (2008) | Not recorded |
| `ferric-pcm/src/radii.rs`, `ferric-scf/src/cosmo.rs` | Van der Waals radii | Not recorded | Bondi, J. Phys. Chem. 68, 441 (1964); some entries are marked in the file as common values Bondi did not tabulate | Not recorded |
| `ferric-pcm/src/config.rs` | Solvent dielectric constants | Not recorded | Not recorded | Not recorded |
| `ferric-scf/src/properties.rs` | Slater radii, Z = 1-18 | Not recorded | Slater (1964) | Not recorded |

Method parameters typed in from their papers (the Slater-geminal fit in
`ferric-integrals/src/operator.rs`, attenuation and functional parameters in
`ferric-mp2` and `ferric-dft`) are cited next to their definitions.

These are computed by code in this repository or are standard mathematical
constants, and need no notice: Boys function, Gauss-Legendre, elliptic and
frequency quadratures, Cartesian-to-spherical matrices, and the
`ferric-terf-tables` package (`terf-tables/generate_tables.py`).

Test references and benchmark inputs in `testdata/`, `benchmarks/` and
`crates/*/tests` are not in the published crates (`cargo package`).

## What each wheel contains

Checked on the 0.1.0rc15 release files, downloaded from the
[GitHub release](https://github.com/mgoldey/ferric/releases/tag/v0.1.0rc15)
with checksums matching its `SHA256SUMS`. Linkage was read from the
extension module's dynamic dependencies (ELF `NEEDED` entries, Mach-O load
commands, PE imports) and, for the Linux wheels, from
`ferric.build_info()["libint_linkage"]`.

| Wheel | libint2 | libxc | OpenBLAS | Other bundled libraries |
|---|---|---|---|---|
| Linux x86_64 (PyPI) | 2.7.2, ferric's export, **static** | static | 0.3.27, bundled shared library | libgfortran, libquadmath |
| Linux x86_64 large-libint (GitHub release only, build tag `1largeam`) | 2.13.1 from conda-forge, bundled **shared** library | static | 0.3.27, bundled shared library | libgfortran, libquadmath |
| macOS arm64 (PyPI) | 2.7.2, ferric's export, **static** | bundled shared library (`libxc.15.dylib`) | 0.3.27, bundled shared library | none |
| Windows x86_64 (PyPI) | 2.7.2, ferric's export, **static** | static | 0.3.34, bundled DLL | `msvcp140.dll` |

libecpint and Faddeeva are static in every wheel. `ferric.build_info()`
reports the libint2 version, its angular-momentum limits and whether it is
`"static"` or `"shared"` in the wheel you have installed.

### License texts

- macOS and Windows wheels carry the texts for libint2 (`LICENSE`, `COPYING`,
  `COPYING.LESSER`), libxc, OpenBLAS, Eigen, libecpint and Faddeeva under
  `ferric-<version>.dist-info/licenses/third-party/`.
- Linux wheels built after 0.1.0rc15 carry the same texts in the same place,
  plus the GCC runtime texts for the bundled libgfortran and libquadmath
  (`gcc-COPYING3.txt`, `gcc-COPYING.RUNTIME.txt`,
  `libquadmath-COPYING.LIB.txt`). The large-libint wheel's libint2 texts are
  conda-forge's. The 0.1.0rc15 Linux wheels and earlier carry none.
- Wheels released after 0.1.0rc16 also carry the Basis Set Exchange text
  (`basis-set-exchange-LICENSE.txt`).
- Each GitHub release also attaches the libint2 texts
  (`libint2-LICENSE.txt`, `libint2-COPYING.LESSER.txt`), covered by its
  `SHA256SUMS`.

## libint2 and LGPL-3.0

libint2's license file states that the generated library may be distributed
under the GNU LGPL, version 3. ferric's MIT OR Apache-2.0 license covers
ferric's own code only; a compiled ferric binary also contains or loads
libint2, and libint2's terms apply to that part.

All three PyPI wheels link libint2 **statically**: it is compiled into
`ferric.abi3.so` / `ferric.pyd` and is not a separate library that can be
swapped in place. The Linux large-libint wheel on each GitHub release links
it as a shared library.

To run ferric against a different or modified libint2, build ferric from
source with `LIBINT2_PREFIX` pointing at that libint2. The release's sdist or
the matching git tag is the complete ferric source, and the build links
libint2 as a shared library when the prefix has no static archive
(`lib/libint2.a`; on Windows, when the prefix has `bin/int2.dll`). The Linux
large-libint wheel is built that way. See
[Building from the sdist](https://matthew.thegoldeys.com/ferric/using/installation.html#building-from-the-sdist).

libint2 sources:

- PyPI wheels: ferric's libint2 2.7.2 export, published as
  [`libint-2.7.2-ferric-small-1`](https://github.com/mgoldey/ferric/releases/tag/libint-2.7.2-ferric-small-1).
- Large-libint wheel: conda-forge's libint2 2.13.1, built from the
  [loriab/libint v0.1](https://github.com/loriab/libint/releases/tag/v0.1)
  tarball by the [conda-forge libint feedstock](https://github.com/conda-forge/libint-feedstock).
