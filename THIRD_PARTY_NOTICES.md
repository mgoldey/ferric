# Third-party notices

ferric's own code is licensed under MIT OR Apache-2.0 (see [LICENSE-MIT](LICENSE-MIT)
and [LICENSE-APACHE](LICENSE-APACHE)). This file lists the third-party code
that ferric compiles in or links against, what each piece does, how each
released wheel includes it, and where its license text is. It describes what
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
