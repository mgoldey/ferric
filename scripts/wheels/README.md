# scripts/wheels: macOS arm64 and Windows x86_64 wheels

Used by `.github/workflows/native-deps-macwin.yml` (the native libraries) and
`.github/workflows/wheels-macwin.yml` (the wheels). Both are reusable
workflows. `wheels.yml` calls them for releases and nightly runs (the nightly
builds Windows only, because GitHub often has no macOS runner free). The Linux
wheels are built by `wheels.yml` itself and use only `add_licenses.py` and
`collect-licenses-linux.sh` from here.

| File | Used by | What it does |
|---|---|---|
| `build-libint2.sh` | native-deps | Builds ferric's small libint2 2.7.2 export as a static library (`libint2.a` on macOS, `int2.lib` on Windows) |
| `build-blas-xc.sh` | native-deps | Builds OpenBLAS (0.3.27 on macOS, 0.3.34 on Windows: see native-deps-macwin.yml) (fixed TARGET, C LAPACK, pthreads, `NUM_THREADS=128`) and libxc (native-pins.env: 7.0.0), and copies in the Eigen 3.4 headers |
| `stamp_version.py` | wheels (tags only) | Writes the tag's version into `pyproject.toml` and `crates/ferric-python/Cargo.toml`, then verifies the change with `git diff` (the Linux job does the same in shell) |
| `add_licenses.py` | wheels, wheels.yml (Linux) | Adds the bundled libraries' licence texts to `dist-info/licenses/third-party/` and updates RECORD |
| `collect-licenses-linux.sh` | wheels.yml (Linux) | Fetches those texts for the Linux wheels from the pinned sources (libint2, libxc, OpenBLAS, Eigen, GCC runtime) and this repository (libecpint, Faddeeva), and checks each one |
| `native-pins.env` | native-deps, platform-tests | Source pins: libint2, OpenBLAS (per platform), libxc, Eigen, and the cache version |
| `native-cache-key.sh` | native-deps, platform-tests | The single definition of the native-deps cache keys |
| `smoke.py` | wheels (smoke job) | Checks an installed wheel: the Linux smoke cases, plus energies compared with Linux, each case in its own process |
| `terf_smoke.py` | wheels (smoke jobs) | Checks the `ferric[terf]` extra: a terfc job names the install command without the table package and runs with it |

## The native-deps prefix

There are two artifacts per platform `P` (`macos-arm64`, `windows-x86_64`),
kept for 7 days:

- `native-libint2-P`: libint2 in `include/` and `lib/`, plus `licenses/`.
- `native-blas-xc-P`: OpenBLAS, libxc and Eigen. It has `include/` (with
  `eigen3/`), `lib/` (with `pkgconfig/openblas.pc`), `bin/` (Windows only,
  holding `openblas.dll`) and `licenses/`.

Download both into one directory and use it as one prefix:

```yaml
- uses: actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093 # v4.3.0
  with:
    pattern: native-*-macos-arm64     # or native-*-windows-x86_64
    merge-multiple: true
    path: native
    # From another run, e.g. while this branch's cache is cold:
    # run-id: <run id>
    # github-token: ${{ github.token }}
```

To build ferric against the prefix `P=$GITHUB_WORKSPACE/native`
(`cygpath -m` it on Windows):

```bash
export LIBINT2_PREFIX="$P"                 # libint2 headers + lib, and include/eigen3
export FERRIC_REQUIRE_PATCHED_BOYS=1       # the 2.7.2 boys.h override must apply
export PKG_CONFIG_PATH="$P/lib/pkgconfig"  # openblas.pc, relocatable (${pcfiledir})
export RUSTFLAGS="-L native=$P/lib"        # openblas / xc for every crate's link line
# Windows only, in an MSVC developer environment (ilammy/msvc-dev-cmd):
export PATH="$(dirname "$(which cl)"):/c/Program Files/LLVM/bin:$PATH"
export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER="$(dirname "$(which cl)")/link.exe"
export CC=clang-cl CXX=clang-cl
```

The build also needs these tools on PATH: CMake, Ninja and pkg-config. The
workflows install them with micromamba from conda-forge. Nothing from that
environment is linked into ferric.

To run what you built:

- macOS: `DYLD_LIBRARY_PATH="$P/lib"` (`libopenblas.0.dylib` and
  `libxc.*.dylib` have `@rpath` install names).
- Windows: add `$P/bin` to PATH (for `openblas.dll`). libint2 and libxc are
  static there.

## Caches

Each platform has two `actions/cache` entries, written only by the
native-deps jobs. `native-cache-key.sh <part> <platform>` prints the key:

```
native-macwin-v1-<part>-<P>-<os>-<compiler major>-<source pins>-script<sha256[:16] of build-<part>.sh, CRs stripped>
```

- `<os>` is `macos15-arm64` or `win10.0.26100`.
- `<compiler major>` is `appleclang17` or `clangcl20`.
- Bumping `NATIVE_MACWIN_CACHE_VERSION` in `native-pins.env` drops every entry.

`.github/workflows/platform-tests.yml` restores these same caches. On a miss it
skips its tests and says so.

A run can restore caches from its own ref and from main, not from another
branch's. A pull_request run can see only main's caches. Until a run on main
has saved the current keys, other refs miss.
