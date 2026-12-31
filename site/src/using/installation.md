# Installation

There are two ways in. Most people want the first.

| You want to | Do this | Time |
|---|---|---|
| Run calculations | [Install the prebuilt wheel](#fastest-the-prebuilt-wheel) | about a minute |
| Change ferric's Rust code, or use MPI | [Build from source](#building-from-source) | about 10 minutes, mostly compiling ferric |

## Fastest: the prebuilt wheel

Wheels are built for CPython 3.11–3.13 on Linux x86_64 (`manylinux_2_28`),
macOS arm64 (macOS 11 or later) and Windows x86_64. PyPI releases up to
0.1.0rc11 carry the Linux wheels only; later releases carry all three.
Releases after 0.1.0rc16 carry one stable-ABI wheel per platform
(`ferric-<version>-cp311-abi3-<platform>.whl`), which pip installs on CPython
3.11 and every later version; each release is smoke-tested on 3.11–3.13.
0.1.0rc13 to 0.1.0rc16 carry the same kind of wheel for CPython 3.10 and later
(`cp310-abi3`), and earlier releases one wheel per CPython (`cp3NN-cp3NN`).

| Platform | Wheel | Source build |
|---|---|---|
| Linux x86_64 | yes | yes (the reference platform) |
| macOS arm64 (Apple Silicon) | yes | tested in CI, nightly and before each release (platform-tests) |
| Windows x86_64 | yes | tested in CI, nightly and before each release (platform-tests; clang-cl, not cl.exe) |
| Linux aarch64, macOS x86_64 | no | not tested |

**CPU requirement (x86_64 wheels).** The x86_64 wheels need a CPU with AVX2
and FMA: Intel Haswell (2013) or later, AMD Excavator / Zen or later. On an
older x86-64 CPU they stop with an illegal-instruction error; build from
source against an OpenBLAS built for it. The Linux wheel's OpenBLAS picks one
of two kernel sets when it loads: SkylakeX (AVX-512) on CPUs with AVX-512,
including AMD Zen 4 and later, and Haswell (AVX2) on the rest. Leave
`OPENBLAS_CORETYPE` unset: forcing the Haswell set on an AMD CPU with AVX-512
crashed OpenBLAS's DGEMM on some Zen 4 and Zen 5 CI hosts, and the variable
also reaches NumPy's own OpenBLAS, which crashed there in the same way. The
Windows wheel's OpenBLAS is built for the Haswell set only. The macOS wheel
needs Apple Silicon (OpenBLAS target VORTEX).

libint2 and libxc are statically linked into the extension,
and OpenBLAS ships inside the wheel as a bundled shared library, so nothing
needs compiling. The wheel's libint2 carries second derivatives, so analytic
Hessians work from a plain `pip install`; see
[What the libint2 build carries](#what-the-libint2-build-carries).

```bash
pip install ferric        # or: uv pip install ferric
```

The only releases so far are pre-releases (`0.1.0rc*`). pip and uv both select
them when no final release exists, so the plain command above works. Pin a
version (`ferric==0.1.0rc5`) if you need a reproducible environment.
[Which build am I running](#which-build-am-i-running) shows how to check.

The wheel gives you two things:

- the Python module: `import ferric`
- a `ferric` command on `PATH` that runs TOML input files (the same CLI as
  `cargo run --bin ferric`)

### Check it works

```bash
python -c "import ferric; print(ferric.__file__)"
```

Then run [your first calculation](./quickstart.md). It takes under a second.

### The terf and terfc tables

The attenuated methods that use the terf or terfc operator read interpolation
tables, which are a separate download of about 40 MB:

```bash
pip install "ferric[terf]"
```

The Python module and the pip-installed `ferric` command then find the tables
by themselves. A binary built with cargo does not see the Python package: set
`FERRIC_TERF_TABLE_DIR` to a directory that holds the tables, such as
`terf-tables/` in the git repository. The variable takes precedence over the
package everywhere.

### What the wheel does *not* contain

The wheel holds the compiled library and nothing else. The `examples/` input
files and the `testdata/` molecules live in the
git repository. Pages that use them say so. To have them locally:

```bash
git clone https://github.com/mgoldey/ferric
cd ferric
ferric examples/water-rhf.toml
```

The CLI resolves `[molecule] xyz = "..."` relative to the current directory,
so run example files from the repository root.

### The large-libint wheel (GitHub releases)

Starting with 0.1.0rc8, each [GitHub release](https://github.com/mgoldey/ferric/releases)
also carries a second wheel (one per CPython up to 0.1.0rc12, one `abi3`
wheel for all of them after that). It has the same version and
commit as the PyPI wheel, but it is built against conda-forge's libint2
2.13.1 (the build `scripts/install-libint.sh` installs), which it bundles as a
shared library. Its file name carries the wheel build tag `1largeam`:

```text
ferric-0.1.0rc8-1largeam-cp311-cp311-manylinux_2_28_x86_64.whl   # per CPython, up to 0.1.0rc12
ferric-<version>-1largeam-cp310-abi3-manylinux_2_28_x86_64.whl   # 0.1.0rc13 to 0.1.0rc16
ferric-<version>-1largeam-cp311-abi3-manylinux_2_28_x86_64.whl   # after 0.1.0rc16
```

Compared with the PyPI wheel it adds l = 7 shells, analytic 3- and 2-centre
second derivatives, multipoles above order 2 and G12 (F12) integrals; see
[What the libint2 build carries](#what-the-libint2-build-carries). It does not
extend analytic Hessians: 4-centre second derivatives stop at f functions in
both wheels. RI-J/RI-K Hessians already work with the PyPI wheel, so they are
no reason to switch. Nor is it a strict superset: its one-electron integrals
reach l = 7 / 6 / 3 (energy / 1st / 2nd derivative), while the PyPI wheel's
reach 6 / 6 / 6, so one-electron second derivatives of g, h or i functions
are available only in the PyPI wheel.

Install the PyPI wheel first, so its dependencies are present, then swap in
the file for your Python (or, after 0.1.0rc12, the one `abi3` file) from
the release (check it against the release's
`SHA256SUMS`):

```bash
pip install ferric==0.1.0rc8
pip install --force-reinstall --no-deps \
  https://github.com/mgoldey/ferric/releases/download/v0.1.0rc8/ferric-0.1.0rc8-1largeam-cp311-cp311-manylinux_2_28_x86_64.whl
```

Both wheels are the distribution `ferric` at the same version, so `pip list`
shows no difference and only one can be installed at a time:

- `pip install ferric==0.1.0rc8` then reports "already satisfied" and keeps the
  large wheel.
- `pip install -U ferric` at the next release replaces it with that release's
  PyPI wheel; swap in the large one again from the new release.
- With both files on one `--find-links` index, pip picks the build-tagged
  (large) wheel.

To see which one is loaded:

```bash
python -c "import ferric; i = ferric.build_info(); print(i['libint_version'], i['libint_linkage'], i['libint_max_am'])"
```

The large wheel prints `2.13.1 shared` and `'eri3': [7, 7, 4]`; the PyPI wheel
prints `2.7.2 static` and `'eri3': [6, 6]`. The `libint:` line of
`ferric --version` reports the same limits.

The large wheel contains a libint2 binary (LGPL-3.0-only) built by
conda-forge. Its source is the
[loriab/libint v0.1](https://github.com/loriab/libint/releases/tag/v0.1)
generated tarball, built by the
[conda-forge libint feedstock](https://github.com/conda-forge/libint-feedstock);
each release's notes link both and give the tarball's sha256. The licence
texts ship with the release as `libint2-LICENSE.txt` and
`libint2-COPYING.LESSER.txt`, covered by its `SHA256SUMS`.

## Building from source

Build from source if you are changing ferric, need the MPI build, or are on a
platform without a wheel (only Linux x86_64 is tested; see the table above).
`ferric` links libint2, a C++ integral library;
`scripts/install-libint.sh` installs a prebuilt copy in seconds.

### Prerequisites

- **Rust 1.89+**: install via [rustup](https://rustup.rs/)
- **libint2 2.13.1**: the conda-forge Linux x86-64 build, which includes
  second-derivative integrals; `scripts/install-libint.sh` downloads it (checksum
  pinned) and needs `curl`, `python3`, `zstd` and `patchelf`
- **libxc 7.0.0**: built from source by `scripts/install-libxc.sh` (tarball
  checksum pinned; about ten minutes) and needs `curl`, `cmake` and `patchelf`.
  The distribution `libxc-dev` packages are older (5.x on Ubuntu 22.04) and
  lack the r2SCAN hybrids
- **OpenBLAS**, **LAPACK**, **Eigen3** and **Boost** headers
- **Python 3.11+ and maturin**: optional, for the Python bindings

### Steps (Ubuntu 22.04+)

The apt list matches what CI installs (`.github/workflows/ci.yml`).

```bash
# 1. System dependencies
sudo apt-get install -y build-essential cmake g++ gfortran wget git \
    libeigen3-dev libopenblas-dev liblapack-dev pkg-config \
    libboost-dev patchelf zstd \
    python3-dev python3-pip python3-venv

# 2. Get ferric, install libint2 (seconds) and build libxc (minutes)
git clone https://github.com/mgoldey/ferric
cd ferric
scripts/install-libint.sh ~/.local/libint2-2.13.1
export LIBINT2_PREFIX=~/.local/libint2-2.13.1
scripts/install-libxc.sh ~/.local/libxc-7.0.0
export LIBXC_PREFIX=~/.local/libxc-7.0.0

# 3. Build ferric
cargo build --release

# 4. Check it: seconds, not minutes
./target/release/ferric examples/water-rhf.toml
```

The last line should end with `converged  = true` and
`energy     = -74.9631468000 Hartree`, as shown in the
[first calculation](./quickstart.md).

`LIBXC_PREFIX` is read by `crates/ferric-dft/build.rs`; unset, it defaults to
the installer's `~/.local/libxc-7.0.0` when that exists and otherwise links
whatever `libxc` the linker finds. Like the libint2 script, `install-libxc.sh`
records the library's absolute path in every binary that links it.

`LIBINT2_PREFIX` is read by `crates/ferric-integrals/build.rs`; unset, it
defaults to the installer's `~/.local/libint2-2.13.1` when that exists, and to
`~/.local` otherwise, so the `export` above is optional for the default path. The install script records the library's absolute path
in every binary that links it, so moving or deleting that directory breaks
the build's executables until they are rebuilt. A prefix holding a static
`libint2.a` (a from-source libint2 build) also works, but a library generated
without second derivatives has no analytic Hessians; frequencies then use
finite differences of the analytic gradient.

The workspace has three binaries (`ferric`, `ferric-cli` and `ferric-batch`),
so `cargo run` needs to be told which one: `cargo run --release --bin ferric -- input.toml`.

`ferric-batch [--jobs N] [--threads-per-job N] [--resume] template.toml xyz_dir out_dir` runs the
template once per `.xyz` file in `xyz_dir` (the template's `{XYZ_FILE}` is
replaced by its path), writing `<stem>.toml`, `<stem>.out`, `<stem>.err` and the
run log `<stem>.ferric.jsonl` into `out_dir`. After a crash or power loss, rerun
the same command with `--resume`: an item whose run log ends with a converged
`run_end` record is skipped, and an item that runs again first moves its old
`.out`, `.err` and run log to `<name>.1`, `<name>.2`, ... instead of truncating
them. With `[optimize] resume` or `[frequencies] resume` in the template, a
rerun item also continues its own optimization or Hessian.

Each child gets `max(1, cores / jobs)` rayon threads, where `cores` is the
parent's `RAYON_NUM_THREADS` if set, else the physical core count (6 jobs-worth
on a 6-core, 12-thread box), and always `OPENBLAS_NUM_THREADS=1`. The layout is
printed at start-up. `--threads-per-job N` sets the width directly; it is an
error if `jobs x N` exceeds the core count. More `--jobs` than cores runs one
thread per child and warns.

### Running the test suite

```bash
cargo test --workspace
```

`.cargo/config.toml` sets `OPENBLAS_NUM_THREADS=1` for cargo-invoked
processes only when the variable is unset (its `[env]` entry has no
`force = true`, so an exported value wins); see [Threading](#threading). It also
sets
`FERRIC_BLAS_THREADS=1` (tests run concurrently in one process, and the BLAS
thread count is process-wide) and `RUST_MIN_STACK` to 64 MiB.
The Python binding tests are pytest, not cargo; see
[Building and testing](../contributing/testing.md#python-bindings).

### Debug vs release

- **Debug** (`cargo build`): fast to compile, slow to run. Use it while
  iterating on Rust code. It catches `debug_assert!` violations and integer
  overflow that release builds silently allow.
- **Release** (`cargo build --release`): slow to compile, fast to run. Use it
  for anything you will wait on: real molecules, benchmarks, and any
  RPA/GW/CC job.

### Python bindings from source

```bash
uv sync
uv run maturin develop --release
uv run python -c "import ferric; print(ferric.__file__)"
```

Use `uv run maturin develop`, not a bare `maturin develop`. A bare one can
install into a different interpreter from the one `uv run python` loads, and the
stale build keeps getting imported.

### Building from the sdist

Each release publishes an sdist next to the wheels, so
`pip download ferric==<version> --no-binary :all:` succeeds. The sdist holds
the Rust workspace crates the extension depends on, `Cargo.lock` and the
vendored libecpint. It does not hold libint2, so it is not a
self-contained build: `pip install` from it needs everything in
[Prerequisites](#prerequisites) already present, with `LIBINT2_PREFIX` set to a
libint2 install. The libint2 source is generated and too large to bundle (the
export below is 183 MiB against PyPI's 100 MiB file limit).

Two ways to get a libint2 for an sdist build:

- **Linux x86-64:** `scripts/install-libint.sh` (conda-forge 2.13.1). The
  script is not in the sdist; take it from the repository.
- **Any platform with CMake and Eigen3:** build the export the wheels use,
  `libint-2.7.2-ferric-small-1.tgz` from the
  [`libint-2.7.2-ferric-small-1` release](https://github.com/mgoldey/ferric/releases/tag/libint-2.7.2-ferric-small-1)
  (verify its sha256 against `LIBINT_SHA256` in `.github/workflows/wheels.yml`).
  Configure it with `cmake .. -DCMAKE_INSTALL_PREFIX=$PREFIX
  -DCMAKE_PREFIX_PATH=$PREFIX -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DCMAKE_BUILD_TYPE=Release`, then `make` and `make install`, and set
  `LIBINT2_PREFIX=$PREFIX`. The build takes about 30 minutes. It has the
  wheel's integral classes (see the table below), so F12 methods still need
  the 2.13.1 build. The recipe is tested only as part of the Linux x86-64
  wheel build.

On a platform with no wheel, plain `pip install ferric` falls back to this
sdist and fails at the libint2 step unless those prerequisites are present.
An sdist build carries no git metadata, so
[the build identity](#which-build-am-i-running) reports `commit: "unknown"`.

### What the libint2 build carries

Integral classes, derivative orders and angular-momentum limits are fixed when
libint2's source is *generated*, so no build flag changes them. Highest angular
momentum for energy / 1st / 2nd derivatives (– = not generated):

| Integrals | Source build with `scripts/install-libint.sh` (conda-forge 2.13.1) | PyPI wheel (ferric's libint2 2.7.2 export) | Needed for |
|---|---|---|---|
| 4-centre ERI | 7 / 6 / 3 | 6 / 6 / 3 | SCF, gradients, analytic Hessians |
| One-electron (overlap, kinetic, nuclear) | 7 / 6 / 3 | 6 / 6 / 6 | the same |
| 3- and 2-centre ERI (auxiliary shell) | 7 / 7 / 4 | 6 / 6 / – | RI-MP2, RPA, GW and their gradients |
| G12 geminal | 4 / – / – | – | F12 / geminal integrals |
| Cartesian auxiliary functions (l > 1) | yes | no | fitting sets generated from the orbital basis (`"accd"`, `"acd"`), a Cartesian fitting set of your own |

The 3-centre limit is for the auxiliary shell; libint caps the two orbital
shells of a 3-centre integral at its default limit for that derivative order
(the wheel: l ≤ 6 for energies, l ≤ 4 for first derivatives; 2.13.1: 6 / 6 / 3).

With either build, analytic Hessians cover orbital bases up to f functions; a
basis with g or higher functions uses finite differences of the analytic
gradient. The wheel has no G12 class, so F12 methods need a source build.
`scripts/generate-libint-small.sh` regenerates the wheel's export. The upstream
mpqc4 tarball (libint2 2.7.2) has no second derivatives and no G12 class: built
against it, ferric uses finite-difference Hessians and the G12 tests skip with
an explicit message.

## Which build am I running

```bash
python -c "import ferric; print(ferric.__version__); print(ferric.build_info()); print(ferric.__build__)"
ferric --version
```

The wheel and a conda-forge 2.13.1 build share a version and commit; they
differ in the libint2 limits in the table above, which `ferric --version` (the
`libint:` line) and `ferric.build_info()["libint_max_am"]` report.

`ferric.build_info()` and `ferric --version` report the version, the full git
commit, whether tracked files differed from that commit (`dirty`), the cargo
profile and the libint2 version. `ferric.__build__` is the compact stamp
`{"git_sha": ..., "dirty": ...}`. All of it is fixed when the extension is
compiled, so it describes the loaded `.so` even if that is a symlink into
another checkout.

- A released wheel carries the plain version (`0.1.0`), the tagged commit and
  `dirty: False`. The release build fails rather than ship from a dirty or
  unidentified tree. See [Releasing](../contributing/releasing.md).
- A build from a checkout carries a `.devN` version (`0.1.0.dev0`) and the
  commit it was built from, with `dirty: True` if tracked files had uncommitted
  changes. Untracked files do not count.
- A build with no git metadata (an sdist or source tarball) reports
  `commit: "unknown"`, and `ferric.__build__` is `None`.

## MPI

MPI is a source build only. The wheels workflow publishes no MPI wheel to
PyPI.

```bash
sudo apt-get install -y libopenmpi-dev openmpi-bin libclang-dev
cargo build --release --workspace --features mpi
mpirun -np 2 --bind-to none ./target/release/ferric examples/water-rhf.toml
```

`libclang-dev` is needed by `mpi-sys`'s bindgen step. MPICH and Intel MPI are
not supported: their `libmpi.so.12` ABI differs from OpenMPI 4.x's
`libmpi.so.40`.

### Ranks and threads

Each rank runs a rayon pool. Without `RAYON_NUM_THREADS`, a run with more
than one rank gives each rank `max(1, floor(physical cores / ranks on the
node))` threads: 2 ranks × 3 threads or 3 × 2 on a 6-core node. An explicit
`RAYON_NUM_THREADS` always wins. Keep `OPENBLAS_NUM_THREADS` at 1 (what
ferric sets when it is unset): above 1 every rank threads BLAS inside its
rayon regions.

The serial sections between parallel regions (Fock diagonalization, DIIS,
the orthogonalizer) run BLAS on as many threads as the rank's rayon pool,
and each rank holds OpenBLAS's worker pool to that width, so a plain
`mpirun --bind-to none -np 3 ferric input.toml` runs like one that exports
`RAYON_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1`. `FERRIC_BLAS_THREADS`
sets that width explicitly. When the ranks on a node then run more serial
BLAS threads than it has physical cores, rank 0 prints one warning.

Open MPI binds each rank to one core by default at 2 ranks
(`--bind-to core`), so the threads of a rank would all share that core. Pass
`--bind-to none`, or reserve the cores explicitly with
`--map-by slot:PE=<threads>`:

```bash
mpirun -np 2 --map-by slot:PE=3 ./target/release/ferric input.toml
```

ferric reads each rank's CPU affinity mask. When the mask holds fewer
physical cores than the planned thread count, it caps the threads to the mask
and rank 0 prints one warning naming the fix. With an explicit
`RAYON_NUM_THREADS` larger than the mask it only warns. A single-rank run is
not resized.

`[memory] budget_gb` and `FERRIC_MEM_BUDGET_GB` are per rank. Without either,
the budget auto-detected from available RAM is divided among the ranks on the
node, and the `memory budget:` line says so.

### Output and exit status

- Only rank 0 prints to stdout and writes the JSON run log, MD trajectories
  and `[scf] save_reference` files. The other ranks compute the same result
  and stay quiet on stdout.
- Every rank's stderr is shown, each line prefixed `[rank N] `. The
  `FERRIC_TIMING=1` tables come from rank 0 only.
- `FERRIC_MPI_ALL_RANKS=1` lets every rank print its stdout and timing
  tables, prefixed by rank, for debugging. Files are still written by rank 0
  alone.
- A completed run exits 0. An error, or a panic that ends a rank's run,
  aborts the whole job (`MPI_Abort`) with a non-zero status (101 for a
  panic), so a rank that fails while the others wait in a collective cannot
  hang the job. A panic that ferric catches and recovers from does not.

The `ferric` command installed by the `ferric-mpi` wheel follows the same
rules, with one difference: its rayon pool starts when the Python module is
imported, before ferric knows the rank count, so it is not divided among the
ranks. Set `RAYON_NUM_THREADS` yourself, for example
`mpirun -np 2 --bind-to none -x RAYON_NUM_THREADS=3 ferric input.toml`.

### The CLI is the MPI entry point; the Python API is not

The CLI is SPMD by design: `mpirun -np N ferric input.toml` runs one rank per
process.

`mpirun -np N python script.py` is not supported. The bindings expose no
rank or world-size accessor, so `if rank == 0` cannot be written. Every rank
runs the whole script, prints N times, and races on the same output files.

## GPU (CUDA)

The CUDA backend is a source build only and is off by default even when built in.

```bash
cargo build --release -p ferric-cli --features ferric-cli/gpu
FERRIC_GPU=auto ./target/release/ferric examples/water-ccsd.toml
```

Building needs no CUDA toolkit: the driver and cuBLAS libraries are loaded at run time. Running needs an NVIDIA driver and the CUDA 12 runtime libraries (`libcuda.so.1`, `libcublas.so.12`) on the loader path; without them `mode = "auto"` prints a notice and runs on the CPU, and `mode = "on"` stops the `ferric` binary with the reason. Library and Python callers that set `FERRIC_GPU=on` with no usable device get the same notice and a CPU run, not an error; check `ferric.gpu_status()`. The CUDA 12 libraries support compute capability 5.0 and above; CUDA 13 does not support Pascal (compute capability 6.x), so a Pascal card needs the CUDA 12 libraries.

What runs on the device, under `mode = "auto"` or `"on"`:

- Dense f64 contractions issued through `einsum!` (the coupled-cluster and MP2-family drivers) above a size threshold.
- The closed-shell RI-MP2 energy, with `B_ov` resident on the card: f64 by default (`[precision] mode = "f64"`), or with `[precision] mode = "mixed"` `B_ov` stored as f32 and accumulated in f64 (see the [validation page](../reference/validation.md#mixed-precision-gpu-kernels) for its measured error).
- The unrestricted RI-MP2 energy (open-shell reference, amplitude-free path), with one resident `B_ov` per spin: f64 by default, or with `precision = "mixed"` each spin's `B_ov` stored as f32 and the αα, ββ and αβ blocks accumulated in f64 by the same kernel.
- Mixed applies to the RI-MP2 energy under the Coulomb, erfc and terfc operators, closed-shell or unrestricted (plain RI-MP2, attenuated RI-MP2, SCS-MP2 with two terfc operators, the MP2 half of att-MP2+VV10); the erf operator, composite fitted operators, SR-MP2 in RS-MP2+RPA, OO-MP2 and kappa-regularised runs use the f64 device kernel.
- The density-fitted Coulomb matrix (RI-J): the raw three-index tensor is stored on the card once per geometry (packed lower triangle, f64) and each J build moves only the density weights and the result.
- The density-fitted exchange matrix (DF-K, occupied-orbital path): the dressed three-index tensor is stored on the card once per geometry and each K build moves only the occupied coefficients and the result, in f64.
- The Kohn-Sham exchange-correlation grid (closed- and open-shell, LDA, GGA and meta-GGA), only under `mode = "on"` (or a preset that sets it): `auto` keeps the XC grid on the CPU, because the device path was measured slower than the CPU (see [Measured timings](#measured-timings-gtx-1080) below). With `mode = "on"` the screened per-batch basis-function values are stored on the card once per grid, and each Fock build runs the two per-batch matrix products (density `Φ = D·χ` and potential `V = A·χᵀ`) on the device in f64; naming `xc-vxc` in `mixed_kernels` (with `precision = "mixed"`) forms the potential product from f32 operands with f64 accumulation while the SCF density is still changing (opt-in; it is not in the default mixed set). Grid construction, screening, the libxc functional evaluation, the density reductions and the fixed-order V accumulation stay on the CPU, so the result is reproducible and independent of the thread count. The VV10 nonlocal grid and XC gradients run on the CPU.

RI-J and DF-K run on the CPU when their tensor does not fit the device pool (or, for DF-K, is spilled or recomputed on the host) and under multi-rank MPI; the notice names the reason. When one SCF has both and the pool cannot hold both, DF-K gets the device. These routes, and the block width of the DF-K sum, are decided from `[gpu] memory_gb`, or from 80% of the card's total when it is not set. If other programs have taken memory that the choice needs, the run takes the CPU or a narrower block, warns, and records it in the certificate; the CPU build is always f64. The XC grid runs on the CPU when its basis-function blocks do not fit what is left of the device pool, or after any device error (the notice names the reason; the failed pass is recomputed on the CPU). Integrals, SCF diagonalisation, DIIS and grid construction run on the CPU. Device results are reproducible run to run on one device and agree with the CPU to the accuracy of a different summation order, not bit for bit.

### Measured timings (GTX 1080)

One host and one card: 6-core x86 host, NVIDIA GeForce GTX 1080 (Pascal, compute capability 6.1, 8 GB; 4.21 GB device pool, because other processes held about 3 GB of the card), driver 580.178.04 with the CUDA 12 libraries, release `ferric` binary built from commit c3187b873, `OPENBLAS_NUM_THREADS=1`, `RAYON_NUM_THREADS=6`. These figures are **one run per cell** (2026-11-06), taken while the box was otherwise idle: below 0.5 busy CPU cores and GPU 0 at 0% before each run. They are not medians, and they do not carry over to another card. `wall` is the run log's `run_end.wall_s`; `setup` is the time to the first SCF iteration (integrals, the device uploads, the guess); `loop` is the first to the last SCF iteration.

| Input | `off` (CPU) | `auto` | `on` | `mixed` |
|---|---|---|---|---|
| RHF, RI-J + DF-K, n-octane/def2-TZVP (nbf 356) | 6.52 s (setup 3.07, loop 3.26) | — | 5.95 s (setup 3.68, loop 2.10) | — |
| PBE, RI-J, n-octane/cc-pVDZ (nbf 202) | 2.91 s (loop 1.56) | 2.83 s (loop 1.34): RI-J on the device | 4.83 s (loop 3.00): RI-J and the XC grid on the device | — |
| RI-MP2 on an RI-JK RHF, n-dodecane/cc-pVDZ (nbf 298) | 10.76 s | — | 11.07 s | 10.61 s |

On this card the device saves time in the RI-JK SCF loop (device DF-K and RI-J: 3.26 to 2.10 s), less than that over the whole run because the uploads add about 0.6 s of setup. RI-J alone is within run-to-run noise of the CPU. The XC grid is slower on the device (SCF loop 1.9x the CPU), which is why `auto` leaves it on the CPU. The RI-MP2 runs, f64 or mixed, are within about 4% of the CPU run. Every device run gave the CPU SCF energy to within 6.8e-13 Eh in the same number of iterations; the f64 RI-MP2 total agreed to 6.8e-13 Eh and the mixed one to 5.5e-11 Eh. Starting the device costs about 0.2 s per process (PBE water/cc-pVDZ: 0.37 s on the CPU, 0.60 s with `on`). The very first device run on this box (a freshly built binary) took 16 s of process wall time for that same input, against 0.6 s for every run after it; the cause was not investigated.

The shortest way to use the device is one line in the input, `gpu = "on"` (f64) or `gpu = "mixed"`, or `ferric --gpu mixed input.toml` on the command line (the flag overrides the input file and `FERRIC_GPU_PRESET`). The [`[gpu]` table](../reference/input.md#gpu) in the input reference lists the keys and what each preset turns on.

## Threading

`RAYON_NUM_THREADS` sets ferric's thread count (default: every logical CPU;
the physical core count is usually faster). Parallel regions run OpenBLAS at
one thread unless `OPENBLAS_NUM_THREADS` is set (`cargo` sets it to 1 through
`.cargo/config.toml`, only when it is unset); leave it unset, since rayon ×
BLAS threads above the core count oversubscribes the machine. Serial sections
(the per-iteration Fock diagonalization, other dense linear algebra between
parallel regions) run OpenBLAS at [`[parallel] blas_threads`](../reference/input.md#parallel),
default the smaller of the physical core count and the rayon thread count (at
most MAX_THREADS); set it to 1 for results bit-identical across thread counts. See
[Sharp bits](./sharp-bits.md#two-blas-thread-counts-parallel-regions-and-serial-sections).
For throughput across many independent jobs, prefer many single-threaded
processes over one multi-threaded job.

### Which variable to set

| Setting | What it controls | If unset |
|---|---|---|
| `RAYON_NUM_THREADS` | ferric's parallel loops | every logical CPU; an MPI run with several ranks on a node gives each `floor(physical cores / ranks)` |
| `OMP_NUM_THREADS` | OpenMP loops in libxtb (Python `run_xtb_*`, `xtb` builds only); ferric neither sets nor reads it | the OpenMP runtime's default, usually every CPU |
| `FERRIC_BLAS_THREADS` | BLAS in serial sections | the smaller of the physical core count and the rayon thread count |
| `OPENBLAS_NUM_THREADS` | BLAS inside parallel regions | 1; leave it unset |

`RAYON_NUM_THREADS` and `OMP_NUM_THREADS` are independent, so set both when
one script uses ferric and xTB. On a 6-core node:

```bash
# one job
RAYON_NUM_THREADS=6 ferric input.toml
# MPI ranks x rayon threads: keep the product within the core count
RAYON_NUM_THREADS=3 mpirun -np 2 --map-by slot:PE=3 ferric input.toml
# xTB and ferric in one Python script, set before Python starts
RAYON_NUM_THREADS=6 OMP_NUM_THREADS=6 python script.py
```

When xTB screens molecules in separate processes, divide the cores between
the processes (`OMP_NUM_THREADS=1` for one process per core).
