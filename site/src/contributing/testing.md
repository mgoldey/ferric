# Building and testing

How to build ferric for development and run its tests. Start with
[CONTRIBUTING.md](https://github.com/mgoldey/ferric/blob/main/CONTRIBUTING.md)
if this is your first change.

## Prerequisites

| Dependency | Version | Source |
|---|---|---|
| Rust | 1.89+ | stable toolchain from [rustup](https://rustup.rs/) |
| libint2 | 2.13.1 | `scripts/install-libint.sh` (prebuilt, Linux x86_64) |
| libxc | 7.0.0 | `scripts/install-libxc.sh` (built from source) |
| OpenBLAS | any with LAPACK | `libopenblas-dev` on Debian and Ubuntu |
| CMake | 3.14+ | builds the vendored libecpint |
| Python | 3.10+ | the bindings and the scripts |

The package list and the steps are in
[Building from source](../using/installation.md#building-from-source). The
installers' default directories, `~/.local/libint2-2.13.1` and
`~/.local/libxc-7.0.0`, are found automatically. For another location:

```bash
export LIBINT2_PREFIX=/path/to/libint2   # holds include/ and lib/
export LIBXC_PREFIX=/path/to/libxc
```

A libxc that was not installed by `scripts/install-libxc.sh` must also be on
`LD_LIBRARY_PATH` at run time.

## Rust tests

```bash
OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf      # one crate
OPENBLAS_NUM_THREADS=1 cargo test --workspace        # everything not ignored
```

Keep `OPENBLAS_NUM_THREADS` at 1. OpenBLAS threads inside rayon workers cause
crashes and slowdowns. `.cargo/config.toml` sets it when your shell does not;
the prefix matters only if your shell exports a larger value.

`make -C examples` runs every example input with a release build, and
`make -C examples small` runs the small ones and checks their energies.

### Tests that are ignored by default

| `#[ignore]` reason | Meaning | When CI runs it |
|---|---|---|
| `tier medium`, `tier slow`, `tier exhaustive` | over 10 s, over 60 s, or a sweep | on a pull request that affects the crate, and nightly |
| `validation: ...` | comparison with a stored external reference, in a `validation_*.rs` file | weekly |
| anything else | needs special conditions, such as a quiet machine | not selected automatically |

To run the tiered tests of one crate, install
[cargo-nextest](https://nexte.st/) and use:

```bash
OPENBLAS_NUM_THREADS=1 cargo nextest run --run-ignored only \
    -E "($(scripts/ci_test_tiers.py filter)) & package(ferric-mp2)"
```

To run one validation file:

```bash
OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-scf --test validation_rsh_omega -- --ignored
```

Mark a new test that takes more than 10 s with the exact tier text given in the
header of `scripts/ci_test_tiers.py`.

### The integration tier

`scripts/integration-tier.sh` runs a fixed list of quick tests that cut across
crates: memory pool, thread-count reproducibility, state selection and one
energy per method family. Run it before opening a pull request that changes a
shared crate. `--list` prints the plan without building.

## Python bindings

Create the environment once, then compile the extension into it:

```bash
uv sync --frozen --extra dev --extra build --no-install-project --inexact
uv run --no-sync maturin develop --release
OPENBLAS_NUM_THREADS=1 uv run --no-sync pytest crates/ferric-python/tests \
    --ignore=crates/ferric-python/tests/test_derivation_scripts.py -q
```

- Keep `--no-sync`. A plain `uv run` may rebuild and reinstall the package.
- Keep `--inexact`. Without it `uv sync` removes the `ferric` you installed.
- Use maturin through `uv run`. A bare `maturin develop` can install into another
  Python.
- `test_derivation_scripts.py` runs every sympy proof and is slow; run it when
  you change a proof, or run that script directly.

`test_api_snapshot.py` compares the `run_*` signatures with a stored snapshot.
After an intended addition, regenerate it with
`FERRIC_UPDATE_API_SNAPSHOT=1` and commit the result.

## Reference values

Reference files live in `testdata/reference/validation/`, each written by a
`scripts/validation/gen_*.py` script that records the program, version and
settings. Most generators need PySCF:

```bash
uv sync --frozen --extra dev --extra reference --no-install-project --inexact
uv run --no-sync python scripts/validation/gen_gw.py
```

## Mutation checks

A test that has never failed may not test anything. `scripts/mutate.py` applies
one change to the source, runs the named test, and restores the file:

```bash
scripts/mutate.py --in-place \
    --test ferric-scf::geom_restart::fd_hessian_resumes_bit_identically \
    --replace crates/ferric-scf/src/geom_restart.rs 'old text' 'new text'
```

A mutant counts as caught only when the named test fails at its own assertion.
A compile error, a panic elsewhere or a timeout does not count. `--scratch DIR`
uses a separate worktree in place of your checkout, and `--record FILE` appends
the outcome as one JSON line.

The reference tests behind the certificate grades have committed mutations in
`testdata/mutations/ledger.json`; `scripts/check_anchor_mutations.py` replays
them nightly.
