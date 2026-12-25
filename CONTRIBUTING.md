# Contributing to ferric

## Prerequisites

| Dependency | Version | Notes |
|------------|---------|-------|
| Rust       | 1.75+   | stable toolchain |
| libint2    | 2.13.1  | `scripts/install-libint.sh` (prebuilt conda-forge build with second derivatives); a from-source 2.7+ build also links |
| OpenBLAS   | any     | with LAPACK support (`libopenblas-dev` on Debian/Ubuntu) |
| libxc      | 7.0.0   | `scripts/install-libxc.sh` (source build, pin in `scripts/wheels/native-pins.env`; the same libxc PySCF 2.13 bundles) |
| cmake      | 3.14+   | needed to build the vendored libecpint |
| Python     | 3.10+   | matches `requires-python` in `pyproject.toml`; needed for `uv`, pytest, and the Python bindings |

**Non-standard install locations.** If libint2 is not in
`$HOME/.local/libint2-2.13.1` (the installer's default), `$HOME/.local` or
`/usr/local`, set `LIBINT2_PREFIX` before building. Likewise `LIBXC_PREFIX`
for a libxc outside `$HOME/.local/libxc-7.0.0` (the installer's default); an
install made by `scripts/install-libxc.sh` needs nothing at run time (its
SONAME is its absolute path). A libxc from elsewhere goes on `LIBRARY_PATH`
for linking and on `LD_LIBRARY_PATH` at run time:

```
export LIBINT2_PREFIX=/path/to/libint2   # expects $LIBINT2_PREFIX/include and $LIBINT2_PREFIX/lib
export LIBRARY_PATH=/path/to/libxc/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=/path/to/libxc/lib:$LD_LIBRARY_PATH
```

## Building

```
cargo build --workspace
```

For a release build (required for Python bindings):

```
cargo build --release --workspace
```

## Testing

**Critical:** never run tests with `OPENBLAS_NUM_THREADS` above 1. OpenBLAS
with multiple threads under rayon causes segfaults and non-deterministic
slowdowns. `.cargo/config.toml` sets it to 1 for cargo-invoked processes when it is unset,
and the CLI and `import ferric` pin OpenBLAS to one thread when the variable
is unset, so the explicit prefix below only matters when your shell exports a
larger value (and for the `uv run pytest` line, which is not a cargo process;
there `import ferric` does the pinning).

```bash
# Full Rust test suite
OPENBLAS_NUM_THREADS=1 cargo test --workspace

# Single crate
OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf

# Python bindings (requires a release build of ferric-python)
cargo build --release -p ferric-python
OPENBLAS_NUM_THREADS=1 uv run --no-sync pytest crates/ferric-python/tests/ --ignore=crates/ferric-python/tests/test_derivation_scripts.py -q
```

The `--no-sync` flag matters: a bare `uv run` rebuilds and reinstalls the wheel,
replacing the site-packages symlink with a copied `.so`. To restore it:

```bash
ln -sf "$(pwd)/target/release/libferric.so" \
  .venv/lib/python3.11/site-packages/ferric/ferric.cpython-311-x86_64-linux-gnu.so
```

Adjust the Python version in both paths to match your `.venv`.

To pull in the `dev` extra (numpy, scipy, pytest, ipython, ...) without touching
the compiled extension:

```bash
uv sync --extra dev --no-install-project --inexact
```

`--inexact` matters: `uv sync` otherwise removes packages the lockfile does not
list, and with `--no-install-project` that includes the `ferric` you installed
or symlinked above.

The validation reference generators (`scripts/validation/gen_*.py`) also need
PySCF, which is in the `reference` extra:

```bash
uv sync --extra dev --extra reference --no-install-project --inexact
uv run --no-sync python scripts/validation/gen_gw.py   # for example
```

### The integration tier

`scripts/integration-tier.sh` runs a fixed list of fast cross-cutting tests
(`scripts/integration-tier.txt`): the memory-pool and plane tests, thread-count
bit identity, open-shell state selection, one energy anchor per method family,
the J/K screening anchors, geometry restart and the mutation-ledger sync test.
It names tiered and `validation:` anchors explicitly, so they run even though
`cargo test` skips ignored tests, and it runs binaries that install the
process-wide memory pool with `--test-threads=1`.

- **Run it before you report a branch done**, not only your own targeted tests: a
  change on one branch can turn another branch's pool or anchor test red.
- **Run it after every cherry-pick** onto an integration branch.
- `--list` prints the plan and checks every named test exists, without
  building. On the shared dev box the script takes the box lease itself.

Every entry prints one PASS/FAIL line; an entry with named tests fails if any
name did not run, so a renamed anchor cannot drop out silently.

### Mutation testing a new anchor

Use `scripts/mutate.py` instead of editing and restoring files by hand (a
restore to the wrong path once stacked mutants). It applies one mutant at a
time, either in a scratch worktree (`--scratch DIR`) or in your checkout with
its warm target (`--in-place`, restoring the exact paths and checking
`git diff` afterwards). Only a failure of the named test's own `assert!`
counts as caught; a compile error, a panic elsewhere or a timeout does not.

```bash
scripts/mutate.py --in-place --test ferric-scf::geom_restart::fd_hessian_resumes_bit_identically \
    --replace crates/ferric-scf/src/geom_restart.rs 'old text' 'new text' \
    --record scripts/queue/out/<batch>/mutations.jsonl
```

`--record` appends one JSON line per mutant; cite that line, not prose, in the
test's doc. Run it under `box-lease run` on the dev box.

### The Python development loop

```bash
uv run maturin develop --release   # compile and install the .so into .venv
uv run python scripts/foo.py       # later runs reuse it, no recompile
```

Always use `uv run maturin develop`, not a bare `maturin develop`. Without
`uv run`, maturin targets whatever Python is first on `$PATH` and installs there
instead of into the project `.venv`, and `uv run python` keeps loading the stale
build.

For zero-copy updates, replace the installed `.so` with the symlink above. It
points at **`target/release/libferric.so`**, which a plain `cargo build
--release -p ferric-python` refreshes. Do not symlink to
`target/maturin/libferric.so`: only `maturin develop` writes it, so it goes
stale, and a failed `maturin develop` can leave it truncated to 0 bytes. A later
`uv run maturin develop` replaces the symlink with a copy; re-run `ln -sf` to
restore it.

### Documentation

User documentation is the mdBook under `site/src` (table of contents:
`site/src/SUMMARY.md`), published by `.github/workflows/docs.yml`. Build it
locally with [mdBook 0.4.40](https://github.com/rust-lang/mdBook/releases/tag/v0.4.40),
the version CI pins:

```bash
mdbook serve site
```

`ruff format` also formats Python code blocks inside Markdown, so run
`uvx ruff@0.15.8 format .` after editing a page with Python examples. Every
number on a page should be traceable to a test, an example header or a measured
run; if it is not, leave the cell empty rather than estimating.

The docs are tested, in four places:

| Check | What fails it | Where it runs |
|---|---|---|
| `mdbook build` + `scripts/check_doc_links.py` | a missing page, a link to a page or heading that does not exist | `docs-check.yml`, on every PR touching Markdown |
| `input_reference_documents_exactly_the_accepted_keys` | a config key with no row in `reference/input.md`, or a row for a key the CLI rejects | `ferric-cli` unit tests (`src/config_doc_tests.rs`) |
| `every_toml_block_in_the_docs_parses` | a ```` ```toml ```` block the CLI would reject | same |
| `scripts/check_doc_snippets.py` | a marked Python block that raises, or prints something other than the ```` ```text ```` block the page shows | wheel smoke test (nightly, release tags) and `crates/ferric-python/tests/test_doc_snippets.py` |

`ci.yml` skips docs-only PRs (its `paths-ignore` covers `**/*.md` and
`site/**`), so a PR that edits only `input.md` or a ```` ```toml ```` block
inside a Markdown page runs the two `ferric-cli` tests nightly, not before
merge. (A PR that edits a TOML file under `examples/` does run CI:
`examples/` is not in `paths-ignore`.) Run them yourself when you edit a page:

```bash
OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cli --lib doc_tests
```

Adding a config field therefore means adding its row to
`site/src/reference/input.md`; the test names the missing key. A TOML block that
is deliberately invalid goes after a `<!-- doctest: skip -->` line.

To make a Python block checked, put `<!-- doctest -->` on the line above it.
Marked blocks on a page run in order in one interpreter, like a notebook, in an
empty directory, so they must not need a clone. A ```` ```text ```` block
directly after a marked block (or anywhere below it, marked
`<!-- doctest-output -->`) is its expected output; numbers are compared to
`atol=1e-8` unless the marker says otherwise (`<!-- doctest: atol=1e-6 -->`).
Run the check locally against a release build:

```bash
cargo build --release -p ferric-python
OPENBLAS_NUM_THREADS=1 uv run --no-sync pytest crates/ferric-python/tests/test_doc_snippets.py
```

Contributor-only analysis lives next to the book but outside its table of
contents, for example `site/src/reference/ci-timing-analysis.md` (test sharding
and CI timing).

### Writing documentation

Pages under `site/src` and the READMEs are reference documents. State current facts in declarative present tense; use the
imperative for instructions. Lead with a one-line summary. Keep sentences under
about 25 words and paragraphs under about five sentences; put parameters,
limits and grades in lists or tables. A measured claim gives the value, unit,
system, basis and reference code, with no adjectives.

Change tone, never content: every number, unit, limit, error condition, link
and code block stays. Avoid these patterns (examples are real lines from this
repository):

| Pattern | Before | After |
|---|---|---|
| Intensifiers: genuinely, truly, honestly, actually, really, simply, just, deliberately, crucially | "leaves "the run failed" as the only remaining reading of a genuinely missing record" | "leaves "the run failed" as the only reading of a missing record" |
| House jargon: load-bearing, lane, footgun, the trap, the catch, the real X, bites, fingerprint | "floating-point addition is not associative. The ascending order is load-bearing." | "floating-point addition is not associative, so the sum must run in ascending order." |
| Contrast framing ("not X but Y", "X is NOT Y") | "converge to genuinely different SCF solutions — not a convergence failure but a different basin." | "converge to different SCF solutions, each in its own basin." |
| Em-dash chains and parenthetical asides | "That measurement was unnecessary — **the CI log already contains it**, in every `finished in <N>s`" | "The CI log already records it: every step prints `finished in <N>s`." |
| Revision history and narrative | "I originally called the compile-vs-run split "the load-bearing unknown" and proposed timing `cargo test --no-run` to get it." | Delete; state the current fact. History belongs in git log or the wiki. |
| First person, reader-as-audience voice, signposting | "This is the finding that reframes the work. The fast tier is NOT one monolithic `cargo test`." | "The fast tier is six sequential `cargo test` invocations." |
| Restating | "This is the middle tier of the funnel and skipping it is expensive. GFN2-xTB fixes a bad structure in seconds" | "GFN2-xTB fixes a bad structure in seconds" |
| Emphasis inflation: scattered bold, ALL CAPS, "NOTE:" in prose | "build.rs warns that the fix is NOT applied" | "build.rs warns that the fix is not applied" |
| Hedge stacking (a scope qualifier on every sentence) | "provisional, narrow, at this basis only, see ..." repeated per line | One scope statement per section, or a grade/system/basis column in a table. |
| Duplicate caveats | The `OPENBLAS_NUM_THREADS=1` warning restated on several pages | State it once (see [Testing](#testing)) and link to it. |
| Marketing adjectives: high-performance, blazing, massive, cutting-edge, state-of-the-art, seamless | "a high-performance quantum chemistry engine" | "a quantum chemistry engine"; give a measured number instead. |
| ASCII `--` as a dash in prose | "Step 1b -- relax the pose" | "Step 1b: relax the pose" |

Exceptions that stay:

- "X, not Y" when Y is the likely wrong guess ("`delete-host`, not `keep`").
  Say it once, in a plain sentence, without capitals.
- Dates on measurements and provenance labels such as MEASURED or ESTIMATED.
  They record when and how a number was obtained; they are not revision
  history.
- Bold run-in labels that start a step or paragraph ("**Run it.**"), and
  capitals that are program output (`STABLE`/`UNSTABLE`) or acronyms (TRIM).
- Dated contributor records under `site/src` (for example
  `reference/ci-timing-analysis.md`). They have no current-facts form: keep
  them as dated records, open with a line naming the date and the files that
  take precedence, and write them in the declarative voice without first
  person.

Em-dashes in math ranges and table cells are fine; elsewhere use at most one
dash pair per paragraph and prefer colons and periods. Keep warnings about real
hazards (thread counts, memory), stated once and plainly. "Measured" and
"validated against PySCF to 1e-8 Ha" are provenance, not tone, and stay.

`scripts/check_doc_style.py` counts the listed words, em-dashes and ASCII
`--` dashes per file (report only, exit 0). It skips "just" before a number or
a comparison ("just above") and "note" used as a noun ("a note that"). Each hit is a prompt to reread the sentence; some are
correct in context.

```bash
python3 scripts/check_doc_style.py            # site/src and the READMEs
python3 scripts/check_doc_style.py --verbose site/src/using/python.md
```

## Code quality

Before adding an entry point, option or result type, read
[ARCHITECTURE.md](ARCHITECTURE.md): where defaults live, how frontends lower
user input into method configs, signature and error conventions, and the
Python API compatibility rules.

CI enforces several gates. Some block a PR, some only report; know which is
which.

**Blocking:**

```bash
# Rust: compiles clean, clippy is warning-free, formatting is untouched
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all --check

# Optional CUDA backend (builds with no toolkit; needs a driver only to run):
cargo clippy --workspace --all-targets --features ferric-core/gpu,ferric-tensors/gpu,ferric-cli/gpu,ferric-python/gpu,ferric-benchmarks/gpu,ferric-mp2/gpu,ferric-core/test-seams,ferric-scf/test-seams,ferric-dft/test-seams,ferric-mp2/test-seams -- -D warnings
# The device tests that inject faults or mutants need `--features gpu,test-seams` on their crate, e.g.
# CUDA_VISIBLE_DEVICES=0 cargo test -p ferric-scf --features test-seams --test gpu_dfj_scf
# CUDA_VISIBLE_DEVICES=0 cargo test -p ferric-dft --features test-seams --test gpu_xc
OPENBLAS_NUM_THREADS=1 FERRIC_GPU_TESTS_REQUIRED=1 cargo test -p ferric-core --features gpu --test gpu_probe
OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cli --features gpu --locked --test gpu_section -- --nocapture

# Python: formatting and security
uvx ruff@0.15.8 format --check .
uvx bandit@1.9.4 -ll -q -r . -x terf-tables/generate_interpolation_tables.py

# pre-commit hook set, run over the whole tree (see below)
pre-commit run --all-files --show-diff-on-failure
```

Run the formatters themselves, not just the checkers, before pushing:

```bash
cargo fmt --all
uvx ruff@0.15.8 format .
```

The `ruff` version pinned above matches CI's `python-quality` job. `ruff
format`'s output is not stable across releases, so formatting locally with a
different version can produce a diff that fails CI's `--check`, or pass
locally against a diff CI would reject.

The workspace Cargo.toml allows specific clippy lints that fire on reviewed
numerical code (e.g. `excessive_precision` for verbatim quadrature constants,
`needless_range_loop` for flat-index arithmetic in integral kernels). See the
`[workspace.lints.clippy]` section for the full list and rationale.

**Report-only** (CI runs these and posts the results, but a PR is not blocked
on them):

- `ruff check .` (default rule set): the tree has open findings under it;
  they are tracked as a backlog and not gated.
- `ty check`: type-check debt, not yet gated.
- Rust and `ferric-python` coverage percentages (nightly-only, via
  `schedule`/`workflow_dispatch`): no coverage threshold is set.

**`--locked`.** Every `cargo` invocation in CI passes `--locked`, so a
`Cargo.lock` that has drifted from the manifests fails the build instead of
being silently repaired in-job. If you add
or change a dependency, regenerate the lockfile and commit it alongside the
manifest change:

```bash
cargo build --locked   # or `cargo update -p <crate>`; commit the resulting Cargo.lock diff
```

**pre-commit hooks.** `.pre-commit-config.yaml` runs bandit (medium+
severity), a critical-only subset of ruff (`E9,F63,F7,F82`: syntax errors,
undefined names), shellcheck, detect-secrets, and check-yaml/check-toml.
Install once per clone:

```bash
uv tool install pre-commit
pre-commit install
```

`scripts/install-hooks.sh` also installs this hook automatically if
`pre-commit` is already on your PATH. Either way, CI runs the same hook set
with `pre-commit run --all-files`, so skipping the local install only moves
the failure from your machine to CI, not away from it.

**git blame.** Two commits reformatted the whole tree in one mechanical pass
(`cargo fmt --all`, then `ruff format`) and are listed in
`.git-blame-ignore-revs` so they don't obscure real authorship locally. Opt
in once per clone:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

## Reliability conventions

ferric follows strict experimental protocols for numerical claims. The key
principles:

- **Exactness anchor first.** Every approximation has a trivial limit where it
  does nothing. Write `..._matches_exact_in_the_trivial_limit` before measuring
  anything else.
- **Consistency is not corroboration.** A construction bug is deterministic and
  reproduces across systems. Agreement distinguishes signal from noise, never
  signal from systematic error.
- **A test you have never seen fail is an assumption.** Mutation-test new tests
  against a deliberately broken version.
- **Too clean is a stop condition.** An exact coincidence at every system size
  is a fingerprint of arithmetic, not chemistry.

### Every method has a derivation and a sympy proof

A method is a CLI `method.kind`, a Python `run_*` entry point, or a derivative of
one, such as a gradient, Hessian or response property. Each method ships with
two committed pieces:

1. **A book section** under `book/src`, in `$...$` / `$$...$$` math, written
   to `book/STYLE.md`. It runs from the definition of the energy, or of the
   property, to the working equations the code contracts, with every step
   shown. It states the conventions: index ranges, spin blocks, signs and
   prefactors. It names the function that implements each equation in the
   checked form `crate/src/file.rs::item`, and it carries a verified-equation
   box for each identity the proof checks. `python3 scripts/book_build.py
   --check` must pass. The crate's `theory.md` is a generated index of the
   book (`--write-theory-index`); never write a derivation into it.
2. **A sympy proof** in `scripts/<topic>_sympy.py`. It derives or checks the
   load-bearing identities symbolically: prefactors, spin adaptation, signs,
   derivative terms and limits. It also evaluates them on a small numerical case
   against an independent route, such as a finite difference, brute force in a
   tiny space, or a reference code. It exits nonzero when any identity fails, and
   a test under `crates/ferric-python/tests/` (the pytest runner
   `test_derivation_scripts.py`) runs it. Its header records at least one
   mutation that turns it red.

`testdata/derivations/registry.json` maps the method to both pieces
(`book/src/<page>.md#<label>` and the script); `test_derivation_registry.py`
checks that each exists and that the script has a runner. A new method lands
with both pieces in the same PR. A change to a method's working equations
updates both. The `wiki/` notes are working notes, not the record: a
derivation counts only once it is in a committed book section.

The crate layout and cross-cutting conventions (threading, determinism,
memory, errors) are described in the book's
[Architecture](https://matthew.thegoldeys.com/ferric/reference/architecture.html)
page. Doc comments in the code record the reasoning behind non-obvious
decisions, including optimizations that were tried and rejected.

## Commit and PR guidelines

- Keep commits focused: one logical change per commit.
- Run the full test suite before pushing.
- The repo uses a pre-push hook (`scripts/install-hooks.sh`) that runs the CI
  gate, and (if `pre-commit` is on your PATH) also installs the pre-commit
  hooks described in "Code quality" above. Install it after cloning.

### What CI runs on a pull request

- `ci.yml` runs all its heavy jobs (lint, build, tests, Python suite, MPI) unless **every**
  changed file is on the list in `scripts/ci_changes.py`. The list holds files that no build or test job reads,
  such as the wheel workflows and `benchmarks/crosscode/`. The `changes` job
  prints the decision.
- Pushes to `main`, schedules and manual runs always run all heavy jobs. The
  `slow-tests` job runs on the nightly schedule and `validation` weekly, as before.
- `ci-complete` is the one check that says the run passed. It accepts a skipped
  job only when `changes` asked for the skip.
- To add a path to the list, show that no crate, test, script or action used by
  those jobs reads it. `test_ci_changes.py` checks the Rust sources and `ci.yml`.
- When the run warns "stale shard weights", regenerate them from three recent
  green runs: `scripts/ci-shard-weights.sh <run-id> <run-id> <run-id>`.
- `python-wheel` builds the extension and `python-shard` runs the whole Python
  suite against it, split by test file into 3 shards. A new test file needs no
  registration. The "stale pytest durations" warning means
  `scripts/ci-pytest-durations.tsv` needs regenerating from the
  `python-tests-*` artifacts of recent green runs, with
  `scripts/ci_pytest_shards.py durations`.
- The same shards run every input in `examples/methods/` and
  `examples/approximations/` and every Python script of `examples/`, a third
  each, and compare the printed number with `examples/expected.txt`. A new
  example needs a row there.
- `ci-scripts` runs the Python tests that need no build (the stub against the
  bindings, error types, book appendices, CI's own scripts) in a few minutes.

### macOS and Windows

No macOS or Windows test runs on a pull request: GitHub gives an account too few
of those runners. `platform-tests.yml` runs them nightly on `main` (when
something relevant changed) and for every release tag, where `publish` waits for
it. GitHub mails a failed nightly to whoever last changed its cron line.

**If your change touches platform code, start them by hand** and link the run in
the pull request. That means anything under `cfg(windows)`, `cfg(unix)` or
`cfg(target_os)`, a `build.rs`, the C++ shims, files that are mapped, synced or
renamed, BLAS threading, or the native-dependency pins:

```bash
gh workflow run platform-tests.yml --ref BRANCH
```

The run tested something only if its `tested` job is green: without a cached
native-deps build it skips every test and is green all the same.

On Linux, every pull request runs what can stand in for them:

| Check | Catches |
|---|---|
| `scripts/check-other-platforms.sh` (`lint` job) | Rust that does not compile for macOS arm64 or Windows |
| `crates/ferric-integrals/tests/cxx_target_flags.rs` | the wrong C++ flags, runtime or archive names per target |
| `test_ci_portability.py` | `getenv` in the shim, flushing a read-only handle, bash 4 in scripts macOS runs, POSIX signals and ungated `/proc` in Python tests |
| `windows_file_rules` in the Python suite's `conftest.py` | renaming an open or mapped file, `fsync` of a read-only descriptor, from Python |

They cannot see clang-cl or libc++ errors in the C++ shims, a runner image or
OpenBLAS build that is broken on one system, OpenBLAS's Windows threads, other
file errors from Rust, arm64 rounding, or a script that reads UTF-8 text with
the locale's codec.

## Releasing

A release is a `vX.Y.Z` tag (canonical PEP 440: `v0.1.0`, `v0.1.0rc13`); the
wheels workflow stamps the version from it, so there is no version commit.
There is nothing to prepare: no version commit and no changelog entry. After
PyPI accepts the files, the `github-release` job creates the tag's GitHub
release. Its notes are the file list and the libint2 source links
(`scripts/release-check.py notes`) followed by GitHub's generated notes (the
merged PRs since the previous release). If `CHANGELOG.md` happens to hold a
dated `## [X.Y.Z] - YYYY-MM-DD` section for the tag, it opens the notes as a
"Changes" part; a tag without one is not refused.
`crates/ferric-python/tests/test_release_notes.py` pins this.

## Third-party licenses

ferric itself is dual-licensed under MIT OR Apache-2.0. It links against
external C/C++ libraries with their own licenses:

| Library   | License      | Linking   |
|-----------|-------------|-----------|
| libint2   | LGPL-3.0    | static    |
| libxc     | MPL-2.0     | dynamic   |
| OpenBLAS  | BSD-3-Clause| dynamic   |
| libecpint | BSD-3-Clause| static (vendored) |
| xtb       | LGPL-3.0    | dynamic (optional, feature-gated) |

These licenses govern redistribution of compiled binaries. In particular, static
linking of LGPL libraries requires that downstream users can relink against their
own version of the library, or that the combined work is distributed under a
GPL-compatible license. See each library's license for details.

### Derived data (not linked)

`ferric-d3` links against nothing, but its reference tables are DERIVED from an
LGPL-3.0 source, which is a separate obligation from the linking rows above and
is recorded here so it is not missed:

| Source | License | Relationship |
|--------|---------|--------------|
| [simple-dftd3](https://github.com/dftd3/simple-dftd3) | LGPL-3.0-or-later | D3 reference data transcribed into `crates/ferric-d3/src/tables.rs` |

`crates/ferric-d3/src/tables.rs` is generated by
`crates/ferric-d3/generate_tables.py`, which parses simple-dftd3's Fortran
sources and emits Rust. The numerical content (reference C6 coefficients,
reference coordination numbers, r4/r2 expectation values, covalent and vdW
radii) is the D3 parameterisation published by Grimme et al., JCP 132, 154104
(2010) and JCC 32, 1456 (2011); simple-dftd3 is the machine-readable form it
was taken from. No simple-dftd3 CODE is copied or linked, and `ferric-d3` has
no build-time or run-time dependency on it -- the generator is run by hand when
the tables need regenerating, and is not part of the build.
