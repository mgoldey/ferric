# Contributing to ferric

Bug reports, wrong numbers, documentation fixes, tests against independent
references and new methods are all welcome.

## The short path

### 1. Pick something

| You want to | Start here |
|---|---|
| Report a crash, a wrong number or a page that misled you | [Open an issue](https://github.com/mgoldey/ferric/issues/new/choose) |
| Ask how to do something | [Discussions](https://github.com/mgoldey/ferric/discussions) |
| Report a security problem | [SECURITY.md](SECURITY.md), not a public issue |
| Fix a typo or an unclear page | A pull request, no issue needed |
| Find a first task | [Open issues](https://github.com/mgoldey/ferric/issues), or a point under [Boundaries not yet met](site/src/reference/design-philosophy.md#boundaries-not-yet-met); say on an issue that you are taking it |
| Add a method, an option or a dependency | Open an issue first, so the design is agreed before you write it |

### 2. Set up

**Documentation, Python scripts and examples** need no Rust build. On Linux or
macOS, with [uv](https://docs.astral.sh/uv/) installed:

```bash
git clone https://github.com/mgoldey/ferric && cd ferric
uv sync --frozen --extra dev --extra build --no-install-project
uv pip install --pre ferric      # the released wheel, to run examples
uv tool install pre-commit && pre-commit install
```

**Rust code on Linux x86_64.** Install the system packages from
[Building from source](https://matthew.thegoldeys.com/ferric/using/installation.html#building-from-source)
and a stable Rust (1.89 or later), then:

```bash
scripts/install-libint.sh        # prebuilt libint2 into ~/.local, seconds
scripts/install-libxc.sh         # builds libxc into ~/.local, about ten minutes
cargo build --release
./target/release/ferric examples/water-rhf.toml
```

The last command ends with `energy     = -74.9631468000 Hartree`. Both install
directories are found without setting a variable.

**Rust code on macOS (arm64).** There is no one-command setup:
`install-libint.sh` is for Linux x86_64 only. Build libint2, OpenBLAS and libxc
into one prefix with the scripts CI uses, as described in
[scripts/wheels/README.md](scripts/wheels/README.md), or work in a Linux x86_64
container. An issue or pull request that shortens this is welcome.

### 3. Run the fast tests

For the crate you changed:

```bash
cargo test -p ferric-scf
```

For Python scripts, the type stub, the book and the CI scripts, with no Rust
build (about five minutes):

```bash
uv run --no-sync python -m pytest -q -p no:cacheprovider scripts/tests \
    crates/ferric-python/tests/test_ci_*.py \
    crates/ferric-python/tests/test_pyi_covers_every_binding.py \
    crates/ferric-python/tests/test_book_build.py \
    crates/ferric-python/tests/test_derivation_registry.py
```

[Building and testing](site/src/contributing/testing.md) covers the Python
bindings, the slower test tiers and mutation checks.

### 4. Open a pull request

1. Fork, branch from `main`, and keep each commit to one logical change.
2. Format: `cargo fmt --all` and `uvx ruff@0.15.8 format .`
3. Lint: `cargo clippy --workspace --all-targets --locked -- -D warnings`
   CI also builds the API docs (`cargo doc`, needs Rust 1.101 or newer; see
   [Continuous integration](site/src/contributing/ci.md)).
4. Open the pull request against `main` and fill in the template.

A maintainer has to approve the workflow run of a first-time contributor, so
CI may not start at once. After that a code change takes 65 minutes to about two hours; a
change to Markdown or `site/` only runs a check of about a minute.
[Continuous integration](site/src/contributing/ci.md) lists the jobs and the
command that reproduces each one.

### 5. What review looks at

- **The number.** Is there a test against something other than ferric, and does
  the test say which method, basis and program the reference comes from?
- **The derivation**, for a new or changed method: see
  [below](#every-method-has-a-derivation-and-a-sympy-proof).
- **The defaults.** An approximation runs only when the user names it.
- **The user's view.** New keys and arguments are documented, and an input that
  cannot be honoured is refused rather than ignored.
- **Shared code.** A second copy of an existing solver, contraction or store is
  sent back.

## Project rules

### Every method has a derivation and a sympy proof

A method is a CLI `method.kind`, a Python `run_*` entry point, or a derivative
of one, such as a gradient, Hessian or response property. Each method ships
with two committed pieces, in the same pull request as the code:

1. **A book section** under `book/src`, written to
   [book/STYLE.md](book/STYLE.md). It runs from the definition of the energy or
   property to the working equations the code contracts, with every step shown.
   It states index ranges, spin blocks, signs and prefactors. It names the
   function that implements each equation as `crate/src/file.rs::item`, and has
   a verified-equation box for each identity the proof checks.
   `python3 scripts/book_build.py --check` must pass. A crate's `theory.md` is
   a generated index (`--write-theory-index`); do not write derivations there.
2. **A sympy proof** in `scripts/<topic>_sympy.py`. It checks the identities the
   code depends on symbolically: prefactors, spin adaptation, signs, derivative
   terms and limits. It also evaluates them on a small case by an independent
   route, such as a finite difference, brute force in a tiny space or a
   reference code. It exits nonzero when any identity fails. Its header records
   at least one mutation that makes it fail.

`testdata/derivations/registry.json` maps the method to both pieces, and
`test_derivation_registry.py` checks the map. `test_derivation_scripts.py` runs
the proofs. A change to a method's working equations updates both pieces.
A method whose equations are in another program that ferric only calls (xTB) goes
under `external` instead, with the program, the binding and the primary papers.
[scripts/fno_mp2_sympy.py](scripts/fno_mp2_sympy.py) is a readable example.

### Numbers and tests

- **Use an independent reference.** Compare with another program, a published
  value or a closed-form result. Two routes inside ferric agreeing with each
  other does not show that either is right.
- **Label every number** with its method, basis, reference program and version,
  and for an interaction energy whether it is counterpoise corrected.
- **Commit the generator.** A reference file comes with the script that made it
  (`scripts/validation/gen_*.py`).
- **Test the exact limit first.** An approximation has a setting at which it
  does nothing. Show that it reproduces the exact result there before measuring
  its error elsewhere.
- **Do not loosen a test** to make a change pass. If a tolerance is wrong, the
  pull request says why and derives the new one.
- **See the test fail.** Break the code on purpose and check that the new test
  catches it, with [`scripts/mutate.py`](site/src/contributing/testing.md#mutation-checks)
  or by hand. Say in the pull request which mutation you ran.

### Behaviour

- Results are exact by default. Density fitting, seminumerical exchange,
  truncation and single precision are chosen by name.
- Memory, system size, core count and device never change the approximation or
  the precision. They may select another algorithm for the same quantity, and
  the run says so.
- Every setting takes effect, is refused, or produces a warning.
- Large allocations are planned and charged to the memory budget before they
  are made.
- Results carry a certificate that names the approximations used.

### Code

Read [ARCHITECTURE.md](ARCHITECTURE.md) before adding an entry point, option or
result type. In addition:

- **Keep functions readable.** CI refuses a function that got more complex, and
  a new one with a cognitive complexity above 25. Cognitive complexity scores how
  hard the control flow is to follow: each branch or loop adds to it, and adds
  more the deeper it is nested. `python3 scripts/complexity_gate.py` runs the
  check; [scripts/README.md](scripts/README.md#correctness-ci-gate-ci-gatesh)
  explains the rules and exemptions.
- **Reuse the shared pieces.** Iterative solvers live in `ferric-solve`, and
  tensor stores and contractions in `ferric-tensors`. A method supplies shapes,
  operators and starting vectors.
- **Expose shared pieces to Python.** A Rust building block that several methods
  use gets a binding in `ferric-python`, so that new methods can be prototyped
  on it. Update `ferric.pyi` in the same commit.
- **Keep the Python API compatible.** Names, order and defaults of `run_*`
  parameters are frozen; adding one is fine.
- **Commit `Cargo.lock`** when you change a dependency. CI builds with `--locked`.

### Licences and derived data

ferric is licensed under MIT or Apache-2.0, at the user's option. As
Apache-2.0 section 5 describes, a contribution you submit is under the same
terms unless you say otherwise.

- Do not copy code from a program with an incompatible licence. Implementing the
  equations of a paper is fine; cite it. Code derived from another project keeps
  that project's licence and notices at the top of the file, as
  `crates/ferric-cc/src/adc3_terms.rs` does, and is listed in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Ask in an issue first.
- Data taken from somewhere else (basis sets, dispersion tables, geometries,
  reference values) needs its source and licence recorded next to it. Bundled
  basis sets are listed in `crates/ferric-core/src/basis/provenance.json`.
- A new linked or vendored library needs an entry in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which lists the licences of
  what ferric links and ships.
- `crates/ferric-d3/src/tables.rs` is generated by
  `crates/ferric-d3/generate_tables.py` from the Fortran sources of
  [simple-dftd3](https://github.com/dftd3/simple-dftd3) (LGPL-3.0-or-later). The
  numbers are the published D3 parameters (*J. Chem. Phys.* **132**, 154104
  (2010); *J. Comput. Chem.* **32**, 1456 (2011)). No simple-dftd3 code is
  copied or linked.

### Writing documentation

Pages under `site/src` and the READMEs state current facts in plain, short
sentences. Every number is traceable to a test, an example or a measured run.
A new configuration key needs a row in `site/src/reference/input.md`; a test
fails without it. [Writing documentation](site/src/contributing/documentation.md)
has the style rules, the local build and how the examples on a page are tested.

## Reference

| Page | Contents |
|---|---|
| [Building and testing](site/src/contributing/testing.md) | Build prefixes, the Python development loop, test tiers, mutation checks |
| [Continuous integration](site/src/contributing/ci.md) | Jobs on a pull request, commands to reproduce them, macOS and Windows |
| [Writing documentation](site/src/contributing/documentation.md) | Style, local build, tested examples |
| [Releasing](site/src/contributing/releasing.md) | Versioning, changelog, release checklist (maintainers) |

By taking part you agree to follow the [code of conduct](CODE_OF_CONDUCT.md).
