# Releasing

For maintainers. A release is a `vX.Y.Z` tag; everything after the tag is done
by `.github/workflows/wheels.yml`.

## Versions

The tag is a canonical Python version with a `v`: `v0.1.0`, `v0.1.0rc13`. The
workflow writes the version into the build, so no commit changes a version
number. A build from a checkout reports a `.devN` version.

## Changelog

`CHANGELOG.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

- A pull request that changes a result, a default, an input key or the Python
  API adds an entry under `## [Unreleased]`, in the section `Added`, `Changed`,
  `Fixed` or `Removed`. Say what the user will notice.
- Before a release, moving the entries under `## [X.Y.Z] - YYYY-MM-DD` puts them
  at the top of the GitHub release. A release without such a section is
  accepted; its notes are then the file list and GitHub's list of merged pull
  requests.

## Checklist

1. `ci.yml` and the latest nightly `wheels.yml` and `platform-tests.yml` runs on
   `main` are green. The nightly `wheels.yml` run does not build the macOS wheel:
   start one that does with `gh workflow run wheels.yml --ref main`, and wait
   for it to pass.
2. The latest weekly `validation` run is green.
3. `CHANGELOG.md` has a dated section, if you want one in the notes.
4. [Installation](../using/installation.md) names the right platforms and
   Python versions.
5. Tag the commit on `main` and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "ferric X.Y.Z"
   git push origin vX.Y.Z
   ```

6. Watch `wheels.yml`. It builds the wheels and the sdist, runs the smoke tests
   and the macOS and Windows tests, checks the files, uploads to PyPI, and then
   creates the GitHub release.
7. Install the release in a clean environment and check it:

   ```bash
   pip install "ferric==X.Y.Z"
   python -c "import ferric; print(ferric.build_info())"
   ```

A file on PyPI cannot be replaced. If a release is wrong, yank it on PyPI and
tag a new version.

The terfc table package `ferric-terf-tables` has its own version, in
`terf-tables/pyproject.toml`. To release it, run the `terf-tables-publish.yml`
workflow by hand on `main` with `publish` ticked. The `pypi` environment accepts
only `main` and `v*` tags, so a `terf-tables-v*` tag builds the package but its
upload is refused.

## Publishing to crates.io

Nothing publishes to crates.io by itself: the tag workflow releases only the
Python package. The crates are published by hand, by the owner of the names.

### Names

`ferric` and `ferric-core` on crates.io belong to other projects, so the
packages are published as `ferric-qc` and `ferric-qc-*`. In the repository
they keep their `ferric-*` names, which CI, the scripts and
`cargo test -p <crate>` use. `scripts/crates_io_tree.py` writes a copy of the
tracked files with the published names. Library names and binary names do not
change: `ferric-qc-core` is still `use ferric_core`, and `ferric-qc-cli`
installs `ferric`.

Published: every crate under `crates/` except these, which say
`publish = false`, as does the benchmark harness.

| Crate | Why not |
|---|---|
| `ferric-python` | The Python extension module; it is released on PyPI |
| `ferric-xtb` | Only `ferric-python` uses it, and it needs libxtb |
| `ferric-testkit` | Test helpers; only dev-dependencies name it |
| `ferric-benchmarks` | Benchmarks |

A new crate that a published crate depends on must be published too: give it
an entry with a `version` in `[workspace.dependencies]`, `LICENSE-APACHE` and
`LICENSE-MIT` links, and a description. `scripts/tests/test_crates_io_tree.py`
checks the first of these.

### What is permanent

- A published version can never be replaced or published again. `cargo yank`
  stops new projects from choosing it, but the files stay downloadable.
- Treat a name as permanent. crates.io deletes a whole crate only under
  [narrow conditions](https://crates.io/policies).
- A first publish makes the account that ran it the owner of the name.
- Everything in a package is public. Read `cargo package --list` first.

### Before the first release

- Build from a clean commit whose CI is green, with cargo 1.90 or later (for
  `--workspace`) and the native libraries installed.
- Publish a pre-release such as `0.1.0-rc.1` first, so that a mistake does not
  use up `0.1.0`. `cargo add` takes a pre-release only when it is named:
  `cargo add ferric-qc@0.1.0-rc.1`.
- crates.io lets an account create 5 new crates at once and then one every
  10 minutes. The first release has 26 new crates, so it takes about three and
  a half hours, unless the crates.io team has raised the limit
  (help@crates.io).
- Trusted publishing cannot create a crate. The first release needs an API
  token (`cargo login`). After it, each crate can be set to trust a GitHub
  workflow, and the token revoked.

### Commands

```bash
python3 scripts/crates_io_tree.py ../ferric-publish --version 0.1.0-rc.1
cd ../ferric-publish
cargo publish --workspace --dry-run     # builds every package; uploads nothing
cargo publish --workspace               # permanent
```

Leave out `--version` to publish the version in the manifests. The copy is not
a git checkout, so keep a note of the commit it came from.

### Order

`cargo publish --workspace` finds the order itself. Each line below needs only
the lines above it:

1. `ferric-qc-build-info` `ferric-qc-core` `ferric-qc-einsum-spec`
2. `ferric-qc-cuest` `ferric-qc-d3` `ferric-qc-md` `ferric-qc-quadrature` `ferric-qc-tensor-macro`
3. `ferric-qc-mm` `ferric-qc-tensors`
4. `ferric-qc-integrals` `ferric-qc-solve`
5. `ferric-qc-dft` `ferric-qc-pcm`
6. `ferric-qc-scf`
7. `ferric-qc-export` `ferric-qc-mo`
8. `ferric-qc-ci` `ferric-qc-mp2` `ferric-qc-tddft`
9. `ferric-qc-cc` `ferric-qc-rpa`
10. `ferric-qc-gw` `ferric-qc-pbc`
11. `ferric-qc` `ferric-qc-cli`

If a publish stops part of the way (the rate limit, a network error), the
crates already uploaded stay. Do not change the sources; publish the remaining
ones, in the order above:

```bash
cargo publish -p ferric-qc-mm -p ferric-qc-tensors    # and so on
```

### Check the result

In an empty directory on a machine that has only the native libraries:

```bash
cargo new try && cd try
cargo add ferric-qc@0.1.0-rc.1
```

Put the example from the `ferric-qc` API documentation in `src/main.rs` and run
`cargo run --release`. Then look at the crate's page on docs.rs. docs.rs has no
libint2; `ferric-integrals` skips its C++ build there (`DOCS_RS`).
