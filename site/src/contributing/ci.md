# Continuous integration

What GitHub Actions runs on a pull request, and how to reproduce it.

## Which workflows run

| Change | Workflow | Time |
|---|---|---|
| Rust, Python, tests, examples, build files | `ci.yml` | 65 minutes to about 2 hours |
| Markdown or `site/` only | `docs-check.yml` | about a minute |
| `book/`, theory indexes, proof scripts | also `book.yml` | minutes |

`ci.yml` always starts when any file outside its `paths-ignore` list changes.
Its long jobs are skipped when every changed file is on the list in
`scripts/ci_changes.py`, which holds files that no build or test reads.

Pull requests from forks run the same jobs with a read-only token and no
secrets. A maintainer approves the first run of a new contributor.

## Reproducing the checks

All of these block a merge:

```bash
cargo fmt --all --check
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --exclude ferric-python --locked
uvx ruff@0.15.8 format --check .
pre-commit run --all-files --show-diff-on-failure
python3 scripts/too_many_arguments_ratchet.py
python3 scripts/thread_count_ratchet.py
python3 scripts/check_testkit_dev_only.py
python3 scripts/check_terf_tests_never_skip.py
python3 scripts/complexity_gate.py          # needs rust-code-analysis-cli
```

`cargo doc` needs Rust 1.101 or newer. Since 1.101 the inner `//!` docs of a
module resolve links in the module itself, and the code uses that form, so
older toolchains fail on it. Building ferric needs only Rust 1.89.

Use the pinned `ruff` version; other releases format differently. `Cargo.toml`
lists the clippy lints that are allowed, with the reason for each.

| Job | What it does |
|---|---|
| `ci-scripts` | Python tests that need no build |
| `fmt`, `pre-commit`, `python-quality` | Formatting, bandit, shellcheck, secret detection |
| `lint` | `check`, clippy, rustdoc, the GPU feature without a toolkit, and compilation for macOS and Windows |
| `complexity gate` | Fails when a function becomes more complex than its recorded value, or a new one has a cognitive complexity above 25 |
| `build-tests`, `test-shard` | The Rust tests, in 8 shards, plus the tiered tests your change can affect |
| `python-wheel`, `python-shard` | The extension, the Python tests and the small examples, in 3 shards |
| `mpi`, `rpa-research`, `malloc-perturb` | MPI build and tests, the research feature, uninitialised-memory checks |
| `ci-complete` | Passes when every other job passed or was skipped on purpose |

The `python-shard` jobs run every input in `examples/methods/` and
`examples/approximations/` and every Python script of `examples/`, and compare
the printed number with `examples/expected.txt`. A new example needs a row
there.

`ruff check`, `ty check` and test coverage are reported and do not block.

Nightly runs add the slow test binaries, coverage, the integration tier and the
committed mutations. Weekly runs add the `validation` tests.

## macOS and Windows

Pull requests compile for macOS and Windows but run no tests there.
`platform-tests.yml` runs them nightly on `main` and for each release.

If your change touches platform code (`cfg(windows)`, `cfg(unix)`,
`cfg(target_os)`, a `build.rs`, the C++ shims, mapped or renamed files, BLAS
threading or native-dependency pins), someone with write access should start
the tests and link the run in the pull request:

```bash
gh workflow run platform-tests.yml --ref BRANCH
```

The run tested something only if its `tested` job is green. The Linux jobs
cannot see clang-cl or libc++ errors, Windows file semantics from Rust, or
arm64 rounding.

## Maintaining CI

- **Stale shard weights:** regenerate them from three recent green runs with
  `scripts/ci-shard-weights.sh <run-id> <run-id> <run-id>`.
- **Stale pytest durations:** regenerate `scripts/ci-pytest-durations.tsv` from
  the `python-tests-*` artifacts with `scripts/ci_pytest_shards.py durations`.
- **Skipping a path:** before adding one to `scripts/ci_changes.py`, check that
  no crate, test, script or action used by the long jobs reads it.
- [CI timing analysis](https://github.com/mgoldey/ferric/blob/main/site/src/reference/ci-timing-analysis.md)
  is a dated record of how the shards were designed.

`git config blame.ignoreRevsFile .git-blame-ignore-revs` hides the two
whole-tree reformatting commits from `git blame`.
