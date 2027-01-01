# scripts/ — reference generators, benchmark sweeps, scratch

## Correctness CI gate (`ci-gate.sh`)

`scripts/ci-gate.sh` is the local push gate; hosted CI
(`.github/workflows/ci.yml`) runs the full matrix. The gate runs
`cargo test` on the changed crates and their dependents (the default,
non-`#[ignore]` set: no tiered and no `validation:` test), `cargo clippy` on the changed crates against the
numerical-lint allow-list in root `Cargo.toml`'s `[workspace.lints]` block,
rustfmt, rustdoc, the complexity gate and the argument ratchet. Its fast tier
(`CI_GATE_FAST=1`, set by the pre-push hook) defers the binaries listed by
`scripts/ci-shard-plan.sh slow-names`, the same list CI defers to its nightly
slow-tests job.

**Install it once per checkout** (git hooks aren't tracked/auto-installed):

```
scripts/install-hooks.sh
```

This wires `scripts/ci-gate.sh` as a `pre-push` hook. Git hooks live in the
*common* `.git/hooks` dir, shared across every linked worktree of this repo
(not per-worktree) -- installing once from any worktree covers all of them.
After installing, every `git push` runs the gate first and blocks the push
on a nonzero exit. The hook gates **the worktree the push is made from**
(it resolves `git rev-parse --show-toplevel` at push time and runs that
tree's `scripts/ci-gate.sh`); if that tree has no gate script the push is
blocked rather than silently allowed (`PRE_PUSH_ALLOW_NO_GATE=1` to bypass
once).

**Clippy is scoped to the changed crates** since merge-base with
`origin/main`, not the workspace (`scripts/ci_gate_clippy_scope.py` chooses; the
gate summary prints what it linted, and the `CLIPPY SCOPE` block at the top of
`ci-gate.sh` lists what that drops). Docs- or scripts-only pushes run no clippy.
Anything uncertain, including a change to `Cargo.toml` or `Cargo.lock`, lints the
workspace, as does `CI_GATE_CLIPPY_WORKSPACE=1` or `CI_GATE_TIER=full`. CI still
lints the whole workspace.

**Tests are scoped to the changed crates and every crate that depends on them**
(`scripts/ci_test_scope.py --gate`, the choice CI's tiered tests use). A changed
file outside the crates, such as `testdata/`, selects the crates whose sources
read it. Anything uncertain tests the workspace. The default push (lint tier)
runs no tests at all.

Run it by hand any time without pushing:

```
scripts/ci-gate.sh                        # changed crates and their dependents
CI_GATE_TESTS_WORKSPACE=1 scripts/ci-gate.sh   # every crate's tests
CI_GATE_TIER=full scripts/ci-gate.sh      # tests and clippy on the workspace
```

**Allow-listed clippy lints** (see the Cargo.toml comment block above
`[workspace.lints]` for the full per-lint rationale; the short version --
these are numerical/formatting idioms this codebase already tolerates
elsewhere per its "prod lib is 0-warning except numerical lints" policy, not
guessed): `excessive_precision`, `neg_multiply`, `needless_range_loop`,
`doc_lazy_continuation`, `derivable_impls`,
`field_reassign_with_default`, `redundant_pattern_matching`,
`unnecessary_map_or`, `unnecessary_min_or_max`, `type_complexity`,
`needless_borrows_for_generic_args`, `if_same_then_else`, and the
non-clippy `unused_parens`. This list was derived empirically (ran clippy on
current `main`, categorized every warning that fired) -- not copy-pasted.
Everything else still fails the gate.

**Load awareness / timeouts**: a test either passes or fails regardless of
how busy the box is, so gate correctness itself is load-independent. The
practical risk is the gate script *timing out* under heavy contention
(shared `/tmp/ferric-cargo.lock` with other agents/jobs) and that being
misread as "the gate found nothing" rather than "the box was busy." The
script prints `uptime` load average at start and annotates a timeout exit
with whether load exceeded `nproc/2` at the time. Default per-step timeout
is 30 minutes (`CI_GATE_TIMEOUT_SECS` to override) -- generous for a
warm/incremental build (single-digit minutes per `docs/performance.md`) but
not for a cold/clean build (~29 min) stacked with lock contention. If you
hit a timeout:
  - Retry once the box is quieter (check `uptime`), or
  - Raise `CI_GATE_TIMEOUT_SECS` for one run, or
  - `git push --no-verify` to skip the gate for that push -- only do this
    with an explicit acknowledgment (commit message / PR note / chat to
    whoever reviews) that the gate was bypassed, not silently passed. Never
    treat a `--no-verify` push as equivalent to a green gate.

**Complexity regression check (Step 3)**: alongside tests/clippy, the gate
also runs `complexity_gate.py`, which uses `rust-code-analysis-cli` (install
via `cargo install rust-code-analysis-cli --locked`) to compute per-function
cyclomatic complexity (CC) and maintainability index (MI) across `crates/`
and compare them against a checked-in snapshot (`complexity_baseline.json`).
This is deliberately a **regression tracker, not an absolute threshold** --
this repo already tolerates high-CC numerical kernels that mirror the
underlying physics (`solve_rhf` CC=134, etc. -- see the `too_many_arguments`
ratchet below), so an absolute ceiling would either catch
nothing or immediately fail on already-accepted code. The gate instead fails
only when a function gets *worse* than its baseline by more than a small
noise tolerance, or when a brand-new function appears with complexity far
above the codebase's own historical worst-case. If a regression is a
deliberate, reviewed change (a genuine refactor or an intentionally-grown
function), regenerate the baseline and commit it alongside the change so the
shift is visible in review:

```
python3 scripts/complexity_gate.py --update-baseline
```

The same run checks **cognitive complexity**. Cyclomatic complexity counts the
paths through a function. Cognitive complexity counts the breaks in straight
reading (`if`, `match`, loops, mixed `&&` and `||`) and charges more for one
nested inside another. Three `if`s in a row score 3; three nested `if`s score 6.
A function's score includes its closures. The scores are in
`cognitive_baseline.json`, and:

- a recorded function may rise by at most 3;
- any other function may score at most 25;
- a recorded function that moves passes if it is no worse, and one that is
  renamed passes if its score is the same;
- a new function that has to score more than 25 goes in the file's `"exempt"`
  table as `"<key>": "<reason>"`. The failure message prints the key.

After a deliberate change, rewrite that file alone:

```
python3 scripts/complexity_gate.py --update-cognitive-baseline
```

It refuses to record a new function above 25 that has no exemption.
`--update-baseline` does not touch it. Do not compare these scores with
`clippy::cognitive_complexity`, which measures something else.

This step **soft-skips** (does not fail the gate) if `rust-code-analysis-cli`
isn't installed, or if `CI_GATE_SKIP_COMPLEXITY=1` is set.

## Box lease and the cargo shim (`box-lease`, `cargo-shim`)

`cargo-shim` is the wrapper agents and the gate run as `cargo`: it serializes
heavy cargo work through two slots (`/tmp/ferric-compile.lock`,
`/tmp/ferric-compile.2.lock`), capped at 3 threads each. Anything but a known
trivial subcommand (`metadata`, `fmt`, `--version`...) counts as heavy.

Install or update it with `scripts/install-cargo-shim.sh` (atomic, safe under
running builds), then put `~/.local/share/ferric-cargo-shim` first on `PATH` in your
shell startup files. It carries `box-lease` too. The directory survives a reboot; the
locks in `/tmp` do not need to, since nothing holds them across one. A dead `PATH` entry
falls through to the real cargo with no error, so the pre-push hook and `ci-gate.sh`
reinstall a missing shim, and warn when `cargo` would bypass it or the install differs
from the pushing tree. Nothing refreshes a stale shim for you: after a change to these
scripts merges, re-run the installer. Keep `ferric-cargo-shim`
in the directory name: the shim skips matching `PATH` entries to find the real cargo.

For a timing job, take the lease rather than polling for a quiet box:

```
box-lease run --label lmp2-bench -- python bench.py   # waits for in-flight work, then holds the locks
box-lease exec -- ./target/release/some_test          # a direct binary a lease will wait for
box-lease status                                      # holder, phase, and who holds each lock
box-lease wait                                        # block until free; holds NOTHING afterwards
```

The lease does not own the machine:

| | Waits for a lease | A lease drains it |
|---|---|---|
| cargo through the shim, incl. a whole `cargo test` | yes | yes |
| `flock -o /tmp/ferric-compile.lock CMD` | yes | yes |
| gate steps (timeout not yet started) | yes | yes |
| `box-lease exec CMD` | yes | yes |
| test binary, pytest or python started directly | no | no |
| the gate's soft pytest step (runs outside the lock) | no | no |
| `box-lease wait; CMD` | once, then no | no |
| other sessions, non-cargo load (a bench's own load gate stays) | no | no |

- **Under a lease** cargo passes straight through, and so does `flock` on a heavy
  lock, through `under-lease/flock` on `PATH`. So `flock -o` wrappers and
  `box-lease run -- git push` run rather than wait on themselves. An absolute
  `/usr/bin/flock` on a heavy lock is not caught and hangs. The shim's 3-thread
  defaults still apply unless the job sets them.
- **Pending:** all shim compiles queue from the moment a lease is requested. So the
  wait is bounded: `--wait-secs`, default 1 h, then exit 75 naming the holders with
  the command not run. A stale sccache squatter is cleared as the gate does.
- **Overtaking:** the lease holds no compile lock while waiting (holding one
  deadlocks against nested wrappers), so a blocking `flock -o` or a queued gate can
  overtake it. The wait bound is what limits this.
- **Ending:** INT/TERM/HUP go to the job's process group and the lease is held until
  the group is gone. `--max-hold` warns and never kills. `kill -9` of the wrapper
  frees the locks and orphans the job.

To wait in a script, use `box-lease wait` and plain `sleep`. Never read from
`/dev/zero` to pass time.

## Integration tier (`integration-tier.sh`)

A fixed list of fast cross-cutting tests (`integration-tier.txt`, format in
its header) that every branch runs before it reports done and the integrator
runs after every cherry-pick. It names tiered and `validation:` anchors
explicitly, runs one `cargo test` process per test binary with
`--no-fail-fast` and `OPENBLAS_NUM_THREADS=1`, and serialises
(`--test-threads=1`) any binary that installs the process-wide memory pool:
those race under `cargo test`'s threads, which CI's process-per-test nextest
hides. One PASS/FAIL line per entry, exit 1 on any failure; `--list` checks
the plan without building. It takes the box lease unless already inside one;
`INTEGRATION_TIER_SHARED=1` runs it instead as a shared correctness job (no
lease, 3 threads and `cargo -j 3`, each cargo call through the shim's heavy
slots), which is safe because the tier asserts no wall times.
CI runs it nightly, once with debug assertions on and once off.

```
scripts/integration-tier.sh                 # build + run (about ten minutes warm)
scripts/integration-tier.sh --list          # plan and static check only
scripts/integration-tier.sh --filter pbc    # a subset
INTEGRATION_TIER_SHARED=1 scripts/integration-tier.sh   # beside other work, no lease
```

## Mutation runner (`mutate.py`)

`scripts/mutate.py` runs mutants (a patch, or a search/replace pair) against
one named test each, through the same runner and classifier as
`check_anchor_mutations.py` (imported, not copied): only an assertion failure
in the test's own `tests/` file counts. Each mutant is applied to a reset tree,
checked with `git diff` to change exactly its own files, and removed before the
next. `--scratch DIR` uses a scratch worktree (cold target); `--in-place` uses
your checkout and warm target and restores the exact paths. `--record FILE`
appends a JSON line per mutant. `--self-test` runs a ledger row's patch (must
be caught) and a compile-breaking control (must be rejected).

## Ratchets: where the new allows are

`too_many_arguments_ratchet.py` lists, on failure, every allow added since the
merge-base with `origin/main` as `file:line fn name`.
`--diff-base "$(git merge-base HEAD origin/main)" --blame` lists a branch's own
additions with the commit that added each. `complexity_gate.py --diff-base REF`
reports per-function regressions against the tree at REF, so a branch sees its
own regressions and not the functions main grew. Neither mode writes a
baseline.

`thread_count_ratchet.py` fails on a new read of the thread count
(`current_num_threads` and the like) or a new rayon chain that ends in a
`sum`, `product`, `fold` or `reduce`, because no reported number and no memory
refusal may depend on the core count. Size a fan-out with
`ferric_core::exec` instead, and add collected terms in index order. A
harmless site gets a row in `thread_count_allowlist.json` with its count, class
and reason; `--update` lowers counts and never raises them; `--list` prints
every site. It treats reads of free memory (`resolve_budget_bytes(None)`,
`available_bytes()` and the like) the same way: they may admit a job or pick a
storage tier, while a route, precision, subspace or summation block comes from
`ferric_core::memory::numeric_budget`.

`check_crate_layers.py` fails when a crate depends on a crate above it, or beside
it without a named reason; the layers are at the top of the script. A new crate
gets a layer there.

`check_no_wiki_citations.py` fails when a tracked file cites a note of
the local wiki, which is not in the repository. The files that may, each with its
reason, are listed in the script.

`time_nominal_budget.py` times RHF on an alkane with the in-core or the direct
four-centre route, for calibrating `ferric_core::memory::NOMINAL_BUDGET_BYTES`.
Run it on an idle machine, under the box lease.

## The ignored tests (`ci_test_tiers.py`, `ci_ignored_weekly.py`)

Every `#[ignore]` test is in one class. Tiered tests run in pull requests
(`ci_test_tiers.py`); `validation: ...` tests run in the weekly `validation*`
jobs; `mpi_*` binaries run in the `mpi` job. The rest run in the weekly
`ignored-tests` job of `ci.yml` (8 shards, `ci_ignored_weekly.py filter`), except
the tests whose reason says they need a quiet box or only measure (a timing, a
benchmark, a probe, a bare `#[ignore]` on a `bench_*`/`probe` name). Those are
not run anywhere; `ci_ignored_weekly.py report` lists every one with its reason,
and the weekly job prints that list in its run summary. To move a test into the
weekly job, reword its reason (see `ISOLATED_REASON`). The weekly job fails on
any failing test and retries nothing.

The weekly `examples` job runs the larger inputs of `examples/` on a release
binary. The small ones and the Python scripts run on every pull request, in
`python-shard`, where `make -C examples small` and `make -C examples python`
compare each result with `examples/expected.txt`.

## Mutation ledger runner (`check_anchor_mutations.py`)

`testdata/mutations/ledger.json` has one production-code patch per
`ENERGY_ANCHORS` entry (15 rows; `git apply --check` on each must pass, and a refresh keeps the same planted mistake in the code that now holds it). The always-on test
`mutation_ledger_matches_the_registry` checks the ledger against the registry
and the patch bytes; it cannot see a patch that stopped applying or an anchor
test that stopped failing. `scripts/check_anchor_mutations.py` runs every row
(exit 1 on a stale row) and prints `baseline_s` / `mutate_s` per row.

It runs nightly and on demand as the `anchor-mutations` job in
`.github/workflows/ci.yml`; it is not in the push gate. Measured 2026-11-13 on
the dev box, warm target, one run: 18.4 min for 15 rows (unpatched baselines
0.3-184 s, patched runs 15-79 s per row; the first baseline carries the compile).
A changed production file such as `rhf.rs` reaches most rows and the runner
builds in its own scratch target, so a per-push tier would pay that cost on
every push. Locally:

```
box-lease run --label ledger -- scripts/check_anchor_mutations.py --scratch DIR [--anchor RHF ...]
```

## macOS and Windows, checked from Linux

- `check-other-platforms.sh` type-checks the workspace for both targets without
  a cross compiler or libint2; its header says what it cannot see.
- `ci_platform_due.py` lets the nightly `platform-tests.yml` skip when nothing
  relevant changed since the last commit both systems tested.
- `ci-pytest-shard.sh` runs one shard of the Python suite, on any system.
- `ci-blas-coretype.sh` is sourced by CI steps that run NumPy: where a forced
  `OPENBLAS_CORETYPE` crashes NumPy's OpenBLAS, `ci-blas/` gives it to the
  system's library alone.

## What belongs in git

- **Reference generators** (`gen_pyscf_*.py`, `cc/`, `cpks/`, `minimax/`): scripts
  that produce `testdata/reference/*.json`. Committed so every reference number
  is reproducible.
- **Benchmark sweeps** (`dosd*/`, `gw100/`): the generator + runner + analysis
  scripts, input geometries/TOMLs, and the *final* results (JSON/CSV/MD) plus
  curated evidence files that docs cite. Each sweep dir must keep the scripts
  that regenerate it.
- **The CI gate** (`ci-gate.sh`, `install-hooks.sh`, `complexity_gate.py`,
  `complexity_baseline.json`, `cognitive_baseline.json`): the only local correctness-gate mechanism this
  repo has (see above). Always committed.
- **Measurement helpers** (`measure_mem.sh`): reusable wrappers that run
  ferric-cli with a diagnostic switched on (here `FERRIC_MEM_TRACE=1`).
- **On-demand timing** (`bench_scaling_ab.py`): thread scaling, and an A/B
  comparison of two ferric binaries, with load guards. Not for CI.

## What does NOT belong in git

- Raw run logs, timestamped stdout, per-job `.npz`/`.log` artifacts (regenerable
  from the committed TOMLs), one-off probe/debug scripts, `__pycache__`.

## Scratch zone

`scripts/queue/out/` is **gitignored**. It is the dumping ground for load-gated
queue stdout, one-off PySCF cross-checks, and debugging logs. To promote a file
into the permanent record (evidence a doc cites), use `git add -f` deliberately —
and prefer moving it next to the doc that cites it.

## Failure patterns to avoid (learned the hard way)

- **Don't clone a sweep dir** (`dosd` → `dosd2` → `dosd3`): parameterize the
  existing generator instead. `dosd3` was cloned without its generator/runner
  scripts, so its TOMLs are now hand-maintained.
- **Don't share one mutable results file across concurrent runs**: the legacy
  `gw100/results.json` was clobbered by same-basis concurrency. Write per-run
  or per-basis files and merge afterward (`gw100/run_sweep.py` per-basis files;
  `gw100/fast_lane.sh` + `merge_driver_log.py`).
- **Don't hardcode absolute paths** (`sys.path.insert(0, "/home/matt/qc/pyscf")`):
  guard with an env var or `pathlib` relative to the repo root.
- **Commit results promptly**: sweep result files left dirty in the working tree
  for weeks are the raw material for the next accidental clobber.
