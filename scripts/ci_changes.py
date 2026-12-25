#!/usr/bin/env python3
"""Decide whether a CI run needs its heavy jobs, from the changed files.

    scripts/ci_changes.py --event <github.event_name>
        prints `heavy=true` or `heavy=false` for $GITHUB_OUTPUT and the reason
        on stderr. ci.yml's `changes` job runs it; HEAVY_JOBS are skipped on
        `false`.
    scripts/ci_changes.py --check-needs
        reads `toJSON(needs)` from $NEEDS and fails unless every job succeeded
        or is a heavy job skipped on purpose. ci.yml's `ci-complete` job runs
        it, so a job skipped for any other reason cannot read as green.

THE RULE. The answer is `false` only for a pull request in which EVERY changed
file is on the list below. A path not on the list, a deleted file, an empty or
unreadable diff, a checkout that is not the pull request's merge commit, any
other event and any error all answer `true`. Pushes to main, the nightly and
weekly schedules and manual runs therefore always run everything.

WHAT MAY GO ON THE LIST. A file that no heavy job reads: no crate compiles it,
no Rust test opens it, and no script or action those jobs call uses it. Tests
read examples/, site/src/, README.md, testdata/, book/ paths, scripts/ and
ci.yml at run time, so none of those is here. scripts/wheels/native-pins.env is
not here either: it pins the libxc that every ci.yml job builds.

TWO CHECKS KEEP THE LIST TRUE as the tree changes:
  - at run time, a listed path whose name appears in any .rs file outside a
    comment counts as read, and answers `true`;
  - GUARDED paths are read by one std-only Rust test, which ci.yml's
    `ci-scripts` job compiles and runs on every run, skipped or not.
Deleted files answer `true` because tests check that some paths exist.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import PurePosixPath

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ci_gate_clippy_scope as scope  # noqa: E402

HEAVY_JOBS = {
    "lint",
    "build-tests",
    "test-shard",
    "malloc-perturb",
    "python-wheel",
    "python-shard",
    "mpi",
    "rpa-research",
}

# The Rust test that reads the GUARDED files, and those files.
GUARD_TEST = "crates/ferric-integrals/tests/boys_override_ci_config.rs"
GUARDED = {".github/workflows/wheels.yml", "Dockerfile"}

# Lines that name a listed file in a message and do not open it.
MENTIONS = (
    (
        ".github/workflows/wheels.yml",
        "crates/ferric-dft/src/libxc.rs",
        "built with -DDISABLE_KXC=ON",
    ),
)

HARMLESS_FILES = GUARDED | {
    ".dockerignore",
    ".editorconfig",
    ".github/CODEOWNERS",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/dependabot.yml",
    # Every workflow but ci.yml. Each runs itself when it needs to.
    ".github/workflows/book.yml",
    ".github/workflows/crosscode.yml",
    ".github/workflows/docs-check.yml",
    ".github/workflows/docs.yml",
    ".github/workflows/native-deps-macwin.yml",
    ".github/workflows/platform-tests.yml",
    ".github/workflows/wheels-macwin.yml",
    ".gitignore",
    "ARCHITECTURE.md",
    "CHANGELOG.md",
    "CITATION.cff",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "LICENSE-APACHE",
    "LICENSE-MIT",
    "SECURITY.md",
    "SUPPORT.md",
    "THIRD_PARTY_NOTICES.md",
    # Used only by the wheel workflows.
    "scripts/check_wheel_openblas_kernels.py",
    "scripts/check_wheel_openblas_threads.py",
    "scripts/release-check.py",
    "scripts/release_notes.py",
    "scripts/wheels/README.md",
    "scripts/wheels/add_licenses.py",
    "scripts/wheels/build-blas-xc.sh",
    "scripts/wheels/build-libint2.sh",
    "scripts/wheels/collect-licenses-linux.sh",
    "scripts/wheels/native-cache-key.sh",
    "scripts/wheels/smoke.py",
    "scripts/wheels/stamp_version.py",
}
HARMLESS_DIRS = (
    ".github/ISSUE_TEMPLATE/",
    # Inputs, outputs and tools of the cross-code timings (crosscode.yml).
    "benchmarks/crosscode/",
    "scripts/wheels/openblas-patches/",
)


def entry_of(path):
    """The list entry that covers `path`, or None."""
    if path in HARMLESS_FILES:
        return path
    return next((d for d in HARMLESS_DIRS if path.startswith(d)), None)


def name_of(entry):
    """What Rust code would have to spell to open the entry."""
    p = PurePosixPath(entry)
    return "scripts/wheels" if p.name == "README.md" else p.name


def rust_reader(entry):
    """A .rs file naming the entry outside a comment, or None."""
    r = subprocess.run(
        ["git", "grep", "-nIF", "-e", name_of(entry), "--", "*.rs"],
        capture_output=True,
        text=True,
        timeout=scope.GIT_TIMEOUT_SECS,
    )
    if r.returncode not in (0, 1):  # 1 is "no match"
        raise RuntimeError(f"git grep failed: {r.stderr.strip()}")
    for line in r.stdout.splitlines():
        file, _, text = line.split(":", 2)
        if text.lstrip().startswith("//"):
            continue
        if entry in GUARDED and file == GUARD_TEST:
            continue
        if any((entry, file) == (e, f) and t in text for e, f, t in MENTIONS):
            continue
        return file
    return None


def decide(changes, reader=rust_reader):
    """(heavy, reason) for git's (status, path) pairs."""
    if not changes:
        return True, "no changed files found"
    entries = set()
    for status, path in changes:
        entry = entry_of(path)
        if entry is None:
            return True, f"{path} is not on the harmless list"
        if status == "D":
            return True, f"{path} was deleted"
        entries.add(entry)
    for entry in sorted(entries):
        if file := reader(entry):
            return True, f"{file} names {entry}"
    return False, f"all {len(changes)} changed file(s) are on the harmless list"


def pull_request_changes():
    """The pull request's changes. actions/checkout leaves HEAD at the merge
    commit GitHub makes, whose first parent is the base branch."""
    if scope.git("rev-parse", "--verify", "--quiet", "HEAD^2") is None:
        raise RuntimeError("HEAD is not a merge commit")
    changes = scope.changed_files("HEAD^1", "HEAD", {})
    if changes is None:
        raise RuntimeError("git diff failed")
    return changes


def unfinished(needs):
    """The jobs of a `needs` context that neither passed nor were meant to skip."""
    skip = needs["changes"]["outputs"].get("heavy") == "false"
    return [
        f"{job}: {info['result']}"
        for job, info in sorted(needs.items())
        if info["result"] != "success"
        and not (skip and job in HEAVY_JOBS and info["result"] == "skipped")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--event", help="github.event_name")
    mode.add_argument("--check-needs", action="store_true")
    args = parser.parse_args()
    if args.check_needs:
        bad = unfinished(json.loads(os.environ["NEEDS"]))
        print("\n".join(bad) or "every job passed, or was skipped on purpose")
        return 1 if bad else 0
    try:
        if args.event == "pull_request":
            heavy, reason = decide(pull_request_changes())
        else:
            heavy, reason = True, f"a {args.event} run always runs everything"
    except Exception as exc:  # any surprise must run the jobs, never skip them
        heavy, reason = True, f"could not decide: {type(exc).__name__}: {exc}"
    note = f"heavy jobs: {'run' if heavy else 'SKIP'} ({reason})"
    print(note, file=sys.stderr)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(note + "\n")
    print(f"heavy={'true' if heavy else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
