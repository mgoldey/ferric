#!/usr/bin/env python3
"""The ignored tests that no per-commit or validation job runs: the weekly set.

Every `#[ignore]` test is in exactly one class:

    tier        `#[ignore = "tier ...: CI runs it when an affected crate changes
                (scripts/ci_test_tiers.py)"]`: a PR's CI runs it
                (scripts/ci_test_tiers.py).
    validation  `#[ignore = "validation: ..."]`: the weekly `validation` jobs.
    mpi         in an `mpi_*` binary: the `mpi` job runs it under mpirun by name.
    feature     in a test target with `required-features`, which the weekly job
                does not build. Those of ferric-rpa's `research` feature run in
                the weekly step of the `rpa-research` job.
    isolated    its reason says it needs a quiet box or only measures: a
                timing, a benchmark, a probe, a printed sweep, a child process of
                another test, a pin taken on one machine. A shared runner gives
                these no meaning (a timing there is noise, a child process
                fails without its parent). They are NOT run, and `report`
                lists every one with its reason, so none is skipped silently.
    weekly      everything else: a test that asserts something and names no
                precondition ("slow: ...", a bare `#[ignore]`, ...).

    scripts/ci_ignored_weekly.py filter
        A nextest filterset matching exactly the `weekly` tests. Use it with
        `--run-ignored only` (the weekly `ignored-tests` job of ci.yml).
    scripts/ci_ignored_weekly.py report
        Markdown: the count per class, and every `isolated` test with its
        binary, name and reason. The weekly job prints it into the run summary.
    scripts/ci_ignored_weekly.py check <list.json>
        <list.json> is `cargo nextest list --workspace --all-targets
        --run-ignored only -E "$(scripts/ci_ignored_weekly.py filter)"
        --message-format json`. Fails unless the filter matches every weekly
        test found in the source and nothing else.

A reason that matches ISOLATED_REASON is isolated; to put such a test in the
weekly job, reword its reason (or fix what made it need a quiet box). To keep a
new measurement out of it, start its reason with one of the words below.
"""

import os
import re
import subprocess
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ci_test_tiers import (  # (one scanner, no copy)
    check_listed,
    die,
    filterset,
    fn_names,
    mounts,
    owner,
    sources,
    targets,
)

# `#[ignore]` or `#[ignore = "..."]` at the start of a line, the string possibly
# continued over lines with a trailing backslash. Doc comments that mention
# `#[ignore]` do not start a line with it.
ATTR = re.compile(
    r'^[ \t]*#\[ignore(?:[ \t]*=[ \t]*"((?:[^"\\]|\\.)*)")?[ \t]*\]', re.MULTILINE
)

TIER_REASON = re.compile(r"^tier (medium \(10-60s\)|slow \(>=60s\)|exhaustive): ")
VALIDATION_REASON = re.compile(r"^validation: ")

# A reason that starts like one of these says the test is not a correctness
# check a shared runner can run: it measures time or memory, prints a table, is
# the child process of another test, or pins bits of one machine. Matched on the
# lower-cased reason, from its first word.
ISOLATED_REASON = re.compile(
    r"^(measurement|benchmark|probe|timing|quiet box|precondition|diagnostic|"
    r"cost (measurement|probe)|production-scale measurement|perf measurement|"
    r"scale demo|gemm shape microbenchmark|micro-benchmark|count harness|"
    r"data dump|writes the frozen baseline|sizing probe|spike probe|"
    r"scratch investigation|child process|machine-specific bits|dev-box goldens|"
    r"stage \d+ measurement|8-point shifted mesh|"
    r"multi-minute sweep|measurement printer|counter probe|evidence harness|"
    r"prints |helper of |3-minute |bit-identity golden|"
    r"the failure state is not reachable|same unreachable state)"
)

# A bare `#[ignore]` says nothing, so the test's own name and its binary's name
# decide: a bench, a probe, a timing, a dump, a diagnostic or a printed sweep
# measures and asserts nothing about a result. These too are listed by `report`.
ISOLATED_NAME = re.compile(
    r"(^|_)(bench|benchmark|probe|timing|time|dump|diag|diagnose|demo|sweep|"
    r"survey|goldens|print)(_|$)"
)


def classify(reason, binary_id, name="", gated=()):
    """The class of one ignore attribute on test `name` in binary `binary_id`;
    `gated` are the binaries behind a cargo feature."""
    r = " ".join((reason or "").replace("\\\n", " ").split())
    if TIER_REASON.match(r):
        return "tier"
    if VALIDATION_REASON.match(r):
        return "validation"
    if binary_id.split("::")[-1].startswith("mpi_"):
        return "mpi"
    if ISOLATED_REASON.match(r.lower()):
        return "isolated"
    if not r and (
        ISOLATED_NAME.search(name.split("::")[-1])
        or ISOLATED_NAME.search(binary_id.split("::")[-1])
    ):
        return "isolated"
    if binary_id in gated:
        return "feature"
    return "weekly"


def scan(root):
    """({class: {binary_id: {(module prefix, test fn name): reason}}}, {class: count}).

    Names are resolved only for the classes this script selects on (weekly,
    isolated); the others are counted."""
    roots, src_dirs, gated = targets(root)
    out = defaultdict(lambda: defaultdict(dict))
    counts = defaultdict(int)
    texts = sources(root)
    mounted = mounts(texts)
    for path, text in texts.items():
        rel = os.path.relpath(path, os.path.realpath(root))
        hits = list(ATTR.finditer(text))
        if not hits:
            continue
        lines = text.split("\n")
        bid, prefix = owner(path, roots, src_dirs, mounted)
        for m in hits:
            cls = classify(m.group(1), bid, gated=gated)
            if cls not in ("weekly", "isolated"):
                counts[cls] += 1
                continue
            line = text.count("\n", 0, m.start())
            for n in fn_names(lines, line, rel):
                cls = classify(m.group(1), bid, n, gated)
                if (prefix, n) in out[cls][bid]:
                    die(f"{rel}: test {n} is ignored twice in {bid}")
                out[cls][bid][(prefix, n)] = " ".join(
                    (m.group(1) or "<no reason>").replace("\\\n", " ").split()
                )
                counts[cls] += 1
    return out, counts


def report(found, n):
    rows = [
        "### Ignored tests by class",
        "",
        "| class | tests | who runs it |",
        "|---|---|---|",
        f"| tier | {n.get('tier', 0)} | pull requests (scripts/ci_test_tiers.py) |",
        f"| validation | {n.get('validation', 0)} | the weekly validation jobs |",
        f"| mpi | {n.get('mpi', 0)} | the mpi job, under mpirun |",
        f"| feature | {n.get('feature', 0)} | the weekly step of the rpa-research job |",
        f"| weekly | {n.get('weekly', 0)} | the weekly ignored-tests job |",
        f"| isolated | {n.get('isolated', 0)} | nobody: each needs a quiet box or only measures (listed below) |",
        "",
        "### Isolated tests: not run by any job",
        "",
        "| test | reason |",
        "|---|---|",
    ]
    for bid in sorted(found["isolated"]):
        for (prefix, name), reason in sorted(found["isolated"][bid].items()):
            rows.append(f"| `{bid}` `{prefix}{name}` | {reason.replace('|', '/')} |")
    return "\n".join(rows)


def main():
    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    found, counts = scan(root)
    weekly = {b: set(t) for b, t in found["weekly"].items()}
    if sys.argv[1:] == ["filter"]:
        print(filterset(weekly))
    elif sys.argv[1:] == ["report"]:
        print(report(found, counts))
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        check_listed(weekly, sys.argv[2], "weekly ignored")
    else:
        die("usage: ci_ignored_weekly.py filter | report | check <list.json>")


if __name__ == "__main__":
    main()
