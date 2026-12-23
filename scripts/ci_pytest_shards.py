#!/usr/bin/env python3
"""Split the Python test suite into balanced shards, one file in exactly one.

ci.yml and platform-tests.yml build one wheel per OS and run the suite against it in
several jobs. The split is by FILE, each shard in its own pytest process:
several files set process-wide state (thread counts, the memory budget), which
parallel workers inside one job would mix.

    ci_pytest_shards.py files --shard K --of N [--out FILE]
        The files of shard K (1..N), one per line, as pytest arguments (or in
        FILE, for `pytest @FILE`). Every `test_*.py` under TESTS is assigned
        largest first by scripts/ci-pytest-durations.tsv to the least-loaded
        shard, then listed in name order, as one serial run orders them. Fails
        unless each file is in exactly one shard and no shard is empty.
    ci_pytest_shards.py verify JUNIT_XML --shard K --of N
        After the run: fails if a file of the shard left no result in the
        report. pytest exits 5 when NOTHING is collected, but says nothing
        about one file of many. A file whose tests are ALL in the weekly
        validation tier has none, and is allowed.
    ci_pytest_shards.py durations JUNIT_XML... > scripts/ci-pytest-durations.tsv
        Regenerate the durations from the junit reports of green runs, several
        shards and runs together. A report's directory names its run: reports
        in one directory are added up, and directories are averaged after
        scaling to the same total, because Windows runners come in two speeds.

The Linux shards run on every pull request, so take the durations from them. The
present ones are estimates from the nightly of 2026-12-22 (ubuntu, one serial
run): replace them with the junit reports of the first green ci.yml run.

A file with no measured duration gets the mean, so a new test file is always
assigned; `files` warns when over 10 % have none. Standard library only.
"""

import argparse
import ast
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = "crates/ferric-python/tests"
DURATIONS = ROOT / "scripts" / "ci-pytest-durations.tsv"
# Run by book.yml, which has the proof tools: left out of every other pytest
# run (ci.yml, scripts/ci-gate.sh), and not lost here.
EXCLUDED = {f"{TESTS}/test_derivation_scripts.py"}
MAX_UNMEASURED = 0.10


def test_files(root=ROOT):
    """Every test file pytest would collect from TESTS, as posix paths."""
    found = {
        p.relative_to(root).as_posix()
        for pattern in ("test_*.py", "*_test.py")
        for p in (root / TESTS).rglob(pattern)
    }
    return sorted(found - EXCLUDED)


def read_durations(path=DURATIONS):
    rows = (ln.split("\t") for ln in path.read_text(encoding="utf-8").splitlines())
    return {file: float(seconds) for file, seconds in rows}


def assign(files, durations, n):
    """n lists of files. Largest first, each to the least-loaded shard."""
    known = [durations[f] for f in files if f in durations]
    default = sum(known) / len(known) if known else 1.0

    def weight(f):
        return durations.get(f, default)

    loads, shards = [0.0] * n, [[] for _ in range(n)]
    for f in sorted(files, key=lambda f: (-weight(f), f)):
        k = min(range(n), key=lambda i: (loads[i], i))
        shards[k].append(f)
        loads[k] += weight(f)
    return [sorted(s) for s in shards], loads


def check_partition(files, shards):
    """Raise SystemExit unless `shards` hold each of `files` exactly once."""
    placed = sorted(f for s in shards for f in s)
    if placed != sorted(files):
        lost = sorted(set(files) - set(placed))
        extra = sorted(set(placed) - set(files))
        twice = sorted({f for f in placed if placed.count(f) > 1})
        raise SystemExit(f"not a partition: lost {lost}, extra {extra}, twice {twice}")
    empty = [k for k, s in enumerate(shards, 1) if not s]
    if empty:
        raise SystemExit(f"shard(s) {empty} have no test file")


def shard_files(k, n):
    if not 1 <= k <= n:
        raise SystemExit(f"shard {k} is not in 1..{n}")
    files, durations = test_files(), read_durations()
    shards, loads = assign(files, durations, n)
    check_partition(files, shards)
    for i, (s, load) in enumerate(zip(shards, loads), 1):
        print(f"shard {i}: {len(s)} files, {load:.0f} s", file=sys.stderr)
    new = [f for f in files if f not in durations]
    if len(new) > MAX_UNMEASURED * len(files):
        print(
            f"::warning title=stale pytest durations::{len(new)} of {len(files)} test "
            f"files have no entry in {DURATIONS.name}: regenerate it with "
            "scripts/ci_pytest_shards.py durations",
            file=sys.stderr,
        )
    return shards[k - 1]


def report_times(path):
    """{test file: seconds} of one junit report. pytest names a test's module in
    `classname`, and a module skipped as a whole in `name`."""
    prefix = TESTS.replace("/", ".") + "."
    times = defaultdict(float)
    root = ET.parse(path).getroot()  # nosec B314 -- pytest's own report, written by the same job
    for case in root.iter("testcase"):
        dotted = case.get("classname") or case.get("name") or ""
        if dotted.startswith(prefix):
            # `<module>[.<TestClass>]`; the suite has no sub-packages.
            module = dotted[len(prefix) :].split(".")[0]
            times[f"{TESTS}/{module}.py"] += float(case.get("time") or 0)
    return times


def validation_only(source):
    """Whether every test of a file is marked `validation`: by the module's
    `pytestmark`, by its class or by its own decorator. A mark set in any other
    way does not count, so a doubtful file must leave a result."""

    def marked(nodes):
        return any(
            isinstance(n, ast.Attribute)
            and n.attr == "validation"
            and ast.unparse(n.value) == "pytest.mark"
            for node in nodes
            for n in ast.walk(node)
        )

    def ordinary(body):
        for node in body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                if not marked(node.decorator_list) and ordinary(node.body):
                    return True
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test") and not marked(node.decorator_list):
                    return True
        return False

    tree = ast.parse(source)
    body = tree.body
    module_marks = [
        n.value
        for n in body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "pytestmark"
    ]
    return marked([tree]) and (marked(module_marks) or not ordinary(body))


def missing_results(files, times, root=ROOT):
    """The files with no result that hold a test outside the validation tier."""
    return [
        f
        for f in files
        if f not in times
        and not validation_only((root / f).read_text(encoding="utf-8"))
    ]


def average_durations(reports):
    runs = defaultdict(lambda: defaultdict(float))
    for path in reports:
        for f, t in report_times(path).items():
            runs[Path(path).parent][f] += t
    totals = {run: sum(times.values()) for run, times in runs.items()}
    if not totals or not all(totals.values()):
        raise SystemExit("a report holds no test times")
    mean_total = sum(totals.values()) / len(totals)
    samples = defaultdict(list)
    for run, times in runs.items():
        for f, t in times.items():
            samples[f].append(t * mean_total / totals[run])
    return {f: sum(ts) / len(ts) for f, ts in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    files, verify = sub.add_parser("files"), sub.add_parser("verify")
    verify.add_argument("junit")
    for p in (files, verify):
        p.add_argument("--shard", type=int, required=True)
        p.add_argument("--of", type=int, required=True)
    files.add_argument("--out")
    sub.add_parser("durations").add_argument("junit", nargs="+")
    args = parser.parse_args()

    if args.command == "durations":
        for f, t in sorted(average_durations(args.junit).items()):
            print(f"{f}\t{t:.3f}")
        return 0
    mine = shard_files(args.shard, args.of)
    if args.command == "files":
        text = "".join(f"{f}\n" for f in mine)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    if not Path(args.junit).is_file():
        # pytest writes the report when it ends, whether tests failed or not.
        raise SystemExit(f"::error::pytest died before it wrote {args.junit}")
    missing = missing_results(mine, report_times(args.junit))
    for f in missing:
        print(f"::error::{f} is in this shard but left no result in {args.junit}")
    if not missing:
        print(f"{len(mine)} files of shard {args.shard}/{args.of}: all accounted for")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
