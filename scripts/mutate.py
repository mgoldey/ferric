#!/usr/bin/env python3
"""Run production-code mutants against one test each; count only assertion failures.

The shared mutation runner for new anchors. It generalises
scripts/check_anchor_mutations.py (which drives the committed energy-anchor
ledger) and reuses its test runner and its classifier, so a mutant counts as
caught by exactly the same rule: the named test's own thread panics at an
`assert!`/`assert_eq!`/`assert_ne!` line under the crate's tests/ directory,
not inside an unwrap or expect. A compile error, a panic anywhere else, a
crash or a timeout is reported as NOT caught.

A mutant is a patch file or a search/replace pair, plus the test that must
catch it:

    scripts/mutate.py --in-place --test ferric-scf::geom_restart::fd_hessian_resumes_bit_identically \\
        --replace crates/ferric-scf/src/geom_restart.rs 'old text' 'new text'
    scripts/mutate.py --scratch DIR --spec mutants.json --record out/mutations.jsonl

A spec file is {"mutants": [{"name": ..., "test": "crate::binary::test",
"patch": "path.patch" | "replace": {"path": ..., "old": ..., "new": ...},
"env": {...}}, ...]}. Paths are relative to the repository root.

Mechanics, per mutant (never stacked):

* --scratch DIR (default): a detached scratch worktree of HEAD under DIR,
  `git reset --hard` + `git clean` before every mutant and `git diff --stat`
  required empty; its own target directory (a cold build on first use).
* --in-place: mutate the checkout you are in, with its warm target. Each
  mutated path must have no uncommitted change; after the run the exact paths
  are restored from HEAD (also on Ctrl-C/TERM), and `git diff --name-only`
  must equal what it was before.
* After applying, the changed-file set must be exactly the mutant's paths
  (printed as `git diff --stat`), and they must be production source
  (crates/<crate>/src/), unless --allow-non-production.
* The unpatched test runs first and must pass (skip with --no-baseline).
* One test binary per cargo run, --no-fail-fast, OPENBLAS_NUM_THREADS=1.

With --record PATH each result is appended as one JSON line (base commit,
date, mutant, test, status, assertion, message) for a commit message or test
doc to cite instead of prose.

--self-test runs two mutants on one committed ledger row (default MP3): its
ledger patch, which must be caught, and a compile-breaking replace in the same
file, which must be rejected as "compile error: not a mutation".

Exit status 0 when every mutant has its expected verdict (caught, or for the
self-test's control, rejected), 1 otherwise, 2 for a usage error.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_anchor_mutations import (  # noqa: E402  (one module, no copy)
    CAUGHT,
    LEDGER,
    NOT_SEEN,
    patch_paths,
    production_path,
    run_test,
)

REPO = Path(__file__).resolve().parents[1]
COMPILE_REJECTED = "compile error: not a mutation"


class MutantError(Exception):
    """A mutant that could not be applied or verified (not a test verdict)."""


def git(*args, cwd, check=True):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=check, capture_output=True, text=True
    ).stdout.strip()


def changed(wt) -> set[str]:
    out = git("diff", "--name-only", "HEAD", cwd=wt)
    return {p for p in out.splitlines() if p}


def parse_test(spec: str) -> tuple[str, str, str]:
    parts = spec.split("::")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"--test wants crate::binary::test, got {spec!r}")
    return parts[0], parts[1], parts[2]


def mutant_paths(m: dict, repo: Path) -> list[str]:
    if "patch" in m:
        return patch_paths((repo / m["patch"]).read_text())
    return [m["replace"]["path"]]


def describe(m: dict, repo: Path) -> dict:
    if "patch" in m:
        data = (repo / m["patch"]).read_bytes()
        return {"patch": m["patch"], "patch_sha256": hashlib.sha256(data).hexdigest()}
    r = m["replace"]
    return {"replace": {"path": r["path"], "old": r["old"], "new": r["new"]}}


def apply(m: dict, wt: Path, repo: Path):
    if "patch" in m:
        res = subprocess.run(
            ["git", "apply", str((repo / m["patch"]).resolve())],
            cwd=wt,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise MutantError(f"patch does not apply: {res.stderr.strip()}")
        return
    r = m["replace"]
    f = wt / r["path"]
    text = f.read_text()
    n = text.count(r["old"])
    if n != 1:
        raise MutantError(f"`old` occurs {n} times in {r['path']}; it must occur once")
    if r["old"] == r["new"]:
        raise MutantError("`old` equals `new`: not a mutation")
    f.write_text(text.replace(r["old"], r["new"]))


def validate(m: dict, repo: Path, allow_non_production: bool):
    if ("patch" in m) == ("replace" in m):
        raise MutantError("give exactly one of `patch` and `replace`")
    paths = mutant_paths(m, repo)
    if not paths:
        raise MutantError("the patch changes no file")
    outside = [p for p in paths if not production_path(p)]
    if outside and not allow_non_production:
        raise MutantError(f"not production source (crates/<crate>/src/): {outside}")
    parse_test(m["test"])
    return paths


class Tree:
    """Where mutants are applied: a scratch worktree, or the checkout itself."""

    def __init__(self, repo: Path, scratch: Path | None):
        self.repo = repo
        self.base = git("rev-parse", "HEAD", cwd=repo)
        self.scratch = scratch
        if scratch is None:
            self.wt = repo
            self.before = changed(repo)
        else:
            self.wt = (scratch / "mutate-worktree").resolve()
            if self.wt.exists():
                raise MutantError(f"{self.wt} exists; remove it first")
            scratch.mkdir(parents=True, exist_ok=True)
            git("worktree", "add", "-q", "--detach", str(self.wt), self.base, cwd=repo)
            self.before = set()
        self.live: list[str] = []

    def reset(self):
        """Back to the clean base; verified, never trusted."""
        if self.scratch is not None:
            git("reset", "-q", "--hard", self.base, cwd=self.wt)
            git("clean", "-qfd", "--", "crates", cwd=self.wt)
        elif self.live:
            git("checkout", "HEAD", "--", *self.live, cwd=self.wt)
        self.live = []
        now = changed(self.wt)
        if now != self.before:
            raise MutantError(
                f"tree not restored: changed files {sorted(now)} vs {sorted(self.before)} before"
            )

    def mutate(self, m: dict, paths: list[str]):
        self.reset()
        dirty = sorted(set(paths) & self.before)
        if dirty:
            raise MutantError(f"uncommitted changes in a mutated path: {dirty}")
        self.live = list(paths)
        apply(m, self.wt, self.repo)
        now = changed(self.wt)
        if now != self.before | set(paths):
            raise MutantError(
                f"after applying, changed files are {sorted(now - self.before)}, "
                f"expected exactly {sorted(paths)}"
            )
        print(git("diff", "--stat", "HEAD", "--", *paths, cwd=self.wt), flush=True)

    def close(self):
        try:
            self.reset()
        finally:
            if self.scratch is not None:
                git(
                    "worktree",
                    "remove",
                    "--force",
                    str(self.wt),
                    cwd=self.repo,
                    check=False,
                )


def row_of(m: dict) -> dict:
    crate, binary, test = parse_test(m["test"])
    return {
        "evidence": f"crates/{crate}/tests/{binary}.rs",
        "test": test,
        "env": m.get("env") or {},
    }


def run_mutants(mutants, args) -> list[dict]:
    repo = args.repo.resolve()
    tree = Tree(repo, None if args.in_place else args.scratch)
    target = args.target_dir
    if target is None and not args.in_place:
        target = (args.scratch / "mutate-target").resolve()
    cargo_args = ["--no-fail-fast"]
    reports = []

    def on_term(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        tree.reset()
        baseline = {}
        if not args.no_baseline:
            for m in mutants:
                key = (m["test"], json.dumps(m.get("env") or {}, sort_keys=True))
                if key in baseline:
                    continue
                t0 = time.monotonic()
                status, details = run_test(
                    args.cargo, tree.wt, row_of(m), target, args.timeout, cargo_args
                )
                baseline[key] = (status, details, round(time.monotonic() - t0, 1))
        for m in mutants:
            rep = {
                "name": m.get("name") or m["test"],
                "test": m["test"],
                **describe(m, repo),
            }
            key = (m["test"], json.dumps(m.get("env") or {}, sort_keys=True))
            b = baseline.get(key)
            if b and b[0] != "passed":
                rep.update(status=f"baseline {b[0]}", **b[1])
            else:
                try:
                    paths = validate(m, repo, args.allow_non_production)
                    tree.mutate(m, paths)
                    t0 = time.monotonic()
                    status, details = run_test(
                        args.cargo, tree.wt, row_of(m), target, args.timeout, cargo_args
                    )
                    rep["mutate_s"] = round(time.monotonic() - t0, 1)
                    if status == "passed":
                        status = NOT_SEEN
                    elif status == "compile error":
                        status = COMPILE_REJECTED
                    rep.update(status=status, **details)
                except MutantError as exc:
                    rep.update(status="not applied", reason=str(exc))
                finally:
                    tree.reset()
            if b:
                rep["baseline_s"] = b[2]
            rep["expect"] = m.get("expect", CAUGHT)
            rep["ok"] = rep["status"] == rep["expect"]
            print(json.dumps(rep), flush=True)
            reports.append(rep)
    finally:
        signal.signal(signal.SIGTERM, old)
        tree.close()

    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        stamp = {"base_commit": tree.base, "date": datetime.date.today().isoformat()}
        with args.record.open("a") as fh:
            for rep in reports:
                fh.write(json.dumps({**stamp, **rep}) + "\n")
    return reports


def self_test_mutants(repo: Path, anchor: str) -> list[dict]:
    rows = json.loads((repo / LEDGER).read_text())["rows"]
    row = next((r for r in rows if r["anchor"] == anchor), None)
    if row is None:
        raise SystemExit(f"no ledger row {anchor!r}")
    crate = row["evidence"].split("/")[1]
    binary = Path(row["evidence"]).stem
    test = f"{crate}::{binary}::{row['test']}"
    (path,) = patch_paths((repo / row["patch"]).read_text())
    text = (repo / path).read_text()
    # A unique `fn name(` line of the mutated file, broken so it cannot compile.
    fns = [m.group(0) for m in re.finditer(r"\bfn \w+\(", text)]
    old = next(f for f in fns if text.count(f) == 1)
    return [
        {
            "name": f"ledger {anchor}",
            "test": test,
            "patch": row["patch"],
            "env": row.get("env") or {},
        },
        {
            "name": f"control: {anchor} file does not compile",
            "test": test,
            "replace": {"path": path, "old": old, "new": old + "COMPILE_ERROR "},
            "env": row.get("env") or {},
            "expect": COMPILE_REJECTED,
        },
    ]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--repo", type=Path, default=REPO)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--scratch", type=Path, help="directory for a scratch worktree")
    where.add_argument("--in-place", action="store_true", help="mutate this checkout")
    p.add_argument("--spec", type=Path, help="JSON file of mutants")
    p.add_argument("--test", help="crate::binary::test (single-mutant form)")
    p.add_argument("--patch", help="patch file (single-mutant form)")
    p.add_argument("--replace", nargs=3, metavar=("PATH", "OLD", "NEW"))
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--name")
    p.add_argument("--self-test", nargs="?", const="MP3", metavar="ANCHOR")
    p.add_argument("--record", type=Path, help="append one JSON line per mutant")
    p.add_argument("--cargo", default="cargo")
    p.add_argument("--target-dir", type=Path)
    p.add_argument(
        "--timeout", type=float, default=1800.0, help="seconds per cargo run"
    )
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--allow-non-production", action="store_true")
    args = p.parse_args(argv)
    repo = args.repo.resolve()

    if args.self_test:
        mutants = self_test_mutants(repo, args.self_test)
    elif args.spec:
        mutants = json.loads(args.spec.read_text())["mutants"]
    elif args.test and (args.patch or args.replace):
        m = {"test": args.test, "name": args.name}
        if args.patch:
            m["patch"] = args.patch
        if args.replace:
            path, old, new = args.replace
            m["replace"] = {"path": path, "old": old, "new": new}
        m["env"] = dict(e.split("=", 1) for e in args.env)
        mutants = [m]
    else:
        p.error("give --self-test, --spec, or --test with --patch/--replace")
    for m in mutants:
        try:
            parse_test(m["test"])
        except (KeyError, ValueError) as exc:
            p.error(str(exc))

    try:
        reports = run_mutants(mutants, args)
    except MutantError as exc:
        print(f"mutate.py: {exc}", file=sys.stderr)
        return 2
    bad = [r["name"] for r in reports if not r["ok"]]
    print(
        f"{len(reports) - len(bad)} of {len(reports)} mutants had the expected verdict"
        + (f"; unexpected: {bad}" if bad else "")
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
