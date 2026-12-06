#!/usr/bin/env python3
"""Run the integration tier listed in scripts/integration-tier.txt.

Normally started through scripts/integration-tier.sh, which takes the box lease
first. Steps:

1. parse the list and check it statically: every test file exists and every
   named test is defined in it (no compile needed; `--list` stops here);
2. build each crate's selected targets once (`cargo test --no-run`);
3. run every entry as its own `cargo test` process, one test binary each,
   with --no-fail-fast, OPENBLAS_NUM_THREADS=1, and --test-threads=1 for any
   binary that installs the process-wide memory pool (see the list header);
4. print one PASS/FAIL line per entry and exit 1 if any entry failed.

An entry with test names FAILS unless every name ran and passed: a renamed or
deleted test cannot drop out of the tier silently. An entry without names
fails if its binary ran no test.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_LIST = HERE / "integration-tier.txt"

# A test binary that touches the process-wide memory pool slot. Under
# `cargo test` its tests share one process, so they run one at a time.
POOL_API = re.compile(
    r"\b(install_global|install_resolved_global|clear_global|PoolScope)\b"
)
MOD_DECL = re.compile(r"^\s*(?:#\[path\s*=\s*\"([^\"]+)\"\]\s*)?mod\s+(\w+)\s*;", re.M)
RESULT = re.compile(
    r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;"
    r" (\d+) measured; (\d+) filtered out",
    re.M,
)
TEST_LINE = re.compile(r"^test (\S+) \.\.\. (ok|FAILED|ignored)\s*$", re.M)

# 6 physical cores (batch rule); a shared correctness run gets half (INTEGRATION_TIER_THREADS=3).
TOTAL_THREADS = int(os.environ.get("INTEGRATION_TIER_THREADS", "6"))
PARALLEL_TEST_THREADS = 2


@dataclass
class Entry:
    crate: str
    target: str  # integration-test stem, or "lib"
    names: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    mode: str | None = None  # "serial" | "parallel" | None (detect)
    lineno: int = 0

    @property
    def label(self) -> str:
        env = "".join(f" [{k}={v}]" for k, v in self.env.items())
        return f"{self.crate}::{self.target}{env}"


def parse(text: str) -> list[Entry]:
    """Parse the list format documented in integration-tier.txt."""
    entries = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tok = line.split()
        if len(tok) < 2:
            raise ValueError(f"line {n}: need `<crate> <target> ...`: {raw!r}")
        e = Entry(crate=tok[0], target=tok[1], lineno=n)
        for t in tok[2:]:
            if t in ("serial", "parallel"):
                if e.mode:
                    raise ValueError(f"line {n}: two thread modes")
                e.mode = t
            elif t.startswith("env="):
                k, sep, v = t[4:].partition("=")
                if not sep or not k:
                    raise ValueError(f"line {n}: bad {t!r}, want env=KEY=VALUE")
                e.env[k] = v
            elif re.fullmatch(r"[A-Za-z_][\w:]*", t):
                e.names.append(t)
            else:
                raise ValueError(f"line {n}: unrecognised token {t!r}")
        if len(set(e.names)) != len(e.names):
            raise ValueError(f"line {n}: a test name is listed twice")
        entries.append(e)
    seen = {}
    for e in entries:
        key = (e.crate, e.target, tuple(sorted(e.env.items())), tuple(e.names))
        if key in seen:
            raise ValueError(f"line {e.lineno}: duplicates line {seen[key]}")
        seen[key] = e.lineno
    return entries


def test_sources(root: Path, e: Entry) -> list[Path]:
    """The files compiled into an integration test binary that live under
    tests/: the stem itself plus the modules it declares (one level)."""
    tests = root / "crates" / e.crate / "tests"
    main = tests / f"{e.target}.rs"
    if not main.is_file():
        return []
    out = [main]
    for path_attr, name in MOD_DECL.findall(main.read_text(errors="replace")):
        cands = (
            [tests / path_attr]
            if path_attr
            else [tests / f"{name}.rs", tests / name / "mod.rs"]
        )
        for c in cands:
            if c.is_file():
                out.append(c)
                if c.name == "mod.rs":
                    out += sorted(p for p in c.parent.glob("*.rs") if p != c)
    return out


def uses_pool(root: Path, e: Entry) -> bool:
    if e.target == "lib":
        return False
    return any(
        POOL_API.search(p.read_text(errors="replace")) for p in test_sources(root, e)
    )


def is_serial(root: Path, e: Entry) -> bool:
    if e.mode:
        return e.mode == "serial"
    return uses_pool(root, e)


def static_problems(root: Path, e: Entry) -> list[str]:
    """Missing files or test names, found without compiling anything."""
    crate_dir = root / "crates" / e.crate
    if not (crate_dir / "Cargo.toml").is_file():
        return [f"no crate {e.crate}"]
    if e.target == "lib":
        files = sorted((crate_dir / "src").rglob("*.rs"))
        if not e.names:
            return ["a `lib` entry must name its tests (the whole lib is not fast)"]
    else:
        files = test_sources(root, e)
        if not files:
            return [f"no file crates/{e.crate}/tests/{e.target}.rs"]
    text = "\n".join(p.read_text(errors="replace") for p in files)
    probs = []
    for name in e.names:
        leaf = name.rsplit("::", 1)[-1]
        if not re.search(rf"\bfn\s+{re.escape(leaf)}\s*\(", text):
            probs.append(f"test {name} is not defined in the {e.target} sources")
    return probs


def run_command(e: Entry, serial: bool, cargo: str) -> list[str]:
    target = ["--lib"] if e.target == "lib" else ["--test", e.target]
    cmd = [cargo, "test", "-p", e.crate, *target, "--no-fail-fast", "--"]
    if e.names:
        cmd += ["--exact", *e.names, "--include-ignored"]
    cmd.append(f"--test-threads={1 if serial else PARALLEL_TEST_THREADS}")
    return cmd


def run_env(e: Entry, serial: bool) -> dict[str, str]:
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    # Never more than TOTAL_THREADS compute threads in flight.
    per_test = TOTAL_THREADS if serial else TOTAL_THREADS // PARALLEL_TEST_THREADS
    env.setdefault("RAYON_NUM_THREADS", str(per_test))
    env.update(e.env)
    return env


def classify(out: str, rc: int, e: Entry) -> tuple[bool, str]:
    """(passed, one-line detail) for one entry's cargo test output."""
    results = RESULT.findall(out)
    if not results:
        if "could not compile" in out or re.search(r"^error(\[E\d+\])?:", out, re.M):
            return False, "compile error"
        return False, f"no test ran (rc {rc})"
    passed = sum(int(r[1]) for r in results)
    failed = sum(int(r[2]) for r in results)
    outcomes = dict((m.group(1), m.group(2)) for m in TEST_LINE.finditer(out))
    if failed or rc != 0:
        bad = [t for t, s in outcomes.items() if s == "FAILED"]
        return False, f"{failed} failed: {' '.join(bad) or '(see log)'} (rc {rc})"
    if e.names:
        missing = [n for n in e.names if outcomes.get(n) != "ok"]
        if missing or passed != len(e.names):
            return False, (
                f"{passed} of {len(e.names)} named tests ran;"
                f" not run: {' '.join(missing) or '?'}"
            )
    elif passed == 0:
        return False, "the binary ran no test"
    return True, f"{passed} passed"


def run_one(cmd, cwd, env, timeout):
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out, False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        return -9, out or "", True
    except KeyboardInterrupt:
        os.killpg(proc.pid, signal.SIGTERM)
        raise


def build(entries, root, cargo, jobs, log_dir):
    """One `cargo test --no-run` per crate. Returns {crate: error or None}."""
    by_crate: dict[str, list[Entry]] = {}
    for e in entries:
        by_crate.setdefault(e.crate, []).append(e)
    errors = {}
    for crate, es in by_crate.items():
        targets = []
        for t in dict.fromkeys(e.target for e in es):
            targets += ["--lib"] if t == "lib" else ["--test", t]
        cmd = [cargo, "test", "--no-run", "-j", str(jobs), "-p", crate, *targets]
        t0 = time.monotonic()
        rc, out, _ = run_one(cmd, root, dict(os.environ), None)
        (log_dir / f"build-{crate}.log").write_text(out)
        dt = time.monotonic() - t0
        errors[crate] = (
            None if rc == 0 else f"build failed (rc {rc}), see build-{crate}.log"
        )
        print(
            f"  build {crate:<18} {dt:7.1f}s  {'ok' if rc == 0 else 'FAILED'}",
            flush=True,
        )
    return errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, default=HERE.parent, help="checkout to test")
    ap.add_argument("--list-file", type=Path, default=DEFAULT_LIST)
    ap.add_argument(
        "--list", action="store_true", help="print the plan, check it, run nothing"
    )
    ap.add_argument("--filter", help="only entries whose crate::target contains this")
    ap.add_argument("--cargo", default="cargo")
    ap.add_argument(
        "--jobs", type=int, default=int(os.environ.get("INTEGRATION_TIER_JOBS", "6"))
    )
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per entry")
    ap.add_argument(
        "--log-dir", type=Path, help="default: <root>/target/integration-tier-logs"
    )
    ap.add_argument("--no-build", action="store_true", help="skip the prebuild step")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    try:
        entries = parse(args.list_file.read_text())
    except ValueError as exc:
        print(f"{args.list_file}: {exc}", file=sys.stderr)
        return 2
    if args.filter:
        entries = [e for e in entries if args.filter in e.label]

    problems = {e.lineno: static_problems(root, e) for e in entries}
    bad_static = {n: p for n, p in problems.items() if p}

    if args.list:
        for e in entries:
            serial = is_serial(root, e)
            why = e.mode or ("pool detected" if serial else "no pool")
            print(f"{e.label}  ({'serial' if serial else 'parallel'}: {why})")
            print("    " + shlex.join(run_command(e, serial, args.cargo)))
            for p in problems[e.lineno]:
                print(f"    PROBLEM: {p}")
        print(f"{len(entries)} entries, {len(bad_static)} with problems")
        return 1 if bad_static else 0

    log_dir = (args.log_dir or root / "target" / "integration-tier-logs").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(
        ["git", "-C", str(root), "log", "-1", "--format=%h %s"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(f"integration tier: {len(entries)} entries on {root} at {head}")
    print(f"logs: {log_dir}")
    t_start = time.monotonic()
    build_err = {}
    if not args.no_build:
        print("-- build (cargo test --no-run, one call per crate)")
        build_err = build(entries, root, args.cargo, args.jobs, log_dir)
    t_built = time.monotonic()

    print("-- run (one cargo test process per test binary)")
    failures = 0
    for i, e in enumerate(entries, 1):
        serial = is_serial(root, e)
        tag = "serial" if serial else "parallel"
        if bad_static.get(e.lineno):
            ok, detail, dt = False, "; ".join(bad_static[e.lineno]), 0.0
        elif build_err.get(e.crate):
            ok, detail, dt = False, build_err[e.crate], 0.0
        else:
            cmd = run_command(e, serial, args.cargo)
            t0 = time.monotonic()
            rc, out, timed_out = run_one(cmd, root, run_env(e, serial), args.timeout)
            dt = time.monotonic() - t0
            log = log_dir / f"{i:02d}-{e.crate}-{e.target}.log"
            log.write_text(f"$ {shlex.join(cmd)}\n{out}")
            if timed_out:
                ok, detail = False, f"timeout after {args.timeout:.0f}s"
            else:
                ok, detail = classify(out, rc, e)
            if not ok:
                detail += f"  [log {log.name}]"
        failures += not ok
        print(
            f"{'PASS' if ok else 'FAIL'} {dt:7.1f}s  {e.label}  {detail}  ({tag})",
            flush=True,
        )
    t_end = time.monotonic()
    print(
        f"-- {len(entries) - failures} of {len(entries)} entries passed;"
        f" build {t_built - t_start:.0f}s, run {t_end - t_built:.0f}s,"
        f" total {t_end - t_start:.0f}s"
    )
    print("RESULT: " + ("PASS" if failures == 0 else f"FAIL ({failures} entries)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
