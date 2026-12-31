#!/usr/bin/env python3
"""No test may skip, or return early, because the terf/terfc tables are missing.

The tables are committed in `terf-tables/`. A Rust test that needs them calls
`ferric_testkit::paths::use_terf_tables()`, which finds that directory and
panics when it holds no tables; a Python test relies on the conftest of
`crates/ferric-python/tests`, which points FERRIC_TERF_TABLE_DIR at it. A test
that reads FERRIC_TERF_TABLE_DIR itself and returns when it is unset, or that
branches on `is_ok()`, `is_err()` or `.ok()?`, passes in CI without running.

This reads every Rust file under crates/ with a `#[test]`, ignored ones
included (the weekly job runs those), and every tracked Python test file, and
lists each place that names the variable next to one of those patterns.

    python3 scripts/check_terf_tests_never_skip.py

Exit status 1, and `path:line` for each place, when any is found.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VAR = "FERRIC_TERF_TABLE_DIR"
VAR_READ = rf'std::env::var\("{VAR}"\)'

# The variable decides what runs: `.is_ok()`, `.ok()`, a chain on the next line,
# a `let Ok(..) = .. else`, or a printed skip notice that names the tables.
RUST_SKIP = re.compile(
    rf"{VAR_READ}\s*\.\s*(?:is_ok|ok)\b"
    rf"|{VAR_READ}\s*\n\s*\.\s*map\("
    rf"|let\s+(?:Ok|Err)\([^)]*\)\s*=\s*{VAR_READ}\s*else"
    r"|(?:eprintln|println)!\(\s*\"(?i:skip)[^\"]*(?i:terf)"
)
# `if var(..).is_err() { set_var(repo) }` falls back to the repository tables and
# goes on: fine. `if var(..).is_err() { ...; return; }` is a skip.
RUST_IS_ERR = re.compile(
    rf"{VAR_READ}\s*\.\s*is_err\(\)\s*\{{(?P<body>.{{0,300}})", re.DOTALL
)
PY_SKIP = re.compile(r"skipif\([^)]*TERF_TABLE_DIR", re.DOTALL)
TEST_ATTR = re.compile(r"^\s*#\[test\]", re.MULTILINE)


def tracked(*patterns: str) -> list[Path]:
    out = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", *patterns],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\n")
    return [REPO / p for p in out if p]


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def check_rust(path: Path) -> list[str]:
    text = path.read_text()
    if VAR not in text or not TEST_ATTR.search(text):
        return []
    hits = [m.start() for m in RUST_SKIP.finditer(text)]
    for m in RUST_IS_ERR.finditer(text):
        body = m.group("body")
        ret, fallback = body.find("return"), body.find("set_var")
        if ret >= 0 and (fallback < 0 or ret < fallback):
            hits.append(m.start())
    return [f"{path.relative_to(REPO)}:{line_of(text, h)}" for h in hits]


def check_python(path: Path) -> list[str]:
    text = path.read_text()
    return [
        f"{path.relative_to(REPO)}:{line_of(text, m.start())}"
        for m in PY_SKIP.finditer(text)
    ]


def main() -> int:
    found = []
    for p in tracked("crates/*.rs"):
        found += check_rust(p)
    for p in tracked("crates/*.py"):
        found += check_python(p)
    if not found:
        return 0
    print(
        "These tests skip, or return early, when the terf tables are missing.\n"
        "Call `ferric_testkit::paths::use_terf_tables()` (it finds terf-tables/\n"
        "and panics when it has none); in Python the conftest does that:",
        file=sys.stderr,
    )
    for f in sorted(set(found)):
        print(f"  {f}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
