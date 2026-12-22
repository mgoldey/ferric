#!/usr/bin/env python3
"""No test may skip, or return early, because the terf/terfc tables are missing.

The tables are committed in `terf-tables/`. A Rust test that needs them calls
`ferric_testkit::paths::use_terf_tables()`, which finds that directory and
panics when it holds no tables; a Python test relies on the conftest of
`crates/ferric-python/tests`, which points FERRIC_TERF_TABLE_DIR at it. A test
that reads FERRIC_TERF_TABLE_DIR itself and returns when it is unset, or that
branches on `is_ok()`, `is_err()` or `.ok()?`, passes in CI without running.

This reads every non-ignored Rust `#[test]` (with the helper functions written
before and between tests) and every tracked Python test file, and lists each
place that names the variable next to one of those patterns. `#[ignore]`d
probes and files gated on a cargo feature are left out: they run by hand.

    python3 scripts/check_terf_tests_never_skip.py

Exit status 1, and `path:line` for each place, when any is found.
"""

from __future__ import annotations

import itertools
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
# Files that lane/terf-data-package converts (its own diff). Delete this set
# when that lane has merged; nothing else may be added to it.
CONVERTED_BY_TERF_DATA_PACKAGE = frozenset(
    {
        "crates/ferric-integrals/tests/terfc_base_validation.rs",
        "crates/ferric-integrals/tests/terfc_schwarz_screening.rs",
        "crates/ferric-integrals/tests/terfc_series_anchors.rs",
        "crates/ferric-mp2/src/scs_2terfc_gradient.rs",
    }
)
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


def is_ignored(text: str, start: int) -> bool:
    """`#[ignore` between this `#[test]` and its `fn`, or just above it."""
    fn = text.find("fn ", start)
    above = text[max(0, start - 160) : start].splitlines()[-2:]
    return "#[ignore" in text[start:fn] or any("#[ignore" in a for a in above)


def check_rust(path: Path) -> list[str]:
    text = path.read_text()
    if VAR not in text or "#![cfg(feature" in text:
        return []
    starts = [m.start() for m in TEST_ATTR.finditer(text)]
    # Chunks: the text before the first test, then each test with the code up to
    # the next one. Ignored tests are skipped; their helpers go with them.
    bounds = [0, *starts, len(text)]
    has_live_test = any(not is_ignored(text, st) for st in starts)
    found = []
    for i, (a, b) in enumerate(itertools.pairwise(bounds)):
        if i > 0 and is_ignored(text, a):
            continue
        if i == 0 and not has_live_test:
            continue
        hits = [m.start() for m in RUST_SKIP.finditer(text, a, b)]
        for m in RUST_IS_ERR.finditer(text, a, b):
            body = m.group("body")
            ret, fallback = body.find("return"), body.find("set_var")
            if ret >= 0 and (fallback < 0 or ret < fallback):
                hits.append(m.start())
        found += [f"{path.relative_to(REPO)}:{line_of(text, h)}" for h in hits]
    return found


def check_python(path: Path) -> list[str]:
    text = path.read_text()
    return [
        f"{path.relative_to(REPO)}:{line_of(text, m.start())}"
        for m in PY_SKIP.finditer(text)
    ]


def main() -> int:
    found = []
    for p in tracked("crates/*.rs"):
        if str(p.relative_to(REPO)) not in CONVERTED_BY_TERF_DATA_PACKAGE:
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
