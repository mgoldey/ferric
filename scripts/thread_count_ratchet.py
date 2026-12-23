#!/usr/bin/env python3
"""Ratchet on reads of the thread count and of free memory: a listed file's
count can only go down.

No reported number and no memory refusal may depend on the core count. A
budget-derived width, a charge in a hard memory check, a tier decision or a
summation grouping that reads the number of threads breaks that rule, and a
search cannot tell such a read from a harmless one (a schedule, a timing
report). So every read outside the files that own threading is listed in
scripts/thread_count_allowlist.json with its count, its class and the reason
it is harmless, and a new one fails until it is removed or argued for in
review. `ferric_core::exec` is the shared way to size a fan-out: admit
at one worker, then widen into the rest of the budget.

The same holds for the memory that happens to be free. A route, a precision, a
subspace or the length of a summation block comes from the shape and
`ferric_core::memory::numeric_budget(explicit)`; what is free decides only
whether a job is admitted and where a tensor lives.

Three checks over the non-comment text of `crates/*/src/**/*.rs` (tests inside
those files included):

  * reads: lines with `current_num_threads`, `available_parallelism`,
    `physical_cores`, `blas_max_threads`, `effective_blas_threads` or
    `.rayon_threads(`;
  * reductions: rayon chains with a `sum`, `product`, `fold` or `reduce` (or a
    `try_`/`_with` form) before any `collect`. Rayon splits adaptively, so the
    grouping of a floating-point sum follows the pool and the timing. Collect
    the terms and add them in index order, or use
    `ferric_scf::reduce::grouped_deterministic_sum`. Integer sums and maxima
    are fine and are listed;
  * memory: `resolve_budget(None)` and `resolve_budget_bytes(None)` (an unset
    budget is what the OS had free, and a set one is ignored),
    `budget_left_now(None)`, `available_budget_now` and `available_bytes` /
    `global_available_bytes`.

Classes: A schedule or worker count only; B soft charge, storage tier or
warning (the tiers are bitwise equal); C can refuse a job, open; D can move a
number, open; H a hard memory check; N the live fallback of a numerical choice,
printed and recorded with `ferric_core::memory::choices`; R reporting; T test
code.

A file over its count, or not listed, fails. A file UNDER its count prints a
notice (exit 0, so two PRs that each lower one file cannot turn main red);
`--strict` makes it fatal, for local use. `--update` lowers counts and drops
files that reached zero; it never raises a count or adds a file, so a new row
is always written by hand, with its reason.

Usage:
    python3 scripts/thread_count_ratchet.py            # check
    python3 scripts/thread_count_ratchet.py --strict   # also fail if under
    python3 scripts/thread_count_ratchet.py --update   # lower only
    python3 scripts/thread_count_ratchet.py --list     # every site found
    python3 scripts/thread_count_ratchet.py --root DIR # other checkout

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ALLOWLIST_REL = "scripts/thread_count_allowlist.json"
CLASSES = "ABCDHNRT"

KINDS = ("reads", "reductions", "memory")
LABEL = {
    "reads": "thread-count reads",
    "reductions": "thread-count reductions",
    "memory": "free-memory reads",
}

# The files that own the budget and the pools.
FREE_MEMORY = re.compile(
    r"crates/ferric-core/src/(?:memory(?:\.rs|/.*)|exec(?:\.rs|/width\.rs)|gpu/pool\.rs)"
)

# The files that own threading: they set pools up, or are the shared helper.
FREE = {
    "crates/ferric-core/src/blas_threads.rs",
    "crates/ferric-core/src/parallel.rs",
    "crates/ferric-core/src/exec.rs",
    "crates/ferric-core/src/exec/width.rs",
    "crates/ferric-integrals/src/engine_pool.rs",
    "crates/ferric-cli/src/bin/ferric-batch.rs",
    "crates/ferric-cli/src/mpi_launch.rs",
}

# No `(` after the free functions: passing one as a value is a read too. `use`
# lines are skipped below.
READ = re.compile(
    r"\b(?:current_num_threads|available_parallelism|physical_cores"
    r"|blas_max_threads|effective_blas_threads)\b|\.rayon_threads\s*\("
)
MEMORY = re.compile(
    r"\b(?:resolve_budget(?:_bytes)?|budget_left_now)\s*\(\s*None\b"
    r"|(?<!fn )\b(?:available_budget_now|(?:global_)?available_bytes)\b"
)
IMPORT = re.compile(r"\s*(?:pub(?:\([^)]*\))?\s+)?use\s")
CHAIN_START = re.compile(
    r"\b(?:into_par_iter|par_iter|par_iter_mut|par_bridge|par_drain"
    r"|par_r?chunks\w*|par_windows|par_split\w*|par_chunk_by\w*)\s*\("
)
METHOD = re.compile(r"\s*\??\s*\.\s*([A-Za-z_]\w*)\s*")
REDUCERS = {
    "sum",
    "product",
    "fold",
    "fold_with",
    "fold_chunks",
    "fold_chunks_with",
    "reduce",
    "reduce_with",
    "try_fold",
    "try_fold_with",
    "try_reduce",
    "try_reduce_with",
}
# Comments, strings and char literals, blanked so offsets and lines are kept.
# A lifetime (`'a`) is not a char literal: a literal closes after one
# (possibly escaped) character.
SKIP = re.compile(
    r"//[^\n]*"
    r"|/\*.*?\*/"
    r'|\bb?r(?P<h>#*)".*?"(?P=h)'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\(?:x[0-9a-fA-F]{2}|u\{[^}]*\}|.)|[^\\'])'",
    re.DOTALL,
)


def code_only(text: str) -> str:
    return SKIP.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)


def close_of(code: str, i: int) -> int:
    """Offset just past the bracket that closes the one at `i`."""
    depth = 0
    for j in range(i, len(code)):
        if code[j] in "([{":
            depth += 1
        elif code[j] in ")]}":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(code)


def skip_turbofish(code: str, i: int) -> int:
    if not code.startswith("::", i):
        return i
    i = code.index("<", i)
    depth = 0
    for j in range(i, len(code)):
        if code[j] == "<":
            depth += 1
        elif code[j] == ">" and code[j - 1] != "-":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(code)


def chain_reducer(code: str, i: int) -> tuple[str, int] | None:
    """The first reducer of the parallel chain whose argument list opens at
    `i`, with its offset; None when the chain collects or ends first."""
    while True:
        i = close_of(code, i)
        m = METHOD.match(code, i)
        if not m:
            return None
        name = m.group(1)
        if name in REDUCERS:
            return name, m.start(1)
        i = skip_turbofish(code, m.end())
        while i < len(code) and code[i].isspace():
            i += 1
        if name.startswith("collect") or i >= len(code) or code[i] != "(":
            return None


def scan_text(text: str) -> tuple[list[int], list[tuple[int, str]], list[int]]:
    """(lines that read the thread count, [(line, reducer)] of the unordered
    parallel reductions, lines that read free memory)."""
    code = code_only(text)
    reads = [
        n
        for n, line in enumerate(code.split("\n"), 1)
        if READ.search(line) and not IMPORT.match(line)
    ]
    source = code.split("\n")
    at = (code.count("\n", 0, m.start()) for m in MEMORY.finditer(code))
    memory = [n + 1 for n in at if not IMPORT.match(source[n])]
    reductions = {}
    for m in CHAIN_START.finditer(code):
        hit = chain_reducer(code, m.end() - 1)
        if hit:
            reductions[hit[1]] = hit[0]
    lines = [(code.count("\n", 0, at) + 1, r) for at, r in sorted(reductions.items())]
    return reads, lines, memory


def scan(root: Path) -> dict[str, dict[str, list[str]]]:
    """{kind: {file: [site, ...]}} for every kind of `KINDS`."""
    found: dict[str, dict[str, list[str]]] = {k: {} for k in KINDS}
    for p in sorted(root.glob("crates/*/src/**/*.rs")):
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        reads, reductions, memory = scan_text(text)
        if reads and rel not in FREE:
            found["reads"][rel] = [f"{rel}:{n}" for n in reads]
        if reductions:
            found["reductions"][rel] = [f"{rel}:{n} .{r}(..)" for n, r in reductions]
        if memory and not FREE_MEMORY.fullmatch(rel):
            found["memory"][rel] = [f"{rel}:{n}" for n in memory]
    return found


def load(root: Path) -> dict:
    p = root / ALLOWLIST_REL
    data = json.loads(p.read_text()) if p.is_file() else {}
    return {k: data.get(k, {}) for k in KINDS}


def bad_rows(allow: dict) -> list[str]:
    """Rows without a positive count, a known class or a reason."""
    out = []
    for kind, rows in allow.items():
        for rel, row in rows.items():
            cls = row.get("class", "")
            if (
                not isinstance(row.get("count"), int)
                or row["count"] < 1
                or not cls
                or any(c not in CLASSES for c in cls)
                or not row.get("reason", "").strip()
            ):
                out.append(
                    f"{ALLOWLIST_REL}: {kind} row {rel} needs a count >= 1, a "
                    f"class of letters from {CLASSES} and a reason"
                )
    return out


ADVICE = {
    "reads": (
        "Size the fan-out with ferric_core::exec (admit at one worker, "
        "widen into the budget) and keep widths, tiers and hard memory checks "
        "off the thread count."
    ),
    "reductions": (
        "Collect the terms and add them in index order, or use "
        "ferric_scf::reduce::grouped_deterministic_sum."
    ),
    "memory": (
        "Take routes, precisions, subspaces and block lengths from "
        "ferric_core::memory::numeric_budget(explicit); pass the user's budget in "
        "place of None; use free memory only to admit or to pick a storage tier."
    ),
}


def lowered(allow: dict, found: dict) -> dict:
    """`allow` with every count lowered to what is found; never raised."""
    out = {}
    for kind, rows in allow.items():
        out[kind] = {}
        for rel, row in sorted(rows.items()):
            n = min(row["count"], len(found[kind].get(rel, [])))
            if n:
                out[kind][rel] = {**row, "count": n}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--update", action="store_true", help="lower the counts")
    ap.add_argument(
        "--strict", action="store_true", help="also fail when a file is under its count"
    )
    ap.add_argument("--list", action="store_true", help="print every site and exit")
    args = ap.parse_args(argv)
    root = args.root

    found = scan(root)
    if args.list:
        for kind, files in found.items():
            print(f"{kind}:")
            for sites in files.values():
                for s in sites:
                    print("  " + s)
        return 0

    allow = load(root)
    errors = bad_rows(allow)
    if args.update and not errors:
        allow = lowered(allow, found)
        path = root / ALLOWLIST_REL
        data = json.loads(path.read_text()) if path.is_file() else {}
        path.write_text(json.dumps({**data, **allow}, indent=2) + "\n")

    notes = []
    if not errors:
        for kind, files in found.items():
            for rel in sorted(set(files) | set(allow[kind])):
                sites = files.get(rel, [])
                n, limit = len(sites), allow[kind].get(rel, {}).get("count", 0)
                if n > limit:
                    errors.append(
                        f"{rel}: {n} {LABEL[kind]} > {limit} allowed. "
                        + ADVICE[kind]
                        + "\n  "
                        + "\n  ".join(sites)
                    )
                elif n < limit:
                    notes.append(
                        f"{rel}: {n} {LABEL[kind]} < {limit} allowed. Good: lock "
                        "it in with `python3 scripts/thread_count_ratchet.py --update`."
                    )
    if args.strict:
        errors += notes
        notes = []
    for x in notes:
        print("NOTE:", x)
    for x in errors:
        print("FAIL:", x)
    if errors:
        return 1
    totals = ", ".join(
        f"{sum(map(len, f.values()))} {k} in {len(f)} files" for k, f in found.items()
    )
    print(f"thread-count ratchet: OK ({totals})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
