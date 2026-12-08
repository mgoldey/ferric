#!/usr/bin/env python3
"""Ratchet on `clippy::too_many_arguments` allows: the count can only go down.

Two halves, both needed:

  * The compiler half. `[workspace.lints.clippy] too_many_arguments` must not be
    "allow" (root Cargo.toml), and no member manifest may override it, so
    `cargo clippy -- -D warnings` rejects any NEW function over clippy's
    7-argument limit unless it carries an item-level
    `#[allow(clippy::too_many_arguments)]`.
  * The counting half (this script). It counts those item-level allows per
    crate and compares them with scripts/too_many_arguments_baseline.json. A
    crate over its baseline fails: the fix is to bundle the arguments into a
    struct, not to raise the baseline. A crate UNDER its baseline only prints
    a notice with the `--update-baseline` command (exit 0, so two PRs that
    each lower the same crate cannot turn main red after a clean merge);
    `--strict` makes it fatal, for local use.

Counted: `#[allow(...)]`, `#[expect(...)]` and the same inside
`#[cfg_attr(..., allow(...))]`, with the lint anywhere in the list. Always an
error: a crate-level (`#![...]`) allow of the lint (it would hide every new
offender), and an item- or crate-level allow of the `clippy::complexity` or
`clippy::all` groups (they contain the lint).

Where the new allows are. When a crate is over its baseline, the failure
lists every allow site added since the merge-base with --base-ref (default
origin/main) as file:line and function, so a lane sees its own additions
rather than a bare per-crate count. `--diff-base REF` compares with REF
instead of the baseline file: it lists each added site (with `--blame`, the
commit that added it) and fails if any crate's count grew since REF. Run it in
a lane against the merge-base; it reads git objects only and takes a second.

Usage:
    python3 scripts/too_many_arguments_ratchet.py                  # check
    python3 scripts/too_many_arguments_ratchet.py --diff-base "$(git merge-base HEAD origin/main)" --blame
    python3 scripts/too_many_arguments_ratchet.py --strict         # also fail if under
    python3 scripts/too_many_arguments_ratchet.py --update-baseline  # lower only
    python3 scripts/too_many_arguments_ratchet.py --root DIR       # other checkout

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

LINT = "clippy::too_many_arguments"
BASELINE_REL = "scripts/too_many_arguments_baseline.json"

# Any attribute, inner or outer, possibly spanning lines. The lint lists are
# then pulled out of every `allow(...)` / `expect(...)` in it, which covers
# `#[cfg_attr(feature = "x", allow(...))]` too.
ATTR = re.compile(r"#(?P<bang>!?)\[(?P<body>[^\]]*)\]", re.S)
LINT_LIST = re.compile(r"\b(?:allow|expect)\(([^()]*)\)")
GROUPS = ("clippy::complexity", "clippy::all")
LINE_COMMENT = re.compile(r"//[^\n]*")
FN_NAME = re.compile(r"\bfn\s+([A-Za-z_]\w*)")


def crate_of(rel: str) -> str:
    parts = rel.split("/")
    if parts[0] == "crates":
        return parts[1]
    return parts[0]


def wanted(rel: str) -> bool:
    parts = rel.split("/")
    # Never descend into build output kept inside the tree.
    return (
        parts[0] in ("crates", "benchmarks")
        and rel.endswith(".rs")
        and "target" not in parts
    )


def rust_files(root: Path):
    """(repo-relative path, text) of every counted file in a checkout."""
    for top in ("crates", "benchmarks"):
        base = root / top
        if base.is_dir():
            for p in sorted(base.rglob("*.rs")):
                rel = p.relative_to(root).as_posix()
                if wanted(rel):
                    yield rel, p.read_text(encoding="utf-8", errors="replace")


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout


def rust_files_at(root: Path, ref: str):
    """(path, text) of every counted file at commit `ref`, from git objects."""
    listing = git(
        root,
        "ls-tree",
        "-r",
        "-z",
        "--format=%(objectname) %(path)",
        ref,
        "--",
        "crates",
        "benchmarks",
    )
    items = [x.split(" ", 1) for x in listing.split("\0") if x]
    items = [(oid, rel) for oid, rel in items if wanted(rel)]
    proc = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input="".join(f"{oid}\n" for oid, _ in items).encode(),
        check=True,
        capture_output=True,
    )
    out, pos = proc.stdout, 0
    for _, rel in items:
        header_end = out.index(b"\n", pos)
        size = int(out[pos:header_end].split()[2])
        body = out[header_end + 1 : header_end + 1 + size]
        pos = header_end + 1 + size + 1
        yield rel, body.decode("utf-8", errors="replace")


def scan(files):
    """Return ([(crate, path, line, fn) of every item-level allow],
    [crate-level allow locations], [group-allow locations])."""
    sites: list[tuple[str, str, int, str]] = []
    crate_level: list[str] = []
    groups: list[str] = []
    for rel, raw in files:
        text = LINE_COMMENT.sub("", raw)
        for m in ATTR.finditer(text):
            lints = [
                x.strip()
                for lm in LINT_LIST.finditer(m.group("body"))
                for x in lm.group(1).split(",")
            ]
            line = text.count(chr(10), 0, m.start()) + 1
            loc = f"{rel}:{line}"
            for g in GROUPS:
                if g in lints:
                    groups.append(f"{loc} ({g})")
            if LINT not in lints:
                continue
            if m.group("bang"):
                crate_level.append(loc)
            else:
                fn = FN_NAME.search(text, m.end())
                sites.append((crate_of(rel), rel, line, fn.group(1) if fn else "?"))
    return sites, crate_level, groups


def per_crate(sites) -> dict[str, int]:
    return dict(Counter(s[0] for s in sites))


def count(root: Path):
    """Return ({crate: item-level allows}, [crate-level allow locations],
    [group-allow locations]) for a checkout."""
    sites, crate_level, groups = scan(rust_files(root))
    return per_crate(sites), crate_level, groups


def added_sites(current, base):
    """Sites in `current` with no counterpart in `base`, matched by
    (path, function) as a multiset, so moved lines are not "added"."""
    left = Counter((s[1], s[3]) for s in base)
    out = []
    for s in current:
        k = (s[1], s[3])
        if left[k]:
            left[k] -= 1
        else:
            out.append(s)
    return out


def blame(root: Path, rel: str, line: int) -> str:
    try:
        out = git(root, "blame", "--porcelain", "-L", f"{line},{line}", "--", rel)
    except subprocess.CalledProcessError:
        return "?"
    sha = out.split(None, 1)[0]
    if set(sha) == {"0"}:
        return "uncommitted"
    subject = git(root, "log", "-1", "--format=%h %s", sha).strip()
    return subject


def describe(root: Path, sites, with_blame: bool) -> list[str]:
    lines = []
    for crate, rel, line, fn in sorted(sites):
        extra = f"  ({blame(root, rel, line)})" if with_blame else ""
        lines.append(f"  {rel}:{line} fn {fn}{extra}")
    return lines


def merge_base(root: Path, ref: str) -> str | None:
    try:
        return git(root, "merge-base", "HEAD", ref).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def lint_config_problems(root: Path):
    """Manifest settings that would switch the compiler half off."""
    problems = []
    manifests = [root / "Cargo.toml", *sorted((root / "crates").glob("*/Cargo.toml"))]
    for mf in manifests:
        if not mf.is_file():
            continue
        for n, line in enumerate(mf.read_text().splitlines(), 1):
            s = line.split("#", 1)[0].strip()
            if re.match(
                r"too_many_arguments\s*=\s*(\"allow\"|\{[^}]*level\s*=\s*\"allow\")", s
            ):
                problems.append(f"{mf.relative_to(root)}:{n}: {s}")
    return problems


def load_baseline(root: Path) -> dict[str, int]:
    p = root / BASELINE_REL
    if not p.is_file():
        return {}
    return {k: int(v) for k, v in json.loads(p.read_text())["crates"].items()}


def write_baseline(root: Path, counts: dict[str, int]):
    data = {
        "_comment": (
            "Item-level #[allow(clippy::too_many_arguments)] per crate. Only ever "
            "lowered: scripts/too_many_arguments_ratchet.py --update-baseline."
        ),
        "crates": dict(sorted(counts.items())),
    }
    (root / BASELINE_REL).write_text(json.dumps(data, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="also fail when a crate is under its baseline",
    )
    ap.add_argument(
        "--diff-base",
        metavar="REF",
        help="compare with commit REF instead of the baseline file and list each added allow",
    )
    ap.add_argument(
        "--base-ref",
        default="origin/main",
        help="on failure, list allows added since the merge-base with this ref (default origin/main)",
    )
    ap.add_argument(
        "--blame",
        action="store_true",
        help="name the commit that added each listed allow",
    )
    args = ap.parse_args(argv)
    root = args.root

    sites, crate_level, groups = scan(rust_files(root))
    counts = per_crate(sites)

    if args.diff_base:
        return diff_base_mode(root, args.diff_base, sites, args.blame)
    base = load_baseline(root)
    errors = []

    for loc in crate_level:
        errors.append(
            f"crate-level allow of {LINT} at {loc}: convert it to item-level allows"
        )
    for loc in groups:
        errors.append(
            f"allow of a clippy group that contains {LINT} at {loc}: allow the specific lints instead"
        )
    for p in lint_config_problems(root):
        errors.append(f"{LINT} is allowed in a manifest: {p}")

    if args.update_baseline:
        raised = {
            c: (base.get(c, 0), n) for c, n in counts.items() if n > base.get(c, 0)
        }
        if base or (root / BASELINE_REL).exists():
            for c, (old, new) in sorted(raised.items()):
                errors.append(
                    f"{c}: {new} allows exceeds baseline {old}; --update-baseline only lowers"
                )
        if errors:
            for e in errors:
                print("FAIL:", e)
            return 1
        new = {c: n for c, n in counts.items() if n > 0}
        write_baseline(root, new)
        print(f"baseline written: {sum(new.values())} allows in {len(new)} crates")
        return 0

    for c in sorted(set(counts) | set(base)):
        n, b = counts.get(c, 0), base.get(c, 0)
        if n > b:
            errors.append(
                f"{c}: {n} #[allow({LINT})] > baseline {b}. Bundle the arguments "
                "into a struct instead of adding an allow."
            )
        elif n < b:
            msg = (
                f"{c}: {n} < baseline {b}. Good: lock it in with "
                "`python3 scripts/too_many_arguments_ratchet.py --update-baseline`."
            )
            if args.strict:
                errors.append(msg)
            else:
                print("NOTE:", msg)
    if errors:
        for e in errors:
            print("FAIL:", e)
        over = {c for c in counts if counts[c] > base.get(c, 0)}
        mb = merge_base(root, args.base_ref) if over else None
        if mb:
            base_sites, _, _ = scan(rust_files_at(root, mb))
            new = [s for s in added_sites(sites, base_sites) if s[0] in over]
            print(
                f"allows added since the merge-base with {args.base_ref} ({mb[:9]}) in the crates over baseline:"
            )
            print(
                "\n".join(describe(root, new, args.blame))
                or "  (none: the excess predates the merge-base)"
            )
        elif over:
            print(
                f"(no merge-base with {args.base_ref}; run with --diff-base REF to list the new sites)"
            )
        return 1
    print(
        f"too_many_arguments ratchet: OK ({sum(counts.values())} allows in {len(counts)} crates)"
    )
    return 0


def diff_base_mode(root: Path, ref: str, sites, with_blame: bool) -> int:
    """Counts and added sites relative to commit `ref`; fail if a crate grew."""
    base_sites, _, _ = scan(rust_files_at(root, ref))
    now, then = per_crate(sites), per_crate(base_sites)
    added = added_sites(sites, base_sites)
    removed = added_sites(base_sites, sites)
    grew = sorted(c for c in set(now) | set(then) if now.get(c, 0) > then.get(c, 0))
    for c in sorted(set(now) | set(then)):
        n, b = now.get(c, 0), then.get(c, 0)
        if n != b:
            print(f"{c}: {b} -> {n}")
    print(f"{len(added)} allow(s) added and {len(removed)} removed since {ref}:")
    print("\n".join(describe(root, added, with_blame)) or "  (none added)")
    if grew:
        print(
            f"FAIL: too_many_arguments allows grew since {ref} in {', '.join(grew)}. "
            "Bundle the arguments into a struct instead of adding an allow."
        )
        return 1
    print(f"too_many_arguments ratchet vs {ref}: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
