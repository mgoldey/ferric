#!/usr/bin/env python3
"""Fail when a tracked file cites a path under ``wiki/``.

``wiki/`` holds working notes and is not in the repository, so a reader of a
checkout cannot follow such a path. Put the fact in the comment, or cite the
book or another tracked file.

Usage: python3 scripts/check_no_wiki_citations.py
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CITATION = re.compile(r"(?<![\w-])wiki/")

# Files, and directories ending in "/", that may name the path, and why.
ALLOWED = {
    ".gitignore": "keeps wiki/ out of git",
    ".dockerignore": "keeps wiki/ out of the image",
    "CONTRIBUTING.md": "says that a note in wiki/ is not the record",
    "book/PLAN.md": "the list of the book's sources, local ones marked",
    "WIKI-APPEND-drpa-direct.md": "text written for the wiki",
    "WIKI-APPEND-linlccd-direct.md": "text written for the wiki",
    "scripts/book_build.py": "refuses such a path in the book",
    "scripts/check_no_wiki_citations.py": "this check",
    "scripts/tests/test_check_no_wiki_citations.py": "its test",
    "crates/ferric-python/tests/test_book_build.py": "tests that refusal",
    "crates/ferric-python/tests/test_ci_test_scope.py": "a path that runs no test",
    # Dated records of finished work, kept as they were written.
    "prototypes/pbc/FINDINGS.md": "record",
    "reference/": "records",
    "scripts/queue/out/": "records",
}


def allowed(name: str) -> bool:
    return any(
        name.startswith(entry) if entry.endswith("/") else name == entry
        for entry in ALLOWED
    )


def citations(lines: list[str]) -> list[str]:
    """The ``file:line:text`` lines whose file may hold no citation."""
    found = []
    for hit in lines:
        name, _, text = hit.split(":", 2)
        if CITATION.search(text) and not allowed(name):
            found.append(hit[:200])
    return found


def main() -> int:
    grep = subprocess.run(
        ["git", "grep", "-nI", "--no-color", "wiki/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if grep.returncode > 1:
        print(grep.stderr, file=sys.stderr)
        return grep.returncode
    found = citations(grep.stdout.splitlines())
    if found:
        print("these cite wiki/, which is not in the repository:", file=sys.stderr)
        print("\n".join(found), file=sys.stderr)
        return 1
    print("no tracked file cites wiki/: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
