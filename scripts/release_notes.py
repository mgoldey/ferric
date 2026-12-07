#!/usr/bin/env python3
"""Print a release tag's section of CHANGELOG.md: the "Changes" of its GitHub release.

    v<version>   ->  ## [<version>] - <date>

``<version>`` is the canonical PEP 440 form the wheels workflow stamps
(``0.1.0``, ``0.1.0rc13``, ``0.1.0.post1``). wheels.yml runs this twice on a
tag: at the start of the sdist and Linux wheel builds (a tag whose section is
missing, empty or not dated fails BEFORE anything is published), and in
release-check, where ``scripts/release-check.py notes --changes`` puts the
text into the release notes. Stdlib only: it runs on the runner's bare
python3. It refuses rather than writing a release with invented or empty
notes. Same logic as attestation's scripts/release_notes.py (attestation
PR #74), for ferric's tag form.
"""

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# The same shape wheels.yml's "Stamp the version from the tag" accepts.
VERSION = re.compile(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?")


def heading(tag: str) -> str:
    """The changelog heading a tag names, without its date."""
    version = tag[1:]
    if not tag.startswith("v") or not VERSION.fullmatch(version):
        raise SystemExit(f"{tag!r} is not a release tag (v<X.Y.Z>, PEP 440)")
    return f"## [{version}] - "


def notes(tag: str, changelog: str) -> str:
    """The body under the tag's heading, up to the next `## ` heading."""
    start = heading(tag)
    lines = changelog.splitlines()
    found = [i for i, line in enumerate(lines) if line.startswith(start)]
    if len(found) != 1:
        raise SystemExit(
            f"CHANGELOG.md has {len(found)} sections starting {start!r}, expected 1"
        )
    when = lines[found[0]][len(start) :].strip()
    if not DATE.fullmatch(when):
        raise SystemExit(
            f"CHANGELOG.md's section for {tag} is dated {when!r}, not YYYY-MM-DD: "
            "date it (and move the Unreleased entries under it) before tagging"
        )
    body: list[str] = []
    for line in lines[found[0] + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    text = "\n".join(body).strip()
    if not text:
        raise SystemExit(f"CHANGELOG.md's section for {tag} is empty")
    return text + "\n"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: release_notes.py TAG")
    sys.stdout.write(notes(sys.argv[1], CHANGELOG.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
