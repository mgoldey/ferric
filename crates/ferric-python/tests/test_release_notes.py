"""A GitHub release's notes open with the tag's own CHANGELOG.md section.

``scripts/release_notes.py`` prints that section and refuses a tag whose
section is missing, empty or undated. wheels.yml runs it at the start of the
sdist and Linux wheel builds on a tag (so a release without notes fails before
anything is published) and again in release-check, which hands the text to
``scripts/release-check.py notes --changes``. The tests run the real scripts
and read the workflow as text (no yaml dependency). Extension-free
(conftest.EXTENSION_FREE). Ported from attestation's
tests/test_release_workflow.py (attestation PR #74).
"""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
NOTES_SCRIPT = "scripts/release_notes.py"
CHECK_SCRIPT = "scripts/release-check.py"
WHEELS_YML = (REPO / ".github" / "workflows" / "wheels.yml").read_text(encoding="utf-8")
CHECK_STEP = (
    "      - name: The tag has a dated CHANGELOG.md section\n"
    "        if: startsWith(github.ref, 'refs/tags/v')\n"
    f'        run: python3 {NOTES_SCRIPT} "$GITHUB_REF_NAME" > /dev/null\n'
)


def _release_notes():
    spec = importlib.util.spec_from_file_location(
        "_under_test_release_notes", REPO / NOTES_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _job(name):
    """The text of one top-level job of wheels.yml."""
    jobs = WHEELS_YML[WHEELS_YML.index("\njobs:\n") :]
    start = jobs.index(f"\n  {name}:\n")
    nxt = re.search(r"\n  [\w-]+:\n", jobs[start + 1 :])
    return jobs[start : start + 1 + nxt.start()] if nxt else jobs[start:]


CHANGELOG_SAMPLE = """# Changelog

## [Unreleased]

- pending

## [0.2.0] - 2027-02-01

### Added

- final thing

## [0.2.0rc1] - 2027-01-02

Candidate thing.

## [0.1.0.post1] - 2026-12-30

## [0.1.0] - Unreleased

- not yet
"""


def test_release_notes_are_the_tags_own_changelog_section():
    rn = _release_notes()
    assert rn.notes("v0.2.0", CHANGELOG_SAMPLE) == "### Added\n\n- final thing\n"
    # a pre-release has its own section; `[0.2.0]` does not answer for it
    assert rn.notes("v0.2.0rc1", CHANGELOG_SAMPLE) == "Candidate thing.\n"


@pytest.mark.parametrize(
    ("tag", "why"),
    [
        ("v0.3.0", "0 sections"),  # no section at all
        ("v0.2.0rc2", "0 sections"),  # the final's section is not the candidate's
        ("v0.1.0", "not YYYY-MM-DD"),  # still Unreleased
        ("v0.1.0.post1", "is empty"),
        ("0.2.0", "not a release tag"),
        ("v0.2", "not a release tag"),
        ("v0.2.0-rc1", "not a release tag"),  # not the canonical form the stamp accepts
        ("vUnreleased", "not a release tag"),
    ],
)
def test_release_notes_refuse_rather_than_invent(tag, why):
    with pytest.raises(SystemExit) as e:
        _release_notes().notes(tag, CHANGELOG_SAMPLE)
    assert why in str(e.value)


def test_the_tag_shape_is_the_one_the_version_stamp_accepts():
    # wheels.yml's "Stamp the version from the tag" regex, in both build jobs
    stamp = r"^([0-9]+\.[0-9]+\.[0-9]+)((a|b|rc)[0-9]+)?(\.post[0-9]+)?(\.dev[0-9]+)?$"
    assert WHEELS_YML.count(stamp) == 2
    rn = _release_notes()
    for version in (
        "0.1.0",
        "0.1.0rc13",
        "0.1.0a1",
        "0.1.0.post2",
        "0.1.0rc1.dev3",
        "1.0",
        "0.1.0-rc1",
        "0.1.0+x",
    ):
        assert bool(re.match(stamp, version)) == bool(rn.VERSION.fullmatch(version)), (
            version
        )


def test_the_real_changelog_has_an_unreleased_section_and_parses():
    text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.count("\n## [Unreleased]\n") == 1
    rn = _release_notes()
    for line in text.splitlines():
        m = re.match(r"## \[([^\]]+)\] - ", line)
        if m and m[1] != "Unreleased":  # every released section must be usable as notes
            assert rn.notes(f"v{m[1]}", text).strip()


def test_notes_are_checked_at_the_start_of_both_builds_on_a_tag():
    # a release with no dated changelog section fails BEFORE PyPI gets anything
    for name in ("build-sdist", "build-wheels"):
        job = _job(name)
        assert CHECK_STEP in job, name
        steps = re.findall(r"^      - (?:name|uses): (.*)$", job, re.MULTILINE)
        assert steps[0].startswith("actions/checkout@"), name
        assert steps[1] == "The tag has a dated CHANGELOG.md section", name
    publish = _job("publish")
    needs = re.search(r"^    needs: \[(.*)\]$", publish, re.MULTILINE)
    assert needs is not None
    assert {"build-sdist", "build-wheels", "release-check"} <= set(needs[1].split(", "))


def test_release_check_puts_the_changelog_section_into_the_notes_on_a_tag():
    job = _job("release-check")
    assert (
        f'python3 {NOTES_SCRIPT} "$GITHUB_REF_NAME" > "$RUNNER_TEMP/changes.md"' in job
    )
    assert 'changes=(--changes "$RUNNER_TEMP/changes.md")' in job
    assert re.search(
        rf'python3 {CHECK_SCRIPT} notes .* "\$\{{changes\[@\]\}}" > release-meta/notes\.md',
        job,
    )
    # github-release publishes exactly that file, and stays the only writer
    release = _job("github-release")
    assert "notes=release-meta/notes.md" in release
    assert "needs: [publish, release-check]" in release
    assert len(re.findall(r"^\s+contents: write", WHEELS_YML, re.MULTILINE)) == 1


def _notes(*extra):
    return subprocess.run(
        [
            sys.executable,
            str(REPO / CHECK_SCRIPT),
            "notes",
            "--version",
            "0.2.0rc1",
            "--build-tag",
            "1largeam",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_release_check_notes_open_with_the_changes(tmp_path):
    changes = tmp_path / "changes.md"
    changes.write_text(
        _release_notes().notes("v0.2.0rc1", CHANGELOG_SAMPLE), encoding="utf-8"
    )
    with_changes = _notes("--changes", str(changes))
    assert with_changes.returncode == 0, with_changes.stderr
    assert with_changes.stdout.startswith(
        "ferric 0.2.0rc1.\n\n## Changes\n\nCandidate thing.\n\n## Files\n"
    )
    # a nightly or manual run has no tag: the notes are the file list as before
    plain = _notes()
    assert plain.returncode == 0, plain.stderr
    assert (
        plain.stdout.startswith("ferric 0.2.0rc1.\n\n## Files\n")
        and "## Changes" not in plain.stdout
    )
    assert (
        with_changes.stdout.replace("## Changes\n\nCandidate thing.\n\n", "")
        == plain.stdout
    )
    assert (
        "libint-feedstock" in with_changes.stdout
    )  # github-release looks for the LGPL source link


def test_release_check_notes_refuse_an_empty_changes_file(tmp_path):
    empty = tmp_path / "changes.md"
    empty.write_text("\n", encoding="utf-8")
    proc = _notes("--changes", str(empty))
    assert (
        proc.returncode != 0
        and "is empty" in proc.stderr
        and "## Files" not in proc.stdout
    )
