"""The pages docs.yml adds to the mdBook site: notebooks and the theory book.

`mdbook build site` does not see them, so the guide and the README link to them
by full URL, which `scripts/check_doc_links.py` skips. The link test here
resolves each such URL against the source that becomes the page.

Also covered: which CI runs may supply published notebooks
(`scripts/find_notebook_run.py`), and `scripts/render_notebooks.py`.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import find_notebook_run
import render_notebooks

PUBLISHED = re.compile(
    r"https://matthew\.thegoldeys\.com/ferric/(book|notebooks)/"
    r"([\w\-./]+?)\.html(?:#([\w\-]+))?"
)
NOTEBOOK_DIR = ROOT / "examples" / "notebooks"


def _links():
    for page in [ROOT / "README.md", *sorted((ROOT / "site" / "src").rglob("*.md"))]:
        for match in PUBLISHED.finditer(page.read_text(encoding="utf-8")):
            yield page.relative_to(ROOT).as_posix(), *match.groups()


def test_links_to_published_pages_resolve():
    bad = []
    for page, part, name, anchor in _links():
        if part == "notebooks":
            if not (NOTEBOOK_DIR / f"{name}.ipynb").is_file():
                bad.append(f"{page}: no notebook {name}")
            continue
        if name == "index":
            continue
        source = ROOT / "book" / "src" / f"{name}.md"
        if not source.is_file():
            bad.append(f"{page}: no book page {name}")
        elif anchor and f"{{#{anchor}}}" not in source.read_text(encoding="utf-8"):
            bad.append(f"{page}: no label {anchor} in book page {name}")
    assert not bad, "\n".join(bad)


def test_learn_page_lists_the_notebooks():
    listed = {
        name
        for page, part, name, _ in _links()
        if page == "site/src/learn.md" and part == "notebooks"
    }
    # 04 checks periodic forces and stress; it is not a lesson.
    expected = {p.stem for p in NOTEBOOK_DIR.glob("*.ipynb")} - {"04_periodic_h2"}
    assert expected <= listed, f"not listed in learn.md: {sorted(expected - listed)}"


REPO = "owner/ferric"


def _artifact(run_id, created, head_repo=1, branch="main", expired=False):
    return {
        "name": "executed-notebooks",
        "created_at": created,
        "expired": expired,
        "workflow_run": {
            "id": run_id,
            "repository_id": 1,
            "head_repository_id": head_repo,
            "head_branch": branch,
        },
    }


def _run(event="schedule", branch="main", repo=REPO, path=".github/workflows/ci.yml"):
    return {
        "event": event,
        "head_branch": branch,
        "head_repository": {"full_name": repo},
        "path": path,
    }


def test_newest_nightly_artifact_wins():
    runs = {1: _run(), 2: _run(event="workflow_dispatch")}
    artifacts = [_artifact(1, "2027-01-01"), _artifact(2, "2027-01-02")]
    assert find_notebook_run.pick(artifacts, runs.get, REPO) is runs[2]


@pytest.mark.parametrize(
    "artifact, run",
    [
        (_artifact(9, "2027-01-02", head_repo=2), _run()),
        (_artifact(9, "2027-01-02", branch="topic"), _run()),
        (_artifact(9, "2027-01-02", expired=True), _run()),
        (_artifact(9, "2027-01-02"), _run(event="pull_request")),
        (_artifact(9, "2027-01-02"), _run(event="push")),
        (_artifact(9, "2027-01-02"), _run(repo="fork/ferric")),
        (_artifact(9, "2027-01-02"), _run(path=".github/workflows/other.yml")),
    ],
    ids=["fork", "branch", "expired", "pr", "push", "fork-run", "workflow"],
)
def test_untrusted_artifacts_are_skipped(artifact, run):
    older = _run()
    runs = {9: run, 1: older}
    picked = find_notebook_run.pick(
        [artifact, _artifact(1, "2027-01-01")], runs.get, REPO
    )
    assert picked is older


def _notebook(*sources):
    return json.dumps(
        {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {"cell_type": "markdown", "id": f"c{i}", "metadata": {}, "source": s}
                for i, s in enumerate(sources)
            ],
        }
    )


def test_every_notebook_gets_a_page_without_an_executed_copy(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "01_a.ipynb").write_text(_notebook("# A <title>"))
    shown = render_notebooks.render(src, tmp_path / "out", None, "", "")
    assert shown == {"01_a": False}
    page = (tmp_path / "out" / "01_a.html").read_text()
    assert "A &lt;title&gt;" in page
    assert "colab.research.google.com" in page


def test_an_executed_copy_is_converted_and_marked_when_stale(tmp_path):
    pytest.importorskip("nbconvert")
    src, done = tmp_path / "src", tmp_path / "done"
    src.mkdir()
    done.mkdir()
    (src / "01_a.ipynb").write_text(_notebook("# A", "new text"))
    (done / "01_a.ipynb").write_text(_notebook("# A", "old text"))
    (done / "not_ours.ipynb").write_text(_notebook("# X"))
    out = tmp_path / "out"
    assert render_notebooks.render(src, out, done, "abc123", "2027-01-01") == {
        "01_a": True
    }
    page = (out / "01_a.html").read_text()
    assert "old text" in page
    assert "has changed since that run" in page
    assert sorted(p.name for p in out.iterdir()) == ["01_a.html"]
