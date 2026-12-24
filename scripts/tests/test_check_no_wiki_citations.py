"""check_no_wiki_citations.py finds a citation and leaves other text alone."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_no_wiki_citations as check  # noqa: E402


def test_the_tree_cites_no_wiki_path():
    assert check.main() == 0


def test_a_citation_is_found_with_its_line():
    hit = "crates/a/src/lib.rs:2://! see wiki/notes/x.md"
    assert check.citations([hit]) == [hit]


def test_other_wikis_are_not_citations():
    assert check.citations(["a.md:1:see foo-wiki/bar"]) == []


def test_every_allowed_entry_still_exists():
    for entry in check.ALLOWED:
        assert (ROOT / entry).exists(), entry


def test_an_allowed_file_does_not_allow_its_neighbours():
    assert check.allowed("scripts/queue/out/x.md")
    assert not check.allowed("scripts/queue/x.sh")
    assert not check.allowed("book/PLAN.md.bak")
