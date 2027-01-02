"""site/src/reference/what-is-checked.md must grade every `method.kind` as the code does.

The page summarises `METHOD_KIND_GRADES` (crates/ferric-core/src/certificate.rs).
A graded table is a table whose header has both a `method.kind` and a `Grade`
column. Standard library and pytest only; no ferric extension is needed.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CERTIFICATE = ROOT / "crates" / "ferric-core" / "src" / "certificate.rs"
PAGE = ROOT / "site" / "src" / "reference" / "what-is-checked.md"

SPELLING = {"Proven": "Proven", "ProvenNarrow": "Proven (narrow)", "Smoke": "Smoke"}
SPELLING |= {"Spike": "Spike", "Stub": "Stub", "Ungraded": "not graded"}


def code_grades() -> dict[str, str]:
    text = CERTIFICATE.read_text(encoding="utf-8")
    body = re.search(r"pub const METHOD_KIND_GRADES[^=]*= &\[(.*?)\n\];", text, re.S)
    rows = re.findall(r'\(\s*"([^"]+)",\s*Grade::(\w+)\s*\)', body.group(1))
    assert len(rows) == body.group(1).count("Grade::"), "unparsed grade row"
    return {kind: SPELLING[grade] for kind, grade in rows}


def page_rows() -> list[tuple[str, str]]:
    """(kind, grade) for each kind named in a graded table, in page order."""
    rows = []
    header = None
    for line in PAGE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if header is None:
            header = cells
        elif "`method.kind`" in header and "Grade" in header:
            if set(line) <= set("|-: "):
                continue
            kinds = re.findall(r"`([^`]+)`", cells[header.index("`method.kind`")])
            assert kinds, f"graded row names no kind: {line}"
            rows += [(kind, cells[header.index("Grade")]) for kind in kinds]
    return rows


def test_page_lists_every_kind_once_with_its_grade():
    code = code_grades()
    assert len(code) >= 20, f"parsed only {len(code)} kinds"
    page = page_rows()
    names = [kind for kind, _ in page]
    twice = sorted({k for k in names if names.count(k) > 1})
    assert not twice, f"listed more than once: {twice}"
    assert not sorted(code.keys() - set(names)), (
        f"missing from the page: {sorted(code.keys() - set(names))}"
    )
    assert not sorted(set(names) - code.keys()), (
        f"not in METHOD_KIND_GRADES: {sorted(set(names) - code.keys())}"
    )
    wrong = [f"{k}: page {g!r}, code {code[k]!r}" for k, g in page if g != code[k]]
    assert not wrong, "\n".join(wrong)
