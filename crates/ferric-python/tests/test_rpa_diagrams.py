"""The RPA diagrams of the book and the user guide are what their script draws."""

import runpy
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[3] / "book/src/figures/18-rpa/ring_diagrams.py"
)


def test_the_committed_diagrams_are_the_ones_the_script_draws():
    files = runpy.run_path(str(SCRIPT))["files"]()
    assert len(files) == 9
    for path, text in files.items():
        assert path.read_text(encoding="utf-8") == text, (
            f"run {SCRIPT.name}: {path} is out of date"
        )
