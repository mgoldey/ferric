"""s66_terfc_benchmark resume safety: torn last line, mixed builds."""

import importlib.util
import json
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[1] / "validation" / "s66_terfc_benchmark.py"
_spec = importlib.util.spec_from_file_location("s66b", _p)
s66 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s66)

BASE = {
    "dimer": 1,
    "calc": "AB",
    "method": "mp2",
    "basis": "b",
    "aux": "x",
    "ferric_build": "abc",
}


def _write(f, rows, tail=""):
    f.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail)


def test_torn_last_line_dropped(tmp_path, capsys):
    f = tmp_path / "o.jsonl"
    _write(f, [BASE, {**BASE, "calc": "A"}], tail='{"dimer": 2, "ca')
    done = s66.load_done(f, "b", "x")
    assert set(done) == {(1, "AB", "mp2"), (1, "A", "mp2")}
    assert "torn last line" in capsys.readouterr().err


def test_torn_middle_line_errors(tmp_path):
    f = tmp_path / "o.jsonl"
    f.write_text(json.dumps(BASE) + '\n{"dimer": 2, "ca\n' + json.dumps(BASE) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        s66.load_done(f)


def test_mixed_build_refused_unless_allowed(tmp_path, capsys):
    done = {(1, "AB", "mp2"): BASE}
    s66.check_builds(done, "abc", False)  # same build: fine
    with pytest.raises(SystemExit) as e:
        s66.check_builds(done, "def", False)
    assert "--allow-mixed-builds" in str(e.value)
    s66.check_builds(done, "def", True)
    assert "WARNING" in capsys.readouterr().err
