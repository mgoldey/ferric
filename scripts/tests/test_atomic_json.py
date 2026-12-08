import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import atomic_json


def test_write_and_no_leftover_tmp(tmp_path):
    p = tmp_path / "r.json"
    atomic_json.atomic_write_json(p, {"b": 1, "a": 2})
    assert json.loads(p.read_text()) == {"a": 2, "b": 1}
    assert [x.name for x in tmp_path.iterdir()] == ["r.json"]


def test_failed_write_keeps_old_file(tmp_path):
    p = tmp_path / "r.json"
    p.write_text("old")
    with pytest.raises(TypeError):
        atomic_json.atomic_write_json(p, {"x": object()})
    assert p.read_text() == "old"
    assert [x.name for x in tmp_path.iterdir()] == ["r.json"]
