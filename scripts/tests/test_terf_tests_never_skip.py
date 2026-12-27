"""check_terf_tests_never_skip.py finds a skip in an ignored test too."""

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import check_terf_tests_never_skip as chk  # noqa: E402

READ = 'std::env::var("FERRIC_TERF_TABLE_DIR")'
TEST = '#[test]\n#[ignore = "slow: a check"]\nfn t() {{\n    {body}\n}}\n'


@pytest.mark.parametrize(
    ("body", "bad"),
    [
        (f"let Ok(_) = {READ} else {{ return; }};", True),
        (f"if {READ}.is_err() {{ return; }}", True),
        (f"if {READ}.is_ok() {{ check(); }}", True),
        ("use_terf_tables(); // FERRIC_TERF_TABLE_DIR", False),
    ],
)
def test_a_skip_in_an_ignored_test_is_found(body, bad, tmp_path, monkeypatch):
    monkeypatch.setattr(chk, "REPO", tmp_path)
    path = tmp_path / "t.rs"
    path.write_text(TEST.format(body=body))
    assert chk.check_rust(path) == (["t.rs:4"] if bad else [])
