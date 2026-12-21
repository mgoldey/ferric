"""scripts/integration_tier.py: list parsing, pool detection, verdicts, and the
committed list's static check (every file and named test exists)."""

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import integration_tier as it  # noqa: E402


def test_parse_tokens():
    (e,) = it.parse("ferric-x  foo  serial env=A=b=c  t1 t2  # comment\n")
    assert (e.crate, e.target, e.mode, e.env, e.names) == (
        "ferric-x",
        "foo",
        "serial",
        {"A": "b=c"},
        ["t1", "t2"],
    )


@pytest.mark.parametrize(
    "text",
    [
        "ferric-x\n",
        "a b serial parallel\n",
        "a b env=X\n",
        "a b t t\n",
        "a b t\na b t\n",
        "a b we!rd\n",
    ],
)
def test_parse_rejects(text):
    with pytest.raises(ValueError):
        it.parse(text)


def tree(tmp_path, body, helper=None):
    t = tmp_path / "crates/c/tests"
    t.mkdir(parents=True)
    (tmp_path / "crates/c/Cargo.toml").write_text("")
    (t / "b.rs").write_text(body)
    if helper is not None:
        (t / "common").mkdir()
        (t / "common/mod.rs").write_text(helper)
    return tmp_path


def test_pool_detection_follows_declared_modules(tmp_path):
    root = tree(
        tmp_path, "mod common;\n#[test]\nfn t() {}\n", helper="use x::install_global;\n"
    )
    (e,) = it.parse("c b t\n")
    assert it.is_serial(root, e)
    (p,) = it.parse("c b parallel t\n")
    assert not it.is_serial(root, p)


def test_static_check_finds_a_missing_test(tmp_path):
    root = tree(tmp_path, "#[test]\nfn present() {}\n")
    (e,) = it.parse("c b present absent\n")
    assert it.static_problems(root, e) == [
        "test absent is not defined in the b sources"
    ]


OK = "running 2 tests\ntest a ... ok\ntest b ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 5 filtered out; finished in 1s\n"


def test_classify():
    (named,) = it.parse("c b a b\n")
    (whole,) = it.parse("c b\n")
    assert it.classify(OK, 0, named) == (True, "2 passed")
    one = OK.replace("test b ... ok\n", "").replace("2 passed", "1 passed")
    ok, why = it.classify(one, 0, named)
    assert not ok and "not run: b" in why
    bad = OK.replace("test b ... ok", "test b ... FAILED").replace(
        "ok. 2 passed; 0 failed", "FAILED. 1 passed; 1 failed"
    )
    ok, why = it.classify(bad, 101, named)
    assert not ok and "1 failed: b" in why
    empty = "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0s\n"
    assert not it.classify(empty, 0, whole)[0]
    assert it.classify("error[E0425]: nope\n", 101, whole) == (False, "compile error")


def test_the_committed_list_resolves():
    root = SCRIPTS.parent
    entries = it.parse((SCRIPTS / "integration-tier.txt").read_text())
    assert entries
    problems = {e.label: it.static_problems(root, e) for e in entries}
    assert not any(problems.values()), problems
