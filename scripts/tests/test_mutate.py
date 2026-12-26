"""scripts/mutate.py: one mutant at a time, restored and verified, only an
assertion failure counts.

Runs against a one-crate git repository and a fake `cargo` that answers from
the source it is run in: `2.0` in lib.rs makes the test's own assert! fail,
`COMPILE_ERROR` is a compile error, anything else passes.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="shebang fake cargo")

SCRIPT = Path(__file__).resolve().parents[1] / "mutate.py"
LIB = "crates/demo/src/lib.rs"
EVIDENCE = "crates/demo/tests/anchor.rs"
TEST = "demo::anchor::value_is_one"
ASSERT_LINE = 3

FAKE_CARGO = f"""\
#!{sys.executable}
import json, os, sys
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(),
                          "target": os.environ.get("CARGO_TARGET_DIR")}}) + "\\n")
src = open("{LIB}").read()
name = sys.argv[sys.argv.index("--exact") + 1]
if "COMPILE_ERROR" in src:
    print("error[E0425]: cannot find value `COMPILE_ERROR` in this scope")
    print("error: could not compile `demo` (lib) due to 1 previous error")
    sys.exit(101)
print("running 1 test")
if "2.0" in src:
    print(f"test {{name}} ... FAILED\\n")
    print(f"thread '{{name}}' (7) panicked at {EVIDENCE}:{ASSERT_LINE}:5:\\nvalue moved")
    print("test result: FAILED. 0 passed; 1 failed")
    sys.exit(101)
print(f"test {{name}} ... ok\\n\\ntest result: ok. 1 passed; 0 failed")
"""


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "crates/demo/src").mkdir(parents=True)
    (r / "crates/demo/tests").mkdir()
    (r / "testdata/mutations").mkdir(parents=True)
    (r / LIB).write_text("pub fn value() -> f64 {\n    1.0\n}\n")
    (r / EVIDENCE).write_text(
        "#[test]\nfn value_is_one() {\n    assert!(demo::value() == 1.0);\n}\n"
    )
    (r / "README").write_text("x\n")
    git(tmp_path, "init", "-q", str(r))
    git(r, "config", "user.email", "t@example.com")
    git(r, "config", "user.name", "t")
    git(r, "config", "commit.gpgsign", "false")
    git(r, "add", ".")
    git(r, "commit", "-q", "-m", "init")
    cargo = tmp_path / "cargo"
    cargo.write_text(FAKE_CARGO)
    cargo.chmod(0o755)
    return r


def run(repo, *args):
    log = repo.parent / "cargo.log"
    # The caller's own target directory must not look like one the script chose.
    env = {k: v for k, v in os.environ.items() if k != "CARGO_TARGET_DIR"}
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--repo",
            str(repo),
            "--cargo",
            str(repo.parent / "cargo"),
            *args,
        ],
        capture_output=True,
        text=True,
        env={**env, "FAKE_LOG": str(log)},
    )
    reports = [json.loads(x) for x in proc.stdout.splitlines() if x.startswith("{")]
    calls = (
        [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    )
    return proc, reports, calls


def spec(repo, *mutants):
    path = repo.parent / "spec.json"
    path.write_text(json.dumps({"mutants": list(mutants)}))
    return str(path)


def replace(old, new, **kw):
    return {"test": TEST, "replace": {"path": LIB, "old": old, "new": new}, **kw}


def test_assertion_failure_is_caught_in_a_scratch_worktree(repo, tmp_path):
    record = tmp_path / "rec.jsonl"
    proc, (rep,), calls = run(
        repo,
        "--scratch",
        str(tmp_path / "s"),
        "--spec",
        spec(repo, replace("1.0", "2.0")),
        "--record",
        str(record),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (
        rep["status"] == "assertion failure"
        and rep["assertion"] == f"{EVIDENCE}:{ASSERT_LINE}"
    )
    # baseline + mutant, both one binary, --no-fail-fast, the scratch target
    assert [c["argv"][:6] for c in calls] == [
        ["test", "-p", "demo", "--test", "anchor", "--no-fail-fast"]
    ] * 2
    assert all(c["target"].endswith("mutate-target") for c in calls)
    assert "mutate-worktree" not in git(repo, "worktree", "list")
    line = json.loads(record.read_text())
    assert line["base_commit"] == git(repo, "rev-parse", "HEAD") and line["ok"]


def test_a_compile_error_is_not_caught(repo, tmp_path):
    proc, (rep,), _ = run(
        repo,
        "--scratch",
        str(tmp_path / "s"),
        "--spec",
        spec(repo, replace("1.0", "COMPILE_ERROR")),
    )
    assert rep["status"] == "compile error: not a mutation"
    assert proc.returncode == 1


def test_a_surviving_mutant_is_not_seen_to_fail(repo, tmp_path):
    proc, (rep,), _ = run(
        repo,
        "--scratch",
        str(tmp_path / "s"),
        "--spec",
        spec(repo, replace("1.0", "1.00")),
    )
    assert rep["status"] == "not seen to fail" and proc.returncode == 1


def test_mutants_never_stack(repo, tmp_path):
    # If the first mutant were left in place, the second's `old` would be gone.
    proc, reps, _ = run(
        repo,
        "--scratch",
        str(tmp_path / "s"),
        "--spec",
        spec(repo, replace("1.0", "2.0", name="a"), replace("1.0", "2.0", name="b")),
    )
    assert [r["status"] for r in reps] == ["assertion failure"] * 2, proc.stdout
    assert proc.returncode == 0


def test_in_place_restores_the_exact_path_and_keeps_other_edits(repo):
    (repo / "README").write_text("my uncommitted edit\n")
    proc, (rep,), calls = run(
        repo, "--in-place", "--test", TEST, "--replace", LIB, "1.0", "2.0"
    )
    assert rep["status"] == "assertion failure", proc.stdout + proc.stderr
    assert (repo / LIB).read_text() == "pub fn value() -> f64 {\n    1.0\n}\n"
    assert (repo / "README").read_text() == "my uncommitted edit\n"
    assert git(repo, "diff", "--name-only") == "README"
    assert all(c["target"] is None and c["cwd"] == str(repo) for c in calls)


def test_in_place_refuses_a_path_with_uncommitted_changes(repo):
    (repo / LIB).write_text("pub fn value() -> f64 {\n    1.0 // edited\n}\n")
    proc, (rep,), _ = run(
        repo,
        "--in-place",
        "--no-baseline",
        "--test",
        TEST,
        "--replace",
        LIB,
        "1.0",
        "2.0",
    )
    assert rep["status"] == "not applied" and "uncommitted" in rep["reason"]
    assert "edited" in (repo / LIB).read_text()


def test_an_ambiguous_replace_is_not_applied(repo, tmp_path):
    proc, (rep,), _ = run(
        repo,
        "--scratch",
        str(tmp_path / "s"),
        "--no-baseline",
        "--spec",
        spec(repo, replace("f", "g")),
    )
    assert rep["status"] == "not applied" and "occurs" in rep["reason"]


def test_a_test_file_is_not_a_production_mutation(repo, tmp_path):
    m = {"test": TEST, "replace": {"path": EVIDENCE, "old": "== 1.0", "new": "== 2.0"}}
    proc, (rep,), _ = run(
        repo, "--scratch", str(tmp_path / "s"), "--no-baseline", "--spec", spec(repo, m)
    )
    assert rep["status"] == "not applied" and "production" in rep["reason"]


def test_a_failing_baseline_is_reported(repo, tmp_path):
    (repo / LIB).write_text("pub fn value() -> f64 {\n    2.0\n}\n")
    git(repo, "commit", "-qam", "broken")
    proc, (rep,), _ = run(
        repo,
        "--scratch",
        str(tmp_path / "s"),
        "--spec",
        spec(repo, replace("2.0", "3.0")),
    )
    assert rep["status"].startswith("baseline") and proc.returncode == 1
