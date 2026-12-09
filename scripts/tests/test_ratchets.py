"""The ratchets name the sites a branch added, not just per-crate counts.

* too_many_arguments_ratchet.py: over-baseline failures list the allows added
  since the merge-base (file:line, fn); --diff-base REF lists them and fails
  when a crate grew since REF.
* complexity_gate.py --diff-base REF: per-function regressions against the
  tree at REF (needs rust-code-analysis-cli; skipped without it).
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
RATCHET = SCRIPTS / "too_many_arguments_ratchet.py"
COMPLEXITY = SCRIPTS / "complexity_gate.py"
ALLOW = "#[allow(clippy::too_many_arguments)]\n"


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "scripts").mkdir(parents=True)
    (r / "crates/a/src").mkdir(parents=True)
    (r / "Cargo.toml").write_text("[workspace.lints.clippy]\n")
    (r / "crates/a/src/lib.rs").write_text(ALLOW + "fn f() {}\n")
    git(tmp_path, "init", "-q", "-b", "main", str(r))
    for k, v in (
        ("user.email", "t@example.com"),
        ("user.name", "t"),
        ("commit.gpgsign", "false"),
    ):
        git(r, "config", k, v)
    subprocess.run(
        [sys.executable, str(RATCHET), "--root", str(r), "--update-baseline"],
        check=True,
        capture_output=True,
    )
    git(r, "add", ".")
    git(r, "commit", "-q", "-m", "base")
    git(r, "checkout", "-q", "-b", "lane")
    # A lane moves f down two lines (not new) and adds g (new).
    (r / "crates/a/src/lib.rs").write_text(
        "\n\n" + ALLOW + "fn f() {}\n" + ALLOW + "fn g() {}\n"
    )
    git(r, "commit", "-qam", "lane: add g")
    return r


def ratchet(repo, *args):
    return subprocess.run(
        [sys.executable, str(RATCHET), "--root", str(repo), *args],
        capture_output=True,
        text=True,
    )


def test_over_baseline_failure_lists_the_new_site_since_the_merge_base(repo):
    r = ratchet(repo, "--base-ref", "main")
    assert r.returncode == 1
    assert "a: 2 #[allow(clippy::too_many_arguments)] > baseline 1" in r.stdout
    assert "crates/a/src/lib.rs:5 fn g" in r.stdout
    assert "fn f" not in r.stdout  # moved, not added


def test_diff_base_lists_added_sites_with_their_commit_and_fails(repo):
    r = ratchet(repo, "--diff-base", "main", "--blame")
    assert r.returncode == 1, r.stdout
    assert "a: 1 -> 2" in r.stdout
    assert "1 allow(s) added and 0 removed" in r.stdout
    assert "crates/a/src/lib.rs:5 fn g" in r.stdout and "lane: add g" in r.stdout


def test_diff_base_passes_when_nothing_grew(repo):
    r = ratchet(repo, "--diff-base", "HEAD")
    assert r.returncode == 0, r.stdout
    assert "(none added)" in r.stdout


@pytest.mark.skipif(
    shutil.which("rust-code-analysis-cli") is None,
    reason="needs rust-code-analysis-cli",
)
def test_complexity_diff_base_reports_the_function_that_grew(repo):
    lib = repo / "crates/a/src/lib.rs"
    branches = "".join(f"    if x == {i} {{ return {i}; }}\n" for i in range(8))
    lib.write_text("pub fn h(x: i32) -> i32 {\n    x\n}\n")
    git(repo, "commit", "-qam", "h simple")
    lib.write_text(f"pub fn h(x: i32) -> i32 {{\n{branches}    x\n}}\n")
    r = subprocess.run(
        [sys.executable, str(COMPLEXITY), "--root", str(repo), "--diff-base", "HEAD"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1, r.stdout + r.stderr
    assert "CC regression: crates/a/src/lib.rs:1 h" in r.stdout
    git(repo, "commit", "-qam", "h grew")
    r = subprocess.run(
        [sys.executable, str(COMPLEXITY), "--root", str(repo), "--diff-base", "HEAD"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
