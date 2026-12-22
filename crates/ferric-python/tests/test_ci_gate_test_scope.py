"""The push gate tests the changed crates and everything that depends on them.

The real scripts/ci-gate.sh and scripts/ci_test_scope.py run in a small
repository with a stub cargo that answers `metadata` and logs every other call,
so nothing is compiled. A crate missing from the scope would be a test the gate
silently stopped running; the full gate stays one switch away.
Extension-free (conftest.EXTENSION_FREE).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import ci_test_scope  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (shutil.which("flock") and shutil.which("timeout")),
    reason="needs util-linux flock and coreutils timeout",
)

# core <- scf <- cli, and pbc uses core only as a dev-dependency. `lonely`
# depends on nothing here. ferric-scf owns binaries of the real SLOW list.
DEPENDS = {
    "ferric-core": [],
    "ferric-scf": ["ferric-core", "serde"],
    "ferric-cli": ["ferric-scf"],
    "ferric-pbc": ["ferric-core"],
    "lonely": ["serde"],
}
COPIED = (
    "ci-gate.sh",
    "cargo-lock-lib.sh",
    "ci-shard-plan.sh",
    "ci_gate_clippy_scope.py",
    "ci_test_scope.py",
)


# What the gate adds when the scope lacks the crate of a repository-wide scan.
CORE_GUARD = "test -j 1 -p ferric-core --test units_literal_guard"
CLI_GUARD = (
    "test -j 1 -p ferric-cli --test ci_validation_tier_guard "
    "--test proof_links_are_live"
)


def _git(repo, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    who += ["-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(repo), *who, *args], check=True)


def _write(repo, rel, text):
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _executable(path, text):
    path.write_text("#!/usr/bin/env bash\n" + text)
    path.chmod(0o755)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    for name in DEPENDS:
        _write(repo, f"crates/{name}/Cargo.toml", "")
        _write(repo, f"crates/{name}/src/lib.rs", "")
    _write(repo, "crates/lonely/tests/t.rs", 'const F: &str = "data.json";\n')
    slow = subprocess.run(
        [str(SCRIPTS / "ci-shard-plan.sh"), "slow-names"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()[0]
    _write(repo, f"crates/ferric-scf/tests/{slow}.rs", "")
    _write(repo, "crates/ferric-scf/tests/quick.rs", "")
    _write(repo, "testdata/data.json", "{}")
    _write(repo, "notes.md", "")
    for name in COPIED:
        (repo / "scripts").mkdir(exist_ok=True)
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    gate = repo / "scripts" / "ci-gate.sh"
    needle = 'LOCK_FILE="/tmp/ferric-cargo.lock"'
    assert needle in gate.read_text(), "this test must not take the real lock"
    gate.write_text(
        gate.read_text().replace(needle, f'LOCK_FILE="{tmp_path / "lock"}"')
    )
    _executable(
        repo / "scripts" / "ferric-limited",
        'while [[ "$1" != -- ]]; do shift; done\nshift\nexec "$@"\n',
    )
    packages = [
        {
            "name": n,
            "manifest_path": str(repo.resolve() / "crates" / n / "Cargo.toml"),
            "dependencies": [
                {"name": d, "kind": "dev" if n == "ferric-pbc" else None} for d in deps
            ],
        }
        for n, deps in DEPENDS.items()
    ]
    (tmp_path / "metadata.json").write_text(json.dumps({"packages": packages}))
    (tmp_path / "bin").mkdir()
    _executable(
        tmp_path / "bin" / "cargo",
        f'if [[ "$1" == metadata ]]; then exec cat "{tmp_path}/metadata.json"; fi\n'
        f'echo "$*" >> "{tmp_path}/calls"\n',
    )
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    subprocess.run(
        ["git", "clone", "-q", "--bare", str(repo), str(tmp_path / "o.git")], check=True
    )
    _git(repo, "remote", "add", "origin", str(tmp_path / "o.git"))
    return repo


def _gate(repo, **extra):
    """(finished process, the `cargo test` calls)."""
    tmp = repo.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith("CI_GATE_")}
    for step in ("CLIPPY", "FMT", "COMPLEXITY", "RATCHET", "DOCS", "PYTEST"):
        env[f"CI_GATE_SKIP_{step}"] = "1"
    env["PATH"] = f"{tmp / 'bin'}{os.pathsep}{env['PATH']}"
    env["CI_GATE_JOBS"] = "1"
    env["FERRIC_LOCK_DIR"] = str(tmp)
    r = subprocess.run(
        ["bash", str(repo / "scripts" / "ci-gate.sh")],
        env={**env, **extra},
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    log = tmp / "calls"
    return r, log.read_text().splitlines() if log.exists() else []


def _edit(repo, *paths):
    for path in paths:
        _write(repo, path, "// edited\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "edit")


def test_a_changed_crate_brings_its_dependents(repo):
    _edit(repo, "crates/ferric-scf/src/lib.rs")
    r, calls = _gate(repo)
    assert calls == ["test -p ferric-cli -p ferric-scf -j 1", CORE_GUARD]
    assert "tests scope: packages: ferric-cli ferric-scf (changed: ferric-scf)" in (
        r.stdout
    )


def test_dependents_are_transitive_and_include_dev_dependencies(repo):
    _edit(repo, "crates/ferric-core/src/lib.rs")
    _, calls = _gate(repo)
    assert calls == [
        "test -p ferric-cli -p ferric-core -p ferric-pbc -p ferric-scf -j 1"
    ]


def test_an_uncommitted_edit_counts(repo):
    _write(repo, "crates/lonely/src/lib.rs", "// edited\n")
    assert _gate(repo)[1] == ["test -p lonely -j 1", CORE_GUARD, CLI_GUARD]


def test_a_data_file_selects_the_crate_that_reads_it(repo):
    _edit(repo, "testdata/data.json")
    assert _gate(repo)[1] == ["test -p lonely -j 1", CORE_GUARD, CLI_GUARD]


def test_a_file_no_test_reads_runs_no_tests_and_says_so(repo):
    _edit(repo, "notes.md")
    r, calls = _gate(repo)
    assert calls == []
    assert "cargo test: nothing to run" in r.stdout


def test_the_fast_tier_defers_only_the_slow_binaries(repo):
    _edit(repo, "crates/ferric-scf/src/lib.rs")
    assert _gate(repo, CI_GATE_FAST="1")[1] == [
        "test -p ferric-cli -j 1",
        "test -j 1 -p ferric-scf --lib --test quick",
        CORE_GUARD,
    ]


def test_the_fast_tier_with_only_a_slow_crate(repo):
    metadata = repo.parent / "metadata.json"
    data = json.loads(metadata.read_text())
    data["packages"] = [p for p in data["packages"] if p["name"] != "ferric-cli"]
    metadata.write_text(json.dumps(data))
    _edit(repo, "crates/ferric-scf/src/lib.rs")
    assert _gate(repo, CI_GATE_FAST="1")[1] == [
        "test -j 1 -p ferric-scf --lib --test quick",
        CORE_GUARD,
        CLI_GUARD,
    ]


@pytest.mark.parametrize("switch", ["CI_GATE_TESTS_WORKSPACE=1", "CI_GATE_TIER=full"])
def test_the_switches_test_the_whole_workspace(repo, switch):
    _edit(repo, "crates/lonely/src/lib.rs")
    r, calls = _gate(repo, **dict([switch.split("=")]))
    assert calls == ["test --workspace -j 1"]
    assert f"tests scope: workspace ({switch})" in r.stdout


def test_the_full_tier_defers_nothing_even_with_fast_exported(repo):
    calls = _gate(repo, CI_GATE_FAST="1", CI_GATE_TIER="full")[1]
    assert calls == ["test --workspace -j 1"]


def test_the_source_guards_exist():
    gate = (SCRIPTS / "ci-gate.sh").read_text()
    block = gate.split("SOURCE_GUARDS=(\n", 1)[1].split("\n)", 1)[0]
    found = 0
    for line in block.splitlines():
        crate, *args = line.strip().strip('"').split()
        for name in args[1::2]:
            path = SCRIPTS.parent / "crates" / crate / "tests" / f"{name}.rs"
            assert "read_dir" in path.read_text(encoding="utf-8")
            found += 1
    assert found == 3


def test_the_fast_workspace_run_is_unchanged(repo):
    assert _gate(repo, CI_GATE_FAST="1", CI_GATE_TESTS_WORKSPACE="1")[1] == [
        "test --workspace --exclude ferric-scf -j 1",
        "test -j 1 -p ferric-scf --lib --test quick",
    ]


def test_uncertainty_tests_the_workspace(repo):
    _edit(repo, "Cargo.lock")
    assert _gate(repo)[1] == ["test --workspace -j 1"]


def test_an_unreachable_base_tests_the_workspace(repo):
    _git(repo, "remote", "set-url", "origin", str(repo.parent / "gone.git"))
    r, calls = _gate(repo)
    assert calls == ["test --workspace -j 1"]
    assert "could not fetch origin/main" in r.stdout


@pytest.mark.parametrize(
    "broken",
    [
        "raise SystemExit(3)\n",
        "print('garbage')\nprint('why')\n",
        "print('packages')\nprint('no names')\n",
        "print('none')\n",
    ],
)
def test_a_broken_selector_tests_the_workspace(repo, broken):
    _write(repo, "scripts/ci_test_scope.py", broken)
    r, calls = _gate(repo)
    assert calls == ["test --workspace -j 1"]
    assert "scope selector failed" in r.stdout


def test_a_dependency_cycle_through_dev_dependencies_ends():
    metadata = {
        "packages": [
            {"name": "a", "dependencies": [{"name": "b"}]},
            {"name": "b", "dependencies": [{"name": "a"}]},
        ]
    }
    assert ci_test_scope.with_dependents({"a"}, metadata) == {"a", "b"}
