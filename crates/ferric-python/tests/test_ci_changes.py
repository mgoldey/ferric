"""CI skips its heavy jobs only for pull requests that cannot affect them.

`scripts/ci_changes.py` decides it. A wrong skip merges a broken change with
green checks, so these tests hold the decision to the changed files of real
pull requests, to the fail-open rule, and to the wiring in ci.yml.
Extension-free (conftest.EXTENSION_FREE).
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "ci_changes.py"
CI = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

sys.path.insert(0, str(SCRIPT.parent))
import ci_changes  # noqa: E402


def decide(*paths, status="M", reader=lambda entry: None):
    return ci_changes.decide([(status, p) for p in paths], reader)


# Changed files of real pull requests (`git show --name-status --no-renames`),
# long lists cut to one path of each kind.
SKIPPED_PRS = {
    832: [".github/dependabot.yml"],
    831: [".github/workflows/wheels.yml", "scripts/wheels/smoke.py"],
    827: [
        ".dockerignore",
        "Dockerfile",
        "benchmarks/crosscode/.dockerignore",
        "benchmarks/crosscode/Dockerfile",
        "benchmarks/crosscode/inputs/pbe0-exact/psi4/w16.in",
        "benchmarks/crosscode/pyproject.toml",
        "benchmarks/crosscode/tools/run_timings.py",
        "benchmarks/crosscode/uv.lock",
    ],
    767: [".github/workflows/wheels.yml"],
    766: ["CHANGELOG.md"],
}
FULL_PRS = {
    # ci.yml itself, a site page.
    818: [
        ".github/workflows/ci.yml",
        ".github/workflows/wheels.yml",
        "CHANGELOG.md",
        "scripts/check_wheel_openblas_kernels.py",
        "site/src/using/installation.md",
    ],
    # README.md: ferric-cli's config_doc_tests parses its examples.
    805: [".github/workflows/wheels.yml", "README.md", "scripts/wheels/README.md"],
    # An action every heavy job uses.
    839: [".github/actions/install-libxc/action.yml", ".github/workflows/book.yml"],
    835: ["Cargo.lock"],
    783: ["benchmarks/harness/examples/gw100_full.rs"],
    768: ["Cargo.toml"],
    738: ["reference/pccd/h10.rows.txt"],
    730: ["README.md", "plugins/avogadro-ferric/pyproject.toml", "site/src/index.md"],
}


@pytest.mark.parametrize("pr", SKIPPED_PRS)
def test_pull_requests_that_skip(pr):
    # The real reader: no Rust source may name these files.
    heavy, reason = decide(*SKIPPED_PRS[pr], reader=ci_changes.rust_reader)
    assert not heavy, reason


@pytest.mark.parametrize("pr", FULL_PRS)
def test_pull_requests_that_run_everything(pr):
    assert decide(*FULL_PRS[pr])[0]


@pytest.mark.parametrize(
    "path",
    [
        "crates/ferric-core/src/lib.rs",
        "crates/ferric-core/README.md",
        "examples/water-rhf.toml",
        "testdata/molecules/water.xyz",
        "site/src/reference/validation.md",
        "book/src/SUMMARY.md",
        "scripts/ci_changes.py",
        "scripts/ci-shard-weights.tsv",
        "scripts/install-libint.sh",
        "scripts/install-libxc.sh",
        # Pins the libxc every ci.yml job builds (install-libxc's cache key).
        "scripts/wheels/native-pins.env",
        ".config/nextest.toml",
        "pyproject.toml",
        "a-new-top-level-file",
        ".github/workflows/a-new-workflow.yml",
    ],
)
def test_one_unlisted_file_runs_everything(path):
    assert decide("CHANGELOG.md", path)[0]


def test_uncertainty_runs_everything():
    assert decide()[0]
    assert decide("CHANGELOG.md", status="D")[0]
    heavy, reason = decide("CHANGELOG.md", reader=lambda e: "crates/a/tests/t.rs")
    assert heavy and "crates/a/tests/t.rs" in reason


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch", "x"])
def test_every_other_event_runs_everything(event):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--event", event],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=True,
    )
    assert out.stdout == "heavy=true\n"


def _git(repo, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    who += ["-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(repo), *who, *args], check=True, text=True)


def _event_output(repo):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--event", "pull_request"],
        capture_output=True,
        text=True,
        cwd=repo,
        check=True,
    )
    return out.stdout.strip(), out.stderr


def test_a_pull_request_is_judged_by_its_own_merge_commit(tmp_path):
    """main moved on in crates/ after the branch was cut; that is not the PR's."""
    (tmp_path / "CHANGELOG.md").write_text("a\n")
    (tmp_path / "lib.rs").write_text("// CHANGELOG.md in a comment is not a read\n")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "checkout", "-qb", "pr")
    (tmp_path / "CHANGELOG.md").write_text("b\n")
    _git(tmp_path, "commit", "-qam", "pr")
    # Not a merge commit: undecidable.
    assert _event_output(tmp_path)[0] == "heavy=true"
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "x.rs").write_text("fn f() {}\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "main moves on")
    _git(tmp_path, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    out, why = _event_output(tmp_path)
    assert out == "heavy=false", why
    # A Rust file that opens it makes it an input.
    (tmp_path / "x.rs").write_text('fn f() { open("CHANGELOG.md") }\n')
    _git(tmp_path, "commit", "-qam", "reader", "--amend")
    out, why = _event_output(tmp_path)
    assert out == "heavy=true", why


@pytest.mark.parametrize(
    "entry", sorted(ci_changes.HARMLESS_FILES) + list(ci_changes.HARMLESS_DIRS)
)
def test_every_listed_path_exists_and_no_rust_file_names_it(entry):
    assert (REPO / entry).exists(), f"{entry} is gone: drop it from the list"
    assert ci_changes.rust_reader(entry) is None


def test_ci_yml_itself_uses_no_listed_path():
    # The jobs, not the triggers: `paths-ignore` names docs.yml.
    code = "".join(_jobs().values())
    actions = "".join(
        p.read_text(encoding="utf-8")
        for p in (REPO / ".github" / "actions").rglob("*.yml")
    )
    for entry in ci_changes.HARMLESS_FILES | set(ci_changes.HARMLESS_DIRS):
        assert entry not in code + actions, entry


# --- the wiring in ci.yml ---------------------------------------------------


def _jobs():
    """{job key: its text without comment lines}."""
    body = CI.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([a-z][\w-]*):$", body, flags=re.MULTILINE)
    return {
        k: "\n".join(ln for ln in t.splitlines() if not ln.lstrip().startswith("#"))
        for k, t in zip(parts[1::2], parts[2::2])
    }


def test_exactly_the_heavy_jobs_depend_on_the_decision():
    jobs = _jobs()
    gate = "if: ${{ !cancelled() && needs.changes.outputs.heavy != 'false' }}"
    needs = dict.fromkeys(ci_changes.HEAVY_JOBS, "changes")
    needs |= {"test-shard": "build-tests", "malloc-perturb": "build-tests"}
    needs |= {"python-shard": "python-wheel"}
    gates = {
        "changes": gate,
        **{
            b: f"if: ${{{{ !cancelled() && needs.{b}.result == 'success' }}}}"
            for b in ("build-tests", "python-wheel")
        },
    }
    assert {k for k, t in jobs.items() if any(g in t for g in gates.values())} == (
        ci_changes.HEAVY_JOBS
    )
    for k, on in needs.items():
        assert f"    needs: {on}\n" in jobs[k] and gates[on] in jobs[k], k


def test_ci_complete_waits_for_every_pull_request_job():
    jobs = _jobs()
    needs = set(re.findall(r"^      - ([\w-]+)$", jobs["ci-complete"], re.MULTILINE))
    nightly = {
        k
        for k, t in jobs.items()
        if re.search(r"^    if: github\.event_name == '", t, re.MULTILINE)
    }
    assert needs == set(jobs) - nightly - {"ci-complete"}


def test_the_guarded_files_are_checked_on_every_run():
    job = _jobs()["ci-scripts"]
    assert ci_changes.GUARD_TEST in job
    assert "needs:" not in job and "\n    if:" not in job
    guard = (REPO / ci_changes.GUARD_TEST).read_text(encoding="utf-8")
    for path in ci_changes.GUARDED:
        assert f'"{path}"' in guard


@pytest.mark.parametrize(
    ("heavy", "results", "bad"),
    [
        ("true", {}, []),
        ("false", {"lint": "skipped", "test-shard": "skipped"}, []),
        ("false", {"fmt": "skipped"}, ["fmt: skipped"]),
        ("false", {"lint": "failure"}, ["lint: failure"]),
        ("true", {"lint": "skipped"}, ["lint: skipped"]),
        # `changes` broke, so its output is missing.
        (None, {"changes": "failure"}, ["changes: failure"]),
        (None, {"mpi": "skipped"}, ["mpi: skipped"]),
    ],
)
def test_ci_complete_accepts_only_intended_skips(heavy, results, bad):
    names = ci_changes.HEAVY_JOBS | {"changes", "fmt"}
    needs = {j: {"result": results.get(j, "success"), "outputs": {}} for j in names}
    if heavy is not None:
        needs["changes"]["outputs"]["heavy"] = heavy
    assert ci_changes.unfinished(json.loads(json.dumps(needs))) == bad
