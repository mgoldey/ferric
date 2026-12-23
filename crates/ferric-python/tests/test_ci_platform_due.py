"""The nightly macOS / Windows run is skipped only when it could find nothing new.

Also the wiring that keeps those tests off pull requests and in front of a
release. Extension-free (conftest.EXTENSION_FREE).
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import ci_platform_due as due  # noqa: E402

PLATFORM = (REPO / ".github/workflows/platform-tests.yml").read_text(encoding="utf-8")
WHEELS = (REPO / ".github/workflows/wheels.yml").read_text(encoding="utf-8")


def answers(monkeypatch, runs, diff=""):
    """`gh` lists `runs` as (sha, {job: conclusion}), newest first."""

    def output(*command):
        if command[0] == "git":
            assert command[3:5] == ("tested", "HEAD")
            return diff
        if m := re.search(r"/runs/(\d+)/jobs", command[-1]):
            jobs = runs[int(m[1])][1]
            return json.dumps(
                {"jobs": [{"name": k, "conclusion": v} for k, v in jobs.items()]}
            )
        assert "branch=main&status=success" in command[-1]
        listed = [{"id": i, "head_sha": r[0]} for i, r in enumerate(runs)]
        return json.dumps({"workflow_runs": listed})

    monkeypatch.setattr(due, "output", output)
    return due.decide("schedule")


def test_skips_only_when_nothing_changed_since_a_tested_commit(monkeypatch):
    skipped, no_cache = {"due": "success", "tested": "skipped"}, {"due": "success"}
    runs = [("a", skipped), ("b", no_cache), ("tested", {"tested": "success"})]
    assert not answers(monkeypatch, runs)[0]
    assert answers(monkeypatch, runs, diff="crates/ferric-core/src/lib.rs\n")[0]
    # Green runs that tested nothing do not count.
    assert answers(monkeypatch, runs[:2])[0]
    assert answers(monkeypatch, [])[0]


@pytest.mark.parametrize(
    "error", [FileNotFoundError("gh"), subprocess.CalledProcessError(1, "gh")]
)
def test_an_error_runs_the_tests(monkeypatch, error):
    def output(*command):
        raise error

    monkeypatch.setattr(due, "output", output)
    assert due.decide("schedule")[0]


@pytest.mark.parametrize("event", ["workflow_dispatch", "push"])
def test_a_run_by_hand_or_for_a_release_never_skips(monkeypatch, event):
    monkeypatch.setattr(due, "output", lambda *a: pytest.fail("not needed"))
    assert due.decide(event)[0]


def test_every_relevant_path_exists():
    for path in due.RELEVANT:
        assert (REPO / path).exists(), path


@pytest.mark.parametrize("folder", ["terf-tables", "site", "plugins"])
def test_folders_that_the_python_tests_read_are_relevant(folder):
    assert folder in due.RELEVANT


def test_the_workflow_runs_nightly_by_hand_and_when_called():
    triggers = PLATFORM.split("\non:\n", 1)[1].split("\n\n", 1)[0]
    assert re.findall(r"^  (\w+):", triggers, re.M) == [
        "schedule",
        "workflow_dispatch",
        "workflow_call",
    ]


def test_every_testing_job_waits_for_the_decision():
    jobs = PLATFORM.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([a-z][\w-]*):$", jobs, flags=re.M)
    jobs = dict(zip(parts[1::2], parts[2::2]))
    assert list(jobs) == ["due", "rust", "python-wheel", "python", "tested"]
    for name in ("rust", "python-wheel"):
        assert "needs: due" in jobs[name], name
        assert "needs.due.outputs.due != 'false'" in jobs[name], name
    assert "needs: [rust, python-wheel, python]" in jobs["tested"]


def test_a_release_waits_for_the_platform_tests():
    call = WHEELS.split("\n  platform-tests:\n", 1)[1].split("\n\n", 1)[0]
    assert "uses: ./.github/workflows/platform-tests.yml" in call
    assert "needs: native-deps-macwin" in call and "require-natives: true" in call
    publish = WHEELS.split("\n  publish:\n", 1)[1]
    needs = re.search(r"needs: \[(.*?)\]", publish)[1]
    assert "platform-tests" in needs.split(", ")
