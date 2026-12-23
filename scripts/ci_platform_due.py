#!/usr/bin/env python3
"""Whether tonight's macOS / Windows run has anything new to test.

    scripts/ci_platform_due.py --event <github.event_name>
        prints `due=true` or `due=false` for $GITHUB_OUTPUT, the reason on stderr.

Only a `schedule` run can be not due: when no file in RELEVANT changed since the
newest main commit that both systems TESTED. A green run is not enough, because
a run with no native-deps cache, or one that this script skipped, is green too:
the workflow's `tested` job succeeds only after every shard has passed. Anything
unknown (no such run, a failing `gh`, a commit git does not have) answers
`true`. Needs `gh` with a token that can read Actions, and a full git history.
"""

import argparse
import json
import subprocess
import sys

WORKFLOW = "platform-tests.yml"
RELEVANT = (
    "crates",
    "Cargo.toml",
    "Cargo.lock",
    "pyproject.toml",
    "testdata",
    "examples",
    "scripts",
    "plugins",
    "site",
    "terf-tables",
    ".config/nextest.toml",
    ".github/workflows/platform-tests.yml",
    ".github/workflows/native-deps-macwin.yml",
)


def output(*command):
    return subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=120
    ).stdout


def tested_commit():
    """The commit of the newest main run whose `tested` job succeeded, or None."""
    api = "repos/{owner}/{repo}/actions"
    runs = json.loads(
        output(
            "gh",
            "api",
            f"{api}/workflows/{WORKFLOW}/runs?branch=main&status=success&per_page=30",
        )
    )["workflow_runs"]
    for run in runs:
        jobs = json.loads(output("gh", "api", f"{api}/runs/{run['id']}/jobs"))["jobs"]
        if any(j["name"] == "tested" and j["conclusion"] == "success" for j in jobs):
            return run["head_sha"]
    return None


def decide(event):
    """(due, reason)"""
    if event != "schedule":
        return True, f"a {event} run always tests"
    try:
        sha = tested_commit()
        if sha is None:
            return True, "no earlier run on main tested both systems"
        changed = output("git", "diff", "--name-only", sha, "HEAD", "--", *RELEVANT)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        return True, f"could not decide: {type(exc).__name__}: {exc}"
    if changed:
        n = len(changed.splitlines())
        return True, f"{n} relevant file(s) changed since {sha[:9]}"
    return False, f"nothing relevant changed since {sha[:9]}, which passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event", required=True, help="github.event_name")
    due, reason = decide(parser.parse_args().event)
    print(f"platform tests: {'run' if due else 'SKIP'} ({reason})", file=sys.stderr)
    print(f"due={'true' if due else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
