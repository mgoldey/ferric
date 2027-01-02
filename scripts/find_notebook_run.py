#!/usr/bin/env python3
"""Find the CI run whose executed notebooks the documentation site may publish.

Prints `run_id=`, `commit=` and `date=` lines (also appended to $GITHUB_OUTPUT)
for the newest unexpired `executed-notebooks` artifact that a scheduled or
manually started run of ci.yml on this repository's main branch uploaded.
Artifacts of pull-request runs, forks and other branches or workflows are
skipped: a pull request can upload an artifact of any name, and what is found
here is published on the project's web site. Prints nothing when there is none.

Needs GITHUB_REPOSITORY and GITHUB_TOKEN (actions: read).
"""

from __future__ import annotations

import json
import os
import urllib.request

ARTIFACT = "executed-notebooks"
EVENTS = {"schedule", "workflow_dispatch"}
BRANCH = "main"
WORKFLOW = ".github/workflows/ci.yml"


def trusted(run: dict, repo: str) -> bool:
    return (
        run.get("event") in EVENTS
        and run.get("head_branch") == BRANCH
        and (run.get("head_repository") or {}).get("full_name") == repo
        and str(run.get("path", "")).split("@")[0] == WORKFLOW
    )


def pick(artifacts: list[dict], get_run, repo: str) -> dict | None:
    """The run of the newest publishable artifact, or None."""
    for artifact in sorted(artifacts, key=lambda a: a["created_at"], reverse=True):
        source = artifact.get("workflow_run") or {}
        if (
            artifact.get("name") != ARTIFACT
            or artifact.get("expired")
            or source.get("head_branch") != BRANCH
            or source.get("head_repository_id") != source.get("repository_id")
        ):
            continue
        run = get_run(source["id"])
        if trusted(run, repo):
            return run
    return None


def main() -> int:
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GITHUB_TOKEN"]

    def api(path: str) -> dict:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/{path}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        # The URL is the https prefix above; no other scheme can reach here.
        with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310
            return json.load(response)

    artifacts = api(f"actions/artifacts?name={ARTIFACT}&per_page=100")["artifacts"]
    run = pick(artifacts, lambda i: api(f"actions/runs/{int(i)}"), repo)
    if run is None:
        print("::warning::no executed-notebooks artifact from a nightly run on main")
        return 0
    lines = (
        f"run_id={int(run['id'])}\n"
        f"commit={run['head_sha']}\n"
        f"date={run['created_at'][:10]}\n"
    )
    print(lines, end="")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
