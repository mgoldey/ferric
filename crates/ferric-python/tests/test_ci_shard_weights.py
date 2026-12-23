"""CI's shard weights come from several runs, and a stale file is reported.

`scripts/ci-shard-weights.sh` turns saved test-shard logs into per-binary
seconds; `scripts/ci-shard-plan.sh assign` balances the shard archives with
them. A binary with no weight is still assigned (never lost), but many of them
make the balance a guess, so `assign` prints a warning and still succeeds.
Extension-free (conftest.EXTENSION_FREE).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="runs the bash scripts Linux CI uses"
)

REPO = Path(__file__).resolve().parents[3]
WEIGHTS = REPO / "scripts" / "ci-shard-weights.sh"
PLAN = REPO / "scripts" / "ci-shard-plan.sh"

LOG = """\
2026-12-22T00:00:00Z noise PASS [ 999.000s] (1/2) a::ignored before_the_run
2026-12-22T00:00:01Z     Starting 2 tests across 2 binaries
{lines}
2026-12-22T00:00:09Z      Summary [   9.000s] 2 tests run: 2 passed
2026-12-22T00:00:09Z   FLAKY 2/2 [   5.000s] a::x one
"""


def _weights(tmp_path, logs):
    d = tmp_path / "logs"
    d.mkdir()
    for name, lines in logs.items():
        (d / name).write_text(LOG.format(lines="\n".join(lines)))
    out = tmp_path / "w.tsv"
    subprocess.run(["bash", str(WEIGHTS), "--logs", str(d), str(out)], check=True)
    return {k: float(v) for k, v in (ln.split("\t") for ln in out.open())}


def test_a_test_is_averaged_over_the_runs_that_ran_it(tmp_path):
    w = _weights(
        tmp_path,
        {
            "1.10.log": ["PASS [   2.000s] (1/2) a::x one"],
            # Another shard of run 1; `big` is a tiered test only run 1 ran.
            "1.11.log": ["PASS [ 100.000s] (2/2) a::x big"],
            "2.20.log": ["PASS [   4.000s] (1/1) a::x one"],
        },
    )
    assert w == {"a::x": pytest.approx(103.0)}


def test_every_attempt_of_a_retried_test_counts(tmp_path):
    w = _weights(
        tmp_path,
        {
            "1.10.log": [
                "TRY 1 FAIL [   1.000s] (───) a::x one",
                "TRY 2 PASS [   3.000s] (1/1) a::x one",
            ]
        },
    )
    assert w == {"a::x": pytest.approx(4.0)}


def _assign(tmp_path, weighted, total):
    suites = {
        f"p::t{i}": {"testcases": {"f": {"filter-match": {"status": "matches"}}}}
        for i in range(total)
    }
    (tmp_path / "list.json").write_text(json.dumps({"rust-suites": suites}))
    (tmp_path / "w.tsv").write_text("".join(f"p::t{i}\t1.0\n" for i in range(weighted)))
    out = tmp_path / "plan"
    r = subprocess.run(
        ["bash", str(PLAN), "assign"]
        + [str(tmp_path / "list.json"), str(tmp_path / "w.tsv"), "4", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    ids = [b for k in range(1, 5) for b in (out / f"{k}.ids").read_text().split()]
    assert sorted(ids) == sorted(suites)
    return "::warning" in r.stdout


def test_many_unweighted_binaries_warn_and_still_assign(tmp_path):
    assert _assign(tmp_path, weighted=90, total=100)


def test_a_few_unweighted_binaries_do_not_warn(tmp_path):
    assert not _assign(tmp_path, weighted=95, total=100)
