"""examples/Makefile as CI's python-shard job runs it: each small example and each
Python script once over the shards, and a red step for a wrong or missing number.

Programs that only print stand in for ferric and Python. Extension-free
(conftest.EXTENSION_FREE).
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
CI = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
ROWS = [
    line.split(None, 3)
    for line in (REPO / "examples" / "expected.txt").read_text().splitlines()
    if line and not line.startswith("#")
]

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("make"), reason="needs make and bash"
)


def _make(root, *args):
    return subprocess.run(
        ["make", "-k", "-C", str(root / "examples"), *args],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def tree(tmp_path):
    """Three examples with rows, and a program that prints what the input holds."""
    ex = tmp_path / "examples"
    for name, text in {
        "large.toml": "exit 1",
        "methods/rhf/minimal.toml": "echo 'Total =  -1.5 Ha'",
        "methods/rhf/python.py": "echo 'energy = -1.5'",
        "python/cis.py": "echo 'CIS (DF)   [0.25 0.75]'",
    }.items():
        (ex / name).parent.mkdir(parents=True, exist_ok=True)
        (ex / name).write_text(text + "\n")
    shutil.copy(REPO / "examples" / "Makefile", ex)
    (ex / "expected.txt").write_text(
        "# a comment\n"
        "methods/rhf/minimal -1.5 1e-7 Total =\n"
        "methods/rhf/python -1.5 1e-6 energy =\n"
        "python/cis 0.25 1e-6 CIS (DF)\n"
    )
    return tmp_path


def _both(tree, *args):
    return _make(tree, "small", "python", "FERRIC=bash", "PYTHON=bash", *args)


def test_small_and_python_run_together_and_leave_the_large_inputs(tree):
    out = _both(tree)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("ok  ") == 3 and "large" not in out.stdout


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("0.25 1e-6", "0.26 1e-6", "WRONG"),
        ("Total =", "Sum =", "no such line"),
        ("python/cis 0.25", "#", "0 rows for python/cis"),
        ("# a comment", "python/gone 1 1e-6 E =", "no example python/gone"),
        ("# a comment", "python/cis 0.25 1e-6 CIS (DF)", "2 rows for python/cis"),
    ],
)
def test_a_wrong_number_or_a_table_that_does_not_fit_fails(tree, old, new, message):
    table = tree / "examples" / "expected.txt"
    text = table.read_text()
    assert old in text
    table.write_text(text.replace(old, new, 1))
    out = _both(tree)
    assert out.returncode != 0
    assert message in out.stdout, out.stdout + out.stderr


def test_the_shards_of_ci_run_each_example_once():
    job = CI.split("\n  python-shard:\n", 1)[1].split("\n  slow-tests:\n", 1)[0]
    assert "SHARD=${{ matrix.shard }}/${{ matrix.of }}" in job
    assert re.search(r'"\$\{run\[@\]\}" small', job)
    shards = re.findall(r"shard: (\d+), of: (\d+)", job)
    ran = []
    for shard, of in shards:
        out = _make(
            REPO,
            "-n",
            "small",
            "python",
            "FERRIC=x",
            "OUT=/none",
            f"SHARD={shard}/{of}",
        )
        assert out.returncode == 0, out.stderr
        ran += re.findall(
            r'timeout \d+ "\w+" "\S*?/examples/(\S+)\.(?:toml|py)"', out.stdout
        )
    assert sorted(ran) == sorted(row[0] for row in ROWS)


def test_the_weekly_job_leaves_the_small_examples_out():
    job = CI.split("\n  examples:\n", 1)[1].split("\n  mpi:\n", 1)[0]
    assert 'SKIP="water-rhf-cuest methods/% approximations/%"' in job
