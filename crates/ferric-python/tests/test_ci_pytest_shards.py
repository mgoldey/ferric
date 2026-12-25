"""Every Python test file runs in exactly one shard, on every system.

`scripts/ci_pytest_shards.py` splits the suite for ci.yml (Linux) and
platform-tests.yml. A file lost between shards would be a test that silently
stopped running there. Extension-free (conftest.EXTENSION_FREE).
"""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import conftest
import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "ci_pytest_shards.py"
WORKFLOW = (REPO / ".github" / "workflows" / "platform-tests.yml").read_text(
    encoding="utf-8"
)
CI = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

sys.path.insert(0, str(SCRIPT.parent))
import ci_pytest_shards as shards  # noqa: E402

MATRIX = [
    (os, int(k), int(n))
    for os, k, n in re.findall(
        r"\{ os: ([\w.-]+), (?:platform: [\w-]+, )?shard: (\d+), of: (\d+) \}",
        WORKFLOW + CI,
    )
]


def run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True
    )


def listed(k, n):
    out = run("files", "--shard", k, "--of", n)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


def test_each_os_runs_every_test_file_exactly_once():
    """The shards the workflow really starts, against the files on disk."""
    on_disk = {
        p.relative_to(REPO).as_posix() for p in Path(__file__).parent.rglob("test_*.py")
    }
    expected = on_disk - {"crates/ferric-python/tests/test_derivation_scripts.py"}
    systems = {os for os, _, _ in MATRIX}
    assert systems == {"windows-2025", "macos-15", "ubuntu-22.04"}
    for system in systems:
        mine = [(k, n) for os, k, n in MATRIX if os == system]
        assert sorted(mine) == [(k, len(mine)) for k in range(1, len(mine) + 1)]
        ran = [f for k, n in mine for f in listed(k, n)]
        assert len(ran) == len(set(ran))
        assert set(ran) == expected


def test_the_one_excluded_file_runs_in_book_yml():
    book = (REPO / ".github" / "workflows" / "book.yml").read_text(encoding="utf-8")
    assert len(shards.EXCLUDED) == 1
    for f in shards.EXCLUDED:
        assert (REPO / f).exists() and f in book


def test_a_new_file_is_assigned_and_the_order_is_repeatable():
    durations = {"a": 100.0, "b": 60.0, "c": 50.0}
    split, _ = shards.assign(["a", "b", "c", "new"], durations, 2)
    assert sorted(f for s in split for f in s) == ["a", "b", "c", "new"]
    assert split == shards.assign(["new", "c", "b", "a"], durations, 2)[0]


def test_the_measured_durations_balance_the_shards():
    files, durations = shards.test_files(), shards.read_durations()
    for n in {n for _, _, n in MATRIX}:
        loads = shards.assign(files, durations, n)[1]
        assert max(loads) < 1.1 * sum(loads) / n


@pytest.mark.parametrize(
    ("split", "why"),
    [
        ([["a"], ["b"]], "lost ['c']"),
        ([["a", "b"], ["b", "c"]], "twice ['b']"),
        ([["a", "b", "c"], ["d"]], "extra ['d']"),
        ([["a", "b", "c"], []], "shard(s) [2] have no test file"),
    ],
)
def test_a_bad_split_is_refused(split, why):
    with pytest.raises(SystemExit) as err:
        shards.check_partition(["a", "b", "c"], split)
    assert why in str(err.value)


def test_more_shards_than_files_and_a_shard_out_of_range_fail():
    assert run("files", "--shard", 1, "--of", 5000).returncode != 0
    assert run("files", "--shard", 4, "--of", 3).returncode != 0
    assert run("files", "--shard", 0, "--of", 3).returncode != 0


def _junit(path, files, seconds=1.0):
    cases = []
    for f in files:
        dotted = f.removesuffix(".py").replace("/", ".")
        cases.append(
            f'<testcase classname="{dotted}.TestX" name="t" time="{seconds}"/>'
        )
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
    return path


def test_a_file_that_left_no_result_fails_the_shard(tmp_path):
    files = listed(1, 3)
    report = tmp_path / "junit.xml"
    ok = run("verify", _junit(report, files), "--shard", 1, "--of", 3)
    assert ok.returncode == 0, ok.stdout
    plain = next(
        f for f in files if "mark.validation" not in (REPO / f).read_text("utf-8")
    )
    _junit(report, [f for f in files if f != plain])
    bad = run("verify", report, "--shard", 1, "--of", 3)
    assert bad.returncode == 1 and plain in bad.stdout
    # Nothing collected at all, and no report at all.
    _junit(report, [])
    assert run("verify", report, "--shard", 1, "--of", 3).returncode == 1
    gone = run("verify", tmp_path / "none.xml", "--shard", 1, "--of", 3)
    assert gone.returncode != 0


def test_only_a_file_of_validation_tests_may_leave_no_result():
    def f(name):
        return f"{shards.TESTS}/{name}.py"

    mixed = [f("test_hirshfeld_proatom"), f("test_pbc_heavy_anchors")]
    only = [f("test_cas_cli"), f("test_validation_npz_export")]
    assert shards.missing_results(mixed + only, {}) == mixed


@pytest.mark.parametrize(
    "source, only",
    [
        ("@pytest.mark.validation\ndef test_a(): ...", True),
        ("pytestmark = [pytest.mark.validation]\ndef test_a(): ...", True),
        ("@pytest.mark.validation\nclass TestA:\n def test_a(self): ...", True),
        ("@pytest.mark.validation\ndef test_a(): ...\ndef test_b(): ...", False),
        (
            "class TestA:\n @pytest.mark.validation\n def test_a(self): ...\n"
            " def test_b(self): ...",
            False,
        ),
        ("# pytest.mark.validation\ndef test_a(): ...", False),
        ("def test_a(): ...", False),
    ],
)
def test_validation_only_reads_the_marks(source, only):
    assert shards.validation_only(source) is only


def test_a_module_skipped_as_a_whole_counts_as_seen(tmp_path):
    report = tmp_path / "junit.xml"
    report.write_text(
        '<testsuite><testcase classname="" name="crates.ferric-python.tests.test_rdkit"'
        ' time="0.0"><skipped/></testcase></testsuite>'
    )
    assert list(shards.report_times(report)) == [f"{shards.TESTS}/test_rdkit.py"]


def test_durations_add_shards_and_average_runs_at_equal_speed(tmp_path):
    a, b = f"{shards.TESTS}/test_a.py", f"{shards.TESTS}/test_b.py"
    # Run 1 in two shards; run 2 on a runner half as fast.
    reports = [
        _junit(tmp_path / "r1" / "s1.xml", [a], 10),
        _junit(tmp_path / "r1" / "s2.xml", [b], 30),
        _junit(tmp_path / "r2" / "s1.xml", [a, b, b, b], 20),
    ]
    out = shards.average_durations(reports)
    assert out == pytest.approx({a: 15.0, b: 45.0})


def test_both_workflows_run_and_verify_each_shard_with_one_script():
    script = (REPO / "scripts" / "ci-pytest-shard.sh").read_text(encoding="utf-8")
    assert "pytest @shard-files.txt" in script
    assert "ci_pytest_shards.py verify pytest-junit.xml" in script
    call = "scripts/ci-pytest-shard.sh ${{ matrix.shard }} ${{ matrix.of }}"
    for workflow, job in ((WORKFLOW, "python"), (CI, "python-shard")):
        assert call in workflow.split(f"\n  {job}:\n", 1)[1]
        assert workflow.count("-r scripts/ci-pytest-requirements.txt") >= 1


@pytest.mark.parametrize("failing", [0, 1])
def test_the_script_reports_a_failing_test(tmp_path, failing):
    """`tee` and the summary must not swallow pytest's status."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "ci_pytest_shards.py").write_text(
        "import sys\n"
        "if sys.argv[1] == 'files': open(sys.argv[-1], 'w').write('test_x.py\\n')\n"
    )
    (tmp_path / "test_x.py").write_text(f"def test_x():\n    assert not {failing}\n")
    script = REPO / "scripts" / "ci-pytest-shard.sh"
    out = subprocess.run(
        [conftest.git_bash(), str(script), "1", "2", "here"],
        cwd=tmp_path,
        env={**os.environ, "VPY": sys.executable, "GITHUB_STEP_SUMMARY": "summary"},
        capture_output=True,
        text=True,
    )
    assert out.returncode == failing, out.stdout + out.stderr
    assert "### pytest (here, shard 1/2)" in (tmp_path / "summary").read_text()


@pytest.mark.parametrize("git", ["cmd/git.exe", "bin/git.exe", "mingw64/bin/git.exe"])
def test_windows_uses_the_bash_beside_git(tmp_path, git):
    """A plain "bash" is the WSL launcher there: seven tests failed on it."""
    bash = tmp_path / "Git" / "bin" / "bash.exe"
    bash.parent.mkdir(parents=True)
    bash.touch()
    found = conftest.git_bash("win32", lambda _: str(tmp_path / "Git" / git))
    assert found == str(bash)
    assert conftest.git_bash("linux") == "bash"


def test_windows_without_git_bash_fails():
    with pytest.raises(pytest.fail.Exception, match="no bash of a Git"):
        conftest.git_bash("win32", lambda _: None)


def test_jobs_that_build_every_test_drop_debug_info():
    """With line tables the workspace's test binaries fill a runner's disk."""
    jobs = re.split(r"^  (?=[a-z][\w-]*:$)", CI.split("\njobs:\n")[1], flags=re.M)
    code = {
        job.split(":")[0]: re.sub(r"^\s*#.*$|\\\n", "", job, flags=re.M) for job in jobs
    }
    builds = re.compile(r"cargo nextest (?:run|archive)\b[^\n]*--workspace(?!-)")
    found = {name for name, job in code.items() if builds.search(job)}
    assert {"build-tests", "ignored-tests"} <= found
    for name in found:
        for key in ("DEV", "TEST"):
            assert f'CARGO_PROFILE_{key}_DEBUG: "0"' in code[name], name
            assert f"CARGO_PROFILE_{key}_STRIP: debuginfo" in code[name], name


def test_ci_scripts_runs_only_files_that_need_no_build():
    """conftest skips any other file there in silence: the job has no wheel."""
    job = CI.split("\n  ci-scripts:\n", 1)[1].split("\n  # One check for", 1)[0]
    listed = re.findall(r"tests/(test_\w+\.py)", job)
    listed += [p.name for p in Path(__file__).parent.glob("test_ci_*.py")]
    assert "test_exception_sites_are_typed.py" in listed
    assert set(listed) - conftest.EXTENSION_FREE == set()


def test_every_platform_job_prints_the_cpu_model():
    jobs = re.split(r"^  [a-z][\w-]*:$", WORKFLOW.split("\njobs:\n")[1], flags=re.M)[1:]
    testing = [job for job in jobs if "matrix.os" in job]
    assert len(testing) == 3
    for job in testing:
        assert "run: bash scripts/ci-cpu-model.sh" in job


# --- a file must not depend on the files collected before it -----------------


def import_time_environment(source):
    """Statements outside any function that change this process's environment."""
    found, todo = [], list(ast.parse(source).body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        todo += ast.iter_child_nodes(node)
        if isinstance(node, ast.Call):
            target = node.func
            changes = ast.unparse(target) == "os.putenv" or (
                ast.unparse(target).startswith("os.environ.")
                and target.attr in ("setdefault", "update", "pop", "clear")
            )
        else:
            changes = (
                isinstance(node, ast.Subscript)
                and ast.unparse(node.value) == "os.environ"
                and not isinstance(node.ctx, ast.Load)
            )
        if changes:
            found.append(ast.unparse(node))
    return found


def test_no_test_file_changes_the_environment_when_imported():
    """Every file after it in the same process would see the change, so the shard
    split would decide what they test. conftest.py sets what all of them need."""
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        assert import_time_environment(path.read_text(encoding="utf-8")) == [], (
            path.name
        )


def test_the_terf_table_setdefault_is_found():
    """test_result_classes_smoke.py had it: the terfc tests of every file that
    sorts before it were skipped, always."""
    old = (
        'if TABLES.is_dir():\n    os.environ.setdefault("FERRIC_TERF_TABLE_DIR", "x")\n'
    )
    assert import_time_environment(old)
    assert import_time_environment('os.environ["A"] = "1"\n')
    assert not import_time_environment(f"def f():\n    if TABLES:\n        {old[29:]}")
    assert not import_time_environment('a = os.environ["A"], os.environ.get("B")\n')


def test_missing_terfc_tables_fail(tmp_path):
    (tmp_path / "test_x.py").write_text(
        "import pytest\n@pytest.mark.needs_terf\ndef test_x(): pass\n"
    )
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "conftest", "test_x.py"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).parent),
            "FERRIC_TERF_TABLE_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
    ).stdout
    assert "1 error" in out and "git checkout -- terf-tables" in out, out


@pytest.mark.skipif(sys.platform == "win32", reason="kills a process by a signal")
def test_a_killed_pytest_is_named_with_its_last_test(tmp_path):
    """A crash leaves no report. The shard must fail and say which test ran, not
    stop on the missing file."""
    (tmp_path / "scripts").symlink_to(REPO / "scripts")
    python = tmp_path / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1 $2" = "-m pytest" ]; then\n'
        '  printf "test_x.py::test_y[a]" > "$FERRIC_LAST_TEST_FILE"\n'
        "  ulimit -c 0; kill -SEGV $$\n"
        "fi\n"
        f'[ "$1 $2" = "-m pip" ] || exec "{sys.executable}" "$@"\n'
    )
    python.chmod(0o755)
    run = subprocess.run(
        ["bash", "scripts/ci-pytest-shard.sh", "1", "3", "test"],
        cwd=tmp_path,
        env={**os.environ, "VPY": str(python), "GITHUB_STEP_SUMMARY": "summary.md"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode != 0
    assert "pytest died (exit 139) in test_x.py::test_y[a]" in run.stdout, run.stdout
    assert "test_x.py::test_y[a]" in (tmp_path / "summary.md").read_text()
    assert "pytest died before it wrote" in run.stderr
    assert "FileNotFoundError" not in run.stderr
